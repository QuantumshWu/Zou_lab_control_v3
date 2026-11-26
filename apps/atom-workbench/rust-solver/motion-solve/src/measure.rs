//! The measurement entry (a research tool, tests only; run by `tools/motion_measure.ps1`): one scene's pipeline, run
//! to a stage, with the stage log (`motion_core::trace`) on standard error and a fixed summary on standard output.
//!
//! - `ZLC_REQUEST` a contract request's JSON file (`Request::from_native`, e.g. motion/refs/requests/PGC3D_1ms.json).
//! - `ZLC_UPTO` the last stage: `scout`, `tables`, `pilot`, `product` (default) on the model given outright -- the
//!   structural chain's first, G, by `Choice::given` (no selection, no A, no recheck) --, or `full`: `solve` itself,
//!   the selection included.
//! - `ZLC_SEED` the runs' seed on the model given (another draw of the same request; default the solve's `SEED`);
//!   `ZLC_DUMP` a file the result's shown numbers and accounts are written to (JSON, `dump`).
//! - `ZLC_TRACE=0` the stage log off (the summary's `digest` shows it changes no result).
//!
//! The summary, one `summary <key> <value>` a line: the counts first (trajectories, steps, jumps, the nodes their steps
//! walked (`Walked::nodes`), counted work,
//! the decisions and the tightest looks) -- regression numbers that do not move with the machine's load --, then the
//! times (wall and process CPU seconds per stage, the peak memory); `digest` a hash of the result's numbers.

use super::*;
use motion_stats::Quantity;
use std::sync::mpsc::channel;

/// The process's CPU seconds so far (kernel + user, all threads): `GetProcessTimes`.
#[cfg(windows)]
fn cpu_seconds() -> f64 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(h: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the current process's pseudo-handle and four FILETIMEs (two u32 each, read as u64).
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    (k + u) as f64 * 1e-7
}
#[cfg(not(windows))]
fn cpu_seconds() -> f64 {
    f64::NAN
}

/// The process's committed memory and its peak (GB): `K32GetProcessMemoryInfo`.
#[cfg(windows)]
fn memory_gb() -> (f64, f64) {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        faults: u32,
        peak: usize,
        working: usize,
        rest: [usize; 6],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(h: isize, c: *mut Counters, cb: u32) -> i32;
    }
    let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: the current process's pseudo-handle and a PROCESS_MEMORY_COUNTERS of its stated size.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    let _ = (c.faults, c.peak, c.working);
    (c.rest[4] as f64 / 1e9, c.rest[5] as f64 / 1e9)
}
#[cfg(not(windows))]
fn memory_gb() -> (f64, f64) {
    (f64::NAN, f64::NAN)
}

/// The summary's lines, in order: counts, then times.
#[derive(Default)]
struct Summary {
    counts: Vec<(String, String)>,
    times: Vec<(String, String)>,
}

impl Summary {
    fn count(&mut self, key: &str, value: impl ToString) {
        self.counts.push((key.into(), value.to_string()));
    }
    fn time(&mut self, key: &str, value: f64) {
        self.times.push((key.into(), format!("{value:.2}")));
    }
    fn trajectories(&mut self, stage: &str, runs: &[(Trajectory, Outcome)]) {
        self.count(&format!("{stage}.trajectories"), runs.len());
        self.count(&format!("{stage}.steps"), runs.iter().map(|(_, o)| o.steps).sum::<u64>());
        self.count(&format!("{stage}.jumps"), runs.iter().map(|(_, o)| o.jumps).sum::<u64>());
        self.count(&format!("{stage}.nodes"), runs.iter().map(|(_, o)| o.walked.nodes).sum::<u64>());
    }
    fn print(&self) {
        // On its own line: the test harness leaves "test measure::measure ... " open before it.
        println!();
        for (k, v) in self.counts.iter().chain(&self.times) {
            println!("summary {k} {v}");
        }
    }
}

/// A stage's clock: wall and process CPU.
struct Mark(Instant, f64);

impl Mark {
    fn now() -> Mark {
        Mark(Instant::now(), cpu_seconds())
    }
    /// The stage's wall and CPU into the times.
    fn end(self, summary: &mut Summary, stage: &str) {
        summary.time(&format!("{stage}.wall_s"), self.0.elapsed().as_secs_f64());
        summary.time(&format!("{stage}.cpu_s"), cpu_seconds() - self.1);
    }
}

/// FNV-1a over the result's numbers (every shown and motion number, the trajectories, τ, the beyond outputs): equal
/// digests, the same result bit for bit.
fn digest(s: &Solution) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    };
    let mut f = |x: f64| eat(x.to_bits());
    s.populations.iter().flatten().for_each(|&x| f(x));
    s.estimated_errors.iter().for_each(|&x| f(x));
    s.loss_probability.iter().for_each(|&x| f(x));
    s.temperature_uk.iter().flatten().for_each(|&x| f(x));
    s.temperature_total_uk.iter().for_each(|&x| f(x));
    s.mean_velocity_mps.iter().flatten().for_each(|&x| f(x));
    s.push.iter().flatten().for_each(|x| f(x.unwrap_or(f64::NAN)));
    s.temperature_errors_uk.iter().flatten().for_each(|x| f(x.unwrap_or(f64::NAN)));
    f(s.time_step_us);
    f(s.trajectories as f64);
    s.beyond.iter().for_each(|&k| f(k as f64));
    format!("{h:016x}")
}

/// The ledger's tightest looks by the evidence, as the summary shows them.
fn tightest(ledger: &motion_stats::Ledger, summary: &mut Summary) {
    for (rank, (i, ratio, _)) in ledger.tightest(3).into_iter().enumerate() {
        let l = &ledger.looks()[i];
        let name = match l.quantity {
            Quantity::Row(s) => format!("row{s}"),
            q => format!("{q:?}").to_lowercase(),
        };
        summary.count(&format!("product.tight{}", rank + 1), format!("{name}@{}:{ratio:.3}", l.output));
    }
}

/// The result's shown numbers and their accounts as JSON (`ZLC_DUMP`, -Upto full): per output the time, the held
/// populations p, the loss, the shown error, T per axis and total with their errors, the mean velocity and the push
/// with their errors -- what a comparison of two engines reads.
fn dump(s: &Solution, times: &[f64], file: &str) {
    let opt = |x: Option<f64>| x.map_or("null".to_string(), |v| format!("{v:e}"));
    let list = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(",");
    let mut out = String::from("{\"outputs\":[");
    for k in 0..s.populations.len() {
        if k > 0 {
            out.push(',');
        }
        out += &format!(
            "{{\"t\":{:e},\"p\":[{}],\"loss\":{:e},\"error\":{:e},\"T\":[{}],\"T_err\":[{}],\"T_total\":{:e},\"T_total_err\":{},\"v\":[{}],\"v_err\":[{}],\"push\":[{}],\"push_err\":[{}]}}",
            times.get(k).copied().unwrap_or(f64::NAN),
            list(&s.populations[k]),
            s.loss_probability[k],
            s.estimated_errors[k],
            list(&s.temperature_uk[k]),
            s.temperature_errors_uk[k].iter().map(|x| opt(*x)).collect::<Vec<_>>().join(","),
            s.temperature_total_uk[k],
            opt(s.temperature_total_errors_uk[k]),
            list(&s.mean_velocity_mps[k]),
            s.mean_velocity_errors_mps[k].iter().map(|x| opt(*x)).collect::<Vec<_>>().join(","),
            s.push[k].iter().map(|x| opt(*x)).collect::<Vec<_>>().join(","),
            s.push_errors[k].iter().map(|x| opt(*x)).collect::<Vec<_>>().join(",")
        );
    }
    out += &format!("],\"tau\":{:e},\"trajectories\":{},\"p_set\":\"{:?}\"}}", s.time_step_us, s.trajectories, s.record.slow_set);
    std::fs::write(file, out).unwrap_or_else(|e| panic!("{file}: {e}"));
}

/// The counts the stage log's lines say (the log's own words: tests only): per pilot level read rung/pairs:verdict and
/// the steps run at its tau and 2tau (a level's reused runs counted again); with `whole` (the full solve, whose
/// stages return no runs) also the scout's steps (every scout line: the chain's climbs too) and the product's last
/// line's trajectories, all and new.
fn from_the_log(lines: &[String], summary: &mut Summary, whole: bool) {
    let word = |line: &str, after: &str| line.split(after).nth(1).and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next()).unwrap_or("").to_string();
    let (mut read, mut steps, mut scout) = (Vec::new(), 0u64, 0u64);
    let mut product = None;
    for line in lines {
        if line.starts_with("[pilot] rung ") {
            let verdict = line.split(": ").nth(1).and_then(|r| r.split(';').next()).unwrap_or("?");
            read.push(format!("r{}/{}:{verdict}", word(line, "rung "), line.split("µs, ").nth(1).and_then(|r| r.split(' ').next()).unwrap_or("?")));
            steps += word(line, "steps τ ").parse::<u64>().unwrap_or(0) + word(line, "+ 2τ ").parse::<u64>().unwrap_or(0);
        } else if line.starts_with("[scout] τ ") {
            scout += word(line, "steps τ ").parse::<u64>().unwrap_or(0) + word(line, "+ 2τ ").parse::<u64>().unwrap_or(0);
        } else if line.starts_with("[product] ") {
            product = Some((word(line, "[product] "), word(line, "trajectories (")));
        }
    }
    if !read.is_empty() {
        summary.count("pilot.levels", read.join(","));
        summary.count("pilot.level_steps", steps);
    }
    if whole {
        summary.count("scout.steps_tau_and_2tau", scout);
        if let Some((all, new)) = product {
            summary.count("product.all", all);
            summary.count("product.new", new);
        }
    }
}

#[test]
#[ignore = "a measurement, run by tools/motion_measure.ps1"]
fn measure() {
    let path = std::env::var("ZLC_REQUEST").expect("ZLC_REQUEST");
    let upto = std::env::var("ZLC_UPTO").unwrap_or_else(|_| "product".into());
    assert!(["scout", "tables", "pilot", "product", "full"].contains(&upto.as_str()), "ZLC_UPTO: scout, tables, pilot, product or full");
    let begun = Instant::now();
    // The pilot's level lines, kept for the summary's levels (the log's own words: tests only).
    let levels: std::sync::Arc<std::sync::Mutex<Vec<String>>> = Default::default();
    // The selection's counts line, the last one (a recheck selects again): the summary's `select.*` keys.
    let selected: std::sync::Arc<std::sync::Mutex<Option<String>>> = Default::default();
    if std::env::var("ZLC_TRACE").as_deref() != Ok("0") {
        // Each line with the seconds since the start.
        let kept = levels.clone();
        let counts = selected.clone();
        motion_core::trace::set_sink(Some(Box::new(move |line| {
            if (line.starts_with("[pilot] rung ") && line.contains(" pairs (")) || line.starts_with("[scout] τ ") || line.starts_with("[product] ") {
                kept.lock().unwrap().push(line.to_string());
            }
            if let Some(rest) = line.strip_prefix("[select] counts ") {
                *counts.lock().unwrap() = Some(rest.to_string());
            }
            eprintln!("{:7.1} s  {line}", begun.elapsed().as_secs_f64())
        })));
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let line: serde_json::Value = serde_json::from_str(&text).unwrap();
    let request = Request::from_native(&line).unwrap_or_else(|e| panic!("refused: {e}"));
    let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
    let mut summary = Summary::default();
    summary.count("upto", &upto);
    summary.count("threads", threads);
    summary.count("outputs", request.times_us.len());
    summary.count("length_us", request.times_us.last().unwrap());

    if upto == "full" {
        let m = Mark::now();
        // The stages are in the stage log already (`Outbox::stage`); here each stage's wall and process CPU, summed
        // over its stretches (the model and the selection come back between the others).
        let mut stages: Vec<(String, f64, f64)> = Vec::new();
        let mut last: Option<(String, Instant, f64)> = None;
        let mut close = |last: &mut Option<(String, Instant, f64)>, stages: &mut Vec<(String, f64, f64)>| {
            if let Some((name, at, cpu)) = last.take() {
                let (w, c) = (at.elapsed().as_secs_f64(), cpu_seconds() - cpu);
                match stages.iter_mut().find(|x| x.0 == name) {
                    Some(x) => {
                        x.1 += w;
                        x.2 += c;
                    }
                    None => stages.push((name, w, c)),
                }
            }
        };
        let result = solve(&request, &mut |message| {
            if let Message::Stage(stage) = message {
                let name = format!("{stage:?}").split([' ', '{']).next().unwrap_or("").to_lowercase();
                if last.as_ref().is_none_or(|l| l.0 != name) {
                    close(&mut last, &mut stages);
                    last = Some((name, Instant::now(), cpu_seconds()));
                }
            }
        });
        close(&mut last, &mut stages);
        match result {
            Ok(s) => {
                summary.count("model.p", format!("{:?}", s.record.slow_set).replace(' ', ""));
                summary.count("pilot.tau_us", s.time_step_us);
                summary.count("product.trajectories", s.trajectories);
                summary.count("product.beyond", s.beyond.len());
                for (stage, work) in &s.record.stage_work {
                    summary.count(&format!("work.{stage}"), format!("{work:.4e}"));
                }
                tightest(&s.approximations, &mut summary);
                for pair in selected.lock().unwrap().as_deref().unwrap_or("").split(' ') {
                    if let Some((k, v)) = pair.split_once('=') {
                        summary.count(&format!("select.{k}"), v);
                    }
                }
                summary.count("digest", digest(&s));
                if let Ok(file) = std::env::var("ZLC_DUMP") {
                    dump(&s, &request.times_us, &file);
                }
                from_the_log(&levels.lock().unwrap(), &mut summary, true);
                for (stage, ms) in &s.record.stage_times_ms {
                    summary.time(&format!("{stage}.wall_s"), ms / 1e3);
                }
            }
            Err(e) => summary.count("refused", e.replace(' ', "_")),
        }
        for (name, w, c) in &stages {
            summary.time(&format!("stage.{name}.wall_s"), *w);
            summary.time(&format!("stage.{name}.cpu_s"), *c);
        }
        m.end(&mut summary, "all");
        summary.time("peak_gb", memory_gb().1);
        summary.print();
        return;
    }

    let (tx, rx) = channel();
    // The messages drained (the stage log has the stages, `Outbox::stage`).
    let drain = std::thread::spawn(move || while rx.recv().is_ok() {});
    let mut outbox = Outbox::new(tx);
    let m = Mark::now();
    let (setup, _) = Setup::of(&request).unwrap();
    let chain = Chain::of(&setup.atom);
    let duration = *request.times_us.last().unwrap();
    let at = |node: &Node, blocks: &[Vec<usize>]| memory(node, blocks, setup.hbar_over_mass);
    let g = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), chain.models[0].clone(), None, duration, &at).unwrap().0;
    let (reported, _) = setup.reported(&g).unwrap();
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
    // ZLC_SEED: the runs' seed (a measurement's other draw of the same request; the solve's own is `SEED`).
    let seed = std::env::var("ZLC_SEED").ok().and_then(|x| x.parse::<u64>().ok()).unwrap_or(SEED);
    summary.count("seed", seed);
    let runner = Runner::new(&setup, &schedule, seed, 2.0 * ladder.rungs[ladder.first]);
    summary.count("model.p", format!("{:?}", g.retained().states).replace(' ', ""));
    summary.count("model.ladder_us", format!("{:?}", ladder.rungs).replace(' ', ""));
    m.end(&mut summary, "model");

    let finish = |mut summary: Summary, outbox: Outbox| {
        summary.time("all.wall_s", begun.elapsed().as_secs_f64());
        summary.time("peak_gb", memory_gb().1);
        summary.print();
        drop(outbox);
    };
    let m = Mark::now();
    let (scouted, w) = scout::scout(&runner, &g, &ladder, &mut outbox).unwrap();
    summary.trajectories("scout", &scouted.runs);
    summary.count("scout.companion_steps", scouted.companions.iter().map(|o| o.steps).sum::<u64>());
    summary.count("scout.work", format!("{:.4e}", w.0));
    summary.count("scout.first_level_us", ladder.rungs[ladder.first]);
    summary.count("scout.tau_star_us", scouted.tau_star);
    m.end(&mut summary, "scout");
    if upto == "scout" {
        finish(summary, outbox);
        drain.join().unwrap();
        return;
    }

    let m = Mark::now();
    let mut bought = g.clone();
    let w = bought.buy(&scouted.walked).unwrap();
    match bought.tables() {
        Some(t) => {
            let r = t.record();
            summary.count("tables.terms", format!("{:?}", r.terms).replace(' ', ""));
            summary.count("tables.describe", t.describe().split(':').next().unwrap_or("").replace(' ', "_"));
        }
        None => summary.count("tables.terms", "none"),
    }
    summary.count("tables.work", format!("{:.4e}", w.0));
    m.end(&mut summary, "tables");
    if upto == "tables" {
        finish(summary, outbox);
        drain.join().unwrap();
        return;
    }

    let choice = Choice::given(g.retained().clone());
    let m = Mark::now();
    let (settled, w) = pilot::pilot(&runner, &bought, true, &ladder, &scouted, &choice, &mut outbox).unwrap();
    summary.count("pilot.tau_us", settled.tau);
    summary.count("pilot.rung", settled.rung);
    summary.trajectories("pilot", &settled.runs);
    summary.count("pilot.work", format!("{:.4e}", w.0));
    from_the_log(&levels.lock().unwrap(), &mut summary, false);
    m.end(&mut summary, "pilot");
    if upto == "pilot" {
        finish(summary, outbox);
        drain.join().unwrap();
        return;
    }

    let assembly = Assembly { method: String::new(), notes: Vec::new(), record: RunRecord::default() };
    let m = Mark::now();
    let (run, w) = product::product(&runner, &bought, &settled, &choice, &assembly, &mut outbox).unwrap();
    summary.trajectories("product", &run.runs[settled.runs.len()..]);
    summary.count("product.all", run.runs.len());
    summary.count("product.work", format!("{:.4e}", w.0));
    summary.count("product.beyond", run.ledger.beyond().len());
    tightest(&run.ledger, &mut summary);
    let solution = assemble(&setup, &schedule, &assembly, &run.runs, &run.outputs, &run.ledger, settled.tau);
    summary.count("digest", digest(&solution));
    if let Ok(file) = std::env::var("ZLC_DUMP") {
        dump(&solution, &request.times_us, &file);
    }
    m.end(&mut summary, "product");
    finish(summary, outbox);
    drain.join().unwrap();
}
