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
    // LIMIT-K round 8 (ZLC_K8PIN): the pool's threads and this one each on one core.
    if let Some(l) = motion_core::pin::install() {
        eprintln!("{l}");
    }
    let _ = motion_select::study::HOOK.set(crate::study_alloc::take);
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
    if std::env::var("ZLC_Y4CLUST").is_ok() {
        // LIMIT-Y4 research: the clusters and the largest cross shares, labelled, then exit.
        let (cl, mut sh) = motion_atom::Atom::cluster_shares(&request).unwrap();
        let label = |c: usize| cl[c].states.iter().map(|&s| request.states[s].clone()).collect::<Vec<_>>().join("+");
        eprintln!("Y4CLUST {} clusters: {}", cl.len(), (0..cl.len()).map(|c| format!("[{}]", label(c))).collect::<Vec<_>>().join(" "));
        sh.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (a, b, x) in sh.iter().take(40) {
            eprintln!("Y4CLUST share {:.4e} {} ~ {}", x, label(*a), label(*b));
        }
        return;
    }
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
    let g = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), given_model(&chain), None, duration, &at).unwrap().0;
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

    #[allow(unused_mut)]
    let mut choice = Choice::given(g.retained().clone());
    // CHECK8 research (`ZLC_K8_PAIR`, default off): the order pair before the pilot -- G and one order more
    // (`motion_step::check8`, order 4) on the pilot's first level's trajectories and step; per output and quantity
    // A = |D| + z·se (D the pair's difference, se its paired jackknife), into the choice's model errors; for the
    // budgets A capped at x·ε (`ZLC_K8_CAP` = x; unset: no cap). The uncapped A is reported here (stage log and summary).
    if std::env::var("ZLC_K8_PAIR").is_ok() {
        let m = Mark::now();
        let all = motion_model::Retained { states: (0..motion_atom::STATES).collect() };
        let f = std::sync::Arc::new(Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), all, None, duration, &at).unwrap().0);
        motion_step::check8::install(f, setup.hbar_over_mass);
        let cap: Option<f64> = std::env::var("ZLC_K8_CAP").ok().and_then(|x| x.parse().ok());
        let tau0 = ladder.rungs[pilot::first_rung(&ladder, scouted.tau, &scouted.step_reads)];
        let numbers = crate::runs::numbers_of_groups(0, crate::scout::SCOUT_GROUPS);
        let ask = crate::runs::Ask { points: &[], states: false };
        motion_step::check8::PLAIN.store(true, std::sync::atomic::Ordering::Relaxed);
        motion_step::check8::set_order(0);
        let (rg, _) = runner.run(&bought, &numbers, tau0, ask);
        let tg = m.0.elapsed().as_secs_f64();
        motion_step::check8::set_order(4);
        let (r4, _) = runner.run(&bought, &numbers, tau0, ask);
        motion_step::check8::set_order(0);
        motion_step::check8::PLAIN.store(false, std::sync::atomic::Ordering::Relaxed);
        let t4 = m.0.elapsed().as_secs_f64() - tg;
        let scales = crate::looks::Scales::of(crate::observe::photon_k2(&rg), schedule.context.trap_frequencies, setup.hbar_over_mass);
        let groups = numbers.len() / motion_core::units::GROUP;
        let initial = setup.initial();
        let value = |o: &motion_stats::Outputs, q: Quantity| -> Option<f64> {
            match q {
                Quantity::Row(s) => o.rows.get(s).map(|e| e.value),
                Quantity::Loss => Some(o.loss.value),
                Quantity::Temperature => o.temperature_total.map(|e| e.value),
                Quantity::Push(a) => o.push[a].map(|e| e.value),
                Quantity::Velocity(a) => o.velocity[a].map(|e| e.value),
            }
        };
        let (mut worst, mut worst_at, mut beyond, mut over_cap, mut looks_n) = (0.0f64, String::new(), 0usize, 0usize, 0usize);
        let mut worst_kind: std::collections::BTreeMap<String, (f64, f64)> = Default::default();
        for k in 1..schedule.times.len() {
            let t = schedule.times[k];
            let og: Vec<_> = rg.iter().map(|x| crate::observe::observation(&initial, &schedule, x, k)).collect();
            let o4: Vec<_> = r4.iter().map(|x| crate::observe::observation(&initial, &schedule, x, k)).collect();
            let (eg, lg, _) = motion_stats::estimate_leaves(t, &og, groups, &schedule.context);
            let (e4, l4, _) = motion_stats::estimate_leaves(t, &o4, groups, &schedule.context);
            let mut entries = Vec::new();
            for (q, e, target) in crate::looks::quantities(&eg, schedule.halves[k], &scales) {
                let Some(v4) = value(&e4, q) else { continue };
                let d = v4 - e.value;
                let leave: Option<Vec<f64>> = lg.iter().zip(&l4).map(|(a, b)| Some(value(b, q)? - value(a, q)?)).collect();
                let se = leave.filter(|x| x.len() >= 2).map_or(f64::INFINITY, |x| motion_stats::jackknife(&x));
                let a = d.abs() + motion_core::units::CONFIDENCE * se;
                looks_n += 1;
                if a >= target {
                    beyond += 1;
                }
                let booked = match cap {
                    Some(x) if a > x * target => {
                        over_cap += 1;
                        x * target
                    }
                    _ => a,
                };
                let r = a / target;
                if r > worst {
                    worst = r;
                    worst_at = format!("{q:?}@{t:.1}");
                }
                let kind = match q {
                    Quantity::Row(_) => "row",
                    Quantity::Loss => "loss",
                    Quantity::Temperature => "T",
                    Quantity::Push(_) => "push",
                    Quantity::Velocity(_) => "v",
                }
                .to_string();
                let w = worst_kind.entry(kind).or_insert((0.0, 0.0));
                w.0 = w.0.max(r);
                w.1 = w.1.max(d.abs() / target);
                entries.push((q, booked, 0.0));
                if std::env::var("ZLC_K8_LOOKS").is_ok() {
                    eprintln!("K8LOOK {t:.2} {q:?} G {:.5e} O4 {v4:.5e} D {d:.4e} se {se:.3e} A {a:.4e} target {target:.4e}", e.value);
                }
            }
            choice.accounts.push(motion_select::ModelErrors { t, entries });
        }
        summary.count("k8.tau_us", tau0);
        summary.count("k8.pairs", numbers.len());
        summary.count("k8.looks", looks_n);
        summary.count("k8.beyond_target_by_model", beyond);
        summary.count("k8.over_cap", over_cap);
        summary.count("k8.worst", format!("{worst_at}:{worst:.3}"));
        for (k, (r, d)) in &worst_kind {
            summary.count(&format!("k8.worst_{k}"), format!("A/eps={r:.3},|D|/eps={d:.3}"));
        }
        summary.count("k8.rewrites", motion_step::check8::CALLS.load(std::sync::atomic::Ordering::Relaxed));
        summary.time("k8.g_wall_s", tg);
        summary.time("k8.o4_wall_s", t4);
        m.end(&mut summary, "k8");
    }
    // CHECK8 research (`ZLC_K8_READA`, default off): the reading (§3.2) before the pilot -- G's first `ZLC_K8_READN`
    // trajectories (default 16) at the pilot's first level's step, each carrying G's and one order more's unconditioned
    // ground state (`motion_step::check8`, order 10); per output and shown row A = |mean δN| + z·se into the choice's
    // model errors (the other quantities unmeasured), for the budgets capped at x·ε (`ZLC_K8_CAP`).
    if std::env::var("ZLC_K8_READA").is_ok() {
        let m = Mark::now();
        let all = motion_model::Retained { states: (0..motion_atom::STATES).collect() };
        let f = std::sync::Arc::new(Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), all, None, duration, &at).unwrap().0);
        motion_step::check8::install(f, setup.hbar_over_mass);
        let cap: Option<f64> = std::env::var("ZLC_K8_CAP").ok().and_then(|x| x.parse().ok());
        let nread: usize = std::env::var("ZLC_K8_READN").ok().and_then(|x| x.parse().ok()).unwrap_or(16);
        let tau0 = ladder.rungs[pilot::first_rung(&ladder, scouted.tau, &scouted.step_reads)];
        let numbers: Vec<u64> = (0..nread as u64).collect();
        motion_step::check8::READINGS.lock().unwrap().clear();
        motion_step::check8::PLAIN.store(true, std::sync::atomic::Ordering::Relaxed);
        motion_step::check8::set_order(10);
        let _ = runner.run(&bought, &numbers, tau0, crate::runs::Ask { points: &[], states: false });
        rayon::broadcast(|_| motion_step::check8::flush());
        motion_step::check8::set_order(0);
        motion_step::check8::PLAIN.store(false, std::sync::atomic::Ordering::Relaxed);
        let recs = std::mem::take(&mut *motion_step::check8::READINGS.lock().unwrap());
        let groups = (nread / motion_core::units::GROUP).max(1);
        let (mut worst, mut worst_at, mut over_cap) = (0.0f64, String::new(), 0usize);
        for k in 1..schedule.times.len() {
            let t = schedule.times[k];
            let at_t: Vec<&(u64, f64, [[f64; 32]; 4])> = recs.iter().filter(|x| (x.1 - t).abs() < 1e-6).collect();
            if at_t.is_empty() {
                continue;
            }
            let mut entries = Vec::new();
            for st in 0..32usize {
                let diff = |x: &&(u64, f64, [[f64; 32]; 4])| x.2[2][st] - x.2[0][st];
                let mean: f64 = at_t.iter().map(diff).sum::<f64>() / at_t.len() as f64;
                let mut leave = Vec::new();
                for gi in 0..groups {
                    let kept: Vec<f64> = at_t.iter().filter(|x| (x.0 as usize) / motion_core::units::GROUP != gi).map(diff).collect();
                    if !kept.is_empty() {
                        leave.push(kept.iter().sum::<f64>() / kept.len() as f64);
                    }
                }
                let se = if leave.len() >= 2 { motion_stats::jackknife(&leave) } else { 0.0 };
                let a = mean.abs() + motion_core::units::CONFIDENCE * se;
                let target = motion_core::units::POPULATION_TARGET;
                if a / target > worst {
                    worst = a / target;
                    worst_at = format!("Row({st})@{t:.1}");
                }
                let booked = match cap {
                    Some(x) if a > x * target => {
                        over_cap += 1;
                        x * target
                    }
                    _ => a,
                };
                entries.push((Quantity::Row(st), booked, 0.0));
            }
            choice.accounts.push(motion_select::ModelErrors { t, entries });
        }
        summary.count("k8r.tau_us", tau0);
        summary.count("k8r.trajectories", nread);
        summary.count("k8r.worst", format!("{worst_at}:{worst:.3}"));
        summary.count("k8r.over_cap", over_cap);
        summary.count("k8r.steps_read", motion_step::check8::READ_CALLS.load(std::sync::atomic::Ordering::Relaxed));
        m.end(&mut summary, "k8r");
    }
    // CHECK8 research (`ZLC_K8_SPA`, default off; CHECK_8state_model_error.md §5): the sparse estimate on the pilot's
    // own first level -- its trajectories run here as the pilot runs them (same numbers, step, points, states kept)
    // with the estimate on their steps, then handed to the pilot (`pilot::PREMADE`), which runs none of them again;
    // per output and shown row A = |mean δN| + z·se (the trajectories' mean and standard error; `ZLC_K8_SPKIND` the
    // estimate booked: 0 甲, 1 + l 乙's level l), booked capped at x·ε (`ZLC_K8_CAP`); the uncapped A reported here.
    if std::env::var("ZLC_K8_SPA").is_ok() {
        let m = Mark::now();
        let clock = Instant::now();
        let all = motion_model::Retained { states: (0..motion_atom::STATES).collect() };
        let f = std::sync::Arc::new(Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), all, None, duration, &at).unwrap().0);
        motion_step::check8::install(f, setup.hbar_over_mass);
        let model_s = clock.elapsed().as_secs_f64();
        let cap: Option<f64> = std::env::var("ZLC_K8_CAP").ok().and_then(|x| x.parse().ok());
        let kind: u8 = std::env::var("ZLC_K8_SPKIND").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
        sparse_config();
        *motion_step::check8::SP_AT.write().unwrap() = schedule.times[1..].to_vec();
        // CHECK8 §7 (`ZLC_K8_SPSTART`): the trajectories' start points alone (no output read), each read as 甲 there.
        let start_only = std::env::var("ZLC_K8_SPSTART").is_ok();
        if start_only {
            motion_step::check8::SP_START.store(true, std::sync::atomic::Ordering::Relaxed);
            *motion_step::check8::SP_AT.write().unwrap() = vec![-1.0];
        }
        let tau0 = ladder.rungs[pilot::first_rung(&ladder, scouted.tau, &scouted.step_reads)];
        let numbers = crate::runs::numbers_of_groups(0, crate::scout::SCOUT_GROUPS);
        let candidates = runner.candidates();
        let clock = Instant::now();
        let (runs, _) = runner.run(&bought, &numbers, tau0, crate::runs::Ask { points: &candidates, states: true });
        rayon::broadcast(|_| motion_step::check8::sparse_flush());
        motion_step::check8::SP_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        motion_step::check8::SP_AT.write().unwrap().clear();
        let runs_s = clock.elapsed().as_secs_f64();
        let (pj, py, thread_s) = sparse_report();
        let mut recs = std::mem::take(&mut *motion_step::check8::SP_RECS.lock().unwrap());
        // the threads' order is not the runs': the sums taken in the trajectories' order
        recs.sort_by(|a, b| (a.traj, a.kind).cmp(&(b.traj, b.kind)).then(a.t.total_cmp(&b.t)));
        if start_only {
            for r in recs.iter().filter(|r| r.kind == 0) {
                let dn: Vec<String> = r.dn.iter().map(|x| format!("{x:.6e}")).collect();
                eprintln!("K8START {} {} {}", r.traj, r.t, dn.join(" "));
            }
            eprintln!("K8START points jia {pj} yi {py}; points' thread time {thread_s:.3} s; the runs' wall {runs_s:.3} s");
            if std::env::var("ZLC_K8_SPSTART").as_deref() == Ok("stop") {
                finish(summary, outbox);
                drain.join().unwrap();
                return;
            }
        }
        let (mut worst, mut worst_at, mut over_cap, mut looks_n) = (0.0f64, String::new(), 0usize, 0usize);
        for k in 1..schedule.times.len() {
            let t = schedule.times[k];
            let at_t: Vec<&motion_step::check8::SpRec> = recs.iter().filter(|x| x.kind == kind && (x.t - t).abs() < 1e-6).collect();
            if at_t.len() < 2 {
                continue;
            }
            let nt = at_t.len() as f64;
            let mut entries = Vec::new();
            for st in 0..32usize {
                let mean: f64 = at_t.iter().map(|x| x.dn[st]).sum::<f64>() / nt;
                let var: f64 = at_t.iter().map(|x| (x.dn[st] - mean).powi(2)).sum::<f64>() / (nt - 1.0);
                let se = (var / nt).sqrt();
                let a = mean.abs() + motion_core::units::CONFIDENCE * se;
                let target = motion_core::units::POPULATION_TARGET;
                looks_n += 1;
                if a / target > worst {
                    worst = a / target;
                    worst_at = format!("Row({st})@{t:.1}");
                }
                if std::env::var("ZLC_K8_LOOKS").is_ok() {
                    eprintln!("K8SLOOK {t:.2} Row({st}) mean {mean:.4e} se {se:.3e} A {a:.4e} n {}", at_t.len());
                }
                let booked = match cap {
                    Some(x) if a > x * target => {
                        over_cap += 1;
                        x * target
                    }
                    _ => a,
                };
                entries.push((Quantity::Row(st), booked, 0.0));
            }
            choice.accounts.push(motion_select::ModelErrors { t, entries });
        }
        summary.count("k8s.tau_us", tau0);
        summary.count("k8s.trajectories", numbers.len());
        summary.count("k8s.kind", kind);
        summary.count("k8s.points", format!("jia{pj},yi{py}"));
        summary.count("k8s.looks", looks_n);
        summary.count("k8s.worst", format!("{worst_at}:{worst:.3}"));
        summary.count("k8s.over_cap", over_cap);
        summary.time("k8s.model_wall_s", model_s);
        summary.time("k8s.runs_wall_s", runs_s);
        summary.time("k8s.estimate_thread_s", thread_s);
        pilot::PREMADE.lock().unwrap().extend(runs.into_iter().map(|r| (tau0.to_bits(), r)));
        m.end(&mut summary, "k8s");
    }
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

/// LIMIT-C research (temporary, not for the product): the same trajectories (numbers, seeds, starts, random streams)
/// on two models -- G and a larger one of the chain (`ZLC_C_TOP`, default the last) -- at one step; per output the
/// difference of the two estimates and its jackknife over the groups taken together (the paired SE) against the
/// two estimates' own SEs combined as if independent. `ZLC_C_N` trajectories (default 16), `ZLC_C_TAU` the step
/// (the largest rung at or below it).
#[test]
#[ignore = "a measurement (LIMIT-C)"]
fn limit_c_paired() {
    use motion_stats::estimate_leaves;
    use crate::observe::observation;
    use crate::runs::Ask;
    let path = std::env::var("ZLC_REQUEST").expect("ZLC_REQUEST");
    let n: u64 = std::env::var("ZLC_C_N").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let want_tau: f64 = std::env::var("ZLC_C_TAU").ok().and_then(|s| s.parse().ok()).unwrap_or(0.48);
    let text = std::fs::read_to_string(&path).unwrap();
    let line: serde_json::Value = serde_json::from_str(&text).unwrap();
    let request = Request::from_native(&line).unwrap();
    let (setup, _) = Setup::of(&request).unwrap();
    let chain = Chain::of(&setup.atom);
    let top: usize = std::env::var("ZLC_C_TOP").ok().and_then(|s| s.parse().ok()).unwrap_or(chain.models.len() - 1);
    let duration = *request.times_us.last().unwrap();
    let at = |node: &Node, blocks: &[Vec<usize>]| memory(node, blocks, setup.hbar_over_mass);
    let g = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), given_model(&chain), None, duration, &at).unwrap().0;
    let big = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), chain.models[top].clone(), None, duration, &at).unwrap().0;
    let (reported, _) = setup.reported(&g).unwrap();
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
    let tau = ladder.rungs.iter().copied().filter(|&r| r <= want_tau * (1.0 + 1e-9)).fold(0.0_f64, f64::max);
    let runner = Runner::new(&setup, &schedule, SEED, 2.0 * ladder.rungs[ladder.first]);
    let numbers: Vec<u64> = (0..n).collect();
    eprintln!("LIMITC models: G {} states, big {} states (chain {} of {}); tau {tau}; n {n}; chain sizes {:?}", g.retained().states.len(), big.retained().states.len(), top, chain.models.len(), chain.models.iter().map(|m| m.states.len()).collect::<Vec<_>>());
    let t0 = Instant::now();
    let (rg, _) = runner.run(&g, &numbers, tau, Ask { points: &[], states: false });
    let wg = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let (rb, _) = runner.run(&big, &numbers, tau, Ask { points: &[], states: false });
    let wb = t1.elapsed().as_secs_f64();
    let sg: u64 = rg.iter().map(|(_, o)| o.steps).sum();
    let sb: u64 = rb.iter().map(|(_, o)| o.steps).sum();
    let jg: u64 = rg.iter().map(|(_, o)| o.jumps).sum();
    let jb: u64 = rb.iter().map(|(_, o)| o.jumps).sum();
    eprintln!("LIMITC wall G {wg:.2} s ({sg} steps, {jg} jumps), big {wb:.2} s ({sb} steps, {jb} jumps)");
    let fates = |r: &[(Trajectory, Outcome)]| r.iter().map(|(_, o)| format!("{:?}", o.fate).chars().take(4).collect::<String>()).collect::<Vec<_>>().join(",");
    eprintln!("LIMITC fates G [{}] big [{}]", fates(&rg), fates(&rb));
    let groups = ((n as usize) + motion_core::units::GROUP - 1) / motion_core::units::GROUP;
    let initial = setup.initial();
    let context = &schedule.context;
    // Per output: (quantity name, D, se_pair, se_unpaired).
    for k in 1..schedule.times.len() {
        let t = schedule.times[k];
        let og: Vec<_> = rg.iter().map(|r| observation(&initial, &schedule, r, k)).collect();
        let ob: Vec<_> = rb.iter().map(|r| observation(&initial, &schedule, r, k)).collect();
        let (eg, lg, _) = estimate_leaves(t, &og, groups, context);
        let (eb, lb, _) = estimate_leaves(t, &ob, groups, context);
        let mut out = format!("LIMITC t {t:.2}");
        let mut quantity = |name: &str, get: &dyn Fn(&motion_stats::Outputs) -> Option<(f64, Option<f64>)>| {
            let (Some((vg, sg)), Some((vb, sb))) = (get(&eg), get(&eb)) else { return };
            let d = vb - vg;
            let leave: Option<Vec<f64>> = lg.iter().zip(&lb).map(|(a, b)| Some(get(b)?.0 - get(a)?.0)).collect();
            let sp = leave.filter(|l| l.len() >= 2).map(|l| motion_stats::jackknife(&l));
            let su = match (sg, sb) { (Some(a), Some(b)) => Some((a * a + b * b).sqrt()), _ => None };
            out += &format!(" | {name} D {d:.4e} sp {} su {} G {vg:.4e}", sp.map_or("-".into(), |x| format!("{x:.3e}")), su.map_or("-".into(), |x| format!("{x:.3e}")));
        };
        quantity("loss", &|o| Some((o.loss.value, o.loss.se)));
        for s in [0usize, 3, 5, 7] {
            quantity(&format!("row{s}"), &|o| o.rows.get(s).map(|e| (e.value, e.se)));
        }
        quantity("Ttot", &|o| o.temperature_total.map(|e| (e.value, e.se)));
        quantity("Tx", &|o| o.temperature[0].map(|e| (e.value, e.se)));
        quantity("Ty", &|o| o.temperature[1].map(|e| (e.value, e.se)));
        quantity("Tz", &|o| o.temperature[2].map(|e| (e.value, e.se)));
        quantity("TG", &|o| o.temperature_total.map(|e| (e.value, e.se)));
        quantity("vx", &|o| o.velocity[0].map(|e| (e.value, e.se)));
        quantity("ax", &|o| o.push[0].map(|e| (e.value, e.se)));
        eprintln!("{out}");
    }
}

/// LIMIT-C research (temporary): the same `ZLC_C_N` trajectories of G (tables bought on a scout, as the pilot) at τ,
/// 2τ and 4τ (`ZLC_C_TAU`, the largest rung at or below it); per output and quantity the booked error of the τ level
/// e₁ = (Q_τ − Q_2τ)/3, and the error of the coarse pair's extrapolation Q_x = (4Q_2τ − Q_4τ)/3 against the fine pair's
/// Q₀ ≈ (4Q_τ − Q_2τ)/3, i.e. (5Q_2τ − Q_4τ − 4Q_τ)/3, each with the jackknife over the groups.
#[test]
#[ignore = "a measurement (LIMIT-C)"]
fn limit_c_richardson() {
    use motion_stats::estimate_leaves;
    use crate::observe::observation;
    use crate::runs::Ask;
    let path = std::env::var("ZLC_REQUEST").expect("ZLC_REQUEST");
    let n: u64 = std::env::var("ZLC_C_N").ok().and_then(|s| s.parse().ok()).unwrap_or(176);
    let want_tau: f64 = std::env::var("ZLC_C_TAU").ok().and_then(|s| s.parse().ok()).unwrap_or(0.48);
    let text = std::fs::read_to_string(&path).unwrap();
    let line: serde_json::Value = serde_json::from_str(&text).unwrap();
    let request = Request::from_native(&line).unwrap();
    let (setup, _) = Setup::of(&request).unwrap();
    let chain = Chain::of(&setup.atom);
    let duration = *request.times_us.last().unwrap();
    let at = |node: &Node, blocks: &[Vec<usize>]| memory(node, blocks, setup.hbar_over_mass);
    let g = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), given_model(&chain), None, duration, &at).unwrap().0;
    let (reported, _) = setup.reported(&g).unwrap();
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
    let runner = Runner::new(&setup, &schedule, SEED, 2.0 * ladder.rungs[ladder.first]);
    let (tx, rx) = channel();
    let drain = std::thread::spawn(move || while rx.recv().is_ok() {});
    let mut outbox = Outbox::new(tx);
    let (scouted, _) = scout::scout(&runner, &g, &ladder, &mut outbox).unwrap();
    let mut bought = g.clone();
    bought.buy(&scouted.walked).unwrap();
    drop(outbox);
    drain.join().unwrap();
    let tau = ladder.rungs.iter().copied().filter(|&r| r <= want_tau * (1.0 + 1e-9)).fold(0.0_f64, f64::max);
    // LIMIT_S part 4: ZLC_C_FIRST (default 0) the first trajectory number, so that runs can be pooled
    let first: u64 = std::env::var("ZLC_C_FIRST").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let numbers: Vec<u64> = (first..first + n).collect();
    let mut levels = Vec::new();
    // LIMIT_S part 3: ZLC_C_LEVELS (default 3) levels τ, 2τ, 4τ; with fewer, each level's reads alone (LIMITCQ)
    let nlev = std::env::var("ZLC_C_LEVELS").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(3).clamp(1, 3);
    for m in [1.0, 2.0, 4.0].into_iter().take(nlev) {
        let t0 = Instant::now();
        let (r, _) = runner.run(&bought, &numbers, m * tau, Ask { points: &[], states: false });
        let steps: u64 = r.iter().map(|(_, o)| o.steps).sum();
        eprintln!("LIMITCR level {} µs: {steps} steps, {:.2} s", m * tau, t0.elapsed().as_secs_f64());
        levels.push(r);
    }
    let groups = ((n as usize) + motion_core::units::GROUP - 1) / motion_core::units::GROUP;
    let initial = setup.initial();
    let context = &schedule.context;
    for k in 1..schedule.times.len() {
        let t = schedule.times[k];
        let est: Vec<_> = levels.iter().map(|r| {
            // LIMIT_S part 4: groups counted from ZLC_C_FIRST (a multiple of GROUP)
            let o: Vec<_> = r.iter().map(|x| { let mut ob = observation(&initial, &schedule, x, k); ob.group -= first as usize / motion_core::units::GROUP; ob }).collect();
            let (e, l, _) = estimate_leaves(t, &o, groups, context);
            (e, l)
        }).collect();
        let mut out = format!("LIMITCR t {t:.2}");
        let mut per = format!("LIMITCQ t {t:.2}");
        let mut quantity = |name: &str, get: &dyn Fn(&motion_stats::Outputs) -> Option<f64>| {
            // LIMIT_S part 3: each level's read and its jackknife se over the groups
            per += &format!(" | {name}");
            for (q, l) in &est {
                let Some(v) = get(q) else { continue };
                let lv: Option<Vec<f64>> = l.iter().map(|x| get(x)).collect();
                let se = lv.filter(|x| x.len() >= 2).map_or(f64::NAN, |x| motion_stats::jackknife(&x));
                per += &format!(" {v:.5e} se {se:.2e};");
            }
            if est.len() < 3 {
                return;
            }
            let comb = |a: &motion_stats::Outputs, b: &motion_stats::Outputs, c: &motion_stats::Outputs| -> Option<(f64, f64, f64)> {
                let (q1, q2, q4) = (get(a)?, get(b)?, get(c)?);
                Some((q1, (q1 - q2) / 3.0, (5.0 * q2 - q4 - 4.0 * q1) / 3.0))
            };
            let Some((q1, e1, ex)) = comb(&est[0].0, &est[1].0, &est[2].0) else { return };
            let leaves: Option<Vec<(f64, f64, f64)>> = (0..est[0].1.len()).map(|i| comb(&est[0].1[i], &est[1].1[i], &est[2].1[i])).collect();
            let (s1, sx, sq) = match leaves.filter(|l| l.len() >= 2) {
                Some(l) => (motion_stats::jackknife(&l.iter().map(|x| x.1).collect::<Vec<_>>()), motion_stats::jackknife(&l.iter().map(|x| x.2).collect::<Vec<_>>()), motion_stats::jackknife(&l.iter().map(|x| x.0).collect::<Vec<_>>())),
                None => (f64::NAN, f64::NAN, f64::NAN),
            };
            // LIMIT_S: the τ level's own standard error too (the step prototype against the existing step)
            out += &format!(" | {name} Q {q1:.5e} sq {sq:.2e} e1 {e1:.3e} se {s1:.2e} ex {ex:.3e} se {sx:.2e}");
        };
        quantity("loss", &|o| Some(o.loss.value));
        for s in 0..32usize {
            quantity(&format!("row{s}"), &|o| o.rows.get(s).map(|e| e.value));
        }
        quantity("Ttot", &|o| o.temperature_total.map(|e| e.value));
        for a in 0..3usize {
            quantity(&format!("T{a}"), &|o| o.temperature[a].map(|e| e.value));
            quantity(&format!("v{a}"), &|o| o.velocity[a].map(|e| e.value));
            quantity(&format!("a{a}"), &|o| o.push[a].map(|e| e.value));
        }
        eprintln!("{per}");
        if est.len() == 3 {
            eprintln!("{out}");
        }
    }
}

/// LIMIT-C research (temporary): the pilot's reads on PGC3D for the seeds `ZLC_C_SEEDS` ("a-b"): per seed the scout,
/// G's tables, the same 176 trajectories at 0.237 (first 88), 0.474, 0.949 and 1.897 µs, and `pilot::pair` as the
/// pilot reads its levels -- rung 0 (0.949/1.897, 88), rung 1 (0.474/0.949 with 1.897, 88 and 176), rung 2
/// (0.237/0.474 with 0.949, 88) --; every look's read (x, se, ν, order refuted) printed, for an offline replay.
#[test]
#[ignore = "a measurement (LIMIT-C)"]
fn limit_c_pilot_dump() {
    use crate::runs::Ask;
    let path = std::env::var("ZLC_REQUEST").expect("ZLC_REQUEST");
    let seeds = std::env::var("ZLC_C_SEEDS").unwrap_or_else(|_| "0-0".into());
    let (a, b) = seeds.split_once('-').map(|(a, b)| (a.parse::<u64>().unwrap(), b.parse::<u64>().unwrap())).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let line: serde_json::Value = serde_json::from_str(&text).unwrap();
    let request = Request::from_native(&line).unwrap();
    let (setup, _) = Setup::of(&request).unwrap();
    let chain = Chain::of(&setup.atom);
    let duration = *request.times_us.last().unwrap();
    let at = |node: &Node, blocks: &[Vec<usize>]| memory(node, blocks, setup.hbar_over_mass);
    let g = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), given_model(&chain), None, duration, &at).unwrap().0;
    let (reported, _) = setup.reported(&g).unwrap();
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
    for seed in a..=b {
        let t0 = Instant::now();
        let runner = Runner::new(&setup, &schedule, seed, 2.0 * ladder.rungs[ladder.first]);
        let (tx, rx) = channel();
        let drain = std::thread::spawn(move || while rx.recv().is_ok() {});
        let mut outbox = Outbox::new(tx);
        let (scouted, _) = scout::scout(&runner, &g, &ladder, &mut outbox).unwrap();
        drop(outbox);
        drain.join().unwrap();
        let mut bought = g.clone();
        bought.buy(&scouted.walked).unwrap();
        let candidates = runner.candidates();
        let all: Vec<u64> = (0..176).collect();
        let half: Vec<u64> = (0..88).collect();
        let r1 = ladder.rungs[1];
        let (l1, _) = runner.run(&bought, &all, r1, Ask { points: &candidates, states: false });
        let (l0, _) = runner.run(&bought, &all, 2.0 * r1, Ask { points: &candidates, states: false });
        let (l00, _) = runner.run(&bought, &all, 4.0 * r1, Ask { points: &candidates, states: false });
        // LIMIT-G round 8 (ZLC_C_DEEP): rung 2 on all 176 and rung 3 (0.118 at PGC3D's ladder) on 88 besides.
        let deep = std::env::var("ZLC_C_DEEP").is_ok();
        let (l2, _) = runner.run(&bought, if deep { &all } else { &half }, 0.5 * r1, Ask { points: &candidates, states: false });
        let hm = setup.hbar_over_mass;
        let mut reads: Vec<(&str, pilot::PairRead)> = vec![
            ("r0/88", pilot::pair(hm, &schedule, &candidates, &l0[..88], &l00[..88], None).0),
            ("r1/88", pilot::pair(hm, &schedule, &candidates, &l1[..88], &l0[..88], Some(&l00[..88])).0),
            ("r1/176", pilot::pair(hm, &schedule, &candidates, &l1, &l0, Some(&l00)).0),
            ("r2/88", pilot::pair(hm, &schedule, &candidates, &l2[..88], &l1[..88], Some(&l0[..88])).0),
        ];
        if deep {
            reads.push(("r2/176", pilot::pair(hm, &schedule, &candidates, &l2, &l1, Some(&l0)).0));
            let (l3, _) = runner.run(&bought, &half, 0.25 * r1, Ask { points: &candidates, states: false });
            reads.push(("r3/88", pilot::pair(hm, &schedule, &candidates, &l3, &l2[..88], Some(&l1[..88])).0));
        }
        for (tag, r) in &reads {
            eprintln!("LIMITCP seed {seed} {tag} verdict {:?} looks {} times {}", r.verdict(), r.looks.len(), r.times.len());
            for (i, (l, x)) in r.looks.iter().zip(&r.reads).enumerate() {
                eprintln!("LIMITCPL {seed} {tag} {:?} {:.4} {:.4} {:.6e} {:.6e} {} {}", l.quantity, l.window[0], l.window[1], x.x, x.se, x.nu, r.not_asymptotic[i] as u8);
            }
        }
        eprintln!("LIMITCP seed {seed} done in {:.1} s", t0.elapsed().as_secs_f64());
    }
}

/// LIMIT_S part 2 (research): the given model of the measurements that run one (`-Upto` before `full`, the
/// Richardson): `ZLC_X_KEEP` the retained states ("0,1,...,7,25") or `chainK` the structure chain's K-th model; unset
/// the chain's first (G), as before.
fn given_model(chain: &Chain) -> motion_model::Retained {
    match std::env::var("ZLC_X_KEEP") {
        Ok(v) if v.starts_with("chain") => chain.models[v[5..].parse::<usize>().unwrap()].clone(),
        Ok(v) => motion_model::Retained { states: v.split(',').map(|x| x.trim().parse().unwrap()).collect() },
        Err(_) => chain.models[0].clone(),
    }
}

/// CHECK8 research (temporary, not for the product): the nodes of G and of the 32-state explicit model F at the states
/// G's own trajectories pass (`ZLC_K8_N` trajectories, default 8, at the ladder's first rung, their stored states) --
/// at the state's momentum and at rest --, written as JSON lines to `ZLC_K8_OUT` for an offline comparison of G, the
/// order beyond it and F's exact elimination at the frozen node (CHECK_8state_model_error.md §1). Each line: the
/// model ("G"/"F"), the state (t, r, κ, ψ), n, the beats (coordinates, value), the generator and the three gradients
/// per slot (n × n, re/im interleaved), the channels (class, axis, per component slot, value, gradients), the lift (G,
/// with its gradients), the frame diagonal, the state frames and waves, the classes' wave numbers.
#[test]
#[ignore = "a measurement (CHECK8)"]
fn check8_nodes() {
    use crate::runs::Ask;
    use motion_core::C64;
    use std::io::Write;
    let path = std::env::var("ZLC_REQUEST").expect("ZLC_REQUEST");
    let n_traj: u64 = std::env::var("ZLC_K8_N").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let per: usize = std::env::var("ZLC_K8_PER").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    let out = std::env::var("ZLC_K8_OUT").expect("ZLC_K8_OUT");
    let text = std::fs::read_to_string(&path).unwrap();
    let line: serde_json::Value = serde_json::from_str(&text).unwrap();
    let request = Request::from_native(&line).unwrap();
    let (setup, _) = Setup::of(&request).unwrap();
    let chain = Chain::of(&setup.atom);
    let duration = *request.times_us.last().unwrap();
    let at = |node: &Node, blocks: &[Vec<usize>]| memory(node, blocks, setup.hbar_over_mass);
    let g = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), chain.models[0].clone(), None, duration, &at).unwrap().0;
    let all = motion_model::Retained { states: (0..motion_atom::STATES).collect() };
    let f = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), all, None, duration, &at).unwrap().0;
    let (reported, _) = setup.reported(&g).unwrap();
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
    let runner = Runner::new(&setup, &schedule, SEED, 2.0 * ladder.rungs[ladder.first]);
    let numbers: Vec<u64> = (0..n_traj).collect();
    let tau = ladder.rungs[ladder.first];
    let (runs, _) = runner.run(&g, &numbers, tau, Ask { points: &[], states: true });
    let states = runner.walked_states(&g, &runs).unwrap();
    eprintln!("CHECK8 G {} states (split {}), F {} states; tau {tau}; {} walked states; G slots {}, F slots {}", g.retained().states.len(), g.split().split, f.retained().states.len(), states.len(), g.layout().beats.len(), f.layout().beats.len());
    // Up to `per` states a trajectory, spread over its walk.
    let mut chosen: Vec<&(u64, motion_step::State, f64)> = Vec::new();
    for k in 0..n_traj {
        let mine: Vec<_> = states.iter().filter(|s| s.0 == k).collect();
        if mine.is_empty() {
            continue;
        }
        for j in 0..per.min(mine.len()) {
            chosen.push(mine[(j * mine.len()) / per.min(mine.len())]);
        }
    }
    let cx = |v: &[C64]| -> serde_json::Value { serde_json::Value::Array(v.iter().flat_map(|z| [serde_json::json!(z.re), serde_json::json!(z.im)]).collect()) };
    let mut file = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    let making = motion_model::Making { lift: true, probes: motion_model::Probing::NONE };
    for (k, (number, s, _)) in chosen.iter().enumerate() {
        for (tag, m) in [("G", &g), ("F", &f)] {
            for (rest, kappa) in [(false, s.kappa), (true, [0.0; 3])] {
                let node = match m.point_node(s.r, kappa, s.t, making) {
                    Ok(n) => n,
                    Err(e) => {
                        eprintln!("CHECK8 {tag} node refused at state {k}: {e}");
                        continue;
                    }
                };
                let n = node.dimension();
                let slots = node.slots();
                let beats: Vec<serde_json::Value> = node.beats().iter().map(|b| serde_json::json!({"coordinates": b.coordinates, "value": b.value})).collect();
                let gen: Vec<serde_json::Value> = (0..slots).map(|sl| cx(node.generator(sl))).collect();
                let grad: Vec<Vec<serde_json::Value>> = (0..3).map(|i| (0..slots).map(|sl| cx(node.gradient(i, sl))).collect()).collect();
                let channels: Vec<serde_json::Value> = node
                    .channels()
                    .iter()
                    .map(|ch| serde_json::json!({"class": ch.class, "axis": ch.axis, "components": ch.components.iter().map(|p| serde_json::json!({"slot": p.slot, "value": cx(&p.value.data), "gradient": p.gradient.iter().map(|g| cx(&g.data)).collect::<Vec<_>>()})).collect::<Vec<_>>()}))
                    .collect();
                let lift = node.lift().map(|(v, gr)| serde_json::json!({"value": cx(v), "gradient": gr.iter().map(|g| cx(g)).collect::<Vec<_>>()}));
                let rec = serde_json::json!({
                    "k": k, "number": number, "model": tag, "rest": rest,
                    "t": s.t, "r": s.r, "kappa": kappa, "kappa_state": s.kappa, "psi": cx(&s.psi),
                    "n": n, "retained": m.retained().states, "split": m.split().split,
                    "beats": beats, "generator": gen, "gradient": grad, "channels": channels, "lift": lift,
                    "q": m.fold_plan().q, "frame_diagonal": m.frame_diagonal(), "state_frames": m.state_frames(),
                    "state_waves": m.state_waves(), "classes": m.classes().iter().map(|c| c.wave_number).collect::<Vec<_>>(),
                    "hbar_over_mass": setup.hbar_over_mass, "deviation": node.deviation(),
                });
                writeln!(file, "{rec}").unwrap();
            }
        }
    }
    // The point nodes' single-thread cost on these states (G, and F the dense next order would read each step).
    for (tag, m) in [("G", &g), ("F", &f)] {
        for lift in [false, true] {
            let mk = motion_model::Making { lift, probes: motion_model::Probing::NONE };
            let t0 = std::time::Instant::now();
            let mut calls = 0usize;
            let mut wsum = 0.0;
            for _ in 0..20 {
                for (_, s, _) in &chosen {
                    if let Ok(n) = m.point_node(s.r, s.kappa, s.t, mk) {
                        wsum += n.work().0;
                        calls += 1;
                    }
                }
            }
            eprintln!("CHECK8 cost {tag} lift {lift}: {:.1} µs a point node ({calls} calls), work {:.3e} a node", t0.elapsed().as_secs_f64() * 1e6 / calls.max(1) as f64, wsum / calls.max(1) as f64);
        }
    }
    eprintln!("CHECK8 wrote {} states to {out}", chosen.len());
}

/// CHECK8 §5: the sparse estimate's switches from the environment (`ZLC_K8_SPH`, `ZLC_K8_SPL`, `ZLC_K8_SPM`,
/// `ZLC_K8_SPNOJIA`), the parts' counters cleared, the estimate on.
fn sparse_config() {
    use motion_step::check8 as k8;
    use std::sync::atomic::Ordering::Relaxed;
    let h: f64 = std::env::var("ZLC_K8_SPH").ok().and_then(|x| x.parse().ok()).unwrap_or(0.0);
    k8::SP_H.store(h.to_bits(), Relaxed);
    k8::SP_LEVELS.store(std::env::var("ZLC_K8_SPL").ok().and_then(|x| x.parse().ok()).unwrap_or(1), Relaxed);
    k8::SP_ORDER.store(std::env::var("ZLC_K8_SPM").ok().and_then(|x| x.parse().ok()).unwrap_or(4), Relaxed);
    k8::SP_JIA.store(std::env::var("ZLC_K8_SPNOJIA").is_err(), Relaxed);
    k8::SP_EXPMV.store(std::env::var("ZLC_K8_SPX").is_ok(), Relaxed);
    for p in &k8::SP_PARTS {
        p.store(0, Relaxed);
    }
    for p in k8::SP_POINTS.iter().chain(k8::SP_OPS.iter()) {
        p.store(0, Relaxed);
    }
    k8::SP_FAILS.store(0, Relaxed);
    k8::SP_RECS.lock().unwrap().clear();
    k8::SP_ON.store(true, Relaxed);
}

/// CHECK8 §5: the points made and their parts' thread time per point.
fn sparse_report() -> (u64, u64, f64) {
    use motion_step::check8 as k8;
    use std::sync::atomic::Ordering::Relaxed;
    let (pj, py) = (k8::SP_POINTS[0].load(Relaxed), k8::SP_POINTS[1].load(Relaxed));
    let np = (pj + py).max(1) as f64;
    let part = |i: usize| k8::SP_PARTS[i].load(Relaxed) as f64 / 1e3;
    let total: f64 = (0..7).map(part).sum();
    let ops = k8::SP_OPS[0].load(Relaxed) as f64 / k8::SP_OPS[1].load(Relaxed).max(1) as f64;
    eprintln!(
        "CHECK8S points: jia {pj}, yi {py}; per point (µs, thread time): G's node {:.1}, F's node {:.1}, F's blocks {:.1}, G's L+LU {:.1}, steady {:.1}, eig of Λ_G {:.1} (per yi point {:.1}); readings+carries {:.1}; all {:.1}; S applications a steady {ops:.1}; fails {}; thread time all {:.3} s",
        part(0) / np,
        part(1) / np,
        part(2) / np,
        part(3) / np,
        part(4) / np,
        part(5) / np,
        part(5) / (py.max(1) as f64),
        part(6) / np,
        total / np,
        k8::SP_FAILS.load(Relaxed),
        total / 1e6
    );
    (pj, py, total / 1e6)
}

/// CHECK8 research (temporary): the order pair on the same trajectories (numbers, starts, random streams) of G at one
/// step: order 2 (the dense current order) and order 4 (one order more), `motion_step::check8`; with `ZLC_K8_PLAIN` G
/// itself too, with `ZLC_K8_F` the 32-state model F too. Per output and quantity the pair's difference and its paired
/// jackknife over the groups. `ZLC_K8_N` trajectories (default 32) from `ZLC_K8_FIRST`, `ZLC_K8_TAU` the step (the
/// largest rung at or below it); G with tables bought on a scout, as the pilot.
#[test]
#[ignore = "a measurement (CHECK8)"]
fn check8_pair() {
    use motion_stats::estimate_leaves;
    use crate::observe::observation;
    use crate::runs::Ask;
    let path = std::env::var("ZLC_REQUEST").expect("ZLC_REQUEST");
    let n: u64 = std::env::var("ZLC_K8_N").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let first: u64 = std::env::var("ZLC_K8_FIRST").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let want_tau: f64 = std::env::var("ZLC_K8_TAU").ok().and_then(|s| s.parse().ok()).unwrap_or(0.48);
    let text = std::fs::read_to_string(&path).unwrap();
    let line: serde_json::Value = serde_json::from_str(&text).unwrap();
    let request = Request::from_native(&line).unwrap();
    let (setup, _) = Setup::of(&request).unwrap();
    let chain = Chain::of(&setup.atom);
    let duration = *request.times_us.last().unwrap();
    let at = |node: &Node, blocks: &[Vec<usize>]| memory(node, blocks, setup.hbar_over_mass);
    let g = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), chain.models[0].clone(), None, duration, &at).unwrap().0;
    let all = motion_model::Retained { states: (0..motion_atom::STATES).collect() };
    let f = std::sync::Arc::new(Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), all, None, duration, &at).unwrap().0);
    motion_step::check8::install(f.clone(), setup.hbar_over_mass);
    let (reported, _) = setup.reported(&g).unwrap();
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
    let runner = Runner::new(&setup, &schedule, SEED, 2.0 * ladder.rungs[ladder.first]);
    let (tx, rx) = channel();
    let drain = std::thread::spawn(move || while rx.recv().is_ok() {});
    let mut outbox = Outbox::new(tx);
    let (scouted, _) = scout::scout(&runner, &g, &ladder, &mut outbox).unwrap();
    let mut bought = g.clone();
    bought.buy(&scouted.walked).unwrap();
    drop(outbox);
    drain.join().unwrap();
    let tau = ladder.rungs.iter().copied().filter(|&r| r <= want_tau * (1.0 + 1e-9)).fold(0.0_f64, f64::max);
    let numbers: Vec<u64> = (first..first + n).collect();
    eprintln!("CHECK8P G {} states split {} tables {}; tau {tau}; n {n} from {first}", g.retained().states.len(), g.split().split, bought.tables().is_some());
    let mut sets: Vec<(&str, Vec<(Trajectory, Outcome)>)> = Vec::new();
    let mut plan: Vec<(&str, u8)> = vec![("G", 0), ("O4", 4)];
    if std::env::var("ZLC_K8_NOO4").is_ok() {
        plan.pop();
    }
    let reading = std::env::var("ZLC_K8_READ").is_ok();
    motion_step::check8::K6.store(std::env::var("ZLC_K8_K6").is_ok(), std::sync::atomic::Ordering::Relaxed);
    if reading {
        plan = vec![("G", 10)];
    }
    // `ZLC_K8_SP` (CHECK_8state_model_error.md §5): G alone, the sparse frozen-point estimate on its own steps --
    // 甲 at every output, 乙 on a lattice of spacing `ZLC_K8_SPH` µs (0: none; < 0: the outputs) and `ZLC_K8_SPL` levels (h·2^l), the
    // order `ZLC_K8_SPM` (zero-frequency series, default 4; 0 the Riccati O4); `ZLC_K8_SPNOJIA` 乙 alone.
    let sp = std::env::var("ZLC_K8_SP").is_ok();
    if sp {
        plan = vec![("G", 0)];
        sparse_config();
    }
    if std::env::var("ZLC_K8_O2").is_ok() {
        plan.insert(1, ("O2", 2));
    }
    for (tag, order) in plan {
        motion_step::check8::set_order(order);
        motion_step::check8::CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        motion_step::check8::NS.store(0, std::sync::atomic::Ordering::Relaxed);
        motion_step::check8::SLIPS.store(0, std::sync::atomic::Ordering::Relaxed);
        let t0 = Instant::now();
        let (r, _) = runner.run(&bought, &numbers, tau, Ask { points: &[], states: false });
        let steps: u64 = r.iter().map(|(_, o)| o.steps).sum();
        let jumps: u64 = r.iter().map(|(_, o)| o.jumps).sum();
        let calls = motion_step::check8::CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let ns = motion_step::check8::NS.load(std::sync::atomic::Ordering::Relaxed);
        if order == 10 {
            rayon::broadcast(|_| motion_step::check8::flush());
            let calls = motion_step::check8::READ_CALLS.load(std::sync::atomic::Ordering::Relaxed);
            let part = |i: usize| motion_step::check8::READ_PARTS[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e3 / calls.max(1) as f64;
            eprintln!("CHECK8R reading: {calls} steps read, {:.1} µs each (thread time: F's node {:.1}, the series {:.1}, the carry {:.1}), {} failed", motion_step::check8::READ_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e3 / calls.max(1) as f64, part(0), part(1), part(2), motion_step::check8::READ_FAILS.load(std::sync::atomic::Ordering::Relaxed));
        }
        let fails = r.iter().filter(|(_, o)| matches!(o.fate, Fate::Failed { .. })).count();
        eprintln!("CHECK8P run {tag}: wall {:.2} s, {steps} steps, {jumps} jumps, {calls} rewrites ({:.1} µs each, thread time), {} slips, outside max {:.3e}, failed {fails}", t0.elapsed().as_secs_f64(), ns as f64 / 1e3 / calls.max(1) as f64, motion_step::check8::SLIPS.load(std::sync::atomic::Ordering::Relaxed), *motion_step::check8::OUTSIDE.lock().unwrap());
        sets.push((tag, r));
    }
    motion_step::check8::set_order(0);
    if sp {
        rayon::broadcast(|_| motion_step::check8::sparse_flush());
        motion_step::check8::SP_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        sparse_report();
        let mut recs = std::mem::take(&mut *motion_step::check8::SP_RECS.lock().unwrap());
        recs.sort_by(|a, b| a.traj.cmp(&b.traj).then(a.t.total_cmp(&b.t)).then(a.kind.cmp(&b.kind)));
        for r in &recs {
            let v: Vec<String> = r.dn.iter().map(|x| format!("{x:.5e}")).collect();
            eprintln!("K8SP {} {:.4} {} {}", r.traj, r.t, r.kind, v.join(" "));
        }
    }
    if std::env::var("ZLC_K8_F").is_ok() {
        let t0 = Instant::now();
        let (r, _) = runner.run(&f, &numbers, tau, Ask { points: &[], states: false });
        let steps: u64 = r.iter().map(|(_, o)| o.steps).sum();
        eprintln!("CHECK8P run F: wall {:.2} s, {steps} steps", t0.elapsed().as_secs_f64());
        sets.push(("F", r));
    }
    let groups = ((n as usize) + motion_core::units::GROUP - 1) / motion_core::units::GROUP;
    let initial = setup.initial();
    let context = &schedule.context;
    for k in 1..schedule.times.len() {
        let t = schedule.times[k];
        let est: Vec<_> = sets
            .iter()
            .map(|(_, r)| {
                let o: Vec<_> = r.iter().map(|x| { let mut ob = observation(&initial, &schedule, x, k); ob.group -= first as usize / motion_core::units::GROUP; ob }).collect();
                estimate_leaves(t, &o, groups, context)
            })
            .collect();
        let mut out = format!("CHECK8V t {t:.2}");
        let mut quantity = |name: &str, get: &dyn Fn(&motion_stats::Outputs) -> Option<f64>| {
            out += &format!(" | {name}");
            for (i, (e, _, _)) in est.iter().enumerate() {
                out += &format!(" {}={}", sets[i].0, get(e).map_or("-".into(), |v| format!("{v:.5e}")));
            }
            // every set against the first non-G one (O2): the paired difference and its jackknife
            let base = sets.iter().position(|s| s.0 == "G").unwrap();
            for (i, (e, l, _)) in est.iter().enumerate() {
                if i == base {
                    continue;
                }
                let (Some(v), Some(b)) = (get(e), get(&est[base].0)) else { continue };
                let leave: Option<Vec<f64>> = l.iter().zip(&est[base].1).map(|(a, bb)| Some(get(a)? - get(bb)?)).collect();
                let sp = leave.filter(|x| x.len() >= 2).map_or(f64::NAN, |x| motion_stats::jackknife(&x));
                out += &format!(" D{}={:.4e}±{:.2e}", sets[i].0, v - b, sp);
            }
        };
        quantity("loss", &|o| Some(o.loss.value));
        for s in 0..32usize {
            quantity(&format!("row{s}"), &|o| o.rows.get(s).map(|e| e.value));
        }
        quantity("Ttot", &|o| o.temperature_total.map(|e| e.value));
        for a in 0..3usize {
            quantity(&format!("T{a}"), &|o| o.temperature[a].map(|e| e.value));
            quantity(&format!("v{a}"), &|o| o.velocity[a].map(|e| e.value));
            quantity(&format!("a{a}"), &|o| o.push[a].map(|e| e.value));
        }
        eprintln!("{out}");
    }
    // The reading's populations: per output time and model the trajectory mean of (model − G's carried ρ) per state,
    // the jackknife over the groups.
    if reading {
        let recs = std::mem::take(&mut *motion_step::check8::READINGS.lock().unwrap());
        let mut times: Vec<f64> = recs.iter().map(|x| x.1).collect();
        times.sort_by(|a, b| a.total_cmp(b));
        times.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        let names = ["G", "O2", "O4", if std::env::var("ZLC_K8_K6").is_ok() { "O6" } else { "O4again" }];
        for &t in &times {
            let at: Vec<&(u64, f64, [[f64; 32]; 4])> = recs.iter().filter(|x| (x.1 - t).abs() < 1e-9).collect();
            let mut line = format!("K8READ t {t:.2} n {}", at.len());
            for m in 1..4 {
                let mut parts = Vec::new();
                for st in 0..32usize {
                    let diff = |x: &&(u64, f64, [[f64; 32]; 4])| x.2[m][st] - x.2[0][st];
                    let all: f64 = at.iter().map(diff).sum::<f64>() / at.len() as f64;
                    let mut leave = Vec::new();
                    for gidx in 0..groups {
                        let kept: Vec<f64> = at.iter().filter(|x| ((x.0 - first) as usize) / motion_core::units::GROUP != gidx).map(diff).collect();
                        if !kept.is_empty() {
                            leave.push(kept.iter().sum::<f64>() / kept.len() as f64);
                        }
                    }
                    let se = if leave.len() >= 2 { motion_stats::jackknife(&leave) } else { f64::NAN };
                    parts.push(format!("{all:.4e}±{se:.2e}"));
                }
                let g0: f64 = at.iter().map(|x| x.2[0][..8].iter().sum::<f64>()).sum::<f64>() / at.len() as f64;
                line += &format!(" | {} {} [ground share G {g0:.5}]", names[m], parts.join(" "));
            }
            eprintln!("{line}");
        }
    }
    // ZLC_K8_WIN="a,b": per quantity the mean over the outputs in [a, b] µs, each set against G, the jackknife over the
    // groups of the window means (the truth batches' estimator, LIMIT_T_truth_steps.md second part).
    if let Ok(win) = std::env::var("ZLC_K8_WIN") {
        let (a, b) = win.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
        let ks: Vec<usize> = (1..schedule.times.len()).filter(|&k| schedule.times[k] >= a && schedule.times[k] <= b).collect();
        let per: Vec<Vec<(motion_stats::Outputs, Vec<motion_stats::Outputs>)>> = sets
            .iter()
            .map(|(_, r)| {
                ks.iter()
                    .map(|&k| {
                        let o: Vec<_> = r.iter().map(|x| { let mut ob = observation(&initial, &schedule, x, k); ob.group -= first as usize / motion_core::units::GROUP; ob }).collect();
                        let (e, l, _) = estimate_leaves(schedule.times[k], &o, groups, context);
                        (e, l)
                    })
                    .collect()
            })
            .collect();
        let base = sets.iter().position(|s| s.0 == "G").unwrap();
        let mut names: Vec<(String, Box<dyn Fn(&motion_stats::Outputs) -> Option<f64>>)> = vec![("loss".into(), Box::new(|o| Some(o.loss.value))), ("Ttot".into(), Box::new(|o| o.temperature_total.map(|e| e.value)))];
        for x in 0..3usize {
            names.push((format!("T{x}"), Box::new(move |o| o.temperature[x].map(|e| e.value))));
        }
        for s in 0..32usize {
            names.push((format!("row{s}"), Box::new(move |o| o.rows.get(s).map(|e| e.value))));
        }
        for (name, get) in &names {
            let mean = |i: usize, leaf: Option<usize>| -> Option<f64> {
                let v: Option<Vec<f64>> = per[i].iter().map(|(e, l)| get(match leaf { None => e, Some(j) => &l[j] })).collect();
                v.map(|v| v.iter().sum::<f64>() / v.len() as f64)
            };
            let mut line = format!("K8WIN {a}-{b} {name}");
            for i in 0..sets.len() {
                line += &format!(" {}={}", sets[i].0, mean(i, None).map_or("-".into(), |v| format!("{v:.5e}")));
            }
            for i in 0..sets.len() {
                if i == base {
                    continue;
                }
                let (Some(v), Some(g0)) = (mean(i, None), mean(base, None)) else { continue };
                let nl = per[i][0].1.len();
                let leave: Option<Vec<f64>> = (0..nl).map(|j| Some(mean(i, Some(j))? - mean(base, Some(j))?)).collect();
                let sp = leave.filter(|x| x.len() >= 2).map_or(f64::NAN, |x| motion_stats::jackknife(&x));
                line += &format!(" D{}={:.4e}±{:.3e}", sets[i].0, v - g0, sp);
            }
            eprintln!("{line}");
        }
    }
}
