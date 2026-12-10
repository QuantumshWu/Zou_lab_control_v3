//! The measurement entry (a tool, tests only; run by `tools/motion_measure.ps1`): one request solved by `solve`, the
//! stage log (`motion_core::trace`) on standard error and a fixed summary on standard output.
//!
//! - `ZLC_REQUEST` a contract request's JSON file (`Request::from_native`, e.g. motion-solve/refs/requests/PGC3D_1ms.json).
//! - `ZLC_SEED` the runs' seed (another draw of the same request; default the solve's `SEED`).
//! - `ZLC_DUMP` a file the result's shown numbers and accounts are written to (JSON, `dump`).
//! - `ZLC_TRACE=0` the stage log off (the summary's `digest` shows it changes no result).
//!
//! **The step's parts** (`motion_core::parts`, always on in the product, no switch): after the solve, `[parts]` lines
//! on standard error -- the main thread's core clock at the start and the end, then per class of step (reading or
//! not × the efficiency class of the core it ended on; the head line names each class's logical processors) its
//! steps and per part `calls  calls/step  µs/step  ticks/step` (the time-stamp counter's ticks), a part's rows its
//! table's names; "outside" the rows of a trajectory outside its steps, per trajectory. Totals: "loop: advance
//! (whole)" is the step with its trajectory-loop rows, "loop: the step's attempt (whole)" the step itself; the node's
//! stages ("lean node D…", "lifted node D…") lie inside "node: table lookup". Cycles are µs × the core's clock: read
//! them on one pinned core (`fates` below); with many threads the clock moves with the load (TIME_app_pgc3d.md §5).
//! The probes cost about 1.3 % of a step, about 2600 cycles (TIME_app_pgc3d.md §8).
//!
//! The summary, one `summary <key> <value>` a line: the counts first (the stage log's levels and steps, the stages'
//! counted work, the tightest looks) -- regression numbers that do not move with the machine's load --, then the
//! times (wall and process CPU seconds per stage, the peak memory); `digest` a hash of the result's numbers.

use super::*;
use motion_stats::Quantity;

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
    fn print(&self) {
        // On its own line: the test harness leaves "test measure::measure ... " open before it.
        println!();
        for (k, v) in self.counts.iter().chain(&self.times) {
            println!("summary {k} {v}");
        }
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
    s.estimated_errors.iter().for_each(|x| f(x.unwrap_or(f64::NAN)));
    s.loss_probability.iter().for_each(|&x| f(x));
    s.temperature_uk.iter().flatten().for_each(|x| f(x.unwrap_or(f64::NAN)));
    s.temperature_total_uk.iter().for_each(|x| f(x.unwrap_or(f64::NAN)));
    f(s.time_step_us);
    f(s.trajectories as f64);
    s.beyond.iter().for_each(|&k| f(k as f64));
    format!("{h:016x}")
}

/// The ledger's tightest looks, as the summary shows them.
fn tightest(ledger: &motion_stats::Ledger, summary: &mut Summary) {
    for (rank, (i, ratio)) in ledger.tightest(3).into_iter().enumerate() {
        let l = &ledger.looks()[i];
        let name = match l.quantity {
            Quantity::Row(s) => format!("row{s}"),
            q => format!("{q:?}").to_lowercase(),
        };
        summary.count(&format!("product.tight{}", rank + 1), format!("{name}@{}:{ratio:.3}", l.output));
    }
}

/// Per kind of quantity (the rows, the loss, T) its look farthest from its target: the whole
/// account √(A² + c² + S²) over the target, as the stop reads it, with its parts A, c, S over the target and the SE and ν
/// read; then the ledger's flags and the result's notes -- what an acceptance reads beside the digest.
fn by_kind(s: &Solution, summary: &mut Summary) {
    let ledger = &s.approximations;
    let kind = |q: Quantity| match q {
        Quantity::Row(_) => "rows",
        Quantity::Loss => "loss",
        Quantity::Temperature => "temperature",
        Quantity::Group(_) => "groups",
    };
    // The loss is reported (`Ledger::reported`), its looks read beside the ones under a target.
    let looks: Vec<&motion_stats::Look> = ledger.looks().iter().chain(&ledger.reported).collect();
    for name in ["rows", "loss", "temperature"] {
        let of = |i: &usize| kind(looks[*i].quantity) == name;
        // A look with no number (unread, or no estimate) is the hints' (below), not the farthest.
        let whole = (0..looks.len())
            .filter(of)
            .map(|i| (i, looks[i].account.total() / looks[i].account.target))
            .filter(|(_, w)| w.is_finite())
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, w)) = whole {
            let l = looks[i];
            let a = l.account;
            summary.count(
                &format!("kind.{name}"),
                format!("{w:.3}@out{}_A_{:.3}_c_{:.3}_S_{:.3}_se_{:.3e}_nu_{}", l.output, a.model / a.target, a.step / a.target, a.statistics / a.target, l.read.se, l.read.nu),
            );
        }
    }
    if let Some(f) = &ledger.flagged {
        summary.count("flagged", f.replace(' ', "_"));
    }
    for (k, hint) in ledger.hints.iter().enumerate() {
        summary.count(&format!("hint{k}"), hint.replace(' ', "_"));
    }
    for (k, note) in s.notes.iter().enumerate() {
        summary.count(&format!("note{k}"), note.replace(' ', "_"));
    }
}

/// The result's shown numbers and their accounts as JSON (`ZLC_DUMP`): per output the time, the rows P (held and in
/// each state), the loss, the shown error, the rows' largest A (the ledger's, model error and strict part; null where no
/// row is booked), T per axis and total with their errors -- what a comparison of two engines reads.
fn dump(s: &Solution, times: &[f64], file: &str) {
    let opt = |x: Option<f64>| x.map_or("null".to_string(), |v| format!("{v:e}"));
    let list = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(",");
    let mut rows_a: Vec<Option<f64>> = vec![None; s.populations.len()];
    for l in s.approximations.looks().iter().filter(|l| matches!(l.quantity, Quantity::Row(_))) {
        if let Some(a) = rows_a.get_mut(l.output) {
            *a = Some(a.map_or(l.account.model, |x: f64| x.max(l.account.model)));
        }
    }
    let mut out = String::from("{\"outputs\":[");
    for k in 0..s.populations.len() {
        if k > 0 {
            out.push(',');
        }
        out += &format!(
            "{{\"t\":{:e},\"P\":[{}],\"loss\":{:e},\"error\":{},\"rows_A\":{},\"T\":[{}],\"T_total\":{},\"T_total_err\":{}}}",
            times.get(k).copied().unwrap_or(f64::NAN),
            list(&s.populations[k]),
            s.loss_probability[k],
            opt(s.estimated_errors[k]),
            opt(rows_a[k]),
            s.temperature_uk[k].iter().map(|x| opt(*x)).collect::<Vec<_>>().join(","),
            opt(s.temperature_total_uk[k]),
            opt(s.temperature_total_errors_uk[k])
        );
    }
    out += &format!("],\"tau\":{:e},\"trajectories\":{}}}", s.time_step_us, s.trajectories);
    std::fs::write(file, out).unwrap_or_else(|e| panic!("{file}: {e}"));
}

/// The counts the stage log's lines say (the log's own words: tests only): per pilot level read rung/pairs:verdict and
/// the steps run at its τ and 2τ (a level's reused runs counted again), the scout's steps, and the product's last
/// line's trajectories, all and new.
fn from_the_log(lines: &[String], summary: &mut Summary) {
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
    summary.count("scout.steps_tau_and_2tau", scout);
    if let Some((all, new)) = product {
        summary.count("product.all", all);
        summary.count("product.new", new);
    }
}

#[test]
#[ignore = "a measurement, run by tools/motion_measure.ps1"]
fn measure() {
    let path = std::env::var("ZLC_REQUEST").expect("ZLC_REQUEST");
    let seed = std::env::var("ZLC_SEED").ok().map(|x| x.parse::<u64>().expect("ZLC_SEED: an integer")).unwrap_or(SEED);
    let begun = Instant::now();
    // The pilot's level lines, the scout's and the product's, kept for the summary's counts.
    let levels: std::sync::Arc<std::sync::Mutex<Vec<String>>> = Default::default();
    if std::env::var("ZLC_TRACE").as_deref() != Ok("0") {
        // Each line with the seconds since the start and the process's CPU seconds so far (all threads): the CPU
        // between two lines is what the stretch between them spent, in the trajectories or outside them.
        let kept = levels.clone();
        motion_core::trace::set_sink(Some(Box::new(move |line| {
            if (line.starts_with("[pilot] rung ") && line.contains(" pairs (")) || line.starts_with("[scout] τ ") || line.starts_with("[product] ") {
                kept.lock().unwrap().push(line.to_string());
            }
            eprintln!("{:7.1} s {:8.2} cpu  {line}", begun.elapsed().as_secs_f64(), cpu_seconds())
        })));
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let line: serde_json::Value = serde_json::from_str(&text).unwrap();
    let request = Request::from_native(&line).unwrap_or_else(|e| panic!("refused: {e}"));
    let threads = crate::threads::workers();
    let mut summary = Summary::default();
    summary.count("threads", threads);
    summary.count("outputs", request.times_us.len());
    summary.count("length_us", request.times_us.last().unwrap());
    summary.count("seed", seed);

    // The step's parts (`motion_core::parts`): the table emptied, the counter's rate and the main thread's clock.
    let _ = motion_core::parts::take();
    let (rate, clock) = (motion_core::parts::ticks_per_us(), motion_core::parts::core_ghz());
    let cpu = cpu_seconds();
    // Each stage's wall and process CPU, summed over its stretches.
    let mut stages: Vec<(String, f64, f64)> = Vec::new();
    let mut last: Option<(String, Instant, f64)> = None;
    let close = |last: &mut Option<(String, Instant, f64)>, stages: &mut Vec<(String, f64, f64)>| {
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
    let result = solve_seeded(&request, seed, &mut |message| {
        if let Message::Stage(stage) = message {
            let name = format!("{stage:?}").split([' ', '{']).next().unwrap_or("").to_lowercase();
            if last.as_ref().is_none_or(|l| l.0 != name) {
                close(&mut last, &mut stages);
                last = Some((name, Instant::now(), cpu_seconds()));
            }
        }
    });
    close(&mut last, &mut stages);
    eprintln!("[parts] solve: main thread's core clock {clock:.3} GHz at the start, {:.3} GHz at the end", motion_core::parts::core_ghz());
    eprint!("{}", motion_core::parts::take().report("solve", rate));
    match result {
        Ok(s) => {
            summary.count("pilot.tau_us", s.time_step_us);
            summary.count("product.trajectories", s.trajectories);
            summary.count("product.beyond", s.beyond.len());
            for (stage, work) in &s.record.stage_work {
                summary.count(&format!("work.{stage}"), format!("{work:.4e}"));
            }
            tightest(&s.approximations, &mut summary);
            by_kind(&s, &mut summary);
            from_the_log(&levels.lock().unwrap(), &mut summary);
            summary.count("digest", digest(&s));
            if let Ok(file) = std::env::var("ZLC_DUMP") {
                dump(&s, &request.times_us, &file);
            }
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
    summary.time("all.wall_s", begun.elapsed().as_secs_f64());
    summary.time("all.cpu_s", cpu_seconds() - cpu);
    summary.time("peak_gb", memory_gb().1);
    summary.print();
}

/// The temperatures of the same trajectories at three steps (a tool, tests only; STEPERR_criteria §9): the solve's own
/// setup, G, schedule, ladder, scout and bought tables for the request, then the numbers of `ZLC_GROUPS` whole groups
/// run at the ladder's rungs 1 and 0 and at twice rung 0 (τ/2, τ, 2τ of the first rung), the same paths and starts
/// (common random numbers), read at the outputs with their windows as the solve's runs. Per output and per T_x, T_y,
/// T_z, T: the three values and the paired differences T(τ) − T(τ/2), T(2τ) − T(τ) with their jackknife SE over the
/// groups, written to `ZLC_AXES` as a table.
#[test]
#[ignore = "a measurement, run by TIME_work steperr s23_axes.ps1"]
fn axes() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let path = var("ZLC_REQUEST");
    let seed = std::env::var("ZLC_SEED").ok().map(|x| x.parse::<u64>().unwrap()).unwrap_or(SEED);
    let groups: usize = var("ZLC_GROUPS").parse().unwrap();
    let out = var("ZLC_AXES");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let request = Request::from_native(&serde_json::from_str(&text).unwrap()).unwrap_or_else(|e| panic!("refused: {e}"));
    let begun = Instant::now();
    threads::pool().install(|| {
        let (setup, _) = Setup::of(&request).unwrap();
        let duration = *request.times_us.last().unwrap();
        let mut g = build_g(&setup, duration).unwrap();
        let (reported, _) = setup.reported(&g).unwrap();
        let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass, setup.atom.recoil_wave_number().expect("the atom has the D2 line"));
        let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
        let runner = Runner::new(&setup, &schedule, seed, 2.0 * ladder.rungs[ladder.first]);
        let _ = g.buy(&motion_model::Walked::bound(g.reach().kappa_escape));
        let (tx, _rx) = channel();
        let mut outbox = Outbox::new(0, tx, Default::default());
        let (scouted, _) = scout::scout(&runner, &g, &ladder, &mut outbox).unwrap();
        let mut model = g;
        model.buy(&scouted.walked).unwrap();
        let numbers = crate::runs::numbers_of_groups(0, groups);
        let taus = [ladder.rungs[1], ladder.rungs[0], 2.0 * ladder.rungs[0]];
        eprintln!("rungs {:?} first {}; taus {taus:?}; {} trajectories; ready at {:.1} s", ladder.rungs.iter().take(4).collect::<Vec<_>>(), ladder.first, numbers.len(), begun.elapsed().as_secs_f64());
        let tallies: Vec<crate::tally::Tally> = taus
            .iter()
            .map(|&tau| {
                let mut tally = crate::tally::Tally::of_schedule(&schedule, setup.initial());
                let (runs, _) = runner.run(&model, &numbers, tau);
                tally.add(runs);
                eprintln!("τ {tau} run at {:.1} s", begun.elapsed().as_secs_f64());
                tally
            })
            .collect();
        use motion_stats::Outputs;
        let pick = |o: &Outputs, q: usize| if q < 3 { o.temperature[q].map(|e| e.value) } else { o.temperature_total.map(|e| e.value) };
        let mut lines = vec!["t\tq\tT_half\tT_tau\tT_2tau\td_lo\tse_lo\td_hi\tse_hi".to_string()];
        for &t in schedule.stops.iter().filter(|&&t| t > 0.0) {
            let read: Vec<(Outputs, Vec<Outputs>)> = tallies.iter().map(|y| { let (o, l, _) = y.leaves(t, &schedule.context); (o, l) }).collect();
            for q in 0..4 {
                let v: Vec<Option<f64>> = read.iter().map(|(o, _)| pick(o, q)).collect();
                let diff = |a: usize, b: usize| -> (f64, f64) {
                    let (Some(x), Some(y)) = (v[a], v[b]) else { return (f64::NAN, f64::NAN) };
                    let parts: Vec<f64> = read[a].1.iter().zip(&read[b].1).filter_map(|(la, lb)| Some(pick(la, q)? - pick(lb, q)?)).collect();
                    let k = parts.len() as f64;
                    let mean = parts.iter().sum::<f64>() / k;
                    let se = ((k - 1.0) / k * parts.iter().map(|p| (p - mean) * (p - mean)).sum::<f64>()).sqrt();
                    (x - y, se)
                };
                let (lo, slo) = diff(1, 0);
                let (hi, shi) = diff(2, 1);
                let f = |x: Option<f64>| x.map_or("NaN".to_string(), |x| format!("{x:.4}"));
                lines.push(format!("{t}\t{}\t{}\t{}\t{}\t{lo:.4}\t{slo:.4}\t{hi:.4}\t{shi:.4}", ["Tx", "Ty", "Tz", "T"][q], f(v[0]), f(v[1]), f(v[2])));
            }
        }
        std::fs::write(&out, lines.join("\n") + "\n").unwrap();
        eprintln!("written to {out} at {:.1} s", begun.elapsed().as_secs_f64());
    });
}

/// The fates of numbered trajectories (a tool, tests only): the solve's own setup, G, schedule, ladder, scout and
/// bought tables for the request, then the trajectories of the numbers `ZLC_NUMBERS` ("a..b") run on the ladder's
/// rung `ZLC_RUNG` to `ZLC_END` µs (default the run's end), their fates written to `ZLC_FATES` as
/// `i fate t steps refused jumps` lines. The same number and seed is the same trajectory with common random numbers at
/// any rung or in any binary -- what a paired comparison of one change reads. `ZLC_STOPS=1` reads at the request's
/// outputs up to the end, `ZLC_WINDOWS=1` with the request's windows as the pilot's runs keep them; by default nothing
/// is read, which changes no fate (readings are bystanders). `ZLC_FATES_THREADS` the trajectories' threads (default
/// the solve's pool). On standard error the trajectories' parts (the module documentation's `[parts]` table):
/// `ZLC_FATES_THREADS=1` with the process pinned to one fast core (affinity mask 2) gives a step's parts on one core,
/// its cycles µs × the clock printed beside them.
#[test]
#[ignore = "a measurement, run by REL8_work r8_run.ps1"]
fn fates() {
    use motion_core::units::GROUP;
    use motion_stats::draw_group;
    use motion_step::Reads;
    use rayon::prelude::*;
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let path = var("ZLC_REQUEST");
    let seed = std::env::var("ZLC_SEED").ok().map(|x| x.parse::<u64>().unwrap()).unwrap_or(SEED);
    let rung: usize = var("ZLC_RUNG").parse().unwrap();
    let (from, to) = {
        let s = var("ZLC_NUMBERS");
        let (a, b) = s.split_once("..").expect("ZLC_NUMBERS a..b");
        (a.parse::<u64>().unwrap(), b.parse::<u64>().unwrap())
    };
    let out = var("ZLC_FATES");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let request = Request::from_native(&serde_json::from_str(&text).unwrap()).unwrap_or_else(|e| panic!("refused: {e}"));
    let begun = Instant::now();
    threads::pool().install(|| {
        let (setup, _) = Setup::of(&request).unwrap();
        let duration = *request.times_us.last().unwrap();
        let mut g = build_g(&setup, duration).unwrap();
        let (reported, _) = setup.reported(&g).unwrap();
        let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass, setup.atom.recoil_wave_number().expect("the atom has the D2 line"));
        let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
        let runner = Runner::new(&setup, &schedule, seed, 2.0 * ladder.rungs[ladder.first]);
        let _ = g.buy(&motion_model::Walked::bound(g.reach().kappa_escape));
        let (tx, _rx) = channel();
        let mut outbox = Outbox::new(0, tx, Default::default());
        let (scouted, _) = scout::scout(&runner, &g, &ladder, &mut outbox).unwrap();
        let mut model = g;
        model.buy(&scouted.walked).unwrap();
        let end = std::env::var("ZLC_END").ok().map(|x| x.parse::<f64>().unwrap()).unwrap_or(schedule.end);
        let stops: Vec<f64> = if std::env::var("ZLC_STOPS").as_deref() == Ok("1") { schedule.stops.iter().copied().filter(|&s| s > 0.0 && s <= end).collect() } else { Vec::new() };
        let tau = ladder.rungs[rung];
        eprintln!("rungs {:?} first {}; rung {rung} τ {tau} µs; lattice {} µs; end {end} µs; numbers {from}..{to}; tolerance {:e}; ready at {:.1} s", ladder.rungs.iter().take(6).collect::<Vec<_>>(), ladder.first, runner.lattice, motion_core::units::KERNEL_TOLERANCE, begun.elapsed().as_secs_f64());
        let components = setup.components();
        let groups: Vec<u64> = (from / GROUP as u64..to.div_ceil(GROUP as u64)).collect();
        let starts: Vec<(u64, Vec<motion_stats::Start>)> = groups.par_iter().map(|&g| (g, draw_group(seed, g, &components, setup.temperature_uk, setup.hbar_over_mass).0)).collect();
        let start = |n: u64| starts.iter().find(|(g, _)| *g == n / GROUP as u64).unwrap().1[(n % GROUP as u64) as usize];
        // The solve's own window table where `ZLC_WINDOWS=1` (the runs' as the pilot's), else none.
        let reads = if std::env::var("ZLC_WINDOWS").as_deref() == Ok("1") { schedule.reads.clone() } else { Reads::default() };
        // The parts of these trajectories alone (the scout's emptied).
        let _ = motion_core::parts::take();
        let (rate, clock) = (motion_core::parts::ticks_per_us(), motion_core::parts::core_ghz());
        let (w0, c0) = (Instant::now(), cpu_seconds());
        let threads = std::env::var("ZLC_FATES_THREADS").ok().map(|x| x.parse::<usize>().expect("ZLC_FATES_THREADS a count"));
        let run_all = || -> Vec<String> {
            (from..to)
                .into_par_iter()
                .map(|n| {
                    let t = Trajectory { start: start(n), seed, lattice: runner.lattice, end };
                    let o = t.run(&model, tau, &stops, &reads);
                    let (fate, at) = match &o.fate {
                        Fate::Held => ("held", end),
                        Fate::Lost { t } => ("lost", *t),
                        Fate::Unresolved { t } => ("unresolved", *t),
                        Fate::Failed { t, .. } => ("failed", *t),
                    };
                    format!("{n}\t{fate}\t{at:.6}\t{}\t{}\t{}", o.steps, o.refused, o.jumps)
                })
                .collect()
        };
        let lines = match threads {
            Some(k) => rayon::ThreadPoolBuilder::new().num_threads(k).build().expect("the fates' pool").install(run_all),
            None => run_all(),
        };
        let (w1, c1) = (w0.elapsed().as_secs_f64(), cpu_seconds() - c0);
        let taken = motion_core::parts::take();
        eprintln!("[parts] fates: wall {w1:.3} s, process CPU {c1:.3} s; main thread's core clock {clock:.3} GHz before, {:.3} GHz after; stops {}; windows {}", motion_core::parts::core_ghz(), stops.len(), reads.windows.len());
        eprint!("{}", taken.report("fates", rate));
        std::fs::write(&out, format!("i\tfate\tt\tsteps\trefused\tjumps\n{}\n", lines.join("\n"))).unwrap();
        eprintln!("{} trajectories written to {out} at {:.1} s", lines.len(), begun.elapsed().as_secs_f64());
    });
}

/// A batch's measurement (a tool, tests only): the requests named in `ZLC_REQUESTS` (paths, `;` between) solved as one
/// batch (`solve_batch`), or one after another where `ZLC_SERIAL=1` (`solve`, the same process and pool). Per point
/// its trajectories, step, digest, the seconds from the start to its end, its stages' seconds and counted work; then
/// the whole wall and process CPU.
/// `ZLC_TRACE=1` the stage log to standard error (the points' lines interleaved).
#[test]
#[ignore = "a measurement"]
fn batch() {
    let paths: Vec<String> = std::env::var("ZLC_REQUESTS").expect("ZLC_REQUESTS").split(';').map(str::to_string).collect();
    let requests: Vec<Request> = paths
        .iter()
        .map(|path| {
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
            Request::from_native(&serde_json::from_str(&text).unwrap()).unwrap_or_else(|e| panic!("refused: {e}"))
        })
        .collect();
    let serial = std::env::var("ZLC_SERIAL").as_deref() == Ok("1");
    let (begun, cpu) = (Instant::now(), cpu_seconds());
    if std::env::var("ZLC_TRACE").as_deref() == Ok("1") {
        motion_core::trace::set_sink(Some(motion_core::trace::to_stderr()));
    }
    let mut ended: Vec<Option<(Result<Solution, String>, f64)>> = (0..requests.len()).map(|_| None).collect();
    if serial {
        for (point, request) in requests.iter().enumerate() {
            ended[point] = Some((solve(request, &mut |_| {}), begun.elapsed().as_secs_f64()));
        }
    } else {
        crate::solve_batch(&requests, &mut |point, event| {
            if let crate::Event::Ended(result) = event {
                ended[point] = Some((result, begun.elapsed().as_secs_f64()));
            }
        });
    }
    let (wall, cpu) = (begun.elapsed().as_secs_f64(), cpu_seconds() - cpu);
    println!();
    for (path, end) in paths.iter().zip(&ended) {
        let name = std::path::Path::new(path).file_stem().unwrap().to_string_lossy();
        match end.as_ref().expect("every point ends") {
            (Ok(s), at) => {
                let stages: Vec<String> = s.record.stage_times_ms.iter().map(|(k, ms)| format!("{k}={:.2}", ms * 1e-3)).collect();
                let work: Vec<String> = s.record.stage_work.iter().map(|(k, w)| format!("{k}={w:e}")).collect();
                println!("point {name} trajectories {} tau_us {} digest {} ended_s {at:.2} stages_s {} work {}", s.trajectories, s.time_step_us, digest(s), stages.join(","), work.join(","))
            }
            (Err(e), at) => println!("point {name} refused {} ended_s {at:.2}", e.replace(' ', "_")),
        }
    }
    println!("batch points {} serial {serial} threads {} wall_s {wall:.2} cpu_s {cpu:.2} peak_gb {:.2}", requests.len(), crate::threads::workers(), memory_gb().0);
}
