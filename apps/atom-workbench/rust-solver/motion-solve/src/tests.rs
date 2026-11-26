use super::*;
use crate::testkit::{outcome, trajectory};
use motion_atom::testing;
use std::time::Instant;

#[test]
fn all_failed_before_the_first_output_is_refused_with_the_reasons() {
    let trap = motion_atom::Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0; 3] };
    let s = Schedule::new(&[0.0, 1.0], &trap, 1e-3);
    let failed = |reason: &str| (trajectory(0, s.end), outcome(Fate::Failed { t: 0.5, reason: reason.into() }, vec![], 0.0, 0, 0.0));
    let e = refuse_if_all_failed(&[failed("a"), failed("b"), failed("a")], &s).unwrap_err();
    assert!(e.contains("a；b"));
    let held = (trajectory(8, s.end), outcome(Fate::Held, vec![], 0.0, 0, 0.0));
    assert!(refuse_if_all_failed(&[failed("a"), held.clone()], &s).is_ok());
    assert_eq!(failures(&[held.clone()]), None);
    assert!(failures(&[failed("a"), held]).unwrap().starts_with("1 条"));
}

#[test]
#[ignore = "waits for motion_atom::testing::scene"]
fn the_cache_key_drops_the_times() {
    let a = testing::scene("two-level-rest");
    let mut b = a.clone();
    b.times_us = vec![0.0, 7.0];
    assert_eq!(key(&a), key(&b));
}

#[test]
#[ignore = "waits for motion_atom, motion_model, motion_step and motion_select"]
fn the_same_request_solves_bit_for_bit_the_same() {
    let r = testing::scene("two-level-rest");
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let x = solve(&r, &mut |m| a.push(format!("{m:?}"))).unwrap();
    let y = solve(&r, &mut |m| b.push(format!("{m:?}"))).unwrap();
    assert_eq!(x.populations, y.populations);
    assert_eq!(x.temperature_uk, y.temperature_uk);
    assert!(a.iter().any(|m| m.contains("Product")));
}

/// The end-to-end report of one scene (a measurement, ignored): `ZLC_REQUEST` a contract request's JSON file, read by
/// `Request::from_native` (the app's own configurations, e.g. motion/refs/requests/PGC3D_1ms.json), else `ZLC_SCENE`
/// the testing scene; `ZLC_US` the run's length (µs), `ZLC_SAMPLES` the outputs, each overriding the request's. Prints the messages with their times, P, τ, the trajectories, the last
/// output's readings with their accounts (A, c, S, E, target), the beyond outputs, the stages' times and work.
#[test]
#[ignore = "an end-to-end measurement, run by name"]
fn report() {
    let (scene, mut r) = match std::env::var("ZLC_REQUEST") {
        Ok(path) => {
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let line: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
            (path, Request::from_native(&line).unwrap_or_else(|e| panic!("refused: {e}")))
        }
        Err(_) => {
            let scene = std::env::var("ZLC_SCENE").unwrap_or_else(|_| "two-level-rest".into());
            let request = testing::scene(&scene);
            (scene, request)
        }
    };
    let length: f64 = std::env::var("ZLC_US").ok().and_then(|x| x.parse().ok()).unwrap_or(*r.times_us.last().unwrap());
    let samples: usize = std::env::var("ZLC_SAMPLES").ok().and_then(|x| x.parse().ok()).unwrap_or(r.times_us.len());
    r.times_us = (0..samples).map(|i| length * i as f64 / (samples - 1) as f64).collect();
    let start = Instant::now();
    let mut log = Vec::new();
    let result = solve(&r, &mut |m| {
        let what = match &m {
            Message::Stage(s) => format!("{s:?}"),
            Message::Checkpoint(s, left) => format!("Checkpoint({} trajectories, left {left:?} ms)", s.trajectories),
        };
        let line = format!("{:9.1} ms  {what}", start.elapsed().as_secs_f64() * 1e3);
        eprintln!("  {line}");
        log.push(line);
    });
    println!("== {scene}: {length} µs, {samples} outputs, {:.1} s", start.elapsed().as_secs_f64());
    for line in &log {
        println!("  {line}");
    }
    let s = match result {
        Ok(s) => s,
        Err(e) => {
            println!("  Err: {e}");
            return;
        }
    };
    let k = s.populations.len() - 1;
    println!("  P: {} states {:?}; τ = {} µs; trajectories {}", s.record.slow_set.len(), s.record.slow_set, s.time_step_us, s.trajectories);
    println!("  method: {}", s.method);
    println!("  last: loss {:.5}, T {:?} total {:.4} µK, push {:?}, v {:?}", s.loss_probability[k], s.temperature_uk[k], s.temperature_total_uk[k], s.push[k], s.mean_velocity_mps[k]);
    let top: Vec<String> = s.populations[k].iter().enumerate().filter(|(_, p)| **p > 1e-3).map(|(i, p)| format!("{i}:{p:.4}")).collect();
    println!("  rows: {}", top.join(" "));
    for look in s.approximations.looks().iter().filter(|l| l.output == k) {
        if matches!(look.quantity, motion_stats::Quantity::Row(i) if s.populations[k][i] < 1e-3) {
            continue;
        }
        let a = look.account;
        println!("  {:?}: A {:.3e} c {:.3e} S {:.3e} E {:.3e} / target {:.3e}", look.quantity, a.model, a.step, a.statistics, a.total(), a.target);
    }
    for out in 1..=k {
        let worst = s.approximations.looks().iter().filter(|l| l.output == out).max_by(|a, b| (a.account.total() / a.account.target).total_cmp(&(b.account.total() / b.account.target)));
        if let Some(l) = worst {
            println!("  output {out} worst: {:?} E/target {:.3}", l.quantity, l.account.total() / l.account.target);
        }
    }
    println!("  beyond {:?}; reason {:?}; flagged {:?}", s.beyond, s.reason, s.approximations.flagged);
    println!("  times (ms) {:?}", s.record.stage_times_ms);
    println!("  work {:?}", s.record.stage_work);
    for n in &s.notes {
        println!("  note: {n}");
    }
}

/// The process's CPU seconds so far (kernel + user, all threads): `GetProcessTimes` (a measurement's own reader).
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

/// The process's committed memory and its peak (GB; what a job's memory cap counts): `K32GetProcessMemoryInfo`
/// (a measurement's own reader).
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
    let _ = (c.peak, c.working);
    (c.rest[4] as f64 / 1e9, c.rest[5] as f64 / 1e9)
}
#[cfg(not(windows))]
fn memory_gb() -> (f64, f64) {
    (f64::NAN, f64::NAN)
}

/// One stage's trajectories: count, steps per trajectory (least, mean, most), total steps, jumps.
fn steps_line(runs: &[(Trajectory, Outcome)]) -> String {
    let steps: Vec<u64> = runs.iter().map(|(_, o)| o.steps).collect();
    let total: u64 = steps.iter().sum();
    let jumps: u64 = runs.iter().map(|(_, o)| o.jumps).sum();
    let n = runs.len().max(1) as f64;
    format!(
        "trajectories {}, steps per trajectory {} / {:.1} / {}, total steps {total}, jumps {jumps} ({:.2} a trajectory)",
        runs.len(),
        steps.iter().min().copied().unwrap_or(0),
        total as f64 / n,
        steps.iter().max().copied().unwrap_or(0),
        jumps as f64 / n
    )
}

/// The product run's stages on a model named outright, the selection skipped (a measurement, ignored): `ZLC_REQUEST` a
/// contract request's JSON file (PGC3D_1ms), `ZLC_US` its length if given (`RAYON_NUM_THREADS=1` for one thread); the model is the structural chain's first,
/// G (for PGC3D the 8 ground states), given by `Choice::given` (motion-select's feature `testing`, tests only), so no
/// accounts A and no recheck. `ZLC_STAGES` = scout | probe | pilot | product | product_given: the stages run, in order,
/// up to that one (probe: the step probes after the purchase; product_given: the pilot's level given, see below). Per
/// stage: wall and process CPU seconds, the trajectories, their steps and jumps, CPU µs a step; the tables' purchase
/// between the scout and the pilot timed alike.
#[test]
#[ignore = "a measurement, run by name"]
fn stages() {
    let path = std::env::var("ZLC_REQUEST").expect("ZLC_REQUEST");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let line: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut request = Request::from_native(&line).unwrap_or_else(|e| panic!("refused: {e}"));
    if let Some(length) = std::env::var("ZLC_US").ok().and_then(|x| x.parse::<f64>().ok()) {
        let samples = request.times_us.len();
        request.times_us = (0..samples).map(|i| length * i as f64 / (samples - 1) as f64).collect();
    }
    let upto = std::env::var("ZLC_STAGES").unwrap_or_else(|_| "product".into());
    let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
    let (tx, rx) = channel();
    let begun = Instant::now();
    let drain = std::thread::spawn(move || {
        while let Ok(m) = rx.recv() {
            let what = match &m {
                Message::Stage(s) => format!("{s:?}"),
                Message::Checkpoint(s, _) => format!("checkpoint, {} trajectories", s.trajectories),
            };
            let (now, peak) = memory_gb();
            println!("  {:8.1} s  {what}; memory {now:.2} GB (peak {peak:.2})", begun.elapsed().as_secs_f64());
        }
    });
    let mut outbox = Outbox::new(tx);
    // Every 5 s the working set (the stage's memory growth; the thread dies with the test).
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(5));
        let (now, peak) = memory_gb();
        println!("  {:8.1} s  memory {now:.2} GB (peak {peak:.2}), CPU {:.1} s", begun.elapsed().as_secs_f64(), cpu_seconds());
    });
    let mark = || (Instant::now(), cpu_seconds());
    let since = |(t, c): (Instant, f64)| (t.elapsed().as_secs_f64(), cpu_seconds() - c);
    println!("== stages: {path}, {} µs, {} outputs, up to {upto}; {threads} threads", request.times_us.last().unwrap(), request.times_us.len());

    let m = mark();
    let (setup, _) = Setup::of(&request).unwrap();
    let chain = Chain::of(&setup.atom);
    let duration = *request.times_us.last().unwrap();
    let at = |node: &Node, blocks: &[Vec<usize>]| memory(node, blocks, setup.hbar_over_mass);
    let g = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), chain.models[0].clone(), None, duration, &at).unwrap().0;
    let (reported, _) = setup.reported(&g).unwrap();
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = scout::ladder_of(&setup, &schedule).unwrap();
    let runner = Runner::new(&setup, &schedule, SEED, 2.0 * ladder.rungs[ladder.first]);
    let (wall, cpu) = since(m);
    println!("model: P {:?}; wall {wall:.2} s, CPU {cpu:.2} s", g.retained().states);

    let m = mark();
    let (scouted, _) = scout::scout(&runner, &g, &ladder, &mut outbox).unwrap();
    let (wall, cpu) = since(m);
    let steps: u64 = scouted.runs.iter().map(|(_, o)| o.steps).sum();
    println!("scout: τ {} µs; {}; wall {wall:.2} s, CPU {cpu:.2} s, CPU {:.1} µs a step (point fold); memory {:?} GB; per trajectory readings {}, checkpoints {}", scouted.tau, steps_line(&scouted.runs), cpu * 1e6 / steps as f64, memory_gb(), scouted.runs[0].1.readings.len(), scouted.runs[0].1.checkpoints.len());
    if upto == "scout" {
        return;
    }

    let m = mark();
    let mut bought = g.clone();
    bought.buy(&scouted.walked).unwrap();
    let (wall, cpu) = since(m);
    println!("tables: wall {wall:.2} s, CPU {cpu:.2} s; memory {:?} GB", memory_gb());

    // The step's cost on the point fold and on the tables, the same 32 trajectories at the scout's τ (fresh numbers
    // past the scout's, so nothing is reused): CPU µs a step, all threads.
    let probe: Vec<u64> = (1_000_000..1_000_032).collect();
    for (name, model) in [("point fold (before the purchase)", &g), ("tables (after)", &bought)] {
        let m = mark();
        let (runs, _) = runner.run(model, &probe, scouted.tau, crate::runs::Ask { points: &[], states: true });
        let (wall, cpu) = since(m);
        let steps: u64 = runs.iter().map(|(_, o)| o.steps).sum();
        println!("step probe, {name}: τ {} µs, {}; wall {wall:.2} s, CPU {cpu:.2} s, CPU {:.1} µs a step", scouted.tau, steps_line(&runs), cpu * 1e6 / steps as f64);
    }
    // The tables at the pilot's first τ (the scout's over 4 for PGC3D), 16 fresh trajectories.
    let quarter: Vec<u64> = (2_000_000..2_000_016).collect();
    let m = mark();
    let (runs, _) = runner.run(&bought, &quarter, scouted.tau / 4.0, crate::runs::Ask { points: &[], states: true });
    let (wall, cpu) = since(m);
    let steps: u64 = runs.iter().map(|(_, o)| o.steps).sum();
    println!("step probe, tables at τ/4 = {} µs: {}; checkpoints {}; wall {wall:.2} s, CPU {cpu:.2} s, CPU {:.1} µs a step", scouted.tau / 4.0, steps_line(&runs), runs[0].1.checkpoints.len(), cpu * 1e6 / steps as f64);
    let choice = Choice::given(g.retained().clone());
    // The same at τ/4 with no checkpoints between (spacing = the run's end): the checkpoints' share of a step.
    let mut bare = schedule.clone();
    bare.spacing = schedule.end;
    let bare_runner = Runner::new(&setup, &bare, SEED, 2.0 * ladder.rungs[ladder.first]);
    let m = mark();
    let (runs, _) = bare_runner.run(&bought, &quarter, scouted.tau / 4.0, crate::runs::Ask { points: &[], states: true });
    let (wall, cpu) = since(m);
    let steps: u64 = runs.iter().map(|(_, o)| o.steps).sum();
    println!("step probe, tables at τ/4 without checkpoints: {}; checkpoints {}; wall {wall:.2} s, CPU {cpu:.2} s, CPU {:.1} µs a step", steps_line(&runs), runs[0].1.checkpoints.len(), cpu * 1e6 / steps as f64);
    if upto == "probe" {
        return;
    }
    // `ZLC_STAGES=product_given`: the pilot skipped too (it runs past five minutes on PGC3D), its settled step given --
    // τ = the pilot's first level (`ZLC_TAU` µs, else the scout's τ/4), its 11 groups run there, no step errors c and
    // no analysis times: the product run alone, measured.
    let settled = if upto == "product_given" {
        let tau = std::env::var("ZLC_TAU").ok().and_then(|x| x.parse().ok()).unwrap_or(scouted.tau / 4.0);
        let m = mark();
        let numbers: Vec<u64> = (0..(scout::SCOUT_GROUPS * motion_core::units::GROUP) as u64).collect();
        let (runs, _) = runner.run(&bought, &numbers, tau, crate::runs::Ask { points: &[], states: true });
        let (wall, cpu) = since(m);
        println!("given pilot level: τ {tau} µs; {}; wall {wall:.2} s, CPU {cpu:.2} s", steps_line(&runs));
        let outputs = request.times_us.len();
        Settled { tau, rung: 0, step_errors: vec![Vec::new(); outputs], analysis: Vec::new(), analysis_errors: Vec::new(), analysis_observations: Vec::new(), runs, groups: scout::SCOUT_GROUPS }
    } else {
    let m = mark();
    let (settled, _) = pilot::pilot(&runner, &bought, true, &ladder, &scouted, &choice, &mut outbox).unwrap();
    let (wall, cpu) = since(m);
    let steps: u64 = settled.runs.iter().map(|(_, o)| o.steps).sum();
    println!("pilot: τ {} µs (rung {}); settled {}; wall {wall:.2} s, CPU {cpu:.2} s, CPU {:.1} µs a settled step (the levels' runs included in the CPU)", settled.tau, settled.rung, steps_line(&settled.runs), cpu * 1e6 / steps as f64);
    if upto == "pilot" {
        return;
    }
    settled
    };

    let assembly = Assembly { method: String::new(), notes: Vec::new(), record: RunRecord::default() };
    let m = mark();
    let (run, _) = product::product(&runner, &bought, &settled, &choice, &assembly, &mut outbox).unwrap();
    let (wall, cpu) = since(m);
    let new = &run.runs[settled.runs.len()..];
    let steps: u64 = new.iter().map(|(_, o)| o.steps).sum();
    println!("product: all {}; new {}; wall {wall:.2} s, CPU {cpu:.2} s, CPU {:.1} µs a new step (tables)", steps_line(&run.runs), steps_line(new), cpu * 1e6 / steps.max(1) as f64);
    drop(outbox);
    drain.join().unwrap();
}
