//! LIMIT-G round 9 research (ZLC_STREAM): the pilot with every level's runs reduced to the groups' sufficient sums as
//! they come (LIMIT-G §25.2, §40): per level and analysis candidate one `GroupSums`, per output one more, and the
//! level's work, time, steps and photons; the trajectories let go chunk by chunk. A level's read is `pair`'s on those
//! sums (`pilot::pair_core`), bit for bit. Temporary: the settled level keeps no runs (the recheck's and the product's
//! readers), so it is for the pilot's own measurement (`-Upto pilot`).

use crate::looks::{analysis_quantities, Scales};
use crate::messages::{Outbox, Stage};
use crate::observe::{observation, observation_at, time_run, Schedule};
use crate::pilot::{first_rung, level_work, pair_core, step_errors_at, unclear_course, unseeing, worst_looks, Course, Settled};
use crate::runs::{numbers_of_groups, Ask, Runner};
use crate::scout::{Ladder, SCOUT_GROUPS};
use motion_core::trace;
use motion_core::units::{GROUP, MOST_TRAJECTORIES};
use motion_core::Work;
use motion_model::Model;
use motion_select::{Choice, Scouted};
use motion_stats::{estimate_leaves_of, estimate_of, GroupSums, Observation, Outputs, Verdict};
use motion_step::{Outcome, Trajectory};
use std::collections::HashMap;

/// One level's reduction: per candidate time and per output its groups' sums; the runs' work, time, steps, jumps and
/// photon k²; the numbers reduced.
struct Level {
    at: Vec<GroupSums>,
    out: Vec<GroupSums>,
    work: f64,
    time: f64,
    steps: u64,
    jumps: u64,
    photon: f64,
    done: usize,
}

impl Level {
    fn new(candidates: usize, outputs: usize) -> Level {
        Level { at: vec![GroupSums::new(0); candidates], out: vec![GroupSums::new(0); outputs], work: 0.0, time: 0.0, steps: 0, jumps: 0, photon: 0.0, done: 0 }
    }
    fn per_us(&self) -> f64 {
        if self.time > 0.0 {
            self.work / self.time
        } else {
            0.0
        }
    }
    fn numbers(&self) -> usize {
        self.at.iter().chain(&self.out).map(|g| g.numbers()).sum()
    }
    /// The runs added in their numbers' order (the groups' own: numbers g·GROUP.., contiguous from 0).
    fn add(&mut self, runs: &[(Trajectory, Outcome)], candidates: &[f64], initial: &[f64], schedule: &Schedule, groups: usize) {
        for g in self.at.iter_mut().chain(self.out.iter_mut()) {
            g.grow(groups);
        }
        // Per time on the pool: each time's sums are its own.
        use rayon::prelude::*;
        self.at.par_iter_mut().zip(candidates.par_iter()).for_each(|(sums, &t)| {
            for run in runs {
                sums.add(&observation_at(run, t));
            }
        });
        self.out.par_iter_mut().enumerate().for_each(|(k, sums)| {
            for run in runs {
                sums.add(&observation(initial, schedule, run, k));
            }
        });
        for (t, o) in runs {
            self.work += o.work.0;
            self.time += time_run(t, o);
            self.steps += o.steps;
            self.jumps += o.jumps;
            self.photon += o.photon_k2;
        }
        self.done += runs.len();
    }
}

fn mem_gb() -> f64 {
    // The process's private bytes, by the OS (research print only).
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Counters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set: usize,
            working_set: usize,
            qpp: usize,
            qp: usize,
            qnpp: usize,
            qnp: usize,
            pagefile: usize,
            peak_pagefile: usize,
            private: usize,
        }
        #[link(name = "psapi")]
        extern "system" {
            fn GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
        }
        extern "system" {
            fn GetCurrentProcess() -> isize;
        }
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, page_fault_count: 0, peak_working_set: 0, working_set: 0, qpp: 0, qp: 0, qnpp: 0, qnp: 0, pagefile: 0, peak_pagefile: 0, private: 0 };
        unsafe {
            if GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0 {
                return c.private as f64 / 1e9;
            }
        }
    }
    f64::NAN
}

pub(crate) fn pilot_streamed(runner: &Runner, model: &Model, is_g: bool, ladder: &Ladder, scouted: &Scouted, choice: &Choice, outbox: &mut Outbox) -> Result<(Settled, Work), String> {
    let setup = runner.setup;
    let schedule = runner.schedule;
    let initial = setup.initial();
    let mut work = Work::default();
    let candidates = runner.candidates();
    // The runs the scout made on this model (P = G), by (τ bits, number): reduced where a level asks them, as `pilot`
    // reads them from `made`.
    let mut scout_made: HashMap<(u64, u64), (Trajectory, Outcome)> = HashMap::new();
    if is_g {
        let scouted_n = scouted.companions.len();
        let scout_own = model.tables().is_none();
        for (i, run) in scouted.runs.iter().enumerate() {
            if i >= scouted_n {
                scout_made.insert((scouted.tau_star.to_bits(), run.0.start.trajectory), run.clone());
            } else if scout_own {
                scout_made.insert((scouted.tau.to_bits(), run.0.start.trajectory), run.clone());
            }
        }
        if scout_own {
            for (run, o) in scouted.runs.iter().zip(&scouted.companions) {
                scout_made.insert(((2.0 * scouted.tau).to_bits(), run.0.start.trajectory), (run.0.clone(), o.clone()));
            }
        }
    }
    let mut levels: HashMap<u64, Level> = HashMap::new();
    let clock = std::time::Instant::now();
    let mut level_runs = |tau: f64, groups: usize, work: &mut Work, levels: &mut HashMap<u64, Level>| {
        let level = levels.entry(tau.to_bits()).or_insert_with(|| Level::new(candidates.len(), schedule.times.len()));
        let numbers = numbers_of_groups(0, groups);
        // The numbers not yet reduced, in order (a level grows by whole groups at its end).
        let missing: Vec<u64> = numbers[level.done..].to_vec();
        let chunk = GROUP * rayon::current_num_threads().max(1);
        for part in missing.chunks(chunk) {
            // The scout's own runs where it made them; the rest run here. In the numbers' order.
            let mut runs: Vec<(Trajectory, Outcome)> = Vec::with_capacity(part.len());
            let to_run: Vec<u64> = part.iter().copied().filter(|n| !scout_made.contains_key(&(tau.to_bits(), *n))).collect();
            let (ran, w) = if to_run.is_empty() { (Vec::new(), Work::default()) } else { runner.run(model, &to_run, tau, Ask { points: &candidates, states: false }) };
            *work += w;
            let mut ran = ran.into_iter();
            for n in part {
                match scout_made.get(&(tau.to_bits(), *n)) {
                    Some(r) => runs.push(r.clone()),
                    None => runs.push(ran.next().expect("a run of the number")),
                }
            }
            level.add(&runs, &candidates, &initial, schedule, groups);
        }
    };
    let mut rung = first_rung(ladder, scouted.tau, &scouted.step_reads);
    let mut groups = SCOUT_GROUPS;
    let mut settled: Vec<(f64, Settled)> = Vec::new();
    loop {
        outbox.stage(Stage::Pilot { rung, tau: ladder.rungs[rung] });
        let tau = ladder.rungs[rung];
        let t0 = std::time::Instant::now();
        level_runs(tau, groups, &mut work, &mut levels);
        level_runs(2.0 * tau, groups, &mut work, &mut levels);
        let ran = t0.elapsed().as_secs_f64();
        let context = schedule.context;
        let fine = &levels[&tau.to_bits()];
        let coarse = &levels[&(2.0 * tau).to_bits()];
        let coarsest = levels.get(&(4.0 * tau).to_bits()).filter(|l| l.done >= groups * GROUP);
        let photon = (fine.jumps > 0).then(|| fine.photon / fine.jumps as f64);
        let scales = Scales::of(photon, schedule.context.trap_frequencies, setup.hbar_over_mass);
        let fl = |ci: usize, t: f64| estimate_leaves_of(t, &fine.at[ci], groups, &context);
        let cl = |ci: usize, t: f64| estimate_leaves_of(t, &coarse.at[ci], groups, &context);
        let ccl = |ci: usize, t: f64| estimate_leaves_of(t, &coarsest.expect("held").at[ci], groups, &context);
        let read = pair_core(schedule, &candidates, groups, &scales, &fl, &cl, coarsest.map(|_| &ccl as &(dyn Fn(usize, f64) -> (Outputs, Vec<Outputs>, Work) + Sync)));
        let held: usize = levels.values().map(|l| l.numbers()).sum();
        eprintln!(
            "STREAM rung {rung} τ {tau} µs, {} pairs ({groups} groups), steps τ {} + 2τ {}: {:?}; {}; runs {ran:.2} s, at {:.1} s; sums {:.3} MB in all levels; private {:.3} GB",
            groups * GROUP,
            fine.steps,
            coarse.steps,
            read.verdict(),
            worst_looks(&read),
            clock.elapsed().as_secs_f64(),
            held as f64 * 8.0 / 1e6,
            mem_gb()
        );
        work += read.work;
        let per_us = fine.per_us();
        let n = groups * GROUP;
        if std::env::var("ZLC_STREAM_DUMP").is_ok() {
            // The read's every look, for the offline replays (`replay5.py`'s rows: window, quantity, x, se, ν).
            for (l, r) in read.looks.iter().zip(&read.reads) {
                eprintln!("STREAMLOOK r{rung}/{n} {:.4} {:.4} {:?} {:.6e} {:.6e} {}", l.window[0], l.window[1], l.quantity, r.x, r.se, r.nu);
            }
        }
        if std::env::var("ZLC_STREAM_MAXPAIRS").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|m| n >= m) {
            eprintln!("STREAM stop at {n} pairs (ZLC_STREAM_MAXPAIRS)");
            return Err("stopped at the research cap of pairs".into());
        }
        match read.verdict() {
            Verdict::Beyond => match ladder.below(rung) {
                Some(next) => rung = next,
                None => break,
            },
            Verdict::Unclear => {
                let next = ladder.below(rung);
                let doubled = (2 * groups * GROUP) as u64 <= MOST_TRAJECTORIES;
                let more = n as f64 * (per_us + coarse.per_us()) * schedule.end;
                let finer = n as f64 * 2.0 * per_us * schedule.end;
                let course = unclear_course(&read.reads, doubled, more, finer, next.is_some());
                eprintln!("STREAM rung {rung}: unclear -> {}", match course { Course::Double => "doubled", Course::Below if unseeing(&read.reads) => "below (unseeing)", Course::Below => "below", Course::End => "end" });
                match course {
                    Course::Double => groups *= 2,
                    Course::Below => rung = next.expect("a rung below"),
                    Course::End => break,
                }
            }
            Verdict::Within => {
                let outputs: Vec<Outputs> = schedule
                    .times
                    .iter()
                    .enumerate()
                    .map(|(k, &t)| {
                        let (o, w) = estimate_of(t, &fine.out[k], groups, &context);
                        work += w;
                        o
                    })
                    .collect();
                let w = level_work(&read, schedule, &outputs, &scales, choice, n, per_us, false);
                let step_errors = step_errors_at(&read, schedule, &outputs, &scales);
                let analysis = read.times.clone();
                let analysis_errors = analysis
                    .iter()
                    .map(|&t| {
                        let ci = candidates.iter().position(|c| *c == t).expect("a candidate");
                        let (o, _) = estimate_of(t, &fine.at[ci], groups, &context);
                        analysis_quantities(&o, &scales).into_iter().filter_map(|(q, _, target)| read.share_at(t, q).map(|c| (q, c * target))).collect()
                    })
                    .collect();
                let none: Vec<Vec<Observation>> = Vec::new();
                settled.push((w, Settled { tau, rung, step_errors, analysis, analysis_errors, analysis_observations: none, runs: Vec::new(), groups }));
                let least = settled.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
                let finer_lower = level_work(&read, schedule, &outputs, &scales, choice, n, 2.0 * per_us, true);
                let below = ladder.below(rung).filter(|_| finer_lower < least);
                eprintln!("STREAM rung {rung}: within, W {w:.3e}, least {least:.3e}, next's lower {finer_lower:.3e}: {}", if below.is_some() { "read the next" } else { "settled" });
                match below {
                    Some(next) => rung = next,
                    None => break,
                }
            }
        }
    }
    trace::line("pilot", || format!("streamed pilot over: {:.2} s", clock.elapsed().as_secs_f64()));
    let best = settled.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).map(|s| s.1);
    match best {
        Some(s) => Ok((s, work)),
        None => Err("先导在梯子底仍读不出在目标内的步长误差".into()),
    }
}
