//! The pilot and the step (spec `18_solve.md` §3; owner of "步长 τ、c" and of the judgement "步长",
//! `20_ownership.md` §1–§2).
//!
//! - **The first level** predicted from the scout's readings, τ* = τ_top·(c_allowed/ĉ_top)^{1/2}, taken onto the
//!   ladder. A reading here is of c², so τ* = τ_top·ρ^{−1/4}, ρ the worst look's far end of c²/c_allowed².
//! - **Pairs**: τ and 2τ, the same trajectory, the same Brownian path, the same thresholds. Every look (each quantity
//!   under a target at each output after t = 0, and the loss and shown rows at each analysis time) reads this level's
//!   error e = `richardson`(θ_τ − θ_2τ, 2, `ORDER`), its SE by the delete-a-group jackknife of e itself, and gives the
//!   unbiased reading x = e² − SE² of c² with its SE √(4e²SE² + 2SE⁴), against the bound (`STEP_SHARE`·ε)², taken
//!   relative to it. The family over every look: `Read::family` (any beyond refines, within only when every look is).
//!   A third level 4τ, where it has been run, counts only where its own level is asymptotic: a look whose three levels
//!   `order_check` reads not asymptotic is not within.
//! - **The analysis times** (`15_stats.md` §5): the candidates are the companion level's step ends m·2τ; each read
//!   holds the run level's loss, shown rows and every axis's T, and each one's level error; the halving
//!   reads only the points it checks (the intervals' midpoints and quarter points), a round's points together by
//!   one more pass of each trajectory on both levels with those points among its reading times (`Runner::observe_points`,
//!   bit-equal to the run), until `analysis_times` splits no interval whose checked points are not yet read -- so the
//!   passes grow with the halving's rounds, not with the points or the candidates.
//! - **The verdict**: beyond -- the next level; within -- settled; unclear -- by W, more trajectories (the groups
//!   doubled, at τ and 2τ) where that work is less than the next level's pair, else the next level.
//! - **The step by W ∝ N(τ)·w_µs(τ)**: N = max over the looks of n·(S/√(ε² − A² − c²))², S the look's interval, A the
//!   selection's model error with its strict part, c the far end of the step error; a look with A² + c² ≥ ε² is not
//!   chased and sets no N; never below the unseen share's count on the shown quantities. w_µs read from the pilot's
//!   own τ runs. Among the levels read within, the least W; a finer level is read only where its W's lower end (c = 0,
//!   w_µs doubled) lies below the least W found.
//! - **`Settled`**: τ, c per output and quantity, the analysis times and their c, the pilot trajectories; the pilot's
//!   run-level trajectories stay in the result.
//! - **The recheck** (`lib.rs`): after the pilot, where `17_select.md` §6's condition holds, `recheck` on the pilot's
//!   run-level trajectories; failing, back to the selection with that P excluded, the stage Select sent.

use crate::looks::{analysis_quantities, model_error, quantile, quantities, two_sided_tail, Scales};
use crate::checkpoint::Progress;
use crate::messages::{Outbox, Stage};
use crate::product::{interim, Accounting};
use crate::result::Assembly;
use crate::observe::{observation, photon_k2, Schedule};
use crate::runs::{numbers_of_groups, Runner};
use crate::scout::{work_per_us, Ladder, SCOUT_GROUPS};
use motion_core::units::{CONFIDENCE, MOST_TRAJECTORIES, ORDER, POPULATION_TARGET, STEP_SHARE};
use motion_core::Work;
use motion_model::Model;
use motion_select::{Choice, Scouted};
use motion_stats::{
    analysis_times, estimate, jackknife, order_check, richardson, unseen, AnalysisReading, Estimate, Observation, Order,
    Outputs, Quantity, Read, Verdict,
};
use motion_step::{Outcome, Trajectory};
use std::collections::HashMap;

/// The settled step (spec §3).
#[derive(Clone, Debug)]
pub struct Settled {
    /// τ (µs) and its rung.
    pub tau: f64,
    pub rung: usize,
    /// Per output its looks' step errors c (the quantity's unit; the far end of the reading), empty at t = 0.
    pub step_errors: Vec<Vec<(Quantity, f64)>>,
    /// The analysis times (µs) and their looks' c (the loss and the shown rows).
    pub analysis: Vec<f64>,
    pub analysis_errors: Vec<Vec<(Quantity, f64)>>,
    /// The run-level trajectories' observations at the analysis times, `[time][run]`.
    pub analysis_observations: Vec<Vec<Observation>>,
    /// The pilot's run-level trajectories and outcomes, kept in the result.
    pub runs: Vec<(Trajectory, Outcome)>,
    /// The groups the pilot ran.
    pub groups: usize,
}

/// One look of a pair (spec intro).
#[derive(Clone, Debug)]
pub(crate) struct PairLook {
    /// The output (Some) or the analysis time's index (None, with `t`).
    pub output: Option<usize>,
    pub t: f64,
    pub quantity: Quantity,
    /// The run level's estimate and the look's target.
    pub estimate: Estimate,
    pub target: f64,
}

/// What a pair read (spec intro).
#[derive(Clone, Debug, Default)]
pub(crate) struct PairRead {
    pub looks: Vec<PairLook>,
    /// Per look its reading of c², relative to (STEP_SHARE·ε)².
    pub reads: Vec<Read>,
    /// Per look whether a third level read it not asymptotic.
    pub not_asymptotic: Vec<bool>,
    pub work: Work,
}

impl PairRead {
    /// The family's verdict (spec intro). Work: per look a `judge`.
    pub fn verdict(&self) -> Verdict {
        let bounds = vec![1.0; self.reads.len()];
        let v = Read::family(&self.reads, &bounds, two_sided_tail());
        if v == Verdict::Within && self.not_asymptotic.iter().any(|&b| b) {
            Verdict::Unclear
        } else {
            v
        }
    }
    /// The far end of each look's c in its own unit: √(most(c²/b))·STEP_SHARE·ε.
    pub fn step_error(&self, i: usize) -> f64 {
        let r = &self.reads[i];
        r.most(quantile(r.nu, self.reads.len())).max(0.0).sqrt() * STEP_SHARE * self.looks[i].target
    }
    fn append(&mut self, other: PairRead) {
        self.looks.extend(other.looks);
        self.reads.extend(other.reads);
        self.not_asymptotic.extend(other.not_asymptotic);
        self.work += other.work;
    }
}

/// What an analysis time reads of the outputs, in one fixed order (`15_stats.md` §5): the loss, the shown rows, each
/// lab axis's T.
pub(crate) fn analysed(o: &Outputs) -> Vec<Option<Estimate>> {
    let mut v: Vec<Option<Estimate>> = vec![Some(o.loss)];
    v.extend(o.rows.iter().map(|e| Some(*e)));
    v.extend(o.temperature.iter().copied());
    v
}

/// The estimate of a quantity in the outputs.
fn value_of(o: &Outputs, q: Quantity) -> Option<f64> {
    match q {
        Quantity::Row(s) => o.rows.get(s).map(|e| e.value),
        Quantity::Loss => Some(o.loss.value),
        Quantity::Temperature => o.temperature_total.map(|e| e.value),
        Quantity::Push(a) => o.push[a].map(|e| e.value),
        Quantity::Velocity(a) => o.velocity[a].map(|e| e.value),
    }
}

/// The outputs on all the groups and with each group left out (the jackknife's), at one time. Precondition: the
/// observations' groups are `groups`, numbered 0..g.
fn with_leave_outs(t: f64, observations: &[Observation], groups: &[usize], schedule: &Schedule) -> (Outputs, Vec<Outputs>, Work) {
    let g = groups.len();
    let (full, mut work) = estimate(t, observations, g, &schedule.context);
    let mut out = Vec::with_capacity(g);
    for &left in groups {
        // The estimators number the groups 0..g: the ones after the group left out move down by one.
        let kept: Vec<Observation> = observations
            .iter()
            .filter(|o| o.group != left)
            .map(|o| Observation { group: if o.group > left { o.group - 1 } else { o.group }, ..o.clone() })
            .collect();
        let (o, w) = estimate(t, &kept, g - 1, &schedule.context);
        work += w;
        out.push(o);
    }
    (full, out, work)
}

/// The reading of one look from the levels (spec intro): e, its jackknife SE, and x = e² − SE² relative to b.
fn read_look(q: Quantity, target: f64, fine: (&Outputs, &[Outputs]), coarse: (&Outputs, &[Outputs]), nu: f64) -> Option<Read> {
    let r = 2.0;
    let e = richardson(value_of(fine.0, q)? - value_of(coarse.0, q)?, r, ORDER as f64);
    let mut leave = Vec::with_capacity(fine.1.len());
    for (f, c) in fine.1.iter().zip(coarse.1) {
        leave.push(richardson(value_of(f, q)? - value_of(c, q)?, r, ORDER as f64));
    }
    let se = if leave.len() >= 2 { jackknife(&leave) } else { f64::INFINITY };
    let b = (STEP_SHARE * target).powi(2);
    if !(b > 0.0) {
        // A zero target (T = 0 with no photon): only an exactly zero error is within it.
        let x = if e == 0.0 && se == 0.0 { 0.0 } else { f64::INFINITY };
        return Some(Read { x, se: 0.0, nu });
    }
    Some(Read { x: (e * e - se * se) / b, se: (4.0 * e * e * se * se + 2.0 * se.powi(4)).sqrt() / b, nu })
}

/// The pair's looks at the outputs (spec intro): `fine` at τ, `coarse` the same trajectories at 2τ, `coarsest` at 4τ
/// where run. Work: the estimators'.
pub(crate) fn pair(
    initial: &[f64],
    hbar_over_mass: f64,
    schedule: &Schedule,
    fine: &[(Trajectory, Outcome)],
    coarse: &[(Trajectory, Outcome)],
    coarsest: Option<&[(Trajectory, Outcome)]>,
) -> PairRead {
    let mut groups: Vec<usize> = fine.iter().map(|(t, _)| crate::observe::group_of(t.start.trajectory)).collect();
    groups.sort_unstable();
    groups.dedup();
    let nu = groups.len().saturating_sub(1) as f64;
    let scales = Scales::of(photon_k2(fine), schedule.context.trap_frequencies, hbar_over_mass);
    let mut read = PairRead::default();
    for (k, &t) in schedule.times.iter().enumerate() {
        if t == 0.0 {
            continue;
        }
        let of = |runs: &[(Trajectory, Outcome)]| -> Vec<Observation> { runs.iter().map(|r| observation(initial, schedule, r, k)).collect() };
        let (f, fl, w1) = with_leave_outs(t, &of(fine), &groups, schedule);
        let (c, cl, w2) = with_leave_outs(t, &of(coarse), &groups, schedule);
        read.work += w1;
        read.work += w2;
        let third = coarsest.map(|runs| {
            let (o, w) = estimate(t, &of(runs), groups.len(), &schedule.context);
            read.work += w;
            o
        });
        for (q, e, target) in quantities(&f, schedule.halves[k], &scales) {
            if let Some(r) = read_look(q, target, (&f, &fl), (&c, &cl), nu) {
                let not = match (&third, value_of(&f, q), value_of(&c, q)) {
                    (Some(o), Some(a), Some(b)) => value_of(o, q).map_or(false, |cc| order_check(a, b, cc) == Order::NotAsymptotic),
                    _ => false,
                };
                read.looks.push(PairLook { output: Some(k), t, quantity: q, estimate: e, target });
                read.reads.push(r);
                read.not_asymptotic.push(not);
            }
        }
    }
    read
}

/// τ* from a pair's readings (spec intro): τ·ρ^{−1/4}, ρ the worst look's far end; infinite where no look reads a
/// step error.
pub(crate) fn predicted(tau: f64, reads: &[Read]) -> f64 {
    let m = reads.len();
    let worst = reads.iter().map(|r| r.most(quantile(r.nu, m))).fold(0.0_f64, f64::max);
    if worst > 0.0 {
        tau * worst.powf(-0.25)
    } else {
        f64::INFINITY
    }
}

/// The analysis times of a pair and their looks (spec intro). Work: the replays' and the estimators'.
pub(crate) fn analyse(
    runner: &Runner,
    model: &Model,
    tau: f64,
    fine: &[(Trajectory, Outcome)],
    coarse: &[(Trajectory, Outcome)],
) -> (Vec<f64>, PairRead, Vec<Vec<Observation>>) {
    let schedule = runner.schedule;
    let step = 2.0 * tau;
    let snap = |x: f64| ((x / step).round() * step).clamp(step, schedule.end);
    let mut groups: Vec<usize> = fine.iter().map(|(t, _)| crate::observe::group_of(t.start.trajectory)).collect();
    groups.sort_unstable();
    groups.dedup();
    let nu = groups.len().saturating_sub(1) as f64;
    let scales = Scales::of(photon_k2(fine), schedule.context.trap_frequencies, runner.setup.hbar_over_mass);
    let mut work = Work::default();
    // Per point read: the reading for analysis_times, the pair's levels and the run level's observations. The points
    // of one round are read together, one pass of each run (`Runner::observe_points`).
    let mut points: HashMap<u64, (AnalysisReading, Outputs, Vec<Outputs>, Outputs, Vec<Outputs>, Vec<Observation>)> = HashMap::new();
    let read_points = |ts: Vec<f64>, work: &mut Work, points: &mut HashMap<u64, _>| {
        let mut ts: Vec<f64> = ts.into_iter().filter(|t| !points.contains_key(&t.to_bits())).collect();
        ts.sort_by(f64::total_cmp);
        ts.dedup();
        if ts.is_empty() {
            return false;
        }
        #[cfg(feature = "prof")]
        let clock = std::time::Instant::now();
        let (at_fine, w1) = runner.observe_points(model, tau, fine, &ts);
        let (at_coarse, w2) = runner.observe_points(model, step, coarse, &ts);
        #[cfg(feature = "prof")]
        let t_runs = clock.elapsed().as_secs_f64();
        #[cfg(feature = "prof")]
        let n_points = ts.len();
        *work += w1;
        *work += w2;
        for ((&t, of), oc) in ts.iter().zip(at_fine).zip(at_coarse) {
        let (f, fl, w1) = with_leave_outs(t, &of, &groups, schedule);
        let (c, cl, w2) = with_leave_outs(t, &oc, &groups, schedule);
        *work += w1;
        *work += w2;
        // The run level's loss, rows and each axis's T, then each one's level error (`15_stats.md` §5); a quantity not
        // read there (no held atom) is a read with no SE, which splits nothing.
        let unread = Estimate { value: 0.0, se: None, groups: 0 };
        let read_of = |o: &Outputs, i: usize| -> Option<f64> { analysed(o).get(i).copied().flatten().map(|e| e.value) };
        let mut values: Vec<Estimate> = analysed(&f).into_iter().map(|e| e.unwrap_or(unread)).collect();
        for i in 0..values.len() {
            let level = |a: &Outputs, b: &Outputs| Some(richardson(read_of(a, i)? - read_of(b, i)?, 2.0, ORDER as f64));
            let leave: Option<Vec<f64>> = fl.iter().zip(&cl).map(|(a, b)| level(a, b)).collect();
            values.push(match (level(&f, &c), leave) {
                (Some(e), Some(leave)) if leave.len() >= 2 => Estimate { value: e, se: Some(jackknife(&leave)), groups: groups.len() },
                _ => unread,
            });
        }
        points.insert(t.to_bits(), (AnalysisReading { t, values }, f, fl, c, cl, of));
        }
        // The measurement's line (feature `prof`, tests only): one round's pass and its reads.
        #[cfg(feature = "prof")]
        eprintln!("PILOT analysis round: {n_points} points, the two levels' passes {t_runs:.2} s, the reads {:.2} s", clock.elapsed().as_secs_f64() - t_runs);
        true
    };
    let ends = (step, schedule.end);
    let checked = |a: f64, b: f64| -> Vec<f64> {
        let mut v = vec![snap(0.5 * (a + b)), snap(0.75 * a + 0.25 * b), snap(0.25 * a + 0.75 * b)];
        v.retain(|&x| x > a && x < b);
        v
    };
    let mut first = vec![ends.0, ends.1];
    first.extend(checked(ends.0, ends.1));
    read_points(first, &mut work, &mut points);
    let times = loop {
        let mut readings: Vec<AnalysisReading> = points.values().map(|p| p.0.clone()).collect();
        readings.sort_by(|a, b| a.t.total_cmp(&b.t));
        let times = analysis_times(&readings, schedule.window);
        let next: Vec<f64> = times.windows(2).flat_map(|pair| checked(pair[0], pair[1])).collect();
        if !read_points(next, &mut work, &mut points) {
            break times;
        }
    };
    let mut read = PairRead { work, ..PairRead::default() };
    for &t in &times {
        let Some((_, f, fl, c, cl, _)) = points.get(&t.to_bits()) else { continue };
        for (q, e, target) in analysis_quantities(f, &scales) {
            if let Some(r) = read_look(q, target, (f, fl), (c, cl), nu) {
                read.looks.push(PairLook { output: None, t, quantity: q, estimate: e, target });
                read.reads.push(r);
                read.not_asymptotic.push(false);
            }
        }
    }
    let observed = times.iter().map(|t| points.get(&t.to_bits()).map_or_else(Vec::new, |p| p.5.clone())).collect();
    (times, read, observed)
}

/// W of a level read (spec intro): N(τ)·w_µs(τ)·L, N from the looks' needs. Work: none counted (a few per look).
pub(crate) fn level_work(read: &PairRead, choice: &Choice, n: usize, per_us: f64, length: f64, finer_bound: bool) -> f64 {
    let m = read.reads.len();
    let mut need = unseen_count();
    for (i, look) in read.looks.iter().enumerate() {
        // W prices with the model error measured; a quantity the selection did not measure the ledger flags.
        let a = model_error(&choice.at(look.t), look.quantity).unwrap_or(0.0);
        let c = if finer_bound { 0.0 } else { read.step_error(i) };
        let room = look.target * look.target - a * a - c * c;
        let s = look.estimate.interval(two_sided_tail(), m).unwrap_or(f64::INFINITY);
        if room > 0.0 {
            need = need.max(n as f64 * (s * s) / room);
        }
    }
    need * per_us * length
}

/// The trajectories no fewer than which the unseen share of a shown quantity is within its target: the least N with
/// z²/(N + z²) ≤ ε (`motion_stats::unseen` at n = 0).
pub(crate) fn unseen_count() -> f64 {
    let z2 = CONFIDENCE * CONFIDENCE;
    let mut n = (z2 * (1.0 - POPULATION_TARGET) / POPULATION_TARGET).ceil();
    while unseen(0, n as u64, CONFIDENCE) > POPULATION_TARGET {
        n += 1.0;
    }
    n
}

/// The pilot on the chosen model (spec §3). Owner: "步长 τ、c"; judgement "步长". Precondition: `choice` the
/// selection's; `scouted` the scout's readings (and, with P = G -- `is_g`, `model` the bought G --, its trajectories
/// that ran on this model, reused where they are at the same step). Guarantee: τ the least W among the clearly read levels; c per look. Work: the pairs' trajectories, counted.
pub(crate) fn pilot(runner: &Runner, model: &Model, is_g: bool, ladder: &Ladder, scouted: &Scouted, choice: &Choice, outbox: &mut Outbox) -> Result<(Settled, Work), String> {
    let setup = runner.setup;
    let schedule = runner.schedule;
    let mut work = Work::default();
    // Runs already made on this model: (τ bits, number) -> run.
    let mut made: HashMap<(u64, u64), (Trajectory, Outcome)> = HashMap::new();
    // With P = G (`is_g`, `model` the bought G): the top-ups ran on it and are its own; the scout's ran before the
    // purchase, on the point fold, and are its own only where no tables were bought.
    if is_g {
        let scouted_n = scouted.companions.len();
        let scout_own = model.tables().is_none();
        for (i, run) in scouted.runs.iter().enumerate() {
            if i >= scouted_n {
                made.insert((scouted.tau_star.to_bits(), run.0.start.trajectory), run.clone());
            } else if scout_own {
                made.insert((scouted.tau.to_bits(), run.0.start.trajectory), run.clone());
            }
        }
        if scout_own {
            for (run, o) in scouted.runs.iter().zip(&scouted.companions) {
                made.insert(((2.0 * scouted.tau).to_bits(), run.0.start.trajectory), (run.0.clone(), o.clone()));
            }
        }
    }
    let assembly = Assembly { method: "先导中".into(), ..Assembly::default() };
    let accounting = Accounting { model, choice: Some(choice), settled: None };
    let mut progress = Progress::default();
    let mut level_runs = |tau: f64, groups: usize, work: &mut Work, made: &mut HashMap<(u64, u64), (Trajectory, Outcome)>, outbox: &mut Outbox| -> Vec<(Trajectory, Outcome)> {
        let numbers = numbers_of_groups(0, groups);
        let missing: Vec<u64> = numbers.iter().copied().filter(|n| !made.contains_key(&(tau.to_bits(), *n))).collect();
        if !missing.is_empty() {
            let mut runs = Vec::new();
            *work += runner.run_chunked(model, &missing, tau, &[], &mut runs, &mut |done| {
                interim(runner, &accounting, &assembly, done, tau, &mut progress, outbox)
            });
            for run in runs {
                made.insert((tau.to_bits(), run.0.start.trajectory), run);
            }
        }
        numbers.iter().map(|n| made[&(tau.to_bits(), *n)].clone()).collect()
    };

    let mut rung = ladder.onto(predicted(scouted.tau, &scouted.step_reads)).unwrap_or(ladder.first);
    let mut groups = SCOUT_GROUPS;
    let mut settled: Vec<(f64, Settled)> = Vec::new();
    loop {
        outbox.stage(Stage::Pilot { rung, tau: ladder.rungs[rung] });
        let tau = ladder.rungs[rung];
        #[cfg(feature = "prof")]
        let clock = std::time::Instant::now();
        let fine = level_runs(tau, groups, &mut work, &mut made, outbox);
        #[cfg(feature = "prof")]
        let t_fine = clock.elapsed().as_secs_f64();
        let coarse = level_runs(2.0 * tau, groups, &mut work, &mut made, outbox);
        #[cfg(feature = "prof")]
        let t_coarse = clock.elapsed().as_secs_f64() - t_fine;
        #[cfg(feature = "prof")]
        eprintln!("PILOT rung {rung} τ {tau}: {} runs, τ {t_fine:.2} s, 2τ {t_coarse:.2} s", fine.len());
        let coarsest_key = (4.0 * tau).to_bits();
        let coarsest: Option<Vec<(Trajectory, Outcome)>> = numbers_of_groups(0, groups).iter().map(|n| made.get(&(coarsest_key, *n)).cloned()).collect();
        let mut read = pair(&setup.initial(), setup.hbar_over_mass, schedule, &fine, &coarse, coarsest.as_deref());
        #[cfg(feature = "prof")]
        let t_pair = clock.elapsed().as_secs_f64() - t_fine - t_coarse;
        let (analysis, at_times, observed) = analyse(runner, model, tau, &fine, &coarse);
        read.append(at_times);
        // The measurement's progress line (feature `prof`, tests only): the level, its runs, the parts' wall seconds.
        #[cfg(feature = "prof")]
        eprintln!(
            "PILOT rung {rung} τ {tau} groups {groups} runs {} steps {} jumps {}: τ runs {t_fine:.2} s, 2τ runs {t_coarse:.2} s, pair read {t_pair:.2} s, analysis {:.2} s ({} points); verdict {:?}",
            fine.len(),
            fine.iter().map(|(_, o)| o.steps).sum::<u64>(),
            fine.iter().map(|(_, o)| o.jumps).sum::<u64>(),
            clock.elapsed().as_secs_f64() - t_fine - t_coarse - t_pair,
            analysis.len(),
            read.verdict()
        );
        work += read.work;
        let per_us = work_per_us(&fine);
        let n = fine.len();
        match read.verdict() {
            Verdict::Beyond => match ladder.below(rung) {
                Some(next) => rung = next,
                None => break,
            },
            Verdict::Unclear => {
                let next = ladder.below(rung);
                let doubled = (2 * groups * motion_core::units::GROUP) as u64 <= MOST_TRAJECTORIES;
                let more = n as f64 * (per_us + work_per_us(&coarse)) * schedule.end;
                let finer = n as f64 * 2.0 * per_us * schedule.end;
                if doubled && (more < finer || next.is_none()) {
                    groups *= 2;
                } else if let Some(next) = next {
                    rung = next;
                } else {
                    break;
                }
            }
            Verdict::Within => {
                let w = level_work(&read, choice, n, per_us, schedule.end, false);
                let step_errors = step_errors_by_output(&read, schedule.times.len());
                let analysis_errors = analysis.iter().map(|&t| (0..read.looks.len()).filter(|&i| read.looks[i].output.is_none() && read.looks[i].t == t).map(|i| (read.looks[i].quantity, read.step_error(i))).collect()).collect();
                settled.push((w, Settled { tau, rung, step_errors, analysis, analysis_errors, analysis_observations: observed, runs: fine, groups }));
                let least = settled.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
                let finer_lower = level_work(&read, choice, n, 2.0 * per_us, schedule.end, true);
                match ladder.below(rung) {
                    Some(next) if finer_lower < least => rung = next,
                    _ => break,
                }
            }
        }
    }
    let best = settled.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).map(|s| s.1);
    match best {
        Some(s) => Ok((s, work)),
        None => Err(format!("先导在梯子底（{} 步）仍读不出在目标内的步长误差", motion_core::units::MOST_STEPS)),
    }
}

/// The step errors of a pair's output looks, per output.
fn step_errors_by_output(read: &PairRead, outputs: usize) -> Vec<Vec<(Quantity, f64)>> {
    let mut by = vec![Vec::new(); outputs];
    for (i, look) in read.looks.iter().enumerate() {
        if let Some(k) = look.output {
            by[k].push((look.quantity, read.step_error(i)));
        }
    }
    by
}

#[cfg(test)]
mod tests;
