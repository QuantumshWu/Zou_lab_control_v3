//! The run's schedule and the readings as the estimators take them (skeleton-added file: `18_solve.md` §2–§4 read
//! the outputs on every level; the window table and the conversion of `motion_step::Reading` to
//! `motion_stats::Observation` live here, the estimators themselves in `motion_stats::estimate`).
//!
//! - **The windows** (`15_stats.md` §2.1): per output t_k and lab axis a, half a trap period of the reported trap's
//!   axis frequency ω_a on either side, cut at t = 0 so that it stays centred: h = min(π/ω_a, t_k); the origin of the
//!   time powers the output itself; the degree `motion_stats::shape_degree(ω_a·h)`.
//! - **The run's end**: the last output plus its longest half window, so that every window closes inside the run:
//!   end = t_last + min(max_a π/ω_a, t_last).
//! - **The checkpoints' spacing** (`14_step.md` §10): the largest end/2^j at or below a quarter of the shortest
//!   window (one period of the fastest axis).
//! - **The analysis times' windows** (`analysis_windows`): T is read at an analysis time too, its windows cut at
//!   both ends of the run; a run reads them when its reading times and window table hold them (`with_points`).
//! - **t = 0** shows the initial ensemble (`15_stats.md` §1): its rows the request's diagonal, its windows the instant
//!   at the start -- the integrals of the constant initial κ over a unit span, degree 0 -- so T there is the
//!   ensemble's kinetic temperature and no push is read.
//! - **Counting** (`15_stats.md` §2.3): a trajectory counts at an output where it has a result there, held or lost; a
//!   lost one before the output is lost there; unresolved and failed ones are uncounted after they ended.

use rayon::prelude::*;
use std::borrow::Borrow;
use crate::setup::Setup;
use motion_atom::Trap;
use motion_core::units::GROUP;
use motion_core::Work;
use motion_stats::{estimate, shape_degree, AxisWindow, Context, Observation, Outputs, Status};
use motion_step::{Fate, Outcome, Reads, Reading, Trajectory, Window};
use std::f64::consts::PI;

/// The output times, their windows, the run's end and the checkpoints' spacing (spec intro).
#[derive(Clone, Debug)]
pub(crate) struct Schedule {
    /// The request's output times (µs), t₀ = 0.
    pub times: Vec<f64>,
    /// Per output and lab axis the window's half width h (µs).
    pub halves: Vec<[f64; 3]>,
    /// The run's end (µs).
    pub end: f64,
    /// The shortest window (µs): one period of the fastest lab axis.
    pub window: f64,
    /// The checkpoints' spacing (µs).
    pub spacing: f64,
    /// The reading times: every output after t = 0.
    pub stops: Vec<f64>,
    /// The window table.
    pub reads: Reads,
    /// The estimators' context: ħ/m and the reported trap's lab-axis frequencies.
    pub context: Context,
}

impl Schedule {
    /// The schedule of the output times on the reported trap (spec intro). Precondition: times from 0, ascending,
    /// at least two; the trap's frequencies positive. Work: none counted (set-up).
    pub fn new(times: &[f64], reported: &Trap, hbar_over_mass: f64) -> Schedule {
        let omega = reported.frequencies;
        let last = *times.last().expect("at least two output times");
        let halves: Vec<[f64; 3]> = times.iter().map(|&t| omega.map(|w| (PI / w).min(t))).collect();
        let longest = omega.iter().fold(0.0_f64, |m, &w| m.max(PI / w));
        let end = last + longest.min(last);
        let window = 2.0 * PI / omega.iter().fold(0.0_f64, |m, &w| m.max(w));
        let mut spacing = end;
        while spacing > window / 4.0 {
            spacing *= 0.5;
        }
        let stops: Vec<f64> = times.iter().copied().filter(|&t| t > 0.0).collect();
        let mut windows = Vec::new();
        for (k, &t) in times.iter().enumerate() {
            if t > 0.0 {
                for axis in 0..3 {
                    let h = halves[k][axis];
                    windows.push(Window { at: t, axis, lower: t - h, upper: t + h, degree: shape_degree(omega[axis] * h) });
                }
            }
        }
        Schedule {
            times: times.to_vec(),
            halves,
            end,
            window,
            spacing,
            stops,
            reads: Reads { windows },
            context: Context { hbar_over_mass, trap_frequencies: omega },
        }
    }
}

/// The temperature windows of an analysis time t (`15_stats.md` §5: each axis's T is read there too): per lab axis
/// half a period on either side, cut at t = 0 and at the run's end so that it stays centred,
/// h = min(π/ω_a, t, end − t), its origin t, its degree `shape_degree(ω_a·h)`, belonging to the reading at t (the run
/// fills it once it passes the upper end). Work: none counted.
pub(crate) fn analysis_windows(schedule: &Schedule, t: f64) -> Vec<Window> {
    let omega = schedule.context.trap_frequencies;
    let halves = omega.map(|w| (PI / w).min(t).min(schedule.end - t));
    (0..3)
        .filter(|&a| halves[a] > 0.0)
        .map(|a| Window { at: t, axis: a, lower: t - halves[a], upper: t + halves[a], degree: shape_degree(omega[a] * halves[a]) })
        .collect()
}

impl Schedule {
    /// The reading times and the window table with the analysis times `points` added (`analysis_windows`; an output
    /// time among them keeps its own windows). Work: none counted.
    pub fn with_points(&self, points: &[f64]) -> (Vec<f64>, Reads) {
        let mut stops: Vec<f64> = self.stops.iter().chain(points).copied().filter(|&t| t > 0.0).collect();
        stops.sort_by(f64::total_cmp);
        stops.dedup();
        let mut reads = self.reads.clone();
        for &p in points {
            if p > 0.0 && !self.stops.contains(&p) {
                reads.windows.extend(analysis_windows(self, p));
            }
        }
        (stops, reads)
    }
}

/// The group of a trajectory number./// The group of a trajectory number.
pub(crate) fn group_of(trajectory: u64) -> usize {
    (trajectory / GROUP as u64) as usize
}

/// The observation of one trajectory at the output k (spec intro, # Counting).
/// `initial` the request's diagonal (32), the rows at t = 0.
pub(crate) fn observation(initial: &[f64], schedule: &Schedule, run: &(Trajectory, Outcome), k: usize) -> Observation {
    let (trajectory, _) = run;
    let group = group_of(trajectory.start.trajectory);
    let t = schedule.times[k];
    if t == 0.0 {
        return at_start(initial, trajectory, group);
    }
    observation_at(run, t)
}

/// The observation of a run at a reading time t > 0 it was run with (spec intro, # Counting).
pub(crate) fn observation_at(run: &(Trajectory, Outcome), t: f64) -> Observation {
    let (trajectory, outcome) = run;
    let group = group_of(trajectory.start.trajectory);
    match reading_at(outcome, t) {
        Some(r) => from_reading(r, group),
        None => {
            let status = match outcome.fate {
                Fate::Lost { t: lost } if lost <= t => Status::Lost,
                _ => Status::Uncounted,
            };
            Observation { group, status, rows: vec![], r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] }
        }
    }
}

/// The observation of a reading (replayed ones too).
pub(crate) fn from_reading(r: &Reading, group: usize) -> Observation {
    let status = if r.held { Status::Held } else { Status::Lost };
    Observation { group, status, rows: r.rows.clone(), r: r.r, kappa: r.kappa, windows: r.windows.clone() }
}

/// The reading of an outcome at the time t, where the trajectory reached it.
pub(crate) fn reading_at(outcome: &Outcome, t: f64) -> Option<&Reading> {
    outcome.readings.binary_search_by(|r| r.t.total_cmp(&t)).ok().map(|i| &outcome.readings[i])
}

/// t = 0: the request's diagonal and the instant window of the initial κ (spec intro).
fn at_start(initial: &[f64], trajectory: &Trajectory, group: usize) -> Observation {
    let rows = initial.to_vec();
    let kappa = trajectory.start.kappa;
    let instant = |k: f64| Some(AxisWindow { lower: 0.0, origin: 0.0, scale: 1.0, one: 1.0, kappa: k, kappa2: k * k, moments: vec![k] });
    Observation { group, status: Status::Held, rows, r: trajectory.start.r, kappa, windows: [instant(kappa[0]), instant(kappa[1]), instant(kappa[2])] }
}

/// The groups the runs read: the distinct groups of their trajectories.
pub(crate) fn groups_of(runs: &[(Trajectory, Outcome)]) -> usize {
    let mut groups: Vec<usize> = runs.iter().map(|(t, _)| group_of(t.start.trajectory)).collect();
    groups.sort_unstable();
    groups.dedup();
    groups.len()
}

/// Every output from the runs (spec intro): one `motion_stats::estimate` per output time. Work: the estimators'.
pub(crate) fn outputs(setup: &Setup, schedule: &Schedule, runs: &[(Trajectory, Outcome)]) -> (Vec<Outputs>, Work) {
    outputs_of(&setup.initial(), schedule, runs)
}

/// `outputs` on the request's diagonal `initial`. The runs' groups are numbered 0..g in their order for the
/// estimators -- whatever groups they are (a batch of new groups, a checkpoint's runs so far): `estimate` takes the
/// groups 0..g. Work: the estimators'.
pub(crate) fn outputs_of<R: Borrow<(Trajectory, Outcome)> + Sync>(initial: &[f64], schedule: &Schedule, runs: &[R]) -> (Vec<Outputs>, Work) {
    let mut labels: Vec<usize> = runs.iter().map(|run| group_of(run.borrow().0.start.trajectory)).collect();
    labels.sort_unstable();
    labels.dedup();
    let rank = |o: Observation| Observation { group: labels.binary_search(&o.group).expect("a run's group"), ..o };
    // Each output time by itself on the pool, gathered in the times' order and its work summed in it.
    let per: Vec<(Outputs, Work)> = schedule
        .times
        .par_iter()
        .enumerate()
        .map(|(k, &t)| {
            let observations: Vec<Observation> = runs.iter().map(|run| rank(observation(initial, schedule, run.borrow(), k))).collect();
            estimate(t, &observations, labels.len(), &schedule.context)
        })
        .collect();
    let mut work = Work::default();
    let mut all = Vec::with_capacity(per.len());
    for (o, w) in per {
        work += w;
        all.push(o);
    }
    (all, work)
}

/// The mean emitted photon k² over the runs' jumps (rad²/µm²), none without a jump (`01_principles.md` §2, T_sc).
pub(crate) fn photon_k2<R: Borrow<(Trajectory, Outcome)>>(runs: &[R]) -> Option<f64> {
    let jumps: u64 = runs.iter().map(|run| run.borrow().1.jumps).sum();
    let sum: f64 = runs.iter().map(|run| run.borrow().1.photon_k2).sum();
    (jumps > 0).then(|| sum / jumps as f64)
}

/// The time a trajectory ran (µs): to its end, or to where it ended.
pub(crate) fn time_run(trajectory: &Trajectory, outcome: &Outcome) -> f64 {
    match outcome.fate {
        Fate::Held => trajectory.end,
        Fate::Lost { t } | Fate::Unresolved { t } | Fate::Failed { t, .. } => t,
    }
}

#[cfg(test)]
mod tests;
