//! The one reading path (FINAL_8state_pipeline §2.5; spec `15_stats.md` §2): a level's trajectories reduced at its
//! reading times as they finish, their readings let go. The scout, the pilot, the product and the result read a level
//! through its tally alone.
//!
//! - **The reading times** are the outputs (t = 0 among them), nothing else (FINAL §2.5).
//! - **Per reading time**: every group's sums (`motion_stats::GroupSums`, the estimators' one input), the held
//!   readings' ∫x dt summed with their count (X̄(t), `13_node.md` §4) and the lift's tail summed over the counted
//!   trajectories (`Strict::lifted`). t = 0 reads the trajectory's start (`observe::observation`).
//! - **Per listed output** (`result::listed`): the held atoms' (r, κ), for the distributions alone.
//! - **The runs** stay, their readings emptied: the fate, the steps, the jumps, the photons, ∫x dt and the work.
//! - **The paths**, only where asked (`keep_paths`: each level the pilot runs at its τ, for the model error's reading
//!   on the trajectories of the result, FINAL §2.7): per run its start, its (r, κ) at the model error's grid of places
//!   while held (`Outcome::places`, `model_error::Reading::places`) and its last output read (`paths`), about 56 B per
//!   place and run, whatever the outputs (the 3D PGC example, 704 runs at 76 places: 3 MB).
//! - **Order**: a level's runs are added in their numbers' order, so every sum is the same bit for bit whatever the
//!   threads and however the runs were chunked. The groups are numbered from 0 without a gap (trajectory number /
//!   `GROUP`): every level runs whole groups from the first.
//! - **Memory** does not grow with the readings (they are let go) but does with the groups: per reading time and group
//!   one sum (`motion_stats::GroupSums`): the counts, the 32 rows and per axis the window's mean square, its Legendre
//!   coefficients and their squares (at most 14 each: the degree p ≤ 13 at a window of one period, `shape_degree`)
//!   and the push -- 128 numbers, about 1.3 kB with the vectors' headers. A level of g groups read at m outputs holds
//!   about 1.3 kB·g·m: the reference scenes (≤ 201 outputs, ≤ 103 groups) under 30 MB; the contract's worst (2000
//!   outputs, 2048 groups at `MOST_TRAJECTORIES`) about 5 GB. The pilot keeps each level it ran and a copy of each
//!   level that may stand (`Settled::tally`), so its peak is a few such levels at its own, smaller, counts. Besides:
//!   per run its outcome without readings (a few hundred bytes), and per listed output the held atoms' (r, κ).

use crate::model_error::Path;
use crate::observe::{group_of, observation_at, reading_at, Schedule};
use motion_core::{Vec3, Work};
use motion_stats::{GroupSums, Observation, Outputs};
use motion_step::{Fate, Outcome, Trajectory};
use rayon::prelude::*;

/// A level's readings reduced (module documentation).
#[derive(Clone, Debug, Default)]
pub(crate) struct Tally {
    /// The reading times (µs), ascending, t = 0 among them where read.
    times: Vec<f64>,
    /// Per reading time every group's sums.
    sums: Vec<GroupSums>,
    /// Per reading time Σ of the held readings' ∫x dt (x_pop, x_T) and their count.
    deviation: Vec<((f64, f64), usize)>,
    /// Per reading time Σ of the held readings' lift tails and the counted trajectories.
    lifted: Vec<(f64, usize)>,
    /// The listed outputs' times and per listed time the held atoms' (r, κ).
    listed: Vec<f64>,
    samples: Vec<Vec<(Vec3, Vec3)>>,
    /// The request's diagonal (the rows at t = 0).
    initial: Vec<f64>,
    /// The runs in their numbers' order, their readings let go.
    pub runs: Vec<(Trajectory, Outcome)>,
    /// The runs' paths where kept (module documentation).
    paths: Option<Vec<Path>>,
}

impl Tally {
    /// An empty tally read at `times` (ascending), the distributions' samples kept at `listed` (among the times).
    pub fn new(times: Vec<f64>, listed: Vec<f64>, initial: Vec<f64>) -> Tally {
        let n = times.len();
        let samples = vec![Vec::new(); listed.len()];
        Tally { times, sums: vec![GroupSums::new(initial.len()); n], deviation: vec![((0.0, 0.0), 0); n], lifted: vec![(0.0, 0); n], listed, samples, initial, runs: Vec::new(), paths: None }
    }

    /// Every run keeps its path (module documentation). Precondition: no run added yet, or the paths kept already.
    pub fn keep_paths(&mut self) {
        debug_assert!(self.runs.is_empty() || self.paths.is_some(), "a path for every run");
        self.paths.get_or_insert_with(Vec::new);
    }

    /// The runs' paths in their order, one per run; none where not kept.
    pub fn paths(&self) -> Option<&[Path]> {
        self.paths.as_deref()
    }

    /// The tally of the schedule's outputs (t = 0 among them), the distributions' samples at the listed outputs.
    pub fn of_schedule(schedule: &Schedule, initial: Vec<f64>) -> Tally {
        let listed = crate::result::listed(schedule.times.len()).into_iter().map(|k| schedule.times[k]).collect();
        Tally::new(schedule.times.clone(), listed, initial)
    }

    /// Runs added in their numbers' order, each read at every reading time and its readings let go. Precondition: the
    /// numbers past the last added; each run read at the tally's times after t = 0. Work: none counted (the
    /// estimators' sums count theirs).
    pub fn add(&mut self, runs: Vec<(Trajectory, Outcome)>) {
        if runs.is_empty() {
            return;
        }
        // Per time, the runs' observations in order (each time by itself on the pool).
        let initial = &self.initial;
        let per_time: Vec<Vec<Observation>> = self
            .times
            .par_iter()
            .map(|&t| runs.iter().map(|run| if t == 0.0 { at_start(initial, &run.0) } else { observation_at(run, t) }).collect())
            .collect();
        for (k, observations) in per_time.into_iter().enumerate() {
            for o in &observations {
                self.sums[k].add(o);
            }
            let t = self.times[k];
            for run in &runs {
                let outcome = &run.1;
                match reading_at(outcome, t) {
                    Some(r) => {
                        let d = &mut self.deviation[k];
                        d.0 = (d.0 .0 + r.deviation.0, d.0 .1 + r.deviation.1);
                        d.1 += 1;
                        let l = &mut self.lifted[k];
                        l.0 += r.lifted;
                        l.1 += 1;
                    }
                    None => self.lifted[k].1 += matches!(outcome.fate, Fate::Lost { t: lost } if lost <= t) as usize,
                }
            }
        }
        for (i, &t) in self.listed.iter().enumerate() {
            for (trajectory, outcome) in &runs {
                let held = if t == 0.0 { Some((trajectory.start.r, trajectory.start.kappa)) } else { reading_at(outcome, t).map(|r| (r.r, r.kappa)) };
                self.samples[i].extend(held);
            }
        }
        if let Some(paths) = &mut self.paths {
            for (trajectory, outcome) in &runs {
                let mut points = vec![(0.0, trajectory.start.r, trajectory.start.kappa)];
                points.extend(outcome.places.iter().copied());
                let lost = match outcome.fate {
                    Fate::Lost { t } => Some(t),
                    _ => None,
                };
                let reached = outcome.readings.last().map_or(0.0, |r| r.t);
                paths.push(Path { number: trajectory.start.trajectory, points, reached, lost });
            }
        }
        for (trajectory, mut outcome) in runs {
            debug_assert!(self.runs.last().is_none_or(|l| l.0.start.trajectory < trajectory.start.trajectory), "the runs in their numbers' order");
            outcome.readings = Vec::new();
            outcome.places = Vec::new();
            self.runs.push((trajectory, outcome));
        }
    }

    /// The groups read: the last run's group plus one (the groups from 0 without a gap).
    pub fn groups(&self) -> usize {
        self.runs.last().map_or(0, |(t, _)| group_of(t.start.trajectory) + 1)
    }

    /// The index of a reading time.
    fn at(&self, t: f64) -> usize {
        self.times.binary_search_by(|x| x.total_cmp(&t)).unwrap_or_else(|_| panic!("{t} µs is a reading time of the tally"))
    }

    /// Every output at the reading time t (`motion_stats::GroupSums::estimate`). Work: the estimator's.
    pub fn estimate(&self, t: f64, context: &motion_stats::Context) -> (Outputs, Work) {
        self.sums[self.at(t)].estimate(t, self.groups(), context)
    }

    /// `estimate` with each group left out (`GroupSums::estimate_leaves`).
    pub fn leaves(&self, t: f64, context: &motion_stats::Context) -> (Outputs, Vec<Outputs>, Work) {
        self.sums[self.at(t)].estimate_leaves(t, self.groups(), context)
    }

    /// Every output time's outputs, in the schedule's order (each time by itself on the pool, their work summed in
    /// order). Work: the estimators'.
    pub fn outputs(&self, schedule: &Schedule) -> (Vec<Outputs>, Work) {
        let per: Vec<(Outputs, Work)> = schedule.times.par_iter().map(|&t| self.estimate(t, &schedule.context)).collect();
        let mut work = Work::default();
        let mut all = Vec::with_capacity(per.len());
        for (o, w) in per {
            work += w;
            all.push(o);
        }
        (all, work)
    }

    /// X̄(t) (`13_node.md` §4; the old engine's `deviation_at`): the mean ∫x dt to t over the atoms held at t; zero
    /// where none is.
    pub fn held_deviation(&self, t: f64) -> (f64, f64) {
        let ((sum_pop, sum_t), held) = self.deviation[self.at(t)];
        if held == 0 {
            (0.0, 0.0)
        } else {
            (sum_pop / held as f64, sum_t / held as f64)
        }
    }

    /// The lift's tail on the shown rows at t (`Strict::lifted`): the held readings' `Reading::lifted` summed over the
    /// counted trajectories -- those read at t, and those lost before it --, as the rows' estimator sums and counts
    /// them; zero where none is counted.
    pub fn held_lift(&self, t: f64) -> f64 {
        let (sum, counted) = self.lifted[self.at(t)];
        if counted == 0 {
            0.0
        } else {
            sum / counted as f64
        }
    }

    /// The held atoms' (r, κ) at a listed output time, in the runs' order.
    pub fn samples(&self, t: f64) -> &[(Vec3, Vec3)] {
        let i = self.listed.iter().position(|&x| x == t).unwrap_or_else(|| panic!("{t} µs is a listed output"));
        &self.samples[i]
    }
}

/// t = 0: the request's diagonal and the instant window of the start's κ (`observe::at_start`).
fn at_start(initial: &[f64], trajectory: &Trajectory) -> Observation {
    crate::observe::at_start(initial, trajectory, group_of(trajectory.start.trajectory))
}

#[cfg(test)]
mod tests;
