//! Running trajectories (skeleton-added file: the scout, its top-up, the pilot and the product run trajectories by
//! this one function, `18_solve.md` §2 "用同一个函数").
//!
//! - A trajectory's number fixes its start (group = number / `GROUP`, its place in the group the rest; the group's
//!   Latin hypercube by `motion_stats::draw_group`) and, with the run's seed, every random number it draws
//!   (`10_core.md` §6). The same number at two steps or in two models is the same trajectory with common random
//!   numbers.
//! - The Brownian lattice is the scout's first-level companion step 2τ₀ for every run of the solve (`14_step.md` §7).
//! - Trajectories run in parallel, collected in the order of their numbers (`01_principles.md` §3.8); the work is
//!   summed in that order. Between chunks of whole groups the caller may send a checkpoint (`18_solve.md` §6).

use crate::observe::{observation_at, Schedule};
use crate::setup::Setup;
use motion_core::units::GROUP;
use motion_core::Work;
use motion_model::Model;
use motion_stats::{draw_group, Observation, Start};
use motion_step::{Outcome, State, Trajectory};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Mutex;

/// The run's trajectories' common inputs (spec intro).
pub(crate) struct Runner<'a> {
    pub setup: &'a Setup,
    pub schedule: &'a Schedule,
    pub seed: u64,
    /// The Brownian lattice width (µs), 2τ₀.
    pub lattice: f64,
    starts: Mutex<BTreeMap<u64, Vec<Start>>>,
}

impl<'a> Runner<'a> {
    pub fn new(setup: &'a Setup, schedule: &'a Schedule, seed: u64, lattice: f64) -> Runner<'a> {
        Runner { setup, schedule, seed, lattice, starts: Mutex::new(BTreeMap::new()) }
    }

    /// The groups' starts drawn where not yet drawn (in parallel, each a pure function of (seed, group)). Work: the
    /// draws' of the groups drawn now.
    fn draw(&self, groups: &[u64]) -> Work {
        let missing: Vec<u64> = {
            let have = self.starts.lock().unwrap();
            groups.iter().copied().filter(|g| !have.contains_key(g)).collect()
        };
        let components = self.setup.components();
        let drawn: Vec<(u64, Vec<Start>, Work)> = missing
            .par_iter()
            .map(|&g| {
                let (starts, w) = draw_group(self.seed, g, &components, self.setup.request.temperature_uk, self.setup.hbar_over_mass);
                (g, starts, w)
            })
            .collect();
        let mut work = Work::default();
        let mut have = self.starts.lock().unwrap();
        for (g, starts, w) in drawn {
            work += w;
            have.insert(g, starts);
        }
        work
    }

    /// The trajectory of a number. Precondition: its group drawn.
    fn trajectory(&self, number: u64) -> Trajectory {
        let group = number / GROUP as u64;
        let start = self.starts.lock().unwrap()[&group][(number % GROUP as u64) as usize];
        Trajectory { start, seed: self.seed, lattice: self.lattice, end: self.schedule.end, spacing: self.schedule.spacing }
    }

    /// The trajectories of the numbers run on the model at τ, in the numbers' order. Guarantee: bit-for-bit the same
    /// whatever the threads. Work: the draws' and the trajectories', summed in order.
    pub fn run(&self, model: &Model, numbers: &[u64], tau: f64) -> (Vec<(Trajectory, Outcome)>, Work) {
        self.run_at(model, numbers, tau, &[])
    }

    /// `run` reading also at the analysis times `points`, their windows added (`Schedule::with_points`): the same
    /// trajectories bit for bit (the readings change nothing), their readings at the points besides. Work: `run`'s.
    pub fn run_at(&self, model: &Model, numbers: &[u64], tau: f64, points: &[f64]) -> (Vec<(Trajectory, Outcome)>, Work) {
        let extended;
        let (stops, reads) = if points.is_empty() {
            (&self.schedule.stops, &self.schedule.reads)
        } else {
            extended = self.schedule.with_points(points);
            (&extended.0, &extended.1)
        };
        let mut groups: Vec<u64> = numbers.iter().map(|&n| n / GROUP as u64).collect();
        groups.dedup();
        let mut work = self.draw(&groups);
        let trajectories: Vec<Trajectory> = numbers.iter().map(|&n| self.trajectory(n)).collect();
        let runs: Vec<(Trajectory, Outcome)> = trajectories
            .into_par_iter()
            .map(|t| {
                let o = t.run(model, tau, stops, reads);
                (t, o)
            })
            .collect();
        for (_, o) in &runs {
            work += o.work;
        }
        (runs, work)
    }

    /// `run_at` in chunks of whole groups, `between` called after each chunk with every run so far (for the checkpoints,
    /// `18_solve.md` §6). The chunks change nothing of the result. Work: `run`'s.
    pub fn run_chunked(
        &self,
        model: &Model,
        numbers: &[u64],
        tau: f64,
        points: &[f64],
        done: &mut Vec<(Trajectory, Outcome)>,
        between: &mut dyn FnMut(&[(Trajectory, Outcome)]),
    ) -> Work {
        let chunk = GROUP * rayon::current_num_threads().max(1);
        let mut work = Work::default();
        for part in numbers.chunks(chunk) {
            let (runs, w) = self.run_at(model, part, tau, points);
            work += w;
            done.extend(runs);
            between(done);
        }
        work
    }

    /// The observations of runs at the analysis times `points` (`15_stats.md` §5): each run's trajectory run once more
    /// with the points among its reading times and their windows in its table -- bit-equal to the run itself, the
    /// readings bystanders -- so one pass reads every point and its windows, whatever their number. A run that ended
    /// before a point is lost or uncounted there. Returns `[point][run]`. Work: the passes'.
    pub fn observe_points(&self, model: &Model, tau: f64, runs: &[(Trajectory, Outcome)], points: &[f64]) -> (Vec<Vec<Observation>>, Work) {
        let (stops, reads) = self.schedule.with_points(points);
        let again: Vec<(Trajectory, Outcome)> = runs
            .par_iter()
            .map(|(t, _)| {
                let o = t.run(model, tau, &stops, &reads);
                (t.clone(), o)
            })
            .collect();
        let mut work = Work::default();
        for (_, o) in &again {
            work += o.work;
        }
        (points.iter().map(|&p| again.iter().map(|run| observation_at(run, p)).collect()).collect(), work)
    }
}

impl Runner<'_> {
    /// The walks' states for pricing (`walks::Replays::first_rung_cost`): each run's state at its stored states' times
    /// after t = 0 within the time it ran (`Trajectory::state_at` on the model it ran on), weighed by the lattice's
    /// spacing, the time each stands for; with the trajectory's number. Work: the replays', not counted (a price).
    pub fn walked_states(&self, model: &Model, runs: &[(Trajectory, Outcome)]) -> Result<Vec<(u64, State, f64)>, String> {
        let per: Vec<Vec<(u64, State, f64)>> = runs
            .par_iter()
            .map(|(trajectory, outcome)| {
                let ran = crate::observe::time_run(trajectory, outcome);
                outcome
                    .checkpoints
                    .iter()
                    .map(|c| c.t())
                    .filter(|&t| t > 0.0 && t < ran)
                    .filter_map(|t| trajectory.state_at(model, outcome, t).ok().map(|(s, _)| (trajectory.start.trajectory, s, trajectory.spacing)))
                    .collect()
            })
            .collect();
        Ok(per.into_iter().flatten().collect())
    }
}

/// The numbers of whole groups `from..to`.
pub(crate) fn numbers_of_groups(from: usize, to: usize) -> Vec<u64> {
    (from * GROUP..to * GROUP).map(|n| n as u64).collect()
}
