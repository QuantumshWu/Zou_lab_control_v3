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

use crate::observe::{analysis_windows, from_reading, group_of, time_run, Schedule};
use crate::setup::Setup;
use motion_core::units::GROUP;
use motion_core::Work;
use motion_model::Model;
use motion_stats::{draw_group, Observation, Start, Status};
use motion_step::{Fate, Outcome, Trajectory};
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
        let mut groups: Vec<u64> = numbers.iter().map(|&n| n / GROUP as u64).collect();
        groups.dedup();
        let mut work = self.draw(&groups);
        let trajectories: Vec<Trajectory> = numbers.iter().map(|&n| self.trajectory(n)).collect();
        let runs: Vec<(Trajectory, Outcome)> = trajectories
            .into_par_iter()
            .map(|t| {
                let o = t.run(model, tau, &self.schedule.stops, &self.schedule.reads);
                (t, o)
            })
            .collect();
        for (_, o) in &runs {
            work += o.work;
        }
        (runs, work)
    }

    /// `run` in chunks of whole groups, `between` called after each chunk with every run so far (for the checkpoints,
    /// `18_solve.md` §6). The chunks change nothing of the result. Work: `run`'s.
    pub fn run_chunked(
        &self,
        model: &Model,
        numbers: &[u64],
        tau: f64,
        done: &mut Vec<(Trajectory, Outcome)>,
        between: &mut dyn FnMut(&[(Trajectory, Outcome)]),
    ) -> Work {
        let chunk = GROUP * rayon::current_num_threads().max(1);
        let mut work = Work::default();
        for part in numbers.chunks(chunk) {
            let (runs, w) = self.run(model, part, tau);
            work += w;
            done.extend(runs);
            between(done);
        }
        work
    }

    /// The observation of a run at an analysis time t (`15_stats.md` §5), replayed from its stored states
    /// (`14_step.md` §10): the state at t from the last checkpoint at or before t; each axis's temperature window
    /// about t (`observe::analysis_windows`) from the last checkpoint at or before the windows' lower ends, on the
    /// run's window table with the analysis windows added after it, read at the time they close. A run that ended
    /// before t is lost or uncounted there; one that ended inside the windows has none. Guarantee: bit-equal to the
    /// original's state. Work: the replays'.
    pub fn observe_at(&self, model: &Model, tau: f64, run: &(Trajectory, Outcome), t: f64) -> (Observation, Work) {
        let (trajectory, outcome) = run;
        let group = group_of(trajectory.start.trajectory);
        let none = |status| Observation { group, status, rows: vec![], r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] };
        if time_run(trajectory, outcome) < t {
            let status = if matches!(outcome.fate, Fate::Lost { .. }) { Status::Lost } else { Status::Uncounted };
            return (none(status), Work::default());
        }
        let before = |at: f64| outcome.checkpoints.iter().take_while(|c| c.t() <= at).last();
        let Some(checkpoint) = before(t) else { return (none(Status::Uncounted), Work::default()) };
        let (reading, mut work) = trajectory.replay(model, tau, checkpoint, t, &self.schedule.reads);
        let mut observation = from_reading(&reading, group);
        if reading.held {
            let (at, windows) = analysis_windows(self.schedule, t);
            let lower = windows.iter().map(|w| w.lower).fold(t, f64::min);
            if let (Some(checkpoint), true) = (before(lower), time_run(trajectory, outcome) >= at) {
                let mut reads = self.schedule.reads.clone();
                reads.windows.extend(windows);
                let (closed, w) = trajectory.replay(model, tau, checkpoint, at, &reads);
                work += w;
                observation.windows = closed.windows;
            }
        }
        (observation, work)
    }
}

/// The numbers of whole groups `from..to`.
pub(crate) fn numbers_of_groups(from: usize, to: usize) -> Vec<u64> {
    (from * GROUP..to * GROUP).map(|n| n as u64).collect()
}
