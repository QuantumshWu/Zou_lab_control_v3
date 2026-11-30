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

use crate::observe::Schedule;
use crate::setup::Setup;
use motion_core::units::GROUP;
use motion_core::Work;
use motion_model::Model;
use motion_stats::{draw_group, Start};
use motion_step::{Outcome, State, Trajectory};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Mutex;

/// What a run asks of its trajectories besides their outputs: the analysis times read on the way (their windows
/// added, `Schedule::with_points`), and whether their states are kept for a later reader (`Trajectory::state_at`: the
/// selection's walks, the recheck, the pricing; AUDIT2_FINAL E11 -- a trajectory nobody reads the states of stores
/// none).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ask<'p> {
    pub points: &'p [f64],
    pub states: bool,
}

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

    /// The trajectory of a number, its states kept on the schedule's lattice or not at all. Precondition: its group
    /// drawn.
    fn trajectory(&self, number: u64, states: bool) -> Trajectory {
        let group = number / GROUP as u64;
        let start = self.starts.lock().unwrap()[&group][(number % GROUP as u64) as usize];
        let spacing = if states { self.schedule.spacing } else { f64::INFINITY };
        Trajectory { start, seed: self.seed, lattice: self.lattice, end: self.schedule.end, spacing }
    }

    /// The analysis times' candidates (`15_stats.md` §5; the old engine's `grid`, solve.rs l.2221): the step ends
    /// m·2τ₀ of the first rung's companion, a step end of every level the ladder runs -- the lattice --, the last the
    /// run's end.
    pub fn candidates(&self) -> Vec<f64> {
        let end = self.schedule.end;
        let last = (end / self.lattice).round().max(1.0) as usize;
        // LIMIT-G round 4 research (ZLC_C_OUTONLY): the candidates are the outputs alone (each at its nearest lattice
        // point at or after 2τ₀, the run's end kept), not every lattice point -- the readings only where the user reads.
        if std::env::var("ZLC_C_OUTONLY").is_ok() {
            let mut ms: Vec<usize> = self.schedule.times.iter().map(|&t| (t / self.lattice).round().max(1.0) as usize).filter(|&m| m < last).collect();
            ms.push(last);
            ms.sort_unstable();
            ms.dedup();
            return ms.into_iter().map(|m| if m == last { end } else { m as f64 * self.lattice }).collect();
        }
        (1..=last).map(|m| if m == last { end } else { m as f64 * self.lattice }).collect()
    }

    /// The trajectories of the numbers run on the model at τ, in the numbers' order, read at the outputs and at what
    /// `ask` asks: the same trajectories bit for bit whatever is read (the readings are bystanders), the readings at the
    /// points besides. Guarantee: bit-for-bit the same whatever the threads. Work: the draws' and the trajectories',
    /// summed in order.
    pub fn run(&self, model: &Model, numbers: &[u64], tau: f64, ask: Ask) -> (Vec<(Trajectory, Outcome)>, Work) {
        let extended;
        let (stops, reads) = if ask.points.is_empty() {
            (&self.schedule.stops, &self.schedule.reads)
        } else {
            extended = self.schedule.with_points(ask.points);
            (&extended.0, &extended.1)
        };
        let mut groups: Vec<u64> = numbers.iter().map(|&n| n / GROUP as u64).collect();
        groups.dedup();
        let mut work = self.draw(&groups);
        let trajectories: Vec<Trajectory> = numbers.iter().map(|&n| self.trajectory(n, ask.states)).collect();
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

    /// `run` in chunks of whole groups, `between` called after each chunk with every run so far (for the checkpoints,
    /// `18_solve.md` §6). The chunks change nothing of the result. Work: `run`'s.
    pub fn run_chunked(
        &self,
        model: &Model,
        numbers: &[u64],
        tau: f64,
        ask: Ask,
        done: &mut Vec<(Trajectory, Outcome)>,
        between: &mut dyn FnMut(&[(Trajectory, Outcome)]),
    ) -> Work {
        let chunk = GROUP * rayon::current_num_threads().max(1);
        let mut work = Work::default();
        for part in numbers.chunks(chunk) {
            let (runs, w) = self.run(model, part, tau, ask);
            work += w;
            done.extend(runs);
            between(done);
        }
        work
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
