//! Running trajectories (the scout, its top-up, the pilot and the product run trajectories by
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
use motion_step::{Outcome, Trajectory};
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
    /// Where the runs are counted for the messages (`messages::Pace`); read by no run.
    pace: Option<std::sync::Arc<crate::messages::Pace>>,
}

impl<'a> Runner<'a> {
    pub fn new(setup: &'a Setup, schedule: &'a Schedule, seed: u64, lattice: f64) -> Runner<'a> {
        Runner { setup, schedule, seed, lattice, starts: Mutex::new(BTreeMap::new()), pace: None }
    }

    /// The runner with its runs counted on `pace`.
    pub fn paced(mut self, pace: std::sync::Arc<crate::messages::Pace>) -> Runner<'a> {
        self.pace = Some(pace);
        self
    }

    fn asked(&self, n: usize) {
        if let Some(pace) = &self.pace {
            pace.ask(n);
        }
    }

    fn ran(&self) {
        if let Some(pace) = &self.pace {
            pace.ran();
        }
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
                let (starts, w) = draw_group(self.seed, g, &components, self.setup.temperature_uk, self.setup.hbar_over_mass);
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

    /// The trajectories of the numbers, their groups drawn where not yet (`draw`). Work: the draws'.
    pub fn trajectories(&self, numbers: &[u64]) -> (Vec<Trajectory>, Work) {
        let mut groups: Vec<u64> = numbers.iter().map(|&n| n / GROUP as u64).collect();
        groups.dedup();
        let work = self.draw(&groups);
        (numbers.iter().map(|&n| self.trajectory(n)).collect(), work)
    }

    /// The trajectory of a number. Precondition: its group drawn.
    fn trajectory(&self, number: u64) -> Trajectory {
        let group = number / GROUP as u64;
        let start = self.starts.lock().unwrap()[&group][(number % GROUP as u64) as usize];
        Trajectory { start, seed: self.seed, lattice: self.lattice, end: self.schedule.end }
    }

    /// The trajectories of the numbers run on the model at τ, in the numbers' order, read at the outputs alone
    /// (FINAL_8state_pipeline §2.5) with their windows. Guarantee: bit-for-bit the same whatever the threads. Work: the
    /// draws' and the trajectories', summed in order.
    pub fn run(&self, model: &Model, numbers: &[u64], tau: f64) -> (Vec<(Trajectory, Outcome)>, Work) {
        let (stops, reads) = (&self.schedule.stops, &self.schedule.reads);
        let (trajectories, mut work) = self.trajectories(numbers);
        self.asked(trajectories.len());
        let runs: Vec<(Trajectory, Outcome)> = trajectories
            .into_par_iter()
            .map(|t| {
                let o = t.run(model, tau, stops, reads);
                self.ran();
                (t, o)
            })
            .collect();
        for (_, o) in &runs {
            work += o.work;
        }
        (runs, work)
    }

    /// `run` in chunks of a group per thread, each chunk's runs handed to `fold` in their numbers' order as it ends
    /// (the caller reduces them, `Tally::add`, and may send an interim result, `18_solve.md` §6): a chunk's readings
    /// are let go before the next runs. The chunks change nothing of the result. Work: `run`'s.
    pub fn run_chunked(&self, model: &Model, numbers: &[u64], tau: f64, fold: &mut dyn FnMut(Vec<(Trajectory, Outcome)>)) -> Work {
        let chunk = GROUP * rayon::current_num_threads().max(1);
        let mut work = Work::default();
        for part in numbers.chunks(chunk) {
            let (runs, w) = self.run(model, part, tau);
            work += w;
            fold(runs);
        }
        work
    }

    /// `run_chunked` on several levels at once (the pilot's τ and 2τ, the scout's): the k-th chunk of every level run
    /// as one batch, each chunk then handed to `fold` with its level's index, the levels in their order. Within a batch
    /// the trajectories are taken from one queue by the pool's threads, the longest first by `cost` (per level per
    /// number its predicted work; any order of them, a tie by level and number): a level's last runs then end beside
    /// another's, not each level's tail alone before a barrier. The queue's order and the threads change no result:
    /// each run lands by its place, the groups are drawn and the work summed per level, per chunk, as `run_chunked`
    /// does level after level. Work: per level `run_chunked`'s.
    pub fn run_levels(&self, model: &Model, levels: &[(&[u64], f64, &[f64])], fold: &mut dyn FnMut(Vec<(usize, Vec<(Trajectory, Outcome)>)>)) -> Vec<Work> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (stops, reads) = (&self.schedule.stops, &self.schedule.reads);
        let threads = rayon::current_num_threads().max(1);
        let chunk = GROUP * threads;
        // The groups drawn in `run_chunked`'s order (level after level, chunk after chunk): each chunk's draws its own.
        let mut parts: Vec<Vec<(Vec<Trajectory>, Work)>> = Vec::with_capacity(levels.len());
        for (numbers, _, _) in levels {
            parts.push(numbers.chunks(chunk).map(|part| self.trajectories(part)).collect());
        }
        let mut works = vec![Work::default(); levels.len()];
        let batches = parts.iter().map(|p| p.len()).max().unwrap_or(0);
        // The batch before's chunks, folded before the next batch starts: `fold` sees the same chunks in the same order
        // (a batch's together, at most one a level, in the levels' order), each batch's before the next's, only sooner
        // than after the last; its own parallel work (`Tally::add`, the levels side by side) has the whole pool, never a
        // batch's queue ahead of it.
        let mut ended: Vec<(usize, Vec<(Trajectory, Outcome)>)> = Vec::new();
        for k in 0..batches {
            // The batch's jobs (level, place in its chunk), the longest predicted first.
            let mut jobs: Vec<(usize, usize, f64)> = Vec::new();
            for (l, p) in parts.iter().enumerate() {
                if let Some((trajectories, _)) = p.get(k) {
                    let costs = levels[l].2;
                    jobs.extend((0..trajectories.len()).map(|i| (l, i, costs.get(k * chunk + i).copied().unwrap_or(0.0))));
                }
            }
            jobs.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
            let slots: Vec<Vec<std::sync::OnceLock<Outcome>>> =
                parts.iter().map(|p| p.get(k).map_or(Vec::new(), |(t, _)| (0..t.len()).map(|_| std::sync::OnceLock::new()).collect())).collect();
            let next = AtomicUsize::new(0);
            self.asked(jobs.len());
            let before = std::mem::take(&mut ended);
            if !before.is_empty() {
                fold(before);
            }
            rayon::in_place_scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|_| loop {
                        let j = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(l, i, _)) = jobs.get(j) else { break };
                        let t = &parts[l][k].0[i];
                        let _ = slots[l][i].set(t.run(model, levels[l].1, stops, reads));
                        self.ran();
                    });
                }
                // This thread then joins the batch's queue (the scope's end).
            });
            for (l, level) in slots.into_iter().enumerate() {
                let Some((trajectories, drawn)) = parts[l].get_mut(k).map(std::mem::take) else { continue };
                let mut w = drawn;
                let runs: Vec<(Trajectory, Outcome)> = trajectories
                    .into_iter()
                    .zip(level)
                    .map(|(t, o)| {
                        let o = o.into_inner().expect("every job ran");
                        w += o.work;
                        (t, o)
                    })
                    .collect();
                works[l] += w;
                ended.push((l, runs));
            }
        }
        if !ended.is_empty() {
            fold(ended);
        }
        works
    }
}

/// The numbers of whole groups `from..to`.
pub(crate) fn numbers_of_groups(from: usize, to: usize) -> Vec<u64> {
    (from * GROUP..to * GROUP).map(|n| n as u64).collect()
}
