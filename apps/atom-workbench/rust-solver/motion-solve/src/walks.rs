//! What the selection and the recheck read of the solve's runs (skeleton-added file: `motion_select::Walks`, the
//! coordinator's interface of 2026-11-25; `16_refold_paths.md` §9–§10, `17_select.md` §4 step 3, §6), and the
//! targets' floors (`motion_select::Floors`).
//!
//! - **A walk's state at any time**: the run replayed from its stored states (`14_step.md` §10) on the model and at
//!   the step it ran -- the scout's trajectories on the scout's model at τ₀ for the selection, the pilot's run-level
//!   trajectories on P at the pilot's τ for the recheck --; the ground block of ρ = ψψ† (`Trajectory::state_at`'s
//!   normalized ψ on P, in the node's frame) with its coherences, normalized to trace one.
//! - **A candidate's cost** (`17_select.md` §4 step 3): a short scout at the candidate's own step by the scout's same
//!   pair (`pilot::pair`): the first `WALKS` trajectories of the scout (the first of each of the first groups) at τ₀
//!   and 2τ₀ on the candidate, its own step τ*_P predicted from that pair and taken onto the ladder, and the same
//!   trajectories run at τ*_P where it is another rung; the work per µs read there.
//! - **The floors**: T_sc from the scout's photons (`Outcome::photon_k2`/`jumps`) and the reported trap
//!   (`looks::Scales`); the shortest temperature window's half width, π over the fastest lab-axis frequency.

use crate::looks::Scales;
use crate::observe::{photon_k2, Schedule};
use crate::pilot::{pair, predicted};
use crate::runs::Runner;
use crate::scout::{scout_numbers, work_per_us, Ladder};
use motion_atom::GROUND;
use motion_core::units::WALKS;
use motion_core::{Work, C64};
use motion_model::Model;
use motion_select::{Floors, WalkState, Walks};
use motion_step::{Outcome, Trajectory};

/// The walks of one set of runs: the model they ran on (their step is in their stored states) (spec intro).
pub(crate) struct Replays<'a> {
    pub runner: &'a Runner<'a>,
    pub model: &'a Model,
    pub ladder: &'a Ladder,
}

impl Walks for Replays<'_> {
    fn state_at(&self, run: &(Trajectory, Outcome), t: f64) -> Result<WalkState, String> {
        let (trajectory, outcome) = run;
        // Err after the trajectory's loss, unresolved stop or failure: a state there is held.
        let (state, _) = trajectory.state_at(self.model, outcome, t)?;
        Ok(WalkState { t: state.t, held: true, r: state.r, kappa: state.kappa, ground: ground_block(&state.psi)? })
    }

    fn scout_cost(&mut self, candidate: &Model) -> Result<(f64, Work), String> {
        let numbers: Vec<u64> = scout_numbers().into_iter().take(WALKS).collect();
        let tau = self.ladder.rungs[self.ladder.first];
        let (runs, mut work) = self.runner.run(candidate, &numbers, tau);
        let (companions, w) = self.runner.run(candidate, &numbers, 2.0 * tau);
        work += w;
        let setup = self.runner.setup;
        let read = pair(&setup.initial(), setup.hbar_over_mass, self.runner.schedule, &runs, &companions, None);
        work += read.work;
        let own = self.ladder.rungs[self.ladder.onto(predicted(tau, &read.reads)).unwrap_or(self.ladder.first)];
        if own == tau {
            return Ok((work_per_us(&runs), work));
        }
        let (at_own, w) = self.runner.run(candidate, &numbers, own);
        work += w;
        Ok((work_per_us(&at_own), work))
    }
}

/// The ground block of ρ = ψψ† (ψ on P, its ground states first), GROUND × GROUND row-major, normalized to trace one.
pub(crate) fn ground_block(psi: &[C64]) -> Result<Vec<C64>, String> {
    if psi.len() < GROUND {
        return Err(format!("a state of {} components does not hold the {GROUND} ground states", psi.len()));
    }
    let mut block = Vec::with_capacity(GROUND * GROUND);
    for i in 0..GROUND {
        for j in 0..GROUND {
            block.push(psi[i] * psi[j].conj());
        }
    }
    let trace: f64 = (0..GROUND).map(|i| block[i * GROUND + i].re).sum();
    if !(trace > 0.0) {
        return Err("the ground block has no population".into());
    }
    Ok(block.into_iter().map(|x| x.scale(1.0 / trace)).collect())
}

/// The targets' floors from the scout's runs and the schedule (spec intro).
pub(crate) fn floors(runs: &[(Trajectory, Outcome)], schedule: &Schedule, hbar_over_mass: f64) -> Floors {
    let scales = Scales::of(photon_k2(runs), schedule.context.trap_frequencies, hbar_over_mass);
    Floors { t_sc: scales.t_sc, half_width: 0.5 * schedule.window }
}

#[cfg(test)]
mod tests;
