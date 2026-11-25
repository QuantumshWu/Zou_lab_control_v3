//! The pilot and the step (spec `18_solve.md` §3; owner of "步长 τ、c" and of the judgement "步长",
//! `20_ownership.md` §1–§2).
//!
//! - **The first level** predicted from the scout's readings, τ* = τ_top·(c_allowed/ĉ_top)^{1/2}, taken onto the ladder.
//! - **Pairs**: τ and 2τ, the same trajectory, the same Brownian path, the same thresholds; read per analysis window,
//!   the worst window; the order checked with its sign; a third level 4τ counts only where its own level is asymptotic
//!   (`motion_stats::order_check`); the verdict `Read`'s three (`15_stats.md` §4): beyond -- the next level; within --
//!   settled; unclear -- by W, more trajectories or the next level.
//! - **The step by W ∝ N(τ)·w_µs(τ)**: N ∝ 1/(R² − c²) trajectories, R² = ε² − A²; w_µs read from the pilot's own τ
//!   and 2τ counts; the least W among the levels read clearly. The step's margin uses the selection's A
//!   (`17_select.md`), not priced at a zero model error.
//! - **`Settled`**: τ, each window's c, the pilot trajectories; the pilot's run-level trajectories stay in the result.
//! - **The recheck**: after the pilot, where `17_select.md` §6's condition holds, `recheck` on the pilot's run-level
//!   trajectories; failing, back to the selection for the next candidate, the stage Select sent.

use crate::scout::Ladder;
use motion_core::Work;
use motion_model::Model;
use motion_select::{Choice, Scouted};
use motion_step::{Outcome, Trajectory};

/// The settled step (spec §3).
#[derive(Clone, Debug)]
pub struct Settled {
    /// τ (µs).
    pub tau: f64,
    /// c per analysis window (the quantity's unit), the worst window's.
    pub step_errors: Vec<f64>,
    /// The analysis windows (start, end) (µs).
    pub windows: Vec<(f64, f64)>,
    /// The pilot's run-level trajectories and outcomes, kept in the result.
    pub runs: Vec<(Trajectory, Outcome)>,
}

/// The pilot on the chosen model (spec §3). Owner: "步长 τ、c"; judgement "步长". Precondition: `choice` the
/// selection's; `scouted` the scout's readings. Guarantee: τ the least W among the clearly read levels; c per window.
/// Work: the pairs' trajectories, counted.
pub(crate) fn pilot(model: &Model, ladder: &Ladder, scouted: &Scouted, choice: &Choice, seed: u64) -> Result<(Settled, Work), String> {
    todo!()
}
