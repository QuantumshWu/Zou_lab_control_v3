//! The product run (spec `18_solve.md` §4; owner of "批次与停", `20_ownership.md` §1).
//!
//! - Whole groups in batches at the settled τ, one level, every trajectory to the run's end.
//! - After each batch: read at the analysis and output times; the stop by `15_stats.md` §6.
//! - **A batch's size**: the trajectories each look needs, at most doubling the total a batch; the need from the
//!   statistics' margin R² = ε² − A² − c² by N^{−1/2}; on the shown quantities no fewer than the unseen share gives.
//! - **Stop**: every quantity under a target within it; or `MOST_TRAJECTORIES`. A look with A² + c² ≥ ε², which no
//!   trajectory count lowers, is not chased; it is flagged in the ledger.

use crate::messages::Message;
use crate::pilot::Settled;
use motion_core::Work;
use motion_model::Model;
use motion_select::Choice;
use motion_stats::Ledger;
use motion_step::{Outcome, Trajectory};

/// The product's trajectories and its ledger (skeleton-added).
#[derive(Clone, Debug)]
pub(crate) struct Run {
    pub runs: Vec<(Trajectory, Outcome)>,
    pub ledger: Ledger,
}

/// The next batch's size from the looks' needs (spec §4). Guarantee: at most the current total; whole groups; within
/// `MOST_TRAJECTORIES`. Work: a few per look.
pub(crate) fn batch_size(current: usize, needs: &[f64]) -> usize {
    todo!()
}

/// The product run to the stop (spec §4). Owner: "批次与停". Precondition: `settled` the pilot's, its run-level
/// trajectories counted first. Guarantee: stopped by the evidence or at `MOST_TRAJECTORIES`; a checkpoint between
/// batches. Work: the trajectories', counted.
pub(crate) fn product(model: &Model, settled: &Settled, choice: &Choice, seed: u64, send: &mut dyn FnMut(Message)) -> Result<(Run, Work), String> {
    todo!()
}
