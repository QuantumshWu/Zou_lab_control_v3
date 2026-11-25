//! The recheck, triggered by a verdict (spec `17_select.md` §6; owner of "复判" and of the judgement "复不复判",
//! `20_ownership.md` §1–§2) 【R2 §3.1】.
//!
//! - **When**: P complete without e_path, and incomplete or undecided with it.
//! - **How**: n paths from P's own pilot run-level trajectories, n the selection's last round's count, the strata
//!   alike; the reference's and P's A computed again, e_path now by x_P.
//! - **Result**: complete after the recheck, its A is used; incomplete, back to §4 for the next candidate.
//! - Whether it was done, and the A before and after, go into the run record (reader: the result's notes).
//! - Called by motion-solve after the pilot (`18_solve.md` §3).

use crate::convert::ModelErrors;
use crate::select::{Choice, Judgement};
use motion_core::Work;
use motion_step::{Outcome, Trajectory};

/// The recheck's result (spec §6).
#[derive(Clone, Debug)]
pub struct Recheck {
    /// Whether the condition held and the recheck was done.
    pub done: bool,
    /// The A before and after, per output time (empty when not done).
    pub before: Vec<ModelErrors>,
    pub after: Vec<ModelErrors>,
    pub judgement: Judgement,
}

/// The recheck on the pilot's run-level trajectories (spec §6; judgement "复不复判"). Precondition: `pilot_walks` P's
/// pilot trajectories with stored states. Guarantee: done exactly when the condition holds; the A recomputed with
/// e_path by x_P. Work: the paths' counted work.
pub fn recheck(choice: &Choice, pilot_walks: &[(Trajectory, Outcome)]) -> Result<(Recheck, Work), String> {
    todo!()
}
