//! The scout (spec `18_solve.md` §2; owner of "梯子、第一级、侦察" and "侦察的补跑" (`top_up`),
//! `20_ownership.md` §1).
//!
//! - **The model**: G; where G runs away at every start, up the structural chain (`17_select.md` §1).
//! - **The step ladder**: rungs the run's length over even numbers, below a rung its half; the companion level's step
//!   twice the run level's, the run's length a whole multiple of the companion step. The first level: the largest rung
//!   within the physical prior's step with itself and its double inside the stability edge (`motion_step::stable`);
//!   the prior -- T's step error goes as (k·v_T·τ)², v_T the initial ensemble's thermal speed, k the light pattern's
//!   largest wave number left in the trajectory model's Doppler frame -- takes `STEP_SHARE` of T's allowance. The
//!   ladder's bottom the step of `MOST_STEPS` steps; still unstable there, the request is refused with its message.
//! - **What runs**: the first trajectory of each of the first 11 groups, in pairs at τ₀ and 2τ₀ -- the same
//!   trajectory, the same jumps' draws, the same Brownian path; 11 groups match the pilot's 88 trajectories 【R2 §2.3】.
//!   The pair reads the step error per window (the pilot's same function, §3) and the work per µs w_µs(τ₀), w_µs(2τ₀).
//! - **`Scouted`**: the trajectories with stored states (the selection's paths and walks), the τ/2τ readings and the
//!   G step τ*_G they predict, w_µs, every trajectory's loss time.
//! - **The top-up**: where the selection's doubling needs more paths than there are trajectories
//!   (`17_select.md` §5), G runs more single-stratum trajectories at τ*_G by the same function, numbered on as a group
//!   prefix, the random numbers by count, so bit-for-bit reproducible. With P = G the topped-up trajectories count as
//!   the pilot's, which adds their 2τ* stratum.

use motion_core::Work;
use motion_model::Model;
use motion_select::{Scouted, TopUp};
use motion_step::Stability;

/// The step ladder (spec §2).
#[derive(Clone, Debug, PartialEq)]
pub struct Ladder {
    /// The run's length (µs).
    pub length: f64,
    /// The rungs (µs), descending, to the bottom `length / MOST_STEPS`.
    pub rungs: Vec<f64>,
    /// The first level (an index into `rungs`).
    pub first: usize,
}

/// The ladder and its first level (spec §2). Owner: "梯子、第一级". Precondition: `prior` the physical prior's step
/// (µs). Guarantee: the first level and its double inside the stability edge; refused when the bottom is still
/// unstable. Work: per rung one `stable`.
pub(crate) fn ladder(length: f64, prior: f64, stability: &Stability) -> Result<Ladder, String> {
    todo!()
}

/// The scout on the model (G or the chain's next) (spec §2). Owner: "侦察". Precondition: the ladder's first level.
/// Guarantee: 11 pairs at τ₀ and 2τ₀ with common random numbers; the readings, τ*_G, w_µs and loss times. Work: the
/// trajectories', counted.
pub(crate) fn scout(model: &Model, ladder: &Ladder, seed: u64) -> Result<(Scouted, Work), String> {
    todo!()
}

/// The top-up of the scout on G at τ*_G (spec §2; owner "侦察的补跑"; the selection's `TopUp`).
pub(crate) struct ScoutTopUp<'a> {
    pub model: &'a Model,
    pub seed: u64,
}

impl TopUp for ScoutTopUp<'_> {
    /// n more single-stratum G trajectories at τ*_G, numbered on as a group prefix. Guarantee: bit-for-bit
    /// reproducible. Work: the trajectories'.
    fn top_up(&mut self, scouted: &mut Scouted, n: usize) -> Result<Work, String> {
        todo!()
    }
}
