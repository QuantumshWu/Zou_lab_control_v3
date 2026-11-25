//! The internal state's propagation B (spec `14_step.md` §2; owner of "内态传播、跟随与跳步" and of the judgement
//! "一步跟随还是跳步" (`route`), `20_ownership.md` §1–§2).
//!
//! - The position rests at r_h; the internal state walks the straight path r_h + v_m(t − t_m), the path's phase exact.
//!   In the cluster's Doppler frame ψ_s = e^{iK_s·v(t − t_m)}·x_s, x evolving under Ĥ(t).
//! - **Decomposition**: Ĥ(s) = Ĥ₀ + D(s), Ĥ₀ = G₀(0) the step middle node's rest group (the atom's own frequencies:
//!   detunings, light shifts, decay), D(s) the change along the path and the model's exact tones.
//! - **Ĥ₀ exactly**: the block decomposition (`motion_model::decompose`); in the eigenbasis phases and decays are
//!   factors; the state at any time in the step n exponentials and two n² products, independent of the step.
//! - **D**: explicit models (with excited states) three nodes a step, the middle and the ends: the rest group's change
//!   sA + s²B, the tones' envelopes C + sA + s²B times the exact e^{iνs}. All-ground models (split or not) one node a
//!   step: the rest group and every tone's envelope at the middle's value, every tone on its exact phase; with no tone
//!   D = 0 and the propagation exact.
//! - **Follow or skip**, per element and by cost: a pair of Ĥ₀ that turns far between the nodes at its combination
//!   frequency ω_ab + ν, where following leaves no more error than skipping, follows the change (a second-order time
//!   polynomial: the generator's eigenvectors along the path); the rest takes the interaction picture's two skips
//!   (Magnus's first term, the elements' rotation integrated exactly, quintic interpolation between nodes). Which
//!   beats are tones is decided alike. `route` compares the two ways' remaining error terms, no fixed number.
//! - **Order**: three nodes are Simpson (generator and gradient fourth order); a skip leaves Magnus's second term
//!   (fifth); a followed pair leaves (k·v·h·V/ω)². The global order is the splitting's second.

use motion_core::{Work, C64};

/// One element's way through the step (spec §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Follow the change: the generator's eigenvectors along the path.
    Follow,
    /// The interaction picture's two skips (Magnus's first term).
    Skip,
}

/// The two ways' remaining error terms for one element or beat (skeleton-added input of `route`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RouteEntry {
    /// The error following leaves, (k·v·h·V/ω)².
    pub follow: f64,
    /// The error skipping leaves, Magnus's second term.
    pub skip: f64,
}

/// The route of one element (spec §2; judgement "一步跟随还是跳步"). Guarantee: Follow iff its remaining error is no
/// more than the skip's; no fixed number. Work: 1.
pub(crate) fn route(entry: &RouteEntry) -> Route {
    todo!()
}

/// One step's propagator of x: Ĥ₀'s block decomposition with D's interaction-picture parts (spec §2).
#[derive(Clone, Debug)]
pub(crate) struct Picture {
    /// The step's length (µs).
    pub tau: f64,
}

impl Picture {
    /// x at the step's fraction s ∈ [−½, ½] from x at its start (dense output). Precondition: s within the step.
    /// Guarantee: the step's order above. Work: n `ELEMENTARY` + 2n² `COMPLEX` + D's skips.
    pub fn state_at(&self, x0: &[C64], s: f64) -> (Vec<C64>, Work) {
        todo!()
    }
}
