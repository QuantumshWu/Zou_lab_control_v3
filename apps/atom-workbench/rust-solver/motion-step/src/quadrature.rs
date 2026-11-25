//! The quadrature (spec `14_step.md` §3; owner of "求积、带宽界、选切", `20_ownership.md` §1).
//!
//! - The kick and the survival law are integrals in time of quotients ⟨x|·|x⟩/⟨x|x⟩ with no closed form, taken on
//!   Gauss–Legendre points to round-off (`motion_core::gauss_legendre`); the bandwidth the quotient's own ν_Q, the
//!   forms' bandwidth plus the modulus's doubled oscillation.
//! - **The bandwidth bound**: each segment's envelope bound warm-started within this step -- restarted after a jump,
//!   each segment from where this step's last search of its kind stopped, stopped where an evaluation lowers the bound
//!   by less than it costs. Never across steps, for bit-for-bit reproduction.
//! - **The cut**: one cost comparison, no branch by cluster type: each point of a cut costs its share plus "the fixed
//!   work per point after the cut", the search's price "search + cut" in counted constants; searched only where the
//!   flat rule exceeds the cheapest cut by more than the search's price.

use motion_core::Work;

/// One step's panels: per panel its interval and Gauss–Legendre order (spec §3).
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Panels {
    /// The panels' ends as step fractions, ascending, from −½ to ½ (or to a jump).
    pub ends: Vec<f64>,
    /// Per panel its rule's points.
    pub points: Vec<usize>,
}

/// The panels for a quotient of bandwidth ν_Q over [a, b] (step fractions) (spec §3). Owner: "求积、带宽界、选切".
/// Precondition: `bandwidth` this step's warm-started bound. Guarantee: every panel's rule integrates to round-off;
/// the cut chosen by cost, searched only where it pays. Work: the search's evaluations, counted.
pub(crate) fn lay(a: f64, b: f64, bandwidth: f64) -> (Panels, Work) {
    todo!()
}
