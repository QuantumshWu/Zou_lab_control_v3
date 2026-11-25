//! The jump times (spec `14_step.md` §5; owner of "跳变时刻", `20_ownership.md` §1).
//!
//! - **The survival law**: the unnormalized state's norm N, d ln N/du = −λ; the jump time is the root of
//!   𝓛(u) = ln N(u₀) − ∫λ equal to ln θ, θ the jump's drawn threshold.
//! - **Time first, then the points**: (1) the time g where the norm crosses the threshold, by Illinois on the dense
//!   output; (2) this segment's quadrature panels laid straight to g; (3) the law read at g, outside round-off a short
//!   Newton u ← u + (𝓛(u) − ln θ)/λ(u), 2–4 points each; (4) the jump, restarted on the same decomposition. With one
//!   node and a static generator in the step the norm is a closed sum of exponentials and g is the root.
//! - **Three edges**: (1) the law reaches the threshold first at a panel's end while the norm has not crossed: the law
//!   read at each panel's end, a short Newton back from it; (2) the root beyond a stop: the state taken at the stop
//!   first, then on; (3) the norm crossed at g but the law short of the threshold at the step's end: the rest of the
//!   segment from g laid as usual, no root in this step.
//! - The j-th jump draws its own stream `Jump(j)` (`10_core.md` §6).

use motion_core::Work;

/// A jump time found in a step (spec §5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct JumpTime {
    /// The step fraction u* of the jump.
    pub u: f64,
}

/// The jump time in [a, b] (step fractions) for the threshold ln θ, from the law 𝓛 and the norm's dense output
/// (spec §5). Owner: "跳变时刻". Guarantee: 𝓛(u*) = ln θ to round-off, the three edges handled; none in this
/// stretch where neither reaches it. Work: the Illinois and Newton evaluations, counted.
pub(crate) fn find(
    a: f64,
    b: f64,
    log_threshold: f64,
    law: &mut dyn FnMut(f64) -> (f64, f64, Work),
    log_norm: &mut dyn FnMut(f64) -> (f64, Work),
) -> (Option<JumpTime>, Work) {
    todo!()
}
