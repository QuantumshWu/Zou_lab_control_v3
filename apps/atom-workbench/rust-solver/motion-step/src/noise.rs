//! The momentum diffusion (spec `14_step.md` §7; owner of "动量扩散的二次型", and the reader of K_f,
//! `20_ownership.md` §1).
//!
//! - **The quadratic form**, read each step on the middle state x_m and added to κ along the trajectory's own
//!   Brownian path (`brownian.rs`): the channels' second moment ½Σ_c sym(∇_aL_c†·∇_bL_c) and the absorbed recoil's
//!   mean, from the node's L_c and ∇L_c; on explicit models also the fast part Re⟨K_a x|F_tot,b x⟩/‖x‖² −
//!   ⟨K_a⟩⟨F_tot,b⟩, K_a from the node's `fast_noise()`.
//! - **All-ground models add no K_f** 【R3 §2.2】: with every excited state folded the channel L(r) varies with
//!   position and its second moment is the optical coherences' force fluctuation at the fold's order.
//! - **The explicit model's K_f** 【R3 §4.2】, once a step on the middle node: the sector the explicit cluster's
//!   Liouville space (n = e + g), its generator the middle node's Ĝ with every channel; the dressed basis the step's
//!   own block decomposition; the slow set every ground-like pair, the fast set every pair with an excited-like
//!   dressed state ("fast" by the decay); `riccati`'s map and dual (the first map, its k/k+1 difference booked by its
//!   bound, more maps only where that account decides a verdict, `01_principles.md` §3.7); the closed form
//!   `riccati::fast_noise(&Fold, probes)` with F_tot = F − (i/2)Σ(L†∇L − ∇L†L); the first order along the path
//!   K_f⁽¹⁾ = 𝓡_f†[dK_f/dt] from the three nodes' slopes with one more (−Λ_F)⁻ᵀ solve; the account -- the map's error
//!   and the white-noise approximation's (ν/κ_F,min)² -- folded into the temperature's model error, into A; the work
//!   counted step by step into the step's (P9 about 0.3–0.7 of a step); saturated to unseparated: the coherences
//!   between driven and spectator states moved into the fast set and solved again.

use motion_core::{Mat3, Work, C64};
use motion_model::Node;

/// The step's momentum diffusion quadratic form D_ab (1/µm²/µs) on the middle state x_m (spec §7). Owner: "动量扩散
/// 的二次型". Precondition: `node` the step's middle node; K_f present exactly on explicit models. Guarantee:
/// symmetric positive semi-definite to round-off. Work: per channel 9n² `COMPLEX`, the K_f terms' 9n² on explicit
/// models.
pub(crate) fn diffusion(node: &Node, x: &[C64]) -> (Mat3, Work) {
    todo!()
}
