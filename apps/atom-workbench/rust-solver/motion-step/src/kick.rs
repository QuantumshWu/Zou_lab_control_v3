//! The kick (spec `14_step.md` §4; owner of "冲量", `20_ownership.md` §1), split on the step's mean state
//! ρ̄ = (1/τ)∫ρ dt in three parts:
//! - **shear**: the conservative force at fixed r_h on ρ̄, −∫tr(G(r_h, t)ρ̄)dt, tone m weighted τ·sinc(Ω_mτ/2);
//! - **the state's change along the path**: −∫(⟨x|Ĝ|x⟩/‖x‖² − tr(Ĝρ̄))dt on the propagation's quadrature points;
//! - **the reference force taken off**: +τ·∇V_ref(r_h).
//!
//! Written −Σ_m τ·sinc(Ω_mτ/2)·Re tr(G_m ρ̄) − Σ_j Re tr(Ĝ(s_j)·Q_j), Q_j = Σ_k w_k·ℓ_j(s_k)·(ρ_k − ρ̄), ℓ_j the
//! three nodes' Lagrange polynomials, the tones in cos and sin sums (`Sums`). The path's momentum is predicted from
//! the step's mean-state force.

use motion_core::{Mat, Vec3, Work};

/// The tones' cos and sin sums of the mean state (spec §4).
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Sums {
    /// Per tone Σ cos(Ω_m t) w ρ and Σ sin(Ω_m t) w ρ over the quadrature (n × n each).
    pub cos: Vec<Mat>,
    pub sin: Vec<Mat>,
}

/// The step's kick Δκ (1/µm) (spec §4). Owner: "冲量". Precondition: `rho_bar` and `q` from the step's quadrature;
/// `gradients` the step nodes' ∇H_eff per slot; `reference_force` ∇V_ref(r_h). Guarantee: the formula above, each
/// part on its own quadrature. Work: per slot and node 3n² `COMPLEX`.
pub(crate) fn kick(rho_bar: &Mat, q: &[Mat], sums: &Sums, gradients: &[[Vec<Mat>; 3]], reference_force: &Vec3, tau: f64) -> (Vec3, Work) {
    todo!()
}
