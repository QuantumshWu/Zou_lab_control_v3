//! The reference flow A (spec `14_step.md` §1; owner of "参考流、稳定边", `20_ownership.md` §1).
//!
//! - V_ref is the fixed reference state's trap potential (`Scene::trap_potential`) expanded to second order at the
//!   step's midpoint p: V_ref(r) = V + g·(r − p) + ½(r − p)ᵀK(r − p).
//! - Solved exactly along K's principal axes: with y = e·(r − p), k = e·κ, curvature λ, gradient g:
//!   y(t) = y·c₀ + (ħ/m)k·t·c₁ − (ħ/m)g·t²·c₂, k(t) = k·c₀ − (λy + g)·t·c₁, c_k the Stumpff functions at
//!   x = (ħ/m)λt²; one formula for λ > 0, λ < 0 and λ = 0, entire in x.
//! - p is the fixed point "half a step on V_ref(p) reaches p", iterated to round-off. The step run backwards takes the
//!   same reference, so the step is self-reversible (Hut–Makino–McMillan 1995).
//! - **The stability edge**: the reference flow around the kick, linearized near the minimum, needs
//!   cos ωτ − (ω_k²τ²/2)·sin(ωτ)/(ωτ) > −1, ω the prepared well's largest frequency, ω_k² the kick's largest
//!   curvature in the run's range. `stable` is the one test; the pilot uses it (`18_solve.md` §3).

use motion_atom::Quadratic;
use motion_core::{Mat3, Vec3, Work};

/// What the stability edge reads (skeleton-added: `stable(τ)` needs ω and ω_k²).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stability {
    /// ω, the prepared well's largest frequency (rad/µs).
    pub omega: f64,
    /// ω_k², the kick's largest curvature over the run's range (rad²/µs²).
    pub kick_curvature: f64,
}

/// Whether the step τ is inside the stability edge (spec §1). Owner: "稳定边", the one test. Guarantee:
/// cos ωτ − (ω_k²τ²/2)·sin(ωτ)/(ωτ) > −1. Work: 2 `ELEMENTARY` + 6.
pub fn stable(tau: f64, stability: &Stability) -> bool {
    todo!()
}

/// One step's reference: V_ref at the fixed point p, along K's principal axes (spec §1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reference {
    /// The midpoint p (µm).
    pub p: Vec3,
    /// V_ref's expansion at p.
    pub potential: Quadratic,
    /// K's principal axes, rows e_a.
    pub axes: Mat3,
    /// K's curvatures λ_a along them (rad/µs/µm²).
    pub curvatures: Vec3,
}

impl Reference {
    /// The reference of a half step from (r, κ) (spec §1): p iterated to round-off. Precondition: `potential` the
    /// reference state's trap potential (`Scene::trap_potential` on the reference populations). Guarantee: the same
    /// p forwards and backwards. Work: per iteration `potential`'s + a 3 × 3 eigen-decomposition.
    pub fn at(potential: &dyn Fn(&Vec3) -> (Quadratic, Work), r: &Vec3, kappa: &Vec3, half: f64, hbar_over_mass: f64) -> (Reference, Work) {
        todo!()
    }
    /// The exact flow on V_ref for a time t: (r, κ) ↦ (r(t), κ(t)) by the Stumpff functions. Guarantee: symplectic
    /// and time-reversible to round-off. Work: 3 Stumpff evaluations (a few `ELEMENTARY`) + 30.
    pub fn flow(&self, r: &Vec3, kappa: &Vec3, t: f64, hbar_over_mass: f64) -> (Vec3, Vec3, Work) {
        todo!()
    }
}
