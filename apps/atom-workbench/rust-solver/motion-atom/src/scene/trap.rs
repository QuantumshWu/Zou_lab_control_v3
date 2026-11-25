//! The trap centre and frequencies (spec `11_atom_scene.md` §4.3; owner of "报告的阱、阱心、阱频" and of the
//! judgement "原子是否被约束", `20_ownership.md` §1–§2).
//!
//! From the focus, the local minimum of V by a trust-region Newton method: a Newton step along the Hessian's
//! upward-curved eigenvectors, downhill along the others by the trust radius; the initial radius 1/max k_l, doubled
//! after a descent, halved otherwise. Stop: the predicted descent within V's summation round-off. A bowl: every
//! curvature at the minimum above round-off on the scale of the light's shortest length. Not a bowl, or a descent
//! leaving the trap region: the request is refused, "光镊不约束原子". Lab-axis frequencies ω_a² = (ħ/m)·∂²V/∂x_a²;
//! with oblique principal axes, the principal frequencies' root mean square weighted by the direction cosines squared.
//!
//! One function in three uses: each initial component's prepared well (the trap light alone), the reported trap (the
//! reference state's smooth light shift under all light), and a step's reference potential V_ref (`14_step.md` §1).
//! The caller passes the potential, so the one search serves all three.

use super::{Quadratic, Scene};
use motion_core::{Mat3, Vec3, Work};

/// A trap: its centre, curvature and lab-axis frequencies (spec §4.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trap {
    /// The minimum (µm from the focus).
    pub centre: Vec3,
    /// ∇∇V at the centre (rad/µs/µm², row-major, symmetric).
    pub hessian: Mat3,
    /// ω_a on the lab axes x, y, z (rad/µs).
    pub frequencies: Vec3,
}

impl Scene {
    /// The trap of the potential `v` (r ↦ its second-order expansion and the work of computing it) (spec §4.3).
    /// Owner: "阱心与阱频"; judgement "原子是否被约束". Precondition: `v` a smooth potential of the scene's light.
    /// Guarantee: Ok only for a bowl inside the trap region; else the refusal "光镊不约束原子". Work: `v`'s per
    /// iteration plus a 3 × 3 symmetric eigen-decomposition per iteration.
    pub fn trap(&self, v: &dyn Fn(&Vec3) -> (Quadratic, Work)) -> Result<(Trap, Work), String> {
        todo!()
    }
}
