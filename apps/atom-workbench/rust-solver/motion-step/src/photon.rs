//! Photons and recoil (spec `14_step.md` §6; owner of "光子、反冲", `20_ownership.md` §1).
//!
//! - The channel values at the jump: three nodes take the Lagrange parabola L(u*) of their three values, one node
//!   the middle's L(0). A class's common phase is not in the photon.
//! - The class drawn by its own ‖L_c(u*)ψ‖², normalized; a split model draws by (class, part), the photon
//!   L′_c P_b ψ (and asserts one node a step, `12_structure_fold.md` §6.2).
//! - The landing state L_cψ/‖L_cψ‖.
//! - The emission direction drawn from the class channel's dipole pattern, recoil −ħk_c·n̂, k_c `Class::wave_number`;
//!   the absorbed momentum ħk_abs per class from the node's ∇L.
//! - The photon's form is computed on the nodes once; no separate exact photon node.

use motion_core::{Stream, Vec3, Work, C64};
use motion_model::Node;

/// One jump's photon (spec §6).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Photon {
    /// The class (an index into `Model::classes`) and, split, the part.
    pub class: usize,
    pub part: Option<usize>,
    /// The recoil and the absorbed momentum, as wave numbers (1/µm).
    pub recoil: Vec3,
    pub absorbed: Vec3,
    /// The landing state L_cψ/‖L_cψ‖ on P.
    pub state: Vec<C64>,
}

/// The photon of a jump at the step fraction u from the step's nodes (one or three) (spec §6). Owner: "光子、反冲".
/// Precondition: `stream` the jump's `Jump(j)` stream; ψ at u*. Guarantee: the class by its weight, the direction by
/// its dipole pattern. Work: per class one n² `COMPLEX` product, the draws' `ELEMENTARY`s.
pub(crate) fn emit(nodes: &[Node], u: f64, psi: &[C64], stream: &mut Stream) -> (Photon, Work) {
    todo!()
}
