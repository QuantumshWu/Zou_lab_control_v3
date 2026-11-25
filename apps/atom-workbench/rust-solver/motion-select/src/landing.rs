//! The landing (spec `16_refold_paths.md` §12; owner of "落点 Q", `20_ownership.md` §1).
//!
//! - The landing state ρ_L's fast coordinates b = −(I − XY)⁻¹·X·ρ_L; the excess photons
//!   n_opt = 1ᵀR[Y; I](−Λ_F⁻¹)b, one linear solve. Q holds the modes white to the motion alone, at the frozen closed
//!   form.
//! - The first order along the path |δn| (closed form) and the dual Y's k/k+1 error go into Q's error.
//! - Landings only on nodes where both models are separated; a drawn node where either fell back to the whole sector
//!   takes the nearest node where both are separated.
//! - Each window's landing time drawn uniformly in the window by the seed (`Landing(window)` stream), times the
//!   rate there; the window's ∫rate·Q dt estimate is thereby unbiased; it enters the white part of the temperature's
//!   local diffusion D_loc (`17_select.md` §2.3).
//! - The slow modes' part is coloured, mostly from the path's history, and is no landing constant.

use motion_core::{Mat, Work};
use motion_model::riccati::Fold;

/// A landing's Q and its error (spec §12).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    /// n_opt, the excess photons.
    pub excess: f64,
    /// Q's error: |δn| and the dual's k/k+1 error.
    pub error: f64,
}

impl Landing {
    /// The landing of ρ_L on the fold (spec §12). Owner: "落点 Q". Precondition: the node separated for both models.
    /// Guarantee: n_opt by the closed form, its error booked. Work: one (I − XY) solve and one Λ_F solve, counted.
    pub fn at(fold: &Fold, rho_landing: &Mat) -> Result<(Landing, Work), String> {
        todo!()
    }
}
