//! The landing (spec `16_refold_paths.md` §12; owner of "落点 Q", `20_ownership.md` §1).
//!
//! - The landing state ρ_L's fast coordinates b = −(I − XY)⁻¹·X·ρ_L; the excess photons
//!   n_opt = 1ᵀR[Y; I](−Λ_F⁻¹)b, one linear solve. Q holds the modes white to the motion alone, at the frozen closed
//!   form. (With T = [[I, Y], [X, I]] a full coordinate w = [w_P; w_Q] is ρ_P = (I − YX)⁻¹(w_P − Y·w_Q) on the slow
//!   block and b = w_Q − X·ρ_P on the fibre; a landing on the ground states has w_Q = 0, which is the formula above.)
//! - The first order along the path |δn| (closed form) and the dual Y's k/k+1 error go into Q's error; the path's
//!   first order is read by the caller between neighbouring nodes (`paths`).
//! - Landings only on nodes where both models are separated; a drawn node where either fell back to the whole sector
//!   takes the nearest node where both are separated.
//! - Each window's landing time drawn uniformly in the window by the seed (`Landing(window)` stream), times the
//!   rate there; the window's ∫rate·Q dt estimate is thereby unbiased; it enters the white part of the temperature's
//!   local diffusion D_loc (`17_select.md` §2.3).
//! - The slow modes' part is coloured, mostly from the path's history, and is no landing constant.

use motion_core::{Lu, Mat, Work, C64};
use motion_model::riccati::{Dual, Fold, Sector};
use motion_model::BlockEig;

/// A landing's Q and its error (spec §12).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    /// n_opt, the excess photons.
    pub excess: f64,
    /// Q's error from the dual's k/k+1 error (the path's first order |δn| is added by the caller).
    pub error: f64,
}

impl Landing {
    /// The landing of ρ_L (the lab density after a jump, n × n) on the node's sector, decomposition, fold and dual
    /// (spec §12). Owner: "落点 Q". Precondition: the node separated; `fold` of `sector`, `dual` its dual. Guarantee:
    /// n_opt by the closed form over tr ρ_L, its dual error booked. Work: one (I − YX̃) solve, one Λ_F solve, the
    /// refill's rows C·[Y·u; u], counted.
    pub fn at(sector: &Sector, eig: &BlockEig, fold: &Fold, dual: &Dual, rho_landing: &Mat) -> Result<(Landing, Work), String> {
        let mut work = Work::default();
        let p = &fold.p;
        let q = fold.fast();
        let (w, wk) = sector.embed(rho_landing);
        work += wk;
        let wp: Vec<C64> = p.iter().map(|&i| w[i]).collect();
        let wq: Vec<C64> = q.iter().map(|&i| w[i]).collect();
        // ρ_P = (I − YX̃)⁻¹(w_P − Y·w_Q), b = w_Q − X̃·ρ_P.
        let (yx, wk) = Mat::mul(&dual.y, &fold.x);
        work += wk;
        let mut m = Mat::identity(p.len());
        work += m.add_scaled(C64::real(-1.0), &yx);
        let (yw, wk) = dual.y.apply(&wq);
        work += wk;
        let rhs = Mat { rows: p.len(), cols: 1, data: wp.iter().zip(&yw).map(|(a, b)| *a - *b).collect() };
        let (lu, wk) = Lu::factor(&m).map_err(|_| "the fast fibre meets the slow block".to_string())?;
        work += wk;
        let (rho_p, wk) = lu.solve(&rhs);
        work += wk;
        let (xr, wk) = fold.x.apply(&rho_p.data);
        work += wk;
        let b: Vec<C64> = wq.iter().zip(&xr).map(|(a, c)| *a - *c).collect();
        // u = −Λ_F⁻¹·b; n_opt = 1ᵀR·[Y·u; u], R = B·C and 1ᵀB = tr(E_ij) = δ_ij: the diagonal ground pairs' rows of C.
        let (u, wk) = dual.fast.solve(&Mat { rows: b.len(), cols: 1, data: b.iter().map(|x| -*x).collect() });
        work += wk;
        let (yu, wk) = dual.y.apply(&u.data);
        work += wk;
        let mut full = vec![C64::ZERO; sector.dimension];
        for (&i, v) in p.iter().zip(&yu) {
            full[i] = *v;
        }
        for (&i, v) in q.iter().zip(&u.data) {
            full[i] = *v;
        }
        let (cf, wk) = sector.c.apply(&full);
        work += wk;
        let pairs = crate::paths::ground_pairs(sector, eig);
        let excess: C64 = pairs.iter().zip(&cf).filter(|((i, j), _)| i == j).map(|(_, c)| *c).fold(C64::ZERO, |a, c| a + c);
        let tr: f64 = (0..rho_landing.rows).map(|i| rho_landing[(i, i)].re).sum();
        let excess = excess.re / tr;
        Ok((Landing { excess, error: excess.abs() * dual.err }, work))
    }
}
