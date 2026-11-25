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
use motion_model::riccati::{Fold, Sector};

/// A landing's Q and its error (spec §12).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    /// n_opt, the excess photons.
    pub excess: f64,
    /// Q's error from the dual's k/k+1 error (the path's first order |δn| is added by the caller).
    pub error: f64,
}

impl Landing {
    /// The landing of ρ_L (the lab density after a jump, n × n) on the node's sector and fold (spec §12). Owner:
    /// "落点 Q". Precondition: the node separated; `fold` of `sector`. Guarantee: n_opt by the closed form over
    /// tr ρ_L, its dual error booked. Work: one (I − YX) solve, one Λ_F solve and the functionals, counted.
    pub fn at(sector: &Sector, fold: &Fold, rho_landing: &Mat) -> Result<(Landing, Work), String> {
        let mut work = Work::default();
        let p = &fold.p;
        let q = fold.fast();
        let (w, wk) = sector.embed(rho_landing);
        work += wk;
        let wp: Vec<C64> = p.iter().map(|&i| w[i]).collect();
        let wq: Vec<C64> = q.iter().map(|&i| w[i]).collect();
        // ρ_P = (I − YX)⁻¹(w_P − Y·w_Q), b = w_Q − X·ρ_P.
        let (yx, wk) = Mat::mul(&fold.y, &fold.x);
        work += wk;
        let mut m = Mat::identity(p.len());
        work += m.add_scaled(C64::real(-1.0), &yx);
        let (yw, wk) = fold.y.apply(&wq);
        work += wk;
        let rhs = Mat { rows: p.len(), cols: 1, data: wp.iter().zip(&yw).map(|(a, b)| *a - *b).collect() };
        let (lu, wk) = Lu::factor(&m).map_err(|_| "the fast fibre meets the slow block".to_string())?;
        work += wk;
        let (rho_p, wk) = lu.solve(&rhs);
        work += wk;
        let (xr, wk) = fold.x.apply(&rho_p.data);
        work += wk;
        let b: Vec<C64> = wq.iter().zip(&xr).map(|(a, c)| *a - *c).collect();
        // u = −Λ_F⁻¹·b; the full [Y·u; u]; n_opt = 1ᵀR·[Y·u; u] with 1ᵀR = (trace·B)·C.
        let (lu_f, wk) = Lu::factor(&fold.lambda_f).map_err(|_| "the fast block is singular".to_string())?;
        work += wk;
        let (u, wk) = lu_f.solve(&Mat { rows: b.len(), cols: 1, data: b.iter().map(|x| -*x).collect() });
        work += wk;
        let (yu, wk) = fold.y.apply(&u.data);
        work += wk;
        let n = rho_landing.rows;
        let (trace, wk) = sector.functional(&Mat::identity(n));
        work += wk;
        // trace·B (r), then ·C on the full vector.
        let r = sector.b.cols;
        let mut tb = vec![C64::ZERO; r];
        for (i, t) in trace.iter().enumerate() {
            for (k, o) in tb.iter_mut().enumerate() {
                *o = o.mul_add(*t, sector.b[(i, k)]);
            }
        }
        let mut full = vec![C64::ZERO; sector.dimension];
        for (&i, v) in p.iter().zip(&yu) {
            full[i] = *v;
        }
        for (&i, v) in q.iter().zip(&u.data) {
            full[i] = *v;
        }
        let (cf, wk) = sector.c.apply(&full);
        work += wk;
        let mut excess = C64::ZERO;
        for (a, c) in tb.iter().zip(&cf) {
            excess = excess.mul_add(*a, *c);
        }
        let mut tr = C64::ZERO;
        for (t, x) in trace.iter().zip(&w) {
            tr = tr.mul_add(*t, *x);
        }
        work += Work(motion_core::COMPLEX * (sector.dimension * (r + 2)) as f64);
        let excess = excess.re / tr.re;
        Ok((Landing { excess, error: excess.abs() * fold.errors.dual }, work))
    }
}

