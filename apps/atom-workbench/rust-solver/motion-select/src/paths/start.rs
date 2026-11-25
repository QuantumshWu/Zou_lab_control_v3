//! The start of a path (spec `16_refold_paths.md` §10; owner of "起点", `20_ownership.md` §1).
//!
//! - The scout's state is a ground block. Each model's start is the point on its own manifold whose lift equals the
//!   scout's dressed coordinates ρ̂ = WρW† on P's s dressed places: M_v·σ_v = ρ̂_scout|_P, one exact s × s solve (the
//!   coordinator's decision of 2026-11-25 on spec §10, its option (b): compared on the dressed places, no pairing of
//!   dressed and bare ground states). Every lift is [σ; Z_v·σ] on the sector's places, so M_v is the identity on P
//!   and σ_v = ρ̂_scout|_P for every variant v; the remainder d = ρ̂_scout − lift_V(σ) lies on Q alone.
//! - **e_fibre**: the scout state's remainder d that P cannot represent (e.g. the F=1/F=2 coherences where P holds no
//!   cross-cluster coherence); it evolves freely on the fast fibre and enters no slow block; its effect on a reading
//!   is at most |r[Y; I]·b_d|; booked as e_fibre; beyond its share the path grows P, else the whole sector.
//! - Starts only on separated nodes: a cut drawn on an unseparated node moves along the same trajectory to the first
//!   separated node after it (the caller's, `paths::run`).

use super::advance::{graph, lift};
use motion_model::riccati;
use super::frame::Frame;
use super::parts::{column, dot, take};
use motion_atom::GROUND;
use motion_core::{Lu, Mat, Work, C64};

/// A model's start on a path (spec §10).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Start {
    /// The start's coordinates on the frame (ρ_P, s; the whole sector's d where it took it).
    pub rho: Vec<C64>,
    /// e_fibre's bound |r[Y; I]·b_d| (row units).
    pub e_fibre: f64,
}

/// The start on `frame` from the scout's ground block (GROUND × GROUND, row-major, trace one) (spec §10). Owner:
/// "起点". Precondition: the node separated, or the frame on the whole sector. Guarantee: the lifted state equals the
/// scout's dressed coordinates on P's places exactly; the remainder's bound booked. Work: the embed, the remainder,
/// the dual and the readings, counted.
pub(crate) fn start(frame: &Frame, ground: &[C64]) -> Result<(Start, Work), String> {
    let mut work = Work::default();
    let base = &frame.base;
    let n = base.lab.n;
    let g = GROUND.min(n);
    let mut lab = Mat::zeros(n, n);
    for i in 0..g {
        for j in 0..g {
            lab[(i, j)] = ground[i * GROUND + j];
        }
    }
    let (hat, w) = base.sector.embed(&lab);
    work += w;
    let Some(s) = &frame.slow else {
        return Ok((Start { rho: hat, e_fibre: 0.0 }, work));
    };
    let z = graph(s, 0.0, false);
    // σ = ρ̂_scout|_P (M_v = I on P); the remainder d = [0; ρ̂_Q − Z·σ].
    let sdim = s.p.len();
    let rho = take(&hat, &s.p);
    let (zs, w) = z.apply(&rho);
    work += w;
    let mut wv = vec![C64::ZERO; base.sector.dimension];
    for ((&i, h), x) in s.q.iter().zip(take(&hat, &s.q)).zip(&zs) {
        wv[i] = h - *x;
    }
    // The remainder's fast coordinates along the fibre: ρ_P = (I − YX)⁻¹(w_P − Y·w_Q), b = w_Q − X·ρ_P (spec §10, §12;
    // T = [[I, Y], [X, I]]), the start node's dual made here.
    let mut full = s.fold.full.clone().ok_or("the start node keeps its whole fold")?;
    work += riccati::dual(&mut full).map_err(|_| "the start node's dual does not converge".to_string())?;
    let dual = full.dual.as_ref().expect("made");
    let (yw, w1) = dual.y.apply(&take(&wv, &s.q));
    let (yx, w2) = Mat::mul(&dual.y, &s.fold.x);
    work += w1 + w2;
    let mut m = Mat::identity(sdim);
    work += m.add_scaled(C64::real(-1.0), &yx);
    let rhs: Vec<C64> = take(&wv, &s.p).iter().zip(&yw).map(|(a, b)| *a - *b).collect();
    let (lu, w) = Lu::factor(&m).map_err(|_| "the fast fibre meets the slow block".to_string())?;
    work += w;
    let (slow_part, w) = lu.solve(&column(&rhs));
    work += w;
    let (xs, w) = s.fold.x.apply(&slow_part.data);
    work += w;
    let b: Vec<C64> = take(&wv, &s.q).iter().zip(&xs).map(|(w, x)| *w - *x).collect();
    // |r[Y; I]·b| over the rows: r_P·(Y b) + r_Q·b, over the start's trace.
    let (yb, w) = dual.y.apply(&b);
    work += w;
    let (full, w) = lift(frame, &rho, Some(&z));
    work += w;
    let tr = dot(&base.functionals.trace, &full, &mut work).re;
    let mut e_fibre: f64 = 0.0;
    for r in &base.functionals.rows {
        let v = dot(&take(r, &s.p), &yb, &mut work) + dot(&take(r, &s.q), &b, &mut work);
        e_fibre = e_fibre.max(v.abs() / tr.abs());
    }
    Ok((Start { rho, e_fibre }, work))
}
