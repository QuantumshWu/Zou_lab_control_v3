//! The start of a path (spec `16_refold_paths.md` §10; owner of "起点", `20_ownership.md` §1).
//!
//! - The scout's state is a ground block. Each model's start is the point on its own manifold, lifted by X + X¹,
//!   whose ground block equals the scout's on P's ground pairs: one s × s linear solve (the normal equations of the
//!   ground block's entries on the slow coordinates; exact where P represents the block).
//! - **e_fibre**: the scout state's remainder d that P cannot represent (e.g. the F=1/F=2 coherences where P holds no
//!   cross-cluster coherence); it evolves freely on the fast fibre and enters no slow block; its effect on a reading
//!   is at most |r[Y; I]·b_d|; booked as e_fibre; beyond its share the path grows P, else the whole sector.
//! - Starts only on separated nodes: a cut drawn on an unseparated node moves along the same trajectory to the first
//!   separated node after it (the caller's, `paths::run`).

use super::advance::{graph, lift};
use motion_model::riccati;
use super::frame::Frame;
use super::parts::{column, dot, slow_functional, take};
use motion_atom::GROUND;
use motion_core::{Lu, Mat, Work, C64, COMPLEX};

/// A model's start on a path (spec §10).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Start {
    /// The start's coordinates on the frame (ρ_P, s; the whole sector's d where it took it).
    pub rho: Vec<C64>,
    /// e_fibre's bound |r[Y; I]·b_d| (row units).
    pub e_fibre: f64,
}

/// The start on `frame` from the scout's ground block (GROUND × GROUND, row-major, trace one) (spec §10). Owner:
/// "起点". Precondition: the node separated, or the frame on the whole sector. Guarantee: the lifted ground block
/// equals the scout's on what P represents, by least squares on the block's entries; the remainder's bound booked.
/// Work: the s × s normal equations' LU, the embed of the remainder and the readings, counted.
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
    let Some(s) = &frame.slow else {
        let (w, wk) = base.sector.embed(&lab);
        return Ok((Start { rho: w, e_fibre: 0.0 }, work + wk));
    };
    let z = graph(s, 0.0, false);
    let sdim = s.p.len();
    // A (g² × s): the ground entries' slow functionals; the normal equations A†A x = A†b.
    let a: Vec<Vec<C64>> = base.functionals.ground.iter().map(|f| slow_functional(f, &s.p, &s.q, &z, &mut work)).collect();
    let target = |e: usize| ground[(e / g) * GROUND + e % g];
    let mut ata = Mat::zeros(sdim, sdim);
    let mut atb = vec![C64::ZERO; sdim];
    for (e, row) in a.iter().enumerate() {
        let b = target(e);
        for i in 0..sdim {
            let ci = row[i].conj();
            atb[i] = atb[i].mul_add(ci, b);
            for j in 0..sdim {
                ata[(i, j)] = ata[(i, j)].mul_add(ci, row[j]);
            }
        }
    }
    work += Work(COMPLEX * (a.len() * sdim * (sdim + 1)) as f64);
    let (lu, w) = Lu::factor(&ata).map_err(|_| "the slow set does not reach the ground block".to_string())?;
    work += w;
    let (x, w) = lu.solve(&column(&atb));
    work += w;
    let rho = x.data;
    // The remainder d = scout − lifted ground block, and its fast coordinates b_d.
    let mut rest = Mat::zeros(n, n);
    for (e, row) in a.iter().enumerate() {
        let fitted = dot(row, &rho, &mut work);
        rest[(e / g, e % g)] = target(e) - fitted;
    }
    let (wv, w) = base.sector.embed(&rest);
    work += w;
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
