//! The start of a path and the entry of a rescan (spec `16_refold_paths.md` §10, §9.10; owner of "起点",
//! `20_ownership.md` §1).
//!
//! - The scout's state is a ground block. Each variant starts at the point of its own manifold whose lift equals the
//!   scout's dressed coordinates ρ̂ = WρW† on P's s dressed places: M_v·σ_v = ρ̂_scout|_P, one exact s × s solve (the
//!   coordinator's decision of 2026-11-25, written into §10). Every lift is [σ; Z_v·σ] on the sector's places, so M_v
//!   is the identity on P and σ_v = ρ̂_scout|_P for every variant; the remainder d = ρ̂_scout − lift_V(σ) lies on Q.
//! - **e_fibre**: the remainder P cannot represent (e.g. the F=1/F=2 coherences where P holds no cross-cluster
//!   coherence) evolves on the fast fibre and enters no slow block; its effect on a reading is at most |r[Y; I]·b_d|,
//!   b_d its fast coordinate (T = [[I, Y], [X̃, I]]: (I − YX̃)ρ_P = d_P − Y·d_Q, b_d = d_Q − X̃ρ_P); booked as e_fibre.
//! - A rescan's entry (§9.10) is the same solve on the stored lifted state of the variant at the entry node.
//! - Starts only on separated nodes (the scan moves a start drawn on an unseparated node to the first separated one
//!   after it); the dual made there where it is not (§3.4 补做).

use super::parts::{assemble, column, take};
use super::read::rows_of;
use super::site::{Kind, Site, V};
use motion_atom::GROUND;
use motion_core::{Lu, Mat, Work, C64};
use motion_model::riccati;

/// The scout's ground block (GROUND × GROUND, row-major) on a site's dressed places (d). Work: the embed, counted.
pub(crate) fn scout_on(site: &Site, ground: &[C64]) -> (Vec<C64>, Work) {
    let n = site.lab.n;
    let g = GROUND.min(n);
    let mut lab = Mat::zeros(n, n);
    for i in 0..g {
        for j in 0..g {
            lab[(i, j)] = ground[i * GROUND + j];
        }
    }
    site.sector.embed(&lab)
}

/// A variant's coordinates on a site from a full dressed coordinate w (d): σ = w|_P on the slow block, w itself on the
/// whole sector; with `fibre` also V's e_fibre (row units) of the remainder. Err where the fibre's solve is singular
/// or the dual does not converge. Work: the lift, the dual where made here, the solves and the reading, counted.
pub(crate) fn enter(site: &mut Site, w: &[C64], fibre: bool) -> Result<(Vec<C64>, f64, Work), String> {
    let mut work = Work::default();
    let (sigma, z, d_q) = {
        let Kind::Slow(s) = &site.kind else { return Ok((w.to_vec(), 0.0, work)) };
        let sigma = take(w, s.p());
        if !fibre {
            return Ok((sigma, 0.0, work));
        }
        let z = s.lift(V, 0.0, &mut work);
        let (zs, wk) = z.apply(&sigma);
        work += wk;
        let d_q: Vec<C64> = take(w, &s.q).iter().zip(&zs).map(|(a, b)| *a - *b).collect();
        (sigma, z, d_q)
    };
    if d_q.iter().all(|x| *x == C64::ZERO) {
        return Ok((sigma, 0.0, work));
    }
    if site.dual.is_none() {
        let Kind::Slow(s) = &site.kind else { unreachable!("a slow site") };
        let (dl, wk) = riccati::dual(&s.fold).map_err(|_| "the start's dual does not converge".to_string())?;
        work += wk;
        site.dual = Some(dl);
    }
    let Kind::Slow(s) = &site.kind else { unreachable!("a slow site") };
    let dual = site.dual.as_ref().expect("made");
    // (I − YX̃)ρ_P = −Y·d_Q (d_P = 0), b = d_Q − X̃ρ_P.
    let (yx, w1) = Mat::mul(&dual.y, &s.fold.x);
    let (yd, w2) = dual.y.apply(&d_q);
    work += w1 + w2;
    let mut m = Mat::identity(s.p().len());
    work += m.add_scaled(C64::real(-1.0), &yx);
    let rhs: Vec<C64> = yd.iter().map(|x| -*x).collect();
    let (lu, wk) = Lu::factor(&m).map_err(|_| "the fast fibre meets the slow block".to_string())?;
    work += wk;
    let (rho_p, wk) = lu.solve(&column(&rhs));
    work += wk;
    let (xr, wk) = s.fold.x.apply(&rho_p.data);
    work += wk;
    let b: Vec<C64> = d_q.iter().zip(&xr).map(|(a, c)| *a - *c).collect();
    // [Y·b; b] on the readings, over the start's trace.
    let (yb, wk) = dual.y.apply(&b);
    work += wk;
    let fast = assemble(site.sector.dimension, s.p(), &s.q, &yb, &b);
    let (zs, wk) = z.apply(&sigma);
    work += wk;
    let lifted = assemble(site.sector.dimension, s.p(), &s.q, &sigma, &zs);
    let (_, tr, wk) = rows_of(site, &lifted);
    work += wk;
    let (fr, _, wk) = rows_of(site, &fast);
    work += wk;
    let e_fibre = fr.iter().map(|x| x.abs()).fold(0.0, f64::max) / tr.abs();
    Ok((sigma, e_fibre, work))
}
