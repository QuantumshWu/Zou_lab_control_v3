//! The start of a path and the entry of a rescan (spec `16_refold_paths.md` §10, §9.10; owner of "起点",
//! `20_ownership.md` §1).
//!
//! - The scout's state is a ground block. Each variant starts at the point of its own manifold whose lifted bare
//!   ground block equals the scout's on what P represents: the columns A_j = the bare ground block of lift_v(e_j)
//!   (g² entries each, s columns), σ_v the projection of the scout's block onto their span, A†A·σ_v = A†b, one s × s
//!   solve. P's ground part is of full rank in that subspace, so the solution is unique and the rest
//!   d = b − A·σ_V is exactly the part on the ground pairs outside P (the coordinator's ruling of 2026-11-25 on §10,
//!   PLAN l.388): not an approximation. The scout knows its ground block alone; its excited part is its fold's, so the
//!   comparison is on the bare ground pairs, never on the dressed places (whose excited-like part no P can absorb).
//! - **e_fibre**: the rest d evolves on the fast fibre and enters no slow block; its effect on a reading is at most
//!   |r[Y; I]·b_d|, b_d its fast coordinate (T = [[I, Y], [X̃, I]]: (I − YX̃)ρ_P = w_P − Y·w_Q, b_d = w_Q − X̃ρ_P,
//!   w = d's dressed coordinate); booked as e_fibre.
//! - A rescan's entry (§9.10) is the same solve, its target the bare ground block of the variant's stored lifted
//!   state; on a whole-sector node the stored state itself.
//! - Starts only on separated nodes (the scan moves a start drawn on an unseparated node to the first separated one
//!   after it); the dual made there where it is not (§3.4 补做).

use super::parts::{assemble, column};
use super::read::rows_of;
use super::site::{Kind, Site};
use motion_atom::GROUND;
use motion_core::{Lu, Mat, Work, C64, COMPLEX};
use motion_model::riccati;

/// What a variant starts from: the scout's ground block (GROUND × GROUND, row-major), or a stored full dressed
/// coordinate (a rescan's entry).
pub(crate) enum Target<'a> {
    Ground(&'a [C64]),
    Full(&'a [C64]),
}

/// The bare ground block (g × g, row-major) of a full dressed coordinate. Work: the unembed, counted.
fn ground_of(site: &Site, w: &[C64], work: &mut Work) -> Vec<C64> {
    let (rho, wk) = site.sector.unembed(w);
    *work += wk;
    let g = GROUND.min(rho.rows);
    let mut out = Vec::with_capacity(g * g);
    for i in 0..g {
        for j in 0..g {
            out.push(rho[(i, j)]);
        }
    }
    out
}

/// A variant's coordinates on a site (lift order o, `Slow::lift`) from its target; with `fibre` also V's e_fibre (row
/// units) of the rest. Err where the projection's normal matrix is singular, the fibre's solve is, or the dual does
/// not converge. Work: the s lifts and unembeds, the normal equations, the dual where made here, the reading, counted.
pub(crate) fn enter(site: &mut Site, target: Target<'_>, o: usize, fibre: bool) -> Result<(Vec<C64>, f64, Work), String> {
    let mut work = Work::default();
    let n = site.lab.n;
    let g = GROUND.min(n);
    if !matches!(site.kind, Kind::Slow(_)) {
        let w = match target {
            Target::Full(w) => w.to_vec(),
            Target::Ground(b) => {
                let mut lab = Mat::zeros(n, n);
                for i in 0..g {
                    for j in 0..g {
                        lab[(i, j)] = b[i * GROUND + j];
                    }
                }
                let (w, wk) = site.sector.embed(&lab);
                work += wk;
                w
            }
        };
        return Ok((w, 0.0, work));
    }
    let b: Vec<C64> = match target {
        Target::Ground(b) => (0..g * g).map(|e| b[(e / g) * GROUND + e % g]).collect(),
        Target::Full(w) => ground_of(site, w, &mut work),
    };
    let Kind::Slow(s) = &site.kind else { unreachable!("a slow site") };
    let d = site.sector.dimension;
    let sdim = s.p().len();
    let z = s.lift(o, 0.0, &mut work);
    // A (g² × s): the bare ground block of each lifted unit coordinate.
    let mut a = Mat::zeros(g * g, sdim);
    for j in 0..sdim {
        let mut e = vec![C64::ZERO; sdim];
        e[j] = C64::ONE;
        let (zq, wk) = z.apply(&e);
        work += wk;
        let col = ground_of(site, &assemble(d, s.p(), &s.q, &e, &zq), &mut work);
        for (i, x) in col.into_iter().enumerate() {
            a[(i, j)] = x;
        }
    }
    // A†A·σ = A†b.
    let ah = a.adjoint();
    let (ata, w1) = Mat::mul(&ah, &a);
    let (atb, w2) = ah.apply(&b);
    work += w1 + w2;
    let (lu, wk) = Lu::factor(&ata).map_err(|_| "P's ground part does not span its ground pairs".to_string())?;
    work += wk;
    let (sigma, wk) = lu.solve(&column(&atb));
    work += wk;
    let sigma = sigma.data;
    if !fibre {
        return Ok((sigma, 0.0, work));
    }
    // The rest d = b − A·σ on the bare ground pairs, its dressed coordinate w.
    let (fit, wk) = a.apply(&sigma);
    work += wk;
    let mut rest = Mat::zeros(n, n);
    let mut any = false;
    for e in 0..g * g {
        let r = b[e] - fit[e];
        any |= r != C64::ZERO;
        rest[(e / g, e % g)] = r;
    }
    work += Work(COMPLEX * (g * g) as f64);
    if !any {
        return Ok((sigma, 0.0, work));
    }
    let (wd, wk) = site.sector.embed(&rest);
    work += wk;
    if site.dual.is_none() {
        let Kind::Slow(s) = &site.kind else { unreachable!("a slow site") };
        let (dl, wk) = riccati::dual(&s.fold).map_err(|_| "the start's dual does not converge".to_string())?;
        work += wk;
        site.dual = Some(dl);
    }
    let Kind::Slow(s) = &site.kind else { unreachable!("a slow site") };
    let dual = site.dual.as_ref().expect("made");
    let wp: Vec<C64> = s.p().iter().map(|&i| wd[i]).collect();
    let wq: Vec<C64> = s.q.iter().map(|&i| wd[i]).collect();
    // (I − YX̃)ρ_P = w_P − Y·w_Q, b_d = w_Q − X̃ρ_P.
    let (yx, w1) = Mat::mul(&dual.y, &s.fold.x);
    let (yw, w2) = dual.y.apply(&wq);
    work += w1 + w2;
    let mut m = Mat::identity(sdim);
    work += m.add_scaled(C64::real(-1.0), &yx);
    let rhs: Vec<C64> = wp.iter().zip(&yw).map(|(x, y)| *x - *y).collect();
    let (lu, wk) = Lu::factor(&m).map_err(|_| "the fast fibre meets the slow block".to_string())?;
    work += wk;
    let (rho_p, wk) = lu.solve(&column(&rhs));
    work += wk;
    let (xr, wk) = s.fold.x.apply(&rho_p.data);
    work += wk;
    let bd: Vec<C64> = wq.iter().zip(&xr).map(|(x, y)| *x - *y).collect();
    // [Y·b_d; b_d] on the readings, over the start's trace.
    let (yb, wk) = dual.y.apply(&bd);
    work += wk;
    let fast = assemble(d, s.p(), &s.q, &yb, &bd);
    let (zs, wk) = z.apply(&sigma);
    work += wk;
    let lifted = assemble(d, s.p(), &s.q, &sigma, &zs);
    let (_, tr, wk) = rows_of(site, &lifted);
    work += wk;
    let (fr, _, wk) = rows_of(site, &fast);
    work += wk;
    let e_fibre = fr.iter().map(|x| x.abs()).fold(0.0, f64::max) / tr.abs();
    Ok((sigma, e_fibre, work))
}
