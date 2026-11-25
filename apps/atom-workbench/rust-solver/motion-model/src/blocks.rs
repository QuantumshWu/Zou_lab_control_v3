//! The block eigen-decomposition (spec `13_node.md` §6; owner of "块本征分解", `20_ownership.md` §1), shared by
//! the step's interaction picture, the selection reference's dressed basis and the landing's closed form.
//!
//! - Input: a node's rest generator Ĝ₀ and the blocks: the structure's exact blocks, cut further into the parts when
//!   the model splits.
//! - Output: the block-diagonal Λ, V, W and every block's κ₂.
//! - Algorithm: `motion_core::eig` block by block (`eig_blocks`).
//! - The selection's reference also refines it once on the ground-like invariant subspace: one Newton step on the
//!   excited-like side, then Rayleigh–Ritz within the subspace (`refine_ground`). For the reference alone, called by
//!   `16_refold_paths.md` §2; the step does not.
//! - Work: by the blocks' actual dimensions.
//!
//! The node's ground states are its first `GROUND` states (the model basis holds its ground states first, README
//! 记号), so a block's ground states are its indices below `GROUND`.

use motion_atom::GROUND;
use motion_core::{eig_blocks, Eig, EigBlocks, EigError, Lu, Mat, Work, COMPLEX, C64, DIVISION, MOVED};

/// A block-diagonal decomposition of a node's rest generator (spec §6).
#[derive(Clone, Debug)]
pub struct BlockEig {
    /// Per block its decomposition (Λ, V, W on the block's own indices) and the partition. The values are those of
    /// Ĝ₀ − `shift`·I (rad/µs).
    pub eig: EigBlocks,
    /// Per block κ₂(V).
    pub kappa2: Vec<f64>,
    /// The real shift the values are taken against (rad/µs): 0 from `decompose`; c_g, the mean of the ground
    /// diagonals (`16_refold_paths.md` §2), after `refine_ground`, so that the ground-like values stand near zero and
    /// μ = ν_a + ν_b* takes no difference of large numbers. A real shift moves no eigenvector.
    pub shift: f64,
}

/// The block eigen-decomposition of Ĝ₀ on the given blocks (spec §6). Owner: "块本征分解". Precondition: the
/// blocks partition P and Ĝ₀ has no element between them. Guarantee: `eig`'s per block, A·V = V·Λ to n·u·‖A‖ on
/// each block; `shift` 0. Work: `eig_blocks`'.
pub fn decompose(generator: &Mat, blocks: &[Vec<usize>]) -> Result<(BlockEig, Work), EigError> {
    let (eig, work) = eig_blocks(generator, blocks)?;
    let kappa2 = eig.eigs.iter().map(|e| e.kappa2).collect();
    Ok((BlockEig { eig, kappa2, shift: 0.0 }, work))
}

/// The reference's refinement on the ground-like invariant subspace (spec §6; `16_refold_paths.md` §2): one Newton
/// step on the excited-like side, Rayleigh–Ritz within the subspace. Precondition: `eig` the decomposition of
/// `generator` on its blocks; `ground_like` per block the number n_g of ground-like dressed states, which is the
/// block's count of ground states (its indices below `GROUND`). Guarantee: the subspace invariant to the Newton
/// step's quadratic order; the values re-taken against c_g (`shift` = c_g, the mean of Re Ĝ₀ over every ground
/// diagonal), W = V⁻¹ again, each value's condition and κ₂ anew. Work: per block the residuals, the step, the Ritz
/// problem's `eig`, the inverse and the norms, counted.
///
/// With A = Ĝ₀ − c_g on the block, g the ground-like columns, e the others:
/// 1. R_g = A·V_g − V_g·diag(ν_g);
/// 2. E_eg = W_e·R_g, Δ_ij = E_ij/(ν_j − ν_i), V_g ← V_g + V_e·Δ (an exactly zero denominator, a degenerate pair, is
///    not stepped: the Ritz step needs the subspace, not the vector);
/// 3. G = diag(ν_g) + W_g·R′_g (R′ the new residual; W_g·V_g = I still, as W_g·V_e = 0), G = Z·diag(ν′)·Z⁻¹,
///    V_g ← V_g·Z with unit columns, ν_g ← ν′.
///
/// e's columns stand. Why: QR leaves ε‖A‖ on every eigenpair; a block holding a line far off the frame puts it on
/// the ground-like vectors, and the fold, which takes W·A·V for diagonal, would carry that coupling into Λ through the
/// refill. The centring c_g keeps the ground-like values near zero, so the Ritz values round at ε times the couplings.
pub fn refine_ground(eig: &mut BlockEig, generator: &Mat, ground_like: &[usize]) -> Result<Work, EigError> {
    let mut work = Work::default();
    let centre = ground_centre(generator);
    // The values against the new shift: λ + shift − c_g (exact where the shift is c_g already).
    let moved = eig.shift - centre;
    for k in 0..eig.eig.blocks.len() {
        let idx = eig.eig.blocks[k].clone();
        let nb = idx.len();
        let ground = ground_locals(&idx);
        debug_assert_eq!(ground.len(), ground_like[k], "n_g of block {k} against its ground states");
        let e = &mut eig.eig.eigs[k];
        if moved != 0.0 {
            for v in e.values.iter_mut() {
                *v = *v + C64::real(moved);
            }
        }
        let like = ground_like_of(e, &ground);
        work += Work(MOVED * nb as f64 + 3.0 * (nb * nb) as f64 + DIVISION * nb as f64);
        let g: Vec<usize> = (0..nb).filter(|&a| like[a]).collect();
        let o: Vec<usize> = (0..nb).filter(|&a| !like[a]).collect();
        if g.is_empty() {
            continue;
        }
        // A = Ĝ₀ − c_g on the block.
        let mut a = Mat::zeros(nb, nb);
        for (li, &i) in idx.iter().enumerate() {
            for (lj, &j) in idx.iter().enumerate() {
                a[(li, lj)] = generator[(i, j)];
            }
            a[(li, li)] = a[(li, li)] - C64::real(centre);
        }
        work += Work(MOVED * (nb * nb) as f64);
        let nu: Vec<C64> = g.iter().map(|&c| e.values[c]).collect();
        let mut vg: Vec<Vec<C64>> = g.iter().map(|&c| (0..nb).map(|m| e.right[(m, c)]).collect()).collect();
        // 1–2. The Newton step along e.
        let (r, w) = residuals(&a, &vg, &nu);
        work += w;
        for (j, rj) in r.iter().enumerate() {
            for &i in &o {
                let mut eij = C64::ZERO;
                for m in 0..nb {
                    eij = eij.mul_add(e.left[(i, m)], rj[m]);
                }
                let den = nu[j] - e.values[i];
                if den == C64::ZERO {
                    continue;
                }
                let delta = eij / den;
                for m in 0..nb {
                    vg[j][m] = vg[j][m].mul_add(e.right[(m, i)], delta);
                }
            }
        }
        work += Work(COMPLEX * (2 * g.len() * o.len() * nb) as f64 + (DIVISION + 2.0 * COMPLEX) * (g.len() * o.len()) as f64);
        // 3. Rayleigh–Ritz in the ground-like subspace.
        let (r, w) = residuals(&a, &vg, &nu);
        work += w;
        let ng = g.len();
        let mut gm = Mat::zeros(ng, ng);
        for p in 0..ng {
            for q in 0..ng {
                let mut s = if p == q { nu[p] } else { C64::ZERO };
                for m in 0..nb {
                    s = s.mul_add(e.left[(g[p], m)], r[q][m]);
                }
                gm[(p, q)] = s;
            }
        }
        work += Work(COMPLEX * (ng * ng * nb) as f64);
        let (small, w) = motion_core::eig(&gm)?;
        work += w;
        for (kk, &col) in g.iter().enumerate() {
            let mut x = vec![C64::ZERO; nb];
            for (j, v) in vg.iter().enumerate() {
                let z = small.right[(j, kk)];
                for m in 0..nb {
                    x[m] = x[m].mul_add(v[m], z);
                }
            }
            let norm = x.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            for m in 0..nb {
                e.right[(m, col)] = x[m].scale(1.0 / norm);
            }
            e.values[col] = small.values[kk];
        }
        work += Work(COMPLEX * (ng * ng * nb) as f64 + 5.0 * (ng * nb) as f64 + DIVISION * ng as f64);
        // W = V⁻¹ again, and the conditions.
        let (lu, w) = Lu::factor(&e.right).map_err(|_| EigError { dimension: nb, iterations: 0 })?;
        work += w;
        let (inv, w) = lu.inverse();
        work += w;
        e.left = inv;
        work += conditions(e)?;
        eig.kappa2[k] = e.kappa2;
    }
    eig.shift = centre;
    Ok(work)
}

/// c_g, the real mean of the generator's ground diagonals (`16_refold_paths.md` §2): Re Ĝ_ii over the node's ground
/// states i < `GROUND` (a real number cancels exactly in Aρ + ρA† and in μ = ν_a + ν_b*). Work: one per state.
pub(crate) fn ground_centre(generator: &Mat) -> f64 {
    let g = GROUND.min(generator.rows);
    if g == 0 {
        return 0.0;
    }
    (0..g).map(|i| generator[(i, i)].re).sum::<f64>() / g as f64
}

/// The local places of a block's ground states (its node indices below `GROUND`).
pub(crate) fn ground_locals(block: &[usize]) -> Vec<usize> {
    block.iter().enumerate().filter(|&(_, &i)| i < GROUND).map(|(l, _)| l).collect()
}

/// A block's ground-like dressed states (`16_refold_paths.md` §4): the n_g of largest ground weight
/// Σ_{i ground}|V_ia|²/Σ_i|V_ia|², n_g the block's ground states `ground` (local places); ties by the lower index.
/// Work: none counted (the caller counts the weights).
pub(crate) fn ground_like_of(e: &Eig, ground: &[usize]) -> Vec<bool> {
    let b = e.values.len();
    let weight: Vec<f64> = (0..b)
        .map(|a| {
            let all: f64 = (0..b).map(|i| e.right[(i, a)].norm_sqr()).sum();
            let on: f64 = ground.iter().map(|&i| e.right[(i, a)].norm_sqr()).sum();
            if all > 0.0 {
                on / all
            } else {
                0.0
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..b).collect();
    order.sort_by(|&p, &q| weight[q].total_cmp(&weight[p]).then(p.cmp(&q)));
    let mut like = vec![false; b];
    for &a in &order[..ground.len().min(b)] {
        like[a] = true;
    }
    like
}

/// The residual columns A·v_j − ν_j·v_j. Work: per column n² + n `COMPLEX`.
fn residuals(a: &Mat, cols: &[Vec<C64>], values: &[C64]) -> (Vec<Vec<C64>>, Work) {
    let n = a.rows;
    let mut work = Work::default();
    let out = cols
        .iter()
        .zip(values)
        .map(|(x, v)| {
            let (ax, w) = a.apply(x);
            work += w + Work(COMPLEX * n as f64);
            ax.into_iter().zip(x).map(|(p, q)| p - *v * *q).collect()
        })
        .collect();
    (out, work)
}

/// Each value's condition ‖w_k‖‖v_k‖/|w_k·v_k| and κ₂(V) = ‖V‖₂‖W‖₂, of a decomposition whose V and W changed.
fn conditions(e: &mut Eig) -> Result<Work, EigError> {
    let n = e.values.len();
    let mut work = Work::default();
    for k in 0..n {
        let (mut wn, mut vn, mut dot) = (0.0, 0.0, C64::ZERO);
        for m in 0..n {
            wn += e.left[(k, m)].norm_sqr();
            vn += e.right[(m, k)].norm_sqr();
            dot = dot.mul_add(e.left[(k, m)], e.right[(m, k)]);
        }
        e.cond[k] = (wn * vn).sqrt() / dot.abs();
    }
    work += Work((COMPLEX + 6.0) * (n * n) as f64 + 3.0 * DIVISION * n as f64);
    let (nv, w) = e.right.norm2()?;
    work += w;
    let (nw, w) = e.left.norm2()?;
    work += w;
    e.kappa2 = nv * nw;
    Ok(work)
}

#[cfg(test)]
mod tests;
