//! The exact fold's slow part for τ_mem (spec `16_refold_paths.md` §2–§3.2, §5, §6; FINAL_8state_pipeline §2.1: G's
//! build reads τ_mem for the split's prior, `memory_at`). Owner (`20_ownership.md` §1–§2) of the sector, C and B's
//! landing (`Sector::of`), "精确折叠 X、Λ" (`fold_slow`), "分得开" (`separated`) and τ_mem (`memory`).
//!
//! **The frame** (§2): on a sector ρ̇ = Lρ, L = L₀ + R (no-jump evolution and refill), the sector the ground blocks'
//! diagonal pairs closed under the jumps. In the dressed basis (the node's block decomposition, `blocks.rs`)
//! L̂ = diag(μ) + B·C, B the Kronecker form of W's ground columns (never dense, `kron.rs`), C from the model's jump
//! operators pair by pair (`sector.rs`). The generator A = −i(Ĝ − c_g), c_g the real mean of all ground diagonals,
//! cancelling exactly in Aρ + ρA† and in μ = ν_a + ν_b*.
//!
//! **The slow invariant subspace** (§3.1): the graph {[ρ_P; Xρ_P]}, X (q × s) solving L_QP + L_QQ·X = X·(L_PP + L_PQ·X);
//! Λ = L_PP + L_PQ·X (Stewart 1973). With L_PP = diag(μ_S) + B_S·C_S, L_PQ = B_S·C_F, L_QP = B_F·C_S,
//! L_QQ = diag(μ_F) + B_F·C_F: diag(μ_F)·X − X·diag(μ_S) = (X·B_S − B_F)·W, W = C_S + C_F·X (r × s).
//!
//! **The map** (§3.2, `fold_slow`): X₁ = −(B_F·C_S) ⊘ (μ_f − μ_s) in closed form; W = C_S + C_F·X_k, Z = B·W (Kronecker),
//! X*_{k+1} = (X_k·Z_S − Z_F) ⊘ (μ_f − μ_s); the second plain, Anderson(5) from the third; stopped where the ratio of
//! successive changes falls below `MAP_AGAIN` or at round-off (`iterate.rs`). Λ_k = diag(μ_S) + Z_S(X_k) from the
//! map's own product. The trace is exact at the fixed point alone (ℓ_kᵀ·Λ_k = −1_Qᵀ·Ric(X_k)); the memory time removes
//! the trace mode.
//!
//! **Separated** (§5), the one judgement: the map converged (else no Fold exists), and P's displacement
//! max_j min_s |λ_j − μ_s| < sep_node, Λ's eigenvalues' least distance to μ_F; its eig(Λ_k) handed to τ_mem.

use motion_core::smaller;
use motion_core::larger;
pub mod iterate;
mod kron;
mod rates;
mod sector;

pub use sector::generator_at;

use iterate::fixed_point;
use motion_core::{eig_no_kappa, Eig, Mat, Work, COMPLEX, C64, DIVISION, MOVED};
use std::sync::Arc;

/// A Liouville sector in the dressed basis: L̂ = diag(μ) + B·C (spec §2), borrowed from a node and its block
/// decomposition, owning what it hands out.
///
/// **The basis and the change of coordinates are owned here alone**, shared by the selection and the step's fast
/// part. The sector is the closure of the ground blocks' diagonal pairs under the jumps: a place (a, b) is a pair of
/// dressed-state indices, the dressed states numbered block after block in `BlockEig`'s block order (within a block in
/// its `Eig`'s order); the places are the member block pairs (X, Y) in order, each row-major (`pairs()`). The dressed
/// coordinate of a lab density ρ is ρ̂ = WρW† (W = V⁻¹, block-diagonal), ρ = Vρ̂V†. Beats compose as
/// Σ_k X_k·e^{−iΩ_k t}, ∂ₜ giving −iΩ_k.
#[derive(Clone, Debug)]
pub struct Sector {
    /// d, the sector's dimension: Σ b_X·b_Y over its member block pairs.
    pub dimension: usize,
    /// μ = ν_a + ν_b* per place (1/µs).
    pub mu: Vec<C64>,
    /// C (r × d, row-major), from the model's jump operators: C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*, r the sector's
    /// bare ground pairs (i, j), i, j < g = min(`GROUND`, n), in (i, j) order.
    pub c: Mat,
    /// Per place whether it is ground-like (both dressed states ground-like).
    pub ground_like: Vec<bool>,
    /// The dressed basis.
    basis: Arc<Basis>,
}

/// A sector's μ part (`Sector::spectrum`, spec §2): its places, μ and the ground-like places on the dressed basis,
/// without C -- what the cut reads (the selection's pre-scan, spec §9.2 P0), as the prototype's dressed basis
/// (s:refold.rs l.267–343). `Sector::of` makes this first and C on it; μ is made nowhere else.
#[derive(Clone, Debug)]
pub struct Spectrum {
    /// d, the sector's dimension: Σ b_X·b_Y over its member block pairs.
    pub dimension: usize,
    /// μ = ν_a + ν_b* per place (1/µs).
    pub mu: Vec<C64>,
    /// Per place whether it is ground-like (both dressed states ground-like).
    pub ground_like: Vec<bool>,
    /// The dressed basis (the sector's, once C is made on it).
    basis: Arc<Basis>,
}

/// The dressed basis of a sector (private): n the node's states; V (n × n, row i a node state, column a a dressed
/// state) and W = V⁻¹ (row a a dressed state, column i a node state), both block-diagonal up to the numbering.
#[derive(Clone, Debug)]
struct Basis {
    n: usize,
    /// g = min(`GROUND`, n), the ground states; W's first g columns are B's Kronecker factor U (`kron.rs`).
    g: usize,
    v: Mat,
    w: Mat,
    /// The places (a, b) in order.
    pairs: Vec<(usize, usize)>,
    /// Per place its index a·n + b in the full n × n dressed matrix.
    full: Vec<usize>,
    /// Per sector ground pair its index i·g + j among the g² bare ground pairs; and back (usize::MAX off the sector).
    ground: Vec<usize>,
    ground_at: Vec<usize>,
    /// Per block its first dressed label and its size; the dressed labels' node states; the member pairs (X, Y) with
    /// their first place.
    blocks: Vec<(usize, usize)>,
    states: Vec<usize>,
    pair_blocks: Vec<(usize, usize, usize)>,
}



/// The exact fold of a sector on the slow set P (spec §3.2): what `separated` and τ_mem read.
#[derive(Clone, Debug)]
pub struct Fold {
    /// Λ_k = diag(μ_S) + Z_S(X_k) (s × s).
    pub lambda: Mat,
    /// The slow set P (places, ascending).
    pub p: Vec<usize>,
    /// μ_S, μ_F (the fast places Q the sector's others, ascending); the sector's dimension.
    mu_s: Vec<C64>,
    mu_f: Vec<C64>,
    dimension: usize,
}

/// A node whose map does not converge, or a fast place's μ equal to a slow one's (spec §3.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unseparated;

/// The map part of the exact fold on the slow set p (spec §3.2). Owner: "精确折叠 X、Λ" and the judgement "一个节点再
/// 不再映射". Precondition: p the sector's places of P, ascending, distinct, holding the zero mode. Guarantee: the
/// module's rule, Λ_k; `Unseparated` where the map does not converge or a fast place's μ equals a slow one's. Work:
/// closed form q·s, per map r·q·s + L_B(s) + q·s², the extraction, counted.
pub fn fold_slow(sector: &Sector, p: &[usize]) -> Result<(Fold, Work), Unseparated> {
    let d = sector.dimension;
    debug_assert!(!p.is_empty() && p.windows(2).all(|w| w[0] < w[1]) && p.iter().all(|&k| k < d), "a slow set within the sector");
    let basis = &sector.basis;
    let mut in_p = vec![false; d];
    for &k in p {
        in_p[k] = true;
    }
    let f: Vec<usize> = (0..d).filter(|&k| !in_p[k]).collect();
    let (s, q) = (p.len(), f.len());
    let r = basis.ground.len();
    let mut work = Work(MOVED * d as f64);
    let c_s = cols_of(&sector.c, p);
    let c_f = cols_of(&sector.c, &f);
    work += Work(MOVED * (d * r) as f64);
    let mu_s: Vec<C64> = p.iter().map(|&k| sector.mu[k]).collect();
    let mu_f: Vec<C64> = f.iter().map(|&k| sector.mu[k]).collect();
    let mut den = Vec::with_capacity(q * s);
    for a in 0..q {
        for b in 0..s {
            let gap = mu_f[a] - mu_s[b];
            if gap == C64::ZERO {
                return Err(Unseparated);
            }
            den.push(C64::ONE / gap);
        }
    }
    work += Work((DIVISION + 2.0 * COMPLEX) * (q * s) as f64);
    let (bc, w) = basis.land(&c_s, &f);
    work += w;
    let first: Vec<C64> = bc.data.iter().zip(&den).map(|(a, r)| -(*a * *r)).collect();
    work += Work(COMPLEX * (q * s) as f64);
    // The map's buffers on this thread, reused over its steps and from fold to fold (the products written in place,
    // round 16; every entry written before it is read). Z_S the last step's, as the fixed point hands back.
    let z_s = SLOW.with(|cell| -> Result<_, Unseparated> {
        let mut scratch = cell.borrow_mut();
        let SlowScratch { xm, wm, zs, zf, xz } = &mut *scratch;
        xm.rows = q;
        xm.cols = s;
        xm.data.resize(q * s, C64::ZERO);
        let map = |x: &[C64]| -> (Vec<C64>, Work) {
            xm.data.copy_from_slice(x);
            let mut w = Mat::mul_into(&c_f, xm, wm);
            w += wm.add_scaled(C64::ONE, &c_s);
            let w1 = basis.land_parts_into(wm, p, &f, zs, zf);
            let w2 = Mat::mul_into(xm, zs, xz);
            let next = xz.data.iter().zip(&zf.data).zip(&den).map(|((a, b), r)| (*a - *b) * *r).collect();
            (next, w + w1 + w2 + Work(2.0 * COMPLEX * (q * s) as f64))
        };
        if !fixed_point(first, d, &mut work, map) {
            return Err(Unseparated);
        }
        Ok(zs.clone())
    })?;
    let mut lambda = z_s;
    for (i, m) in mu_s.iter().enumerate() {
        lambda[(i, i)] = lambda[(i, i)] + *m;
    }
    work += Work(MOVED * (s * s) as f64);
    let fold = Fold { lambda, p: p.to_vec(), mu_s, mu_f, dimension: d };
    Ok((fold, work))
}

/// `fold_slow`'s buffers on this thread (the map's products and parts): sized by the largest fold met, never shrunk;
/// written before read. `fold_slow` makes no nested call for the same thread.
#[derive(Default)]
struct SlowScratch {
    xm: Mat,
    wm: Mat,
    zs: Mat,
    zf: Mat,
    xz: Mat,
}

thread_local! {
    static SLOW: std::cell::RefCell<SlowScratch> = std::cell::RefCell::new(SlowScratch::default());
}

/// Whether the node is separated (spec §5): P's displacement max_j min_s |λ_j − μ_s| below sep_node, Λ's eigenvalues'
/// least distance to μ_F. Owner and judgement "分得开", the one implementation. Precondition: the fold exists (its map
/// converged). Guarantee: (separated, eig(Λ_k)) -- the one decomposition τ_mem (`memory`) reads; false (and no eig)
/// where Λ does not decompose. Work: one s × s `eig_no_kappa` and s·d comparisons.
pub fn separated(fold: &Fold) -> (bool, Option<Eig>, Work) {
    let Ok((e, mut work)) = eig_no_kappa(&fold.lambda) else { return (false, None, Work::default()) };
    let s = fold.p.len();
    let mu_s = &fold.mu_s;
    let near = |v: C64, of: &[C64]| of.iter().map(|m| (*m - v).abs()).fold(f64::INFINITY, smaller);
    let moved = e.values.iter().map(|&v| near(v, mu_s)).fold(0.0, larger);
    let sep = e.values.iter().map(|&v| near(v, &fold.mu_f)).fold(f64::INFINITY, smaller);
    work += Work((s * fold.dimension) as f64);
    (moved < sep, Some(e), work)
}

/// τ_mem (spec §6), the one implementation: 1/(the slowest nonzero decay rate of Λ), read on Λ's eigenvalues with the
/// trace mode (the one of least modulus) taken out. Precondition: `eigenvalues` eig(Λ_k)'s (`separated`'s). Guarantee:
/// τ_mem (µs), +∞ where no other mode decays. Work: s comparisons.
pub fn memory(eigenvalues: &[C64]) -> f64 {
    if eigenvalues.len() <= 1 {
        return f64::INFINITY;
    }
    let trace = (0..eigenvalues.len()).min_by(|&a, &b| eigenvalues[a].abs().total_cmp(&eigenvalues[b].abs())).unwrap();
    let slowest = eigenvalues.iter().enumerate().filter(|&(i, _)| i != trace).map(|(_, v)| -v.re).filter(|&r| r > 0.0).fold(f64::INFINITY, smaller);
    if slowest.is_finite() {
        1.0 / slowest
    } else {
        f64::INFINITY
    }
}

/// The columns `idx` of m.
fn cols_of(m: &Mat, idx: &[usize]) -> Mat {
    let mut out = Mat::zeros(m.rows, idx.len());
    if idx.is_empty() {
        return out;
    }
    for (row, dst) in m.data.chunks_exact(m.cols).zip(out.data.chunks_exact_mut(idx.len())) {
        for (o, &k) in dst.iter_mut().zip(idx) {
            *o = row[k];
        }
    }
    out
}

#[cfg(test)]
mod tests;

