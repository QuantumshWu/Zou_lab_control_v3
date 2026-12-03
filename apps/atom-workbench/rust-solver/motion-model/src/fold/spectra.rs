//! The folded blocks' spectra tabled in the tweezer's intensity s (spec `12_structure_fold.md` §7.5; the eleventh
//! ruling; the prototype's impl-n `model/rs/fold_table.rs`): made once per model, read by every point fold.
//!
//! - **What is tabled**: G₀(s) = B + s·S, affine in s; every other factor that varies with the point is ΔG, out of the
//!   denominator and booked by the point fold (§7.2 N3, `13_node.md` §3.3).
//! - **Clusters**: the block's states by the atom's hyperfine level (manifold, F). A cluster's spectral projector
//!   P_c(s) = Σ_{k∈c} v_k w_k is analytic in s while the clusters stay apart, however its own states cross; its basis in
//!   the gauge of its own states W_c = P_c[:, c], W̃_c = (P_c[c, c])⁻¹ P_c[c, :] (W̃_c W_c = 1), and its block
//!   B_c = W̃_c G₀ W_c about its centre c_c (the mean of its states' Re G₀ at s = ½) (impl-n fold_table.rs l.18–27).
//!   An eigenpair goes to the cluster its projector's diagonal weighs most; where a cluster does not get as many as it
//!   has states (its level crosses another on [0, 1]) the block is not tabled.
//! - **Pieces**: [0, 1] one piece; the Chebyshev coefficients at the Lobatto points of W, W̃, every B_c − c_c and
//!   T̂ = W̃ S W, the degree N = 16, 32, 64, … until every quantity's coefficients chop by Chebfun's `standardChop`
//!   (Aurentz & Trefethen, "Chopping a Chebyshev series", ACM TOMS 43(4), 2017; `standard_chop`): the plateau is found
//!   in the coefficients' own envelope, its height given by them, no floor estimated beforehand and no two noises
//!   compared. The series kept to the largest cutoff over the quantities; what the samples' own errors leave in it is
//!   booked by the piece's residuals (W̃W − 1, T̂ − W̃SW and per sum W̃(G₀ − c_z)W − (B − c_z), `residuals`). No plateau by
//!   degree `MAX_DEGREE`: the block is not tabled.
//! - **r(s)**: per piece, per sample s_i and amplitude sum z, Rn_i = max_{a∈z} √(‖R‖₁‖R‖∞), R = (z_a(s_i) − G₀(s_i))⁻¹;
//!   at a node r(s) = min_i Rn_i/(1 − |s − s_i|·Rn_i·drift_z), drift_z = max_a √(‖e_a − S‖₁‖e_a − S‖∞) (PLAN l.265:
//!   A(s) = A(s_i) + (s − s_i)(e_a − S), a Neumann series; no eigenvector condition number).
//! - **At a node** (impl-n `BlockTable::fill`): the sums at s, every cluster block decomposed exactly B_c = U_c Λ_c U_c⁻¹;
//!   V = W diag(U_c), V⁻¹ = diag(U_c⁻¹) W̃, λ = c_c + Λ_c, T̂_s = diag(U_c⁻¹) T̂ diag(U_c).

use motion_core::{larger, smaller};
use super::dense::{from_fn, zeros, Spectrum};
use super::FoldPlan;
use motion_atom::Atom;
use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{Lu, Mat, Work, C64, COMPLEX, DIVISION};

/// A cluster of a block's states: its states (local indices, ascending), its first column in the cluster order, its
/// centre c_c.
#[derive(Clone, Debug, PartialEq)]
pub struct TableCluster {
    pub states: Vec<usize>,
    pub at: usize,
    pub centre: f64,
}

/// One piece of s (§7.5): its ends, its degree, the coefficients `[degree + 1][width]` of the row
/// [W (d²) | W̃ (d²) | per cluster B_c − c_c (m_c²) | T̂ (d²)], the samples and per amplitude sum of the block its Rn at
/// each sample, the chopped plateau's height.
#[derive(Clone, Debug, PartialEq)]
pub struct TablePiece {
    pub a: f64,
    pub b: f64,
    pub degree: usize,
    coefficients: Vec<C64>,
    pub samples: Vec<f64>,
    /// Per amplitude sum of the block (in `BlockTable::sums`' order), per sample, Rn_i.
    pub norms: Vec<Vec<f64>>,
    /// The largest coefficient chopped off over its quantity's largest (the plateau's height, relative), over the
    /// quantities.
    pub tail: f64,
    /// sup over the piece of [‖W̃W − 1‖, ‖T̂ − W̃SW‖] of the series the node evaluates (`residuals`).
    pub residual: [f64; 2],
    /// Per amplitude sum of the block (`BlockTable::sums`' order), sup over the piece of ‖W̃(G₀ − c_z)W − (B − c_z)‖,
    /// c_z its centre (`BlockTable::centres`): the decomposition's residual about the sum's own energy (round 18).
    pub shifted: Vec<f64>,
}

/// A block's table (§7.5).
#[derive(Clone, Debug, PartialEq)]
pub struct BlockTable {
    pub d: usize,
    pub clusters: Vec<TableCluster>,
    /// Σ_c m_c².
    squares: usize,
    pub pieces: Vec<TablePiece>,
    /// The amplitude sums of the block (indices into `FoldPlan::amplitudes`) and each one's drift_z.
    pub sums: Vec<usize>,
    pub drift: Vec<f64>,
    /// Per amplitude sum its centre c_z: the mean of its columns' energies z_a(½) (round 18: x2 about it).
    pub centres: Vec<f64>,
}

/// Every folded block's table, None where it is not tabled (and why).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SpectralTables {
    pub blocks: Vec<Option<BlockTable>>,
    pub why: Vec<(usize, String)>,
}

/// The table read's own working memory, kept by the point fold's scratch (no allocation in the clusters' spectra).
#[derive(Default)]
pub(crate) struct ReadScratch {
    eig: motion_core::EigScratch,
    out: motion_core::Eig,
    block: Mat,
}

/// What a node reads off a block's table at s.
pub(crate) struct Read {
    pub values: Vec<C64>,
    pub right: Mat,
    pub left: Mat,
    /// T̂_s on the eigenbasis, d × d row-major.
    pub s_hat: Vec<C64>,
    /// Per amplitude sum of the block its r(s) (∞ where no sample bounds it).
    pub norms: Vec<f64>,
    /// The decomposition's residual at s, booked as N = V⁻¹V and M = V⁻¹G₀V (round 18, spec §7.5):
    /// [‖N − 1‖, ‖T̂_s − V⁻¹SV‖] = [κ_U·sup‖W̃W − 1‖ + ν, κ_U·sup‖T̂ − W̃SW‖], κ_U = ‖U⁻¹‖‖U‖ and
    /// ν = max_c ‖U_c⁻¹U_c − 1‖.
    pub residual: [f64; 2],
    /// Per amplitude sum ‖V⁻¹(G₀ − c_z)V − (Λ − c_z)‖ ≤ κ_U·(the piece's `shifted`) + max_c ‖U_c⁻¹(B_c − c_c)U_c − (Λ_c − c_c)‖
    /// + max_c |c_c − c_z|·ν: every term invariant under a shift of all energies.
    pub shifted: Vec<f64>,
}

/// √(‖M‖₁‖M‖∞) of a d × d row-major matrix.
pub(crate) fn norm_bound(m: &[C64], d: usize) -> f64 {
    let one = (0..d).map(|j| (0..d).map(|i| m[i * d + j].abs()).sum::<f64>()).fold(0.0, larger);
    let inf = (0..d).map(|i| m[i * d..(i + 1) * d].iter().map(|z| z.abs()).sum::<f64>()).fold(0.0, larger);
    (one * inf).sqrt()
}


/// Per amplitude sum of the block its Rn at s: the columns' resolvents at z_a(s) by LU, max √(‖R‖₁‖R‖∞) (∞ where
/// singular). Work: counted.
fn resolvent_norms(plan: &FoldPlan, x: usize, sums: &[usize], s: f64) -> (Vec<f64>, Work) {
    let d = plan.blocks[x].states.len();
    let g = generator(plan, x, s);
    let mut work = Work::default();
    // Rn per amplitude sum: the columns' resolvents at z_a(s) by LU, √(‖R‖₁‖R‖∞).
    let mut norms = Vec::with_capacity(sums.len());
    for &zi in sums {
        let z = &plan.amplitudes[zi];
        let mut top = 0.0_f64;
        for e in &z.energies {
            let za = e[0] + e[1] * s;
            let a = from_fn(d, d, |i, j| if i == j { C64::real(za) - g[(i, j)] } else { -g[(i, j)] });
            let rn = match Lu::factor(&a) {
                Ok((lu, w)) => {
                    work += w;
                    let (r, w) = lu.inverse();
                    work += w;
                    norm_bound(&r.data, d)
                }
                Err(_) => f64::INFINITY,
            };
            top = top.max(rn);
        }
        norms.push(top);
    }
    (norms, work)
}

/// The quantities' ranges in a row: [W, W̃, B_c per cluster, T̂].
pub(super) fn ranges(d: usize, clusters: &[TableCluster]) -> Vec<(usize, usize)> {
    let d2 = d * d;
    let mut out = vec![(0, d2), (d2, 2 * d2)];
    let mut at = 2 * d2;
    for c in clusters {
        let m = c.states.len();
        out.push((at, at + m * m));
        at += m * m;
    }
    out.push((at, at + d2));
    out
}

/// G₀(s) = B + s·S of block `x`.
fn generator(plan: &FoldPlan, x: usize, s: f64) -> Mat {
    let blk = &plan.blocks[x];
    let d = blk.states.len();
    from_fn(d, d, |i, j| blk.b[i * d + j] + blk.s[i * d + j] * s)
}

/// A block's sample at s (impl-n fold_table.rs `sample`, l.359–480). G₀(s) decomposed about its centre c = mean Re g_ii
/// (round 17: the eigensolver's backward error u·‖G₀ − c‖, not u·‖G₀‖; the eigenvectors are those of G₀), that matrix
/// shaken by `shake`·max|G₀ − c|·(ξ + iη) elementwise where `shake` > 0 (`accuracy`); the products of G₀ itself. Err
/// where the spectrum does not converge or the eigenpairs do not match the clusters' states.
pub(super) fn sample(plan: &FoldPlan, x: usize, clusters: &[TableCluster], s: f64, shake: f64) -> Result<(Vec<C64>, Work), String> {
    let blk = &plan.blocks[x];
    let d = blk.states.len();
    let d2 = d * d;
    let mut work = Work::default();
    let g = generator(plan, x, s);
    let mut e = g.clone();
    let centre = (0..d).map(|i| g[(i, i)].re).sum::<f64>() / d as f64;
    for i in 0..d {
        e[(i, i)] -= C64::real(centre);
    }
    work += Work((2 * d) as f64);
    let most = e.data.iter().map(|z| z.abs()).fold(0.0, larger);
    if shake > 0.0 {
        for (k, z) in e.data.iter_mut().enumerate() {
            *z += C64::new(jitter(SHAKE_SEED, s, 2 * k as u64), jitter(SHAKE_SEED, s, 2 * k as u64 + 1)).scale(shake * most);
        }
    }
    #[cfg(test)]
    {
        let (dg, _, seed) = PERTURB.with(|p| p.get());
        if dg > 0.0 {
            for (k, z) in e.data.iter_mut().enumerate() {
                *z += C64::new(jitter(seed, s, 2 * k as u64), jitter(seed, s, 2 * k as u64 + 1)).scale(dg * most);
            }
        }
    }
    let (sp, w) = Spectrum::of_no_kappa(&e).map_err(|e| format!("s = {s}: no spectrum ({e:?})"))?;
    work += w;
    let (v, vi) = (&sp.eig.right, &sp.eig.left);
    // Each eigenpair to the cluster its projector's diagonal weighs most.
    let weight = |k: usize, c: &TableCluster| -> f64 { c.states.iter().map(|&i| (v[(i, k)] * vi[(k, i)]).re).sum() };
    let of: Vec<usize> = (0..d).map(|k| (0..clusters.len()).max_by(|&a, &b| weight(k, &clusters[a]).total_cmp(&weight(k, &clusters[b]))).unwrap()).collect();
    if clusters.iter().enumerate().any(|(c, cl)| of.iter().filter(|&&o| o == c).count() != cl.states.len()) {
        return Err(format!("s = {s}: the eigenpairs do not match the clusters' states (a level crosses another)"));
    }
    let mut w_mat = zeros(d, d);
    let mut wt = zeros(d, d);
    for (c, cl) in clusters.iter().enumerate() {
        let mut p = zeros(d, d);
        for k in (0..d).filter(|&k| of[k] == c) {
            for i in 0..d {
                let vik = v[(i, k)];
                for j in 0..d {
                    p[(i, j)] += vik * vi[(k, j)];
                }
            }
        }
        work += Work(COMPLEX * (cl.states.len() * d2) as f64);
        let pcc = from_fn(cl.states.len(), cl.states.len(), |i, j| p[(cl.states[i], cl.states[j])]);
        let (lu, w) = Lu::factor(&pcc).map_err(|_| format!("s = {s}: P_c[c, c] singular"))?;
        work += w;
        for (j, &st) in cl.states.iter().enumerate() {
            for i in 0..d {
                w_mat[(i, cl.at + j)] = p[(i, st)];
            }
        }
        let rhs = from_fn(cl.states.len(), d, |r, i| p[(cl.states[r], i)]);
        let (sol, w) = lu.solve(&rhs);
        work += w;
        for r in 0..cl.states.len() {
            for i in 0..d {
                wt[(cl.at + r, i)] = sol[(r, i)];
            }
        }
    }
    let smat = Mat { rows: d, cols: d, data: blk.s.clone() };
    let (gw, w1) = Mat::mul(&g, &w_mat);
    let (full, w2) = Mat::mul(&wt, &gw);
    let (sw, w3) = Mat::mul(&smat, &w_mat);
    let (hat, w4) = Mat::mul(&wt, &sw);
    work += w1 + w2 + w3 + w4;
    let mut row = Vec::with_capacity(3 * d2 + clusters.iter().map(|c| c.states.len().pow(2)).sum::<usize>());
    row.extend_from_slice(&w_mat.data);
    row.extend_from_slice(&wt.data);
    for cl in clusters {
        let m = cl.states.len();
        for i in 0..m {
            for j in 0..m {
                let mut z = full[(cl.at + i, cl.at + j)];
                if i == j {
                    z -= C64::real(cl.centre);
                }
                row.push(z);
            }
        }
    }
    row.extend_from_slice(&hat.data);
    #[cfg(test)]
    perturb_row(&mut row, s);
    Ok((row, work))
}

/// The Chebyshev coefficients of rows sampled at the Lobatto points t_i = cos(πi/N), i = 0…N: f = Σ_k c_k T_k (the
/// first and last halved in). `rows[i]` the samples, each `width` long; the result `[N + 1][width]`.
pub(super) fn chebyshev(rows: &[Vec<C64>], degree: usize) -> Vec<C64> {
    let width = rows[0].len();
    let n = degree;
    let mut out = vec![C64::ZERO; (n + 1) * width];
    for k in 0..=n {
        for (i, r) in rows.iter().enumerate() {
            let mut c = (std::f64::consts::PI * (k * i) as f64 / n as f64).cos() * 2.0 / n as f64;
            if i == 0 || i == n {
                c *= 0.5;
            }
            if k == 0 || k == n {
                c *= 0.5;
            }
            for (o, z) in out[k * width..(k + 1) * width].iter_mut().zip(r) {
                *o += z.scale(c);
            }
        }
    }
    out
}

/// The Lobatto points of [a, b] for degree N, i = 0…N (t_i = cos(πi/N): from b down to a).
pub(super) fn lobatto(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..=n).map(|i| 0.5 * (a + b) + 0.5 * (b - a) * (std::f64::consts::PI * i as f64 / n as f64).cos()).collect()
}

/// The chop's least tolerance: Chebfun's default, the machine epsilon 2⁻⁵².
const CHOP_TOL: f64 = f64::EPSILON;

/// The largest degree a piece is sampled at; no plateau by then and the block is not tabled.
const MAX_DEGREE: usize = 4096;

/// Chebfun's `standardChop` (Aurentz & Trefethen, "Chopping a Chebyshev series", ACM TOMS 43(4) 33, 2017, §4; the
/// Chebfun code `standardChop.m`), as published: `coeffs` the moduli of a series' coefficients from degree 0, `tol` the
/// target relative accuracy. Returns the number of coefficients to keep, `coeffs.len()` where no plateau is found (not
/// happy). The paper's parameters as derived there: 17 coefficients at least; a plateau from j to j2 = round(1.25·j + 5)
/// with envelope(j2)/envelope(j) > r = 3·(1 − log e(j)/log tol); the cutoff where log10 of the envelope plus the line
/// from 0 to −⅓·log10 tol is least, the envelope floored at tol^{7/6}.
pub(super) fn standard_chop(coeffs: &[f64], tol: f64) -> usize {
    let n = coeffs.len();
    if tol >= 1.0 {
        return 1;
    }
    if n < 17 {
        return n;
    }
    // Step 1: the monotone envelope, normalized to begin with 1.
    let mut m = vec![coeffs[n - 1]; n];
    for j in (0..n - 1).rev() {
        m[j] = coeffs[j].max(m[j + 1]);
    }
    if m[0] == 0.0 {
        return 1;
    }
    let mut envelope: Vec<f64> = m.iter().map(|x| x / m[0]).collect();
    // Step 2: the first point j − 1 followed by a plateau (1-based as the paper).
    let mut plateau_point = 0;
    let mut j2 = 0;
    for j in 2..=n {
        j2 = (1.25 * j as f64 + 5.0).round() as usize;
        if j2 > n {
            return n;
        }
        let (e1, e2) = (envelope[j - 1], envelope[j2 - 1]);
        let r = 3.0 * (1.0 - e1.ln() / tol.ln());
        if e1 == 0.0 || e2 / e1 > r {
            plateau_point = j - 1;
            break;
        }
    }
    // Step 3: the cutoff where the envelope plus a line biased to the left is least.
    if envelope[plateau_point - 1] == 0.0 {
        return plateau_point;
    }
    let floor = tol.powf(7.0 / 6.0);
    let j3 = envelope.iter().filter(|&&e| e >= floor).count();
    if j3 < j2 {
        j2 = j3 + 1;
        envelope[j2 - 1] = floor;
    }
    let mut least = (f64::INFINITY, 1usize);
    for k in 0..j2 {
        let line = if j2 > 1 { k as f64 / (j2 - 1) as f64 } else { 0.0 } * (-1.0 / 3.0) * tol.log10();
        let c = envelope[k].log10() + line;
        if c < least.0 {
            least = (c, k + 1);
        }
    }
    (least.1 - 1).max(1)
}

/// Per quantity (`ranges`) its coefficients' moduli from degree 0: at each degree the largest modulus of its entries.
fn moduli_by_degree(coefficients: &[C64], width: usize, degree: usize, range: (usize, usize)) -> Vec<f64> {
    (0..=degree).map(|k| coefficients[k * width + range.0..k * width + range.1].iter().map(|z| z.abs()).fold(0.0, larger)).collect()
}

/// Per quantity the samples' relative accuracy, measured (round 16, item 1; round 17): each sample made again with the
/// matrix it decomposes, G₀ − c, shaken normwise by u·max|G₀ − c| (the eigensolver's backward error), the largest
/// change over the quantity's largest modulus, at least `CHOP_TOL`. A sample's error is the eigensolver's u·‖G₀ − c‖
/// through the clusters' projectors, whose condition is ‖G₀ − c‖ over the clusters' gap (PGC 3D's Q block: about
/// 3·10⁷/416, its W 3·10⁵ u), not the d·u of the products a sample is made of. Work: the samples again, counted.
fn accuracy(plan: &FoldPlan, x: usize, clusters: &[TableCluster], points: &[f64], rows: &[Vec<C64>], rg: &[(usize, usize)], work: &mut Work) -> Result<Vec<f64>, String> {
    let mut scale = vec![0.0_f64; rg.len()];
    let mut change = vec![0.0_f64; rg.len()];
    for (&s, row) in points.iter().zip(rows) {
        let (shaken, w) = sample(plan, x, clusters, s, UNIT_ROUNDOFF)?;
        *work += w;
        for (q, &(lo, hi)) in rg.iter().enumerate() {
            for k in lo..hi {
                scale[q] = scale[q].max(row[k].abs());
                change[q] = change[q].max((shaken[k] - row[k]).abs());
            }
        }
    }
    Ok(scale.iter().zip(&change).map(|(&s, &c)| if s > 0.0 { (c / s).max(CHOP_TOL) } else { CHOP_TOL }).collect())
}

/// One piece on [a, b] (§7.5): sampled at the Lobatto points of degree N = 16, 32, 64, … until every quantity's
/// coefficients chop (`standard_chop` at the quantity's measured accuracy, `accuracy`: the plateau found in their own
/// envelope, its height theirs); the series kept to the largest cutoff over the quantities. What the samples' errors
/// leave in it the residuals book (`residuals`). Err where a sample fails or no plateau shows by `MAX_DEGREE`.
#[allow(clippy::too_many_arguments)]
fn piece(plan: &FoldPlan, x: usize, clusters: &[TableCluster], sums: &[usize], centres: &[f64], a: f64, b: f64, work: &mut Work) -> Result<TablePiece, String> {
    let d = plan.blocks[x].states.len();
    let rg = ranges(d, clusters);
    let mut n = 16usize;
    let mut tol: Vec<f64> = Vec::new();
    let (coefficients, points, keep) = loop {
        let points = lobatto(a, b, n);
        let mut rows = Vec::with_capacity(n + 1);
        for &s in &points {
            let (row, w) = sample(plan, x, clusters, s, 0.0)?;
            *work += w;
            rows.push(row);
        }
        if tol.is_empty() {
            tol = accuracy(plan, x, clusters, &points, &rows, &rg, work)?;
        }
        let width = rows[0].len();
        let coefficients = chebyshev(&rows, n);
        *work += Work(COMPLEX * ((n + 1) * (n + 1) * width) as f64);
        let cuts: Vec<usize> = rg.iter().zip(&tol).map(|(&q, &t)| standard_chop(&moduli_by_degree(&coefficients, width, n, q), t)).collect();
        if cuts.iter().all(|&c| c < n + 1) {
            break (coefficients, points, cuts.into_iter().max().unwrap_or(1));
        }
        if n >= MAX_DEGREE {
            return Err(format!("no plateau in the Chebyshev coefficients by degree {MAX_DEGREE}"));
        }
        n *= 2;
    };
    let width = coefficients.len() / (n + 1);
    // The plateau's height: the largest coefficient chopped off over its quantity's largest.
    let tail = rg
        .iter()
        .map(|&q| {
            let c = moduli_by_degree(&coefficients, width, n, q);
            let top = c.iter().copied().fold(0.0, larger);
            let dropped = c[keep..].iter().copied().fold(0.0, larger);
            if top > 0.0 { dropped / top } else { 0.0 }
        })
        .fold(0.0, larger);
    let degree = keep - 1;
    let coefficients = coefficients[..(degree + 1) * width].to_vec();
    // The resolvents' norms at the piece's samples.
    let mut norms = vec![Vec::with_capacity(n + 1); sums.len()];
    for &s in &points {
        let (rn, w) = resolvent_norms(plan, x, sums, s);
        *work += w;
        for (z, r) in norms.iter_mut().zip(rn) {
            z.push(r);
        }
    }
    let mut p = TablePiece { a, b, degree, coefficients, samples: points, norms, tail, residual: [0.0; 2], shifted: Vec::new() };
    (p.residual, p.shifted) = residuals(plan, x, clusters, centres, &p, work);
    Ok(p)
}

// The tests' perturbations of a sample (the thread's): [G normwise, the row elementwise] relative, and a seed.
#[cfg(test)]
thread_local! {
    pub(super) static PERTURB: std::cell::Cell<(f64, f64, u64)> = const { std::cell::Cell::new((0.0, 0.0, 0)) };
}

/// The seed of the accuracy's shake (any fixed number: the table the same at every making).
const SHAKE_SEED: u64 = 0x5EED_0F_5A_4D_1E;

/// A number in [−1, 1] from the seed, the sample's s and an index (splitmix64).
fn jitter(seed: u64, s: f64, k: u64) -> f64 {
    let mut z = seed ^ s.to_bits().rotate_left(17) ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// Each element of the row times (1 + δ·(ξ + iη)).
#[cfg(test)]
fn perturb_row(row: &mut [C64], s: f64) {
    let (_, dr, seed) = PERTURB.with(|p| p.get());
    if dr == 0.0 {
        return;
    }
    for (k, z) in row.iter_mut().enumerate() {
        let k = k as u64 + (1 << 40);
        *z += *z * C64::new(jitter(seed, s, 2 * k), jitter(seed, s, 2 * k + 1)).scale(dr);
    }
}

/// √(‖M‖₁‖M‖∞) of a d × d row-major slice.
fn bound_of(m: &[C64], d: usize) -> f64 {
    norm_bound(m, d)
}

/// The piece's decomposition residual on the whole piece (§7.5), from its series: with W(s), W̃(s) and the clusters'
/// blocks B(s) (block-diagonal, the centres on the diagonal) the polynomials the node evaluates, W̃W − 1 and
/// W̃G₀W − B are polynomials in t of degree 2N + 1 at most; their Chebyshev coefficients by T_jT_k = (T_{j+k} + T_{|j−k|})/2,
/// and sup_t ‖P(t)‖ ≤ Σ_m ‖P_m‖ (|T_m| ≤ 1). Each adds the node's own evaluation of the sums, (N + 1)·u times the
/// products of the series' norms summed. Returns [sup ‖W̃W − 1‖, sup ‖T̂ − W̃SW‖] (the slope's table against the
/// product of the two others') and per centre c (round 18) sup ‖W̃(G₀ − c)W − (B − c)‖, made with G₀ − c and B − c
/// themselves (their rounding at the shifted sizes). Work: (N + 1)²·d³ a product, counted.
fn residuals(plan: &FoldPlan, x: usize, clusters: &[TableCluster], centres: &[f64], p: &TablePiece, work: &mut Work) -> ([f64; 2], Vec<f64>) {
    let blk = &plan.blocks[x];
    let d = blk.states.len();
    let d2 = d * d;
    let n = p.degree;
    let width = p.coefficients.len() / (n + 1);
    let series = |off: usize| -> Vec<Mat> { (0..=n).map(|k| Mat { rows: d, cols: d, data: p.coefficients[k * width + off..k * width + off + d2].to_vec() }).collect() };
    let (w, wt) = (series(0), series(d2));
    let hat = series(2 * d2 + clusters.iter().map(|c| c.states.len().pow(2)).sum::<usize>());
    // B − c per order: the clusters' blocks laid on the block, c_c − c on order 0's diagonal (below, per centre).
    let mut b: Vec<Mat> = (0..=n).map(|_| zeros(d, d)).collect();
    for (k, bk) in b.iter_mut().enumerate() {
        let mut off = 2 * d2;
        for cl in clusters {
            let m = cl.states.len();
            for i in 0..m {
                for j in 0..m {
                    bk[(cl.at + i, cl.at + j)] = p.coefficients[k * width + off + i * m + j];
                }
            }
            off += m * m;
        }
    }
    // G₀ − c = B_X − c + s·S_X with s = mid + half·t: order 0 B_X − c + mid·S, order 1 half·S.
    let (mid, half) = (0.5 * (p.a + p.b), 0.5 * (p.b - p.a));
    let product = |a: &[Mat], c: &[Mat], work: &mut Work| -> Vec<Mat> {
        let mut out: Vec<Mat> = (0..a.len() + c.len() - 1).map(|_| zeros(d, d)).collect();
        for (j, aj) in a.iter().enumerate() {
            for (k, ck) in c.iter().enumerate() {
                let (m, w) = Mat::mul(aj, ck);
                *work += w;
                let half = C64::real(0.5);
                out[j + k].add_scaled(half, &m);
                out[j.abs_diff(k)].add_scaled(half, &m);
            }
        }
        out
    };
    let mut nn = product(&wt, &w, work);
    for i in 0..d {
        nn[0][(i, i)] -= C64::ONE;
    }
    // T̂ − W̃SW, S constant in s.
    let smat = [Mat { rows: d, cols: d, data: blk.s.clone() }];
    let sw_series = product(&smat, &w, work);
    let mut tt = product(&wt, &sw_series, work);
    for (k, hk) in hat.iter().enumerate() {
        tt[k].add_scaled(C64::real(-1.0), hk);
    }
    let sum = |s: &[Mat]| s.iter().map(|m| bound_of(&m.data, d)).sum::<f64>();
    let (sw, swt, ss, sh) = (sum(&w), sum(&wt), sum(&smat), sum(&hat));
    let rounding = (n + 1) as f64 * UNIT_ROUNDOFF;
    // Per centre: W̃(G₀ − c)W − (B − c), G₀ − c and B − c made at their own (shifted) sizes.
    let shifted = centres
        .iter()
        .map(|&c| {
            let g = [from_fn(d, d, |i, j| blk.b[i * d + j] + blk.s[i * d + j] * mid - if i == j { C64::real(c) } else { C64::ZERO }), from_fn(d, d, |i, j| blk.s[i * d + j] * half)];
            let mut bc = b.clone();
            for cl in clusters {
                for i in 0..cl.states.len() {
                    bc[0][(cl.at + i, cl.at + i)] += C64::real(cl.centre - c);
                }
            }
            let gw = product(&g, &w, work);
            let mut mm = product(&wt, &gw, work);
            for (k, bk) in bc.iter().enumerate() {
                mm[k].add_scaled(C64::real(-1.0), bk);
            }
            sum(&mm) + rounding * (3.0 * swt * sum(&g) * sw + sum(&bc))
        })
        .collect();
    ([sum(&nn) + rounding * 2.0 * sw * swt, sum(&tt) + rounding * (2.0 * swt * ss * sw + sh)], shifted)
}

impl SpectralTables {
    /// Every folded block's table (§7.5), made once per model. Precondition: `plan` the model's (B12 or B13), `atom`
    /// the solve's. Guarantee: a block tabled has its series chopped at their plateaus on [0, 1], their residuals bounded; a block
    /// not tabled says why. Work: the samples' decompositions and products, counted.
    pub fn of(plan: &FoldPlan, atom: &Atom) -> (SpectralTables, Work) {
        let mut work = Work::default();
        let mut out = SpectralTables { blocks: Vec::with_capacity(plan.blocks.len()), why: Vec::new() };
        for (x, blk) in plan.blocks.iter().enumerate() {
            match BlockTable::of(plan, atom, x, &mut work) {
                Ok(t) => out.blocks.push(Some(t)),
                Err(e) => {
                    out.blocks.push(None);
                    out.why.push((x, e));
                }
            }
            let _ = blk;
        }
        (out, work)
    }
}

impl BlockTable {
    fn of(plan: &FoldPlan, atom: &Atom, x: usize, work: &mut Work) -> Result<BlockTable, String> {
        let blk = &plan.blocks[x];
        let d = blk.states.len();
        let sums: Vec<usize> = (0..plan.amplitudes.len()).filter(|&z| plan.amplitudes[z].block as usize == x).collect();
        if sums.is_empty() {
            return Err("no amplitude sum folds through it".into());
        }
        // The clusters: the atom's hyperfine levels (manifold, F) of the block's states.
        let mut keys: Vec<(String, u8)> = Vec::new();
        let mut members: Vec<Vec<usize>> = Vec::new();
        for (i, &st) in blk.states.iter().enumerate() {
            let l = &atom.states[st];
            let key = (format!("{:?}", l.manifold), l.f);
            match keys.iter().position(|k| *k == key) {
                Some(c) => members[c].push(i),
                None => {
                    keys.push(key);
                    members.push(vec![i]);
                }
            }
        }
        let half = generator(plan, x, 0.5);
        let mut at = 0;
        let clusters: Vec<TableCluster> = members
            .into_iter()
            .map(|states| {
                let centre = states.iter().map(|&i| half[(i, i)].re).sum::<f64>() / states.len() as f64;
                let c = TableCluster { at, centre, states };
                at += c.states.len();
                c
            })
            .collect();
        let squares = clusters.iter().map(|c| c.states.len().pow(2)).sum();
        // The drifts: max_a √(‖e_a − S‖₁‖e_a − S‖∞).
        let drift: Vec<f64> = sums
            .iter()
            .map(|&zi| {
                plan.amplitudes[zi]
                    .energies
                    .iter()
                    .map(|e| {
                        let m: Vec<C64> = (0..d * d).map(|k| if k / d == k % d { C64::real(e[1]) - blk.s[k] } else { -blk.s[k] }).collect();
                        norm_bound(&m, d)
                    })
                    .fold(0.0, larger)
            })
            .collect();
        // Each sum's centre: its columns' energies at s = ½, their mean.
        let centres: Vec<f64> = sums.iter().map(|&zi| {
            let e = &plan.amplitudes[zi].energies;
            e.iter().map(|e| e[0] + 0.5 * e[1]).sum::<f64>() / e.len().max(1) as f64
        }).collect();
        // One piece, [0, 1].
        let pieces = vec![piece(plan, x, &clusters, &sums, &centres, 0.0, 1.0, work)?];
        Ok(BlockTable { d, clusters, squares, pieces, sums, drift, centres })
    }

    /// The block's spectrum at s off its table (§7.5, impl-n `BlockTable::fill`). Err where a cluster block's
    /// decomposition fails. Work: counted.
    pub(crate) fn read(&self, s: f64, scratch: &mut ReadScratch) -> Result<(Read, Work), String> {
        let d = self.d;
        let d2 = d * d;
        let mut work = Work::default();
        let p = self.pieces.iter().find(|p| s >= p.a && s <= p.b).or_else(|| self.pieces.last()).expect("a piece");
        let n = p.degree;
        let width = 3 * d2 + self.squares;
        let t = if p.b > p.a { (2.0 * s - p.a - p.b) / (p.b - p.a) } else { 0.0 };
        // T_k(t) by the three-term recurrence; the sums each coefficient row once.
        let mut sums = vec![C64::ZERO; width];
        let (mut t0, mut t1) = (1.0, t);
        for k in 0..=n {
            let tk = if k == 0 { t0 } else if k == 1 { t1 } else {
                let t2 = 2.0 * t * t1 - t0;
                t0 = t1;
                t1 = t2;
                t2
            };
            for (o, z) in sums.iter_mut().zip(&p.coefficients[k * width..(k + 1) * width]) {
                *o += z.scale(tk);
            }
        }
        work += Work(2.0 * ((n + 1) * width) as f64);
        let w_mat = Mat { rows: d, cols: d, data: sums[..d2].to_vec() };
        let wt = Mat { rows: d, cols: d, data: sums[d2..2 * d2].to_vec() };
        let hat = &sums[2 * d2 + self.squares..];
        let mut values = vec![C64::ZERO; d];
        // Λ_c − c_c as decomposed (before the centre is added back): the clusters' own residual about their centres.
        let mut raw = vec![C64::ZERO; d];
        let mut right = zeros(d, d);
        let mut left = zeros(d, d);
        let mut u_all = zeros(d, d);
        let mut ui_all = zeros(d, d);
        let mut off = 2 * d2;
        for cl in &self.clusters {
            let m = cl.states.len();
            let b = Mat { rows: m, cols: m, data: sums[off..off + m * m].to_vec() };
            off += m * m;
            // The cluster block's spectrum per connected component of its graph (as `Spectrum::of_no_kappa`), each by
            // `eig_in` on the caller's scratch (core's, bit for bit `eig_no_kappa`'s, no allocation).
            let local: Vec<usize> = (0..m).collect();
            let parts = super::plan::components(&local, &|i, j| i != j && b[(i, j)] != C64::ZERO);
            work += Work((m * m) as f64);
            for part in &parts {
                let k = part.len();
                scratch.block.rows = k;
                scratch.block.cols = k;
                scratch.block.data.clear();
                scratch.block.data.extend(part.iter().flat_map(|&i| part.iter().map(move |&j| (i, j))).map(|(i, j)| b[(i, j)]));
                let w = motion_core::eig_in(&scratch.block, motion_core::EigOptions { kappa: false, centre: false }, &mut scratch.eig, &mut scratch.out).map_err(|e| format!("a cluster block's spectrum ({e:?})"))?;
                work += w;
                for (kk, &sk) in part.iter().enumerate() {
                    values[cl.at + sk] = scratch.out.values[kk] + C64::real(cl.centre);
                    raw[cl.at + sk] = scratch.out.values[kk];
                    for (ii, &si) in part.iter().enumerate() {
                        u_all[(cl.at + si, cl.at + sk)] = scratch.out.right[(ii, kk)];
                        ui_all[(cl.at + sk, cl.at + si)] = scratch.out.left[(kk, ii)];
                    }
                }
            }
        }
        // V = W diag(U_c), V⁻¹ = diag(U_c⁻¹) W̃: per cluster its columns (rows).
        for cl in &self.clusters {
            let m = cl.states.len();
            for i in 0..d {
                for j in 0..m {
                    let mut acc = C64::ZERO;
                    let mut accl = C64::ZERO;
                    for q in 0..m {
                        acc += w_mat[(i, cl.at + q)] * u_all[(cl.at + q, cl.at + j)];
                        accl += ui_all[(cl.at + j, cl.at + q)] * wt[(cl.at + q, i)];
                    }
                    right[(i, cl.at + j)] = acc;
                    left[(cl.at + j, i)] = accl;
                }
            }
        }
        work += Work(COMPLEX * (2 * d * self.squares) as f64);
        // T̂_s = diag(U_c⁻¹) T̂ diag(U_c).
        let mut tmp = vec![C64::ZERO; d2];
        for r in 0..d {
            for cl in &self.clusters {
                let m = cl.states.len();
                for j in 0..m {
                    let mut acc = C64::ZERO;
                    for q in 0..m {
                        acc += hat[r * d + cl.at + q] * u_all[(cl.at + q, cl.at + j)];
                    }
                    tmp[r * d + cl.at + j] = acc;
                }
            }
        }
        let mut s_hat = vec![C64::ZERO; d2];
        for cl in &self.clusters {
            let m = cl.states.len();
            for i in 0..m {
                for c in 0..d {
                    let mut acc = C64::ZERO;
                    for q in 0..m {
                        acc += ui_all[(cl.at + i, cl.at + q)] * tmp[(cl.at + q) * d + c];
                    }
                    s_hat[(cl.at + i) * d + c] = acc;
                }
            }
        }
        work += Work(COMPLEX * (2 * d * self.squares) as f64);
        // r(s) per amplitude sum.
        let norms: Vec<f64> = (0..self.sums.len())
            .map(|z| {
                p.samples
                    .iter()
                    .zip(&p.norms[z])
                    .map(|(&si, &rn)| {
                        let q = (s - si).abs() * rn * self.drift[z];
                        if q < 1.0 { rn / (1.0 - q) } else { f64::INFINITY }
                    })
                    .fold(f64::INFINITY, smaller)
            })
            .collect();
        work += Work((DIVISION + 3.0) * (self.sums.len() * p.samples.len()) as f64);
        // The residual through U (round 18, spec §7.5): V = W·U, V⁻¹ = U⁻¹·W̃, so N − 1 = U⁻¹(W̃W − 1)U + (U⁻¹U − 1) and,
        // about any c, V⁻¹(G₀ − c)V − (Λ − c) = U⁻¹(W̃(G₀ − c)W − (B − c))U + [U_c⁻¹(B_c − c_c)U_c − (Λ_c − c_c)]
        // + (c_c − c)(U_c⁻¹U_c − 1) per cluster; U block-diagonal, its norms the largest block's.
        let (mut nu, mut nui, mut own, mut unit) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for cl in &self.clusters {
            let m = cl.states.len();
            let u: Vec<C64> = (0..m * m).map(|k| u_all[(cl.at + k / m, cl.at + k % m)]).collect();
            let ui: Vec<C64> = (0..m * m).map(|k| ui_all[(cl.at + k / m, cl.at + k % m)]).collect();
            nu = nu.max(norm_bound(&u, m));
            nui = nui.max(norm_bound(&ui, m));
            // U_c⁻¹(B_c − c_c)U_c − (Λ_c − c_c) of the cluster block, about its centre.
            let off = 2 * d2 + self.clusters.iter().take_while(|c| c.at < cl.at).map(|c| c.states.len().pow(2)).sum::<usize>();
            let mut bu = vec![C64::ZERO; m * m];
            for i in 0..m {
                for j in 0..m {
                    for q in 0..m {
                        bu[i * m + j] += sums[off + i * m + q] * u[q * m + j];
                    }
                }
            }
            let mut r = vec![C64::ZERO; m * m];
            let mut e = vec![C64::ZERO; m * m];
            for i in 0..m {
                for j in 0..m {
                    for q in 0..m {
                        r[i * m + j] += ui[i * m + q] * bu[q * m + j];
                        e[i * m + j] += ui[i * m + q] * u[q * m + j];
                    }
                    if i == j {
                        r[i * m + j] -= raw[cl.at + i];
                        e[i * m + j] -= C64::ONE;
                    }
                }
            }
            own = own.max(norm_bound(&r, m));
            unit = unit.max(norm_bound(&e, m));
            work += Work(COMPLEX * (3 * m * m * m) as f64);
        }
        let kappa = nu * nui;
        let residual = [kappa * p.residual[0] + unit, kappa * p.residual[1]];
        let shifted = self
            .centres
            .iter()
            .zip(&p.shifted)
            .map(|(&c, &res)| kappa * res + own + self.clusters.iter().map(|cl| (cl.centre - c).abs()).fold(0.0, larger) * unit)
            .collect();
        work += Work(4.0 * (self.centres.len() * self.clusters.len()) as f64);
        Ok((Read { values, right, left, s_hat, norms, residual, shifted }, work))
    }
}
