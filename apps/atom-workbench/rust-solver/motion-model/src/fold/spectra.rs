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
//! - **Pieces**: per piece [a, b] the Chebyshev coefficients at the Lobatto points of W, W̃, every B_c − c_c and
//!   T̂ = W̃ S W. A piece holds where every quantity's last two coefficients are within its rounding floor, n·u times the
//!   moduli of the products that made it at the samples (impl-n `Sample::floors`). The degree doubles from 1 while the
//!   tail falls by half at a doubling; a piece that stalls is halved while its halves' tails fall by half of its own,
//!   else it is taken at its plateau, the samples' own rounding, its tail over the floors booked (impl-n
//!   fold_table.rs l.29–38). Where a piece cannot be halved in floating point the block is not tabled. (No starting
//!   degree 8 and no cluster distance ‖S‖/4: the clusters are the atom's levels.)
//! - **r(s)**: per piece, per sample s_i and amplitude sum z, Rn_i = max_{a∈z} √(‖R‖₁‖R‖∞), R = (z_a(s_i) − G₀(s_i))⁻¹;
//!   at a node r(s) = min_i Rn_i/(1 − |s − s_i|·Rn_i·drift_z), drift_z = max_a √(‖e_a − S‖₁‖e_a − S‖∞) (PLAN l.265:
//!   A(s) = A(s_i) + (s − s_i)(e_a − S), a Neumann series; no eigenvector condition number).
//! - **At a node** (impl-n `BlockTable::fill`): the sums at s, every cluster block decomposed exactly B_c = U_c Λ_c U_c⁻¹;
//!   V = W diag(U_c), V⁻¹ = diag(U_c⁻¹) W̃, λ = c_c + Λ_c, T̂_s = diag(U_c⁻¹) T̂ diag(U_c).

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
/// each sample, the largest tail over its floor.
#[derive(Clone, Debug, PartialEq)]
pub struct TablePiece {
    pub a: f64,
    pub b: f64,
    pub degree: usize,
    coefficients: Vec<C64>,
    pub samples: Vec<f64>,
    /// Per amplitude sum of the block (in `BlockTable::sums`' order), per sample, Rn_i.
    pub norms: Vec<Vec<f64>>,
    pub tail: f64,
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
}

/// Every folded block's table, None where it is not tabled (and why).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SpectralTables {
    pub blocks: Vec<Option<BlockTable>>,
    pub why: Vec<(usize, String)>,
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
}

/// √(‖M‖₁‖M‖∞) of a d × d row-major matrix.
fn norm_bound(m: &[C64], d: usize) -> f64 {
    let one = (0..d).map(|j| (0..d).map(|i| m[i * d + j].abs()).sum::<f64>()).fold(0.0, f64::max);
    let inf = (0..d).map(|i| m[i * d..(i + 1) * d].iter().map(|z| z.abs()).sum::<f64>()).fold(0.0, f64::max);
    (one * inf).sqrt()
}

/// |A|·|B| elementwise moduli, d × d.
fn moduli_product(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0; d * d];
    for i in 0..d {
        for k in 0..d {
            let x = a[i * d + k];
            if x != 0.0 {
                for j in 0..d {
                    out[i * d + j] += x * b[k * d + j];
                }
            }
        }
    }
    out
}

fn moduli(m: &Mat) -> Vec<f64> {
    m.data.iter().map(|z| z.abs()).collect()
}

/// One sample of a block at s: its row (the piece's width), each quantity's floor ([W, W̃, B_c…, T̂]), per amplitude sum
/// its Rn.
struct Sample {
    row: Vec<C64>,
    floors: Vec<f64>,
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
fn ranges(d: usize, clusters: &[TableCluster]) -> Vec<(usize, usize)> {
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

/// A block's sample at s (impl-n fold_table.rs `sample`, l.359–480). Err where the spectrum does not converge or the
/// eigenpairs do not match the clusters' states.
fn sample(plan: &FoldPlan, x: usize, clusters: &[TableCluster], s: f64) -> Result<(Sample, Work), String> {
    let blk = &plan.blocks[x];
    let d = blk.states.len();
    let d2 = d * d;
    let mut work = Work::default();
    let g = generator(plan, x, s);
    let (sp, w) = Spectrum::of_no_kappa(&g).map_err(|e| format!("s = {s}: no spectrum ({e:?})"))?;
    work += w;
    let (v, vi) = (&sp.eig.right, &sp.eig.left);
    // Each eigenpair to the cluster its projector's diagonal weighs most.
    let weight = |k: usize, c: &TableCluster| -> f64 { c.states.iter().map(|&i| (v[(i, k)] * vi[(k, i)]).re).sum() };
    let of: Vec<usize> = (0..d).map(|k| (0..clusters.len()).max_by(|&a, &b| weight(k, &clusters[a]).total_cmp(&weight(k, &clusters[b]))).unwrap()).collect();
    if clusters.iter().enumerate().any(|(c, cl)| of.iter().filter(|&&o| o == c).count() != cl.states.len()) {
        return Err(format!("s = {s}: the eigenpairs do not match the clusters' states (a level crosses another)"));
    }
    let (va, via) = (moduli(v), moduli(vi));
    let mut w_mat = zeros(d, d);
    let mut wt = zeros(d, d);
    let mut p_scale = 0.0_f64;
    for (c, cl) in clusters.iter().enumerate() {
        let mut p = zeros(d, d);
        for k in (0..d).filter(|&k| of[k] == c) {
            for i in 0..d {
                let vik = v[(i, k)];
                for j in 0..d {
                    p[(i, j)] += vik * vi[(k, j)];
                    p_scale = p_scale.max(va[i * d + k] * via[k * d + j]);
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
    let (wa, wta) = (moduli(&w_mat), moduli(&wt));
    let full_scale = moduli_product(&wta, &moduli_product(&moduli(&g), &wa, d), d);
    let hat_scale = moduli_product(&wta, &moduli_product(&moduli(&smat), &wa, d), d);
    let floor = |x: f64| d as f64 * UNIT_ROUNDOFF * x;
    let mut floors = vec![floor(p_scale), floor(p_scale)];
    let mut row = Vec::with_capacity(3 * d2 + clusters.iter().map(|c| c.states.len().pow(2)).sum::<usize>());
    row.extend_from_slice(&w_mat.data);
    row.extend_from_slice(&wt.data);
    for cl in clusters {
        let m = cl.states.len();
        let mut top = 0.0_f64;
        for i in 0..m {
            for j in 0..m {
                let (r, c) = (cl.at + i, cl.at + j);
                let mut z = full[(r, c)];
                if i == j {
                    z -= C64::real(cl.centre);
                }
                row.push(z);
                top = top.max(full_scale[r * d + c]);
            }
        }
        floors.push(floor(top));
    }
    row.extend_from_slice(&hat.data);
    floors.push(floor(hat_scale.iter().copied().fold(0.0, f64::max)));
    Ok((Sample { row, floors }, work))
}

/// The Chebyshev coefficients of rows sampled at the Lobatto points t_i = cos(πi/N), i = 0…N: f = Σ_k c_k T_k (the
/// first and last halved in). `rows[i]` the samples, each `width` long; the result `[N + 1][width]`.
fn chebyshev(rows: &[Vec<C64>], degree: usize) -> Vec<C64> {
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
fn lobatto(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..=n).map(|i| 0.5 * (a + b) + 0.5 * (b - a) * (std::f64::consts::PI * i as f64 / n as f64).cos()).collect()
}

/// The largest over the quantities of its last two coefficients' modulus over its floor.
fn tail(coef: &[C64], width: usize, degree: usize, ranges: &[(usize, usize)], floors: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for (q, &(a, b)) in ranges.iter().enumerate() {
        let mut top = 0.0_f64;
        for k in degree.saturating_sub(1)..=degree {
            for z in &coef[k * width + a..k * width + b] {
                top = top.max(z.abs());
            }
        }
        let f = floors[q];
        worst = worst.max(if f > 0.0 { top / f } else if top > 0.0 { f64::INFINITY } else { 0.0 });
    }
    worst
}

/// One piece on [a, b] (§7.5): the degree doubled from 1 while the tail falls by half at a doubling (impl-n
/// fold_table.rs l.29–38); the piece at its best degree, whether it holds (its tail within the floors). Err where a
/// sample fails.
fn piece(plan: &FoldPlan, x: usize, clusters: &[TableCluster], sums: &[usize], a: f64, b: f64, work: &mut Work) -> Result<(TablePiece, bool), String> {
    let d = plan.blocks[x].states.len();
    let rg = ranges(d, clusters);
    let mut best: Option<(f64, usize, Vec<C64>, Vec<f64>)> = None;
    let mut n = 1usize;
    let (t, degree, coefficients, points) = loop {
        let points = lobatto(a, b, n);
        let mut rows = Vec::with_capacity(n + 1);
        let mut floors = vec![0.0_f64; rg.len()];
        for &s in &points {
            let (smp, w) = sample(plan, x, clusters, s)?;
            *work += w;
            for (f, g) in floors.iter_mut().zip(&smp.floors) {
                *f = f.max(*g);
            }
            rows.push(smp.row);
        }
        let width = rows[0].len();
        let coefficients = chebyshev(&rows, n);
        *work += Work(COMPLEX * ((n + 1) * (n + 1) * width) as f64);
        let t = tail(&coefficients, width, n, &rg, &floors);
        if t <= 1.0 {
            break (t, n, coefficients, points);
        }
        match &best {
            Some((tb, ..)) if !(t < 0.5 * tb) => {
                let (tb, nb, cb, pb) = best.take().expect("the best degree");
                break (tb, nb, cb, pb);
            }
            _ => best = Some((t, n, coefficients, points)),
        }
        n *= 2;
    };
    // The resolvents' norms at the piece's samples.
    let mut norms = vec![Vec::with_capacity(degree + 1); sums.len()];
    for &s in &points {
        let (rn, w) = resolvent_norms(plan, x, sums, s);
        *work += w;
        for (z, r) in norms.iter_mut().zip(rn) {
            z.push(r);
        }
    }
    Ok((TablePiece { a, b, degree, coefficients, samples: points, norms, tail: t }, t <= 1.0))
}

/// The pieces of [a, b] (§7.5): a piece that holds is taken; one whose tail stalls is halved while the halves' tails
/// fall by half of its own, else it is taken at its plateau (the samples' own rounding reached: its tail over the
/// floors booked, impl-n fold_table.rs l.34–37). Err where a piece cannot be halved in floating point.
fn pieces_of(plan: &FoldPlan, x: usize, clusters: &[TableCluster], sums: &[usize], a: f64, b: f64, work: &mut Work, out: &mut Vec<TablePiece>) -> Result<(), String> {
    let (p, held) = piece(plan, x, clusters, sums, a, b, work)?;
    if held {
        out.push(p);
        return Ok(());
    }
    let mid = 0.5 * (a + b);
    if !(mid > a && mid < b) {
        return Err(format!("the piece [{a}, {b}] cannot be halved"));
    }
    let (l, _) = piece(plan, x, clusters, sums, a, mid, work)?;
    let (r, _) = piece(plan, x, clusters, sums, mid, b, work)?;
    if !(l.tail.max(r.tail) < 0.5 * p.tail) {
        out.push(p);
        return Ok(());
    }
    pieces_of(plan, x, clusters, sums, a, mid, work, out)?;
    pieces_of(plan, x, clusters, sums, mid, b, work, out)
}

impl SpectralTables {
    /// Every folded block's table (§7.5), made once per model. Precondition: `plan` the model's (B12 or B13), `atom`
    /// the solve's. Guarantee: a block tabled holds its pieces' tails within their rounding floors on [0, 1]; a block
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
                    .fold(0.0, f64::max)
            })
            .collect();
        // The pieces: [0, 1] first, halved where a piece's tail stops falling.
        let mut pieces = Vec::new();
        pieces_of(plan, x, &clusters, &sums, 0.0, 1.0, work, &mut pieces)?;
        pieces.sort_by(|p, q| p.a.total_cmp(&q.a));
        Ok(BlockTable { d, clusters, squares, pieces, sums, drift })
    }

    /// The block's spectrum at s off its table (§7.5, impl-n `BlockTable::fill`). Err where a cluster block's
    /// decomposition fails. Work: counted.
    pub(crate) fn read(&self, s: f64) -> Result<(Read, Work), String> {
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
        let mut right = zeros(d, d);
        let mut left = zeros(d, d);
        let mut u_all = zeros(d, d);
        let mut ui_all = zeros(d, d);
        let mut off = 2 * d2;
        for cl in &self.clusters {
            let m = cl.states.len();
            let b = Mat { rows: m, cols: m, data: sums[off..off + m * m].to_vec() };
            off += m * m;
            let (sp, w) = Spectrum::of_no_kappa(&b).map_err(|e| format!("a cluster block's spectrum ({e:?})"))?;
            work += w;
            for i in 0..m {
                values[cl.at + i] = sp.eig.values[i] + C64::real(cl.centre);
                for j in 0..m {
                    u_all[(cl.at + i, cl.at + j)] = sp.eig.right[(i, j)];
                    ui_all[(cl.at + i, cl.at + j)] = sp.eig.left[(i, j)];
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
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        work += Work((DIVISION + 3.0) * (self.sums.len() * p.samples.len()) as f64);
        Ok((Read { values, right, left, s_hat, norms }, work))
    }
}
