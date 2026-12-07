//! A piece's samples, bounds and fill on the fold's plan (spec `13_node.md` §2.4 C2, `bounded`, `fill`; §2.5).
//!
//! - **The sample cache** (C2, `Samples`): per sample s (by its bit pattern) every used block's decomposition
//!   G₀(s) = V Λ V⁻¹ and Ŝ = V⁻¹ S V, per amplitude sum its Dmax, Kmax, ‖R‖₂ and the V⁻¹U_k, per leg sum the L_k V:
//!   one decomposition per s and block, read by `bounded` and `fill` alike.
//! - **`bounded(a, b, O, m)`**: the samples at the m second-kind points; r_p, ε_p, g_p, the measure; per table and term
//!   the entry bound [E, E′] (`bound.rs`) with the samples' rounding; the piece's worst.
//! - **`fill`**: per piece, per segment the samples' entries Σ_q (L_k′V)[i,q](V⁻¹U_k)[q,j]·d_q^{J+1},
//!   d_q = 1/(z₀_j − λ_q), their Chebyshev coefficients laid `[term][d][re | im][padded]`, term = (k′·r_z + k)·O + J.
//!
//! The ΔG bounds (§3.3) are the fold's residuals per block (`Residuals`), made once per run.

use motion_core::{larger, smaller};
use super::bound::{bernstein, floor, lebesgue, spacing};
use crate::fold::{FoldPlan, TableTarget};
use motion_core::{eig_no_kappa as eig, Chebyshev, Mat, Work, C64, COMPLEX, DIVISION};
use std::collections::HashMap;
use rayon::prelude::*;
use std::sync::Arc;

/// The bounds of what the s axis leaves out (spec §3.3), per folded block and per K state, over the reach.
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Residuals {
    /// Per block ‖ΔG‖_F's bound at s = 1 (the part varying with s scaled by the piece's top s; the rest whole):
    /// [the s-free part, the part proportional to s].
    pub delta_g: Vec<[f64; 2]>,
    /// Per block ‖∇ΔG‖'s bound (1/µm).
    pub gradient: Vec<f64>,
    /// Per K state (an index into P) |ΔE_a|'s bound: [s-free, ∝ s].
    pub delta_e: Vec<[f64; 2]>,
}

impl Residuals {
    fn of_block(&self, block: usize, s_hi: f64) -> f64 {
        let [a, b] = self.delta_g.get(block).copied().unwrap_or([0.0; 2]);
        a + b * s_hi
    }
    fn of_states(&self, states: &[u32], s_hi: f64) -> f64 {
        states.iter().map(|&a| self.delta_e.get(a as usize).map_or(0.0, |[x, y]| x + y * s_hi)).fold(0.0, larger)
    }
}

impl Residuals {
    /// The run's ΔG and ΔE bounds (spec §3.3) from the atoms the affine generator B + s·S leaves out: the other forms
    /// of one frequency (key zero; B holds them at rest, |x − x_rest| ≤ 1 + |x_rest|, ∇ by the factor's beams), and the
    /// tweezer's Doppler powers j ≥ 1 (δ_tw^j·s·T_j ≤ δ_max^j·s, ∇ δ_max^j·2g_tw). Per block the atoms' Frobenius norms
    /// on it, per K state their diagonal moduli, the coefficients' bounds from the kinematics. Work: per atom entry 4.
    pub(crate) fn of(plan: &FoldPlan, kinematics: &super::Kinematics) -> (Residuals, Work) {
        use crate::fold::AtomKind;
        let mut out = Residuals { delta_g: vec![[0.0; 2]; plan.blocks.len()], gradient: vec![0.0; plan.blocks.len()], delta_e: vec![[0.0; 2]; plan.k.len()] };
        // ΔG's atoms and norms, the one implementation the point fold reads too (`FoldPlan::residual_atoms`): every
        // outside atom of any key, every Doppler power j ≥ 1.
        let residual = plan.residual_atoms();
        let mut work = 0usize;
        for (i, &a) in residual.atoms.iter().enumerate() {
            let atom = &plan.atoms.atoms[a];
            let (size, grad, with_s) = match atom.kind {
                AtomKind::Outside { left, right } => {
                    let rest = plan.atoms.rest.get(atom.factor as usize).map_or(1.0, |x| x.abs());
                    (1.0 + rest, kinematics.product_gradient(&[left as usize, right as usize]), false)
                }
                AtomKind::Intensity { power } => {
                    let c = kinematics.coefficient(power as usize);
                    (c, c * kinematics.intensity_gradient(), true)
                }
                _ => continue,
            };
            for (x, norms) in residual.blocks.iter().enumerate() {
                out.delta_g[x][usize::from(with_s)] += size * norms[i];
                out.gradient[x] += grad * norms[i];
            }
            for (k, diag) in residual.diagonal.iter().enumerate() {
                out.delta_e[k][usize::from(with_s)] += size * diag[i];
            }
            work += atom.matrix.len();
        }
        (out, Work(4.0 * work as f64))
    }
}

/// One block's decomposition at a sample.
struct BlockSample {
    values: Vec<C64>,
    right: Mat,
    left: Mat,
    hat: Mat,
}

/// One sample s's numbers (C2).
pub(crate) struct Sample {
    /// Per amplitude sum: max 1/min|z₀ − λ| over its columns, Kmax, ‖R‖₂ (largest over its columns), max col norm of
    /// V⁻¹U_k over k.
    pub dmax: Vec<f64>,
    pub kmax: Vec<f64>,
    pub rn: Vec<f64>,
    pub amp: Vec<f64>,
    /// Per leg sum max row norm of L_k V over k; per block the identity leg's (V's row norms).
    pub leg: Vec<f64>,
    pub identity: Vec<f64>,
    /// Per block its eigenvalues; per amplitude sum and k V⁻¹U_k (d × cols); per leg sum and k L_k V (rows × d); per
    /// block V (the identity leg's L V).
    values: Vec<Vec<C64>>,
    vu: Vec<Vec<Mat>>,
    lv: Vec<Vec<Mat>>,
    v: Vec<Mat>,
}

/// The sample cache (C2): per s's bits its `Sample`; lives through one purchase.
/// Samples may be made ahead, in parallel (`prefetch`): each is a function of s alone, held aside with its work until
/// the purchase asks for it (`at`), which then takes it into the cache and its work into `work` in the order it asks --
/// the order the samples would have been made in, so the purchase's numbers and its work are the same as without.
/// Bounds made ahead (`Samples::ahead`, `bounded`) are held and handed over the same way. A sample's blocks are decomposed by
/// their clusters off the model's spectral tables (`SpectralTables::read`, the point fold's decomposition: V = W diag(U_c)
/// with the clusters' projector bases), as the prototype's samples are its own decomposition by clusters (impl-n
/// fold_tabled.rs `sample`, `Spectrum::decompose`): a general eigenbasis of the whole block is not unique within the
/// hyperfine levels' (near-)degenerate states, and the bounds read off it move with the rounding (AUDIT2 node §5.3).
/// A block without a table is decomposed whole.
pub(crate) struct Samples<'a> {
    pub plan: &'a FoldPlan,
    pub spectra: Option<&'a crate::fold::SpectralTables>,
    cache: HashMap<u64, Arc<Sample>>,
    /// Samples made ahead and not yet asked for, each with its work (or the reason it failed).
    pending: HashMap<u64, Result<(Arc<Sample>, Work), String>>,
    /// Bounds made ahead (`lay`'s exploration), by (a, b, O, m): taken by `bounded` once.
    pub(crate) ahead: HashMap<([u64; 2], usize, usize), (Bounded, Work)>,
    /// The work of every sample made (each counted once).
    pub work: Work,
}

fn mat(d: usize, cols: usize, data: &[C64]) -> Mat {
    Mat { rows: d, cols, data: data.to_vec() }
}

fn row_norm(m: &Mat, i: usize) -> f64 {
    (0..m.cols).map(|j| m.data[i * m.cols + j].norm_sqr()).sum::<f64>().sqrt()
}

fn col_norm(m: &Mat, j: usize) -> f64 {
    (0..m.rows).map(|i| m.data[i * m.cols + j].norm_sqr()).sum::<f64>().sqrt()
}

impl<'a> Samples<'a> {
    pub fn new(plan: &'a FoldPlan, spectra: Option<&'a crate::fold::SpectralTables>) -> Samples<'a> {
        Samples { plan, spectra, cache: HashMap::new(), pending: HashMap::new(), ahead: HashMap::new(), work: Work(0.0) }
    }

    /// The sample at s, made once (its work into `self.work` the first time it is asked for, made ahead or not).
    pub fn at(&mut self, s: f64) -> Result<Arc<Sample>, String> {
        if let Some(x) = self.cache.get(&s.to_bits()) {
            return Ok(x.clone());
        }
        let (sample, work) = match self.pending.remove(&s.to_bits()) {
            Some(made) => made?,
            None => make_sample(self.plan, self.spectra, s)?,
        };
        self.work += work;
        self.cache.insert(s.to_bits(), sample.clone());
        Ok(sample)
    }

    /// The samples at `points` not yet made, made now in parallel and held aside (`at` takes them in its order).
    pub fn prefetch(&mut self, points: &[f64]) {
        let mut missing: Vec<f64> = Vec::new();
        for &s in points {
            let b = s.to_bits();
            if !self.cache.contains_key(&b) && !self.pending.contains_key(&b) && !missing.iter().any(|m| m.to_bits() == b) {
                missing.push(s);
            }
        }
        let (plan, spectra) = (self.plan, self.spectra);
        let made: Vec<Result<(Arc<Sample>, Work), String>> = missing.par_iter().map(|&s| make_sample(plan, spectra, s)).collect();
        for (s, m) in missing.into_iter().zip(made) {
            self.pending.insert(s.to_bits(), m);
        }
    }

    /// The sample at s where made, in the cache or ahead (read only, for work made in parallel).
    pub fn peek(&self, s: f64) -> Result<Arc<Sample>, String> {
        let b = s.to_bits();
        if let Some(x) = self.cache.get(&b) {
            return Ok(x.clone());
        }
        match self.pending.get(&b) {
            Some(Ok((x, _))) => Ok(x.clone()),
            Some(Err(e)) => Err(e.clone()),
            None => Err("节点表：样本没有先做".to_string()),
        }
    }
}

/// The sample at s (C2), and its work: a function of s alone.
fn make_sample(plan: &FoldPlan, spectra: Option<&crate::fold::SpectralTables>, s: f64) -> Result<(Arc<Sample>, Work), String> {
    let mut work = Work(0.0);
    let mut blocks: Vec<Option<BlockSample>> = Vec::with_capacity(plan.blocks.len());
    let used: Vec<bool> = (0..plan.blocks.len()).map(|x| plan.amplitudes.iter().any(|z| z.block as usize == x)).collect();
    let mut read = crate::fold::spectra::ReadScratch::default();
    for (x, blk) in plan.blocks.iter().enumerate() {
        if !used[x] {
            blocks.push(None);
            continue;
        }
        if let Some(table) = spectra.and_then(|t| t.blocks.get(x)).and_then(|b| b.as_ref()) {
            let (r, w) = table.read(s, &mut read)?;
            work += w;
            let d = r.values.len();
            blocks.push(Some(BlockSample { values: r.values, right: r.right, left: r.left, hat: mat(d, d, &r.s_hat) }));
            continue;
        }
        let d = blk.states.len();
        let g = Mat { rows: d, cols: d, data: blk.b.iter().zip(&blk.s).map(|(b, sv)| *b + *sv * s).collect() };
        let (e, w) = eig(&g).map_err(|e| format!("节点表：折叠块的谱没有收敛（{e:?}）"))?;
        work += w;
        let (ws, w1) = Mat::mul(&e.left, &mat(d, d, &blk.s));
        let (hat, w2) = Mat::mul(&ws, &e.right);
        work += w1 + w2;
        blocks.push(Some(BlockSample { values: e.values, right: e.right, left: e.left, hat }));
    }
    let nz = plan.amplitudes.len();
    let (mut dmax, mut kmax, mut rn, mut amp, mut vu) = (vec![0.0; nz], vec![0.0; nz], vec![0.0; nz], vec![0.0; nz], Vec::with_capacity(nz));
    for (zi, z) in plan.amplitudes.iter().enumerate() {
        let bs = blocks[z.block as usize].as_ref().expect("a used block");
        let d = bs.values.len();
        for &[c0, c1] in &z.energies {
            let z0 = c0 + c1 * s;
            let w: Vec<f64> = bs.values.iter().map(|l| (C64::real(z0) - *l).abs()).collect();
            let nearest = w.iter().copied().fold(f64::INFINITY, smaller);
            dmax[zi] = f64::max(dmax[zi], 1.0 / nearest);
            let (mut diagonal, mut off) = (0.0f64, 0.0f64);
            for p in 0..d {
                for q in 0..d {
                    let x = bs.hat.data[p * d + q];
                    if p == q {
                        diagonal = diagonal.max((C64::real(c1) - x).abs() / w[p]);
                    } else {
                        off += x.norm_sqr() / (w[p] * w[p]);
                    }
                }
            }
            kmax[zi] = f64::max(kmax[zi], diagonal + off.sqrt());
            // ‖R‖₂ of R = V diag(1/(z₀ − λ)) V⁻¹: its largest singular value with γ_{4d}‖R‖_F² added, within ‖R‖_F.
            let mut r = Mat { rows: d, cols: d, data: vec![C64::ZERO; d * d] };
            for i in 0..d {
                for j in 0..d {
                    let mut acc = C64::ZERO;
                    for k in 0..d {
                        acc += bs.right.data[i * d + k] * bs.left.data[k * d + j] / (C64::real(z0) - bs.values[k]);
                    }
                    r.data[i * d + j] = acc;
                }
            }
            let frob = r.data.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
            let top = r.norm2().map(|x| x.0).unwrap_or(frob);
            let two = (top * top + motion_core::units::rounding(4 * d) * frob * frob).sqrt().min(frob);
            rn[zi] = f64::max(rn[zi], two);
            work += Work((3 * d * d * d + 2 * d * d) as f64 * COMPLEX + (d * d) as f64 * (DIVISION + 6.0));
        }
        let cols = z.columns.len();
        let mut per_k = Vec::with_capacity(z.basis.len());
        for u in &z.basis {
            let (m, w) = Mat::mul(&bs.left, &mat(d, cols, u));
            work += w;
            amp[zi] = f64::max(amp[zi], (0..cols).map(|j| col_norm(&m, j)).fold(0.0, larger));
            per_k.push(m);
        }
        vu.push(per_k);
    }
    let nw = plan.legs.len();
    let (mut leg, mut lv) = (vec![0.0; nw], Vec::with_capacity(nw));
    for (wi, l) in plan.legs.iter().enumerate() {
        let Some(bs) = blocks[l.block as usize].as_ref() else {
            lv.push(Vec::new());
            continue;
        };
        let d = bs.values.len();
        let rows = l.rows.len();
        let mut per_k = Vec::with_capacity(l.basis.len());
        for b in &l.basis {
            let (m, w) = Mat::mul(&mat(rows, d, b), &bs.right);
            work += w;
            leg[wi] = f64::max(leg[wi], (0..rows).map(|i| row_norm(&m, i)).fold(0.0, larger));
            per_k.push(m);
        }
        lv.push(per_k);
    }
    let identity = blocks.iter().map(|b| b.as_ref().map_or(0.0, |b| (0..b.right.rows).map(|i| row_norm(&b.right, i)).fold(0.0, larger))).collect();
    let v = blocks.iter().map(|b| b.as_ref().map_or_else(Mat::default, |b| b.right.clone())).collect();
    let values = blocks.into_iter().map(|b| b.map_or_else(Vec::new, |b| b.values)).collect();
    Ok((Arc::new(Sample { dmax, kmax, rn, amp, leg, identity, values, vu, lv, v }), work))
}

/// A piece with its bounds, before its fill (spec §2.4 `bounded`).
#[derive(Clone, Debug)]
pub(crate) struct Bounded {
    pub range: [f64; 2],
    pub m: usize,
    pub samples: Vec<f64>,
    /// [z·m + i]: per amplitude sum and sample ‖R_i‖₂.
    pub sample_norms: Vec<f64>,
    /// Per amplitude sum max_j |c₁_j| + ‖S_b‖₂.
    pub drift: Vec<f64>,
    pub ratio: f64,
    pub measure: f64,
    /// [ε_p, g_p], infinite where the resolvent is not bounded.
    pub moved: [f64; 2],
    pub worst: [f64; 2],
    /// [t·O + J] = [E, E′].
    pub bounds: Vec<[f64; 2]>,
}

/// What `bounded` reads of the run (crate-internal).
pub(crate) struct Run<'a> {
    pub plan: &'a FoldPlan,
    pub residuals: &'a Residuals,
    /// ‖S_b‖₂ per block.
    pub drift: Vec<f64>,
    pub reach_rho: f64,
}

/// ‖S‖₂ of every folded block. Work: the norms.
pub(crate) fn block_drifts(plan: &FoldPlan) -> Result<(Vec<f64>, Work), String> {
    let mut work = Work(0.0);
    let mut out = Vec::with_capacity(plan.blocks.len());
    for b in &plan.blocks {
        let d = b.states.len();
        let (n, w) = mat(d, d, &b.s).norm2().map_err(|e| format!("节点表：‖S‖₂ 没有收敛（{e:?}）"))?;
        work += w;
        out.push(n);
    }
    Ok((out, work))
}

/// One piece's bounds at m points and O terms (spec §2.4 `bounded`). Work: the samples' (in the cache) and the bounds'.
pub(crate) fn bounded(run: &Run, cache: &mut Samples, a: f64, b: f64, orders: usize, m: usize) -> Result<(Bounded, Work), String> {
    if let Some(made) = cache.ahead.remove(&([a.to_bits(), b.to_bits()], orders, m)) {
        // made ahead on the same samples: they are asked for here, in this order, as the making below asks
        for &s in &made.0.samples {
            cache.at(s)?;
        }
        return Ok(made);
    }
    bounded_by(run, &mut |s| cache.at(s), a, b, orders, m)
}

/// `bounded` on the samples `sample` gives.
pub(crate) fn bounded_by(run: &Run, sample: &mut dyn FnMut(f64) -> Result<Arc<Sample>, String>, a: f64, b: f64, orders: usize, m: usize) -> Result<(Bounded, Work), String> {
    let plan = run.plan;
    let mut work = Work(0.0);
    let (xs, w) = Chebyshev::points(a, b, m);
    work += w;
    let (nz, nw) = (plan.amplitudes.len(), plan.legs.len());
    let (mut dmax, mut kmax, mut amp, mut leg, mut ident) = (vec![0.0f64; nz], vec![0.0f64; nz], vec![0.0f64; nz], vec![0.0f64; nw], vec![0.0f64; plan.blocks.len()]);
    let mut sample_norms = vec![0.0f64; nz * m];
    for (i, &s) in xs.iter().enumerate() {
        let sample = sample(s)?;
        for z in 0..nz {
            dmax[z] = dmax[z].max(sample.dmax[z]);
            kmax[z] = kmax[z].max(sample.kmax[z]);
            amp[z] = amp[z].max(sample.amp[z]);
            sample_norms[z * m + i] = sample.rn[z];
        }
        for w in 0..nw {
            leg[w] = leg[w].max(sample.leg[w]);
        }
        for x in 0..ident.len() {
            ident[x] = ident[x].max(sample.identity[x]);
        }
    }
    let half = 0.5 * (b - a);
    let h = half * spacing(m);
    let drift: Vec<f64> = plan.amplitudes.iter().map(|z| z.energies.iter().map(|e| e[1].abs()).fold(0.0, larger) + run.drift[z.block as usize]).collect();
    let (mut ratio, mut most_x, mut moved) = (0.0f64, 0.0f64, [0.0f64; 2]);
    for (zi, z) in plan.amplitudes.iter().enumerate() {
        let mut r_p = 0.0f64;
        for i in 0..m {
            let r = sample_norms[zi * m + i];
            let q = h * r * drift[zi];
            ratio = ratio.max(q);
            r_p = r_p.max(if q < 1.0 { r / (1.0 - q) } else { f64::INFINITY });
        }
        let x = r_p * (run.residuals.of_block(z.block as usize, b) + run.residuals.of_states(&z.columns, b));
        most_x = most_x.max(x);
        if x < 1.0 && moved[0].is_finite() {
            moved[0] = moved[0].max(x / (1.0 - x));
            moved[1] = moved[1].max(r_p * run.residuals.gradient.get(z.block as usize).copied().unwrap_or(0.0));
        } else {
            moved = [f64::INFINITY; 2];
        }
    }
    let measure = if ratio < 1.0 { most_x } else { ratio };
    let largest_block = plan.blocks.iter().map(|b| b.states.len()).max().unwrap_or(0);
    let (leb, fl) = (lebesgue(m), floor(largest_block, orders, m));
    let mut bounds = Vec::with_capacity(plan.tables.len() * orders);
    let mut worst = [0.0f64; 2];
    for t in &plan.tables {
        let z = t.amplitude as usize;
        let side = match t.leg {
            Some(w) => leg[w as usize],
            None => ident[plan.amplitudes[z].block as usize],
        } * amp[z];
        for j in 0..orders {
            let p = j as i32 + 1;
            let [value, slope] = bernstein(side, dmax[z], kmax[z], half, m, p);
            let scale = side * dmax[z].powi(p);
            let round = (leb + 1.0) * fl * scale;
            let entry = [value + round, slope + ((m - 1) * (m - 1)) as f64 * round / half];
            bounds.push(entry);
            if scale > 0.0 {
                let weight = run.reach_rho.powi(j as i32);
                worst[0] = worst[0].max(weight * entry[0] / scale);
                let slope_scale = scale * p as f64 * kmax[z];
                if slope_scale > 0.0 {
                    worst[1] = worst[1].max(weight * entry[1] / slope_scale);
                }
            }
        }
    }
    work += Work(3200.0 * (plan.tables.len() * orders) as f64);
    Ok((Bounded { range: [a, b], m, samples: xs, sample_norms, drift, ratio, measure, moved, worst, bounds }, work))
}

/// The ranks of a segment: (r_w, r_z).
pub(crate) fn ranks(plan: &FoldPlan, segment: usize) -> (usize, usize) {
    let seg = &plan.segments[segment];
    let rw = seg.leg_family.map_or(1, |f| plan.families[f as usize].rank as usize);
    let rz = plan.families[seg.amplitude_family as usize].rank as usize;
    (rw, rz)
}

/// One piece's coefficients per segment, `[term][d][re | im][padded]` (spec §2.4 `fill`, §2.5). Work: the samples'
/// entries and the transforms.
#[cfg(test)]
pub(crate) fn fill(plan: &FoldPlan, cache: &mut Samples, piece: &Bounded, orders: usize) -> Result<(Vec<Vec<f64>>, Work), String> {
    fill_by(plan, &mut |s| cache.at(s), piece, orders)
}

/// `fill` on the samples `sample` gives.
pub(crate) fn fill_by(plan: &FoldPlan, sample: &mut dyn FnMut(f64) -> Result<Arc<Sample>, String>, piece: &Bounded, orders: usize) -> Result<(Vec<Vec<f64>>, Work), String> {
    let m = piece.m;
    let [a, b] = piece.range;
    let mut work = Work(0.0);
    // The samples' entries per segment: [term][sample][element] complex.
    let mut values: Vec<Vec<C64>> = plan
        .segments
        .iter()
        .enumerate()
        .map(|(k, seg)| {
            let (rw, rz) = ranks(plan, k);
            vec![C64::ZERO; rw * rz * orders * m * seg.padded as usize]
        })
        .collect();
    for (i, &s) in piece.samples.iter().enumerate() {
        let sample = sample(s)?;
        for t in &plan.tables {
            let seg = &plan.segments[t.segment as usize];
            let (rw, rz) = ranks(plan, t.segment as usize);
            let padded = seg.padded as usize;
            let z = &plan.amplitudes[t.amplitude as usize];
            let lam = &sample.values[z.block as usize];
            let d = lam.len();
            let cols = t.cols as usize;
            for kp in 0..rw {
                let lv: &Mat = match t.leg {
                    Some(w) => &sample.lv[w as usize][kp],
                    None => &sample.v[z.block as usize],
                };
                for k in 0..rz {
                    let vu = &sample.vu[t.amplitude as usize][k];
                    for row in 0..t.rows as usize {
                        for col in 0..cols {
                            let [c0, c1] = z.energies[col];
                            let z0 = C64::real(c0 + c1 * s);
                            let mut acc = vec![C64::ZERO; orders];
                            for q in 0..d {
                                let dq = C64::ONE / (z0 - lam[q]);
                                let mut x = lv.data[row * lv.cols + q] * vu.data[q * vu.cols + col] * dq;
                                for a in acc.iter_mut() {
                                    *a += x;
                                    x *= dq;
                                }
                            }
                            let e = t.offset as usize + row * cols + col;
                            for (j, v) in acc.into_iter().enumerate() {
                                let term = (kp * rz + k) * orders + j;
                                values[t.segment as usize][(term * m + i) * padded + e] = v;
                            }
                            work += Work(COMPLEX * (d * (orders + 2)) as f64);
                        }
                    }
                }
            }
        }
    }
    // The Chebyshev coefficients, laid [term][d][re | im][padded].
    let mut out = Vec::with_capacity(plan.segments.len());
    for (k, seg) in plan.segments.iter().enumerate() {
        let (rw, rz) = ranks(plan, k);
        let padded = seg.padded as usize;
        let terms = rw * rz * orders;
        let mut coef = vec![0.0f64; terms * m * 2 * padded];
        for term in 0..terms {
            for e in 0..seg.elements as usize {
                let re: Vec<f64> = (0..m).map(|i| values[k][(term * m + i) * padded + e].re).collect();
                let im: Vec<f64> = (0..m).map(|i| values[k][(term * m + i) * padded + e].im).collect();
                let (cr, w1) = Chebyshev::fit(a, b, &re);
                let (ci, w2) = Chebyshev::fit(a, b, &im);
                work += w1 + w2;
                for d in 0..m {
                    coef[(term * m + d) * 2 * padded + e] = cr.coefficients[d];
                    coef[(term * m + d) * 2 * padded + padded + e] = ci.coefficients[d];
                }
            }
        }
        out.push(coef);
    }
    let _ = TableTarget::Generator;
    Ok((out, work))
}

#[cfg(test)]
pub(crate) mod testing {
    //! A hand-made fold plan: one folded 2-state block G₀(s) = B + s·S, one amplitude sum (one column, rank 1), one leg
    //! sum (one row, rank 1), one generator table 1 × 1 in one segment.
    use crate::fold::{AmplitudeSum, Atoms, Family, FamilyKind, FoldBlock, FoldPlan, LegSum, SegmentShape, Table, TableTarget};
    use motion_core::C64;
    use std::sync::Arc;

    pub(crate) fn c(re: f64, im: f64) -> C64 {
        C64::new(re, im)
    }

    pub(crate) fn plan() -> FoldPlan {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let block = FoldBlock {
            states: vec![8, 9],
            part: [0, 0],
            of_q: true,
            b: vec![c(-3.0, -0.5), c(0.4, 0.0), c(0.4, 0.0), c(-5.0, -0.3)],
            s: vec![c(-1.0, 0.0), c(0.2, 0.0), c(0.2, 0.0), c(-0.6, 0.0)],
        };
        let z = AmplitudeSum { block: 0, family: 0, class: [0, 0], group: 0, columns: vec![0], energies: vec![[0.0, 0.1]], column_norms: vec![1.0], basis: vec![vec![c(h, 0.0), c(h, 0.0)]], gap_one: 1.0 };
        let w = LegSum { block: 0, family: 1, class: [0, 0], group: 0, rows: vec![0], channel: None, basis: vec![vec![c(h, 0.0), c(0.0, h)]], row_norms: vec![1.0] };
        let fam = |kind, sums: Vec<u32>| Family { kind, sums, atoms: vec![0], rank: 1, coords: vec![vec![C64::ONE]], shifts: vec![0.0], member: vec![0], members: 1, member_keys: vec![Vec::new()], reference: 0.0, dropped: 0.0 };
        let table = Table { target: TableTarget::Generator, leg: Some(0), amplitude: 0, rows: 1, cols: 1, segment: 0, offset: 0, group: 0, place: vec![0], conjugate_place: vec![0] };
        let seg = SegmentShape { leg_family: Some(1), amplitude_family: 0, target: TableTarget::Generator, tables: vec![0], elements: 1, padded: 4, hermitian_half: false };
        FoldPlan {
            uid: Default::default(),
            atoms: Arc::new(Atoms::empty()),
            blocks: vec![block],
            k: vec![0],
            amplitudes: vec![z],
            legs: vec![w],
            families: vec![fam(FamilyKind::Amplitude, vec![0]), fam(FamilyKind::Leg, vec![0])],
            tables: vec![table],
            segments: vec![seg],
            directs: Vec::new(),
            jump_elements: Vec::new(),
            beats: Vec::new(),
            channels: Vec::new(),
            parts: Vec::new(),
            h_groups: 1,
            jump_groups: 0,
            lift_groups: 0,
            frame_diagonal: vec![0.0],
            q: Vec::new(),
            dropped: 0.0,
        }
    }

    /// The exact entry L R(z₀(s), s)^{J+1} U of the hand-made table.
    pub(crate) fn exact(p: &FoldPlan, s: f64, j: usize) -> C64 {
        use motion_core::{Lu, Mat};
        let blk = &p.blocks[0];
        let [c0, c1] = p.amplitudes[0].energies[0];
        let z0 = c0 + c1 * s;
        let mut a = Mat { rows: 2, cols: 2, data: (0..4).map(|k| -(blk.b[k] + blk.s[k] * s)).collect() };
        a.data[0] += C64::real(z0);
        a.data[3] += C64::real(z0);
        let (lu, _) = Lu::factor(&a).unwrap();
        let mut v = Mat { rows: 2, cols: 1, data: p.amplitudes[0].basis[0].clone() };
        for _ in 0..=j {
            v = lu.solve(&v).0;
        }
        p.legs[0].basis[0][0] * v.data[0] + p.legs[0].basis[0][1] * v.data[1]
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{exact, plan};
    use super::*;

    /// The fill's interpolants agree with the exact entries within their bound E on and between the samples; the
    /// cache makes each sample once (a second bounded on the same piece adds no sample work).
    #[test]
    fn fit_fill_within_bounds_and_cache() {
        let p = plan();
        let residuals = Residuals { delta_g: vec![[1e-9, 0.0]], gradient: vec![0.0], delta_e: vec![[0.0, 0.0]] };
        let (drift, _) = block_drifts(&p).unwrap();
        let run = Run { plan: &p, residuals: &residuals, drift, reach_rho: 0.1 };
        let mut cache = Samples::new(&p, None);
        let orders = 3;
        let (piece, _) = bounded(&run, &mut cache, 0.5, 1.0, orders, 7).unwrap();
        let made = cache.work;
        let _ = bounded(&run, &mut cache, 0.5, 1.0, orders, 7).unwrap();
        assert_eq!(cache.work, made, "the second bounded reads the cache");
        assert!(piece.moved[0].is_finite() && piece.worst[0].is_finite());
        let (coef, _) = fill(&p, &mut cache, &piece, orders).unwrap();
        let m = piece.m;
        let padded = 4;
        for k in 0..=20 {
            let s = 0.5 + 0.5 * k as f64 / 20.0;
            for j in 0..orders {
                let term = j; // (k′·r_z + k)·O + J with r = 1
                let re: Vec<f64> = (0..m).map(|d| coef[0][(term * m + d) * 2 * padded]).collect();
                let im: Vec<f64> = (0..m).map(|d| coef[0][(term * m + d) * 2 * padded + padded]).collect();
                let got = C64::new(Chebyshev { a: 0.5, b: 1.0, coefficients: re }.eval(s).0, Chebyshev { a: 0.5, b: 1.0, coefficients: im }.eval(s).0);
                let err = (got - exact(&p, s, j)).abs();
                assert!(err <= piece.bounds[j][0], "s {s} J {j}: {err:e} > {:e}", piece.bounds[j][0]);
            }
        }
    }
}

#[cfg(test)]
mod residual_tests {
    use super::testing::plan;
    use super::*;
    use crate::fold::{AtomKind, AtomTerm, Atoms};
    use std::sync::Arc;

    /// An outside form of key zero bounds ΔG by (1 + |rest|)·‖O‖_F on the block and ΔE by its diagonal; a coupling
    /// atom (in the pairs, not in ΔG) adds nothing.
    #[test]
    fn fit_residuals_of_atoms() {
        let mut p = plan();
        let o = AtomTerm { kind: AtomKind::Outside { left: 0, right: 0 }, key: vec![0], factor: 0, coefficient: 0, scale: C64::ONE, matrix: vec![(8, 8, C64::new(3.0, 0.0)), (8, 9, C64::new(0.0, 4.0))], fast: [0, 0] };
        let c = AtomTerm { kind: AtomKind::Coupling { beam: 0 }, key: vec![1], factor: 0, coefficient: 0, scale: C64::ONE, matrix: vec![(8, 9, C64::new(9.0, 0.0))], fast: [0, 0] };
        p.atoms = Arc::new(Atoms { atoms: vec![o, c], ..Atoms::empty() });
        p.k = vec![8];
        let request = motion_atom::testing::scene("tweezer");
        request.validate().unwrap();
        let atom = motion_atom::Atom::of(&request).unwrap().0;
        let scene = motion_atom::Scene::of(&request, &atom).unwrap().0;
        let k = super::super::Kinematics::of(&scene, 10.0);
        let (r, _) = Residuals::of(&p, &k);
        assert!((r.delta_g[0][0] - 2.0 * 5.0).abs() <= 1e-12, "{:?}", r.delta_g);
        assert_eq!(r.delta_g[0][1], 0.0);
        assert!((r.delta_e[0][0] - 2.0 * 3.0).abs() <= 1e-12);
        assert!(r.gradient[0] > 0.0);
    }
}
