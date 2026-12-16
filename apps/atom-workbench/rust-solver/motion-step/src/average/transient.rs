//! Transient of the held harmonic response at the scene's phase.
//!
//! For the full lifted equation X' = A X, evaluation E_t X = Σ_h exp(−iω_h t) X_h
//! intertwines exp(A t) with the physical Lindblad propagator U(t, 0). For *any*
//! decomposition X₀ = B + D the instantaneous density is therefore
//!
//!     E_t exp(A t) B + U(t, 0) (ρ₀ − E_0 B).
//!
//! The first term comes from the shared rational space in average.rs. Only its initially
//! missing part is propagated here. The correction is Hermitian and obeys the same linear
//! equation, with no drive independent of the correction. Hence it cannot increase in
//! trace norm. Half its trace norm plus half its absolute trace bounds the change to any
//! population. The sum of Euclidean row norms bounds the trace norm by decomposing the
//! matrix into one rank-one operator per row.
//!
//! Approximate the correction by polynomials at right Radau points. Solve the collocation
//! equations by iteration, inverting the entire differentiation problem for each diagonal
//! frequency difference. Optical detunings can be much faster than the population dynamics.
//! All columns of one correction are advanced together, independently of the samples read.

use super::coarse::Couplings;
use super::modes::{Continuation, Observation, Search};
use super::{Average, Lu, Mat, C64, KERNEL_TOLERANCE, UNIT_ROUNDOFF};
use motion_core::Vector;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Two orders of the same Radau formula. Accuracy is checked on the response,
/// reducing the interval on disagreement or failure of the stage iteration.
const LOWER: usize = 8;
const UPPER: usize = 10;

struct Rule {
    nodes: Vec<f64>,
    integrals: Mat,
    barycentric: Vec<f64>,
}

fn legendre(s: usize, x: f64) -> Vec<f64> {
    let mut p = vec![1.0, x];
    for k in 2..=s {
        p.push(((2 * k - 1) as f64 * x * p[k - 1] - (k - 1) as f64 * p[k - 2]) / k as f64);
    }
    p
}

impl Rule {
    fn new(s: usize) -> Result<Self, String> {
        let mut nodes = vec![1.0; s];
        let mut a = Mat::zeros(s, s);
        let mut b = Mat::zeros(s, s);
        for (i, node) in nodes.iter_mut().enumerate() {
            // The roots of P_s - P_{s-1} include the right endpoint.
            let mut x = 1.0;
            if i + 1 < s {
                x = -(PI * (i as f64 + 0.75) / s as f64).cos();
                let mut last = f64::INFINITY;
                loop {
                    let p = legendre(s, x);
                    let d = (p[s] - p[s - 1]) * (1.0 + x) / (s as f64 * (p[s - 1] + p[s]));
                    if !d.is_finite() {
                        return Err("瞬态配点求根失败".into());
                    }
                    if d.abs() >= last || x == x - d {
                        break;
                    }
                    last = d.abs();
                    x -= d;
                }
            }
            *node = (x + 1.0) * 0.5;
            let p = legendre(s, x);
            for k in 0..s {
                a[(i, k)] = C64::real(p[k]);
                let integral = if k == 0 { *node } else { (p[k + 1] - p[k - 1]) / (2 * (2 * k + 1)) as f64 };
                b[(i, k)] = C64::real(integral);
            }
        }
        let (lu, _) = Lu::factor(&a).map_err(|_| "瞬态插值基奇异")?;
        let integrals = Mat::mul(&b, &lu.inverse().0).0;
        // Include the initial value at the left endpoint for dense output.
        let points: Vec<_> = std::iter::once(0.0).chain(nodes.iter().copied()).collect();
        let barycentric = points.iter().map(|&x| {
            1.0 / points.iter().filter(|&&y| x != y).map(|y| x - y).product::<f64>()
        }).collect();
        Ok(Self { nodes, integrals, barycentric })
    }
}

/// Each jump reads the same density entries on every iteration of a panel.
/// Pack the union of those entries once, then sum the different harmonics into
/// their common coefficients once per time node. The stationary part is shared.
struct JumpTable {
    constant: Vec<C64>,
    turns: Vec<(f64, Vec<(usize, C64)>)>,
    columns: Vec<usize>,
    rows: Vec<(usize, std::ops::Range<usize>)>,
}

impl JumpTable {
    fn new(nn: usize, jumps: Vec<(f64, Vec<(usize, usize, C64)>)>) -> Self {
        // Allocate a map only for output rows that a channel lands on.
        let mut ids = vec![Vec::new(); nn];
        for (_, terms) in &jumps {
            for &(o, i, _) in terms {
                if ids[o].is_empty() {
                    ids[o].resize(nn, usize::MAX);
                }
                ids[o][i] = 0;
            }
        }
        let mut columns = Vec::new();
        let mut rows = Vec::new();
        for (o, row) in ids.iter_mut().enumerate().filter(|(_, r)| !r.is_empty()) {
            let start = columns.len();
            for (i, index) in row.iter_mut().enumerate() {
                if *index != usize::MAX {
                    *index = columns.len();
                    columns.push(i);
                }
            }
            rows.push((o, start..columns.len()));
        }
        let mut constant = vec![C64::ZERO; columns.len()];
        let mut turns = Vec::new();
        for (w, terms) in jumps {
            if w == 0.0 {
                for (o, i, z) in terms {
                    constant[ids[o][i]] += z;
                }
            } else {
                turns.push((w, terms.into_iter().map(|(o, i, z)| (ids[o][i], z)).collect()));
            }
        }
        Self { constant, turns, columns, rows }
    }

    fn at(&self, t: f64, gains: &mut [C64]) {
        gains.copy_from_slice(&self.constant);
        for (w, terms) in &self.turns {
            let phase = C64::cis(-w * t);
            for &(index, z) in terms {
                gains[index] += phase * z;
            }
        }
    }

    fn add(&self, x: &[C64], gains: &[C64], out: &mut [C64]) {
        for (o, indices) in &self.rows {
            let mut sum = out[*o];
            for (&i, &z) in self.columns[indices.clone()].iter().zip(&gains[indices.clone()]) {
                sum += z * x[i];
            }
            out[*o] = sum;
        }
    }
}

struct Light {
    n: usize,
    diagonal: Vec<C64>,
    drives: Vec<(f64, Vec<(usize, C64)>)>,
    jumps: JumpTable,
    dropped: f64,
    width: f64,
}

impl Light {
    fn new(av: &Average, mass: f64) -> Self {
        let n = av.n;
        let mut diagonal = vec![C64::ZERO; n];
        let mut drives = Vec::new();
        let mut power = vec![0.0; n];
        for (d, g) in std::iter::once((0, &av.rest)).chain(av.slots.iter().map(|(d, _, g)| (*d, g))) {
            let mut terms = Vec::new();
            for (i, row) in g.rows.iter().enumerate() {
                for &(j, z) in row {
                    if d == 0 && i == j {
                        diagonal[i] = z;
                    } else {
                        power[j] += z.norm_sqr();
                        terms.push((i * n + j, z));
                    }
                }
            }
            drives.push((av.lattice.moves[d].1, terms));
        }
        let width = power.into_iter().fold(0.0, f64::max).sqrt();
        // Dropping a jump matrix entry of modulus a changes the induced trace-norm
        // operator by at most a. For sum η, variation of constants and contraction
        // give ‖δX(t)‖₁ ≤ ‖X(0)‖₁ expm1(ηt). Charge it through the last active
        // panel. Use the longest allowed time when choosing which entries to keep.
        let horizon = motion_core::units::LONGEST_TIME_US;
        let mut sizes: Vec<_> = av.jumps.iter().flat_map(|(_, row)| row.iter().map(|e| e.2.abs())).collect();
        sizes.sort_unstable_by(f64::total_cmp);
        let mut sum = 0.0;
        let budget = (KERNEL_TOLERANCE / mass.max(1.0)).ln_1p() / horizon;
        let mut cutoff = 0.0;
        for a in sizes {
            if sum + a > budget {
                break;
            }
            sum += a;
            cutoff = a;
        }
        let mut dropped = 0.0;
        let mut jumps = Vec::new();
        for (d, row) in &av.jumps {
            let mut terms = Vec::new();
            for &(o, k, z) in row {
                let i = o as usize;
                if z.abs() < cutoff {
                    dropped += z.abs();
                } else if i / n >= i % n {
                    terms.push((i, k as usize, z));
                }
            }
            if !terms.is_empty() {
                jumps.push((av.lattice.moves[*d].1, terms));
            }
        }
        let jumps = JumpTable::new(n * n, jumps);
        Self { n, diagonal, drives, jumps, dropped, width }
    }

    /// Propose a first window on a physical time scale, independent of the first requested reading.
    /// At that time the fastest free optical coherence would have fallen to √u. When a drive turns
    /// within a natural panel, use whole cycles in the window and two panels per turn. The impulse
    /// estimate chooses the grid only: all terms remain in both collocation orders.
    fn grid(&self, end: f64, mass: f64) -> (f64, f64) {
        let decay = self.diagonal.iter().map(|z| -z.im).fold(0.0, f64::max);
        let optical = -UNIT_ROUNDOFF.sqrt().ln() / decay;
        let width = (UPPER as f64 / self.width).min(end);
        let frequency = self.drives.iter().filter(|(omega, g)| {
            let norm = g.iter().map(|(_, z)| z.norm_sqr()).sum::<f64>().sqrt();
            norm * mass > KERNEL_TOLERANCE * omega.abs()
        }).map(|(omega, _)| omega.abs()).fold(0.0, f64::max);
        let period = 2.0 * PI / frequency;
        if period < width && optical.is_finite() {
            let window = (optical / period).ceil() * period;
            (window.min(end), 0.5 * period)
        } else {
            (optical.min(end), width)
        }
    }

    /// N(t)y, packed by lower triangle in the beginning of v.data. The product
    /// needs full matrices, but the Radau iteration only reads the lower half.
    fn apply(&self, y: &Mat, field: &Mat, gains: &[C64], v: &mut Mat) {
        let n = self.n;
        Mat::mul_into(field, y, v);
        let q = &mut v.data;
        for i in 0..n {
            for k in 0..=i {
                let z = q[k * n + i].conj();
                q[i * n + k] += z;
            }
        }
        self.jumps.add(&y.data, gains, q);
        for i in 1..n {
            q.copy_within(i * n..=i * n + i, i * (i + 1) / 2);
        }
    }
}

/// Equal panels share a Newton predictor. For a repeated drive phase, interpolate
/// the stage increment relative to the current initial value. Otherwise interpolate
/// the initial values at consecutive panels. Discard growing differences. These
/// predictions are guesses only: each stage still solves the original equation.
#[derive(Default)]
struct Differences {
    terms: Vec<Vec<C64>>,
}

impl Differences {
    fn push(&mut self, mut delta: Vec<C64>, degree: usize) {
        let mut size = delta.norm();
        for (i, old) in self.terms.iter_mut().enumerate() {
            for (v, y) in delta.iter_mut().zip(old) {
                let diff = *v - *y;
                *y = *v;
                *v = diff;
            }
            let next = delta.norm();
            if next >= size {
                self.terms.truncate(i + 1);
                return;
            }
            size = next;
        }
        if self.terms.len() < degree {
            self.terms.push(delta);
        }
    }
}

impl Light {
    /// On a uniform grid a lag l multiplies a harmonic by exp(−iωlh).
    /// Consider the proposed grid and finer grids returning a drive to its
    /// phase at this lag. Score their panel count times one plus the relative
    /// Frobenius norm of the first drive difference. A difference that does
    /// not contract cannot improve the default score. Allow a two-panel return even for a
    /// single beat. Additional history is charged to the harmonic field size. None of these choices determine acceptance.
    fn spacing(&self, span: f64, steps: usize, harmonics: usize) -> (usize, usize) {
        let weights: Vec<_> = self.drives.iter().filter(|(w, _)| *w != 0.0).map(|(w, entries)| {
            (w.abs() * span, entries.iter().map(|(_, z)| z.norm_sqr()).sum::<f64>())
        }).collect();
        let total: f64 = weights.iter().map(|w| w.1).sum();
        // A first difference as large as the drive itself has relative size
        // one. This gives the score of the unmodified grid without reuse.
        let mut best = 2.0 * steps as f64;
        let mut grid = (steps, 1);
        if !(total > 0.0) {
            return grid;
        }
        for lag in 2..=steps.min(harmonics.max(2 * UPPER)) / UPPER {
            let mut test = |panels: usize| {
                if panels < steps || panels as f64 >= best {
                    return;
                }
                let distance: f64 = weights.iter().map(|&(phase, weight)| {
                    2.0 * weight * (1.0 - (phase * lag as f64 / panels as f64).cos())
                }).sum();
                let score = (panels as f64) * (1.0 + (distance / total).sqrt());
                if score < best {
                    best = score;
                    grid = (panels, lag);
                }
            };
            test(steps);
            for &(phase, _) in &weights {
                let cycles = phase * lag as f64 / (2.0 * PI);
                let turns = (cycles / steps as f64).floor().max(1.0);
                if turns > 0.0 {
                    test((cycles / turns).round() as usize);
                }
            }
        }
        grid
    }
}

/// Values private to a time node. The right hand sides shared by all nodes
/// live on the panel and are exchanged once per sweep.
struct Stage {
    field: Mat,
    gains: Vec<C64>,
    base: Vec<C64>,
    y: Mat,
    change: f64,
    history: Vec<Differences>,
}

/// For a stage vector y of one density element, let d be its free diagonal rate
/// and N the remaining right hand side. With A the table of integrated cardinal
/// polynomials, y = (I−hdA)⁻¹ (1 y₀ + h A N). Cache both maps for the interval.
struct Panel {
    rule: Rule,
    seed: Vec<C64>,
    coeff: Vec<C64>,
    stages: Vec<Stage>,
    rhs: Vec<Mat>,
    next_rhs: Vec<Mat>,
    history: Differences,
}

/// Keep eight packed density entries in registers for one collocation row.
/// The k order and both rounded products of q * w match C64::mul exactly.
fn stage_sum(out: &mut [C64], base: &[C64], rhs: &[Mat], coeff: &[C64]) {
    let nn = out.len();
    debug_assert_eq!(base.len(), nn);
    debug_assert_eq!(coeff.len(), nn * rhs.len());
    let mut start = 0;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    for dst in out.chunks_exact_mut(8) {
        use std::arch::x86_64::*;
        // SAFETY: each sliced panel has eight interleaved C64 values. Each
        // vector touches only the two complex entries starting at 2*j.
        unsafe {
            let src = base[start..start + 8].as_ptr().cast::<f64>();
            let mut sums: [__m256d; 4] = std::array::from_fn(|j| _mm256_loadu_pd(src.add(4 * j)));
            for (k, r) in rhs.iter().enumerate() {
                let at = k * nn + start;
                let q = r.data[start..start + 8].as_ptr().cast::<f64>();
                let w = coeff[at..at + 8].as_ptr().cast::<f64>();
                for (j, s) in sums.iter_mut().enumerate() {
                    let a = _mm256_loadu_pd(q.add(4 * j));
                    let b = _mm256_loadu_pd(w.add(4 * j));
                    let direct = _mm256_mul_pd(_mm256_movedup_pd(a), b);
                    let cross = _mm256_mul_pd(_mm256_permute_pd::<15>(a), _mm256_permute_pd::<5>(b));
                    *s = _mm256_add_pd(*s, _mm256_addsub_pd(direct, cross));
                }
            }
            let out = dst.as_mut_ptr().cast::<f64>();
            for (j, s) in sums.into_iter().enumerate() {
                _mm256_storeu_pd(out.add(4 * j), s);
            }
        }
        start += 8;
    }
    if start < nn {
        out[start..].copy_from_slice(&base[start..]);
        for (k, r) in rhs.iter().enumerate() {
            for ((o, &q), &w) in out[start..].iter_mut().zip(&r.data[start..nn]).zip(&coeff[k * nn + start..(k+1) * nn]) {
                *o += q * w;
            }
        }
    }
}

impl Panel {
    fn new(light: &Light, s: usize, h: f64) -> Result<Self, String> {
        let n = light.n;
        let nn = n * (n + 1) / 2;
        let rule = Rule::new(s)?;
        let mut seed = vec![C64::ZERO; s * nn];
        let mut coeff = vec![C64::ZERO; s * s * nn];
        for (i, (r, c)) in (0..n).flat_map(|r| (0..=r).map(move |c| (r, c))).enumerate() {
            let d = -C64::I * (light.diagonal[r] - light.diagonal[c].conj());
            let mut m = Mat::identity(s);
            m.add_scaled(-d.scale(h), &rule.integrals);
            let (lu, _) = Lu::factor(&m).map_err(|_| "瞬态配点方程奇异")?;
            let inv = lu.inverse().0;
            let b = lu.solve(&rule.integrals).0;
            for j in 0..s {
                for k in 0..s {
                    seed[j * nn + i] += inv[(j, k)];
                    coeff[(j * s + k) * nn + i] = b[(j, k)].scale(h);
                }
            }
        }
        let stages = (0..s).map(|_| Stage {
            field: Mat::zeros(n, n),
            gains: vec![C64::ZERO; light.jumps.constant.len()],
            y: Mat::zeros(n, n),
            base: vec![C64::ZERO; nn],
            change: 0.0,
            history: Vec::new(),
        }).collect();
        Ok(Self {
            rule, seed, coeff, stages, history: Differences::default(),
            rhs: vec![Mat::zeros(n, n); s], next_rhs: vec![Mat::zeros(n, n); s],
        })
    }

    // The increment over a pair of iterations estimates the contraction of the
    // optical/ground feedback loop. Return the extrapolated remaining increment,
    // or request a shorter panel when whole sweeps cease to improve it.
    fn advance(&mut self, light: &Light, x: &[C64], t0: f64, h: f64, tolerance: f64, step: usize, lag: usize) -> Option<f64> {
        let n = light.n;
        let nn = n * (n + 1) / 2;
        let s = self.rule.nodes.len();
        let phase = step % lag;
        if step == 0 {
            self.history.terms.clear();
        }
        if lag == 1 {
            self.history.push(x.to_vec(), s);
        }
        self.stages.par_iter_mut().zip(&mut self.next_rhs)
            .enumerate().for_each(|(j, (stage, rhs))| {
                let Stage { field, gains, y, base, .. } = stage;
                let t = t0 + h * self.rule.nodes[j];
                light.jumps.at(t, gains);
                field.data.fill(C64::ZERO);
                for (w, terms) in &light.drives {
                    let a = -C64::I * C64::cis(-w * t);
                    for &(i, z) in terms {
                        field.data[i] += a * z;
                    }
                }
                if step == 0 {
                    stage.history.clear();
                }
                if lag > 1 && phase == stage.history.len() {
                    stage.history.push(Differences::default());
                }
                y.data.copy_from_slice(x);
                let mut factor = 1.0;
                for (degree, differences) in self.history.terms.iter().enumerate().skip(1) {
                    factor *= (self.rule.nodes[j] + (degree - 1) as f64) / degree as f64;
                    for (v, &d) in y.data.iter_mut().zip(differences) {
                        *v += d.scale(factor);
                    }
                }
                let mut i = 0;
                for r in 0..n {
                    for &v in &x[r * n..=r * n + r] {
                        base[i] = self.seed[j * nn + i] * v;
                        i += 1;
                    }
                }
                if lag > 1 {
                    // The stored increments are Hermitian. Their Newton polynomial
                    // evaluated one lag ahead is the sum of the backward differences.
                    for term in &stage.history[phase].terms {
                        let mut k = 0;
                        for i in 0..n {
                            for v in &mut y.data[i * n..=i * n + i] {
                                *v += term[k];
                                k += 1;
                            }
                        }
                    }
                    for i in 0..n {
                        for j in 0..i {
                            y.data[j * n + i] = y.data[i * n + j].conj();
                        }
                    }
                }
                light.apply(y, field, gains, rhs);
            });

        let norm: f64 = x.iter().map(|z| z.norm_sqr()).sum();
        let mut last = f64::INFINITY;
        let mut steps = 0;
        let mut pair = [0.0; 2];
        loop {
            // Each task reads only the previous sweep's packed right hand sides.
            // Use the next buffer as scratch for the new state, then evaluate
            // its right hand side while the state and its coefficients are hot.
            std::mem::swap(&mut self.rhs, &mut self.next_rhs);
            self.stages.par_iter_mut().zip(&mut self.next_rhs).enumerate().for_each(|(j, (stage, work))| {
                let v = &mut work.data;
                stage_sum(&mut v[..nn], &stage.base, &self.rhs, &self.coeff[j * s * nn..(j + 1) * s * nn]);
                // Unpack in reverse order so the source of the next row stays intact.
                for i in (1..n).rev() {
                    let at = i * (i + 1) / 2;
                    v.copy_within(at..=at + i, i * n);
                }
                for i in 0..n {
                    v[i * n + i].im = 0.0;
                    for k in 0..i {
                        v[k * n + i] = v[i * n + k].conj();
                    }
                }
                stage.change = v.iter().zip(&stage.y.data).map(|(a, b)| (*a - *b).norm_sqr()).sum();
                std::mem::swap(&mut stage.y, work);
                light.apply(&stage.y, &stage.field, &stage.gains, work);
            });
            if self.stages.iter().any(|stage| !stage.change.is_finite()) {
                return None;
            }
            let delta = self.stages.iter().map(|stage| stage.change).fold(0.0, f64::max);
            let previous = pair[steps % 2];
            pair[steps % 2] = delta;
            let remainder = if delta == 0.0 {
                0.0
            } else if delta < previous {
                let ratio = (delta / previous).sqrt().sqrt();
                (n as f64 * delta).sqrt() * ratio / (1.0 - ratio)
            } else {
                f64::INFINITY
            };
            if remainder <= tolerance && delta <= UNIT_ROUNDOFF * norm.max(1.0) {
                if lag > 1 {
                    self.stages.par_iter_mut().for_each(|stage| {
                        let mut increment = Vec::with_capacity(nn);
                        for i in 0..n {
                            for j in i * n..=i * n + i {
                                increment.push(stage.y.data[j] - x[j]);
                            }
                        }
                        stage.history[phase].push(increment, s);
                    });
                }
                return Some(remainder);
            }
            // Compare successive full sweeps over the polynomial degree, allowing
            // alternating optical and ground corrections to contract together.
            steps += 1;
            if steps % s == 0 {
                if delta >= last {
                    return None;
                }
                last = delta;
            }
        }
    }

    fn end(&self) -> &[C64] {
        &self.stages.last().expect("endpoint stage").y.data
    }

    fn populations(&self, x: &[C64], u: f64, p: &mut [f64]) {
        let n = p.len();
        p.fill(0.0);
        let mut sum = 0.0;
        for (k, &w) in self.rule.barycentric.iter().enumerate() {
            let (node, y) = if k == 0 { (0.0, x) } else { (self.rule.nodes[k - 1], self.stages[k - 1].y.data.as_slice()) };
            if u == node {
                for i in 0..n {
                    p[i] = y[i * n + i].re;
                }
                return;
            }
            let weight = w / (u - node);
            sum += weight;
            for i in 0..n {
                p[i] += weight * y[i * n + i].re;
            }
        }
        for v in p {
            *v /= sum;
        }
    }
}

/// Bound a population of the Hermitian part of x. Its trace norm cannot exceed
/// that of x, and its trace is the real part of the trace of x.
pub(super) fn tail(x: &[C64], n: usize) -> f64 {
    let trace: f64 = (0..n).map(|i| x[i * n + i].re).sum();
    let nuclear: f64 = x.chunks_exact(n).map(|row| row.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()).sum();
    0.5 * (nuclear + trace.abs())
}

/// A short first output interval can require tiny panels to resolve optical
/// coherences at its endpoint. Their decay can leave a much smoother state in
/// the next window. Retry the drive scale if it would save more than one
/// refinement level. Keep at least one panel per lower-order node on a restart,
/// so an early retry stays local. Only the starting guess changes: failed
/// trials still double the count without this limit.
fn trial_panels(span: f64, width: f64, drive_width: f64) -> usize {
    let restart = drive_width.min(span / LOWER as f64);
    let trial = if restart > 2.0 * width { restart } else { width };
    let count = span / trial;
    let rounded = count.round();
    let panels = if (count - rounded).abs() <= motion_core::units::rounding(4) * count { rounded } else { count.ceil() };
    panels.max(1.0) as usize
}

/// Compare two independently converged polynomial orders from the same left endpoint.
/// Each doubling reserves one share while further integration remains possible. Differences
/// in a requested row affect that row. The endpoint discrepancy can affect every
/// later row, so carry its trace-mass estimate forward. These differences estimate
/// integration error, whereas the bound for dropping the remaining tail follows
/// from contraction. A verified continuation replaces *all* subsequent windows:
/// its defect is already integrated over the whole remaining time. Give it the
/// unspent tolerance once, including the cost of reaching the matching time.
/// An unsuccessful trial never changes an accepted row.
pub(super) fn correct(av: &mut Average, initial: &[C64], times: &[f64], rows: &mut [Vec<f64>], links: Option<&Couplings>, support: usize) -> Result<Vec<f64>, String> {
    let n = av.n;
    let mut x = initial.to_vec();
    for i in 0..n {
        for j in 0..=i {
            let z = (x[i * n + j] + x[j * n + i].conj()).scale(0.5);
            x[i * n + j] = z;
            x[j * n + i] = z.conj();
        }
    }
    let end = times.last().copied().unwrap_or(0.0);
    let remaining = tail(&x, n);
    let Some(first) = times.iter().copied().find(|&t| t > 0.0) else {
        return Ok(vec![0.0; times.len()]);
    };
    let mass = (n as f64).sqrt() * x.norm();
    let light = Light::new(av, mass);
    let (mut boundary, drive_width) = light.grid(end, mass);
    // Preserve the old allowance for dense grids, and cover every internal
    // doubling even if the user has requested just the two endpoints.
    let windows = 1.0 + (end / first.min(boundary)).log2().ceil();
    // One additional share of the budget is reserved for the discarded tail.
    let target = KERNEL_TOLERANCE / (windows + 1.0);
    if remaining <= target {
        return Ok(vec![remaining; times.len()]);
    }
    let omitted = |t: f64| (light.dropped * t).exp_m1() * mass;
    let mut err = vec![0.0; times.len()];
    let mut pending = vec![vec![0.0; n]; times.len()];
    let mut p = vec![0.0; n];
    let mut k = 0;
    while k < times.len() && times[k] == 0.0 {
        k += 1;
    }
    // Both polynomial orders and both iteration errors must pass before acceptance.
    let mut width = drive_width;
    let mut t = 0.0;
    let mut carried = 0.0;
    let mut cached: Option<(f64, Panel, Panel)> = None;
    // A rejected mode must not change the panel schedule by registering neighbours.
    let harmonics = av.lattice.coordinates.len();
    // The cost of the response will not grow when a trial fails.
    let response_work = av.inner;
    let mut continuation = Continuation::default();
    let mut attempted = false;
    // Price only the landed block on each cell when the beat limits the
    // panels. The search will quote the actual two-way support before LU.
    let resolving = 2.0 * drive_width * light.width < UPPER as f64;
    let block = if resolving { av.landed.len() } else { n };
    let mut quote = Some(harmonics.saturating_mul(block * block));
    while k < times.len() {
        let mut steps = trial_panels(boundary - t, width, drive_width);
        'refine: loop {
            let (count, lag) = light.spacing(boundary - t, steps, harmonics);
            steps = count;
            let h = (boundary - t) / steps as f64;
            if !(t + h > t) || !h.is_finite() {
                return Err("瞬态修正在时间舍入精度内没有收敛".into());
            }
            if cached.as_ref().is_none_or(|(last, _, _)| *last != h) {
                let (l, u) = rayon::join(|| Panel::new(&light, LOWER, h), || Panel::new(&light, UPPER, h));
                cached = Some((h, l?, u?));
            }
            let (_, lower, upper) = cached.as_mut().expect("the current integration panel");
            let (mut a, mut b) = (x.clone(), x.clone());
            let mut sample = Observation::new(n);
            let mut matched = None;
            let mut pos = k;
            let mut step = 0usize;
            let mut worst = 0.0_f64;
            let mut bound = remaining;
            let mut iteration_error = 0.0;
            let tolerance = target / steps as f64;
            while step < steps {
                let t0 = t + step as f64 * h;
                let t1 = if step + 1 == steps { boundary } else { t + (step + 1) as f64 * h };
                motion_core::alive::worked();

                let (lo, hi) = rayon::join(
                    || lower.advance(&light, &a, t0, h, tolerance, step, lag),
                    || upper.advance(&light, &b, t0, h, tolerance, step, lag),
                );
                let (Some(coarse), Some(fine)) = (lo, hi) else {
                    steps = steps.checked_mul(2).ok_or("瞬态区间数超出范围")?;
                    continue 'refine;
                };
                iteration_error += coarse.max(fine);
                while pos < times.len() && times[pos] <= t1 {
                    let u = if times[pos] == t1 { 1.0 } else { (times[pos] - t0) / h };
                    lower.populations(&a, u, &mut p);
                    upper.populations(&b, u, &mut pending[pos]);
                    for (l, y) in p.iter().zip(&pending[pos]) {
                        worst = worst.max((l - y).abs());
                    }
                    err[pos] = carried + iteration_error + worst + omitted(times[pos]);
                    pos += 1;
                }
                if worst + iteration_error > target {
                    steps = steps.checked_mul(2).ok_or("瞬态区间数超出范围")?;
                    continue 'refine;
                }
                step += 1;
                bound = tail(upper.end(), n).max(tail(lower.end(), n));
                a.copy_from_slice(lower.end());
                b.copy_from_slice(upper.end());
                if bound <= target {
                    break;
                }
                // A fit's Gram matrix is quadratic in the number of modes.
                // Space the checks by that number to keep the cost per step
                // linear. Always check at an accepted window boundary below.
                let stride = continuation.modes.len();
                if stride > 0 && step < steps && step.is_multiple_of(stride) {
                    // The current window has not passed its endpoint check yet.
                    // Reserve that entire share until the two orders agree.
                    matched = continuation.check(t1, &b, n, carried + target + omitted(t1));
                    if matched.is_some() {
                        break;
                    }
                }
                if !attempted {
                    sample.observe(t1 - t, &b);
                }
            }
            a.axpy(-C64::ONE, &b);
            let diff = tail(&a, n);
            if diff + iteration_error > target {
                steps = steps.checked_mul(2).ok_or("瞬态区间数超出范围")?;
                continue 'refine;
            }
            for j in k..pos {
                for (y, z) in rows[j].iter_mut().zip(&pending[j]) {
                    *y += z;
                }
            }
            carried += diff + iteration_error;
            x = b;
            k = pos;
            if bound <= target {
                let stopped = carried + bound + omitted(t + h * step as f64);
                err[k..].fill(stopped);
                return Ok(err);
            }
            // The lower order interpolant has local error O(h^(LOWER+1)).
            // Use that scale only to propose the next width. Grow at most as
            // fast as the time window. Every new window is checked as before.
            let observed = worst.max(diff) + iteration_error;
            let growth = (target / observed).powf(1.0 / (LOWER + 1) as f64).min(2.0);
            width = h * growth;
            if matched.is_none() && k < times.len() {
                let duration = end - boundary;
                let span = sample.span(boundary, bound, target, duration);
                let stages = span * (LOWER * LOWER + UPPER * UPPER) as f64 / h;
                let sweeps = 2.0 * (av.slots.len() + 1) as f64;
                if bound * bound <= remaining * target {
                    // Past the midpoint of the logarithmic decay a single inverse
                    // iteration may be enough, even if the earlier space was incomplete.
                    let price = sweeps * harmonics as f64 * response_work as f64;
                    if !attempted && stages > price {
                        attempted = true;
                        if let Some(wave) = sample.extract(av, links, support, duration) {
                            continuation.modes.push(wave);
                        }
                    }
                } else if let Some(minimum) = quote.filter(|_| !av.landed.is_empty()) {
                    // Price one block of landed dyads. Repeated applications at
                    // the same shift share their factors. A past near-singular
                    // mean solve must not set the price of these applications.
                    let refinements = -target.log2();
                    let per_cell = sweeps * refinements * av.landed.len().pow(2) as f64;
                    let capacity = (stages / per_cell * (n * n) as f64) as usize;
                    if capacity >= minimum {
                        let search = Search { width: light.width, budget: target, support, duration, capacity, accept: KERNEL_TOLERANCE - (carried + omitted(boundary)) };
                        quote = search.extend(&mut continuation, av, &x, boundary);
                    }
                }
                matched = continuation.check(boundary, &x, n, carried + omitted(boundary));
            }
            if let Some(fit) = matched {
                continuation.add(&fit, &times[k..], &mut rows[k..]);
                let prior = carried + omitted(fit.time);
                err[k..].fill(prior + fit.error);
                return Ok(err);
            }
            t = boundary;
            boundary = (2.0 * t).min(end);
            break;
        }
    }
    Ok(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_collocation_sum_matches_every_rounded_product() {
        let z = |i: usize| C64::new((i * 17 % 119) as f64 / 19.0 - 2.1, (i * 29 % 79) as f64 / 27.0 - 0.9);
        for n in [1, 2, 4, 5, 7, 32] {
            let nn = n * (n + 1) / 2;
            for s in [LOWER, UPPER] {
                let mut rhs = vec![Mat::zeros(n, n);s];
                for (k, m) in rhs.iter_mut().enumerate() {
                    for (i, y) in m.data.iter_mut().enumerate() { *y = z(k * 23 + i); }
                }
                let base: Vec<_> = (0..nn).map(|i| z(i + 3)).collect();
                let coeff: Vec<_> = (0..s * nn).map(|i| z(i + 31)).collect();
                let mut got = vec![C64::ZERO; nn];
                stage_sum(&mut got, &base, &rhs, &coeff);
                for i in 0..nn {
                    let mut sum = base[i];
                    for k in 0..s { sum += rhs[k].data[i] * coeff[k * nn + i]; }
                    assert_eq!([got[i].re.to_bits(), got[i].im.to_bits()], [sum.re.to_bits(), sum.im.to_bits()]);
                }
            }
        }
    }

    #[test]
    fn a_short_first_window_does_not_lock_in_the_optical_step() {
        let drive = 0.125;
        // Recovery stays local in a short window, then reaches the drive scale.
        assert_eq!(trial_panels(0.25, 0.005, drive), LOWER);
        assert_eq!(trial_panels(4.0, 0.005, drive), 32);
        // Trust the adaptive prediction within one refinement, and beyond the drive scale.
        assert_eq!(trial_panels(4.0, drive / 2.0, drive), 64);
        assert_eq!(trial_panels(4.0, 0.25, drive), 16);
        assert_eq!(trial_panels(0.001, drive, drive), 1);
    }

    #[test]
    fn radau_integrates_the_cardinal_polynomials_and_endpoint_moments() {
        for order in [LOWER, UPPER] {
            let r = Rule::new(order).unwrap();
            assert!(r.nodes[0] > 0.0);
            assert_eq!(r.nodes[order - 1], 1.0);
            assert!(r.nodes.windows(2).all(|pair| pair[0] < pair[1]));
            for i in 0..order {
                let count = if i + 1 == order { 2 * order - 1 } else { order };
                for degree in 0..count {
                    let moment: f64 = (0..order).map(|j| r.integrals[(i, j)].re * r.nodes[j].powi(degree as i32)).sum();
                    let integral = r.nodes[i].powi(degree as i32 + 1) / (degree + 1) as f64;
                    assert!((integral - moment).abs() < 1e-13, "order {order}, row {i}, degree {degree}");
                }
            }
        }
    }

    #[test]
    fn packed_jump_at_a_stage_matches_direct_harmonic_sum() {
        let z = C64::new(-0.25, 0.8);
        let jumps = vec![
            (0.0, vec![(0, 0, z), (2, 1, C64::ONE)]),
            (1.7, vec![(0, 0, z.conj()), (2, 1, z), (2, 3, C64::I)]),
            (-1.7, vec![(0, 3, z), (2, 1, z.conj())]),
        ];
        let table = JumpTable::new(4, jumps.clone());
        assert_eq!(table.columns.len(), 4);
        let mut gains = table.constant.clone();
        let x = [C64::ONE, z, z.conj(), C64::real(2.0)];
        for t in [0.0, 0.53, 12.0] {
            let mut expected = [z; 4];
            let mut actual = expected;
            for (w, terms) in &jumps {
                for &(o, i, c) in terms {
                    expected[o] += C64::cis(-w * t) * (c * x[i]);
                }
            }
            table.at(t, &mut gains);
            table.add(&x, &gains, &mut actual);
            for (y, want) in actual.iter().zip(expected) {
                assert!((*y - want).abs() <= 16.0 * UNIT_ROUNDOFF * (1.0 + want.abs()));
            }
        }
    }


    #[test]
    fn phase_prediction_selects_a_return_without_coarsening_the_trial() {
        let mut light = Light {
            n: 2, diagonal: vec![C64::ZERO; 2], drives: vec![],
            jumps: JumpTable::new(4, vec![]), dropped: 0.0, width: 0.0,
        };
        assert_eq!(light.spacing(10.0, 39, 40), (39, 1));
        light.drives.push((2.0 * PI, vec![(1, C64::ONE)]));
        assert_eq!(light.spacing(10.0, 40, 40), (40, 4));
        let (steps, lag) = light.spacing(10.0, 39, 40);
        assert!(steps >= 39 && lag <= steps / UPPER);
    }

    #[test]
    fn phase_history_discards_growing_differences() {
        let mut data = Differences::default();
        for x in [1.0, 1.25, 1.5] {
            data.push(vec![C64::real(x)], UPPER);
        }
        let predicted: f64 = data.terms.iter().map(|v| v[0].re).sum();
        assert_eq!(predicted, 1.75);
        data.push(vec![C64::real(-1.0)], UPPER);
        assert_eq!(data.terms, vec![vec![C64::real(-1.0)]]);
    }

    #[test]
    fn a_coherence_with_no_population_is_still_part_of_the_tail() {
        let x = [C64::ZERO, C64::I, -C64::I, C64::ZERO];
        assert_eq!(tail(&x, 2), 1.0);
        let y = [C64::real(-1.0), C64::ZERO, C64::ZERO, C64::real(0.5)];
        assert_eq!(tail(&y, 2), 1.0);
    }

    #[test]
    fn a_long_first_gap_still_checks_the_optical_transient_early() {
        let mut light = Light {
            n: 2, diagonal: vec![C64::ZERO, C64::new(2.0, -19.0)],
            drives: vec![(2.0 * PI * 180.0, vec![(1, C64::ONE)])],
            jumps: JumpTable::new(4, vec![]), dropped: 0.0, width: 10.0,
        };
        let (first, width) = light.grid(1e6, 1.0);
        assert!(first > 0.9 && first < 1.0);
        assert_eq!(light.grid(1000.0, 1.0), (first, width));
        assert!(light.grid(0.05, 1.0).0 <= 0.05);
        let steps = trial_panels(first, width, width);
        assert_eq!(steps, 350);
        assert_eq!(light.spacing(first, steps, 3), (steps, 2));
        // A fast drive with negligible impulse must not force
        // the trial grid to follow its period. Its drive is still present.
        light.drives.push((1e8, vec![(1, C64::real(1e-9))]));
        assert_eq!(light.grid(1000.0, 1.0), (first, width));
    }
}
