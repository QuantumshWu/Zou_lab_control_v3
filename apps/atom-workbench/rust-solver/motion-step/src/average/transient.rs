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

struct Light {
    n: usize,
    diagonal: Vec<C64>,
    drives: Vec<(f64, Vec<(usize, C64)>)>,
    jumps: Vec<(f64, Vec<(usize, usize, C64)>)>,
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
        Self { n, diagonal, drives, jumps, dropped, width }
    }
}

/// For a stage vector y of one density element, let d be its free diagonal rate
/// and N the remaining right hand side. With A the table of integrated cardinal
/// polynomials, y = (I−hdA)⁻¹ (1 y₀ + h A N). Cache both maps for the interval.
struct Panel {
    rule: Rule,
    seed: Vec<C64>,
    coeff: Vec<C64>,
    fields: Vec<Mat>,
    gains: Vec<Vec<C64>>,
    current: Vec<Mat>,
    previous: Vec<Mat>,
    rhs: Vec<Mat>,
    base: Vec<Mat>,
    differences: Vec<f64>,
    history: Vec<Vec<C64>>,
}

impl Panel {
    fn new(light: &Light, s: usize, h: f64) -> Result<Self, String> {
        let n = light.n;
        let nn = n * n;
        let rule = Rule::new(s)?;
        let mut seed = vec![C64::ZERO; s * nn];
        let mut coeff = vec![C64::ZERO; s * s * nn];
        for i in 0..nn {
            let d = -C64::I * (light.diagonal[i / n] - light.diagonal[i % n].conj());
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
        let matrices = || vec![Mat::zeros(n, n); s];
        Ok(Self {
            rule, seed, coeff, fields: matrices(), gains: vec![vec![C64::ZERO; light.jumps.len()]; s],
            current: matrices(), previous: matrices(), rhs: matrices(), base: matrices(), differences: vec![0.0; s], history: Vec::new(),
        })
    }

    // The increment over a pair of iterations estimates the contraction of the
    // optical/ground feedback loop. Return the extrapolated remaining increment,
    // or request a shorter panel when whole sweeps cease to improve it.
    fn advance(&mut self, light: &Light, x: &[C64], t0: f64, h: f64, tolerance: f64, first: bool) -> Option<f64> {
        let n = light.n;
        let nn = n * n;
        let s = self.rule.nodes.len();
        // Newton backward differences on equal panels give a starting guess. Stop
        // the predictor at a growing difference or the degree of the polynomial.
        // It has no role in accepting a step.
        if first {
            self.history.clear();
        }
        let mut delta = x.to_vec();
        let mut prev_norm = delta.norm();
        let mut order = 0;
        for old in &mut self.history {
            for (v, y) in delta.iter_mut().zip(old.iter_mut()) {
                let diff = *v - *y;
                *y = *v;
                *v = diff;
            }
            let norm = delta.norm();
            if norm >= prev_norm {
                delta.copy_from_slice(old);
                break;
            }
            prev_norm = norm;
            order += 1;
        }
        self.history.truncate(order);
        self.history.push(delta);
        self.history.truncate(s);
        self.fields.par_iter_mut().zip(&mut self.gains).zip(&mut self.current).zip(&mut self.base)
            .enumerate().for_each(|(j, (((field, gains), y), base))| {
                let t = t0 + h * self.rule.nodes[j];
                for (phase, (w, _)) in gains.iter_mut().zip(&light.jumps) {
                    *phase = C64::cis(-w * t);
                }
                field.data.fill(C64::ZERO);
                for (w, terms) in &light.drives {
                    let a = -C64::I * C64::cis(-w * t);
                    for &(i, z) in terms {
                        field.data[i] += a * z;
                    }
                }
                y.data.copy_from_slice(x);
                let mut factor = 1.0;
                for (degree, differences) in self.history.iter().enumerate().skip(1) {
                    factor *= (self.rule.nodes[j] + (degree - 1) as f64) / degree as f64;
                    for (v, &d) in y.data.iter_mut().zip(differences) {
                        *v += d.scale(factor);
                    }
                }
                for (i, b) in base.data.iter_mut().enumerate() {
                    *b = self.seed[j * nn + i] * x[i];
                }
            });

        let norm: f64 = x.iter().map(|z| z.norm_sqr()).sum();
        let mut last = f64::INFINITY;
        let mut steps = 0;
        let mut pair = [0.0; 2];
        loop {
            std::mem::swap(&mut self.previous, &mut self.current);
            self.rhs.par_iter_mut().enumerate().for_each(|(j, v)| {
                let y = &self.previous[j];
                Mat::mul_into(&self.fields[j], y, v);
                let q = &mut v.data;
                // -i G X plus its adjoint. Only the lower triangle is needed.
                for i in 0..n {
                    for k in 0..=i {
                        let z = q[k * n + i].conj();
                        q[i * n + k] += z;
                    }
                }
                for (&phase, (_, terms)) in self.gains[j].iter().zip(&light.jumps) {
                    for &(o, i, z) in terms {
                        q[o] += phase * (z * y.data[i]);
                    }
                }
            });
            self.current.par_iter_mut().zip(&mut self.differences).enumerate().for_each(|(j, (out, change))| {
                let v = &mut out.data;
                v.copy_from_slice(&self.base[j].data);
                for (k, r) in self.rhs.iter().enumerate() {
                    for i in 0..n {
                        let p = i * n;
                        let a = (j * s + k) * nn + p;
                        for ((o, &q), &w) in v[p..=p + i].iter_mut().zip(&r.data[p..=p + i]).zip(&self.coeff[a..=a + i]) {
                            *o += q * w;
                        }
                    }
                }
                for i in 0..n {
                    v[i * n + i].im = 0.0;
                    for k in 0..i {
                        v[k * n + i] = v[i * n + k].conj();
                    }
                }
                *change = v.iter().zip(&self.previous[j].data).map(|(a, b)| (*a - *b).norm_sqr()).sum();
            });
            let delta = self.differences.iter().copied().fold(0.0, f64::max);
            if !delta.is_finite() || self.differences.iter().any(|x| !x.is_finite()) {
                return None;
            }
            if delta == 0.0 {
                return Some(0.0);
            }
            let previous = pair[steps % 2];
            pair[steps % 2] = delta;
            if delta < previous {
                let ratio = (delta / previous).sqrt().sqrt();
                let remainder = (n as f64 * delta).sqrt() * ratio / (1.0 - ratio);
                if remainder <= tolerance && delta <= UNIT_ROUNDOFF * norm.max(1.0) {
                    return Some(remainder);
                }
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
        &self.current.last().expect("endpoint stage").data
    }

    fn populations(&self, x: &[C64], u: f64, p: &mut [f64]) {
        let n = p.len();
        p.fill(0.0);
        let mut sum = 0.0;
        for (k, &w) in self.rule.barycentric.iter().enumerate() {
            let (node, y) = if k == 0 { (0.0, x) } else { (self.rule.nodes[k - 1], self.current[k - 1].data.as_slice()) };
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

/// Compare two independently converged polynomial orders from the same left endpoint.
/// Each doubling of the time span owns an equal part of the tolerance. Differences
/// in a requested row affect that row. The endpoint discrepancy can affect every
/// later row, so carry its trace-mass estimate forward. These differences estimate
/// integration error, whereas the bound for dropping the remaining tail follows
/// from contraction. An unsuccessful trial never changes an accepted row.
pub(super) fn correct(av: &Average, initial: &[C64], times: &[f64], rows: &mut [Vec<f64>]) -> Result<Vec<f64>, String> {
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
    let windows = 1.0 + (end / first).log2().ceil();
    // One additional share of the budget is reserved for the discarded tail.
    let target = KERNEL_TOLERANCE / (windows + 1.0);
    if remaining <= target {
        return Ok(vec![remaining; times.len()]);
    }
    let mass = (n as f64).sqrt() * x.norm();
    let light = Light::new(av, mass);
    let mut err = vec![0.0; times.len()];
    let mut pending = vec![vec![0.0; n]; times.len()];
    let mut p = vec![0.0; n];
    let mut k = 0;
    while k < times.len() && times[k] == 0.0 {
        k += 1;
    }
    // Use the largest drive column norm to propose the first width. Both
    // polynomial orders and both iteration errors must pass before acceptance.
    let width = (UPPER as f64 / light.width).min(end);
    let mut t = 0.0;
    let mut carried = 0.0;
    let mut cached: Option<(f64, Panel, Panel)> = None;
    let mut boundary = first;
    while k < times.len() {
        let mut steps = ((boundary - t) / width).ceil().max(1.0) as usize;
        'refine: loop {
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
                    || lower.advance(&light, &a, t0, h, tolerance, step == 0),
                    || upper.advance(&light, &b, t0, h, tolerance, step == 0),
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
                    err[pos] = carried + iteration_error + worst + (light.dropped * times[pos]).exp_m1() * mass;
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
                let stopped = carried + bound + (light.dropped * (t + h * step as f64)).exp_m1() * mass;
                err[k..].fill(stopped);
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
    fn a_coherence_with_no_population_is_still_part_of_the_tail() {
        let x = [C64::ZERO, C64::I, -C64::I, C64::ZERO];
        assert_eq!(tail(&x, 2), 1.0);
        let y = [C64::real(-1.0), C64::ZERO, C64::ZERO, C64::real(0.5)];
        assert_eq!(tail(&y, 2), 1.0);
    }
}
