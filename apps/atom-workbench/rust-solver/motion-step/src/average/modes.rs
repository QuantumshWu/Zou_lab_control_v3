//! A verified continuation of the held transient by a decaying harmonic mode.
//!
//! A window of accepted density matrices suggests a *shift*, never a population.
//! One inverse iteration of the lifted generator at this shift supplies a trial
//! field V. The check uses A on the whole field, including the harmonics reached
//! outside the trial support. No spectral gap, normality or uniqueness is needed.
//!
//! For λ < 0 let D = A V − λ V. The physical continuation from time t₀ is
//! Herm(a exp(λs) E_{t₀+s} V), where E_t multiplies each block by its phase and
//! sums. Its defect in the original equation is −a exp(λs) Herm(E_{t₀+s} D).
//! By variation of constants, positivity and trace preservation, any population
//! error is bounded by the initial mismatch plus
//! |a| Σ_h tail(D_h) ∫₀ˢ exp(λu) du. A phase cannot change a block's row norms,
//! so use the modulus of its complex trace as well. Charge the infinite-time
//! integral to every later sample, plus a rounding estimate. If it exceeds the tail
//! allowance, keep resolving the transient with the same collocation equations.

use super::{coarse::Couplings, transient::tail, Average, C64, KERNEL_TOLERANCE};
use motion_core::Vector;

/// A running least-squares fit to the log norm of the diagonal of the
/// correction, and the corresponding average of the normalized full matrices.
pub(super) struct Observation {
    n: usize,
    sum: Vec<C64>,
    count: f64,
    mean_time: f64,
    mean_log: f64,
    spread: f64,
    covariance: f64,
}

impl Observation {
    pub(super) fn new(n: usize) -> Self {
        Self { n, sum: vec![C64::ZERO; n * n], count: 0.0, mean_time: 0.0, mean_log: 0.0, spread: 0.0, covariance: 0.0 }
    }

    pub(super) fn observe(&mut self, t: f64, x: &[C64]) {
        let size = (0..self.n).map(|i| x[i * (self.n + 1)].re.powi(2)).sum::<f64>().sqrt();
        if !(size > 0.0) {
            return;
        }
        for (v, z) in self.sum.iter_mut().zip(x) {
            *v += z.scale(1.0 / size);
        }
        let log = size.ln();
        let dt = t - self.mean_time;
        self.count += 1.0;
        self.mean_time += dt / self.count;
        self.mean_log += (log - self.mean_log) / self.count;
        self.spread += dt * (t - self.mean_time);
        self.covariance += dt * (log - self.mean_log);
    }

    /// Decide whether to spend work on a candidate. Compare an estimate of the
    /// remaining stage evaluations with a full field solve at the work observed
    /// earlier. Count each registered block, each drive and both the generator
    /// and preconditioner sweeps. These counts only schedule an attempt.
    pub(super) fn propose(&self, av: &Average, bound: f64, target: f64, duration: f64, stages_per_us: f64) -> bool {
        if self.spread <= 0.0 {
            return false;
        }
        let rate = -self.covariance / self.spread;
        if !(rate > 0.0 && rate.is_finite()) {
            return false;
        }
        let span = duration.min((bound / target).ln() / rate);
        let work = 2.0 * av.lattice.coordinates.len() as f64 * av.inner as f64 * (av.slots.len() + 1) as f64;
        span * stages_per_us > work
    }

    pub(super) fn extract(mut self, av: &mut Average, links: Option<&Couplings>, support: usize) -> Option<Mode> {
        let shift = self.covariance / self.spread;
        if !(shift < 0.0 && shift.is_finite()) {
            return None;
        }
        // The conserved scalar part must not seed a relaxation mode.
        let n = self.n;
        let tr = (0..n).fold(C64::ZERO, |s, i| s + self.sum[i * n + i]).scale(1.0 / n as f64);
        for i in 0..n {
            self.sum[i * n + i] -= tr;
        }
        let norm = self.sum.norm();
        if !(norm > 0.0 && norm.is_finite()) {
            return None;
        }
        self.sum.scale(1.0 / norm);
        let mut v = if let Some(links) = links {
            let mut radius = support;
            // The negative shift may hit a pole. In that case abandon just this trial.
            let seed = vec![self.sum];
            links.solve(av, shift, &seed, KERNEL_TOLERANCE.powi(2), &mut radius, false).ok()?.0
        } else {
            let lu = if av.landed.is_empty() { None } else { Some(av.factor(shift, 0).ok()?) };
            vec![av.own_block(shift, 0, lu.as_ref(), &self.sum)]
        };
        let norm = v.norm();
        if !(norm > 0.0 && norm.is_finite()) {
            return None;
        }
        v.scale(1.0 / norm);
        let mut residual = av.apply(&v);
        let lambda = v.dot(&residual).re;
        if !(lambda < 0.0 && lambda.is_finite()) {
            return None;
        }
        residual.axpy(C64::real(-lambda), &v);
        let mass = |b: &[C64]| {
            let tr = (0..n).fold(C64::ZERO, |s, i| s + b[i * n + i]);
            tail(b, n) + 0.5 * (tr.abs() - tr.re.abs())
        };
        let defect: f64 = residual.iter().filter(|b| !b.is_empty()).map(|b| mass(b)).sum();
        let scale: f64 = v.iter().filter(|b| !b.is_empty()).map(|b| mass(b)).sum();
        let (fixed, slope) = rounding_debt(av, &v, -lambda);
        let debt = defect / -lambda + fixed;
        if !debt.is_finite() || !slope.is_finite() || !(debt < scale) {
            return None;
        }
        let harmonics = av.lattice.omega.iter().copied().zip(v).filter(|(_, b)| !b.is_empty()).collect();
        Some(Mode { harmonics, lambda, debt, slope, scale })
    }
}

/// Account for floating-point evaluation in addition to the exact-arithmetic
/// defect bound. A newly reached frequency is stored on its first lattice path.
/// Another path can differ by a rounding error δ. Bound its phase slip by
/// |δ| (t + s), whose mean under the exponential envelope is |δ| (t + 1/γ).
/// The returned pair is a constant and the coefficient of the start time.
fn rounding_debt(av: &Average, field: &[Vec<C64>], gamma: f64) -> (f64, f64) {
    use super::Rows;
    use motion_core::units::rounding;
    let lattice = &av.lattice;
    let n = av.n;
    let norm = |m: &Rows| m.rows.iter().flatten().map(|(_, z)| z.norm_sqr()).sum::<f64>().sqrt();
    let mut weights = vec![0.0; lattice.moves.len()];
    weights[0] = 2.0 * norm(&av.rest);
    for (plus, minus, g) in &av.slots {
        let w = norm(g);
        weights[*plus] += w;
        weights[*minus] += w;
    }
    let mut products = 2 * n * (1 + av.slots.len());
    for (move_id, terms) in &av.jumps {
        weights[*move_id] += terms.iter().map(|t| t.2.norm_sqr()).sum::<f64>().sqrt();
        products += terms.chunk_by(|a, b| a.0 == b.0).map(|r| r.len()).max().unwrap_or(0);
    }
    let scale = weights.iter().sum::<f64>();
    let mut fixed = 0.0;
    let mut slope = 0.0;
    let mut mass = 0.0;
    for (i, block) in field.iter().enumerate().filter(|(_, b)| !b.is_empty()) {
        let w = lattice.omega[i];
        let size = (n as f64).sqrt() * block.norm();
        mass += size;
        // Eight real operations per complex multiply-add, plus the
        // diagonal frequency and the final residual subtraction.
        fixed += size * rounding(8 * (products + 2)) * (scale + w.abs() + gamma) / gamma;
        let mut slip = 0.0;
        for (d, &weight) in weights.iter().enumerate().skip(1).filter(|(_, z)| **z != 0.0) {
            let j = lattice.next[i][d].expect("the full generator reached this neighbour");
            let sum = w + lattice.moves[d].1;
            let delta = (sum - lattice.omega[j]).abs() + rounding(1) * sum.abs();
            slip += weight * delta;
        }
        slope += size * (slip / gamma + rounding(2) * w.abs());
    }
    // Reconstruct the state at entry and its populations at the samples.
    fixed += 2.0 * mass * rounding(8 * (field.len() + 1)) + slope / gamma;
    (fixed, slope)
}

pub(super) struct Mode {
    harmonics: Vec<(f64, Vec<C64>)>,
    lambda: f64,
    debt: f64,
    slope: f64,
    scale: f64,
}

pub(super) struct Match {
    amplitude: f64,
    pub(super) time: f64,
    pub(super) error: f64,
}

impl Mode {
    /// Fit a single real amplitude to the current density. Validate the full
    /// Hermitian matrix, including every coherence, before accepting the fit.
    pub(super) fn check(&self, t: f64, x: &[C64], n: usize, budget: f64) -> Option<Match> {
        // The triangle inequality rules out every amplitude when the
        // budget cannot cover even the least possible mismatch plus debt.
        let debt = self.debt + self.slope * t;
        if tail(x, n) * debt.min(self.scale) > budget * self.scale {
            return None;
        }
        let mut direction = vec![C64::ZERO; x.len()];
        for (omega, block) in &self.harmonics {
            direction.axpy(C64::cis(-omega * t), block);
        }
        for i in 0..n {
            for j in 0..=i {
                let z = (direction[i * n + j] + direction[j * n + i].conj()).scale(0.5);
                direction[i * n + j] = z;
                direction[j * n + i] = z.conj();
            }
        }
        let mut residue = x.to_vec();
        let amplitude = direction.dot(&residue).re / direction.dot(&direction).re;
        if !amplitude.is_finite() {
            return None;
        }
        residue.axpy(C64::real(-amplitude), &direction);
        let error = tail(&residue, n) + amplitude.abs() * debt;
        (error <= budget).then_some(Match { time: t, amplitude, error })
    }

    pub(super) fn add(&self, fit: &Match, times: &[f64], rows: &mut [Vec<f64>]) {
        for (&t, row) in times.iter().zip(rows) {
            let a = fit.amplitude * (self.lambda * (t - fit.time)).exp();
            let n = row.len();
            for (omega, block) in &self.harmonics {
                let z = C64::cis(-omega * t).scale(a);
                for (i, p) in row.iter_mut().enumerate() {
                    *p += (z * block[i * (n + 1)]).re;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Mode {
        let v = vec![C64::real(0.5), C64::ZERO, C64::ZERO, C64::real(-0.5)];
        Mode { harmonics: vec![(1.0, v)], lambda: -0.5, debt: 0.0, slope: 0.0, scale: 0.5 }
    }


    #[test]
    fn observations_find_decay_even_with_a_rotating_coherence() {
        let mut sample = Observation::new(2);
        for t in [0.0, 0.5, 1.0, 2.0, 5.0] {
            let a = f64::exp(-0.25 * t);
            let z = C64::cis(3.0 * t).scale(a);
            sample.observe(t, &[C64::real(a), z, z.conj(), C64::real(-a)]);
        }
        assert!((sample.covariance / sample.spread + 0.25).abs() < 1e-13);
    }

    #[test]
    fn cancellation_does_not_validate_a_zero_profile() {
        let mut mode = example();
        mode.harmonics.push((0.0, mode.harmonics[0].1.iter().map(|v| -*v).collect()));
        assert!(mode.check(0.0, &mode.harmonics[0].1, 2, KERNEL_TOLERANCE).is_none());
    }

    #[test]
    fn absolute_phase_and_time_since_matching_have_different_origins() {
        let mode = example();
        let t = std::f64::consts::PI;
        let x = [C64::real(-0.25), C64::ZERO, C64::ZERO, C64::real(0.25)];
        let fit = mode.check(t, &x, 2, 1e-12).unwrap();
        let mut rows = vec![vec![0.5, 0.5]; 3];
        mode.add(&fit, &[t, t * 1.5, t * 2.0], &mut rows);
        for (row, correction) in rows.iter().zip([-0.25, 0.0, 0.25 * (-0.5 * t).exp()]) {
            assert!((row[0] - (0.5 + correction)).abs() < 1e-12);
            assert!((row[1] - (0.5 - correction)).abs() < 1e-12);
        }
    }

    #[test]
    fn matched_populations_do_not_excuse_coherence_or_continuation_defect() {
        let mut mode = example();
        let mut x = mode.harmonics[0].1.clone();
        let budget = KERNEL_TOLERANCE;
        assert!(mode.check(0.0, &x, 2, budget).is_some());
        mode.debt = 2.0 * budget;
        assert!(mode.check(0.0, &x, 2, budget).is_none());
        mode.debt = 0.0;
        x[1] = C64::I.scale(2.0 * budget);
        x[2] = x[1].conj();
        assert!(mode.check(0.0, &x, 2, budget).is_none());
    }
}
