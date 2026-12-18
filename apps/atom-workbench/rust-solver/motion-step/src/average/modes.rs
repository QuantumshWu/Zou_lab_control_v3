//! Verified continuation of a held transient in the original harmonic equation.
//!
//! A window proposes one or more modes. For each proposal compute D = A V − λ V,
//! including the neighbours beyond the trial support. At time t₀+s its contribution
//! is Herm(a exp(λs) E_{t₀+s} V), with defect −Herm(a exp(λs) E_{t₀+s} D).
//! For Re λ ≤ 0 and remaining duration L, ∫₀ᴸ |exp(λs)| ds ≤ min(L, 1/−Re λ).
//! Variation of constants and trace-norm contraction therefore bound the error of
//! every population by the full initial mismatch plus the sum of |a| times these
//! integrals times Σ_h tail(D_h), and rounding. Use a complex trace modulus before
//! evaluation at the scene's phase. This argument needs neither a spectral gap nor
//! an assumption about the number of stationary states.

mod graph;
mod shift;
mod subspace;

pub(super) use subspace::Search;

use super::{coarse::Couplings, transient::tail, Average, Field, Lu, Mat, C64, KERNEL_TOLERANCE, UNIT_ROUNDOFF};
use motion_core::Vector;
use rayon::prelude::*;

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

    /// Forecast only. A coherence can rotate with an almost constant diagonal.
    /// A missing or steep slope must not veto trying a continuation after the
    /// integrator has already spent comparable work on the accepted path.
    pub(super) fn span(&self, elapsed: f64, bound: f64, target: f64, remaining: f64) -> f64 {
        let rate = -self.covariance / self.spread;
        let forecast = if rate > 0.0 && rate.is_finite() {
            (bound / target).ln() / rate
        } else if rate.is_finite() {
            // A measured slope that shows no decay forecasts the rest of the window: the forecast
            // grows without bound as a measured rate falls to zero, and a flat or rising norm
            // must not forecast less than the slowest decay does.
            f64::INFINITY
        } else {
            0.0
        };
        remaining.min(elapsed.max(forecast))
    }

    /// When only one solve is worthwhile, the observed decay itself supplies
    /// the shift. A resonant or otherwise bad solve discards just the proposal.
    pub(super) fn extract(mut self, av: &mut Average, links: Option<&Couplings>, support: usize, duration: f64) -> Option<Mode> {
        let shift = self.covariance / self.spread;
        if !(shift < 0.0 && shift.is_finite()) {
            return None;
        }
        traceless(&mut self.sum, self.n);
        let norm = self.sum.norm();
        if !(norm > 0.0 && norm.is_finite()) {
            return None;
        }
        self.sum.scale(1.0 / norm);
        let v = if let Some(links) = links {
            let mut radius = support;
            links.solve(av, shift, &vec![self.sum], KERNEL_TOLERANCE.powi(2), &mut radius, false).ok()?.0
        } else {
            let lu = if av.landed.is_empty() { None } else { Some(av.factor(shift, 0).ok()?) };
            vec![av.own_block(shift, 0, lu.as_ref(), &self.sum)]
        };
        let round = Roundoff::of(av);
        Mode::new(av, v, true, duration, &round)
    }
}

/// Keep the conserved scalar out of the search. Any part needed at a readout
/// still has to pass the full matrix mismatch check.
fn traceless(x: &mut [C64], n: usize) {
    let tr = (0..n).fold(C64::ZERO, |s, i| s + x[i * (n + 1)]).scale(1.0 / n as f64);
    for i in 0..n {
        x[i * (n + 1)] -= tr;
    }
}

fn hermitian(x: &mut [C64], n: usize) {
    for i in 0..n {
        for j in 0..=i {
            let z = (x[i * n + j] + x[j * n + i].conj()).scale(0.5);
            x[i * n + j] = z;
            x[j * n + i] = z.conj();
        }
    }
}

pub(super) struct Mode {
    harmonics: Vec<(f64, Vec<C64>)>,
    lambda: C64,
    debt: f64,
    slope: f64,
    scale: f64,
}

impl Mode {
    /// Choose a non-growing rate, then check the actual proposal, including
    /// any projection of its rate. Duration covers every later matching time.
    fn new(av: &mut Average, mut v: Field, real: bool, duration: f64, roundoff: &Roundoff) -> Option<Self> {
        let n = av.n;
        let norm = v.norm();
        if !(norm > 0.0 && norm.is_finite()) {
            return None;
        }
        v.scale(1.0 / norm);
        let mut residual = av.apply(&v);
        let rate = v.dot(&residual);
        if !(rate.re.is_finite() && rate.im.is_finite()) {
            return None;
        }
        let lambda = C64::new(rate.re.min(0.0), if real { 0.0 } else { rate.im });
        residual.axpy(-lambda, &v);
        let mass = |b: &[C64]| {
            let tr = (0..n).fold(C64::ZERO, |s, i| s + b[i * (n + 1)]);
            tail(b, n) + 0.5 * (tr.abs() - tr.re.abs())
        };
        let defect: f64 = residual.iter().filter(|b| !b.is_empty()).map(|b| mass(b)).sum();
        // The entry screen must also cover the adjoint when V is complex.
        let scale: f64 = v.iter().filter(|b| !b.is_empty()).map(|b| (n as f64).sqrt() * b.norm()).sum();
        let gamma = (-lambda.re).max(duration.recip());
        let (fixed, slope) = roundoff.debt(av, &v, lambda, gamma);
        let debt = defect / gamma + fixed;
        if !debt.is_finite() || !slope.is_finite() || !(debt < scale) {
            return None;
        }
        let harmonics = av.lattice.omega.iter().copied().zip(v).filter(|(_, b)| !b.is_empty()).collect();
        Some(Self { harmonics, lambda, debt, slope, scale })
    }

    fn at(&self, t: f64, n: usize) -> Vec<C64> {
        let mut v = vec![C64::ZERO; n * n];
        for (omega, block) in &self.harmonics {
            v.axpy(C64::cis(-omega * t), block);
        }
        v
    }
}

/// Operator weights common to every mode proposed by one shift.
struct Roundoff {
    /// The lattice moves that carry a coupling.
    active: Vec<bool>,
    columns: Vec<f64>,
    all: f64,
}

impl Roundoff {
    fn of(av: &Average) -> Self {
        use motion_core::units::rounding;
        let n = av.n;
        let mut active = vec![false; av.lattice.moves.len()];
        for (plus, minus, g) in &av.slots {
            if g.rows.iter().flatten().any(|(_, z)| z.norm_sqr() > 0.0) {
                active[*plus] = true;
                active[*minus] = true;
            }
        }
        let mut products = 2 * n * (1 + av.slots.len());
        let mut jump = vec![0.0; n * n];
        for (move_id, terms) in &av.jumps {
            for &(_, j, c) in terms {
                jump[j as usize] += c.abs();
            }
            active[*move_id] |= terms.iter().any(|t| t.2.norm_sqr() > 0.0);
            products += terms.chunk_by(|a, b| a.0 == b.0).map(|r| r.len()).max().unwrap_or(0);
        }
        // The stationary products use the diagonal energy difference, so
        // the column bound charges that difference, never a common carrier.
        // The entrywise 1-norm bounds the trace and row-norm sum in tail().
        let mut column = vec![0.0; n];
        for (_, _, g) in &av.slots {
            for &(j, z) in g.rows.iter().flatten() {
                column[j] += z.abs();
            }
        }
        for (i, row) in av.rest.rows.iter().enumerate() {
            for &(j, z) in row {
                if i != j {
                    column[j] += z.abs();
                }
            }
        }
        // Include the two sums forming the diagonal gap and its harmonic shift.
        let all = rounding(8 * (products + 3));
        let weight: Vec<_> = (0..n * n).map(|p| {
            let (i, j) = (p / n, p % n);
            all * (jump[p] + column[i] + column[j] + av.rest.free[p].abs())
        }).collect();
        Self { active, columns: weight, all }
    }

    /// Account for floating-point evaluation in addition to the exact-arithmetic
    /// defect bound. A newly reached frequency is stored on its first lattice path.
    /// Another path can differ by a rounding error δ: an error δ in a frequency of
    /// the lifted generator, which moves a mode's rate by at most |δ| to first
    /// order. Its readout slips by |δ| (t + s), whose weighted mean is at most
    /// |δ| (t + 1/γ). This is an estimate: bounding the mismatched coupling as a
    /// defect over the mode's life charges the coupling over γ more, which is not
    /// what the readout sees.
    /// The returned pair is a constant and the coefficient of the start time.
    fn debt(&self, av: &Average, field: &[Vec<C64>], rate: C64, gamma: f64) -> (f64, f64) {
        use motion_core::units::rounding;
        let (lattice, n) = (&av.lattice, av.n);
        let mut fixed = 0.0;
        let mut slope = 0.0;
        let mut mass = 0.0;
        for (i, block) in field.iter().enumerate().filter(|(_, b)| !b.is_empty()) {
            let w = lattice.omega[i];
            let size = (n as f64).sqrt() * block.norm();
            mass += size;
            // Eight real operations per complex multiply-add, plus the
            // diagonal frequency and the final residual subtraction.
            let diagonal = self.all * (w.abs() + rate.abs());
            fixed += block.iter().zip(&self.columns).map(|(z, &v)| z.norm_sqr().sqrt() * (v + diagonal)).sum::<f64>() / gamma;
            let mut slip = 0.0_f64;
            for d in (1..self.active.len()).filter(|&d| self.active[d]) {
                let j = lattice.next[i][d].expect("the full generator reached this neighbour");
                let sum = w + lattice.moves[d].1;
                slip = slip.max((sum - lattice.omega[j]).abs() + rounding(1) * sum.abs());
            }
            slope += size * (slip + rounding(2) * w.abs());
        }
        // Reconstruct the state at entry and its populations at the samples.
        fixed += 2.0 * mass * rounding(8 * (field.len() + 1)) + (slope + mass * rounding(3) * rate.abs()) / gamma;
        (fixed, slope)
    }
}

/// The proposed modes and the state of their search. A search that runs out of
/// credit stops where it is and resumes there in a later window; one that ends
/// without a match starts over at the next matching time.
#[derive(Default)]
pub(super) struct Continuation {
    pub(super) modes: Vec<Mode>,
    /// Trial elements spent by every search so far, each counted once per round of Arnoldi steps.
    spent: usize,
    /// Trial elements the next search needs at least: the last trial space it built or could not afford.
    needed: usize,
    /// The time scale a search stopped at for want of credit.
    resume: Option<f64>,
    /// Searches that ended without a match.
    rounds: u32,
}

pub(super) struct Match {
    amplitudes: Vec<C64>,
    missed: Vec<C64>,
    pub(super) time: f64,
    pub(super) error: f64,
}

impl Continuation {
    /// No search until the forecast pays for `needed` trial elements.
    pub(super) fn priced(needed: usize) -> Self {
        Self { needed, ..Self::default() }
    }

    /// Real least squares on the Hermitian matrices. Penalising a column by
    /// its debt keeps expensive modes out of the fit. Neither this objective
    /// nor an eigenvalue estimate is an acceptance criterion.
    fn fit(&self, t: f64, x: &[C64], n: usize) -> Option<Match> {
        let dot = |a: &[C64], b: &[C64]| a.iter().zip(b).map(|(u, v)| u.re * v.re + u.im * v.im).sum::<f64>();
        let m = self.modes.len();
        if m == 0 {
            return None;
        }
        let directions: Vec<_> = self.modes.par_iter().map(|wave| {
            let mut a = wave.at(t, n);
            let mut b: Vec<_> = a.iter().map(|&z| C64::I * z).collect();
            hermitian(&mut a, n);
            hermitian(&mut b, n);
            [a, b]
        }).collect();
        let cols: Vec<_> = directions.iter().flatten().collect();
        let k = cols.len();
        let mut gram = Mat::zeros(k, k);
        let mut rhs = Mat::zeros(k, 1);
        gram.data.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
            for (z, v) in row[..=i].iter_mut().zip(&cols) {
                *z = C64::real(dot(cols[i], v));
            }
            let wave = &self.modes[i / 2];
            row[i] += C64::real((wave.debt + wave.slope * t).powi(2) + UNIT_ROUNDOFF * k as f64);
        });
        for i in 0..k {
            for j in 0..i {
                gram[(j, i)] = gram[(i, j)];
            }
            rhs[(i, 0)] = C64::real(dot(cols[i], x));
        }
        let c = Lu::factor(&gram).ok()?.0.solve(&rhs).0;
        let mut amplitudes = Vec::with_capacity(m);
        let mut missed = x.to_vec();
        let mut cost = 0.0;
        for (i, mode) in self.modes.iter().enumerate() {
            let a = C64::new(c[(2 * i, 0)].re, c[(2 * i + 1, 0)].re);
            amplitudes.push(a);
            cost += a.abs() * (mode.debt + mode.slope * t);
            missed.axpy(C64::real(-a.re), &directions[i][0]);
            missed.axpy(C64::real(-a.im), &directions[i][1]);
        }
        // The coefficients may be ill-conditioned. Recheck the actual
        // linear combination and include the additions across modes at
        // entry and at readout, even when large terms cancel.
        let magnitude: f64 = self.modes.iter().zip(&amplitudes).map(|(w, a)| w.scale * a.abs()).sum();
        let terms: usize = self.modes.iter().map(|w| w.harmonics.len()).sum();
        let round = motion_core::units::rounding(8 * (m + terms)) * (1.0 + magnitude);
        let error = tail(&missed, n) + cost + round;
        error.is_finite().then_some(Match { amplitudes, time: t, error, missed })
    }

    /// A match covers the entire remaining propagation. Its bound is charged
    /// once on top of the already integrated prefix, including omitted terms.
    pub(super) fn check(&self, t: f64, x: &[C64], n: usize, spent: f64) -> Option<Match> {
        let budget = KERNEL_TOLERANCE - spent;
        let least = self.modes.iter().map(|w| (w.debt + w.slope * t) / w.scale).fold(1.0, f64::min);
        if self.modes.is_empty() || tail(x, n) * least > budget {
            return None;
        }
        self.fit(t, x, n).filter(|fit| fit.error <= budget)
    }

    pub(super) fn add(&self, fit: &Match, times: &[f64], rows: &mut [Vec<f64>]) {
        rows.par_iter_mut().zip(times).for_each(|(row, &t)| {
            let n = row.len();
            for (mode, &a) in self.modes.iter().zip(&fit.amplitudes) {
                let amplitude = a * mode.lambda.scale(t - fit.time).exp();
                for (omega, block) in &mode.harmonics {
                    let z = amplitude * C64::cis(-omega * t);
                    for (i, p) in row.iter_mut().enumerate() {
                        *p += (z * block[i * (n + 1)]).re;
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Continuation {
        let v = vec![C64::real(0.5), C64::ZERO, C64::ZERO, C64::real(-0.5)];
        Continuation { modes: vec![Mode { harmonics: vec![(1.0, v)], lambda: C64::real(-0.5), debt: 0.0, slope: 0.0, scale: 0.5 }], ..Default::default() }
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
    fn a_norm_that_does_not_decay_forecasts_the_rest_of_the_window() {
        // A slow depump under a beat: the window sees no decay at all. The forecast must not fall below the one a
        // slow decay gives, or the search that would continue the transient is priced as if it were nearly done.
        let (elapsed, bound, target, remaining) = (1.0, 0.5, 1e-5, 1e5);
        for slope in [0.0, 1e-3] {
            let mut sample = Observation::new(1);
            for t in [0.0, 0.25, 0.5, 1.0] {
                sample.observe(t, &[C64::real(0.5 * f64::exp(slope * t))]);
            }
            assert_eq!(sample.span(elapsed, bound, target, remaining), remaining);
        }
        let mut slow = Observation::new(1);
        for t in [0.0, 0.25, 0.5, 1.0] {
            slow.observe(t, &[C64::real(0.5 * f64::exp(-1e-6 * t))]);
        }
        assert_eq!(slow.span(elapsed, bound, target, remaining), remaining);
        // One observation measures no slope: the forecast stays the work already spent.
        let mut once = Observation::new(1);
        once.observe(1.0, &[C64::real(0.5)]);
        assert_eq!(once.span(elapsed, bound, target, remaining), elapsed);
    }

    #[test]
    fn cancellation_does_not_validate_a_zero_profile() {
        let mut mode = example();
        let opposite = mode.modes[0].harmonics[0].1.iter().map(|v| -*v).collect();
        mode.modes[0].harmonics.push((0.0, opposite));
        assert!(mode.check(0.0, &mode.modes[0].harmonics[0].1, 2, 0.0).is_none());
    }

    #[test]
    fn absolute_phase_and_time_since_matching_have_different_origins() {
        let mode = example();
        let t = std::f64::consts::PI;
        let x = [C64::real(-0.25), C64::ZERO, C64::ZERO, C64::real(0.25)];
        let fit = mode.check(t, &x, 2, KERNEL_TOLERANCE - 1e-12).unwrap();
        let mut rows = vec![vec![0.5, 0.5]; 3];
        mode.add(&fit, &[t, t * 1.5, t * 2.0], &mut rows);
        for (row, correction) in rows.iter().zip([-0.25, 0.0, 0.25 * (-0.5 * t).exp()]) {
            assert!((row[0] - (0.5 + correction)).abs() < 1e-12);
            assert!((row[1] - (0.5 - correction)).abs() < 1e-12);
        }
    }

    #[test]
    fn a_verified_tail_spends_the_unused_tolerance_only_once() {
        let mut family = example();
        let x = family.modes[0].harmonics[0].1.clone();
        // More than a single window, but affordable at an early match.
        let window = KERNEL_TOLERANCE / 22.0;
        family.modes[0].debt = 2.0 * window;
        let fit = family.check(0.0, &x, 2, window).unwrap();
        assert!(fit.error > window && window + fit.error <= KERNEL_TOLERANCE);
        // The very same proposal must fail after a more expensive prefix.
        assert!(family.check(0.0, &x, 2, KERNEL_TOLERANCE - window).is_none());
        assert!(family.check(0.0, &x, 2, KERNEL_TOLERANCE).is_none());
    }

    #[test]
    fn matched_populations_do_not_excuse_coherence_or_continuation_defect() {
        let mut mode = example();
        let mut x = mode.modes[0].harmonics[0].1.clone();
        let budget = KERNEL_TOLERANCE;
        assert!(mode.check(0.0, &x, 2, 0.0).is_some());
        mode.modes[0].debt = 2.0 * budget;
        assert!(mode.check(0.0, &x, 2, 0.0).is_none());
        mode.modes[0].debt = 0.0;
        x[1] = C64::I.scale(2.0 * budget);
        x[2] = x[1].conj();
        assert!(mode.check(0.0, &x, 2, 0.0).is_none());
    }

    fn driven() -> Average {
        use super::super::{Lattice, Rows};
        let mut lattice = Lattice::new(&[0]);
        let plus = lattice.a_move(vec![1], 7.0);
        let minus = lattice.a_move(vec![-1], -7.0);
        let rows = |data: [C64; 4]| Rows::of(&data, &[true, false]);
        let zero = C64::ZERO;
        let z = C64::new(0.6, 0.8);
        let jumps = vec![(0, vec![(0, 3, C64::ONE)])];
        // A rotating Hermitian drive and one decay from state 1 to 0.
        Average {
            n: 2, lattice, rest: Rows::rest(&[zero, zero, zero, C64::new(2.0, -0.5)], &[true, false]),
            slots: vec![(plus, minus, rows([zero, z, zero, zero])), (minus, plus, rows([zero, zero, z.conj(), zero]))],
            search_jumps: vec![jumps[0].1.clone()], jumps, landed: vec![0],
            rates: vec![], lambda: vec![], u: vec![], v: Mat::identity(2), w: Mat::identity(2),
            v_adjoint: Mat::identity(2), w_adjoint: Mat::identity(2), factors: Default::default(), inner: 0,
        }
    }

    #[test]
    fn trial_coordinates_follow_the_full_operator_in_both_directions() {
        let mut av = driven();
        let graph = graph::Graph::new(&mut av, 0);
        assert_eq!(graph.omega.len(), 3);
        let pole = C64::new(0.7, -1.1);
        let free = graph.diagonal(pole);
        let v: Vec<_> = (0..free.len()).map(|i| C64::new(i as f64 / 9.0, (i % 3) as f64 - 0.5)).collect();
        let field = v.chunks_exact(4).map(<[C64]>::to_vec).collect();
        let image = av.apply(&field);
        for i in 0..v.len() {
            let value = graph.incoming(i).fold(free[i] * v[i], |s, (j, z, _)| s + z * v[j]);
            let expected = pole * v[i] - image[i / 4][i % 4];
            assert!((value - expected).abs() <= 1.0e-13, "component {i}");
        }
        let gain: Vec<_> = free.iter().map(|z| z.abs().recip()).collect();
        let from = graph.weights(&[0], &gain, true, 0.0);
        let to = graph.weights(&[0], &gain, false, 0.0);
        assert!(from.iter().skip(4).any(|&a| a > 0.0));
        assert!(to[3] > 0.0, "the jump returns to the observed state");
    }

    #[test]
    fn unresolved_rotation_is_charged_even_when_its_population_derivative_is_zero() {
        let mut av = driven();
        let x = vec![C64::ONE, C64::ZERO, C64::ZERO, C64::ZERO];
        // The zero cell has zero derivative. Its two neighbours have
        // off-diagonal derivatives of modulus 1. Together they cost L.
        let round = Roundoff::of(&av);
        let trial = |av: &mut Average, t| Mode::new(av, vec![x.clone()], false, t, &round).unwrap();
        let short = trial(&mut av, 1e-6);
        assert_eq!(short.lambda, C64::ZERO);
        assert!((1e-6..1.01e-6).contains(&short.debt));
        let long = trial(&mut av, 0.1);
        assert!(long.debt >= 0.1);
        let mode = Continuation { modes: vec![long], ..Default::default() };
        assert!(mode.check(0.0, &x, 2, 0.0).is_none());
    }

    #[test]
    fn a_rotating_coherence_is_observed_without_a_population_slope() {
        let mut sample = Observation::new(2);
        let x = vec![C64::ZERO, C64::I, -C64::I, C64::ZERO];
        sample.observe(0.1, &x);
        assert_eq!(sample.span(2.0, 1.0, KERNEL_TOLERANCE, 8.0), 2.0);
        let mut family = example();
        family.modes.push(Mode {
            harmonics: vec![(2.0, vec![C64::ZERO, C64::ONE, C64::ZERO, C64::ZERO])],
            lambda: C64::new(-0.25, 1.0), debt: 0.0, slope: 0.0, scale: 1.0,
        });
        let fit = family.check(0.0, &x, 2, KERNEL_TOLERANCE - 1e-12).unwrap();
        assert!((fit.amplitudes[1] - C64::I.scale(2.0)).abs() < 1e-12);
        family.modes[1].debt = KERNEL_TOLERANCE;
        assert!(family.check(0.0, &x, 2, 0.0).is_none());
    }

    #[test]
    fn a_trial_over_its_work_estimate_leaves_the_observation_untouched() {
        let mut av = driven();
        let mut candidate = Continuation::default();
        let plan = Search { width: 1.0, budget: 1e-5, duration: 10.0, support: 0, capacity: 0, accept: 1e-5 };
        let x = vec![C64::ONE, C64::ZERO, C64::ZERO, -C64::ONE];
        plan.extend(&mut candidate, &mut av, &x, 1.0);
        // The first band quotes its trial space and the search stops there.
        assert!(candidate.needed > 0 && candidate.spent == 0 && candidate.resume == Some(1.0));
        // A price the forecast cannot pay builds nothing.
        let mut priced = Continuation::priced(1);
        plan.extend(&mut priced, &mut av, &x, 1.0);
        assert!(priced.needed == 1 && priced.resume.is_none());
        assert!(candidate.modes.is_empty());
        assert!(candidate.check(1.0, &x, 2, 0.0).is_none());
    }

    #[test]
    fn a_deferred_search_resumes_once_the_forecast_pays_for_it() {
        let mut av = driven();
        let mut candidate = Continuation::default();
        let x = vec![C64::ONE, C64::ZERO, C64::ZERO, -C64::ONE];
        let short = Search { width: 1.0, budget: 1e-5, duration: 10.0, support: 0, capacity: 0, accept: 1e-5 };
        short.extend(&mut candidate, &mut av, &x, 1.0);
        let needed = candidate.needed;
        // The same forecast does not repeat the trial.
        short.extend(&mut candidate, &mut av, &x, 2.0);
        assert_eq!((candidate.needed, candidate.spent), (needed, 0));
        let long = Search { capacity: usize::MAX, ..short };
        long.extend(&mut candidate, &mut av, &x, 2.0);
        assert!(candidate.spent > 0);
    }

    #[test]
    fn a_shared_energy_cancels_before_multiplication_and_in_the_roundoff_bound() {
        let mut av = driven();
        let x = vec![C64::real(0.6), C64::new(0.1, 0.2), C64::new(0.1, -0.2), C64::real(0.4)];
        let field = vec![x];
        let reference = av.apply(&field);
        let before = Roundoff::of(&av).debt(&av, &field, C64::ZERO, 1.0).0;
        let offset = (1u64 << 38) as f64;
        av.rest = super::super::Rows::rest(&[C64::real(offset), C64::ZERO, C64::ZERO, C64::new(offset + 2.0, -0.5)], &[true, false]);
        let mut shifted = av.apply(&field);
        shifted.axpy(-C64::ONE, &reference);
        let after = Roundoff::of(&av).debt(&av, &field, C64::ZERO, 1.0).0;
        assert_eq!(after, before);
        assert_eq!(shifted.iter().filter(|b| !b.is_empty()).map(|b| tail(b, 2)).sum::<f64>(), 0.0);
    }
}
