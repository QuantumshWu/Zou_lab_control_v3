//! Shift-and-invert Arnoldi proposes decaying modes, not physical readings.
//! If Q is its basis, Y the inexact responses at z, and Q†Y s = μs,
//! the proposal is Y s with rate z − 1/μ. Only the defect after recovery
//! of the full field and the entry mismatch can authorize continuation.

use super::graph::Graph;
use super::shift::Shift;
use super::{traceless, Continuation, Mode, Roundoff};
use super::super::{Average, Mat, C64, UNIT_ROUNDOFF};
use motion_core::{eig_no_kappa, Vector};
use rayon::prelude::*;

pub(in crate::average) struct Search {
    pub width: f64,
    pub budget: f64,
    pub duration: f64,
    pub support: usize,
    /// Solves on a trial element paid for by the forecast of remaining panel work. Every
    /// search of the transient draws on it: what earlier searches spent is spent.
    pub capacity: usize,
    /// The unspent tolerance the caller checks a match against.
    pub accept: f64,
}

impl Search {
    /// Start at zero, then recenter on the strongest unexplained ground
    /// coherence. A band that exceeds the credit left stops the search where it
    /// is, until the work forecast pays for it.
    /// A shift places a rate only to Re(pole) times the relative error of its
    /// solves and its Arnoldi step, and a mode carries that error over the
    /// whole remaining window: rates far slower than the shift crowd at its
    /// origin. Where the modes of the matching time do not fit within the
    /// unspent tolerance, search again on the slower time scales, a decade at
    /// a time, up to that window.
    /// A search that ends without a match leaves modes too inexact for the
    /// tolerance or a part none of them explains. The next one starts over
    /// from the state of its own matching time, with twice the Arnoldi steps
    /// at every shift, and replaces the modes.
    pub fn extend(&self, result: &mut Continuation, av: &mut Average, x: &[C64], t: f64) {
        if av.landed.is_empty() {
            return;
        }
        let frequencies = landed_frequencies(av, &av.diagonal());
        if result.needed == 0 {
            // Before any shift has quoted its trial space, price the first
            // band's Arnoldi steps on its landed dyads on every harmonic cell.
            let (rank, count) = self.band(&frequencies, &av.lattice.omega, C64::real(t.recip()), result.rounds);
            result.needed = av.lattice.coordinates.len().saturating_mul(rank).saturating_mul(count);
        }
        if result.spent.saturating_add(result.needed) > self.capacity {
            return;
        }
        let start = match result.resume.take() {
            Some(scale) => scale.max(t),
            None => {
                result.modes.clear();
                t
            }
        };
        result.resume = self.ladder(result, av, x, t, start, &frequencies);
        if result.resume.is_none() {
            result.rounds += 1;
        }
    }

    /// The landed dyads within the drive bandwidth of a frequency, and the
    /// Arnoldi steps of a shift there. One half-doubling of headroom beyond
    /// those dyads, and another direction for a dyad that also has a resonant
    /// copy on a displaced cell within one pole width. Each search that ended
    /// without a match doubles the steps.
    fn band(&self, frequencies: &[(usize, f64)], omega: &[f64], pole: C64, rounds: u32) -> (usize, usize) {
        let mut rank = 0;
        let mut copies = 0;
        let frequency = -pole.im;
        for &(_, f) in frequencies {
            let gap = (f - frequency).abs();
            if gap <= self.width {
                rank += 1;
                if gap > pole.re && omega.iter().any(|&w| (gap - w).abs() <= pole.re) {
                    copies += 1;
                }
            }
        }
        let factor = 1usize.checked_shl(rounds).unwrap_or(usize::MAX);
        (rank, ((std::f64::consts::SQRT_2 * rank as f64).ceil() as usize + copies).saturating_mul(factor))
    }

    /// The time scale to resume at, if the credit ran out.
    fn ladder(&self, result: &mut Continuation, av: &mut Average, x: &[C64], t: f64, mut scale: f64, frequencies: &[(usize, f64)]) -> Option<f64> {
        let n = av.n;
        let graph = Graph::new(av, self.support);
        let mut error = f64::INFINITY;
        loop {
            let mut visited = Vec::<f64>::new();
            let mut frequency = 0.0;
            let mut seed = x.to_vec();
            loop {
                let pole = C64::new(scale.recip(), -frequency);
                let (rank, count) = self.band(frequencies, &graph.omega, pole, result.rounds);
                traceless(&mut seed, n);
                let size = seed.norm();
                if !(size > 0.0 && size.is_finite()) {
                    return None;
                }
                let relative = (self.budget / size).min(1.0);
                if rank != 0 {
                    // Credit is priced per solve on a trial element, and every
                    // Arnoldi step is one solve on the whole trial space.
                    let credit = (self.capacity - result.spent) / count;
                    match Shift::new(&graph, &av.landed, pole, self, relative, credit) {
                        Ok(op) => {
                            // A Krylov space cannot exceed the trial space.
                            let steps = count.min(op.len());
                            result.needed = op.len().saturating_mul(steps);
                            result.spent += result.needed;
                            if let Some(modes) = self.expand(av, pole, &op, &seed, steps, t, relative) {
                                result.modes.extend(modes);
                            }
                        }
                        Err(needed) if needed > credit => {
                            result.needed = needed.saturating_mul(count);
                            return Some(scale);
                        }
                        Err(_) => {}
                    }
                }
                if let Some(fit) = result.fit(t, x, n) {
                    if fit.error <= self.budget {
                        return None;
                    }
                    error = fit.error;
                    seed = fit.missed;
                }
                // An empty first band can be physical, e.g. a purely rotating
                // coherence. It must not prevent a shift at its own frequency.
                visited.push(frequency);
                let next = frequencies.iter().filter(|(_, f)| visited.iter().all(|w| (f - w).abs() > self.width))
                    .max_by(|(i, _), (j, _)| seed[*i].norm_sqr().total_cmp(&seed[*j].norm_sqr()));
                let Some(&(i, f)) = next else { break };
                if n as f64 * seed[i].abs() < self.budget {
                    break;
                }
                frequency = f;
            }
            if error <= self.accept || scale >= self.duration {
                return None;
            }
            scale = (10.0 * scale).min(self.duration);
        }
    }

    fn expand(&self, av: &mut Average, pole: C64, op: &Shift, seed: &[C64], count: usize, t: f64, relative: f64) -> Option<Vec<Mode>> {
        let mut basis = vec![op.seed(seed)?];
        let mut responses = Vec::new();
        let mut h = Mat::zeros(count, count);
        let mut beta = 0.0;
        for j in 0..count {
            let Some(mut q) = op.solve(av, &basis[j]) else { break };
            responses.push(q.clone());
            for (i, c) in q.orthogonalize(&basis).into_iter().enumerate() {
                h[(i, j)] = c;
            }
            beta = q.norm();
            if j + 1 == count || !(beta > UNIT_ROUNDOFF.sqrt() * responses[j].norm()) {
                break;
            }
            h[(j + 1, j)] = C64::real(beta);
            q.scale(beta.recip());
            basis.push(q);
        }
        let m = responses.len();
        if m == 0 {
            return None;
        }
        if m < count {
            let mut small = Mat::zeros(m, m);
            for i in 0..m {
                small.data[i * m..(i + 1) * m].copy_from_slice(&h.data[i * count..i * count + m]);
            }
            h = small;
        }
        let eig = eig_no_kappa(&h).ok()?.0;
        let mut proposals: Vec<_> = (0..m).into_par_iter().filter_map(|i| {
            let mu = eig.values[i];
            let rate = pole - C64::ONE / mu;
            // For a real shift a conjugate pair gives the same two real
            // directions. Keep both near the real axis. The last Arnoldi
            // coefficient screens poor Ritz vectors before expensive recovery.
            if pole.im == 0.0 && rate.im < -UNIT_ROUNDOFF.sqrt() * (1.0 + rate.abs()) {
                return None;
            }
            let predicted = beta * eig.right[(m - 1, i)].abs() / mu.norm_sqr();
            if !(predicted <= (-rate.re).max(self.duration.recip())) {
                return None;
            }
            let mut v = vec![C64::ZERO; responses[0].len()];
            for (j, y) in responses.iter().enumerate() {
                v.axpy(eig.right[(j, i)], y);
            }
            Some((predicted, rate, v))
        }).collect();
        // A shift of a harmonic eigenvector changes its eigenvalue by
        // iω, without adding a new physical trajectory. Prefer the lower
        // predicted residual, then look for a new matrix direction. Even
        // nearly equal frequencies are never identified in the equation.
        proposals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let phases: Vec<_> = av.lattice.omega.iter().map(|f| C64::cis(-f * t)).collect();
        let mut span = Vec::new();
        proposals.retain(|(_, _, v)| {
            let mut sig = op.signature(v, &phases);
            let norm = sig.norm();
            sig.orthogonalize(&span);
            let add = sig.norm();
            if !(add > relative.sqrt() * norm) {
                return false;
            }
            sig.scale(add.recip());
            span.push(sig);
            true
        });
        let fields: Vec<_> = proposals.par_iter().map(|(_, rate, v)| op.lift(v, *rate)).collect();
        let roundoff = Roundoff::of(av);
        Some(fields.into_iter().filter_map(|v| Mode::new(av, v, false, self.duration, &roundoff)).collect())
    }
}

/// Each landed dyad and the modulus of its free frequency.
fn landed_frequencies(av: &Average, energy: &[C64]) -> Vec<(usize, f64)> {
    let n = av.n;
    av.landed.iter().flat_map(|&i| av.landed.iter().map(move |&j| (i, j)))
        .map(|(i, j)| (i * n + j, (energy[i].re - energy[j].re).abs())).collect()
}
