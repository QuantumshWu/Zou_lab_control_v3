//! The one fixed-point rule of the exact fold (spec `16_refold_paths.md` §3.2–§3.4), shared by the map, every solve
//! of 𝒮 and the dual: x ← g(x) from x = 0, the first step plain, Anderson(5) from the second (Walker–Ni 2011), on to
//! round-off.
//!
//! - From x = 0 the first step is the iteration's first order: the map's second-order fold, a solve's G ⊘ (μ_f − μ_s),
//!   so every solve makes at least two Jacobi steps and its second holds the refill N(Y) (§3.3).
//! - **Converged**: from the second step on, the last change ≤ γ_d·‖x‖ (`units::rounding`, d the sector's
//!   dimension): the iterate at its rounding (`01_principles.md` §3.6, the first of the two allowed stops).
//! - **Not converged** (the node unseparated): an iterate not finite, or no new least change over four whole Anderson
//!   windows, 4·(m + 1) = 24 steps: the span is counted in Anderson(5)'s memory length m + 1 = 6 (the iterates one
//!   least-squares step mixes) -- Anderson's change need not fall every step (its window restarts), and on R4's walks
//!   a converging node reached a new least within four windows while one window was too short (S.status 升级 1).
//! - **Stopped at k steps** (`fold_maps` only): the (k + 1)-th iterate, its error read k against k + 1 (`fixed_point`).
//! - The error it hands over, k against k + 1: the last change relative to x and the ratio c of the last two changes
//!   (`grown`: x·max(1, c/(1 − c))).

use motion_core::{units, Lu, Mat, Work, COMPLEX, C64, MOVED};

/// Anderson's window (spec §3.2: Anderson(5)).
pub(super) const ANDERSON: usize = 5;

/// A converged fixed-point iteration: its iterate, its last change relative to it, the ratio of its last two
/// changes, and its steps.
pub(super) struct Iterated {
    pub x: Vec<C64>,
    pub relative: f64,
    pub ratio: f64,
    pub steps: usize,
}

/// The Frobenius norm of a flat vector. Work: 3 per element (counted by the callers' sums).
pub(super) fn frobenius(x: &[C64]) -> f64 {
    x.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// A converging iteration's error from its last relative change x and its last ratio c: x·max(1, c/(1 − c)),
/// without bound where c ≥ 1 (spec §3.3).
pub(super) fn grown(x: f64, c: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else if c >= 1.0 {
        f64::INFINITY
    } else {
        x * (c / (1.0 - c)).max(1.0)
    }
}

/// The fixed point of x ← g(x) on vectors of `len` from x = 0 by the module's rule, d the sector's dimension (the
/// rounding γ_d), to round-off -- or, with `steps_at_most` Some(k), stopped after k steps where round-off is not
/// reached first (`fold_maps`, `14_step.md` §7 step 4). A stopped iteration makes one more plain step x_{k+1} =
/// g(x_k) and returns it; its error is read k against k + 1: d_k = ‖x_{k+1} − x_k‖ relative to x_{k+1}, the ratio c
/// to the k-th step's change (for k = 1 that is q̂ = ‖X̃₂ − X̃₁‖/‖X̃₁‖, `16_refold_paths.md` §7.4), booked as
/// d_k·max(1, c/(1 − c)) -- no less than x_{k+1}'s true error Σ_{j≥k+1} d_j ≈ d_k·c/(1 − c) (§3.2, §7.4).
/// `g` returns its value and counted work. None where the iteration does not converge. Work: g's and Anderson's (and
/// the reading's one g), added to `work`.
pub(super) fn fixed_point(
    len: usize,
    d: usize,
    steps_at_most: Option<usize>,
    work: &mut Work,
    mut g: impl FnMut(&[C64]) -> (Vec<C64>, Work),
) -> Option<Iterated> {
    debug_assert!(steps_at_most.map_or(true, |k| k >= 1), "at least one step");
    let gamma = units::rounding(d.max(1));
    let mut x = vec![C64::ZERO; len];
    let mut anderson = Anderson::new(ANDERSON);
    let mut last: Option<f64> = None;
    let (mut least, mut since, mut steps) = (f64::INFINITY, 0usize, 0usize);
    loop {
        let (gx, w) = g(&x);
        *work += w;
        let (next, w) = anderson.next(&x, &gx);
        *work += w;
        let mut change2 = 0.0;
        for (a, b) in next.iter().zip(&x) {
            change2 += (*a - *b).norm_sqr();
        }
        let change = change2.sqrt();
        *work += Work((MOVED + 3.0) * len as f64);
        if !change.is_finite() {
            return None;
        }
        let ratio = match last {
            Some(l) if l > 0.0 => change / l,
            _ => 0.0,
        };
        x = next;
        steps += 1;
        if change < least {
            (least, since) = (change, 0);
        } else {
            since += 1;
        }
        let size = frobenius(&x);
        *work += Work(3.0 * len as f64);
        if steps >= 2 && change <= gamma * size {
            let relative = if size > 0.0 { change / size } else { 0.0 };
            let ratio = if change == 0.0 { 0.0 } else { ratio };
            return Some(Iterated { x, relative, ratio, steps });
        }
        if steps_at_most == Some(steps) {
            // k against k + 1: one more plain step, taken; its change d_k booked.
            let (probe, w) = g(&x);
            *work += w;
            let mut next2 = 0.0;
            for (a, b) in probe.iter().zip(&x) {
                next2 += (*a - *b).norm_sqr();
            }
            let next = next2.sqrt();
            *work += Work((MOVED + 3.0) * len as f64);
            if !next.is_finite() {
                return None;
            }
            let made = frobenius(&probe);
            *work += Work(3.0 * len as f64);
            let relative = if made > 0.0 { next / made } else { 0.0 };
            let ratio = if change > 0.0 { next / change } else { 0.0 };
            return Some(Iterated { x: probe, relative, ratio, steps: steps + 1 });
        }
        if since >= 4 * (ANDERSON + 1) {
            return None;
        }
        last = Some(change);
    }
}

/// Anderson(m)'s mixing of a fixed-point iteration (Walker–Ni 2011): the last m + 1 iterates and their residuals
/// g(x) − x; the next iterate the least-squares combination of the last m differences, by its normal equations.
struct Anderson {
    m: usize,
    xs: Vec<Vec<C64>>,
    rs: Vec<Vec<C64>>,
}

impl Anderson {
    fn new(m: usize) -> Anderson {
        Anderson { m, xs: Vec::new(), rs: Vec::new() }
    }

    /// The next iterate from x and g(x): plain g(x) where no difference is held yet (the first step) or the normal
    /// equations are singular (the window then restarts). Work: the differences, the Gram matrix k²·len and the k × k
    /// solve, counted.
    fn next(&mut self, x: &[C64], g: &[C64]) -> (Vec<C64>, Work) {
        let n = x.len();
        let mut work = Work(MOVED * 2.0 * n as f64);
        self.xs.push(x.to_vec());
        self.rs.push((0..n).map(|i| g[i] - x[i]).collect());
        if self.xs.len() > self.m + 1 {
            self.xs.remove(0);
            self.rs.remove(0);
        }
        let k = self.xs.len() - 1;
        if k == 0 {
            return (g.to_vec(), work);
        }
        let dr: Vec<Vec<C64>> = (0..k).map(|j| (0..n).map(|i| self.rs[j + 1][i] - self.rs[j][i]).collect()).collect();
        let mut a = Mat::zeros(k, k);
        let mut rhs = Mat::zeros(k, 1);
        for p in 0..k {
            for q in 0..k {
                let mut s = C64::ZERO;
                for (u, v) in dr[p].iter().zip(&dr[q]) {
                    s = s.mul_add(u.conj(), *v);
                }
                a[(p, q)] = s;
            }
            let mut s = C64::ZERO;
            for (u, v) in dr[p].iter().zip(&self.rs[k]) {
                s = s.mul_add(u.conj(), *v);
            }
            rhs[(p, 0)] = s;
        }
        work += Work(MOVED * (k * n) as f64 + COMPLEX * ((k * k + k) * n) as f64);
        let gamma = match Lu::factor(&a) {
            Ok((lu, w)) => {
                work += w;
                let (sol, w) = lu.solve(&rhs);
                work += w;
                sol
            }
            Err(_) => {
                self.xs.clear();
                self.rs.clear();
                return (g.to_vec(), work);
            }
        };
        if gamma.data.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            self.xs.clear();
            self.rs.clear();
            return (g.to_vec(), work);
        }
        let out = (0..n)
            .map(|i| {
                let mut v = self.xs[k][i] + self.rs[k][i];
                for j in 0..k {
                    let step = (self.xs[j + 1][i] + self.rs[j + 1][i]) - (self.xs[j][i] + self.rs[j][i]);
                    v = v - step * gamma[(j, 0)];
                }
                v
            })
            .collect();
        work += Work((COMPLEX + 3.0 * MOVED) * (k * n) as f64);
        (out, work)
    }
}
