//! The one fixed-point rule of the exact fold (spec `16_refold_paths.md` §3.2–§3.4; PLAN_FINAL §3.7 映射与次数),
//! shared by the map, every solve of 𝒮 and the dual: x ← g(x), its first iterate x₁ given in closed form (the
//! iteration's first order from x = 0: the map's second-order fold (−B_F·C_S) ⊘ (μ_f − μ_s), a solve's
//! G ⊘ (μ_f − μ_s) -- no product with a zero matrix), the second plain g(x₁) (so q̂ = ‖x₂ − x₁‖/‖x₁‖ is the plain
//! map's, and every solve's second step holds the refill N(Y)), Anderson(5)'s mixing from the third (Walker–Ni 2011).
//!
//! - **Stop** from the second step on, at the first of: the last ratio of successive changes below `MAP_AGAIN` (the
//!   plan's 0.4, "≥ 0.4 就再映射一次"), the last change at round-off (≤ γ_d·‖x‖, `units::rounding`), or the caller's
//!   count of steps (`fold_maps`). Both the last iterate x_{k+1} and the one before, x_k, are handed back, with what g
//!   made at x_k beside its value (the map's Z_S, so Λ_k comes with no product of its own; the dual's V). The error is
//!   read k against k + 1: d_k = ‖x_{k+1} − x_k‖ relative to x_k, the ratio c to the change before. The map and the
//!   dual take x_k (PLAN_FINAL l.364: the value X̃₁, Λ₁, X̃₂ only for q̂), booked d_k/(1 − max(c, 0.4)) (`before_last`:
//!   the change and the geometric tail beyond it at the stop's bound on the tail's ratio); a solve of 𝒮 takes x_{k+1}, booked d_k·max(1, c/(1 − c)) (`grown`).
//! - **Not converged** (the node unseparated): an iterate not finite, or no new least change over four whole Anderson
//!   windows, 4·(m + 1) = 24 steps: the span is counted in Anderson(5)'s memory length m + 1 = 6 (the iterates one
//!   least-squares step mixes) -- Anderson's change need not fall every step (its window restarts), and on R4's walks
//!   a converging node reached a new least within four windows while one window was too short (S.status 升级 1).

use motion_core::{units, Lu, Mat, Work, COMPLEX, C64, MOVED};

/// Anderson's window (spec §3.2: Anderson(5)).
pub(super) const ANDERSON: usize = 5;

/// The ratio of successive changes past which an iteration maps again (PLAN_FINAL §3.7: "≥ 0.4 就再映射一次"): at
/// 0.4 the next step's error q/(1 − q) of the last change reaches two thirds of it.
pub(super) const MAP_AGAIN: f64 = 0.4;

/// A stopped fixed-point iteration: its last iterate x_{k+1} (`next`) and the one before, x_k (`x`), what g made
/// beside its value at x_k (`aux`), the change d_k relative to x_k, the ratio of its last two changes, the ratio at
/// its second step (q̂ = ‖x₂ − x₁‖/‖x₁‖), and its steps.
pub(super) struct Iterated<A> {
    pub x: Vec<C64>,
    pub next: Vec<C64>,
    pub aux: A,
    pub relative: f64,
    pub ratio: f64,
    pub first_ratio: f64,
    pub steps: usize,
}

/// The Frobenius norm of a flat vector. Work: 3 per element (counted by the callers' sums).
pub(super) fn frobenius(x: &[C64]) -> f64 {
    x.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// The error of a converging iteration's last iterate x_{k+1} from its last relative change x and its last ratio c:
/// the geometric tail x·c/(1 − c), with x itself as the floor, x·max(1, c/(1 − c)) (spec §3.3; PLAN_FINAL §3.7 "取
/// A_{k+1}"), without bound where c ≥ 1.
pub(super) fn grown(x: f64, c: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else if c >= 1.0 {
        f64::INFINITY
    } else {
        x * (c / (1.0 - c)).max(1.0)
    }
}

/// The error of the iterate before the last, x_k, from the same x and c: the last change and the tail beyond it,
/// bounded by the stop's own guarantee on the tail's ratio -- every ratio past the stop below `MAP_AGAIN`, and the
/// last read c where it is larger -- x/(1 − max(c, MAP_AGAIN)) (the coordinator's ruling of 2026-11-25: at k = 1 the
/// read c is q̂, the first step's size, not the tail's ratio), without bound where c ≥ 1.
pub(super) fn before_last(x: f64, c: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else if c >= 1.0 {
        f64::INFINITY
    } else {
        x / (1.0 - c.max(MAP_AGAIN))
    }
}

/// The iteration x ← g(x) from its first iterate `first` by the module's rule, d the sector's dimension (the rounding
/// γ_d), `steps_at_most` the caller's count (≥ 2) where it has one. `g` returns its value, what it made beside it at
/// that x, and its counted work. None where the iteration does not converge. Work: g's and Anderson's, added to `work`.
pub(super) fn fixed_point<A>(
    first: Vec<C64>,
    d: usize,
    steps_at_most: Option<usize>,
    work: &mut Work,
    mut g: impl FnMut(&[C64]) -> (Vec<C64>, A, Work),
) -> Option<Iterated<A>> {
    debug_assert!(steps_at_most.map_or(true, |k| k >= 2), "the first step and its k + 1");
    let len = first.len();
    let gamma = units::rounding(d.max(1));
    let mut x = first;
    let size1 = frobenius(&x);
    *work += Work(3.0 * len as f64);
    if !size1.is_finite() {
        return None;
    }
    let mut anderson = Anderson::new(ANDERSON);
    let mut last = size1;
    let (mut least, mut since, mut steps, mut first_ratio) = (size1, 0usize, 1usize, 0.0);
    loop {
        let (gx, aux, w) = g(&x);
        *work += w;
        if size1 == 0.0 {
            // g(0) = 0: the fixed point is nought.
            return Some(Iterated { next: x.clone(), x, aux, relative: 0.0, ratio: 0.0, first_ratio: 0.0, steps: 1 });
        }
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
        let ratio = if last > 0.0 { change / last } else { 0.0 };
        steps += 1;
        if steps == 2 {
            first_ratio = ratio;
        }
        if change < least {
            (least, since) = (change, 0);
        } else {
            since += 1;
        }
        let size = frobenius(&x);
        *work += Work(3.0 * len as f64);
        if change <= gamma * size || ratio < MAP_AGAIN || steps_at_most == Some(steps) {
            let relative = if size > 0.0 { change / size } else { 0.0 };
            return Some(Iterated { x, next, aux, relative, ratio, first_ratio, steps });
        }
        if since >= 4 * (ANDERSON + 1) {
            return None;
        }
        x = next;
        last = change;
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
