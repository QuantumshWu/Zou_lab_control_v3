//! The reference flow A (spec `14_step.md` §1; owner of "参考流、稳定边", `20_ownership.md` §1).
//!
//! - V_ref is the fixed reference state's trap potential (`Scene::trap_potential`) expanded to second order at the
//!   step's midpoint p: V_ref(r) = V + g·(r − p) + ½(r − p)ᵀK(r − p).
//! - Solved exactly along K's principal axes: with y = e·(r − p), k = e·κ, curvature λ, gradient g:
//!   y(t) = y·c₀ + (ħ/m)k·t·c₁ − (ħ/m)g·t²·c₂, k(t) = k·c₀ − (λy + g)·t·c₁, c_k the Stumpff functions at
//!   x = (ħ/m)λt²; one formula for λ > 0, λ < 0 and λ = 0, entire in x.
//! - p is the fixed point "half a step on V_ref(p) reaches p", iterated to round-off. The step run backwards takes the
//!   same reference, so the step is self-reversible (Hut–Makino–McMillan 1995).
//! - **The stability edge**: the reference flow around the kick, linearized near the minimum, needs
//!   cos ωτ − (ω_k²τ²/2)·sin(ωτ)/(ωτ) > −1, ω the prepared well's largest frequency, ω_k² the kick's largest
//!   curvature in the run's range. `stable` is the one test; the pilot uses it (`18_solve.md` §3).
//!
//! The fixed reference state is the trajectory's own initial ground state (the skeleton's `Trajectory` carries no
//! other; any fixed state is exact, since the kick takes the reference force off again, §4).

use motion_atom::Quadratic;
use motion_core::units::{rounding, UNIT_ROUNDOFF};
use motion_core::{eigh, Mat, Mat3, Vec3, Work, C64, DIVISION, ELEMENTARY};

/// What the stability edge reads (skeleton-added: `stable(τ)` needs ω and ω_k²).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stability {
    /// ω, the prepared well's largest frequency (rad/µs).
    pub omega: f64,
    /// ω_k², the kick's largest curvature over the run's range (rad²/µs²).
    pub kick_curvature: f64,
}

/// Whether the step τ is inside the stability edge (spec §1). Owner: "稳定边", the one test. Guarantee: ωτ < π (the
/// exact flow's half turn, past which the linearized map's rotation aliases: the old engine's `stable`) and
/// cos ωτ − (ω_k²τ²/2)·sin(ωτ)/(ωτ) > −1 (sin x/x = c₁(x²), exact at ω = 0). Work: 2 `ELEMENTARY` + 7.
pub fn stable(tau: f64, stability: &Stability) -> bool {
    let wt = stability.omega * tau;
    let (c0, c1, _) = stumpff(wt * wt);
    wt < std::f64::consts::PI && c0 - 0.5 * stability.kick_curvature * tau * tau * c1 > -1.0
}

/// sin(s)/s, or sinh(s)/s when `hyperbolic`, of s ≥ 0: the series 1 ∓ s²/6 where its next term s⁴/120 is within the
/// unit round-off (there the series is exact to round-off), the quotient beyond.
fn ratio(s: f64, hyperbolic: bool) -> f64 {
    if s * s * s * s <= 120.0 * UNIT_ROUNDOFF {
        if hyperbolic {
            1.0 + s * s / 6.0
        } else {
            1.0 - s * s / 6.0
        }
    } else if hyperbolic {
        s.sinh() / s
    } else {
        s.sin() / s
    }
}

/// The Stumpff functions (c₀, c₁, c₂) at x (Stumpff 1959): c_k(x) = Σ_j (−x)^j/(k + 2j)!, entire in x -- cos √x,
/// sin √x/√x and (1 − cos √x)/x for x > 0, their hyperbolic forms for x < 0, (1, 1, ½) at 0 --, without cancellation:
/// c₂(x) = ½ c₁(x/4)². Work: 2 `ELEMENTARY` + `DIVISION` (counted by the callers).
pub(crate) fn stumpff(x: f64) -> (f64, f64, f64) {
    let hyperbolic = x < 0.0;
    let s = x.abs().sqrt();
    let c0 = if hyperbolic { s.cosh() } else { s.cos() };
    let half = ratio(0.5 * s, hyperbolic);
    (c0, ratio(s, hyperbolic), 0.5 * half * half)
}

/// The Stumpff function c₃(x) = Σ_j (−x)^j/(3 + 2j)!: the series to round-off for |x| ≤ 1 (its terms fall by x/20 at
/// least), (1 − c₁(x))/x beyond, where the difference loses at most a factor 1/(1 − c₁) ≤ 1/(1 − sin 1) < 7 of u.
pub(crate) fn stumpff3(x: f64) -> f64 {
    if x.abs() <= 1.0 {
        let (mut sum, mut term, mut j) = (0.0_f64, 1.0 / 6.0, 0.0);
        loop {
            sum += term;
            j += 1.0;
            term *= -x / ((2.0 * j + 2.0) * (2.0 * j + 3.0));
            if term.abs() <= UNIT_ROUNDOFF * sum.abs() {
                return sum;
            }
        }
    } else {
        (1.0 - stumpff(x).1) / x
    }
}

/// A 3-vector's dot product.
pub(crate) fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// One step's reference: V_ref at the fixed point p, along K's principal axes (spec §1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reference {
    /// The midpoint p (µm).
    pub p: Vec3,
    /// V_ref's expansion at p.
    pub potential: Quadratic,
    /// K's principal axes, rows e_a (unit vectors on the lab axes).
    pub axes: Mat3,
    /// K's curvatures λ_a along them (rad/µs/µm²).
    pub curvatures: Vec3,
    /// The gradient at p along each axis, g_a = e_a·∇V(p) (rad/µs/µm).
    pub gradients: Vec3,
}

/// The operations between a flow's inputs and a coordinate of its reach: three axes' displacements added to the
/// centre (6), each a Stumpff combination of three terms (10) of the axis's coordinate (6) and of its x (3) through
/// its functions (3): 28. `rounding(REACH)` times the sizes a coordinate is summed from bounds its rounding.
const REACH: usize = 28;

/// Rounds of an iteration that halves its distance each round at least: after the mantissa's bits the distance is the
/// round-off's.
const ROUNDS: usize = f64::MANTISSA_DIGITS as usize;

/// The work of one flow: three Stumpff evaluations and the axes' sums.
const FLOW_WORK: f64 = 3.0 * (2.0 * ELEMENTARY + DIVISION) + 48.0;

impl Reference {
    /// The reference of the expansion `q` at p: K's principal axes by the Hermitian decomposition (`motion_core::eigh`
    /// of the real symmetric 3 × 3). Work: the decomposition's + 45.
    pub fn of(q: &Quadratic, p: &Vec3) -> Result<(Reference, Work), String> {
        if REF_STACK.load(std::sync::atomic::Ordering::Relaxed) && REF_SCOPE.with(|c| c.get()) {
            let (curvatures, axes) = jacobi3(q);
            let gradients = [dot(&axes[0], &q.gradient), dot(&axes[1], &q.gradient), dot(&axes[2], &q.gradient)];
            return Ok((Reference { p: *p, potential: *q, axes, curvatures, gradients }, Work(45.0)));
        }
        let mut k = Mat { rows: 3, cols: 3, data: vec![C64::ZERO; 9] };
        for a in 0..3 {
            for b in 0..3 {
                // Symmetrized: the Hessian is symmetric to its rounding.
                k[(a, b)] = C64::real(0.5 * (q.hessian[a][b] + q.hessian[b][a]));
            }
        }
        let (e, w) = eigh(&k).map_err(|e| format!("the reference's curvature has no decomposition ({e:?})"))?;
        let mut axes = [[0.0; 3]; 3];
        for (a, axis) in axes.iter_mut().enumerate() {
            for (b, x) in axis.iter_mut().enumerate() {
                *x = e.vectors[(b, a)].re;
            }
        }
        let curvatures = [e.values[0], e.values[1], e.values[2]];
        let gradients = [dot(&axes[0], &q.gradient), dot(&axes[1], &q.gradient), dot(&axes[2], &q.gradient)];
        Ok((Reference { p: *p, potential: *q, axes, curvatures, gradients }, Work(w.0 + 45.0)))
    }

    /// The reference of a half step from (r, κ) (spec §1): p the fixed point of "the half flow on V_ref(p) from (r, κ)
    /// reaches p", from the free flight's middle, iterated to round-off: converged where the reach moves within its
    /// rounding (`REACH`), or where the next round's moves, the measured contraction times the last, are within it.
    /// Precondition: `potential` the reference state's trap potential. Guarantee: the same p forwards and backwards (a
    /// pure function of the point and the half step). Returns the reference and (r_h, κ_h), the half flow's reach.
    /// Err: the map is no contraction at this step (a move that does not shrink), a reach that is no number, or the
    /// rounds exhausted -- the scheme refuses the step; the error carries the work spent to it. Work: per round
    /// `potential`'s, `of`'s and a flow's.
    pub fn at(
        potential: &dyn Fn(&Vec3) -> (Quadratic, Work),
        r: &Vec3,
        kappa: &Vec3,
        half: f64,
        hbar_over_mass: f64,
    ) -> Result<(Reference, (Vec3, Vec3), Work), (String, Work)> {
        let hm = hbar_over_mass;
        let apart = |a: &Vec3, b: &Vec3| (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max);
        let mut p: Vec3 = std::array::from_fn(|a| r[a] + hm * kappa[a] * half);
        let (mut last, mut before, mut contraction) = (f64::INFINITY, *kappa, 0.0_f64);
        let mut work = 0.0;
        for _ in 0..ROUNDS {
            let (q, w) = potential(&p);
            work += w.0;
            let (reference, w) = Reference::of(&q, &p).map_err(|e| (e, Work(work)))?;
            work += w.0 + FLOW_WORK + 12.0;
            let ((rh, kh), sizes) = reference.reach(r, kappa, half, hm, &[0.0; 3]);
            let moved = apart(&rh, &p);
            if !moved.is_finite() || !kh.iter().all(|k| k.is_finite()) {
                return Err(("the reference's reach is not a number".into(), Work(work)));
            }
            if last.is_finite() {
                contraction = contraction.max(moved / last);
            }
            let within = [rounding(REACH) * sizes[0], rounding(REACH) * sizes[1]];
            let next = [contraction * moved, contraction * apart(&kh, &before)];
            if moved <= within[0] || (last.is_finite() && next[0] <= within[0] && next[1] <= within[1]) {
                return Ok((reference, (rh, kh), Work(work)));
            }
            if moved >= last {
                return Err(("the reference's fixed point is no contraction at this step".into(), Work(work)));
            }
            (last, before, p) = (moved, kh, rh);
        }
        Err(("the reference's fixed point did not converge".into(), Work(work)))
    }

    /// The exact flow on V_ref for a time t (either sign): (r, κ) ↦ (r(t), κ(t)) by the Stumpff functions. Guarantee:
    /// symplectic and time-reversible to round-off. Work: 3 Stumpff evaluations + 48.
    pub fn flow(&self, r: &Vec3, kappa: &Vec3, t: f64, hbar_over_mass: f64) -> (Vec3, Vec3, Work) {
        let ((r1, k1), _) = self.reach(r, kappa, t, hbar_over_mass, &[0.0; 3]);
        (r1, k1, Work(FLOW_WORK))
    }

    /// The flow under V_ref and a constant extra force `drive` (1/µm/µs, lab axes): the gradient along each axis
    /// lowered by e·drive, exact in the Stumpff functions (the in-step path the readings and windows take, §9).
    /// Work: as `flow`.
    pub fn driven(&self, r: &Vec3, kappa: &Vec3, t: f64, hbar_over_mass: f64, drive: &Vec3) -> (Vec3, Vec3, Work) {
        let ((r1, k1), _) = self.reach(r, kappa, t, hbar_over_mass, drive);
        (r1, k1, Work(FLOW_WORK))
    }

    /// The flow and the sizes its position's and momentum's coordinates are summed from (for `at`'s rounding).
    fn reach(&self, r: &Vec3, kappa: &Vec3, t: f64, hm: f64, drive: &Vec3) -> ((Vec3, Vec3), [f64; 2]) {
        let d = [r[0] - self.p[0], r[1] - self.p[1], r[2] - self.p[2]];
        let (mut r1, mut k1) = (self.p, [0.0; 3]);
        let mut sizes = [self.p.iter().fold(0.0, |m: f64, x| m.max(x.abs())), 0.0];
        for i in 0..3 {
            let e = &self.axes[i];
            let (y, k, lambda) = (dot(e, &d), dot(e, kappa), self.curvatures[i]);
            let g = self.gradients[i] - dot(e, drive);
            let (c0, c1, c2) = stumpff(hm * lambda * t * t);
            let position = [y * c0, hm * k * t * c1, -hm * g * t * t * c2];
            let momentum = [k * c0, -(lambda * y + g) * t * c1];
            let (y1, kk1) = (position[0] + position[1] + position[2], momentum[0] + momentum[1]);
            sizes[0] += position.iter().map(|x| x.abs()).sum::<f64>();
            sizes[1] += momentum.iter().map(|x| x.abs()).sum::<f64>();
            for a in 0..3 {
                r1[a] += y1 * e[a];
                k1[a] += kk1 * e[a];
            }
        }
        ((r1, k1), sizes)
    }

    /// ∇V_ref at r (rad/µs/µm): Σ_a e_a (g_a + λ_a e_a·(r − p)). Work: 24.
    pub fn force_at(&self, r: &Vec3) -> Vec3 {
        let d = [r[0] - self.p[0], r[1] - self.p[1], r[2] - self.p[2]];
        let mut out = [0.0; 3];
        for i in 0..3 {
            let e = &self.axes[i];
            let along = self.gradients[i] + self.curvatures[i] * dot(e, &d);
            for a in 0..3 {
                out[a] += along * e[a];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests;

/// LIMIT STUDY F: `Reference::of` by a cyclic Jacobi on the stack (no `Mat`, no `eigh` allocation).
pub(crate) static REF_STACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The symmetrized Hessian's eigenvalues (ascending) and unit eigenvectors (axes[i] the i-th), cyclic Jacobi to round-off.
fn jacobi3(q: &Quadratic) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] = 0.5 * (q.hessian[i][j] + q.hessian[j][i]);
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs() + off;
        if off <= 1e-3 * f64::EPSILON * scale.max(f64::MIN_POSITIVE) {
            break;
        }
        for (p, r) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][r] == 0.0 {
                continue;
            }
            let theta = (a[r][r] - a[p][p]) / (2.0 * a[p][r]);
            let t = if theta == 0.0 { 1.0 } else { theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt()) };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akr) = (a[k][p], a[k][r]);
                a[k][p] = c * akp - s * akr;
                a[k][r] = s * akp + c * akr;
            }
            for k in 0..3 {
                let (apk, ark) = (a[p][k], a[r][k]);
                a[p][k] = c * apk - s * ark;
                a[r][k] = s * apk + c * ark;
            }
            for k in 0..3 {
                let (vkp, vkr) = (v[k][p], v[k][r]);
                v[k][p] = c * vkp - s * vkr;
                v[k][r] = s * vkp + c * vkr;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&x, &y| a[x][x].total_cmp(&a[y][y]));
    let vals = [a[idx[0]][idx[0]], a[idx[1]][idx[1]], a[idx[2]][idx[2]]];
    let col = |j: usize| [v[0][j], v[1][j], v[2][j]];
    (vals, [col(idx[0]), col(idx[1]), col(idx[2])])
}

thread_local! {
    /// LIMIT_S: the stack form acts only inside the prototype's step (set around its `Reference::at`).
    pub(crate) static REF_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
