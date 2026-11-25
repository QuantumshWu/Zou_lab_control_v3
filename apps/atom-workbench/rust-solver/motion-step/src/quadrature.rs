//! The quadrature (spec `14_step.md` §3; owner of "求积、带宽界、选切", `20_ownership.md` §1).
//!
//! - The kick and the survival law are integrals in time of quotients ⟨x|·|x⟩/⟨x|x⟩ with no closed form, taken on
//!   Gauss–Legendre points to round-off (`motion_core::gauss_legendre`); the bandwidth the quotient's own ν_Q, the
//!   forms' bandwidth plus the modulus's doubled oscillation.
//! - **The bandwidth bound**: each skip's ν_Q is read from the step's own decomposition on the components that reach
//!   the quotients (`Picture::envelope`), warm-started within the step (restarted at none every step), so nothing is
//!   carried across steps (bit-for-bit reproduction).
//! - **The rule**: on [−1, 1] a component of the integrand is e^{iκx}p(x), κ = ν_Q·w/2, whose Legendre series has the
//!   coefficients (2l + 1)i^l j_l(κ), moved by the polynomial p at most `degree` places; the m-point rule is exact up
//!   to l = 2m − 1 and errs on a P_l beyond by no more than 2, so the least m with Σ_{l ≥ 2m − degree}(2l + 1)|j_l(κ)|
//!   within the round-off integrates to round-off. The tail is bounded in closed form (`tail`, DLMF 10.14.5).
//! - **The cut**: one cost comparison: n equal panels of m(w/n) points each cost n·m; n is the first past which the
//!   cost does not fall. (The cut by groups of eigencomponents, which pays only on the widest clusters, is not built:
//!   the flat rule is the cheapest cut whenever the search's price is not recovered; see the status file.)

use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{gauss_legendre, Rule, Work, DIVISION, ELEMENTARY, GAUSS_LEGENDRE_NEWTON};
use std::borrow::Cow;
use std::sync::OnceLock;

/// The orders the table holds: those `motion_core::gauss_legendre` makes by Newton's iteration, O(m²) a rule
/// (its documentation: n ≤ 100 by Newton, beyond by FastGL's expansion, O(1) a node with no iteration).
const TABLED: usize = GAUSS_LEGENDRE_NEWTON;

static RULES: OnceLock<Vec<Rule>> = OnceLock::new();

/// The table of the Gauss–Legendre rules of 1 … `TABLED` points (T.report §5 R2: a bounded table, made once), made
/// at a run's start (`tabled_rules`) and read without a lock. Its size is fixed by the orders, not by the runs: 5050
/// nodes and weights.
pub(crate) fn tabled_rules() -> &'static [Rule] {
    RULES.get_or_init(|| (1..=TABLED).map(|m| gauss_legendre(m).into_owned()).collect())
}

/// The m-point Gauss–Legendre rule on [−1, 1]: the table's up to `TABLED` points, beyond it `gauss_legendre`'s
/// (FastGL, no iteration, made at the call). Bit for bit `gauss_legendre(m)`. Work: none counted (a read).
pub(crate) fn rule(m: usize) -> Cow<'static, Rule> {
    if m >= 1 && m <= TABLED {
        Cow::Borrowed(&tabled_rules()[m - 1])
    } else {
        gauss_legendre(m)
    }
}

/// One step's panels: per panel its interval and Gauss–Legendre order (spec §3).
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Panels {
    /// The start, as a step fraction.
    pub start: f64,
    /// The panels' ends as step fractions, ascending (the last is the stretch's end).
    pub ends: Vec<f64>,
    /// Per panel its rule's points.
    pub points: Vec<usize>,
}

/// A closed-form bound on Σ_{l ≥ L}(2l + 1)|j_l(κ)| for L + ½ ≥ κ (∞ below, or where the bound's ratio is not below
/// one): |j_l(κ)| = (π/2κ)^{1/2}|J_ν(κ)|, ν = l + ½, |J_ν(νx)| ≤ e^{νφ(x)}, φ(x) = (1 − x²)^{1/2} −
/// ln((1 + (1 − x²)^{1/2})/x) (DLMF 10.14.5); each later term is within r = (2L + 3)/(2L + 1)·x/(1 + (1 − x²)^{1/2})
/// of the one before, so the tail is within its first term over 1 − r.
pub(crate) fn tail(kappa: f64, l: usize) -> f64 {
    let nu = l as f64 + 0.5;
    if nu < kappa {
        return f64::INFINITY;
    }
    let x = kappa / nu;
    let root = ((1.0 - x) * (1.0 + x)).sqrt();
    let ratio = (2 * l + 3) as f64 / (2 * l + 1) as f64 * (x / (1.0 + root));
    if !(ratio < 1.0) {
        return f64::INFINITY;
    }
    let first = (2 * l + 1) as f64 * (std::f64::consts::FRAC_PI_2 / kappa).sqrt() * (nu * (root - ((1.0 + root) / x).ln())).exp();
    first / (1.0 - ratio)
}

/// The fewest points of one Gauss–Legendre panel of width w (µs) on an integrand entire at the bandwidth ν (rad/µs)
/// times a polynomial of `degree`, to the round-off (module documentation), not fewer than `least`. Work: none counted
/// (a few dozen operations of the bound).
pub(crate) fn fewest(nu: f64, width: f64, least: usize, degree: usize) -> usize {
    let kappa = 0.5 * nu * width.abs();
    assert!(!kappa.is_nan(), "a bandwidth is not a number");
    if kappa <= 0.0 {
        return (degree + 1).div_ceil(2).max(least);
    }
    if !kappa.is_finite() {
        return usize::MAX;
    }
    let first = (kappa - 0.5).ceil().max(0.0) as usize;
    let holds = |l: usize| tail(kappa, l) <= UNIT_ROUNDOFF;
    let (mut lo, mut hi, mut step) = (first, first, 1);
    while !holds(hi) {
        lo = hi + 1;
        hi = first + step;
        step *= 2;
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if holds(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    (hi.max(1) + degree).div_ceil(2).max(least)
}

/// The fewest points S of a panel whose interpolant at its Gauss–Legendre nodes, integrated against any phase
/// exactly (`cut::phase_weights`), takes an envelope entire at the bandwidth ν (rad/µs) times a polynomial of `degree`
/// to the round-off: the interpolant is exact on P_l up to l = S − 1 and errs on a P_l beyond by at most 4 against any
/// phase, so the least S with Σ_{l ≥ S − degree}(2l + 1)|j_l(κ)| within half the round-off (the old engine's
/// `resolved`, interpolated), not fewer than degree + 2. Work: none counted (the bound's few dozen operations).
pub(crate) fn fewest_interpolated(nu: f64, width: f64, degree: usize) -> usize {
    let kappa = 0.5 * nu * width.abs();
    let floor = degree + 2;
    if !(kappa > 0.0) {
        return floor;
    }
    if !kappa.is_finite() {
        return usize::MAX;
    }
    let first = (kappa - 0.5).ceil().max(0.0) as usize;
    let holds = |l: usize| tail(kappa, l) <= 0.5 * UNIT_ROUNDOFF;
    let (mut lo, mut hi, mut step) = (first, first, 1);
    while !holds(hi) {
        lo = hi + 1;
        hi = first + step;
        step *= 2;
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if holds(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    (hi + degree).max(floor)
}

/// The counted price of one `fewest`: its bracketing search, about eight evaluations of the tail bound (two
/// `ELEMENTARY`, two `DIVISION` and a dozen operations each).
const FEWEST_WORK: f64 = 8.0 * (2.0 * ELEMENTARY + 2.0 * DIVISION + 12.0);

/// The panels for a quotient of bandwidth ν_Q (rad/µs) over [a, b] (step fractions of the step τ, µs), the integrand a
/// polynomial of `degree` times the oscillation (spec §3). Owner: "求积、带宽界、选切". Precondition: a ≤ b, ν_Q this
/// skip's bound; `point_work` the fixed work each point costs once the cut is made (its state and sums). Guarantee:
/// every panel's rule integrates to round-off; the cut by one cost comparison: n equal panels cost n·m(w/n)·point_work,
/// the search's price is `FEWEST_WORK` per count tried, and the search runs only where the flat rule exceeds the
/// cheapest any cut can be -- at least κ/2.5 points, κ = ν_Q·w/2 (the panels' Bessel tails need Σ(κ_i − ½) = κ − n/2
/// degrees, two a point, and every panel a point, n) -- by more than the price; then the first n past which the cost
/// does not fall. Work: the evaluations' counted price.
pub(crate) fn lay(a: f64, b: f64, tau: f64, bandwidth: f64, degree: usize, point_work: f64) -> (Panels, Work) {
    let width = (b - a) * tau.abs();
    let m = |n: usize| fewest(bandwidth, width / n as f64, 1, degree);
    let flat = m(1);
    let mut price = FEWEST_WORK;
    let lower = (0.5 * bandwidth * width / 2.5).max(1.0);
    let (mut n, mut best) = (1usize, flat);
    if (flat as f64 - lower) * point_work > FEWEST_WORK {
        loop {
            let next = (n + 1) as f64 * m(n + 1) as f64;
            price += FEWEST_WORK;
            if !(next < (n * best) as f64) {
                break;
            }
            n += 1;
            best = m(n);
        }
    }
    let w = (b - a) / n as f64;
    let ends = (1..=n).map(|p| if p == n { b } else { a + p as f64 * w }).collect();
    (Panels { start: a, ends, points: vec![best; n] }, Work(price))
}

impl Panels {
    /// The points the panels hold. Work: none counted.
    pub fn count(&self) -> usize {
        self.points.iter().sum()
    }

    /// The panels' points and weights as step fractions: ∫ f ds ≈ Σ w_k f(s_k), ascending in s. Guarantee: the rules
    /// of `gauss_legendre`, mapped to each panel. Work: 3 per point.
    pub fn nodes(&self) -> (Vec<(f64, f64)>, Work) {
        let mut out = Vec::new();
        let mut from = self.start;
        for (end, &m) in self.ends.iter().zip(&self.points) {
            let rule = rule(m);
            let (c, h) = (0.5 * (from + end), 0.5 * (end - from));
            for k in 0..rule.nodes.len() {
                out.push((c + h * rule.nodes[k], h * rule.weights[k]));
            }
            from = *end;
        }
        let w = Work(3.0 * out.len() as f64);
        (out, w)
    }
}

#[cfg(test)]
mod tests;
