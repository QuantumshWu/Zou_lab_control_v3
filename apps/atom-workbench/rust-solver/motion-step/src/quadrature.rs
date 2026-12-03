//! The Gauss–Legendre rules and their Bessel-tail bound (spec `14_step.md` §3): the kernel's quadratures
//! (`limit_f.rs`, `limit_f_closed.rs`) and the windows' (`windows.rs`) read them.
//!
//! - **The rule**: on [−1, 1] a component of the integrand is e^{iκx}p(x), κ = ν·w/2, whose Legendre series has the
//!   coefficients (2l + 1)i^l j_l(κ), moved by the polynomial p at most `degree` places; the m-point rule is exact up
//!   to l = 2m − 1 and errs on a P_l beyond by no more than 2, so the least m with Σ_{l ≥ 2m − degree}(2l + 1)|j_l(κ)|
//!   within the round-off integrates to round-off (`fewest`). The tail is bounded in closed form (`tail`, DLMF 10.14.5).

use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{gauss_legendre, Rule, GAUSS_LEGENDRE_NEWTON};
use std::borrow::Cow;
use std::sync::OnceLock;

/// The orders the table holds: those `motion_core::gauss_legendre` makes by Newton's iteration, O(m²) a rule
/// (its documentation: n ≤ 100 by Newton, beyond by FastGL's expansion, O(1) a node with no iteration).
const TABLED: usize = GAUSS_LEGENDRE_NEWTON;

static RULES: OnceLock<Vec<Rule>> = OnceLock::new();

/// The table of the Gauss–Legendre rules of 1 … `TABLED` points (T.report §5 R2: a bounded table, made once), made
/// at its first read and read without a lock. Its size is fixed by the orders, not by the runs: 5050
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

#[cfg(test)]
mod tests;
