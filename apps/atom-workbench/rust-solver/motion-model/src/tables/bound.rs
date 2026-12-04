//! A piece's strict bounds (spec `13_node.md` §3), as the prototype makes them (impl-n 578222eb, `fold_tabled.rs`
//! `bernstein` and the piece's `bounded`), on the Chebyshev points of the second kind that `motion_core::Chebyshev`
//! owns (`10_core.md` §4).
//!
//! - **An entry's interpolation**: an entry of L R(s)^p U, p = J + 1. At a sample s_i with G₀ = V Λ V⁻¹ and
//!   s = s_i + δ, z₀ − G₀ = V(D⁻¹ − δŜ)V⁻¹, D = diag(1/(z₀ − λ)), Ŝ = V⁻¹SV (z₀ constant in s: the fold's column
//!   energy is fixed, its offsets booked as |ΔE|), so the entry is (LV)[(I + δK)⁻¹D]^p(V⁻¹U), K = −DŜ: within
//!   c (r/(1 − |δ|k))^p, c ≥ ‖(LV)_row‖ ‖(V⁻¹U)_col‖, r ≥ ‖D‖, k ≥ ‖K‖₂ (its diagonal's largest plus its off-diagonal
//!   part's Frobenius norm). Every point of the Bernstein ellipse E_ρ of the piece lies within h·D(ρ) of a sample,
//!   D(ρ) = (ρ − 1/ρ)/2 + σ_m, σ_m = sin(π/(2(m − 1))) the half width's farthest distance to a second-kind point;
//!   there the entry is at most M(ρ) = c (r/(1 − k h D(ρ)))^p, and the m-point interpolant misses by at most
//!   4Mρ^{−(m−1)}/(ρ − 1), its slope by 4M/h Σ_{k≥m} k² ρ^{−k}, each at its least over ρ -- found to rounding by golden
//!   section on ln(ρ − 1) (the prototype took the least on a fixed grid).
//! - **The samples' rounding** carried through the interpolant: the Lebesgue constant of m second-kind points, at most
//!   (2/π) ln m + 1, plus one, times γ_n of the entry's scale c·r^p, n the operations behind a sample; on the slope
//!   Markov's (m − 1)² over the half width.

use motion_core::units::{rounding, UNIT_ROUNDOFF};

/// σ_m = sin(π/(2(m − 1))) (spec §2.4, 【判定 表3】): the farthest any point of [−1, 1] lies from the nearest of m
/// Chebyshev points of the second kind -- half the gap between cos θ_j and cos θ_{j+1} is
/// sin((θ_j + θ_{j+1})/2)·sin(π/(2(m − 1))).
pub(crate) fn spacing(m: usize) -> f64 {
    (std::f64::consts::PI / (2.0 * (m.max(2) - 1) as f64)).sin()
}

/// Λ_m = (2/π) ln m + 1 (spec §2.4, 【判定 表3】), the Lebesgue constant's bound of m Chebyshev points.
pub(crate) fn lebesgue(m: usize) -> f64 {
    2.0 / std::f64::consts::PI * (m.max(1) as f64).ln() + 1.0
}

/// γ_n of a sample's entry: n = (the largest block)·(the terms + 1) + m operations behind it.
pub(crate) fn floor(largest_block: usize, orders: usize, m: usize) -> f64 {
    rounding(largest_block * (orders + 1) + m)
}

/// The value and slope bounds at one ρ (module documentation); infinite where the series does not converge.
fn at_rho(c: f64, r: f64, k: f64, half: f64, m: usize, power: i32, rho: f64) -> [f64; 2] {
    let d = 0.5 * (rho - 1.0 / rho) + spacing(m);
    let resolvent = r / (1.0 - k * half * d);
    if !(resolvent > 0.0 && resolvent.is_finite()) {
        return [f64::INFINITY; 2];
    }
    let big = c * resolvent.powi(power);
    let q = 1.0 / rho;
    let n = m as f64;
    let value = 4.0 * big * q.powi(m as i32 - 1) / (rho - 1.0);
    let tail = q.powi(m as i32) * (n * n / (1.0 - q) + 2.0 * n * q / (1.0 - q).powi(2) + q * (1.0 + q) / (1.0 - q).powi(3));
    [value, 4.0 * big * tail / half]
}

/// The least over ρ ∈ (1, most) of one of the two bounds, by golden section on ln(ρ − 1) to rounding (the bound has
/// one minimum between ρ → 1, where 1/(ρ − 1) grows, and ρ → most, where M does).
fn least(f: impl Fn(f64) -> f64, most: f64) -> f64 {
    let golden = 0.5 * (5f64.sqrt() - 1.0);
    let top = (most - 1.0).ln();
    let (mut a, mut b) = (top + UNIT_ROUNDOFF.ln(), top);
    let at = |x: f64| f(1.0 + x.exp());
    let (mut x1, mut x2) = (b - golden * (b - a), a + golden * (b - a));
    let (mut f1, mut f2) = (at(x1), at(x2));
    let mut best = f1.min(f2);
    while (b - a) > rounding(4) * a.abs().max(b.abs()).max(1.0) {
        if f1 <= f2 {
            b = x2;
            (x2, f2) = (x1, f1);
            x1 = b - golden * (b - a);
            f1 = at(x1);
        } else {
            a = x1;
            (x1, f1) = (x2, f2);
            x2 = a + golden * (b - a);
            f2 = at(x2);
        }
        best = best.min(f1).min(f2);
    }
    best
}

/// The strict bound of a piece's m-point interpolant of an entry of L R(s)^p U (module documentation): [the value's,
/// the slope's in s], absolute, without the samples' rounding. Unbounded where no ellipse is left. Work: the golden
/// sections' evaluations, about 2·80·20.
pub(crate) fn bernstein(c: f64, r: f64, k: f64, half: f64, m: usize, power: i32) -> [f64; 2] {
    // The largest ρ: k h D(ρ) = 1, D's sinh part y = 1/(k h) − σ_m.
    let y = 1.0 / (k * half) - spacing(m);
    if !(y > 0.0) || !(r > 0.0) || !c.is_finite() {
        return [f64::INFINITY; 2];
    }
    let most = y + (y * y + 1.0).sqrt();
    if !most.is_finite() {
        // k = 0: no move in s; the entry is a constant times nothing that varies -- the interpolant exact.
        return [0.0; 2];
    }
    let value = least(|rho| at_rho(c, r, k, half, m, power, rho)[0], most);
    let slope = least(|rho| at_rho(c, r, k, half, m, power, rho)[1], most);
    [value, slope]
}

#[cfg(test)]
mod tests {
    use motion_core::{larger, smaller};
    use super::*;

    /// σ_m is the farthest distance to the nearest second-kind point on a fine grid, within the bound.
    #[test]
    fn bound_spacing_holds_the_points() {
        for m in [2usize, 3, 5, 9, 17] {
            let pts: Vec<f64> = (0..m).map(|j| (j as f64 * std::f64::consts::PI / (m - 1) as f64).cos()).collect();
            let far = (0..=2000).map(|i| -1.0 + 2.0 * i as f64 / 2000.0).map(|x| pts.iter().map(|p| (p - x).abs()).fold(f64::INFINITY, smaller)).fold(0.0, larger);
            assert!(far <= spacing(m) * (1.0 + 1e-12), "m {m}: {far} > {}", spacing(m));
        }
    }

    /// The bound falls with the points, is infinite without an ellipse, zero without a move, and its golden section
    /// finds no worse than a fine grid.
    #[test]
    fn bound_bernstein_least_over_rho() {
        let (c, r, k, half) = (1.0, 2.0, 0.5, 0.1);
        let b5 = bernstein(c, r, k, half, 5, 2);
        let b9 = bernstein(c, r, k, half, 9, 2);
        assert!(b9[0] < b5[0] && b9[1] < b5[1], "{b5:?} {b9:?}");
        assert_eq!(bernstein(c, r, 100.0, half, 5, 2), [f64::INFINITY; 2]);
        assert_eq!(bernstein(c, r, 0.0, half, 5, 2), [0.0; 2]);
        let y = 1.0 / (k * half) - spacing(5);
        let most = y + (y * y + 1.0).sqrt();
        let grid = (1..2000).map(|g| 1.0 + (most - 1.0) * 1e-8f64.powf(1.0 - g as f64 / 2000.0)).map(|rho| at_rho(c, r, k, half, 5, 2, rho)[0]).fold(f64::INFINITY, smaller);
        assert!(b5[0] <= grid * (1.0 + 1e-9), "{} vs grid {grid}", b5[0]);
    }
}
