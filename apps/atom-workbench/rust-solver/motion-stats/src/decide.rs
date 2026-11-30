//! Readings and their verdicts (spec `15_stats.md` §4; owner of "两级差分估计、阶检、读数的三种结果",
//! `20_ownership.md` §1).
//!
//! - **The two-level difference estimate** `richardson(d, r, q)`: the finer level's parameter is r times this one's,
//!   the error goes as the parameter's q-th power, this level's error e = d/(1 − r^q). The solver's one such
//!   estimate: the pilot's τ against 2τ, the selection's h against 2h, the map count k against k+1, every 𝒮 solve's
//!   convergence, the adiabatic order Z¹ against Z².
//! - **The order check** `order_check(a, b, c)`: with three levels (h, 2h, 4h or τ, 2τ, 4τ) the ratio of adjacent
//!   differences says whether the levels are asymptotic; the pilot and the selection share it.
//! - **A reading** `Read`: an unbiased estimate x of an error's size with its statistical error; the bound b is the
//!   square of this level's share of the target. Within: max(x, 0) + t·SE ≤ b, keep; beyond: x − t·SE > b, refine;
//!   unclear: neither. The far end `most` and the near end `least` go to the caller.
//! - **A family**: any beyond refines (Šidák over the family's m); within only when each is within; else unclear.
//! - Work is counted throughout (`10_core.md` §5); no verdict reads a clock.
//!
//! The order check's rule: with e₁ = (b − a)/(2^q − 1) the finest pair's estimate of the finest level's error and
//! e₂ = (c − b)/(2^q(2^q − 1)) the coarser pair's carried to the finest level by the order, the order holds across the
//! three where the two agree to within the estimate itself, |e₁ − e₂| ≤ |e₁|: (c − b)/(b − a) ∈ [0, 2^{q+1}] (a change
//! of sign is out at once). q is the scheme's `ORDER`, the order both the pilot's τ and the selection's node spacing h
//! are read at (`16_refold_paths.md` §11: |ΔA|/3 in the asymptotic region).

use crate::estimate::{sidak, student_t_quantile};
use motion_core::units::ORDER;

/// Whether three levels are in the asymptotic region (spec §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Asymptotic,
    NotAsymptotic,
}

/// A reading's verdict (spec §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Within the bound: keep.
    Within,
    /// Beyond the bound: refine.
    Beyond,
    /// Neither.
    Unclear,
}

/// A reading: an unbiased estimate of an error's size and its standard error (spec §4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Read {
    /// x, the estimate (its sign kept).
    pub x: f64,
    /// Its standard error.
    pub se: f64,
    /// Its degrees of freedom (groups read − 1).
    pub nu: f64,
}

/// This level's error e = d/(1 − r^q) from the difference d to the finer level, the parameter ratio r and the
/// order q (spec §4). Owner: "两级差分估计", the one implementation. Precondition: r^q ≠ 1. Work: `ELEMENTARY` + 2.
pub fn richardson(d: f64, r: f64, q: f64) -> f64 {
    d / (1.0 - r.powf(q))
}

/// Whether the three levels a (finest), b, c (coarsest) are asymptotic: the ratio of adjacent differences (c − b)/(b − a)
/// against the order's (spec §4; the rule in the module documentation). Owner: "阶检". Precondition: the levels'
/// parameters h, 2h, 4h. Guarantee: Asymptotic iff (c − b)/(b − a) ∈ [0, 2^{ORDER+1}], with no difference at all
/// (b = a and c = b) asymptotic and a coarser difference over none not; a value that is no number is not asymptotic; a
/// statistic-free check of the values given. Work: 4 + `DIVISION`.
pub fn order_check(a: f64, b: f64, c: f64) -> Order {
    let (fine, coarse) = (b - a, c - b);
    let most = 2_f64.powi(ORDER + 1);
    let asymptotic = if fine == 0.0 {
        coarse == 0.0
    } else {
        let ratio = coarse / fine;
        (0.0..=most).contains(&ratio)
    };
    if asymptotic {
        Order::Asymptotic
    } else {
        Order::NotAsymptotic
    }
}

impl Read {
    /// The verdict against the bound b at the t quantile (spec §4). Owner: "读数的三种结果". Guarantee: Within iff
    /// max(x, 0) + t·SE ≤ b; Beyond iff x − t·SE > b; else Unclear -- a reading that is no number is Unclear. Work: 4.
    pub fn judge(&self, bound: f64, t: f64) -> Verdict {
        if self.x.is_nan() || self.se.is_nan() {
            return Verdict::Unclear;
        }
        if self.x.max(0.0) + t * self.se <= bound {
            Verdict::Within
        } else if self.x - t * self.se > bound {
            Verdict::Beyond
        } else {
            Verdict::Unclear
        }
    }
    /// The far end x + t·SE: what the reading does not exclude. Work: 2.
    pub fn most(&self, t: f64) -> f64 {
        self.x + t * self.se
    }
    /// The near end max(x − t·SE, 0): what the reading shows clearly. Work: 3.
    pub fn least(&self, t: f64) -> f64 {
        (self.x - t * self.se).max(0.0)
    }
    /// A family's verdict: each reading against its bound at the Šidák tail of the family's m (spec §4). Precondition:
    /// `bounds` one per reading; `tail` the family's two-sided tail. Guarantee: Beyond if any is; Within if every one
    /// is; else Unclear. Beyond is judged at the Šidák tail of the m readings (the largest of m noisy readings refines
    /// no more often than one look); within at each reading's own tail, one look (every reading within its bound by
    /// itself). The quantiles are Student t's at each reading's ν, two-sided. Work: per reading `judge` + one
    /// `student_t_quantile`.
    pub fn family(reads: &[Read], bounds: &[f64], tail: f64) -> Verdict {
        assert_eq!(reads.len(), bounds.len(), "one bound per reading");
        let n_family = std::env::var("ZLC_FAMILY_N").ok().and_then(|v| v.parse::<usize>().ok()).map_or(reads.len(), |n| n.min(reads.len()));
        let among = sidak(tail, n_family);
        let mut within = true;
        for (read, &bound) in reads.iter().zip(bounds) {
            if read.judge(bound, student_t_quantile(read.nu, 0.5 * among)) == Verdict::Beyond {
                return Verdict::Beyond;
            }
            within &= read.judge(bound, student_t_quantile(read.nu, 0.5 * tail)) == Verdict::Within;
        }
        if within {
            Verdict::Within
        } else {
            Verdict::Unclear
        }
    }
}

#[cfg(test)]
mod tests;
