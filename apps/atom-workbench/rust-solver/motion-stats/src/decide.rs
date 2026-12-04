//! Readings and their verdicts (spec `15_stats.md` §4; owner of "两级差分估计、读数的三种结果",
//! `20_ownership.md` §1).
//!
//! - **The two-level difference estimate** `richardson(d, r, q)`: the finer level's parameter is r times this one's,
//!   the error goes as the parameter's q-th power, this level's error e = d/(1 − r^q). The solver's one such
//!   estimate: the pilot's τ against 2τ (`motion-solve` pilot.rs).
//! - **A reading** `Read`: an unbiased estimate x of an error's size with its statistical error; the bound b is the
//!   square of this level's share of the target. Within: max(x, 0) + t·SE ≤ b, keep; beyond: x − t·SE > b, refine;
//!   unclear: neither.
//! - Work is counted throughout (`10_core.md` §5); no verdict reads a clock.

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
}

#[cfg(test)]
mod tests;
