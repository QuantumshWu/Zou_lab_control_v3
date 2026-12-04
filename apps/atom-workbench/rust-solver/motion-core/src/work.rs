//! The counted work (spec `10_core.md` §5; owner of "计数功"'s measure, `20_ownership.md` §1). Work is counted,
//! never timed; every decision of the solver that weighs work reads these counts (`01_principles.md` §2).
//!
//! The measure: a real multiply, add or multiply-add counts 1; a complex multiply or multiply-add `COMPLEX` = 4; a
//! complex move, add or clear `MOVED` = 2; a real move or comparison 1; a division or square root `DIVISION` = 4; an
//! exp, cis, ln or power `ELEMENTARY` = 16. Each algorithm counts its own work in the function that does it and
//! returns it as a `Work`; the caller adds it up.

use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul};

/// A complex multiply or multiply-add: 4 real multiply-adds.
pub const COMPLEX: f64 = 4.0;
/// A complex move, add or clear.
pub const MOVED: f64 = 2.0;
/// A division or a square root.
pub const DIVISION: f64 = 4.0;
/// An exp, cis, ln or power.
pub const ELEMENTARY: f64 = 16.0;

/// A count of work in the measure above (dimensionless counts).
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Work(pub f64);

impl Add for Work {
    type Output = Work;
    /// The sum of two counts. Work: none counted.
    #[inline]
    fn add(self, other: Work) -> Work {
        Work(self.0 + other.0)
    }
}

impl AddAssign for Work {
    /// Adds a count. Work: none counted.
    #[inline]
    fn add_assign(&mut self, other: Work) {
        self.0 += other.0;
    }
}

impl Mul<f64> for Work {
    type Output = Work;
    /// A count repeated `times` times (times ≥ 0). Work: none counted.
    #[inline]
    fn mul(self, times: f64) -> Work {
        Work(self.0 * times)
    }
}

impl Sum for Work {
    /// The sum of counts, in the iterator's order (a fixed order keeps the sum bit-for-bit reproducible,
    /// `01_principles.md` §3.8). Work: none counted.
    fn sum<I: Iterator<Item = Work>>(iter: I) -> Work {
        iter.fold(Work(0.0), |sum, w| sum + w)
    }
}

#[cfg(test)]
mod tests;
