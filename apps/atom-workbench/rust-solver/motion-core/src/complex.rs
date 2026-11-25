//! Complex numbers (spec `10_core.md` §2): `C64 { re, im }` with multiply, add, multiply-add, conjugate, squared
//! modulus and cis. A complex multiply or multiply-add counts `COMPLEX` (`work.rs`); the operators count nothing
//! themselves -- the algorithm that uses them counts its own work (`10_core.md` §5).

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// A complex number re + i·im (f64 parts).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
    pub const ONE: C64 = C64 { re: 1.0, im: 0.0 };
    pub const I: C64 = C64 { re: 0.0, im: 1.0 };

    /// re + i·im.
    pub const fn new(re: f64, im: f64) -> C64 {
        C64 { re, im }
    }
    /// The real number x.
    pub const fn real(x: f64) -> C64 {
        C64 { re: x, im: 0.0 }
    }
    /// The conjugate re − i·im. Guarantee: exact.
    pub fn conj(self) -> C64 {
        todo!()
    }
    /// |z|² = re² + im². Guarantee: within γ₂ of the exact value. Work: 3.
    pub fn norm_sqr(self) -> f64 {
        todo!()
    }
    /// |z|, computed without overflow or underflow of the squares (hypot). Work: `DIVISION` + 3.
    pub fn abs(self) -> f64 {
        todo!()
    }
    /// e^{iφ} = cos φ + i sin φ. Work: `ELEMENTARY`.
    pub fn cis(phi: f64) -> C64 {
        todo!()
    }
    /// e^z. Work: 2·`ELEMENTARY` + `COMPLEX`.
    pub fn exp(self) -> C64 {
        todo!()
    }
    /// self + a·b, one complex multiply-add. Work: `COMPLEX`.
    pub fn mul_add(self, a: C64, b: C64) -> C64 {
        todo!()
    }
    /// The real multiple x·z. Work: 2.
    pub fn scale(self, x: f64) -> C64 {
        todo!()
    }
}

impl Add for C64 {
    type Output = C64;
    fn add(self, o: C64) -> C64 {
        todo!()
    }
}
impl Sub for C64 {
    type Output = C64;
    fn sub(self, o: C64) -> C64 {
        todo!()
    }
}
impl Mul for C64 {
    type Output = C64;
    fn mul(self, o: C64) -> C64 {
        todo!()
    }
}
impl Mul<f64> for C64 {
    type Output = C64;
    fn mul(self, x: f64) -> C64 {
        todo!()
    }
}
impl Div for C64 {
    type Output = C64;
    /// The quotient by Smith's scaling (no overflow of |o|²). Work: `DIVISION` + 2·`COMPLEX`.
    fn div(self, o: C64) -> C64 {
        todo!()
    }
}
impl Neg for C64 {
    type Output = C64;
    fn neg(self) -> C64 {
        todo!()
    }
}
impl AddAssign for C64 {
    fn add_assign(&mut self, o: C64) {
        todo!()
    }
}
impl SubAssign for C64 {
    fn sub_assign(&mut self, o: C64) {
        todo!()
    }
}
impl MulAssign for C64 {
    fn mul_assign(&mut self, o: C64) {
        todo!()
    }
}
