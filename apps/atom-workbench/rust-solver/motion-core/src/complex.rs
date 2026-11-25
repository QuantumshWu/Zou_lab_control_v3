//! Complex numbers (spec `10_core.md` §2): `C64 { re, im }` with multiply, add, multiply-add, conjugate, squared
//! modulus and cis. A complex multiply or multiply-add counts `COMPLEX` (`work.rs`); the operators count nothing
//! themselves -- the algorithm that uses them counts its own work (`10_core.md` §5).

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// A complex number re + i·im (f64 parts).
/// Laid out as two f64 side by side, re first (`repr(C)`): the vector kernels read it so (`eig::general::simd`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
    pub const ONE: C64 = C64 { re: 1.0, im: 0.0 };
    pub const I: C64 = C64 { re: 0.0, im: 1.0 };

    /// re + i·im.
    #[inline]
    pub const fn new(re: f64, im: f64) -> C64 {
        C64 { re, im }
    }
    /// The real number x.
    #[inline]
    pub const fn real(x: f64) -> C64 {
        C64 { re: x, im: 0.0 }
    }
    /// The conjugate re − i·im. Guarantee: exact.
    #[inline]
    pub fn conj(self) -> C64 {
        C64 { re: self.re, im: -self.im }
    }
    /// |z|² = re² + im². Guarantee: within γ₂ of the exact value. Work: 3.
    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    /// |z|, computed without overflow or underflow of the squares (hypot). Work: `DIVISION` + 3.
    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    /// e^{iφ} = cos φ + i sin φ. Work: `ELEMENTARY`.
    #[inline]
    pub fn cis(phi: f64) -> C64 {
        let (sin, cos) = phi.sin_cos();
        C64 { re: cos, im: sin }
    }
    /// e^z. Work: 2·`ELEMENTARY` + `COMPLEX`.
    #[inline]
    pub fn exp(self) -> C64 {
        C64::cis(self.im).scale(self.re.exp())
    }
    /// self + a·b, one complex multiply-add. Work: `COMPLEX`.
    #[inline]
    pub fn mul_add(self, a: C64, b: C64) -> C64 {
        self + a * b
    }
    /// The real multiple x·z. Work: 2.
    #[inline]
    pub fn scale(self, x: f64) -> C64 {
        C64 { re: self.re * x, im: self.im * x }
    }
    /// |re| + |im|, the modulus LAPACK's tests and pivots compare (cabs1): within a factor √2 of |z|. Work: 1.
    #[inline]
    pub(crate) fn abs1(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
    /// The principal square root (Re ≥ 0, the cut on the negative axis with Im's sign): t = √((|re| + |z|)/2), then
    /// (t, im/2t) for re ≥ 0 and (|im|/2t, ±t) otherwise -- no cancellation in either part. Work: 2·`DIVISION` + 8.
    #[inline]
    pub(crate) fn sqrt(self) -> C64 {
        if self.re == 0.0 && self.im == 0.0 {
            return C64::ZERO;
        }
        let t = (0.5 * (self.re.abs() + self.abs())).sqrt();
        if self.re >= 0.0 {
            C64 { re: t, im: self.im / (2.0 * t) }
        } else {
            C64 { re: self.im.abs() / (2.0 * t), im: t.copysign(self.im) }
        }
    }
    /// Whether both parts are finite.
    #[inline]
    pub(crate) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl Add for C64 {
    type Output = C64;
    #[inline]
    fn add(self, o: C64) -> C64 {
        C64 { re: self.re + o.re, im: self.im + o.im }
    }
}
impl Sub for C64 {
    type Output = C64;
    #[inline]
    fn sub(self, o: C64) -> C64 {
        C64 { re: self.re - o.re, im: self.im - o.im }
    }
}
impl Mul for C64 {
    type Output = C64;
    #[inline]
    fn mul(self, o: C64) -> C64 {
        C64 { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
}
impl Mul<f64> for C64 {
    type Output = C64;
    #[inline]
    fn mul(self, x: f64) -> C64 {
        self.scale(x)
    }
}
impl Div for C64 {
    type Output = C64;
    /// The quotient by Smith's scaling (no overflow of |o|²). Work: `DIVISION` + 2·`COMPLEX`.
    #[inline]
    fn div(self, o: C64) -> C64 {
        if o.re.abs() >= o.im.abs() {
            let r = o.im / o.re;
            let d = o.re + o.im * r;
            C64 { re: (self.re + self.im * r) / d, im: (self.im - self.re * r) / d }
        } else {
            let r = o.re / o.im;
            let d = o.re * r + o.im;
            C64 { re: (self.re * r + self.im) / d, im: (self.im * r - self.re) / d }
        }
    }
}
impl Neg for C64 {
    type Output = C64;
    #[inline]
    fn neg(self) -> C64 {
        C64 { re: -self.re, im: -self.im }
    }
}
impl AddAssign for C64 {
    #[inline]
    fn add_assign(&mut self, o: C64) {
        *self = *self + o;
    }
}
impl SubAssign for C64 {
    #[inline]
    fn sub_assign(&mut self, o: C64) {
        *self = *self - o;
    }
}
impl MulAssign for C64 {
    #[inline]
    fn mul_assign(&mut self, o: C64) {
        *self = *self * o;
    }
}

#[cfg(test)]
mod tests;
