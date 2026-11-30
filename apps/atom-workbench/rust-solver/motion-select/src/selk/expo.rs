//! LIMIT-K round 7 (item 2), research: the frozen cell's exponential without the eigen-decomposition.
//!
//! A frozen node needs e^{Λδ} for two offsets only (to the boundary with the next node and from the boundary with the
//! previous one); the advance applies it to the variants' columns, the candidate's records keep it as a map. Taylor's
//! series of degree 16 by Paterson–Stockmeyer on Λ's powers Λ², Λ³, Λ⁴ (made once a node, shared by both offsets):
//! three products an offset, after a scaling by 2^j with ‖Λδ‖₁/2^j ≤ θ = 0.8 and j squarings. The truncation
//! θ¹⁷/17!·1/(1 − θ/18) = 6.6e-17 is below the unit round-off; the rounding of the Horner sums of non-negative
//! coefficients is within γ_{17·k}·e^{‖Λδ‖₁} of ‖x‖ (Higham §10.3), doubled at each squaring.

use motion_core::units::rounding;
use motion_core::{Mat, C64};

/// The largest ‖X‖₁ the degree-16 series is taken on.
const THETA: f64 = 0.8;
const DEGREE: usize = 16;

/// Λ and its powers Λ², Λ³, Λ⁴, and ‖Λ‖₁.
pub(crate) struct Powers {
    pub p: [Mat; 4],
    pub norm1: f64,
}

pub(crate) fn powers(l: &Mat) -> Powers {
    let l2 = super::ws::mul(l, l).into_mat();
    let l3 = super::ws::mul(&l2, l).into_mat();
    let l4 = super::ws::mul(&l2, &l2).into_mat();
    let (norm1, _) = l.norm1();
    Powers { p: [super::ws::copy(l).into_mat(), l2, l3, l4], norm1 }
}

impl Drop for Powers {
    fn drop(&mut self) {
        for m in self.p.iter_mut() {
            super::ws::give(std::mem::take(m));
        }
    }
}

/// e^{Λt} and its rounding (relative to ‖x‖ of a column it maps). `tmp` a scratch of Λ's size.
pub(crate) fn expm(pw: &Powers, t: f64, out: &mut Mat, tmp: &mut Mat) -> f64 {
    let k = pw.p[0].rows;
    let theta = pw.norm1 * t.abs();
    let mut j = 0u32;
    while theta / f64::powi(2.0, j as i32) > THETA {
        j += 1;
    }
    let h = t / f64::powi(2.0, j as i32);
    // c_m = h^m / m!
    let mut c = [0.0f64; DEGREE + 1];
    c[0] = 1.0;
    for m in 1..=DEGREE {
        c[m] = c[m - 1] * h / m as f64;
    }
    // B_i = Σ_{r<4} c_{4i+r} Λ^r (Λ⁰ = I); S = c16·Λ⁴ + B3; S = S·Λ⁴ + B_i for i = 2, 1, 0.
    let b = |i: usize, s: &mut Mat| {
        for r in 1..4 {
            let cr = c[4 * i + r];
            for (z, x) in s.data.iter_mut().zip(&pw.p[r - 1].data) {
                *z = z.mul_add(*x, C64::real(cr));
            }
        }
        for d in 0..k {
            s.data[d * k + d] += C64::real(c[4 * i]);
        }
    };
    out.rows = k;
    out.cols = k;
    out.data.clear();
    out.data.extend(pw.p[3].data.iter().map(|x| x.scale(c[DEGREE])));
    b(3, out);
    for i in (0..3).rev() {
        Mat::mul_into(out, &pw.p[3], tmp);
        std::mem::swap(out, tmp);
        b(i, out);
    }
    for _ in 0..j {
        Mat::mul_into(out, out, tmp);
        std::mem::swap(out, tmp);
    }
    rounding(17 * k) * theta.exp() * f64::powi(2.0, j as i32)
}
