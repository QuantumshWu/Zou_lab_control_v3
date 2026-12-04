//! Exponentials (spec `10_core.md` §3.4–§3.5; owner of "指数作用", `20_ownership.md` §1).
//!
//! `expmv` by the Chebyshev (Jacobi–Anger) expansion: tA = −i(H + iK) + a scalar, H and K Hermitian, the scalar --
//! the middle of the spectral bounds -- taken out exactly; ρ ≥ ‖H‖₂ and γ ≥ ‖K‖₂, each the smaller of the Gershgorin
//! half width and the Frobenius norm off the diagonal mean; σ = max(ρ, γ). q = ⌈√(σγ)⌉ segments (q = 1 when
//! Hermitian), each a Clenshaw recurrence on X/σ with J_k generated alongside by Miller's backward recurrence; K the
//! least with 2(1 + √2)·Σ_{k>K} y^k/k! ≤ u, y = σr/2q, r = |w + √(w² − 1)|, w = (ρ + iγ)/σ (Crouzeix–Palencia's
//! (1 + √2) bound).
//!
//! In detail, with X = itA − z = H + iK (z the scalar):
//! - e^{tA}v = e^{−iz}·e^{−iX}v, and on a segment e^{−i(σ/q)x} = J₀(σ/q) + 2Σ_{k≥1}(−i)^k J_k(σ/q) T_k(x) at x = X/σ.
//! - The numerical range of X/σ lies in the rectangle |Re| ≤ ρ/σ, |Im| ≤ γ/σ, inside the ellipse of foci ±1 through
//!   its corner w, on which |T_k| ≤ r^k; so ‖T_k(X/σ)‖ ≤ (1 + √2)r^k, and with |J_k(y')| ≤ (y'/2)^k/k! the terms past K
//!   sum to at most 2(1 + √2)Σ_{k>K} y^k/k!·‖v‖, the sum within its first term over 1 − y/(K + 2).
//! - q = ⌈√(σγ)⌉ keeps each segment's hump e^{(σ/q)(r − 1)} of order one; a segment's y is also kept within
//!   ln(f64::MAX), so that y^k/k! stays finite (the floating-point format's bound).
//! - Clenshaw: b_k = c_k v + 2(X/σ)b_{k+1} − b_{k+2} down from K, the segment's sum J₀v + (X/σ)b₁ − b₂; the J_k by
//!   Miller's J_{k−1} = (2k/y')J_k − J_{k+1} from K + 2, unnormalized, the sum divided by J₀ + 2Σ_m J_{2m} = 1 at its end.
//!
//! `expm_eig`: with a decomposition at hand, e^{tA} = V·diag(e^{tλ})·W.

use crate::complex::C64;
use crate::dense::{larger, Mat};
use crate::eig::Eig;
use crate::units::UNIT_ROUNDOFF;
use crate::work::{Work, COMPLEX, DIVISION, ELEMENTARY, MOVED};

/// e^{tA}·v (spec §3.4). Owner: "指数作用". Precondition: A square, v of its dimension, t finite. Guarantee: error ≤
/// u·‖v‖ times the segments q. Work: per segment K + 1 matrix-vector products (n² `COMPLEX` each) plus the bounds'
/// and the scaling's n² each.
pub fn expmv(a: &Mat, t: f64, v: &[C64]) -> (Vec<C64>, Work) {
    let n = v.len();
    assert_eq!((a.rows, a.cols), (n, n), "the exponential of a {}x{} matrix on a vector of {n}", a.rows, a.cols);
    assert!(t.is_finite(), "the exponential at t = {t}");
    let nn = (n * n) as f64;
    // X = itA, its bounds and scalar part, then X − z.
    let turn = C64::new(0.0, t);
    let mut x = Mat { rows: n, cols: n, data: a.data.iter().map(|z| turn * *z).collect() };
    let (rho, gamma, scalar, mut work) = bounds(&x);
    work += Work(nn * COMPLEX);
    for i in 0..n {
        x.data[i * n + i] -= scalar;
    }
    let (parts, terms) = plan(rho, gamma);
    work += Work(4.0 * DIVISION + 2.0 * ELEMENTARY + 4.0 * terms as f64);
    let mut out = v.to_vec();
    if terms > 0 {
        let sigma = larger(rho, gamma);
        let y = sigma / parts as f64;
        // The recurrence's matrix 2X/σ.
        for z in &mut x.data {
            *z = z.scale(2.0 / sigma);
        }
        work += Work(nn * 2.0);
        let mut b1 = vec![C64::ZERO; n];
        let mut b2 = vec![C64::ZERO; n];
        for _ in 0..parts {
            let (mut above, mut here, mut even) = (0.0_f64, 1.0_f64, 0.0_f64);
            b1.fill(C64::ZERO);
            b2.fill(C64::ZERO);
            for k in (1..=terms + 2).rev() {
                if k <= terms {
                    // c_k = 2(−i)^k J_k; b_k = c_k v + (2X/σ)b_{k+1} − b_{k+2} into b_{k+2}'s place (b_{K+1} = 0).
                    let c = [C64::ONE, -C64::I, -C64::ONE, C64::I][k % 4].scale(2.0 * here);
                    for i in 0..n {
                        let product = if k < terms { row_times(&x, i, &b1) } else { C64::ZERO };
                        b2[i] = c * out[i] + product - b2[i];
                    }
                    std::mem::swap(&mut b1, &mut b2);
                }
                if k % 2 == 0 {
                    even += here;
                }
                (above, here) = (here, 2.0 * k as f64 / y * here - above);
            }
            // The segment's sum J₀v + (X/σ)b₁ − b₂ over J₀ + 2Σ_m J_{2m}.
            let norm = here + 2.0 * even;
            for i in 0..n {
                let product = row_times(&x, i, &b1);
                b2[i] = (out[i].scale(here) + product.scale(0.5) - b2[i]).scale(1.0 / norm);
            }
            std::mem::swap(&mut out, &mut b2);
            work += Work((terms as f64) * (nn + 3.0 * n as f64) * COMPLEX + (nn + 4.0 * n as f64) * COMPLEX + (terms as f64 + 2.0) * 4.0 + DIVISION);
        }
    }
    // e^{−iz}.
    let phase = (C64::new(scalar.im, -scalar.re)).exp();
    for z in out.iter_mut() {
        *z = *z * phase;
    }
    work += Work(2.0 * ELEMENTARY + COMPLEX + n as f64 * COMPLEX);
    (out, work)
}

/// Σ_j m_ij b_j of row i, in ascending j.
#[inline]
fn row_times(m: &Mat, i: usize, b: &[C64]) -> C64 {
    m.data[i * m.cols..(i + 1) * m.cols].iter().zip(b).fold(C64::ZERO, |s, (x, y)| s.mul_add(*x, *y))
}

/// (segments q, terms K) for the bounds ρ ≥ ‖H‖₂, γ ≥ ‖K‖₂ (module documentation); (1, 0) where X is zero.
fn plan(rho: f64, gamma: f64) -> (usize, usize) {
    let sigma = larger(rho, gamma);
    assert!(sigma.is_finite() && rho >= 0.0 && gamma >= 0.0, "the exponential of a matrix of bounds {rho}, {gamma}");
    if sigma == 0.0 {
        return (1, 0);
    }
    let w = C64::new(rho / sigma, gamma / sigma);
    let r = (w + (w * w - C64::ONE).sqrt()).abs();
    let parts = (larger((sigma * gamma).sqrt(), 0.5 * sigma * r / f64::MAX.ln()).ceil() as usize).max(1);
    let y = 0.5 * sigma * r / parts as f64;
    // next = y^{K+1}/(K+1)!, the tail's first term.
    let (mut terms, mut next) = (0usize, y);
    while !((terms + 2) as f64 > y && 2.0 * (1.0 + std::f64::consts::SQRT_2) * next / (1.0 - y / (terms + 2) as f64) <= UNIT_ROUNDOFF) {
        terms += 1;
        next *= y / (terms + 1) as f64;
    }
    (parts, terms)
}

/// (ρ, γ, z, work): ρ ≥ ‖H‖₂ and γ ≥ ‖K‖₂ of X − z = H + iK, H = (X + X†)/2 − Re z and K = (X − X†)/2i − Im z, at the
/// z that makes each least: of each part the lesser of the half width of its Gershgorin hull about the hull's middle
/// and its Frobenius norm about its diagonal's mean; z's two parts the middles taken.
fn bounds(x: &Mat) -> (f64, f64, C64, Work) {
    let n = x.rows;
    // Per row the off-diagonal moduli of the two parts (re: H's, im: K's), and their squares' sum.
    let mut sums = vec![(0.0_f64, 0.0_f64); n];
    let (mut sq_h, mut sq_k) = (0.0, 0.0);
    for i in 0..n {
        for j in i + 1..n {
            let (above, below) = (x.data[i * n + j], x.data[j * n + i].conj());
            let (hs, ks) = ((above + below).norm_sqr() * 0.25, (above - below).norm_sqr() * 0.25);
            sq_h += 2.0 * hs;
            sq_k += 2.0 * ks;
            let (hr, kr) = (hs.sqrt(), ks.sqrt());
            sums[i].0 += hr;
            sums[i].1 += kr;
            sums[j].0 += hr;
            sums[j].1 += kr;
        }
    }
    let mean = (0..n).fold(C64::ZERO, |s, i| s + x.data[i * n + i]).scale(1.0 / n.max(1) as f64);
    let (mut lo, mut hi) = ((f64::INFINITY, f64::INFINITY), (f64::NEG_INFINITY, f64::NEG_INFINITY));
    let (mut spread_h, mut spread_k) = (0.0, 0.0);
    for i in 0..n {
        let d = x.data[i * n + i];
        let (rh, rk) = sums[i];
        lo = (lo.0.min(d.re - rh), lo.1.min(d.im - rk));
        hi = (hi.0.max(d.re + rh), hi.1.max(d.im + rk));
        spread_h += (d.re - mean.re) * (d.re - mean.re);
        spread_k += (d.im - mean.im) * (d.im - mean.im);
    }
    let least = |lo: f64, hi: f64, squares: f64, mean: f64| {
        let (hull, frobenius) = (0.5 * (hi - lo), squares.sqrt());
        if hull <= frobenius {
            (hull, 0.5 * (lo + hi))
        } else {
            (frobenius, mean)
        }
    };
    let (rho, re) = least(lo.0, hi.0, sq_h + spread_h, mean.re);
    let (gamma, im) = least(lo.1, hi.1, sq_k + spread_k, mean.im);
    let pairs = (n * n.saturating_sub(1) / 2) as f64;
    let work = Work(pairs * (4.0 * MOVED + 8.0 + 2.0 * DIVISION + 8.0) + n as f64 * 10.0 + 2.0 * DIVISION);
    (rho, gamma, C64::new(re, im), work)
}

/// e^{tA} = V·diag(e^{tλ})·W from A's decomposition (spec §3.5). Precondition: `eig` is A's. Guarantee: within
/// n·u·κ₂ of the exact. Work: n `ELEMENTARY` + n² `COMPLEX` + n³ `COMPLEX`.
pub fn expm_eig(eig: &Eig, t: f64) -> (Mat, Work) {
    let n = eig.values.len();
    let mut scaled = eig.right.clone();
    for k in 0..n {
        let e = eig.values[k].scale(t).exp();
        for r in 0..n {
            scaled.data[r * n + k] = scaled.data[r * n + k] * e;
        }
    }
    let (m, work) = Mat::mul(&scaled, &eig.left);
    (m, work + Work(n as f64 * (ELEMENTARY + COMPLEX) + (n * n) as f64 * COMPLEX))
}

#[cfg(test)]
mod tests;
