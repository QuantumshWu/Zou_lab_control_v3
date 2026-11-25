//! The Hermitian eigen-decomposition (spec `10_core.md` §3.1).
//!
//! 1. Householder tridiagonalization of the Hermitian part: at column k the reflector P_k = I − βvv† of the elements
//!    below the subdiagonal, applied from both sides by the rank-2 update A ← A − vw† − wv† (p = βAv,
//!    w = p − (β/2)(v†p)v), and accumulated, Q ← Q·P_k. A = Q·T·Q†, T Hermitian tridiagonal.
//! 2. The phases: D = diag(δ), δ₀ = 1, δ_{i+1} = δ_i·e_i/|e_i| (e_i = T_{i+1,i}), makes T' = D†TD real symmetric with
//!    the off-diagonal |e_i|; the eigenvectors start as the columns of Q·D.
//! 3. The implicit QL with Wilkinson's shift (the eigenvalue of the leading 2 × 2 nearer d_l), Numerical Recipes'
//!    tqli, its rotations applied to the complex columns directly. An off-diagonal element is zero once
//!    |e_m| ≤ u·(|d_m| + |d_{m+1}|). Past 30n iterations in all: `EigError`.
//! 4. λ sorted ascending (total order), the columns with them.

use super::{reflector, EigError, Eigh};
use crate::complex::C64;
use crate::dense::Mat;
use crate::units::UNIT_ROUNDOFF;
use crate::work::{Work, COMPLEX, DIVISION, MOVED};

pub(super) fn eigh(a: &Mat) -> Result<(Eigh, Work), EigError> {
    let n = a.rows;
    assert_eq!(n, a.cols, "the Hermitian eigen-decomposition of a {}x{} matrix", a.rows, a.cols);
    let mut work = 0.0;
    // The Hermitian part.
    let mut h = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            h.data[i * n + j] = (a.data[i * n + j] + a.data[j * n + i].conj()).scale(0.5);
        }
    }
    work += (n * n) as f64 * 4.0;
    let mut q = Mat::identity(n);
    let mut v = vec![C64::ZERO; n];
    let mut w = vec![C64::ZERO; n];
    for k in 0..n.saturating_sub(2) {
        let lo = k + 1;
        let m = (n - lo) as f64;
        for i in lo..n {
            v[i] = h.data[i * n + k];
        }
        work += 3.0 * m + 2.0 * DIVISION + 3.0 * COMPLEX + m * MOVED;
        let Some((beta, top)) = reflector(&mut v[lo..]) else {
            continue;
        };
        // p = βAv on the trailing block, then w = p − (β/2)(v†p)v.
        for i in lo..n {
            let row = &h.data[i * n + lo..(i + 1) * n];
            w[i] = row.iter().zip(&v[lo..]).fold(C64::ZERO, |s, (x, y)| s.mul_add(*x, *y)).scale(beta);
        }
        let vp = (lo..n).fold(C64::ZERO, |s, i| s.mul_add(v[i].conj(), w[i]));
        let half = vp.scale(0.5 * beta);
        for i in lo..n {
            w[i] -= half * v[i];
        }
        // A ← A − vw† − wv† on the trailing block; column and row k exactly the reflected ones.
        for i in lo..n {
            let (vi, wi) = (v[i], w[i]);
            for j in lo..n {
                let x = &mut h.data[i * n + j];
                *x -= vi * w[j].conj() + wi * v[j].conj();
            }
        }
        for i in lo..n {
            let z = if i == lo { top } else { C64::ZERO };
            h.data[i * n + k] = z;
            h.data[k * n + i] = z.conj();
        }
        // Q ← Q − β(Qv)v† on Q's columns lo..n.
        for r in 0..n {
            let row = &mut q.data[r * n + lo..(r + 1) * n];
            let s = row.iter().zip(&v[lo..]).fold(C64::ZERO, |s, (x, y)| s.mul_add(*x, *y)).scale(beta);
            for (x, y) in row.iter_mut().zip(&v[lo..]) {
                *x -= s * y.conj();
            }
        }
        work += m * m * COMPLEX + 2.0 * m * COMPLEX + 2.0 * m * m * COMPLEX + 2.0 * n as f64 * m * COMPLEX;
    }
    // The real tridiagonal T' = D†TD and the columns of Q·D.
    let mut d: Vec<f64> = (0..n).map(|i| h.data[i * n + i].re).collect();
    let mut e = vec![0.0; n];
    let mut delta = C64::ONE;
    for i in 0..n {
        if i > 0 {
            for r in 0..n {
                q.data[r * n + i] = q.data[r * n + i] * delta;
            }
            work += n as f64 * COMPLEX;
        }
        if i + 1 < n {
            let sub = h.data[(i + 1) * n + i];
            let size = sub.abs();
            e[i] = size;
            if size > 0.0 {
                delta = delta * sub.scale(1.0 / size);
            }
            work += 2.0 * DIVISION + 4.0 + COMPLEX;
        }
    }
    ql(&mut d, &mut e, &mut q, &mut work).map_err(|iterations| EigError { dimension: n, iterations })?;
    // λ ascending, the columns with them.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let values: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let mut vectors = Mat::zeros(n, n);
    for (c, &o) in order.iter().enumerate() {
        for r in 0..n {
            vectors.data[r * n + c] = q.data[r * n + o];
        }
    }
    work += (n * n) as f64 * MOVED + n as f64 * (n as f64).log2().max(1.0);
    Ok((Eigh { values, vectors }, Work(work)))
}

/// The implicit QL with Wilkinson's shift on the real tridiagonal (d, e), e[i] coupling i and i + 1 (e[n − 1] = 0),
/// the rotations applied to the columns of `z` (Numerical Recipes §11.4, tqli). Returns the iterations, or Err with
/// them past 30n.
fn ql(d: &mut [f64], e: &mut [f64], z: &mut Mat, work: &mut f64) -> Result<usize, usize> {
    let n = d.len();
    let most = 30 * n;
    let mut iterations = 0;
    for l in 0..n {
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= UNIT_ROUNDOFF * dd {
                    break;
                }
                m += 1;
            }
            *work += 4.0 * (m - l + 1) as f64;
            if m == l {
                break;
            }
            iterations += 1;
            if iterations > most {
                return Err(iterations);
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0_f64, 1.0_f64, 0.0_f64);
            let mut underflow = false;
            *work += 4.0 * DIVISION + 8.0;
            let mut i = m;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for row in z.data.chunks_exact_mut(n) {
                    let f = row[i + 1];
                    row[i + 1] = row[i].scale(s) + f.scale(c);
                    row[i] = row[i].scale(c) - f.scale(s);
                }
                *work += 4.0 * DIVISION + 12.0 + 8.0 * n as f64;
            }
            if underflow {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    Ok(iterations)
}
