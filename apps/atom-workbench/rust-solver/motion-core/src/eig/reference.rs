//! The general complex eigen-decomposition as it stood before the working-memory interface (round 14): the tests'
//! reference, bit for bit and in time, for `general` (test builds only).
//!
//! 1. Householder reduction to Hessenberg form, H = Q†AQ (`hessenberg`).
//! 2. The single-shift implicit complex QR on H to the Schur form T = Q†AQ, the rotations accumulated in Q (`schur`),
//!    as LAPACK zlahqr does it:
//!    - a subdiagonal element is zero where it is below the safe minimum's scale, or where it is within the precision
//!      of its diagonal neighbours and Ahues & Tisseur's test passes;
//!    - the shift is Wilkinson's, the eigenvalue of the trailing 2 × 2 nearer its corner; every tenth iteration of a
//!      window an exceptional shift (0.75 of the subdiagonal's size off the top corner, every twentieth off the
//!      bottom one);
//!    - past 30n iterations in all: `EigError`.
//! 3. T's right eigenvectors by back substitution upwards (LAPACK ztrevc): x_k = 1, x_j = −Σ_{l>j} t_jl x_l/(t_jj − t_kk),
//!    a denominator below max(ε·|t_kk|, the safe minimum's scale) taken at it; V = Q·X, its columns of unit 2-norm.
//! 4. W = V⁻¹ by LU; the conditions ‖w_k‖‖v_k‖/|w_k v_k| and κ₂ = ‖V‖₂‖W‖₂ (exact 2-norms).

use super::{reflector, Eig, EigError};
use crate::complex::C64;
use crate::dense::{Lu, Mat};
use crate::work::{Work, COMPLEX, DIVISION};

/// The relative precision LAPACK's tests read ('P' = ε·base): f64::EPSILON.
const ULP: f64 = f64::EPSILON;

/// `kappa`: whether κ₂ is computed (its two 2-norms); NaN where not.
pub(super) fn eig(a: &Mat, kappa: bool) -> Result<(Eig, Work), EigError> {
    let n = a.rows;
    assert_eq!(n, a.cols, "the eigen-decomposition of a {}x{} matrix", a.rows, a.cols);
    if n == 0 {
        return Ok((Eig { values: vec![], right: Mat::zeros(0, 0), left: Mat::zeros(0, 0), cond: vec![], kappa2: 1.0 }, Work(0.0)));
    }
    let mut h = a.clone();
    let mut q = Mat::identity(n);
    let mut work = hessenberg(&mut h, &mut q);
    let iterations = schur(&mut h, &mut q, &mut work).map_err(|iterations| EigError { dimension: n, iterations })?;
    let failed = EigError { dimension: n, iterations };
    let values: Vec<C64> = (0..n).map(|i| h.data[i * n + i]).collect();
    // T's eigenvectors, column k in x[k·n..]: x_k = 1, upwards.
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    let mut right = Mat::zeros(n, n);
    let mut x = vec![C64::ZERO; n];
    for k in 0..n {
        x.fill(C64::ZERO);
        x[k] = C64::ONE;
        let lambda = values[k];
        let floor = (ULP * lambda.abs1()).max(small);
        for j in (0..k).rev() {
            let s = (j + 1..=k).fold(C64::ZERO, |s, l| s.mul_add(h.data[j * n + l], x[l]));
            let mut d = h.data[j * n + j] - lambda;
            if d.abs1() < floor {
                d = C64::real(floor);
            }
            x[j] = -(s / d);
        }
        // Column k of V = Q·X (X upper triangular), then of unit 2-norm.
        let mut norm = 0.0;
        for r in 0..n {
            let z = (0..=k).fold(C64::ZERO, |s, l| s.mul_add(q.data[r * n + l], x[l]));
            right.data[r * n + k] = z;
            norm += z.norm_sqr();
        }
        let norm = norm.sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(failed);
        }
        for r in 0..n {
            right.data[r * n + k] = right.data[r * n + k].scale(1.0 / norm);
        }
        let kf = k as f64;
        work.0 += kf * (kf + 1.0) / 2.0 * COMPLEX + kf * (DIVISION + 2.0 * COMPLEX + 2.0) + n as f64 * (kf + 1.0) * COMPLEX + n as f64 * 5.0 + DIVISION;
    }
    let (lu, w) = Lu::factor(&right).map_err(|_| failed)?;
    work += w;
    let (left, w) = lu.inverse();
    work += w;
    if !left.data.iter().all(|z| z.is_finite()) {
        return Err(failed);
    }
    let cond = (0..n)
        .map(|k| {
            let wk = &left.data[k * n..(k + 1) * n];
            let wn = wk.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            let vn = (0..n).map(|r| right.data[r * n + k].norm_sqr()).sum::<f64>().sqrt();
            let dot = (0..n).fold(C64::ZERO, |s, r| s.mul_add(wk[r], right.data[r * n + k]));
            wn * vn / dot.abs()
        })
        .collect();
    work.0 += (n * n) as f64 * (6.0 + COMPLEX) + n as f64 * 3.0 * DIVISION;
    if !kappa {
        return Ok((Eig { values, right, left, cond, kappa2: f64::NAN }, work));
    }
    let (vn, w) = right.norm2()?;
    work += w;
    let (wn, w) = left.norm2()?;
    work += w;
    Ok((Eig { values, right, left, cond, kappa2: vn * wn }, work))
}

/// H ← Q†HQ Hessenberg by Householder reflectors from both sides, Q ← Q·P_k. Returns the work, counted as it runs.
fn hessenberg(h: &mut Mat, q: &mut Mat) -> Work {
    let n = h.rows;
    let mut work = 0.0;
    let mut v = vec![C64::ZERO; n];
    let mut s = vec![C64::ZERO; n];
    for k in 0..n.saturating_sub(2) {
        let lo = k + 1;
        let m = (n - lo) as f64;
        for i in lo..n {
            v[i] = h.data[i * n + k];
        }
        work += 3.0 * m + 2.0 * DIVISION + 3.0 * COMPLEX + 2.0 * m;
        let Some((beta, top)) = reflector(&mut v[lo..]) else {
            continue;
        };
        // From the left on rows lo..n, columns k + 1..n: s_j = βΣ_i v̄_i h_ij, h_ij −= v_i s_j.
        for j in lo..n {
            s[j] = (lo..n).fold(C64::ZERO, |acc, i| acc.mul_add(v[i].conj(), h.data[i * n + j])).scale(beta);
        }
        for i in lo..n {
            for j in lo..n {
                let x = &mut h.data[i * n + j];
                *x -= v[i] * s[j];
            }
        }
        h.data[lo * n + k] = top;
        for i in lo + 1..n {
            h.data[i * n + k] = C64::ZERO;
        }
        // From the right on every row, columns lo..n: t = βHv, h_ij −= t_i v̄_j; Q the same.
        for mat in [&mut *h, &mut *q] {
            for r in 0..n {
                let row = &mut mat.data[r * n + lo..(r + 1) * n];
                let t = row.iter().zip(&v[lo..]).fold(C64::ZERO, |acc, (x, y)| acc.mul_add(*x, *y)).scale(beta);
                for (x, y) in row.iter_mut().zip(&v[lo..]) {
                    *x -= t * y.conj();
                }
            }
        }
        work += 2.0 * m * m * COMPLEX + 4.0 * n as f64 * m * COMPLEX;
    }
    Work(work)
}

/// The Givens rotation G = [[c, s], [−s̄, c]] (c real) with G·[x, y]ᵀ = [r, 0]ᵀ. Work: 2·`DIVISION` + ~12.
fn givens(x: C64, y: C64) -> (f64, C64) {
    if y.re == 0.0 && y.im == 0.0 {
        return (1.0, C64::ZERO);
    }
    let ax = x.abs();
    if ax == 0.0 {
        return (0.0, y.conj().scale(1.0 / y.abs()));
    }
    let norm = ax.hypot(y.abs());
    (ax / norm, x.scale(1.0 / ax) * y.conj().scale(1.0 / norm))
}

/// Whether the subdiagonal element h[k, k − 1] of the window starting at `l` and ending at `i` is negligible (LAPACK
/// zlahqr's test with Ahues & Tisseur's refinement).
fn negligible(h: &Mat, k: usize, l: usize, i: usize, small: f64) -> bool {
    let n = h.cols;
    let at = |r: usize, c: usize| h.data[r * n + c];
    let sub = at(k, k - 1).abs1();
    if sub <= small {
        return true;
    }
    let mut test = at(k - 1, k - 1).abs1() + at(k, k).abs1();
    if test == 0.0 {
        if k >= l + 2 {
            test += at(k - 1, k - 2).abs1();
        }
        if k < i {
            test += at(k + 1, k).abs1();
        }
    }
    if sub > ULP * test {
        return false;
    }
    let up = at(k - 1, k).abs1();
    let (ab, ba) = (sub.max(up), sub.min(up));
    let diff = (at(k - 1, k - 1) - at(k, k)).abs1();
    let corner = at(k, k).abs1();
    let (aa, bb) = (corner.max(diff), corner.min(diff));
    let s = aa + ab;
    ba * (ab / s) <= small.max(ULP * (bb * (aa / s)))
}

/// The Schur form by the single-shift implicit QR on the Hessenberg H, the rotations accumulated into Q. Ok with the
/// iterations taken, Err with them past 30n.
fn schur(h: &mut Mat, q: &mut Mat, work: &mut Work) -> Result<usize, usize> {
    let n = h.rows;
    let most = 30 * n;
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    let (mut total, mut i) = (0usize, n - 1);
    let mut its = 0usize;
    while i > 0 {
        // The window [l, i]: the lowest negligible subdiagonal above i.
        let mut l = 0;
        for k in (1..=i).rev() {
            if negligible(h, k, 0, i, small) {
                h.data[k * n + k - 1] = C64::ZERO;
                l = k;
                break;
            }
        }
        work.0 += 20.0 * (i - l + 1) as f64;
        if l == i {
            i -= 1;
            its = 0;
            continue;
        }
        total += 1;
        its += 1;
        if total > most {
            return Err(total);
        }
        let at = |h: &Mat, r: usize, c: usize| h.data[r * n + c];
        let mu = if its % 20 == 0 {
            at(h, i, i) + C64::real(0.75 * at(h, i, i - 1).abs1())
        } else if its % 10 == 0 {
            at(h, l, l) + C64::real(0.75 * at(h, l + 1, l).abs1())
        } else {
            let t = at(h, i, i);
            let u = at(h, i - 1, i).sqrt() * at(h, i, i - 1).sqrt();
            let s = u.abs1();
            if s == 0.0 {
                t
            } else {
                let x = (at(h, i - 1, i - 1) - t).scale(0.5);
                let sx = x.abs1();
                let s = s.max(sx);
                let (xs, us) = (x.scale(1.0 / s), u.scale(1.0 / s));
                let mut y = (xs * xs + us * us).sqrt().scale(s);
                if sx > 0.0 {
                    let unit = x.scale(1.0 / sx);
                    if unit.re * y.re + unit.im * y.im < 0.0 {
                        y = -y;
                    }
                }
                t - u * (u / (x + y))
            }
        };
        *work += Work(8.0 * DIVISION + 12.0 * COMPLEX);
        // The bulge chased down the window.
        for k in l..i {
            let (x, y) = if k == l { (at(h, k, k) - mu, at(h, k + 1, k)) } else { (at(h, k, k - 1), at(h, k + 1, k - 1)) };
            let (c, s) = givens(x, y);
            let from = if k == l { l } else { k - 1 };
            // Rows k, k + 1 by G, from the bulge's column to the end (the whole Schur form is kept).
            for j in from..n {
                let (a, b) = (at(h, k, j), at(h, k + 1, j));
                h.data[k * n + j] = a.scale(c) + s * b;
                h.data[(k + 1) * n + j] = b.scale(c) - s.conj() * a;
            }
            if k > l {
                h.data[(k + 1) * n + k - 1] = C64::ZERO;
            }
            // Columns k, k + 1 by G† on the rows above the window's next bulge, and on Q.
            let rows = (k + 2).min(i) + 1;
            for (mat, rows) in [(&mut *h, rows), (&mut *q, n)] {
                for r in 0..rows {
                    let (a, b) = (mat.data[r * n + k], mat.data[r * n + k + 1]);
                    mat.data[r * n + k] = a.scale(c) + b * s.conj();
                    mat.data[r * n + k + 1] = b.scale(c) - a * s;
                }
            }
            *work += Work(2.0 * DIVISION + 12.0 + 4.0 * COMPLEX * ((n - from) + rows + n) as f64);
        }
    }
    Ok(total)
}
