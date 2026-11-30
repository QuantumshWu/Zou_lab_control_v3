//! The general complex eigen-decomposition (spec `10_core.md` §3.2).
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
//! 4. W = V⁻¹ by LU; the conditions ‖w_k‖‖v_k‖/|w_k v_k| and κ₂ = ‖V‖₂‖V⁻¹‖₂ as a strict upper bound (`kappa`).
//!
//! **The working memory** (`EigScratch`; the prototype's `Eigen::decompose` on buffers of its own 【原型 t:linalg.rs
//! l.989–1053】【判定 第十四轮】): H row by row, Q column by column (a column's numbers side by side, as the rotations
//! and the sums take them), T's eigenvector column, the reflection's vector and sums, V's LU factors and pivots -- kept
//! between calls and resized only where n changes, so a caller that decomposes many matrices of one size allocates
//! nothing after the first. The results go into an `Eig` the caller keeps likewise (`eig_in`).
//!
//! **The rotations** take two numbers a 256-bit vector where the build has AVX2 (`simd`), each product and each sum
//! the scalar operators' own in the same order. The QR's moduli (`givens`, the shift's roots) are √(a² + b²) where
//! that neither overflows nor underflows, `hypot` only outside (`hypotenuse`): within 1.5 ulp of `hypot`, so the
//! decomposition differs from the `hypot` one by rounding alone, at a fraction of its cost.
//!
//! **About a centre** (`EigOptions::centre`; the prototype's traceless Ĥ₀ 【原型 t:spectral.rs l.1390–1410】, as
//! motion-step's picture did it, f393ef05): A − c·I decomposed, c the mean of the diagonal's real parts, and c added
//! back to every value (a real shift moves no eigenvector); the QR's deflation and the residual then stand at the
//! round-off of the spread, not of the offset.

use super::{reflector, Eig, EigError};
use crate::complex::C64;
use crate::dense::Mat;
use crate::work::{Work, COMPLEX, DIVISION, MOVED};

/// The relative precision LAPACK's tests read ('P' = ε·base): f64::EPSILON.
const ULP: f64 = f64::EPSILON;

/// What an `eig_in` computes beside λ, V, W and the conditions (spec §3.2).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EigOptions {
    /// κ₂ = ‖V‖₂‖W‖₂ (its two 2-norms); NaN where false.
    pub kappa: bool,
    /// Decompose about the centre c = mean Re a_ii: A − c·I, c added back to the values (module documentation).
    pub centre: bool,
}

/// The working memory of the general eigen-decomposition (module documentation), kept by the caller between calls.
#[derive(Clone, Debug, Default)]
pub struct EigScratch {
    n: usize,
    /// H, then T, row by row (n × n).
    h: Vec<C64>,
    /// Q column by column (n × n).
    q: Vec<C64>,
    /// T's eigenvector column, the reflection's vector and its sums (n each).
    x: Vec<C64>,
    v: Vec<C64>,
    s: Vec<C64>,
    /// V's LU factors (n × n, row by row) and pivots.
    lu: Vec<C64>,
    pivots: Vec<usize>,
}

impl EigScratch {
    /// Empty scratch, sized at its first use.
    pub fn new() -> EigScratch {
        EigScratch::default()
    }
    fn size(&mut self, n: usize) {
        if self.n != n || self.h.len() != n * n {
            self.n = n;
            for b in [&mut self.h, &mut self.q, &mut self.lu] {
                b.clear();
                b.resize(n * n, C64::ZERO);
            }
            for b in [&mut self.x, &mut self.v, &mut self.s] {
                b.clear();
                b.resize(n, C64::ZERO);
            }
            self.pivots.clear();
            self.pivots.resize(n, 0);
        }
    }
}

/// An n × n `Mat`, its storage kept.
fn shape(m: &mut Mat, n: usize) {
    m.rows = n;
    m.cols = n;
    m.data.resize(n * n, C64::ZERO);
}

/// `kappa`: whether κ₂ is computed (its two 2-norms); NaN where not. On scratch and results of its own.
pub(super) fn eig(a: &Mat, kappa: bool) -> Result<(Eig, Work), EigError> {
    let mut out = Eig::default();
    let work = eig_in(a, EigOptions { kappa, centre: false }, &mut EigScratch::new(), &mut out)?;
    Ok((out, work))
}

/// The general decomposition into the caller's `out` on the caller's scratch (module documentation). Precondition: A
/// square. Guarantee: `eig`'s, bit for bit; with `centre`, the decomposition of A − c·I with c added back to the
/// values. Work: `eig`'s, and 2n for the centre.
pub fn eig_in(a: &Mat, options: EigOptions, scratch: &mut EigScratch, out: &mut Eig) -> Result<Work, EigError> {
    let n = a.rows;
    assert_eq!(n, a.cols, "the eigen-decomposition of a {}x{} matrix", a.rows, a.cols);
    out.values.clear();
    out.cond.clear();
    shape(&mut out.right, n);
    shape(&mut out.left, n);
    if n == 0 {
        out.kappa2 = 1.0;
        return Ok(Work(0.0));
    }
    scratch.size(n);
    let EigScratch { h, q, x, v, s, lu, pivots, .. } = scratch;
    h.copy_from_slice(&a.data);
    let mut centre = 0.0;
    let mut work = Work(0.0);
    if options.centre {
        centre = (0..n).map(|i| a.data[i * n + i].re).sum::<f64>() / n as f64;
        for i in 0..n {
            h[i * n + i] -= C64::real(centre);
        }
        work.0 += (2 * n) as f64;
    }
    for (k, column) in q.chunks_exact_mut(n).enumerate() {
        column.fill(C64::ZERO);
        column[k] = C64::ONE;
    }
    work += hessenberg(h, q, v, s, n);
    let iterations = schur(h, q, n, &mut work).map_err(|iterations| EigError { dimension: n, iterations })?;
    let failed = EigError { dimension: n, iterations };
    out.values.extend((0..n).map(|i| h[i * n + i]));
    // T's eigenvectors, x_k = 1, upwards; column k of V = Q·X (X upper triangular) gathered in s, then of unit 2-norm.
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    let right = &mut out.right.data;
    for k in 0..n {
        x.fill(C64::ZERO);
        x[k] = C64::ONE;
        let lambda = out.values[k];
        let floor = (ULP * lambda.abs1()).max(small);
        for j in (0..k).rev() {
            let row = &h[j * n..(j + 1) * n];
            let sum = (j + 1..=k).fold(C64::ZERO, |acc, l| acc.mul_add(row[l], x[l]));
            let mut d = row[j] - lambda;
            if d.abs1() < floor {
                d = C64::real(floor);
            }
            x[j] = -(sum / d);
        }
        s.fill(C64::ZERO);
        for (column, &f) in q.chunks_exact(n).zip(x.iter()).take(k + 1) {
            for (z, y) in s.iter_mut().zip(column) {
                *z = z.mul_add(*y, f);
            }
        }
        let norm = s.iter().fold(0.0, |acc, z| acc + z.norm_sqr()).sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(failed);
        }
        for (r, z) in s.iter().enumerate() {
            right[r * n + k] = z.scale(1.0 / norm);
        }
        let kf = k as f64;
        work.0 += kf * (kf + 1.0) / 2.0 * COMPLEX + kf * (DIVISION + 2.0 * COMPLEX + 2.0) + n as f64 * (kf + 1.0) * COMPLEX + n as f64 * 5.0 + DIVISION;
    }
    // W = V⁻¹: V's LU and the solve on the identity, `Lu::factor`'s and `Lu::solve`'s steps in place.
    lu.copy_from_slice(right);
    work += factor(lu, pivots, n).map_err(|_| failed)?;
    work += inverse(lu, pivots, n, &mut out.left.data);
    if !out.left.data.iter().all(|z| z.is_finite()) {
        return Err(failed);
    }
    let (right, left) = (&out.right.data, &out.left.data);
    out.cond.extend((0..n).map(|k| {
        let wk = &left[k * n..(k + 1) * n];
        let wn = wk.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let vn = (0..n).map(|r| right[r * n + k].norm_sqr()).sum::<f64>().sqrt();
        let dot = (0..n).fold(C64::ZERO, |acc, r| acc.mul_add(wk[r], right[r * n + k]));
        wn * vn / dot.abs()
    }));
    work.0 += (n * n) as f64 * (6.0 + COMPLEX) + n as f64 * 3.0 * DIVISION;
    if options.centre {
        for value in out.values.iter_mut() {
            *value = *value + C64::real(centre);
        }
    }
    out.kappa2 = f64::NAN;
    if options.kappa {
        let (kappa, w, _) = super::kappa::kappa2_steps(&out.right, &out.left);
        work += w;
        out.kappa2 = kappa;
    }
    Ok(work)
}

/// LIMIT-K round 7 (item 2), research: the eigenvalues alone (LAPACK zlahqr with WANTT = WANTZ = false): the same
/// Householder reduction without Q, the same QR on the active window alone (rows k, k + 1 from the bulge's column to
/// the window's end, columns k, k + 1 on the window's rows). A window's entries depend on the window's entries alone,
/// so the values are `eig_in`'s bit for bit, in its order. Work: counted as performed.
pub fn eigvals_in(a: &Mat, scratch: &mut EigScratch, out: &mut Vec<C64>) -> Result<Work, EigError> {
    let n = a.rows;
    out.clear();
    if n == 0 {
        return Ok(Work(0.0));
    }
    scratch.size(n);
    let EigScratch { h, v, s, .. } = scratch;
    h.copy_from_slice(&a.data);
    let mut work = Work(hessenberg_values(h, v, s, n));
    let most = 30 * n;
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    let (mut total, mut i) = (0usize, n - 1);
    let mut its = 0usize;
    while i > 0 {
        let mut l = 0;
        for k in (1..=i).rev() {
            if negligible(h, n, k, 0, i, small) {
                h[k * n + k - 1] = C64::ZERO;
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
            return Err(EigError { dimension: n, iterations: total });
        }
        let at = |h: &[C64], r: usize, c: usize| h[r * n + c];
        let mu = if its % 20 == 0 {
            at(h, i, i) + C64::real(0.75 * at(h, i, i - 1).abs1())
        } else if its % 10 == 0 {
            at(h, l, l) + C64::real(0.75 * at(h, l + 1, l).abs1())
        } else {
            let t = at(h, i, i);
            let u = root(at(h, i - 1, i)) * root(at(h, i, i - 1));
            let s = u.abs1();
            if s == 0.0 {
                t
            } else {
                let x = (at(h, i - 1, i - 1) - t).scale(0.5);
                let sx = x.abs1();
                let s = s.max(sx);
                let (xs, us) = (x.scale(1.0 / s), u.scale(1.0 / s));
                let mut y = root(xs * xs + us * us).scale(s);
                if sx > 0.0 {
                    let unit = x.scale(1.0 / sx);
                    if unit.re * y.re + unit.im * y.im < 0.0 {
                        y = -y;
                    }
                }
                t - u * (u / (x + y))
            }
        };
        work += Work(8.0 * DIVISION + 12.0 * COMPLEX);
        for k in l..i {
            let (x, y) = if k == l { (at(h, k, k) - mu, at(h, k + 1, k)) } else { (at(h, k, k - 1), at(h, k + 1, k - 1)) };
            let (c, s) = givens(x, y);
            let from = if k == l { l } else { k - 1 };
            {
                let (upper, lower) = h.split_at_mut((k + 1) * n);
                rotate_rows(&mut upper[k * n + from..k * n + i + 1], &mut lower[from..i + 1], c, s);
            }
            if k > l {
                h[(k + 1) * n + k - 1] = C64::ZERO;
            }
            let rows = (k + 2).min(i) + 1;
            turn(&mut h[l * n..], n, k, rows - l, c, s);
            work += Work(2.0 * DIVISION + 12.0 + 4.0 * COMPLEX * ((i + 1 - from) + (rows - l)) as f64);
        }
    }
    out.extend((0..n).map(|i| h[i * n + i]));
    Ok(work)
}

/// `hessenberg` without Q (the same steps on H, so the same H bit for bit).
fn hessenberg_values(h: &mut [C64], v: &mut [C64], s: &mut [C64], n: usize) -> f64 {
    let mut work = 0.0;
    for k in 0..n.saturating_sub(2) {
        let lo = k + 1;
        let m = (n - lo) as f64;
        for i in lo..n {
            v[i] = h[i * n + k];
        }
        work += 3.0 * m + 2.0 * DIVISION + 3.0 * COMPLEX + 2.0 * m;
        let Some((beta, top)) = reflector(&mut v[lo..]) else {
            continue;
        };
        s[lo..].fill(C64::ZERO);
        for i in lo..n {
            let f = v[i].conj();
            for (acc, x) in s[lo..].iter_mut().zip(&h[i * n + lo..(i + 1) * n]) {
                *acc = acc.mul_add(f, *x);
            }
        }
        for acc in s[lo..].iter_mut() {
            *acc = acc.scale(beta);
        }
        for i in lo..n {
            let vi = v[i];
            for (x, sj) in h[i * n + lo..(i + 1) * n].iter_mut().zip(&s[lo..]) {
                *x -= vi * *sj;
            }
        }
        h[lo * n + k] = top;
        for i in lo + 1..n {
            h[i * n + k] = C64::ZERO;
        }
        for row in h.chunks_exact_mut(n) {
            let row = &mut row[lo..];
            let t = row.iter().zip(&v[lo..]).fold(C64::ZERO, |acc, (x, y)| acc.mul_add(*x, *y)).scale(beta);
            for (x, y) in row.iter_mut().zip(&v[lo..]) {
                *x -= t * y.conj();
            }
        }
        work += 2.0 * m * m * COMPLEX;
    }
    work
}

/// `Lu::factor` on the n × n `lu` in place: the same steps in the same order. Err at an exactly zero pivot. Work:
/// `Lu::factor`'s.
fn factor(lu: &mut [C64], pivots: &mut [usize], n: usize) -> Result<Work, usize> {
    for (i, p) in pivots.iter_mut().enumerate() {
        *p = i;
    }
    let mut work = 0.0;
    for k in 0..n {
        let mut p = k;
        let mut best = lu[k * n + k].norm_sqr();
        for i in k + 1..n {
            let size = lu[i * n + k].norm_sqr();
            if size > best {
                (p, best) = (i, size);
            }
        }
        work += (n - k) as f64 * 4.0;
        if best == 0.0 {
            return Err(k);
        }
        if p != k {
            for j in 0..n {
                lu.swap(k * n + j, p * n + j);
            }
            pivots.swap(k, p);
            work += n as f64 * 2.0 * MOVED;
        }
        let pivot = lu[k * n + k];
        let (upper, lower) = lu.split_at_mut((k + 1) * n);
        let row_k = &upper[k * n..];
        for row in lower.chunks_exact_mut(n) {
            let l = row[k] / pivot;
            row[k] = l;
            for (x, u) in row[k + 1..].iter_mut().zip(&row_k[k + 1..]) {
                *x -= l * *u;
            }
        }
        let below = (n - k - 1) as f64;
        work += below * (DIVISION + 2.0 * COMPLEX) + below * below * COMPLEX;
    }
    Ok(Work(work))
}

/// `Lu::inverse` into `x` (n × n): the permuted identity, then L y = P e and U x = y on all its columns together, as
/// `Lu::solve` does it. Work: `Lu::solve`'s with n right-hand sides.
fn inverse(f: &[C64], pivots: &[usize], n: usize, x: &mut [C64]) -> Work {
    for (i, &p) in pivots.iter().enumerate() {
        let row = &mut x[i * n..(i + 1) * n];
        row.fill(C64::ZERO);
        row[p] = C64::ONE;
    }
    for i in 1..n {
        let (done, rest) = x.split_at_mut(i * n);
        let row = &mut rest[..n];
        for j in 0..i {
            let l = f[i * n + j];
            for (y, z) in row.iter_mut().zip(&done[j * n..(j + 1) * n]) {
                *y -= l * *z;
            }
        }
    }
    for i in (0..n).rev() {
        let (head, tail) = x.split_at_mut((i + 1) * n);
        let row = &mut head[i * n..];
        for j in i + 1..n {
            let u = f[i * n + j];
            for (y, z) in row.iter_mut().zip(&tail[(j - i - 1) * n..(j - i) * n]) {
                *y -= u * *z;
            }
        }
        let d = f[i * n + i];
        for y in row.iter_mut() {
            *y = *y / d;
        }
    }
    let nf = n as f64;
    Work(nf * (nf - 1.0) * nf * COMPLEX + nf * nf * (DIVISION + 2.0 * COMPLEX) + nf * nf * MOVED)
}

/// H ← Q†HQ Hessenberg by Householder reflectors from both sides, Q ← Q·P_k (Q column by column). Returns the work,
/// counted as it runs.
fn hessenberg(h: &mut [C64], q: &mut [C64], v: &mut [C64], s: &mut [C64], n: usize) -> Work {
    let mut work = 0.0;
    for k in 0..n.saturating_sub(2) {
        let lo = k + 1;
        let m = (n - lo) as f64;
        for i in lo..n {
            v[i] = h[i * n + k];
        }
        work += 3.0 * m + 2.0 * DIVISION + 3.0 * COMPLEX + 2.0 * m;
        let Some((beta, top)) = reflector(&mut v[lo..]) else {
            continue;
        };
        // From the left on rows lo..n, columns lo..n: s_j = βΣ_i v̄_i h_ij, h_ij −= v_i s_j.
        // Each s_j summed over ascending i, the rows taken one after another (contiguous).
        s[lo..].fill(C64::ZERO);
        for i in lo..n {
            let f = v[i].conj();
            for (acc, x) in s[lo..].iter_mut().zip(&h[i * n + lo..(i + 1) * n]) {
                *acc = acc.mul_add(f, *x);
            }
        }
        for acc in s[lo..].iter_mut() {
            *acc = acc.scale(beta);
        }
        for i in lo..n {
            let vi = v[i];
            for (x, sj) in h[i * n + lo..(i + 1) * n].iter_mut().zip(&s[lo..]) {
                *x -= vi * *sj;
            }
        }
        h[lo * n + k] = top;
        for i in lo + 1..n {
            h[i * n + k] = C64::ZERO;
        }
        // From the right on every row of H, columns lo..n: t = βHv, h_ij −= t_i v̄_j.
        for row in h.chunks_exact_mut(n) {
            let row = &mut row[lo..];
            let t = row.iter().zip(&v[lo..]).fold(C64::ZERO, |acc, (x, y)| acc.mul_add(*x, *y)).scale(beta);
            for (x, y) in row.iter_mut().zip(&v[lo..]) {
                *x -= t * y.conj();
            }
        }
        // And on Q, column by column: t_r = βΣ_j q_rj v_j (each row's sum in ascending j), q_rj −= t_r v̄_j.
        s.fill(C64::ZERO);
        for (column, vj) in q.chunks_exact(n).skip(lo).zip(&v[lo..]) {
            for (acc, x) in s.iter_mut().zip(column) {
                *acc = acc.mul_add(*x, *vj);
            }
        }
        for acc in s.iter_mut() {
            *acc = acc.scale(beta);
        }
        for (column, vj) in q.chunks_exact_mut(n).skip(lo).zip(&v[lo..]) {
            let c = vj.conj();
            for (x, t) in column.iter_mut().zip(s.iter()) {
                *x -= *t * c;
            }
        }
        work += 2.0 * m * m * COMPLEX + 4.0 * n as f64 * m * COMPLEX;
    }
    Work(work)
}

/// The scale within which √(a² + b²) neither overflows nor loses a part to underflow (2^±480: the squares within
/// 2^±960, far inside f64's range): there the root of the sum of squares, correctly rounded but for the sum's own
/// rounding, within 1.5 ulp of |(a, b)| (Higham, §3.1: two products, one sum, one root); outside it `f64::hypot`.
const SAFE_SQUARES: (f64, f64) = (8.0e-145, 1.2e144);

/// √(a² + b²) for a, b ≥ 0 (`SAFE_SQUARES`): the hypotenuse without `hypot`'s scaling where none is needed, within
/// 1.5 ulp of it. Work: 3 + `DIVISION`.
#[inline]
fn hypotenuse(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if m > SAFE_SQUARES.0 && m < SAFE_SQUARES.1 {
        (a * a + b * b).sqrt()
    } else {
        a.hypot(b)
    }
}

/// |z| by `hypotenuse`.
#[inline]
fn modulus(z: C64) -> f64 {
    hypotenuse(z.re.abs(), z.im.abs())
}

/// The principal square root as `C64::sqrt` takes it, its modulus by `modulus`.
fn root(z: C64) -> C64 {
    if z.re == 0.0 && z.im == 0.0 {
        return C64::ZERO;
    }
    let t = (0.5 * (z.re.abs() + modulus(z))).sqrt();
    if z.re >= 0.0 {
        C64::new(t, z.im / (2.0 * t))
    } else {
        C64::new(z.im.abs() / (2.0 * t), t.copysign(z.im))
    }
}

/// The Givens rotation G = [[c, s], [−s̄, c]] (c real) with G·[x, y]ᵀ = [r, 0]ᵀ, the moduli by `modulus` (a rotation
/// is unitary to the moduli's rounding, the same order as `hypot`'s). Work: 2·`DIVISION` + ~12.
fn givens(x: C64, y: C64) -> (f64, C64) {
    if y.re == 0.0 && y.im == 0.0 {
        return (1.0, C64::ZERO);
    }
    let (ax, ay) = (modulus(x), modulus(y));
    if ax == 0.0 {
        return (0.0, y.conj().scale(1.0 / ay));
    }
    let norm = hypotenuse(ax, ay);
    (ax / norm, x.scale(1.0 / ax) * y.conj().scale(1.0 / norm))
}

/// Whether the subdiagonal element h[k, k − 1] of the window starting at `l` and ending at `i` is negligible (LAPACK
/// zlahqr's test with Ahues & Tisseur's refinement).
fn negligible(h: &[C64], n: usize, k: usize, l: usize, i: usize, small: f64) -> bool {
    let at = |r: usize, c: usize| h[r * n + c];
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

/// The Schur form by the single-shift implicit QR on the Hessenberg H (row by row), the rotations accumulated into Q
/// (column by column). Ok with the iterations taken, Err with them past 30n.
fn schur(h: &mut [C64], q: &mut [C64], n: usize, work: &mut Work) -> Result<usize, usize> {
    let most = 30 * n;
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    let (mut total, mut i) = (0usize, n - 1);
    let mut its = 0usize;
    while i > 0 {
        // The window [l, i]: the lowest negligible subdiagonal above i.
        let mut l = 0;
        for k in (1..=i).rev() {
            if negligible(h, n, k, 0, i, small) {
                h[k * n + k - 1] = C64::ZERO;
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
        let at = |h: &[C64], r: usize, c: usize| h[r * n + c];
        let mu = if its % 20 == 0 {
            at(h, i, i) + C64::real(0.75 * at(h, i, i - 1).abs1())
        } else if its % 10 == 0 {
            at(h, l, l) + C64::real(0.75 * at(h, l + 1, l).abs1())
        } else {
            let t = at(h, i, i);
            let u = root(at(h, i - 1, i)) * root(at(h, i, i - 1));
            let s = u.abs1();
            if s == 0.0 {
                t
            } else {
                let x = (at(h, i - 1, i - 1) - t).scale(0.5);
                let sx = x.abs1();
                let s = s.max(sx);
                let (xs, us) = (x.scale(1.0 / s), u.scale(1.0 / s));
                let mut y = root(xs * xs + us * us).scale(s);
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
            {
                let (upper, lower) = h.split_at_mut((k + 1) * n);
                rotate_rows(&mut upper[k * n + from..], &mut lower[from..n], c, s);
            }
            if k > l {
                h[(k + 1) * n + k - 1] = C64::ZERO;
            }
            // Columns k, k + 1 by G† on the rows above the window's next bulge, and on Q.
            let rows = (k + 2).min(i) + 1;
            turn(h, n, k, rows, c, s);
            {
                let (left, right) = q.split_at_mut((k + 1) * n);
                rotate_columns(&mut left[k * n..], &mut right[..n], c, s);
            }
            *work += Work(2.0 * DIVISION + 12.0 + 4.0 * COMPLEX * ((n - from) + rows + n) as f64);
        }
    }
    Ok(total)
}

/// (u, w) ← (u·c + s·w, w·c − s̄·u) number by number: G on two rows.
fn rotate_rows(u: &mut [C64], w: &mut [C64], c: f64, s: C64) {
    let m = u.len().min(w.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: m numbers of each; C64 is two f64 side by side (`repr(C)`); the build has AVX2.
    unsafe {
        simd::rotate(u.as_mut_ptr() as *mut f64, w.as_mut_ptr() as *mut f64, m, c, s);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for j in 0..m {
        let (a, b) = (u[j], w[j]);
        u[j] = a.scale(c) + s * b;
        w[j] = b.scale(c) - s.conj() * a;
    }
}

/// (u, w) ← (u·c + w·s̄, w·c − u·s) number by number: G† on two columns. The products commute exactly, so this is
/// `rotate_rows` with s̄ for s.
fn rotate_columns(u: &mut [C64], w: &mut [C64], c: f64, s: C64) {
    let m = u.len().min(w.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: as `rotate_rows`.
    unsafe {
        simd::rotate(u.as_mut_ptr() as *mut f64, w.as_mut_ptr() as *mut f64, m, c, s.conj());
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for j in 0..m {
        let (a, b) = (u[j], w[j]);
        u[j] = a.scale(c) + b * s.conj();
        w[j] = b.scale(c) - a * s;
    }
}

/// Columns k, k + 1 of the first `rows` rows of the n × n H (row by row) by G†: (a, b) ← (a·c + b·s̄, b·c − a·s), a
/// row's two numbers in one vector.
fn turn(h: &mut [C64], n: usize, k: usize, rows: usize, c: f64, s: C64) {
    assert!(k + 1 < n && rows <= n && h.len() >= rows * n);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: the two numbers at k of each of the rows lie in h (above); C64 is two f64 (`repr(C)`); AVX2.
    unsafe {
        simd::turn(h.as_mut_ptr() as *mut f64, n, k, rows, c, s);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for r in 0..rows {
        let (a, b) = (h[r * n + k], h[r * n + k + 1]);
        h[r * n + k] = a.scale(c) + b * s.conj();
        h[r * n + k + 1] = b.scale(c) - a * s;
    }
}

/// The rotations on 256-bit vectors (two complex numbers a vector), each lane the scalar operators' products and
/// sums: a product (re + i·im)·y is (re·y₀ − im·y₁, re·y₁ + im·y₀), `C64`'s, its two products and one sum each.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod simd {
    use crate::complex::C64;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn times(re: __m256d, im: __m256d, y: __m256d) -> __m256d {
        _mm256_addsub_pd(_mm256_mul_pd(re, y), _mm256_mul_pd(im, _mm256_permute_pd::<0b0101>(y)))
    }
    #[inline(always)]
    unsafe fn times1(re: __m128d, im: __m128d, y: __m128d) -> __m128d {
        _mm_addsub_pd(_mm_mul_pd(re, y), _mm_mul_pd(im, _mm_permute_pd::<0b01>(y)))
    }

    /// (u, w) ← (u·c + t·w, w·c − t̄·u) on m numbers.
    #[inline]
    pub(super) unsafe fn rotate(up: *mut f64, wp: *mut f64, m: usize, c: f64, t: C64) {
        let (c4, re, im, conj) = (_mm256_set1_pd(c), _mm256_set1_pd(t.re), _mm256_set1_pd(t.im), _mm256_set1_pd(-t.im));
        let mut j = 0;
        while j + 2 <= m {
            let (u, w) = (_mm256_loadu_pd(up.add(2 * j)), _mm256_loadu_pd(wp.add(2 * j)));
            _mm256_storeu_pd(up.add(2 * j), _mm256_add_pd(_mm256_mul_pd(u, c4), times(re, im, w)));
            _mm256_storeu_pd(wp.add(2 * j), _mm256_sub_pd(_mm256_mul_pd(w, c4), times(re, conj, u)));
            j += 2;
        }
        if j < m {
            let (c2, re, im, conj) = (_mm256_castpd256_pd128(c4), _mm256_castpd256_pd128(re), _mm256_castpd256_pd128(im), _mm256_castpd256_pd128(conj));
            let (u, w) = (_mm_loadu_pd(up.add(2 * j)), _mm_loadu_pd(wp.add(2 * j)));
            _mm_storeu_pd(up.add(2 * j), _mm_add_pd(_mm_mul_pd(u, c2), times1(re, im, w)));
            _mm_storeu_pd(wp.add(2 * j), _mm_sub_pd(_mm_mul_pd(w, c2), times1(re, conj, u)));
        }
    }

    /// Columns k, k + 1 of `rows` rows of an n × n row-major complex matrix by G† (`super::turn`): a row's pair
    /// (a, b) and its swap (b, a); lanes 0–1 a·c + b·s̄, lanes 2–3 b·c − a·s.
    #[inline]
    pub(super) unsafe fn turn(h: *mut f64, n: usize, k: usize, rows: usize, c: f64, s: C64) {
        let (c4, re, im) = (_mm256_set1_pd(c), _mm256_set1_pd(s.re), _mm256_setr_pd(-s.im, -s.im, s.im, s.im));
        for row in 0..rows {
            let at = h.add(2 * (row * n + k));
            let pair = _mm256_loadu_pd(at);
            let (scaled, crossed) = (_mm256_mul_pd(pair, c4), times(re, im, _mm256_permute2f128_pd::<1>(pair, pair)));
            _mm256_storeu_pd(at, _mm256_blend_pd::<0b1100>(_mm256_add_pd(scaled, crossed), _mm256_sub_pd(scaled, crossed)));
        }
    }
}

#[cfg(test)]
mod probe {
    use super::*;

    /// Where a small decomposition's time goes (a measurement, ignored): the parts timed apart on reused scratch.
    #[test]
    #[ignore = "a measurement, run by name"]
    fn eig_parts() {
        for n in [3usize, 5, 7, 24, 34, 64] {
            let a = crate::dense::tests::random(n, n, 500 + n as u64);
            let reps = (2_000_000 / (n * n * n)).max(50);
            let mut sc = EigScratch::new();
            let mut out = Eig::default();
            let opts = EigOptions { kappa: false, centre: false };
            eig_in(&a, opts, &mut sc, &mut out).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                eig_in(&a, opts, &mut sc, &mut out).unwrap();
            }
            let whole = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let (mut th, mut ts) = (0.0, 0.0);
            let mut its = 0;
            for _ in 0..reps {
                let EigScratch { h, q, v, s, .. } = &mut sc;
                h.copy_from_slice(&a.data);
                for (k, c) in q.chunks_exact_mut(n).enumerate() {
                    c.fill(C64::ZERO);
                    c[k] = C64::ONE;
                }
                let t = std::time::Instant::now();
                hessenberg(h, q, v, s, n);
                th += t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let mut w = Work(0.0);
                its = schur(h, q, n, &mut w).unwrap();
                ts += t.elapsed().as_secs_f64();
            }
            let (th, ts) = (th * 1e6 / reps as f64, ts * 1e6 / reps as f64);
            println!("n {n:2}: eig_in {whole:8.2} µs: hessenberg {th:7.2}, schur {ts:7.2} ({its} iterations), the rest {:7.2}", whole - th - ts);
        }
    }
}
