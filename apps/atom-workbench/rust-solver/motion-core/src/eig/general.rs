//! The general complex eigen-decomposition (spec `10_core.md` §3.2), the one implementation of it: the model's
//! spectra and the step kernel's blocks (motion-step `kernel.rs`) both call `eig_in` (FINAL_8state_pipeline §2.4;
//! INVENTORY_8state_pipeline X1, F-2, F-60: the kernel's own small-block routine merged here, its faster rotations
//! and its left vectors kept).
//!
//! 1. Householder reduction to Hessenberg form, H = Q†AQ (`hessenberg`).
//! 2. The single-shift implicit complex QR on H to the Schur form T = Q†AQ, the rotations accumulated in Q (`schur`),
//!    as LAPACK zlahqr does it:
//!    - a subdiagonal element is zero where it is below the safe minimum's scale, or where it is within the precision
//!      of its diagonal neighbours and Ahues & Tisseur's test passes; searched at every subdiagonal of the window;
//!    - the shift is Wilkinson's, the eigenvalue of the trailing 2 × 2 nearer its corner; every tenth iteration of a
//!      window an exceptional shift (0.75 of the subdiagonal's size off the top corner, every twentieth off the
//!      bottom one);
//!    - past 30n iterations in all: `EigError`.
//! 3. T's right eigenvectors by back substitution upwards (LAPACK ztrevc): x_k = 1, x_j = −Σ_{l>j} t_jl x_l/(t_jj − t_kk),
//!    a denominator below max(ε·|t_kk|, the safe minimum's scale) taken at it. X (unit upper triangular) and V = Q·X·N,
//!    N scaling V's columns to unit 2-norm.
//! 4. W = V⁻¹ = N⁻¹·X⁻¹·Q† (Q unitary), X⁻¹ by a second back substitution -- no pivots and no divisions (X has a unit
//!    diagonal). It replaces V's LU inverse: about n³/6 products in place of n³, and W·V = I to round-off in the
//!    unitary Q (PGC3D's forces 1.5e-12 → 2e-14, LIMIT_F §4.1). On request κ₂'s strict bound (`kappa`). No value's
//!    condition number: no one reads one (a caller computes it from V and W).
//!
//! **The working memory** (`EigScratch`; the prototype's `Eigen::decompose` on buffers of its own 【原型 t:linalg.rs
//! l.989–1053】【判定 第十四轮】): H row by row, Q column by column (a column's numbers side by side, as the rotations
//! and the sums take them), X and X⁻¹, the reflection's vector and sums -- kept between calls and resized only where n
//! changes (within their capacity), so a caller that decomposes many matrices allocates nothing after the first. The
//! results go into an `Eig` the caller keeps likewise (`eig_in`).
//!
//! **The rotations** take two numbers a 256-bit vector where the build has AVX2 (`simd`), each product and each sum
//! the scalar operators' own in the same order. The QR's moduli are √(a² + b²) where that neither overflows nor
//! underflows, `hypot` only outside (`hypotenuse`): within 1.5 ulp of `hypot`. Within the range where the fourth
//! powers stand (`FOURTH_POWERS`) a rotation takes one root and one division (`givens`), and the shift's root of the
//! product and of x² + u² goes unscaled (LIMIT_F §48.1, the kernel's "EIGF": −14 % on the step's blocks, residual
//! ≤ 2.7e-15); outside it the scaled forms.
//!
//! **About a centre** (`EigOptions::centre`; the prototype's traceless Ĥ₀ 【原型 t:spectral.rs l.1390–1410】, the
//! step kernel's frame): A − c·I decomposed, c the mean of the diagonal's real parts, kept in `Eig::centre`; the values
//! are A − c·I's (the caller adds c where it reads A's own). The QR's deflation and the residual then stand at the
//! round-off of the spread, not of the offset.

use super::{reflector, Eig, EigError};
use crate::complex::C64;
use crate::dense::Mat;
use crate::work::{Work, COMPLEX, DIVISION};

/// The relative precision LAPACK's tests read ('P' = ε·base): f64::EPSILON.
pub(super) const ULP: f64 = f64::EPSILON;

/// What an `eig_in` computes beside λ, V and W (spec §3.2).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EigOptions {
    /// κ₂ = ‖V‖₂‖W‖₂ (its two 2-norms); NaN where false.
    pub kappa: bool,
    /// Decompose about the centre c = mean Re a_ii: A − c·I, its values, c in `Eig::centre` (module documentation).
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
    /// T's right eigenvectors X and their inverse Y = X⁻¹ (n × n, row by row, unit upper triangular).
    x: Vec<C64>,
    y: Vec<C64>,
    /// The reflection's vector and its sums, V's column (n each).
    v: Vec<C64>,
    s: Vec<C64>,
}

impl EigScratch {
    /// Empty scratch, sized at its first use.
    pub fn new() -> EigScratch {
        EigScratch::default()
    }
    fn size(&mut self, n: usize) {
        if self.n != n || self.h.len() != n * n {
            self.n = n;
            for b in [&mut self.h, &mut self.q, &mut self.x, &mut self.y] {
                b.clear();
                b.resize(n * n, C64::ZERO);
            }
            for b in [&mut self.v, &mut self.s] {
                b.clear();
                b.resize(n, C64::ZERO);
            }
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
/// square. Guarantee: `eig`'s, bit for bit; with `centre`, the decomposition of A − c·I, c in `out.centre` (0
/// without). Work: `eig`'s, and 2n for the centre.
pub fn eig_in(a: &Mat, options: EigOptions, scratch: &mut EigScratch, out: &mut Eig) -> Result<Work, EigError> {
    let n = a.rows;
    assert_eq!(n, a.cols, "the eigen-decomposition of a {}x{} matrix", a.rows, a.cols);
    out.values.clear();
    out.centre = 0.0;
    shape(&mut out.right, n);
    shape(&mut out.left, n);
    if n == 0 {
        out.kappa2 = 1.0;
        return Ok(Work(0.0));
    }
    // The 8-state model's two blocks (its F = 1 and F = 2 manifolds): the 3 × 3 in closed form where the form's own
    // check passes (`three`), else, and the 5 × 5, by the general algorithm compiled at their fixed sizes (`fixed`, its
    // numbers bit for bit); every other size by the general algorithm below.
    if n == 3 {
        if let Some(mut work) = super::three::eig3(a, options.centre, out) {
            out.kappa2 = f64::NAN;
            if options.kappa {
                let (kappa, w, _) = super::kappa::kappa2_steps(&out.right, &out.left);
                work += w;
                out.kappa2 = kappa;
            }
            return Ok(work);
        }
        out.values.clear();
        out.centre = 0.0;
        return super::fixed::eig_fixed::<3>(a, options, out);
    }
    if n == 5 {
        return super::fixed::eig_fixed::<5>(a, options, out);
    }
    general_in(a, options, scratch, out)
}

/// The general algorithm (module documentation, steps 1–4) into `out`, shaped n × n by `eig_in`. Precondition: n ≥ 1.
pub(super) fn general_in(a: &Mat, options: EigOptions, scratch: &mut EigScratch, out: &mut Eig) -> Result<Work, EigError> {
    let n = a.rows;
    scratch.size(n);
    let EigScratch { h, q, x, y, v, s, .. } = scratch;
    h.copy_from_slice(&a.data);
    let mut work = Work(0.0);
    if options.centre {
        let centre = (0..n).map(|i| a.data[i * n + i].re).sum::<f64>() / n as f64;
        for i in 0..n {
            h[i * n + i] -= C64::real(centre);
        }
        out.centre = centre;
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
    // X: T's eigenvectors, column k with x_kk = 1, upwards.
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    x.fill(C64::ZERO);
    for k in 0..n {
        x[k * n + k] = C64::ONE;
        let lambda = out.values[k];
        let floor = (ULP * lambda.abs1()).max(small);
        for j in (0..k).rev() {
            let row = &h[j * n..(j + 1) * n];
            let sum = (j + 1..=k).fold(C64::ZERO, |acc, l| acc.mul_add(row[l], x[l * n + k]));
            let mut d = row[j] - lambda;
            if d.abs1() < floor {
                d = C64::real(floor);
            }
            x[j * n + k] = -(sum / d);
        }
    }
    // Y = X⁻¹, column k with y_kk = 1: y_jk = −Σ_{l=j+1..k} x_jl y_lk (X Y = I, X's diagonal 1).
    y.fill(C64::ZERO);
    for k in 0..n {
        y[k * n + k] = C64::ONE;
        for j in (0..k).rev() {
            let sum = (j + 1..=k).fold(C64::ZERO, |acc, l| acc.mul_add(x[j * n + l], y[l * n + k]));
            y[j * n + k] = -sum;
        }
    }
    // Column k of V = Q·X gathered in s, of unit 2-norm (÷ its norm ν_k); row k of W = ν_k·Σ_{l ≥ k} y_kl·q̄_rl.
    let (right, left) = (&mut out.right.data, &mut out.left.data);
    for k in 0..n {
        s.fill(C64::ZERO);
        for (l, column) in q.chunks_exact(n).enumerate().take(k + 1) {
            let f = x[l * n + k];
            for (z, e) in s.iter_mut().zip(column) {
                *z = z.mul_add(*e, f);
            }
        }
        let norm = s.iter().fold(0.0, |acc, z| acc + z.norm_sqr()).sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(failed);
        }
        for (r, z) in s.iter().enumerate() {
            right[r * n + k] = z.scale(1.0 / norm);
        }
        for r in 0..n {
            let t = (k..n).fold(C64::ZERO, |acc, l| acc.mul_add(y[k * n + l], q[l * n + r].conj()));
            left[k * n + r] = t.scale(norm);
        }
        let (kf, nf) = (k as f64, n as f64);
        work.0 += kf * (kf + 1.0) * COMPLEX + kf * (DIVISION + 2.0 * COMPLEX + 3.0) + nf * (kf + 1.0) * COMPLEX + nf * 5.0 + DIVISION + nf * (nf - kf) * COMPLEX + 2.0 * nf;
    }
    if !out.left.data.iter().all(|z| z.is_finite()) {
        return Err(failed);
    }
    out.kappa2 = f64::NAN;
    if options.kappa {
        let (kappa, w, _) = super::kappa::kappa2_steps(&out.right, &out.left);
        work += w;
        out.kappa2 = kappa;
    }
    Ok(work)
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
pub(super) fn root(z: C64) -> C64 {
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

/// The range of the parts' sizes within which |x|²·(|x|² + |y|²) and the shift's squares and products neither
/// overflow nor underflow (the fourth powers within 10^±280).
const FOURTH_POWERS: (f64, f64) = (1e-70, 1e70);

/// Whether a number's larger part lies within `FOURTH_POWERS` (or the number is exactly zero, whose powers are exact).
#[inline]
pub(super) fn tame(z: C64) -> bool {
    let m = z.re.abs().max(z.im.abs());
    m == 0.0 || (m > FOURTH_POWERS.0 && m < FOURTH_POWERS.1)
}

/// The Givens rotation G = [[c, s], [−s̄, c]] (c real) with G·[x, y]ᵀ = [r, 0]ᵀ. Within `FOURTH_POWERS` one root and
/// one division: t = 1/√(|x|²(|x|² + |y|²)), c = |x|²·t, s = x·ȳ·t (LIMIT_F §48.1); outside it the moduli by
/// `modulus` (a rotation is unitary to the moduli's rounding, the same order as `hypot`'s). Work: 2·`DIVISION` + ~12.
pub(super) fn givens(x: C64, y: C64) -> (f64, C64) {
    if y.re == 0.0 && y.im == 0.0 {
        return (1.0, C64::ZERO);
    }
    if tame(x) && tame(y) {
        let (x2, y2) = (x.norm_sqr(), y.norm_sqr());
        if x2 == 0.0 {
            return (0.0, y.conj().scale(1.0 / y2.sqrt()));
        }
        let t = 1.0 / (x2 * (x2 + y2)).sqrt();
        return (x2 * t, (x * y.conj()).scale(t));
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
            // u = √(h_{i−1,i}·h_{i,i−1}) (its sign is immaterial: u enters as u²), y = √(x² + u²); one root each
            // within `FOURTH_POWERS`, else the roots apart and the sum scaled.
            let t = at(h, i, i);
            let (above, below) = (at(h, i - 1, i), at(h, i, i - 1));
            let u = if tame(above) && tame(below) { root(above * below) } else { root(above) * root(below) };
            let s = u.abs1();
            if s == 0.0 {
                t
            } else {
                let x = (at(h, i - 1, i - 1) - t).scale(0.5);
                let sx = x.abs1();
                let mut y = if tame(x) && tame(u) {
                    root(x * x + u * u)
                } else {
                    let s = s.max(sx);
                    let (xs, us) = (x.scale(1.0 / s), u.scale(1.0 / s));
                    root(xs * xs + us * us).scale(s)
                };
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
pub(super) mod simd {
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
    pub(in crate::eig) unsafe fn rotate(up: *mut f64, wp: *mut f64, m: usize, c: f64, t: C64) {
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
    pub(in crate::eig) unsafe fn turn(h: *mut f64, n: usize, k: usize, rows: usize, c: f64, s: C64) {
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
