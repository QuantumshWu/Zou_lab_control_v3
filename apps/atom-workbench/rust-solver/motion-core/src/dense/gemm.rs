//! The complex matrix product's kernel (spec `10_core.md` §2.1; the coordinator's ruling, round 16: one
//! implementation, moved here from motion-model's riccati): c = a·b on row-major slices, by a register-blocked kernel
//! on 256-bit vectors with fused multiply-add.
//!
//! **The kernel**: b is read in place in panels of four columns (`NR` = 4 complex numbers, two vectors a row), the last
//! partial one by masked loads; a's elements are read in place too, its rows or (the adjoint product) its columns,
//! conjugated at the end; nothing is allocated. A tile of `MR` = 3 rows of a times one panel keeps
//! 3 × 2 × 2 vectors of sums in registers: Σ_k Re(a_ik)·b_k and Σ_k Im(a_ik)·b_k apart, each by one fused
//! multiply-add per vector, joined once at the end as Re-part + i·Im-part (`addsub` with the swapped imaginary sums).
//!
//! **The ceiling**: one complex multiply-add is one vector FMA (four real multiply-adds), and a core issues two a
//! cycle: two complex multiply-adds a cycle, 8 `Work` a cycle (`COMPLEX` = 4). Measured 7.7–7.9·10⁹ complex
//! multiply-adds a second on the fold's shapes (64×542×34, 34×542×34, 24×24×816, 816×24×24), against 2.0–2.2·10⁹ of
//! the blocked scalar loop it replaces.
//!
//! **Rounding**: each element is Σ_k a_ik·b_kj in ascending k, by fused multiply-adds and with the real and imaginary
//! products summed apart: within k·u·Σ_k|a_ik||b_kj| of the exact sum, as the scalar loop's; the two differ by rounding.
//! **The speed depends on the build's features**: the kernel is compiled only where AVX2 and FMA are enabled
//! (`apps/atom-workbench/.cargo/config.toml` enables them for `--target x86_64-pc-windows-msvc`, the builds' and the
//! timings' target); a build without them (another target, or no `--target` on a host whose default triple the config
//! does not name) falls back to `blocked`, the scalar loop the kernel replaced: measured 1.5–1.6·10⁹ complex
//! multiply-adds a second without the features (about 2·10⁹ where the compiler may vectorize it with them), against
//! the kernel's 7.7–8.5·10⁹. Time with `--target x86_64-pc-windows-msvc`.

use crate::complex::C64;

/// The kernel's rows per tile and complex columns per panel.
const MR: usize = 3;
const NR: usize = 4;

/// op(a) as the kernel reads it: element (i, k) at `data[i·rows + k·cols]` (complex numbers), conjugated where `conj`
/// -- a row-major m × k (rows = k, cols = 1), or the adjoint of a row-major k × m (rows = 1, cols = m, conj).
#[derive(Clone, Copy)]
pub(super) struct Left<'a> {
    pub data: &'a [C64],
    pub rows: usize,
    pub cols: usize,
    pub conj: bool,
}

/// c (m × n, row-major, overwritten) = op(a) (m × k) · b (k × n, row-major). No allocation.
pub(super) fn product(m: usize, n: usize, k: usize, a: Left<'_>, b: &[C64], c: &mut [C64]) {
    assert!(b.len() >= k * n && c.len() >= m * n);
    assert!(m == 0 || k == 0 || a.data.len() > (m - 1) * a.rows + (k - 1) * a.cols);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c[..m * n].fill(C64::ZERO);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        if n == 1 && m7mv() {
            // SAFETY: the build has AVX2 and FMA (the cfg); the slices hold what the shapes read (asserted above).
            unsafe { column_avx(m, k, a, b, c) };
            return;
        }
        // SAFETY: the build has AVX2 and FMA (the cfg); the slices hold what the shapes read (asserted above).
        unsafe { tiles(m, n, k, a, b, c) };
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    blocked(m, n, k, a, b, c);
}

/// LIMIT-M7 (research, ZLC_M7MV): a product on one column (n = 1) without the tile's masked panel of four (a quarter
/// of its lanes used): each element the tile's very sums -- Σ_k Re(a_ik)·b_k and Σ_k Im(a_ik)·b_k apart, by fused
/// multiply-adds in ascending k, joined as (re.re − im.im, re.im + im.re) -- so the same bits, two rows at a time.
fn m7mv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7MV").is_ok())
}

#[cfg_attr(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")), allow(dead_code))]
fn column(m: usize, k: usize, a: Left<'_>, b: &[C64], c: &mut [C64]) {
    let sign = if a.conj { -1.0 } else { 1.0 };
    let one = |i: usize| -> C64 {
        let (mut rr, mut ri, mut ir, mut ii) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (kk, bk) in b.iter().enumerate().take(k) {
            let x = a.data[i * a.rows + kk * a.cols];
            rr = x.re.mul_add(bk.re, rr);
            ri = x.re.mul_add(bk.im, ri);
            ir = x.im.mul_add(bk.re, ir);
            ii = x.im.mul_add(bk.im, ii);
        }
        // The tile's flip (exact) and addsub.
        let (ir, ii) = (sign * ir, sign * ii);
        C64::new(rr - ii, ri + ir)
    };
    let mut i = 0;
    while i + 1 < m {
        let (mut r0, mut s0, mut t0, mut u0) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut r1, mut s1, mut t1, mut u1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (kk, bk) in b.iter().enumerate().take(k) {
            let x = a.data[i * a.rows + kk * a.cols];
            let y = a.data[(i + 1) * a.rows + kk * a.cols];
            r0 = x.re.mul_add(bk.re, r0);
            s0 = x.re.mul_add(bk.im, s0);
            t0 = x.im.mul_add(bk.re, t0);
            u0 = x.im.mul_add(bk.im, u0);
            r1 = y.re.mul_add(bk.re, r1);
            s1 = y.re.mul_add(bk.im, s1);
            t1 = y.im.mul_add(bk.re, t1);
            u1 = y.im.mul_add(bk.im, u1);
        }
        let (t0, u0, t1, u1) = (sign * t0, sign * u0, sign * t1, sign * u1);
        c[i] = C64::new(r0 - u0, s0 + t0);
        c[i + 1] = C64::new(r1 - u1, s1 + t1);
        i += 2;
    }
    if i < m {
        c[i] = one(i);
    }
}

/// LIMIT-M7 (ZLC_M7MV): `column` with one 256-bit vector per row holding its four sums (Re a·b.re, Re a·b.im,
/// Im a·b.re, Im a·b.im) -- each lane the tile's very FMA chain (the same bits) -- four rows at a time.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn column_avx(m: usize, k: usize, a: Left<'_>, b: &[C64], c: &mut [C64]) {
    use std::arch::x86_64::*;
    let sign = if a.conj { -1.0 } else { 1.0 };
    let ap = a.data.as_ptr() as *const f64;
    let bp = b.as_ptr() as *const f64;
    let finish = |v: __m256d| -> C64 {
        let mut t = [0.0f64; 4];
        _mm256_storeu_pd(t.as_mut_ptr(), v);
        let (rr, ri, ir, ii) = (t[0], t[1], sign * t[2], sign * t[3]);
        C64::new(rr - ii, ri + ir)
    };
    let mut i = 0;
    while i + 4 <= m {
        let mut acc = [_mm256_setzero_pd(); 4];
        for kk in 0..k {
            // (b.re, b.im, b.re, b.im)
            let bb = _mm256_broadcast_pd(&*(bp.add(2 * kk) as *const __m128d));
            for r in 0..4 {
                let x = ap.add(2 * ((i + r) * a.rows + kk * a.cols));
                // (x.re, x.re, x.im, x.im)
                let xx = _mm256_setr_pd(*x, *x, *x.add(1), *x.add(1));
                acc[r] = _mm256_fmadd_pd(xx, bb, acc[r]);
            }
        }
        for r in 0..4 {
            c[i + r] = finish(acc[r]);
        }
        i += 4;
    }
    while i < m {
        let mut acc = _mm256_setzero_pd();
        for kk in 0..k {
            let bb = _mm256_broadcast_pd(&*(bp.add(2 * kk) as *const __m128d));
            let x = ap.add(2 * (i * a.rows + kk * a.cols));
            let xx = _mm256_setr_pd(*x, *x, *x.add(1), *x.add(1));
            acc = _mm256_fmadd_pd(xx, bb, acc);
        }
        c[i] = finish(acc);
        i += 1;
    }
}

/// The fallback without AVX2 and FMA: the scalar loop the kernel replaced, blocked 8 × 8 over (i, k, j), each element
/// summed in ascending k (measured 1.5–1.6·10⁹ complex multiply-adds a second on the fold's shapes built
/// without the features, against the kernel's 7.7–8.5·10⁹).
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"), allow(dead_code))]
fn blocked(m: usize, n: usize, k: usize, a: Left<'_>, b: &[C64], c: &mut [C64]) {
    const BLOCK: usize = 8;
    let sign = if a.conj { -1.0 } else { 1.0 };
    c[..m * n].fill(C64::ZERO);
    for ib in (0..m).step_by(BLOCK) {
        for kb in (0..k).step_by(BLOCK) {
            for jb in (0..n).step_by(BLOCK) {
                let je = (jb + BLOCK).min(n);
                for i in ib..(ib + BLOCK).min(m) {
                    let row = &mut c[i * n + jb..i * n + je];
                    for kk in kb..(kb + BLOCK).min(k) {
                        let x = a.data[i * a.rows + kk * a.cols];
                        let x = C64::new(x.re, sign * x.im);
                        let from = &b[kk * n + jb..kk * n + je];
                        for (r, f) in row.iter_mut().zip(from) {
                            *r = r.mul_add(x, *f);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn tiles(m: usize, n: usize, k: usize, a: Left<'_>, b: &[C64], c: &mut [C64]) {
    let panels = n.div_ceil(NR);
    let (ap, bp, cp) = (a.data.as_ptr() as *const f64, b.as_ptr() as *const f64, c.as_mut_ptr() as *mut f64);
    let mut i = 0;
    while i < m {
        let rows = MR.min(m - i);
        for p in 0..panels {
            let from = p * NR;
            let width = NR.min(n - from);
            let (at, bt, ct) = (ap.add(2 * i * a.rows), bp.add(2 * from), cp.add(2 * (i * n + from)));
            match rows {
                3 => tile::<3>(k, at, a.rows, a.cols, a.conj, bt, 2 * n, ct, n, width),
                2 => tile::<2>(k, at, a.rows, a.cols, a.conj, bt, 2 * n, ct, n, width),
                _ => tile::<1>(k, at, a.rows, a.cols, a.conj, bt, 2 * n, ct, n, width),
            }
        }
        i += rows;
    }
}

/// One tile: R rows of op(a) (element (r, k) at a + 2(r·rs + k·ks) f64) times the four columns of b at `b` (its k rows
/// `ldb` f64 apart; the lanes past `width` columns masked, never read), written to c (row stride ldc complex), its
/// first `width` columns.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn tile<const R: usize>(k: usize, a: *const f64, rs: usize, ks: usize, conj: bool, b: *const f64, ldb: usize, c: *mut f64, ldc: usize, width: usize) {
    use std::arch::x86_64::*;
    let mut re = [[_mm256_setzero_pd(); 2]; R];
    let mut im = [[_mm256_setzero_pd(); 2]; R];
    if width == NR {
        for kk in 0..k {
            let b0 = _mm256_loadu_pd(b.add(kk * ldb));
            let b1 = _mm256_loadu_pd(b.add(kk * ldb + 4));
            for r in 0..R {
                let x = a.add(2 * (r * rs + kk * ks));
                let ar = _mm256_broadcast_sd(&*x);
                re[r][0] = _mm256_fmadd_pd(ar, b0, re[r][0]);
                re[r][1] = _mm256_fmadd_pd(ar, b1, re[r][1]);
                let ai = _mm256_broadcast_sd(&*x.add(1));
                im[r][0] = _mm256_fmadd_pd(ai, b0, im[r][0]);
                im[r][1] = _mm256_fmadd_pd(ai, b1, im[r][1]);
            }
        }
    } else {
        // The lanes of the `width` columns: 2·width f64, the first vector's up to four, the second's the rest.
        let lane = |v: usize| if v < 2 * width { -1i64 } else { 0 };
        let (m0, m1) = (_mm256_setr_epi64x(lane(0), lane(1), lane(2), lane(3)), _mm256_setr_epi64x(lane(4), lane(5), lane(6), lane(7)));
        for kk in 0..k {
            let b0 = _mm256_maskload_pd(b.add(kk * ldb), m0);
            let b1 = _mm256_maskload_pd(b.add(kk * ldb + 4), m1);
            for r in 0..R {
                let x = a.add(2 * (r * rs + kk * ks));
                let ar = _mm256_broadcast_sd(&*x);
                re[r][0] = _mm256_fmadd_pd(ar, b0, re[r][0]);
                re[r][1] = _mm256_fmadd_pd(ar, b1, re[r][1]);
                let ai = _mm256_broadcast_sd(&*x.add(1));
                im[r][0] = _mm256_fmadd_pd(ai, b0, im[r][0]);
                im[r][1] = _mm256_fmadd_pd(ai, b1, im[r][1]);
            }
        }
    }
    let flip = _mm256_set1_pd(if conj { -1.0 } else { 1.0 });
    for r in 0..R {
        // Re(a)·b + i·Im(a)·b: (x − v, y + u) of (x, y) and (u, v); a conjugated: Im(a)'s sums negated (exactly).
        let (i0, i1) = (_mm256_mul_pd(flip, im[r][0]), _mm256_mul_pd(flip, im[r][1]));
        let out = [_mm256_addsub_pd(re[r][0], _mm256_permute_pd::<0b0101>(i0)), _mm256_addsub_pd(re[r][1], _mm256_permute_pd::<0b0101>(i1))];
        let row = c.add(2 * r * ldc);
        if width == NR {
            _mm256_storeu_pd(row, out[0]);
            _mm256_storeu_pd(row.add(4), out[1]);
        } else {
            let mut tmp = [0.0f64; 2 * NR];
            _mm256_storeu_pd(tmp.as_mut_ptr(), out[0]);
            _mm256_storeu_pd(tmp.as_mut_ptr().add(4), out[1]);
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), row, 2 * width);
        }
    }
}
