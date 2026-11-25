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
//! Without AVX2 and FMA (another target) the plain loop.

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
        // SAFETY: the build has AVX2 and FMA (the cfg); the slices hold what the shapes read (asserted above).
        unsafe { tiles(m, n, k, a, b, c) };
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for i in 0..m {
            for j in 0..n {
                c[i * n + j] = (0..k).fold(C64::ZERO, |s, kk| {
                    let x = a.data[i * a.rows + kk * a.cols];
                    s.mul_add(if a.conj { x.conj() } else { x }, b[kk * n + j])
                });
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
