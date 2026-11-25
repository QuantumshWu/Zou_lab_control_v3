//! The fold's dense complex products at a matrix multiply's speed (the coordinator's ruling, round 16): C = A·B and
//! C = A†·B on row-major `Mat`s, by a register-blocked kernel on 256-bit vectors with fused multiply-add, the way the
//! table kernel takes its numbers (`tables/kernel.rs`).
//!
//! **The kernel**: B is read in panels of four columns (`NR` = 4 complex numbers, two vectors a row), in place where
//! the panel is whole, the last partial one packed with noughts; a tile of `MR` = 3 rows of A times one panel keeps 3 × 2 × 2 vectors
//! of sums in registers: Σ_k Re(a_ik)·b_k and Σ_k Im(a_ik)·b_k apart, each by one fused multiply-add per vector, joined
//! once at the end as Re-part + i·Im-part (`addsub` with the swapped imaginary sums). Each complex multiply-add costs
//! one vector FMA, so the kernel's ceiling is the core's two FMA a cycle: two complex multiply-adds a cycle.
//!
//! **Rounding**: each element is Σ_k a_ik b_kj summed in ascending k as `Mat::mul` does, but by fused multiply-adds and
//! with the real and imaginary products summed apart: the result differs from `Mat::mul`'s by rounding only (each
//! element within k·u·Σ|a_ik||b_kj| of the exact sum, as both are).
//!
//! **Work**: as `Mat::mul`, m·k·n `COMPLEX` -- the operations are the same, only faster.

use motion_core::{Mat, Work, C64, COMPLEX};

/// The kernel's rows per tile and complex columns per panel.
const MR: usize = 3;
const NR: usize = 4;

/// A·B (A m × k, B k × n). Precondition: a.cols = b.rows. Guarantee: `Mat::mul`'s product to rounding (module
/// documentation). Work: m·k·n `COMPLEX`.
pub(crate) fn mul(a: &Mat, b: &Mat) -> (Mat, Work) {
    assert_eq!(a.cols, b.rows, "the product of a {}x{} and a {}x{} matrix", a.rows, a.cols, b.rows, b.cols);
    let mut c = Mat::zeros(a.rows, b.cols);
    product(a.rows, b.cols, a.cols, &a.data, &b.data, &mut c.data);
    (c, Work((a.rows * a.cols * b.cols) as f64 * COMPLEX))
}

/// A†·B (A k × m, B k × n), A† formed first (m·k moves, uncounted as `Mat::adjoint_mul` counts none). Precondition:
/// a.rows = b.rows. Guarantee and work as `mul`.
pub(crate) fn adjoint_mul(a: &Mat, b: &Mat) -> (Mat, Work) {
    assert_eq!(a.rows, b.rows, "the adjoint product of a {}x{} and a {}x{} matrix", a.rows, a.cols, b.rows, b.cols);
    let (k, m) = (a.rows, a.cols);
    let mut at = vec![C64::ZERO; m * k];
    for kk in 0..k {
        for i in 0..m {
            at[i * k + kk] = a.data[kk * m + i].conj();
        }
    }
    let mut c = Mat::zeros(m, b.cols);
    product(m, b.cols, k, &at, &b.data, &mut c.data);
    (c, Work((m * k * b.cols) as f64 * COMPLEX))
}

/// c (m × n, overwritten) = a (m × k) · b (k × n), all row-major.
fn product(m: usize, n: usize, k: usize, a: &[C64], b: &[C64], c: &mut [C64]) {
    debug_assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c[..m * n].fill(C64::ZERO);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: the build has AVX2 and FMA (the cfg); the slices' sizes are checked above and in `tiles`.
        unsafe { tiles(m, n, k, a, b, c) };
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for i in 0..m {
            for j in 0..n {
                c[i * n + j] = (0..k).fold(C64::ZERO, |s, kk| s.mul_add(a[i * k + kk], b[kk * n + j]));
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn tiles(m: usize, n: usize, k: usize, a: &[C64], b: &[C64], c: &mut [C64]) {
    let panels = n.div_ceil(NR);
    let full = n / NR;
    // The full panels are read in place (row stride 2n f64); the last, partial one packed k-major, noughts past n.
    let width_last = n - full * NR;
    let mut last = vec![0.0f64; if width_last > 0 { k * 2 * NR } else { 0 }];
    for kk in 0..k {
        for j in 0..width_last {
            let z = b[kk * n + full * NR + j];
            last[kk * 2 * NR + 2 * j] = z.re;
            last[kk * 2 * NR + 2 * j + 1] = z.im;
        }
    }
    let (ap, bp, cp) = (a.as_ptr() as *const f64, b.as_ptr() as *const f64, c.as_mut_ptr() as *mut f64);
    let mut i = 0;
    while i < m {
        let rows = MR.min(m - i);
        for p in 0..panels {
            let from = p * NR;
            let (panel, stride, width) = if p < full { (bp.add(2 * from), 2 * n, NR) } else { (last.as_ptr(), 2 * NR, width_last) };
            let (at, ct) = (ap.add(2 * i * k), cp.add(2 * (i * n + from)));
            match rows {
                3 => tile::<3>(k, at, k, panel, stride, ct, n, width),
                2 => tile::<2>(k, at, k, panel, stride, ct, n, width),
                _ => tile::<1>(k, at, k, panel, stride, ct, n, width),
            }
        }
        i += rows;
    }
}

/// One tile: R rows of A (row stride lda complex) times one panel of four columns (its k rows `stride` f64 apart),
/// written to C (row stride ldc complex), its first `width` columns.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn tile<const R: usize>(k: usize, a: *const f64, lda: usize, panel: *const f64, stride: usize, c: *mut f64, ldc: usize, width: usize) {
    use std::arch::x86_64::*;
    let mut re = [[_mm256_setzero_pd(); 2]; R];
    let mut im = [[_mm256_setzero_pd(); 2]; R];
    for kk in 0..k {
        let b0 = _mm256_loadu_pd(panel.add(kk * stride));
        let b1 = _mm256_loadu_pd(panel.add(kk * stride + 4));
        for r in 0..R {
            let x = a.add(2 * (r * lda + kk));
            let ar = _mm256_broadcast_sd(&*x);
            re[r][0] = _mm256_fmadd_pd(ar, b0, re[r][0]);
            re[r][1] = _mm256_fmadd_pd(ar, b1, re[r][1]);
            let ai = _mm256_broadcast_sd(&*x.add(1));
            im[r][0] = _mm256_fmadd_pd(ai, b0, im[r][0]);
            im[r][1] = _mm256_fmadd_pd(ai, b1, im[r][1]);
        }
    }
    for r in 0..R {
        // Re(a)·b + i·Im(a)·b: (x − v, y + u) of (x, y) and (u, v).
        let out = [
            _mm256_addsub_pd(re[r][0], _mm256_permute_pd::<0b0101>(im[r][0])),
            _mm256_addsub_pd(re[r][1], _mm256_permute_pd::<0b0101>(im[r][1])),
        ];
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

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(rows: usize, cols: usize, seed: u64) -> Mat {
        let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        Mat { rows, cols, data: (0..rows * cols).map(|_| C64::new(next(), next())).collect() }
    }

    /// The largest |c − c′| over the largest Σ_k |a_ik||b_kj|, the products' own scale.
    fn relative(c: &Mat, want: &Mat, a: &Mat, b: &Mat, adjoint: bool) -> f64 {
        let (m, n) = (c.rows, c.cols);
        let k = if adjoint { a.rows } else { a.cols };
        let mut worst: f64 = 0.0;
        for i in 0..m {
            for j in 0..n {
                let scale: f64 = (0..k).map(|kk| if adjoint { a[(kk, i)].abs() } else { a[(i, kk)].abs() } * b[(kk, j)].abs()).sum();
                worst = worst.max((c[(i, j)] - want[(i, j)]).abs() / scale.max(f64::MIN_POSITIVE));
            }
        }
        worst
    }

    /// The kernel's products against `Mat::mul` and `Mat::adjoint_mul` on the fold's shapes and on edge shapes (rows
    /// and columns not multiples of the tile, k of 1 and 0): within k·u of the products' scale, the work the same.
    #[test]
    fn gemm_is_mat_mul_to_rounding() {
        let mut worst: f64 = 0.0;
        for (s, &(m, k, n)) in [(64, 542, 34), (542, 34, 34), (34, 542, 34), (24, 24, 816), (816, 8, 24), (64, 576, 34), (1, 1, 1), (2, 3, 5), (7, 1, 9), (5, 0, 3), (3, 4, 0), (31, 33, 35)].iter().enumerate() {
            let (a, b) = (draw(m, k, s as u64), draw(k, n, 100 + s as u64));
            let (got, w) = mul(&a, &b);
            let (want, ww) = Mat::mul(&a, &b);
            assert_eq!(w.0, ww.0);
            let e = relative(&got, &want, &a, &b, false);
            assert!(e <= (k.max(1) as f64) * f64::EPSILON, "{m}x{k}x{n}: {e:e}");
            worst = worst.max(e);
            let at = draw(k, m, 200 + s as u64);
            let (got, w) = adjoint_mul(&at, &b);
            let (want, ww) = Mat::adjoint_mul(&at, &b);
            assert_eq!(w.0, ww.0);
            let e = relative(&got, &want, &at, &b, true);
            assert!(e <= (k.max(1) as f64) * f64::EPSILON, "adjoint {m}x{k}x{n}: {e:e}");
            worst = worst.max(e);
        }
        eprintln!("gemm against Mat::mul: largest difference {worst:.2e} of the products' scale");
    }

    /// The kernel's speed on the fold's shapes against `Mat::mul` (run by name, --nocapture, release).
    #[test]
    #[ignore = "measure: the kernel's speed on the fold's shapes (run by name, --nocapture, release)"]
    fn measure_gemm() {
        for (m, k, n) in [(64, 542, 34), (542, 34, 34), (34, 542, 34), (64, 576, 34), (24, 24, 816), (816, 8, 24), (816, 24, 24), (816, 64, 24)] {
            let (a, b) = (draw(m, k, 1), draw(k, n, 2));
            let best = |f: &dyn Fn() -> Mat| {
                let mut least = f64::INFINITY;
                for _ in 0..20 {
                    let t = std::time::Instant::now();
                    std::hint::black_box(f());
                    least = least.min(t.elapsed().as_secs_f64());
                }
                least
            };
            let (old, new) = (best(&|| Mat::mul(&a, &b).0), best(&|| mul(&a, &b).0));
            let mut c = Mat::zeros(m, n);
            let mut least = f64::INFINITY;
            for _ in 0..20 {
                let t = std::time::Instant::now();
                product(m, n, k, &a.data, &b.data, &mut c.data);
                std::hint::black_box(&c);
                least = least.min(t.elapsed().as_secs_f64());
            }
            let macs = (m * k * n) as f64;
            eprintln!("{m}x{k}x{n}: Mat::mul {:.3} ms ({:.2} GMAC/s), gemm {:.3} ms ({:.2} GMAC/s), in place {:.3} ms", old * 1e3, macs / old * 1e-9, new * 1e3, macs / new * 1e-9, least * 1e3);
        }
    }
}
