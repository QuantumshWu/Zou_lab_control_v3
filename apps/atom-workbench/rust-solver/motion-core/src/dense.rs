//! Dense matrices (spec `10_core.md` §2): `Mat`, the n × m complex matrix stored row-major; `RMat`, the real one;
//! `Vec3` = [f64; 3] and `Mat3` = [[f64; 3]; 3] for the lab axes. Products, adjoint products and multiply-adds by one
//! register-blocked kernel on 256-bit vectors with fused multiply-add (`dense/gemm.rs`; sized for n up to about 1100,
//! the removed selection's whole-sector lattice; the largest the 8-state path can reach is a Liouville sector of the
//! 32 states, at most 32² = 1024: τ_mem's, motion-model `memory_at`, on the 32-state model of the model-error reading);
//! the LU factorization with partial pivoting and its solve; the 2-norm's bound √(‖A‖₁‖A‖∞) and its exact value from
//! the largest eigenvalue of A†A. Every function counts its work (§5) and returns it.

use crate::complex::C64;
use crate::eig::EigError;
use crate::work::{Work, COMPLEX, DIVISION, MOVED};
use std::ops::{Index, IndexMut};

/// A vector on the lab axes x, y, z.
pub type Vec3 = [f64; 3];
/// A 3 × 3 real matrix on the lab axes, row-major: `m[a][b]`, a the row.
pub type Mat3 = [[f64; 3]; 3];

/// An n × m complex matrix, row-major: element (i, j) at `data[i·cols + j]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    /// rows·cols elements, row-major.
    pub data: Vec<C64>,
}

/// An n × m real matrix, row-major: element (i, j) at `data[i·cols + j]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RMat {
    pub rows: usize,
    pub cols: usize,
    /// rows·cols elements, row-major.
    pub data: Vec<f64>,
}

/// A Hermitian n × n matrix (A = A† to round-off), stored in full, row-major. `[Herm; 3]` is the
/// return type of `riccati::fast_noise` (`16_refold_paths.md` §8).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Herm(pub Mat);

/// The LU factorization PA = LU with partial pivoting of an n × n matrix.
#[derive(Clone, Debug)]
pub struct Lu {
    /// L below the diagonal (its unit diagonal implied) and U on and above it, n × n row-major.
    pub lu: Mat,
    /// Row i of PA is row `pivots[i]` of A.
    pub pivots: Vec<usize>,
}

/// A matrix the factorization finds singular: a pivot exactly zero in `column`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Singular {
    pub column: usize,
}

impl Mat {
    /// The n × m zero matrix. Work: `MOVED` per element.
    pub fn zeros(rows: usize, cols: usize) -> Mat {
        Mat { rows, cols, data: vec![C64::ZERO; rows * cols] }
    }
    /// The n × n identity. Work: `MOVED` per element.
    pub fn identity(n: usize) -> Mat {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = C64::ONE;
        }
        m
    }
    /// A† (m × n). Guarantee: exact. Work: `MOVED` per element.
    pub fn adjoint(&self) -> Mat {
        let mut m = Mat::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                m.data[j * self.rows + i] = self.data[i * self.cols + j].conj();
            }
        }
        m
    }
    /// The product A·B (A n × k, B k × m), blocked 8 × 8. Precondition: a.cols = b.rows. Guarantee: each element
    /// within γ_k·Σ|a||b| of the exact; each element's k terms summed in ascending k, whatever the blocking. Work:
    /// n·k·m `COMPLEX`.
    pub fn mul(a: &Mat, b: &Mat) -> (Mat, Work) {
        let mut c = Mat::default();
        let work = Mat::mul_into(a, b, &mut c);
        (c, work)
    }
    /// A·B into `out`, shaped a.rows × b.cols on its own buffer (no allocation where its capacity holds the product;
    /// the coordinator's ruling, round 16). Precondition: a.cols = b.rows. Guarantee and work as `mul`.
    pub fn mul_into(a: &Mat, b: &Mat, out: &mut Mat) -> Work {
        assert_eq!(a.cols, b.rows, "the product of a {}x{} and a {}x{} matrix", a.rows, a.cols, b.rows, b.cols);
        out.shape(a.rows, b.cols);
        product(out, a, b, false)
    }
    /// The adjoint product A†·B (A k × n, B k × m), without forming A†. Precondition: a.rows = b.rows. Guarantee and
    /// work as `mul`.
    pub fn adjoint_mul(a: &Mat, b: &Mat) -> (Mat, Work) {
        let mut c = Mat::default();
        let work = Mat::adjoint_mul_into(a, b, &mut c);
        (c, work)
    }
    /// A†·B into `out`, shaped a.cols × b.cols on its own buffer, A read in place (no allocation where `out`'s capacity
    /// holds the product). Precondition: a.rows = b.rows. Guarantee and work as `adjoint_mul`.
    pub fn adjoint_mul_into(a: &Mat, b: &Mat, out: &mut Mat) -> Work {
        assert_eq!(a.rows, b.rows, "the adjoint product of a {}x{} and a {}x{} matrix", a.rows, a.cols, b.rows, b.cols);
        out.shape(a.cols, b.cols);
        product(out, a, b, true)
    }
    /// Shapes the matrix rows × cols on its own buffer (grown where needed, never shrunk), the elements left for the
    /// caller to overwrite. Work: none counted.
    fn shape(&mut self, rows: usize, cols: usize) {
        self.rows = rows;
        self.cols = cols;
        self.data.resize(rows * cols, C64::ZERO);
    }
    /// C += α·A·B in place: the product A·B (`mul`), then C += α·(AB). Precondition: the shapes agree. Guarantee as
    /// `mul`. Work: n·k·m `COMPLEX` + n·m `COMPLEX`.
    pub fn mul_add(c: &mut Mat, alpha: C64, a: &Mat, b: &Mat) -> Work {
        assert!(
            a.cols == b.rows && c.rows == a.rows && c.cols == b.cols,
            "C += αAB of shapes {}x{}, {}x{}, {}x{}",
            c.rows,
            c.cols,
            a.rows,
            a.cols,
            b.rows,
            b.cols
        );
        let (p, work) = Mat::mul(a, b);
        work + c.add_scaled(alpha, &p)
    }
    /// A·v (A n × m, v of m), each element summed in ascending column. Precondition: v.len() = cols. Work: n·m
    /// `COMPLEX`.
    pub fn apply(&self, v: &[C64]) -> (Vec<C64>, Work) {
        assert_eq!(v.len(), self.cols, "a {}x{} matrix on a vector of {}", self.rows, self.cols, v.len());
        let out = (0..self.rows)
            .map(|i| self.data[i * self.cols..(i + 1) * self.cols].iter().zip(v).fold(C64::ZERO, |s, (a, x)| s.mul_add(*a, *x)))
            .collect();
        (out, Work((self.rows * self.cols) as f64 * COMPLEX))
    }
    /// self += α·other, elementwise. Precondition: equal shapes. Work: n·m `COMPLEX`.
    pub fn add_scaled(&mut self, alpha: C64, other: &Mat) -> Work {
        assert!(self.rows == other.rows && self.cols == other.cols, "a {}x{} matrix plus a {}x{}", self.rows, self.cols, other.rows, other.cols);
        for (x, y) in self.data.iter_mut().zip(&other.data) {
            *x = x.mul_add(alpha, *y);
        }
        Work(self.data.len() as f64 * COMPLEX)
    }
    /// ‖A‖₁, the largest column sum of moduli. Work: per element `DIVISION` + 3 and its sum's 1, plus the comparisons.
    pub fn norm1(&self) -> (f64, Work) {
        let mut sums = vec![0.0; self.cols];
        for i in 0..self.rows {
            for (s, z) in sums.iter_mut().zip(&self.data[i * self.cols..(i + 1) * self.cols]) {
                *s += z.abs();
            }
        }
        let largest = sums.iter().fold(0.0, |m: f64, &s| larger(m, s));
        (largest, Work(self.data.len() as f64 * (DIVISION + 4.0) + self.cols as f64))
    }
    /// ‖A‖∞, the largest row sum of moduli. Work as `norm1`.
    pub fn norm_inf(&self) -> (f64, Work) {
        let largest = (0..self.rows).map(|i| self.data[i * self.cols..(i + 1) * self.cols].iter().map(|z| z.abs()).sum::<f64>()).fold(0.0, larger);
        (largest, Work(self.data.len() as f64 * (DIVISION + 4.0) + self.rows as f64))
    }
    /// The Frobenius norm. Work: 3 per element + `DIVISION`.
    pub fn norm_frobenius(&self) -> (f64, Work) {
        (self.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt(), Work(self.data.len() as f64 * 3.0 + DIVISION))
    }
    /// An upper bound of the 2-norm, √(‖A‖₁‖A‖∞) ≥ ‖A‖₂. Work: `norm1` + `norm_inf` + 1 + `DIVISION`.
    pub fn norm2_bound(&self) -> (f64, Work) {
        let ((one, w1), (inf, w2)) = (self.norm1(), self.norm_inf());
        ((one * inf).sqrt(), w1 + w2 + Work(1.0 + DIVISION))
    }
    /// The 2-norm ‖A‖₂ = √λ_max(A†A), from the Hermitian decomposition (`eigh`). Guarantee: λ_max within n·u·‖A‖₂².
    /// Work: the product A†A plus `eigh`'s.
    pub fn norm2(&self) -> Result<(f64, Work), EigError> {
        if self.data.is_empty() {
            return Ok((0.0, Work(0.0)));
        }
        let (gram, work) = Mat::adjoint_mul(self, self);
        let (eigh, more) = crate::eig::eigh(&gram)?;
        let largest = eigh.values.last().copied().unwrap_or(0.0);
        Ok((larger(largest, 0.0).sqrt(), work + more + Work(DIVISION)))
    }
}

impl Index<(usize, usize)> for Mat {
    type Output = C64;
    /// Element (i, j). Precondition: i < rows, j < cols.
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &C64 {
        &self.data[i * self.cols + j]
    }
}

impl IndexMut<(usize, usize)> for Mat {
    #[inline]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut C64 {
        &mut self.data[i * self.cols + j]
    }
}

impl RMat {
    /// The n × m zero matrix. Work: 1 per element.
    pub fn zeros(rows: usize, cols: usize) -> RMat {
        RMat { rows, cols, data: vec![0.0; rows * cols] }
    }
}

impl Index<(usize, usize)> for RMat {
    type Output = f64;
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.data[i * self.cols + j]
    }
}

impl IndexMut<(usize, usize)> for RMat {
    #[inline]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.data[i * self.cols + j]
    }
}

impl Lu {
    /// The LU factorization with partial pivoting of the n × n matrix A: at column k the pivot is the first of the
    /// largest moduli on and below the diagonal. Precondition: A square. Guarantee: PA = LU to n·u·‖A‖ times the pivot
    /// growth (Higham, Theorem 9.3); `Singular` on an exactly zero pivot. Work, counted as it runs: per column k the
    /// pivot search 4(n − k), a row swap 2n `MOVED`, (n − k − 1) quotients (`DIVISION` + 2·`COMPLEX` each) and
    /// (n − k − 1)² `COMPLEX` -- in all about n³/3 `COMPLEX`.
    pub fn factor(a: &Mat) -> Result<(Lu, Work), Singular> {
        let n = a.rows;
        assert_eq!(n, a.cols, "the LU factorization of a {}x{} matrix", a.rows, a.cols);
        let mut lu = a.clone();
        let mut pivots: Vec<usize> = (0..n).collect();
        let mut work = 0.0;
        for k in 0..n {
            let mut p = k;
            let mut best = lu.data[k * n + k].norm_sqr();
            for i in k + 1..n {
                let size = lu.data[i * n + k].norm_sqr();
                if size > best {
                    (p, best) = (i, size);
                }
            }
            work += (n - k) as f64 * 4.0;
            if best == 0.0 {
                return Err(Singular { column: k });
            }
            if p != k {
                for j in 0..n {
                    lu.data.swap(k * n + j, p * n + j);
                }
                pivots.swap(k, p);
                work += n as f64 * 2.0 * MOVED;
            }
            let pivot = lu.data[k * n + k];
            let (upper, lower) = lu.data.split_at_mut((k + 1) * n);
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
        Ok((Lu { lu, pivots }, Work(work)))
    }
    /// X = A⁻¹·B by the two triangular solves on all of B's columns together. Precondition: b.rows = n. Guarantee:
    /// backward stable. Work: n(n − 1)·b.cols `COMPLEX` + n·b.cols quotients (`DIVISION` + 2·`COMPLEX`) + the
    /// permutation's moves.
    pub fn solve(&self, b: &Mat) -> (Mat, Work) {
        let n = self.lu.rows;
        assert_eq!(b.rows, n, "a solve of {n} unknowns with {} rows", b.rows);
        let r = b.cols;
        let f = &self.lu.data;
        let mut x = Mat::zeros(n, r);
        for (i, &p) in self.pivots.iter().enumerate() {
            x.data[i * r..(i + 1) * r].copy_from_slice(&b.data[p * r..(p + 1) * r]);
        }
        // L y = P b, row after row (L's unit diagonal implied).
        for i in 1..n {
            let (done, rest) = x.data.split_at_mut(i * r);
            let row = &mut rest[..r];
            for j in 0..i {
                let l = f[i * n + j];
                for (y, z) in row.iter_mut().zip(&done[j * r..(j + 1) * r]) {
                    *y -= l * *z;
                }
            }
        }
        // U x = y, upwards.
        for i in (0..n).rev() {
            let (head, tail) = x.data.split_at_mut((i + 1) * r);
            let row = &mut head[i * r..];
            for j in i + 1..n {
                let u = f[i * n + j];
                for (y, z) in row.iter_mut().zip(&tail[(j - i - 1) * r..(j - i) * r]) {
                    *y -= u * *z;
                }
            }
            let d = f[i * n + i];
            for y in row.iter_mut() {
                *y = *y / d;
            }
        }
        let (nf, rf) = (n as f64, r as f64);
        (x, Work(nf * (nf - 1.0) * rf * COMPLEX + nf * rf * (DIVISION + 2.0 * COMPLEX) + nf * rf * MOVED))
    }
    /// A⁻¹, the solve on the identity. Work: as `solve` with n right-hand sides.
    pub fn inverse(&self) -> (Mat, Work) {
        self.solve(&Mat::identity(self.lu.rows))
    }
}

/// The larger of a and b, NaN where either is NaN: the one way a maximum is folded (FINAL_8state_pipeline §5 item
/// 7). `f64::max` takes the other side of a NaN, so a diverged value would be read as none -- a step accepted on a
/// NaN error once (S2, h = 15.2 µs); folded with this the NaN reaches whatever reads it, and a bound compared
/// `x <= bound` fails on it.
#[inline]
pub fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// The smaller of a and b, NaN where either is NaN: the one way a minimum is folded (`larger`).
#[inline]
pub fn smaller(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

/// op(A)·B into C (n × m, overwritten), op(A) = A (n × k) or, `adjoint`, A† of A (k × n), read in place: the kernel
/// (`gemm::product`), no allocation. Work: n·k·m `COMPLEX`.
fn product(c: &mut Mat, a: &Mat, b: &Mat, adjoint: bool) -> Work {
    let (n, m) = (c.rows, c.cols);
    let k = if adjoint { a.rows } else { a.cols };
    let left = if adjoint { gemm::Left { data: &a.data, rows: 1, cols: a.cols, conj: true } } else { gemm::Left { data: &a.data, rows: a.cols, cols: 1, conj: false } };
    gemm::product(n, m, k, left, &b.data, &mut c.data);
    Work((n * k * m) as f64 * COMPLEX)
}

/// The blocks' side of the scalar loop the kernel replaced (the tests' reference).
#[cfg(test)]
const BLOCK: usize = 8;

/// The scalar loop the kernel replaced, C += op(A)·B blocked 8 × 8 over (i, k, j), each element summed in ascending k
/// (the tests' reference of `product`, which it equals to rounding).
#[cfg(test)]
pub(crate) fn product_reference(c: &mut Mat, a: &Mat, b: &Mat, adjoint: bool) {
    let (n, m) = (c.rows, c.cols);
    let k = if adjoint { a.rows } else { a.cols };
    for ib in (0..n).step_by(BLOCK) {
        for kb in (0..k).step_by(BLOCK) {
            for jb in (0..m).step_by(BLOCK) {
                let je = (jb + BLOCK).min(m);
                for i in ib..(ib + BLOCK).min(n) {
                    let row = &mut c.data[i * m + jb..i * m + je];
                    for kk in kb..(kb + BLOCK).min(k) {
                        let x = if adjoint { a.data[kk * a.cols + i].conj() } else { a.data[i * a.cols + kk] };
                        let from = &b.data[kk * m + jb..kk * m + je];
                        for (r, f) in row.iter_mut().zip(from) {
                            *r = r.mul_add(x, *f);
                        }
                    }
                }
            }
        }
    }
}

mod gemm;

#[cfg(test)]
pub(crate) mod tests;
