//! Dense matrices (spec `10_core.md` §2): `Mat`, the n × m complex matrix stored row-major; `RMat`, the real one;
//! `Vec3` = [f64; 3] and `Mat3` = [[f64; 3]; 3] for the lab axes. Products, adjoint products and multiply-adds in
//! 8 × 8 blocks with four complex numbers per inner group (n up to about 1100: the selection's whole-sector lattice);
//! the LU factorization with partial pivoting and its solve; the 2-norm's bound √(‖A‖₁‖A‖∞) and its exact value from
//! the largest eigenvalue of A†A. Every function counts its work (§5) and returns it.

use crate::complex::C64;
use crate::eig::EigError;
use crate::work::Work;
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

/// A Hermitian n × n matrix (A = A† to round-off), stored in full, row-major. Skeleton-added: `[Herm; 3]` is the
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
        todo!()
    }
    /// The n × n identity. Work: `MOVED` per element.
    pub fn identity(n: usize) -> Mat {
        todo!()
    }
    /// A† (m × n). Guarantee: exact. Work: `MOVED` per element.
    pub fn adjoint(&self) -> Mat {
        todo!()
    }
    /// The product A·B (A n × k, B k × m), blocked 8 × 8. Precondition: a.cols = b.rows. Guarantee: each element
    /// within γ_k·Σ|a||b| of the exact. Work: n·k·m `COMPLEX`.
    pub fn mul(a: &Mat, b: &Mat) -> (Mat, Work) {
        todo!()
    }
    /// The adjoint product A†·B (A k × n, B k × m). Precondition: a.rows = b.rows. Guarantee and work as `mul`.
    pub fn adjoint_mul(a: &Mat, b: &Mat) -> (Mat, Work) {
        todo!()
    }
    /// C += α·A·B in place. Precondition: the shapes agree. Guarantee as `mul`. Work: n·k·m `COMPLEX` + n·m `COMPLEX`.
    pub fn mul_add(c: &mut Mat, alpha: C64, a: &Mat, b: &Mat) -> Work {
        todo!()
    }
    /// A·v (A n × m, v of m). Precondition: v.len() = cols. Work: n·m `COMPLEX`.
    pub fn apply(&self, v: &[C64]) -> (Vec<C64>, Work) {
        todo!()
    }
    /// self += α·other, elementwise. Precondition: equal shapes. Work: n·m `COMPLEX`.
    pub fn add_scaled(&mut self, alpha: C64, other: &Mat) -> Work {
        todo!()
    }
    /// ‖A‖₁, the largest column sum of moduli. Work: per element `DIVISION` + 3, plus the sums.
    pub fn norm1(&self) -> (f64, Work) {
        todo!()
    }
    /// ‖A‖∞, the largest row sum of moduli. Work as `norm1`.
    pub fn norm_inf(&self) -> (f64, Work) {
        todo!()
    }
    /// The Frobenius norm. Work: 3 per element + `DIVISION`.
    pub fn norm_frobenius(&self) -> (f64, Work) {
        todo!()
    }
    /// An upper bound of the 2-norm, √(‖A‖₁‖A‖∞) ≥ ‖A‖₂. Work: `norm1` + `norm_inf` + `DIVISION`.
    pub fn norm2_bound(&self) -> (f64, Work) {
        todo!()
    }
    /// The 2-norm ‖A‖₂ = √λ_max(A†A), from the Hermitian decomposition (`eigh`). Guarantee: λ_max within n·u·‖A‖₂².
    /// Work: the product A†A plus `eigh`'s.
    pub fn norm2(&self) -> Result<(f64, Work), EigError> {
        todo!()
    }
}

impl Index<(usize, usize)> for Mat {
    type Output = C64;
    /// Element (i, j). Precondition: i < rows, j < cols.
    fn index(&self, (i, j): (usize, usize)) -> &C64 {
        &self.data[i * self.cols + j]
    }
}

impl IndexMut<(usize, usize)> for Mat {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut C64 {
        &mut self.data[i * self.cols + j]
    }
}

impl RMat {
    /// The n × m zero matrix. Work: 1 per element.
    pub fn zeros(rows: usize, cols: usize) -> RMat {
        todo!()
    }
}

impl Index<(usize, usize)> for RMat {
    type Output = f64;
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.data[i * self.cols + j]
    }
}

impl IndexMut<(usize, usize)> for RMat {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.data[i * self.cols + j]
    }
}

impl Lu {
    /// The LU factorization with partial pivoting of the n × n matrix A. Precondition: A square. Guarantee: PA = LU
    /// to n·u·‖A‖ times the pivot growth; `Singular` on an exactly zero pivot. Work: (2/3)n³ `COMPLEX` + n² `DIVISION`.
    pub fn factor(a: &Mat) -> Result<(Lu, Work), Singular> {
        todo!()
    }
    /// X = A⁻¹·B by the two triangular solves. Precondition: b.rows = n. Guarantee: backward stable. Work:
    /// 2n²·b.cols `COMPLEX` + n·b.cols `DIVISION`.
    pub fn solve(&self, b: &Mat) -> (Mat, Work) {
        todo!()
    }
    /// A⁻¹, the solve on the identity. Work: as `solve` with n right-hand sides.
    pub fn inverse(&self) -> (Mat, Work) {
        todo!()
    }
}
