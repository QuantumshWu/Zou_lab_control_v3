//! Eigen-decompositions (spec `10_core.md` §3.1–§3.3; owner of "本征分解", `20_ownership.md` §1).
//!
//! - `eigh`: Hermitian, by Householder tridiagonalization and the implicit QL with Wilkinson shifts, iterated to
//!   round-off: an off-diagonal element is zero once ≤ u·(|d_i| + |d_{i+1}|).
//! - `eig`: general complex, by Householder to Hessenberg, the single-shift complex QR with Wilkinson and exceptional
//!   shifts to the Schur form T (LAPACK zhseqr/zlahqr), back substitution for T's right eigenvectors moved to the
//!   original basis (LAPACK ztrevc), and the left ones W = V⁻¹ by LU.
//! - `eig_blocks`: `eig` block by block on a partition the caller gives (the structure's exact blocks, the split's
//!   parts); it judges no block itself.
//!
//! None returns a half-made decomposition: past 30n iterations it returns `EigError`.

use crate::complex::C64;
use crate::dense::Mat;
use crate::work::Work;

/// The Hermitian decomposition A = V·diag(λ)·V†.
#[derive(Clone, Debug)]
pub struct Eigh {
    /// λ ascending, in the matrix's own unit.
    pub values: Vec<f64>,
    /// V, n × n row-major, column k the eigenvector of λ_k.
    pub vectors: Mat,
}

/// The general decomposition A·V = V·Λ, W·A = Λ·W, W = V⁻¹.
#[derive(Clone, Debug)]
pub struct Eig {
    /// λ_k, in the order the QR deflates them.
    pub values: Vec<C64>,
    /// V, n × n row-major, column k the right eigenvector of λ_k.
    pub right: Mat,
    /// W = V⁻¹, n × n row-major, row k the left eigenvector of λ_k.
    pub left: Mat,
    /// Per eigenvalue its condition number ‖w_k‖·‖v_k‖/|w_k†v_k|.
    pub cond: Vec<f64>,
    /// The whole set's κ₂(V) = ‖V‖₂‖V⁻¹‖₂.
    pub kappa2: f64,
}

/// A block-diagonal decomposition: per block of the partition its `Eig` (spec §3.3).
#[derive(Clone, Debug)]
pub struct EigBlocks {
    /// The partition as given: each block's indices into the matrix.
    pub blocks: Vec<Vec<usize>>,
    /// Per block its decomposition on the block's own indices, in the order of `blocks`.
    pub eigs: Vec<Eig>,
}

/// An iteration that did not converge within 30n iterations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigError {
    pub dimension: usize,
    pub iterations: usize,
}

/// The Hermitian eigen-decomposition of A, λ ascending (spec §3.1). Owner: "本征分解". Precondition: A square and
/// Hermitian. Guarantee: ‖AV − VΛ‖ ≤ n·u·‖A‖, ‖V†V − I‖ ≤ n·u; `EigError` past 30n iterations. Work: the reduction
/// ((16/3)n³ real), the QL's rotations and the back transformation, counted as they run.
pub fn eigh(a: &Mat) -> Result<(Eigh, Work), EigError> {
    todo!()
}

/// The general complex eigen-decomposition of A (spec §3.2). Owner: "本征分解". Precondition: A square. Guarantee:
/// ‖AV − VΛ‖ ≤ n·u·‖A‖, W·V = I to n·u·κ₂; `EigError` past 30n iterations. Work: the Hessenberg reduction, the QR
/// sweeps, the back substitution and the LU inverse, counted as they run.
pub fn eig(a: &Mat) -> Result<(Eig, Work), EigError> {
    todo!()
}

/// `eig` block by block on the caller's partition (spec §3.3). Precondition: the blocks partition 0..n and A has no
/// element between two blocks. Guarantee: each block's as `eig`. Work: the sum of the blocks'.
pub fn eig_blocks(a: &Mat, blocks: &[Vec<usize>]) -> Result<(EigBlocks, Work), EigError> {
    todo!()
}
