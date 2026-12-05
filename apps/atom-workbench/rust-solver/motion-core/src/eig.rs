//! Eigen-decompositions (spec `10_core.md` §3.1–§3.3; owner of "本征分解", `20_ownership.md` §1).
//!
//! - `eigh`: Hermitian, by Householder tridiagonalization and the implicit QL with Wilkinson shifts, iterated to
//!   round-off: an off-diagonal element is zero once ≤ u·(|d_i| + |d_{i+1}|) (`eig/hermitian.rs`).
//! - `eig`: general complex, by Householder to Hessenberg, the single-shift complex QR with Wilkinson and exceptional
//!   shifts to the Schur form T (LAPACK zhseqr/zlahqr), back substitution for T's right eigenvectors moved to the
//!   original basis (LAPACK ztrevc), and the left ones W = V⁻¹ by the back substitution's inverse in the unitary
//!   frame (`eig/general.rs`); the one implementation, the step kernel's blocks included.
//! - `eig_blocks`: `eig` block by block on a partition the caller gives (the structure's exact blocks, the split's
//!   parts); it judges no block itself.
//!
//! None returns a half-made decomposition: past 30n iterations it returns `EigError`.

mod fixed;
mod general;
mod hermitian;
mod kappa;
mod three;
#[cfg(test)]
mod reference;

pub use general::{eig_in, EigOptions, EigScratch};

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
#[derive(Clone, Debug, Default)]
pub struct Eig {
    /// λ_k, in the order of the Schur form's diagonal (the order the QR leaves them in).
    pub values: Vec<C64>,
    /// V, n × n row-major, column k the right eigenvector of λ_k, of unit 2-norm.
    pub right: Mat,
    /// W = V⁻¹, n × n row-major, row k the left eigenvector of λ_k.
    pub left: Mat,
    /// The centre c the values are taken about (`EigOptions::centre`: the values are A − c·I's); 0 without.
    pub centre: f64,
    /// A strict upper bound of the whole set's κ₂(V) = ‖V‖₂‖V⁻¹‖₂ (every rounding counted, the inverse's error
    /// included; spec §3.3a), ∞ where ‖WV − I‖₂ may reach 1; NaN from `eig_no_kappa`, which does not compute it.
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

/// An iteration that did not converge within 30n iterations -- or, of `eig`, eigenvectors that are not a basis (V
/// singular or not finite: a matrix defective to round-off), reported with the iterations the QR took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigError {
    pub dimension: usize,
    pub iterations: usize,
}

/// The Hermitian eigen-decomposition of A, λ ascending (spec §3.1). Owner: "本征分解". Precondition: A square and
/// Hermitian (its Hermitian part (A + A†)/2 is what is decomposed). Guarantee: ‖AV − VΛ‖ ≤ n·u·‖A‖, ‖V†V − I‖ ≤ n·u;
/// `EigError` past 30n QL iterations. Work: the reduction (about (16/3)n³ real), the QL's rotations and the back
/// transformation, counted as they run.
pub fn eigh(a: &Mat) -> Result<(Eigh, Work), EigError> {
    hermitian::eigh(a)
}

/// The general complex eigen-decomposition of A (spec §3.2). Owner: "本征分解". Precondition: A square. Guarantee:
/// ‖AV − VΛ‖ ≤ n·u·‖A‖, W·V = I to n·u·κ₂; `EigError` past 30n QR iterations or where V is not a basis. Work: the
/// Hessenberg reduction, the QR sweeps, the two back substitutions, V and W, and κ₂'s bound, counted as they run.
pub fn eig(a: &Mat) -> Result<(Eig, Work), EigError> {
    general::eig(a, true)
}

/// The strict upper bound of κ₂(V) = ‖V‖₂‖V⁻¹‖₂ from V and its computed inverse W (spec §3.3a "κ₂'s bound"): every
/// rounding counted, the inverse's error ‖WV − I‖₂ included; ∞ where that error's bound reaches 1. `eig`'s `kappa2`
/// is this of its V and W; a caller that assembles V and W from parts (`motion-model`'s block-diagonal spectra) calls
/// it on the whole. Precondition: V and W n × n. Work: three n³ `COMPLEX` products, the moduli and the power
/// iterations' steps.
pub fn kappa2_up(v: &Mat, w: &Mat) -> (f64, Work) {
    assert!(v.rows == v.cols && w.rows == v.rows && w.cols == v.cols, "κ₂'s bound of a {}x{} V and a {}x{} W", v.rows, v.cols, w.rows, w.cols);
    let (kappa, work, _) = kappa::kappa2_steps(v, w);
    (kappa, work)
}

/// `eig` without κ₂: the same decomposition (λ, V, W = V⁻¹) by the same implementation, its
/// `kappa2` NaN -- for the callers no one reads κ₂ of (its bound, three n³ products and the power iterations, is
/// about a quarter of `eig`'s work at n = 34). Precondition, guarantee: as `eig` but κ₂. Work: `eig`'s less κ₂'s
/// bound.
pub fn eig_no_kappa(a: &Mat) -> Result<(Eig, Work), EigError> {
    general::eig(a, false)
}

/// `eig` block by block on the caller's partition (spec §3.3). Precondition: the blocks partition 0..n and A has no
/// element between two blocks. Guarantee: each block's as `eig`. Work: the sum of the blocks'.
pub fn eig_blocks(a: &Mat, blocks: &[Vec<usize>]) -> Result<(EigBlocks, Work), EigError> {
    blocks_by(a, blocks, true)
}

/// `eig_blocks` by `eig_no_kappa`: each block's κ₂ NaN. Precondition, guarantee: as `eig_blocks` but κ₂. Work: the
/// blocks' `eig_no_kappa`.
pub fn eig_blocks_no_kappa(a: &Mat, blocks: &[Vec<usize>]) -> Result<(EigBlocks, Work), EigError> {
    blocks_by(a, blocks, false)
}

/// `eig_blocks` and `eig_blocks_no_kappa`, one implementation.
fn blocks_by(a: &Mat, blocks: &[Vec<usize>], kappa: bool) -> Result<(EigBlocks, Work), EigError> {
    eig_blocks_in(a, blocks, EigOptions { kappa, centre: false }, &mut EigScratch::new())
}

/// `eig_blocks` on the caller's scratch (`eig_in` block by block, the scratch shared by the blocks), each block's
/// decomposition with `options` (κ₂, a centre of its own). Precondition, guarantee: `eig_blocks`'s. Work: the blocks'
/// `eig_in` and their copies.
pub fn eig_blocks_in(a: &Mat, blocks: &[Vec<usize>], options: EigOptions, scratch: &mut EigScratch) -> Result<(EigBlocks, Work), EigError> {
    assert_eq!(a.rows, a.cols, "the eigen-decomposition of a {}x{} matrix", a.rows, a.cols);
    debug_assert!(
        {
            let mut seen = vec![false; a.rows];
            blocks.iter().flatten().all(|&s| s < a.rows && !std::mem::replace(&mut seen[s], true)) && seen.iter().all(|&s| s)
        },
        "the blocks partition the matrix's indices"
    );
    let mut eigs = Vec::with_capacity(blocks.len());
    let mut work = Work(0.0);
    let mut block = Mat::default();
    for states in blocks {
        let m = states.len();
        block.rows = m;
        block.cols = m;
        block.data.clear();
        for &s in states {
            block.data.extend(states.iter().map(|&t| a[(s, t)]));
        }
        let mut e = Eig::default();
        let w = general::eig_in(&block, options, scratch, &mut e)?;
        work += w + Work((m * m) as f64 * crate::work::MOVED);
        eigs.push(e);
    }
    Ok((EigBlocks { blocks: blocks.to_vec(), eigs }, work))
}

/// The Householder reflector P = I − β·v·v† that maps x (the vector `v` holds on entry, of length ≥ 1) to
/// −phase(x₀)·‖x‖·e₀: v ← x + phase(x₀)‖x‖e₀ in place, returned (β, −phase(x₀)‖x‖). None where x below its first
/// element is zero (no reflection needed). Work: 3 per element + 2·`DIVISION` + 3·`COMPLEX`.
pub(crate) fn reflector(v: &mut [C64]) -> Option<(f64, C64)> {
    let tail: f64 = v[1..].iter().map(|z| z.norm_sqr()).sum();
    if tail == 0.0 {
        return None;
    }
    let x0 = v[0];
    let norm = (x0.norm_sqr() + tail).sqrt();
    let size = x0.abs();
    let phase = if size == 0.0 { C64::ONE } else { x0.scale(1.0 / size) };
    v[0] = x0 + phase.scale(norm);
    let beta = 2.0 / (v[0].norm_sqr() + tail);
    Some((beta, -phase.scale(norm)))
}

#[cfg(test)]
mod tests;
