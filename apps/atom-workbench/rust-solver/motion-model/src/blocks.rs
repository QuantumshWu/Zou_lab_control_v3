//! The block eigen-decomposition (spec `13_node.md` §6; owner of "块本征分解", `20_ownership.md` §1), shared by
//! the step's interaction picture, the selection reference's dressed basis and the landing's closed form.
//!
//! - Input: a node's rest generator Ĝ₀ and the blocks: the structure's exact blocks, cut further into the parts when
//!   the model splits.
//! - Output: the block-diagonal Λ, V, W and every block's κ₂.
//! - Algorithm: `motion_core::eig` block by block (`eig_blocks`).
//! - The selection's reference also refines it once on the ground-like invariant subspace: one Newton step on the
//!   excited-like side, then Rayleigh–Ritz within the subspace (`refine_ground`). For the reference alone, called by
//!   `16_refold_paths.md` §2; the step does not.
//! - Work: by the blocks' actual dimensions.

use motion_core::{EigBlocks, EigError, Mat, Work};

/// A block-diagonal decomposition of a node's rest generator (spec §6).
#[derive(Clone, Debug)]
pub struct BlockEig {
    /// Per block its decomposition (Λ, V, W on the block's own indices) and the partition.
    pub eig: EigBlocks,
    /// Per block κ₂(V).
    pub kappa2: Vec<f64>,
}

/// The block eigen-decomposition of Ĝ₀ on the given blocks (spec §6). Owner: "块本征分解". Precondition: the
/// blocks partition P and Ĝ₀ has no element between them. Guarantee: `eig`'s per block. Work: `eig_blocks`'.
pub fn decompose(generator: &Mat, blocks: &[Vec<usize>]) -> Result<(BlockEig, Work), EigError> {
    todo!()
}

/// The reference's refinement on the ground-like invariant subspace (spec §6; `16_refold_paths.md` §2): one Newton
/// step on the excited-like side, Rayleigh–Ritz within the subspace. Precondition: `ground_like` per block the
/// number n_g of ground-like dressed states. Guarantee: the subspace invariant to the Newton step's quadratic
/// order. Work: per block the step's solves and the Ritz problem, counted.
pub fn refine_ground(eig: &mut BlockEig, generator: &Mat, ground_like: &[usize]) -> Result<Work, EigError> {
    todo!()
}
