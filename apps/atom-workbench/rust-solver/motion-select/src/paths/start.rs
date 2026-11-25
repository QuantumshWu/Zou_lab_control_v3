//! The start of a path (spec `16_refold_paths.md` §10; owner of "起点", `20_ownership.md` §1).
//!
//! - The scout's state is a ground block. Each model's start is the point on its own manifold, lifted by X + X¹,
//!   whose ground block equals the scout's on P's ground pairs: one s × s linear solve.
//! - **e_fibre**: the scout state's remainder d that P cannot represent (e.g. the F=1/F=2 coherences where P holds no
//!   cross-cluster coherence); it evolves freely on the fast fibre and enters no slow block; its effect on a reading
//!   is at most |r[Y; I]·b_d|; booked as e_fibre; beyond its share the path grows P, else the whole sector.
//! - Starts only on separated nodes: a cut drawn on an unseparated node moves along the same trajectory to the first
//!   separated node after it.

use motion_core::{Work, C64};
use motion_model::riccati::Fold;

/// A model's start on a path (spec §10).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Start {
    /// ρ_P at the start (s).
    pub rho: Vec<C64>,
    /// e_fibre's bound |r[Y; I]·b_d| (row units).
    pub e_fibre: f64,
}

/// The start of the model with fold `fold` from the scout's ground block (spec §10). Owner: "起点". Precondition: the
/// node separated. Guarantee: the lifted ground block equals the scout's on P's ground pairs; the remainder's bound
/// booked. Work: one s × s LU and the products, counted.
pub(crate) fn start(fold: &Fold, ground: &[C64]) -> Result<(Start, Work), String> {
    todo!()
}
