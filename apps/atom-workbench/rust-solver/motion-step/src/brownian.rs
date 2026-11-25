//! The Brownian paths (spec `14_step.md` §7; owner of "布朗路径", `20_ownership.md` §1).
//!
//! - Each trajectory three independent standard Brownian paths, a function of time independent of the step.
//! - Time cut into a lattice, its width the scout's first-level companion step; a cell's increment and its first
//!   moment about the middle drawn from the cell's stream (`Brownian(node)`).
//! - A cell's two halves are the Brownian bridge between its ends, drawn from that tree node's stream, down to the
//!   trajectory's step's cells.
//! - A step that does not end on the lattice takes one more bridge at its cut, stream `Bridge(time)`. Jumps do not cut
//!   the lattice.
//! - The tree is read by branch: from the cell to the last bin read, the nodes kept; the next bin's branch built from
//!   where it left.

use motion_core::{Vec3, Work};

/// The tree's branch from the lattice cell to the last bin read (spec §7): what a checkpoint stores of the paths.
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Branch {
    /// Per tree level the node's number and its values (W at the node's ends and the first moment), per axis.
    pub nodes: Vec<(u64, [Vec3; 3])>,
}

/// A trajectory's three Brownian paths (spec §7).
#[derive(Clone, Debug)]
pub(crate) struct Brownian {
    pub seed: u64,
    pub trajectory: u64,
    /// The lattice width (µs): the scout's first-level companion step.
    pub lattice: f64,
    pub branch: Branch,
}

impl Brownian {
    /// The increments W(t1) − W(t0) per axis and their first moments about the middle (spec §7). Precondition:
    /// t0 < t1, both after the last bin read. Guarantee: a pure function of (seed, trajectory, t0, t1), independent of
    /// the step. Work: per tree level two normal draws per axis.
    pub fn increment(&mut self, t0: f64, t1: f64) -> (Vec3, Vec3, Work) {
        todo!()
    }
}
