//! motion-model: the structure (four tiers), the one fold rule, the F=1/F=2 split, the nodes and their tables, the
//! block eigen-decomposition and the exact fold's solver (spec `12_structure_fold.md`, `13_node.md`,
//! `16_refold_paths.md` §2–§3, §5, §8).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1). `riccati` is a public module because the
//! spec calls its functions by the module's name (`riccati::fold`, `riccati::solve_s`, `riccati::separated`,
//! `riccati::fast_noise`).

// Skeleton: the bodies are `todo!()`; remove this line when the crate is implemented.
#![allow(dead_code, unused_variables)]

mod blocks;
pub mod limit_a_counters;
mod fold;
mod memory;
mod model;
mod node;
pub mod riccati;
mod split;
mod structure;
mod tables;

pub use blocks::{decompose, refine_ground, BlockEig};
pub use fold::{
    AmplitudeSum, AtomKind, AtomTerm, Atoms, Blocks, Direct, Factor, Family, FamilyKind, FoldBlock, FoldPlan, FoldPoint, JumpElement,
    LegSum, Rs, SegmentShape, Table, TableTarget, Tweezer,
};
pub use memory::memory_at;
pub use model::Model;
/// LIMIT-G round 9 research: the point fold's stages (time s, work, calls) taken.
pub fn point_stages_take() -> [(f64, f64, u64); 24] {
    std::mem::take(&mut *fold::point::STAGES_ALL.lock().unwrap())
}
/// LIMIT-K round 4 research: the point fold's direct terms on contiguous rows (`fold::point::FLAT`).
pub fn point_flat(on: bool) {
    fold::point::FLAT.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub use node::flat::{with_diag_probes, with_probe_states};
pub use node::{nodes_made, tensor_index, Channel, ChannelPart, Class, ClassLayout, ComponentLayout, DecayPair, Deviation, FastNoise, Making, Node, NodeLayout, NodeRef, Probes, Probing};
pub use split::{parts_gap, GapElement, Split, SplitLayout, SplitRecord};
pub use structure::{zero, Beat, DropBound, DropCandidate, Frame, Retained, Structure, Term, Tier};
pub use tables::{IntensityBox, Kinematics, Plan, Reach, TableRecord, Walked};
