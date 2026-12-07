//! motion-model: the structure (four tiers), the one fold rule, the F=1/F=2 split, the nodes and their tables (spec
//! `12_structure_fold.md`, `13_node.md`).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1).

mod fold;
mod lean;
mod model;
mod node;
mod split;
mod structure;
mod tables;
mod uid;

pub use fold::{
    AmplitudeSum, AtomKind, AtomTerm, Atoms, Blocks, Direct, Factor, Family, FamilyKind, FoldBlock, FoldPlan, FoldPoint, JumpElement,
    LegSum, Rs, SegmentShape, Table, TableTarget, Tweezer,
};
pub use model::{Model, Purchase};
pub use node::{nodes_made, tensor_index, Channel, ChannelPart, Class, ClassLayout, ComponentLayout, DecayPair, Deviation, FastNoise, Making, Node, NodeLayout, NodeRef, Probes, Probing};
pub use split::{parts_gap, CertifiedBox, GapElement, Split, SplitBound, SplitLayout, SplitRecord};
pub use structure::{zero, Beat, DropBound, DropCandidate, Frame, Retained, Structure, Term, Tier};
pub use tables::{IntensityBox, Kinematics, Plan, Reach, TableRecord, Walked};
