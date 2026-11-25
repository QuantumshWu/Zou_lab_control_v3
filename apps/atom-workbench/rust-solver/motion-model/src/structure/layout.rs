//! The node layout (spec `12_structure_fold.md` §8; `13_node.md` §1.1): laid out at model build (B10), re-laid per
//! prefix by the drop (B11), final after B12. A node only fills numbers into it. Owner `Model`; lent `&`.
//!
//! Flat indices: the generator's slot `slot` starts at slot·n²; gradient axis i's slot at (1 + i)·S·n² + slot·n².

use super::Beat;
use crate::fold::FoldPlan;
use crate::node::{Class, Node};
use super::Structure;
use motion_core::Vec3;

/// One component of a photon class (§8 `classes`).
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentLayout {
    /// Its emission axis (spherical â).
    pub axis: u8,
    /// Its beat slot.
    pub slot: u32,
    /// The channel's reference beat (into `NodeLayout::beats`).
    pub reference: u32,
    /// Its range in the node's flat jump elements.
    pub start: u32,
    pub end: u32,
    /// Per element (b, a), indices into P.
    pub entries: Vec<(u16, u16)>,
    /// Per element its plane wave's wave vector (1/µm).
    pub waves: Vec<Vec3>,
}

/// One photon class with its components (§8 `classes`).
#[derive(Clone, Debug, PartialEq)]
pub struct ClassLayout {
    pub class: Class,
    pub components: Vec<ComponentLayout>,
}

/// One decay product ℓ_l†ℓ_r's pair of components and the slots it lands on (§8 `decay_pairs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecayPair {
    /// (class, component) of ℓ_l and ℓ_r.
    pub left: (u32, u32),
    pub right: (u32, u32),
    /// The slot of beat_r − beat_l and of its opposite (None when that beat has no slot: structurally zero).
    pub forward: Option<u32>,
    pub backward: Option<u32>,
}

/// One lift group (§8 `lift_groups`): its key and slow beat, Q × P flat.
#[derive(Clone, Debug, PartialEq)]
pub struct LiftGroup {
    pub key: Vec<i32>,
    pub beat: u32,
    /// Its Q rows (model states).
    pub rows: Vec<u32>,
}

/// The split's pre-laid targets (§6.2).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitLayout {
    /// Per folded beat k: its slot and the flat positions P_k of its between-parts elements (b, a).
    pub folded: Vec<(u32, Vec<(u16, u16)>)>,
    /// Per product (k, k′): the slot κ(k, k′) it lands on.
    pub products: Vec<(u32, u32, u32)>,
    /// Per dressing (component slot m, k): the slot it lands on.
    pub dressings: Vec<(u32, u32, u32)>,
}

/// The node layout (§8).
#[derive(Clone, Debug)]
pub struct NodeLayout {
    /// n = |P|.
    pub n: usize,
    /// The node's beats, the rest beat first: S slots.
    pub beats: Vec<Beat>,
    pub classes: Vec<ClassLayout>,
    /// Σ jump elements over every component.
    pub jump_elements: u32,
    pub decay_pairs: Vec<DecayPair>,
    pub lift_groups: Vec<LiftGroup>,
    pub split: Option<SplitLayout>,
    /// Flat indices the run writes: generator and gradient cells, θ and decay cells, the split's new cells.
    pub clears: Vec<u32>,
    /// The lift's cells (cleared on read-out steps only).
    pub lift_clears: Vec<u32>,
    /// The template: laid out, every number zero (`Node::template(layout)`); the pools clone it.
    pub template: Box<Node>,
}

impl NodeLayout {
    /// B10 (§8). Guarantee: every cell a node of this model writes has its place; a node fills numbers only.
    pub fn of(structure: &Structure, plan: &FoldPlan, classes: &[Class]) -> NodeLayout {
        todo!("B10 NodeLayout::of")
    }
}
