//! B10: the node layout filled from the structure and the fold's plan (spec `12_structure_fold.md` §8). The type is
//! `node::flat::NodeLayout` (one definition, the node's); this module only builds it. Re-laid per prefix by the drop
//! (B11), final after B12.

use super::Structure;
use crate::fold::FoldPlan;
use crate::node::flat::NodeLayout;
use crate::node::Class;

/// B10 (§8). Guarantee: every cell a node of this model writes has its place; a node fills numbers only.
pub(crate) fn layout_of(structure: &Structure, plan: &FoldPlan, classes: &[Class]) -> NodeLayout {
    todo!("B10 layout_of")
}
