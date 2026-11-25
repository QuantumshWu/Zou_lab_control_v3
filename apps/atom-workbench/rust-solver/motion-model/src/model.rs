//! The run model of one P (spec `13_node.md` §7; `02_pipeline.md` step 5): the structure, the fold, the split and
//! the tables, built once and read-only. Skeleton-added file: the spec names `Model` and its methods in §7 without a
//! file of its own.

use crate::fold::{Rs, Tweezer};
use crate::node::{Class, Node};
use crate::split::Split;
use crate::structure::{Retained, Structure};
use crate::tables::{Plan, Reach};
use motion_atom::{Atom, Cluster, Depths, Quadratic, Scene};
use motion_core::{Vec3, Work};
use std::sync::Arc;

/// One P's run model (spec §7).
#[derive(Clone, Debug)]
pub struct Model {
    scene: Arc<Scene>,
    atom: Arc<Atom>,
    tweezer: Arc<Tweezer>,
    p: Retained,
    structure: Structure,
    rs: Rs,
    split: Split,
    plan: Plan,
    classes: Vec<Class>,
}

impl Model {
    /// The model of P: structure, fold, reach, split and tables (`02_pipeline.md` step 5). Precondition: `tweezer`
    /// the scene's full reference; `samples` the walked momenta for the tables (`13_node.md` §2.3); `model_errors`
    /// the selection's A per reading for the drop tier (none before the selection); `memory` the selection's
    /// `paths::memory` on a node (its exact fold's τ_mem), which the split's second-order prior reads at the structure
    /// point (`12_structure_fold.md` §6.4; passed in, motion-model cannot depend on motion-select). Guarantee: the
    /// drop tier, the split and the tables chosen by their own rules. Work: the parts' work summed.
    pub fn build(
        scene: Arc<Scene>,
        atom: Arc<Atom>,
        tweezer: Arc<Tweezer>,
        p: Retained,
        samples: &[Vec3; 4],
        model_errors: Option<&[f64]>,
        memory: &dyn Fn(&Node) -> f64,
    ) -> Result<(Model, Work), String> {
        todo!()
    }
    /// The node at (r, κ, t): from the tables, or the point fold where they refuse (spec §2, §5). Guarantee: the
    /// split applied when the model splits. Work: `Node::work()`.
    pub fn node(&self, r: &Vec3, kappa: &Vec3, t: f64) -> Result<Node, String> {
        todo!()
    }
    /// The point fold's node at (r, κ, t) (spec §5). Work: `Node::work()`.
    pub fn point_node(&self, r: &Vec3, kappa: &Vec3, t: f64) -> Result<Node, String> {
        todo!()
    }
    /// The reach bound (`Plan::reach`).
    pub fn reach(&self) -> &Reach {
        todo!()
    }
    /// The photon classes.
    pub fn classes(&self) -> &[Class] {
        todo!()
    }
    /// The explicit clusters of P.
    pub fn clusters(&self) -> &[Cluster] {
        todo!()
    }
    /// P.
    pub fn retained(&self) -> &Retained {
        todo!()
    }
    /// Whether P holds an excited state (an explicit model: three nodes a step, K_f on its nodes).
    pub fn is_explicit(&self) -> bool {
        todo!()
    }
    pub fn structure(&self) -> &Structure {
        todo!()
    }
    pub fn split(&self) -> &Split {
        todo!()
    }
    pub fn scene(&self) -> &Arc<Scene> {
        todo!()
    }
    pub fn atom(&self) -> &Arc<Atom> {
        todo!()
    }
    /// The tweezer fold's `still`, for the scene's potentials.
    pub fn depths(&self) -> Depths {
        todo!()
    }
    /// The other light's smooth light shift of the populations at r, its second-order expansion (skeleton-added:
    /// `running_potential`, which the reported trap adds to the trap light's potential, `11_atom_scene.md` §4.2).
    /// Work: one node's, counted.
    pub fn running_potential(&self, r: &Vec3, populations: &[f64]) -> Result<(Quadratic, Work), String> {
        todo!()
    }
}
