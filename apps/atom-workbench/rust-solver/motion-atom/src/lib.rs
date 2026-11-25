//! motion-atom: the request and its checks, the atom model, the light field and the scene's Hamiltonian by terms
//! (spec `11_atom_scene.md`). The request is the only definition of the atomic physics: the couplings, H0, the
//! outside forms and the emission are computed by the app and sent (`11_atom_scene.md` §1).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1).

// Skeleton: the bodies are `todo!()`; remove this line when the crate is implemented.
#![allow(dead_code, unused_variables)]

mod atom;
mod field;
mod request;
mod scene;

#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use atom::{photon_weight, Atom, Cluster, Symmetry};
pub use field::{Amplitude, Field, FieldValue, Light};
pub use request::{Beam, Level, Manifold, OutsideForm, Request, Transition, GROUND, STATES};
pub use scene::{Coupling, Depths, Floquet, Loss, Quadratic, Scene, Trap};
