//! motion-step: one step, the jumps, the photons, the force noise and one trajectory's run (spec `14_step.md`).
//!
//! A trajectory (r, κ, ψ) is advanced at one constant step τ. A step is A(τ/2)·B(τ)·A(τ/2): the reference flow A
//! (`reference.rs`) around the internal state's propagation B (`picture.rs`) with its kick (`kick.rs`), the
//! quadrature (`quadrature.rs`), the jumps (`jump.rs`, `photon.rs`) and the momentum diffusion (`noise.rs`,
//! `brownian.rs`); symplectic in its conservative part, self-reversible, second order. 【propagation.md §2.1】
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1; `14_step.md` §11).

mod brownian;
mod cut;
mod domain;
mod jump;
mod kick;
mod noise;
mod photon;
mod picture;
mod prof;
mod quadrature;
mod reference;
mod step;
mod trajectory;
mod windows;

pub use cut::Weighed;
pub use reference::{stable, Stability};
pub use step::{Refused, Step};
#[cfg(feature = "prof")]
pub use prof::take as prof_take;
pub use trajectory::{probe_step, Checkpoint, Probe, Fate, Outcome, Reading, Reads, State, Trajectory, Window};
