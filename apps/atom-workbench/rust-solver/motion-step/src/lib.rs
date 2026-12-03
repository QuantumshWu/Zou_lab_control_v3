//! motion-step: one step, the jumps, the photons, the force noise and one trajectory's run on G (spec `14_step.md`;
//! FINAL_8state_pipeline §2.4).
//!
//! A trajectory (r, κ, ψ) is advanced at one constant step τ. A step is A(τ/2)·B(τ)·A(τ/2): the reference flow A
//! (`reference.rs`) around the internal state's propagation B by the known-frequency kernel (`limit_f.rs`, its closed
//! form `limit_f_closed.rs`) with its kick, the jumps and photons (`photon.rs`) and the momentum diffusion (`noise.rs`,
//! `brownian.rs`); symplectic in its conservative part, self-reversible, second order. 【propagation.md §2.1】
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1; `14_step.md` §11).

mod brownian;
mod domain;
mod limit_f;
mod limit_f_closed;
mod noise;
mod pattern;
mod photon;
mod quadrature;
mod reference;
mod step;
mod trajectory;
mod windows;

pub use reference::{stable, Stability};
pub use step::{Refused, Step};
pub use trajectory::{Fate, Outcome, Reading, Reads, State, Trajectory, Window};
