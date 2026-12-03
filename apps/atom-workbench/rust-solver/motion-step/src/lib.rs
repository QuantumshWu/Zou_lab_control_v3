//! motion-step: one step, the jumps, the photons, the force noise and one trajectory's run (spec `14_step.md`).
//!
//! A trajectory (r, κ, ψ) is advanced at one constant step τ. A step is A(τ/2)·B(τ)·A(τ/2): the reference flow A
//! (`reference.rs`) around the internal state's propagation B (`picture.rs`) with its kick (`kick.rs`), the
//! quadrature (`quadrature.rs`), the jumps (`jump.rs`, `photon.rs`) and the momentum diffusion (`noise.rs`,
//! `brownian.rs`); symplectic in its conservative part, self-reversible, second order. 【propagation.md §2.1】
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1; `14_step.md` §11).

pub mod check8;
mod brownian;
mod cut;
mod domain;
mod jump;
mod kick;
mod noise;

/// LIMIT-G round 9 research (ZLC_FASTK): the step's K_f on a node (`noise::fast_part`, the explicit model's fast part
/// of the force correlation), for the selection's temperature reading -- the same quantity the step adds.
pub fn study_fast_k(node: &motion_model::Node, blocks: &[Vec<usize>], t: f64, probes: &[motion_core::Mat; 3], doppler: &[f64]) -> Result<[motion_core::Mat; 3], String> {
    noise::fast_part(node, blocks, t, probes, doppler).map(|(f, _)| f.k.map(|h| h.0))
}
mod photon;
mod picture;
mod prof;
mod quadrature;
mod reference;
mod step;
mod trajectory;
mod windows;
mod limit_f;
// LIMIT_S part 2: always built (the explicit models' whole step, `limit_s_explicit.rs`)
mod limit_f16;
mod limit_f_closed;
// LIMIT_S part 7: the kick's sums by the dressed quadrature (LIMS_FDRESS=1)
mod limit_s_fdress;
// LIMIT_S part 8: the dressed quadrature at its arithmetic (LIMS_FD8=1)
mod limit_s_fd8;
#[cfg(test)]
mod limit_f_tests;
#[cfg(test)]
mod limit_s_tests;

pub use cut::Weighed;
pub use reference::{stable, Stability};
pub use step::{mstep_gate, Refused, Step};
#[cfg(feature = "prof")]
pub use prof::take as prof_take;
pub use trajectory::{probe_step, PRICED_NODES, PRICED_TAU, PROBE_NODES, Checkpoint, Probe, Fate, Outcome, Reading, Reads, State, Trajectory, Window};
