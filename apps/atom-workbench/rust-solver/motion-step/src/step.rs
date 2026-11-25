//! One step A(τ/2)·B(τ)·A(τ/2) (spec `14_step.md` §1–§8; the `step` module of `03_engineering.md` §1, owner of the
//! judgement "一步是否被拒" (`Step::attempt`), `20_ownership.md` §2). Skeleton-added file: the spec's step-to-file
//! table names the parts' files; the step itself, `Step` and `attempt`, live here.
//!
//! The step: the reference's first half flow (`reference.rs`); the internal propagation with its quadrature, kick,
//! jumps, photons and diffusion at r_h (`picture.rs`, `quadrature.rs`, `kick.rs`, `jump.rs`, `photon.rs`,
//! `noise.rs`); the second half flow. A step depends on its own inputs alone, no state across steps
//! (`01_principles.md` §3.8).

use crate::brownian::Brownian;
use motion_core::{Vec3, Work, C64};
use motion_model::Model;

/// The scheme's own refusal of a step (spec §9): the step is halved; refused down to the time's round-off, the
/// trajectory fails.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused {
    /// The step's start (µs).
    pub t: f64,
    /// Why, in English for the run record.
    pub reason: String,
}

/// A trajectory's state between steps: (r, κ, ψ) at t (spec intro of `14_step.md`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct State {
    pub t: f64,
    pub r: Vec3,
    pub kappa: Vec3,
    /// ψ, the cluster's unnormalized state between two jumps, on P.
    pub psi: Vec<C64>,
    /// The jumps so far (the next one draws `Jump(jumps)`).
    pub jumps: u64,
    /// ln N at the last jump.
    pub log_norm: f64,
}

/// One step of length τ on a model (spec §1–§8).
#[derive(Clone, Debug)]
pub struct Step {
    /// τ (µs).
    pub tau: f64,
}

/// What one step did (skeleton-added).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stepped {
    /// The largest node deviation times the step, added to ∫x dt: (x_pop, x_T)·τ.
    pub deviation: (f64, f64),
    /// Whether the domain stopped it ("unresolved").
    pub unresolved: bool,
    pub work: Work,
}

impl Step {
    /// One step from `state` (spec §1–§8; judgement "一步是否被拒"). Precondition: `brownian` the trajectory's paths;
    /// `stops` the reading times inside the step, at which `read` is called with the state there. Guarantee: second
    /// order; self-reversible in its conservative part; the readings bystanders that change nothing; `Refused` by the
    /// scheme's own conditions alone. Work: the parts' counted work.
    pub(crate) fn attempt(
        &self,
        model: &Model,
        state: &mut State,
        brownian: &mut Brownian,
        seed: u64,
        trajectory: u64,
        stops: &[f64],
        read: &mut dyn FnMut(&State),
    ) -> Result<Stepped, Refused> {
        todo!()
    }
}
