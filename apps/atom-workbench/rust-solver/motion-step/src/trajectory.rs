//! One trajectory (spec `14_step.md` §9–§10). Owner (`20_ownership.md` §1–§2) of "丢失（首次通过）" through
//! `Scene::loss_energy`, and of the judgement "轨迹丢失".
//!
//! - One constant step τ. A step the scheme refuses (`Refused`) is halved; refused down to the time's round-off, the
//!   trajectory ends failed (`Fate::Failed`), counted.
//! - **Readings are bystanders**: a reading time inside a step takes the state as the step's propagation passes it,
//!   the position the step's path's value at that moment (its sample from the `Place(time)` stream). A reading
//!   changes nothing of the trajectory. It reads ρ/tr ρ, (r, κ) and the temperature windows' cumulants
//!   (`motion_stats::Cumulants`, `15_stats.md` §1).
//! - **The loss** is a first passage: at every step's end and after every jump, by `Scene::loss_energy`. Lost, that
//!   moment is the last state.
//! - **Checkpoints and replay** (§10): the trajectory stores its state on a binary lattice of step ends, spaced no more
//!   than a quarter of the shortest temperature window: (r, κ, ψ, the Brownian tree's branch). Any reading time's state
//!   is replayed from the last checkpoint before it, bit-equal to the original; the replay reads and changes nothing.

use crate::brownian::Branch;
use crate::step::State;
use motion_core::{Vec3, Work};
use motion_model::Model;
use motion_stats::{Cumulants, Start};

/// What a trajectory ended as (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub enum Fate {
    /// Held to the run's end.
    Held,
    /// Lost at t (µs): the loss energy passed the escape value.
    Lost { t: f64 },
    /// Unresolved at t (`14_step.md` §8).
    Unresolved { t: f64 },
    /// Failed at t: refused to round-off, or the model gave no number (`18_solve.md` §5).
    Failed { t: f64, reason: String },
}

/// What the readings record (skeleton-added: the `reads` of `Trajectory::run`).
#[derive(Clone, Debug, PartialEq)]
pub struct Reads {
    /// The cumulants' time-power origins (µs) and degree (`15_stats.md` §1).
    pub origins: Vec<f64>,
    pub degree: usize,
}

/// One reading (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// The reading time (µs).
    pub t: f64,
    /// Whether the atom is held there (false once lost).
    pub held: bool,
    /// ρ_s/tr ρ lifted to the 32 shown rows.
    pub rows: Vec<f64>,
    /// Position (µm) and wave number (1/µm), the step's path's value there.
    pub r: Vec3,
    pub kappa: Vec3,
    /// The temperature windows' cumulants to t.
    pub cumulants: Cumulants,
}

/// A stored state on the binary lattice (spec §10).
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    state: State,
    branch: Branch,
    cumulants: Cumulants,
}

/// One trajectory's run (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// The readings at the reading times reached, in time order.
    pub readings: Vec<Reading>,
    /// ∫x dt, (x_pop, x_T) (µs) (`13_node.md` §4).
    pub deviation: (f64, f64),
    pub work: Work,
    pub fate: Fate,
    /// The checkpoints on the binary lattice.
    pub checkpoints: Vec<Checkpoint>,
    /// The constant steps taken.
    pub steps: u64,
}

/// One trajectory: its start, its streams and its Brownian lattice (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Trajectory {
    pub start: Start,
    /// The run's seed (`10_core.md` §6).
    pub seed: u64,
    /// The Brownian lattice width (µs): the scout's first-level companion step (`14_step.md` §7).
    pub lattice: f64,
    /// The run's end (µs).
    pub end: f64,
    /// The checkpoints' spacing (µs), no more than a quarter of the shortest temperature window.
    pub spacing: f64,
}

impl Checkpoint {
    /// The stored time (µs).
    pub fn t(&self) -> f64 {
        todo!()
    }
}

impl Trajectory {
    /// The run to the end at the constant step τ, reading at `stops` (spec §9). Precondition: τ inside the stability
    /// edge; `stops` ascending in (0, end]. Guarantee: bit-for-bit the same for the same inputs, whatever the threads;
    /// the loss a first passage by `Scene::loss_energy`; the fate one of held, lost, unresolved, failed. Work: the
    /// steps' counted work.
    pub fn run(&self, model: &Model, tau: f64, stops: &[f64], reads: &Reads) -> Outcome {
        todo!()
    }

    /// The reading at `to` replayed from `checkpoint` (spec §10). Precondition: the checkpoint is this trajectory's at
    /// the same τ and model, before `to`. Guarantee: bit-equal to the original run's state at `to`; reads only.
    /// Work: the replayed steps'.
    pub fn replay(&self, model: &Model, tau: f64, checkpoint: &Checkpoint, to: f64, reads: &Reads) -> (Reading, Work) {
        todo!()
    }
}
