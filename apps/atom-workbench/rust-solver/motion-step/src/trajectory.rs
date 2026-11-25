//! One trajectory (spec `14_step.md` §9–§10). Owner (`20_ownership.md` §1–§2) of "丢失（首次通过）" through
//! `Scene::loss_energy`, and of the judgement "轨迹丢失".
//!
//! - One constant step τ. A step the scheme refuses (`Refused`) is halved; refused down to the time's round-off, the
//!   trajectory ends failed (`Fate::Failed`), counted.
//! - **Readings are bystanders**: a reading time inside a step takes the state as the step's propagation passes it,
//!   the position the step's path's value at that moment (its sample from the `Place(time)` stream). A reading
//!   changes nothing of the trajectory. It reads ρ/tr ρ, (r, κ) and its windows' values (`motion_stats::AxisWindow`,
//!   `15_stats.md` §1, §2.1): the trajectory sums each window of the window table (`Reads`) over its own span alone.
//! - **The loss** is a first passage: at every step's end and after every jump, by `Scene::loss_energy`. Lost, that
//!   moment is the last state.
//! - **Checkpoints and replay** (§10): the trajectory stores its state on a binary lattice of step ends, spaced no more
//!   than a quarter of the shortest temperature window: (r, κ, ψ, the Brownian tree's branch, the open windows' partial
//!   sums). Any reading time's state is replayed from the last checkpoint before it, bit-equal to the original; the
//!   replay reads and changes nothing.

use crate::brownian::Branch;
use crate::step::State;
use motion_core::{Vec3, Work};
use motion_model::Model;
use motion_stats::{AxisWindow, Start};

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

/// One window of the window table: a temperature or push window on one lab axis, belonging to the reading at `at`
/// (`15_stats.md` §2.1). The trajectory sums over [lower, upper] alone the integrals of 1, κ_axis and κ_axis² and of
/// κ_axis·(t − origin)^j, j = 0..=degree.
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    /// The reading time (µs) whose `Reading::windows` carries this window.
    pub at: f64,
    /// The lab axis (0, 1, 2 for x, y, z).
    pub axis: usize,
    /// The window's ends (µs), lower already cut at t = 0; lower < upper.
    pub lower: f64,
    pub upper: f64,
    /// The time powers' origin (µs).
    pub origin: f64,
    /// The Legendre degree p (`motion_stats::shape_degree(ω·h)`).
    pub degree: usize,
}

/// The window table the readings fill (the `reads` of `Trajectory::run`): every window of every reading time, at most
/// one per (reading time, axis).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Reads {
    pub windows: Vec<Window>,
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
    /// Per lab axis the values of this reading's window (`Reads`), summed over the window's own span; none where the
    /// table gives this reading no window on the axis, or the trajectory ended (lost, unresolved, failed) before the
    /// window's upper end. Filled when the trajectory passes the upper end, so a window may reach past `t`.
    pub windows: [Option<AxisWindow>; 3],
}

/// A stored state on the binary lattice (spec §10).
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    state: State,
    branch: Branch,
    /// The windows open at the checkpoint: their index in `Reads::windows` and their partial sums.
    open: Vec<(usize, AxisWindow)>,
    /// The jumps and the emitted photons' Σk² so far.
    photons: (u64, f64),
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
    /// The jumps made (the photons emitted).
    pub jumps: u64,
    /// Σ k_c² over the emitted photons (rad²/µm²): with `jumps`, the mean k² of T_sc's recoil temperature
    /// (`01_principles.md` §2).
    pub photon_k2: f64,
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
    /// edge; `stops` ascending in (0, end], holding every window's `at`. Guarantee: bit-for-bit the same for the same
    /// inputs, whatever the threads; the loss a first passage by `Scene::loss_energy`; the fate one of held, lost,
    /// unresolved, failed; each window summed over its own span. Work: the steps' counted work.
    pub fn run(&self, model: &Model, tau: f64, stops: &[f64], reads: &Reads) -> Outcome {
        todo!()
    }

    /// The reading at `to` replayed from `checkpoint` (spec §10). Precondition: the checkpoint is this trajectory's at
    /// the same τ, model and window table, before `to`. Guarantee: bit-equal to the original run's reading at `to`,
    /// its windows those that close by `to`; reads only. Work: the replayed steps'.
    pub fn replay(&self, model: &Model, tau: f64, checkpoint: &Checkpoint, to: f64, reads: &Reads) -> (Reading, Work) {
        todo!()
    }
}
