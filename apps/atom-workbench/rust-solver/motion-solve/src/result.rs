//! The result (spec `18_solve.md` §7; owner of "`Solution`、运行记录", `20_ownership.md` §1).
//!
//! - `Solution`'s fields as the contract (`..\contract.md` §2.2).
//! - **The result's notes**: the model's range of validity (`01_principles.md` §1 item 4: the point particle runs
//!   colder in the cooling directions; PLAN §4.2's table copied into the notes' documentation, nothing about it read,
//!   computed or reported at run time) and the run record's items for the user (`20_ownership.md` §3).
//! - **The run record** (`20_ownership.md` §3), each item with its reader, registered in
//!   `crates/zlc-core/src/record_fields.json`: the dipole fit's residual; the drop tier's prefix, Y, D; the split; the
//!   scout's top-ups; the recheck; the tables' shares, (J_r*, J_f*) and refusals; the photon classes' wave-number
//!   spread; the slow set and the clusters; the selection's candidates with their accounts, work and outcome, and
//!   every stage's time. Journal events (written when they happen): a node fell back to the whole sector; the model
//!   choice changed; the failed trajectories' count and start times.

use motion_stats::{Distributions, Ledger};

/// A solve's result at every output time, per lab axis x, y, z (contract §2.2). Everything but the loss describes the
/// atom still held.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The held atom's populations p = P/(1 − L) per output (32 per row), before the simplex projection.
    pub populations: Vec<Vec<f64>>,
    /// Per output the total estimated error of what is shown.
    pub estimated_errors: Vec<f64>,
    /// T per lab axis (µK) and its error, none with fewer than two held atoms; the total T and its error.
    pub temperature_uk: Vec<[f64; 3]>,
    pub temperature_errors_uk: Vec<[Option<f64>; 3]>,
    pub temperature_total_uk: Vec<f64>,
    pub temperature_total_errors_uk: Vec<Option<f64>>,
    /// The mean velocity (m/s), its error and target, per lab axis.
    pub mean_velocity_mps: Vec<[f64; 3]>,
    pub mean_velocity_errors_mps: Vec<[Option<f64>; 3]>,
    pub mean_velocity_targets_mps: Vec<[Option<f64>; 3]>,
    /// The push (µm/µs²), its error and target, none at t = 0.
    pub push: Vec<[Option<f64>; 3]>,
    pub push_errors: Vec<[Option<f64>; 3]>,
    pub push_targets: Vec<[Option<f64>; 3]>,
    /// n̄ per lab axis.
    pub mean_occupation: Vec<[f64; 3]>,
    /// The reported trap's ω/2π (kHz) per lab axis.
    pub trap_frequency_khz: [f64; 3],
    /// The loss probability per output, never decreasing.
    pub loss_probability: Vec<f64>,
    /// Velocities (m/s) and positions (µm) per lab axis on the contract's bins.
    pub velocity: [Distributions; 3],
    pub position: [Distributions; 3],
    /// Per output and axis k_BT ≥ `CLASSICAL`·ħω; reported only.
    pub classical: Vec<[bool; 3]>,
    pub trajectories: u64,
    /// τ (µs).
    pub time_step_us: f64,
    pub method: String,
    /// The worst output's reason (Chinese) where it is beyond the target.
    pub reason: Option<String>,
    /// The outputs the evidence puts beyond the target (`Ledger::beyond`).
    pub beyond: Vec<usize>,
    pub approximations: Ledger,
}

/// The run record (`20_ownership.md` §3), one per run (skeleton-added: its items' types are the owners').
#[derive(Clone, Debug, Default)]
pub struct RunRecord {
    /// The dipole fit's residual (reader: the result's notes).
    pub dipole_residual: f64,
    /// The drop tier: prefix, Y and D (readers: the ledger, the result's notes).
    pub dropped: Option<(Vec<usize>, f64, f64)>,
    /// The split (reader: the result's notes).
    pub split: Option<motion_model::SplitRecord>,
    /// The scout's top-ups (reader: the result's notes).
    pub top_ups: usize,
    /// Whether the recheck ran (reader: the result's notes).
    pub recheck: bool,
    /// The tables (reader: the result's notes).
    pub tables: Option<motion_model::TableRecord>,
    /// The photon classes' wave-number spreads (rad/µm) (reader: the result's notes).
    pub class_spreads: Vec<f64>,
    /// Every stage's time (ms) (reader: the result's notes).
    pub stage_times_ms: Vec<(String, f64)>,
}
