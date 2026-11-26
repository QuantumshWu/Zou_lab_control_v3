//! Hand-made trajectories and outcomes for the unit tests (`03_engineering.md` §3): no upstream run.

use motion_core::Work;
use motion_stats::Start;
use motion_step::{Fate, Outcome, Reading, Trajectory};

/// A trajectory of a number at the origin.
pub(crate) fn trajectory(number: u64, end: f64) -> Trajectory {
    Trajectory { start: Start { trajectory: number, state: 0, r: [0.0; 3], kappa: [0.1, 0.2, 0.3] }, seed: 0, lattice: 1.0, end, spacing: end }
}

/// An outcome of a fate with its readings, work and photons.
pub(crate) fn outcome(fate: Fate, readings: Vec<Reading>, work: f64, jumps: u64, photon_k2: f64) -> Outcome {
    Outcome { readings, deviation: (0.0, 0.0), work: Work(work), fate, checkpoints: vec![], steps: 0, jumps, photon_k2, walked: motion_model::Walked::default(), fast_account: (0.0, 0.0) }
}

/// A reading at t with the given rows and κ, no windows.
pub(crate) fn reading(t: f64, held: bool, rows: Vec<f64>, kappa: [f64; 3]) -> Reading {
    Reading { t, held, rows, r: [0.0; 3], kappa, deviation: (0.0, 0.0), lifted: 0.0, windows: [None, None, None] }
}
