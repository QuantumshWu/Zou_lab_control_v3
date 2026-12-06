//! Hand-made trajectories and outcomes for the unit tests (`03_engineering.md` §3): no upstream run.

use motion_core::Work;
use motion_stats::Start;
use motion_step::{Fate, Outcome, Reading, Trajectory};

/// A trajectory of a number at the origin.
pub(crate) fn trajectory(number: u64, end: f64) -> Trajectory {
    Trajectory { start: Start { trajectory: number, state: 0, r: [0.0; 3], kappa: [0.1, 0.2, 0.3] }, seed: 0, lattice: 1.0, end }
}

/// An outcome of a fate with its readings, work and photons.
pub(crate) fn outcome(fate: Fate, readings: Vec<Reading>, work: f64, jumps: u64, photon_k2: f64) -> Outcome {
    Outcome { readings, deviation: (0.0, 0.0), work: Work(work), fate, steps: 0, refused: 0, jumps, photon_k2, photons: [0; motion_step::LINES], walked: motion_model::Walked::default() }
}

/// A reading at t with the given rows and κ, no windows.
pub(crate) fn reading(t: f64, rows: Vec<f64>, kappa: [f64; 3]) -> Reading {
    Reading { t, rows, r: [0.0; 3], kappa, deviation: (0.0, 0.0), lifted: 0.0, photons: [0; motion_step::LINES], windows: [None, None, None] }
}

/// The tally of runs read at `times` (no t = 0, no distributions).
pub(crate) fn tally(runs: Vec<(Trajectory, Outcome)>, times: &[f64]) -> crate::tally::Tally {
    // The rows as many as the runs' readings carry (the request's diagonal's length; zero at t = 0, unread here).
    let rows = runs.iter().find_map(|r| r.1.readings.first()).map_or(0, |r| r.rows.len());
    let mut t = crate::tally::Tally::new(times.to_vec(), Vec::new(), vec![0.0; rows]);
    t.add(runs);
    t
}
