//! The analysis times (spec `15_stats.md` §5; owner of "分析时刻", `20_ownership.md` §1).
//!
//! - The candidates are the companion level's step ends m·2τ₀, to the run's end.
//! - From the run's two ends the interval is halved: a reading at the interval's midpoint or its two quarter points
//!   (a long interval adds the nested midpoints) that lies off the line through the two ends by more than its own
//!   jackknife interval over this interval's looks, plus the line's round-off, splits it.
//! - The readings are no farther apart than a quarter of the shortest temperature window, a quarter of the fastest
//!   axis's period.
//! - What is read: the run-level loss, the shown rows and each axis's T; with two levels, each level's step error.
//! - A pure function.

use crate::estimate::Estimate;

/// The readings at one candidate time (skeleton-added input type of `analysis_times`).
#[derive(Clone, Debug, PartialEq)]
pub struct AnalysisReading {
    /// The candidate time (µs), a companion step end.
    pub t: f64,
    /// The quantities read there (loss, rows, T per axis, the levels' step errors), in a fixed order shared by
    /// every candidate.
    pub values: Vec<Estimate>,
}

/// The analysis times (µs) from the readings at the candidates and the shortest temperature window (µs) (spec §5).
/// Owner: "分析时刻". Precondition: candidates ascending from the first step end to the run's end. Guarantee: the
/// two ends included; spacing ≤ window/4; a pure function of its inputs. Work: none counted (decided on readings
/// already paid for).
pub fn analysis_times(readings: &[AnalysisReading], window: f64) -> Vec<f64> {
    todo!()
}
