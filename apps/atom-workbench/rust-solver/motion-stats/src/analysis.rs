//! The analysis times (spec `15_stats.md` §5; owner of "分析时刻", `20_ownership.md` §1).
//!
//! - The candidates are the companion level's step ends m·2τ₀, to the run's end.
//! - From the run's two ends the interval is halved: a reading at the interval's midpoint or its two quarter points
//!   (a long interval adds the nested midpoints) that lies off the line through the two ends by more than its own
//!   jackknife interval over this interval's looks, plus the line's round-off, splits it.
//! - The readings are no farther apart than a quarter of the shortest temperature window, a quarter of the fastest
//!   axis's period.
//! - What is read: the run-level loss, the shown rows and each axis's T; with two levels, each level's step error.
//! - A pure function. The deviation is judged against the reading's own jackknife interval (its `Estimate`), the ends'
//!   own spread not added.

use crate::estimate::{normal_tail, Estimate};
use motion_core::units::{rounding, CONFIDENCE};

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
/// Owner: "分析时刻".
///
/// The rule: the intervals start as the run's two ends (the first candidate and the last). An interval [a, b] with
/// candidates inside is read at its nested middles -- the middle and the two quarters, and for an interval longer
/// than the window the middles of its halves' halves on, as deep as leaves its reads no farther apart than a quarter
/// of the window --; a read y(t) whose deviation from the line through the ends,
/// d = y(t) − [y(a)(b − t) + y(b)(t − a)]/(b − a), exceeds its own jackknife interval at the confidence z among the
/// interval's looks (its reads times the quantities, Šidák; `Estimate::interval`) plus the line's round-off
/// γ₅(|y(t)| + |y(a)| + |y(b)|) splits the interval at its middle, each half judged alike. A read with no SE splits
/// nothing (its noise is unknown). The analysis times are the ends of the intervals that stand. The nested middles
/// make each half's reads its parent's own, so a feature found stays found.
///
/// Precondition: candidates ascending from the first step end to the run's end, each with the same quantities;
/// `window` > 0 (∞: the middle and the quarters alone). Guarantee: the two ends included, ascending; every interval
/// that stands is read at points no farther apart than window/4 and holds its reads on its line within their noise;
/// a pure function of its inputs. Work: none counted (decided on readings already paid for).
pub fn analysis_times(readings: &[AnalysisReading], window: f64) -> Vec<f64> {
    if readings.is_empty() {
        return vec![];
    }
    let last = readings.len() - 1;
    let tail = normal_tail(CONFIDENCE).0;
    let mut ends = vec![0, last];
    let mut open = if last > 0 { vec![(0, last)] } else { vec![] };
    while let Some((a, b)) = open.pop() {
        let middle = (a + b) / 2;
        let (ta, tb) = (readings[a].t, readings[b].t);
        // The depth that leaves a quarter of the window at most between the reads: 2 (middle and quarters) for an
        // interval no longer than the window. The logarithm is a number or −∞ (an unbounded window), never NaN.
        let depth = 2 + ((tb - ta) / window).log2().ceil().max(0.0) as u32;
        let mut points = vec![];
        middles(a, b, depth, &mut points);
        points.dedup();
        points.retain(|&k| a < k && k < b);
        if points.is_empty() {
            continue;
        }
        let (start, end) = (&readings[a].values, &readings[b].values);
        let looks = points.len() * start.len();
        let beyond = points.iter().any(|&k| {
            let s = (readings[k].t - ta) / (tb - ta);
            readings[k].values.iter().zip(start.iter().zip(end)).any(|(y, (ya, yb))| {
                let off = y.value - ((1.0 - s) * ya.value + s * yb.value);
                y.interval(tail, looks).is_some_and(|noise| {
                    off.abs() > noise + rounding(5) * (y.value.abs() + ya.value.abs() + yb.value.abs())
                })
            })
        });
        if beyond {
            ends.push(middle);
            open.extend([(a, middle), (middle, b)]);
        }
    }
    ends.sort_unstable();
    ends.dedup();
    ends.into_iter().map(|k| readings[k].t).collect()
}

/// The nested middles of the candidates' indices a < b to `depth`: the middle and, below it, its halves' own, in
/// order.
fn middles(a: usize, b: usize, depth: u32, out: &mut Vec<usize>) {
    if depth == 0 || b <= a + 1 {
        return;
    }
    let m = (a + b) / 2;
    middles(a, m, depth - 1, out);
    out.push(m);
    middles(m, b, depth - 1, out);
}

#[cfg(test)]
mod tests;
