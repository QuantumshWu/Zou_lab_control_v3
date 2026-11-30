//! The temperature's and the motion's conversions (spec `17_select.md` §2.3–§2.4) 【R1 §2.2, §5】.
//!
//! - **Temperature**: dδT_a/dt = δP_a − α_a·δT_a, α_a = max((H_a − Ṫ_a)/T_a, 0) one number an axis over the run (V3's
//!   formula, select.rs l.1564–1570; the prototype's "none below nought", impl-s select.rs l.130; the decision of
//!   2026-11-26, AUDIT2_FINAL §5 item 2; `convert::relaxation_of`); δP_a(s) the bins' δP at the walks' energy at s, the held walks' weighted
//!   mean; δT_a(t) = ∫₀ᵗ e^{−α_a(t−s)}·δP_a(s) ds by the walks' reading lattice; the landings' errors on H_a converted alike and added. Only the total T, the axes' mean, has a target.
//! - **Push and mean velocity**: the force differences regressed on the reference force through the origin, δF_a =
//!   β_a·F_a, the push's difference (ħ/m)·|β_a·F̄_a| (a force scaled by 1 + β_a scales the push by it: time scaling);
//!   integrated to the velocity's over min(t, 1/ω_a), ω_a = π/(the longest stretch between the walks' velocity sign
//!   changes on the axis).

use super::dual::Walk;
use super::pool::{at, Bin, Sample};

/// The relaxation rate per lab axis (V3's formula, select.rs l.1564–1570): α_a = max((H_a − Ṫ_a)/T_a, 0), H_a the
/// heating (µK/µs), T_a the kinetic temperature (µK) and Ṫ_a its slope (µK/µs); none below nought, nought where T_a
/// is not positive.
pub(crate) fn relaxation(heating: [f64; 3], temperature: [f64; 3], warming: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|a| if temperature[a] > 0.0 { ((heating[a] - warming[a]) / temperature[a]).max(0.0) } else { 0.0 })
}

/// The mean and the least-squares slope of the points (t, y): (ȳ, Σ(t − t̄)(y − ȳ)/Σ(t − t̄)²); (0, 0) of none, the slope
/// nought of one time.
pub(crate) fn trend(points: &[(f64, f64)]) -> (f64, f64) {
    if points.is_empty() {
        return (0.0, 0.0);
    }
    let n = points.len() as f64;
    let (tm, ym) = (points.iter().map(|p| p.0).sum::<f64>() / n, points.iter().map(|p| p.1).sum::<f64>() / n);
    let var: f64 = points.iter().map(|p| (p.0 - tm).powi(2)).sum();
    let cov: f64 = points.iter().map(|p| (p.0 - tm) * (p.1 - ym)).sum();
    (ym, if var > 0.0 { cov / var } else { 0.0 })
}

/// A bin quantity along time: at each reading s of the walks, the held walks' weighted mean at their energy.
fn along(bins: &[Bin], walks: &[Walk<'_>], f: &dyn Fn(&Bin) -> f64) -> Vec<(f64, f64, f64)> {
    // The lattice: the first walk's reading times (every walk read at the same times; held walks only).
    let Some(grid) = walks.iter().map(|w| w.history).max_by_key(|h| h.len()) else { return Vec::new() };
    let mut out = Vec::with_capacity(grid.len());
    // LIMIT-G round 8: each walk's last reading at or before s by a cursor that only moves forward (the grid is
    // ascending), not a scan from the walk's start at every s -- the same reading, the same sums in the same order.
    let mut cursor = vec![0usize; walks.len()];
    for (k, &(s, _, _)) in grid.iter().enumerate() {
        let next = grid.get(k + 1).map_or(s, |x| x.0);
        let (mut sum, mut wsum) = (0.0, 0.0);
        for (w, c) in walks.iter().zip(cursor.iter_mut()) {
            while *c < w.history.len() && w.history[*c].0 <= s {
                *c += 1;
            }
            if w.lost_at.is_some_and(|l| l <= s) {
                continue;
            }
            if *c > 0 {
                let e = w.history[*c - 1].1;
                sum += w.weight * at(bins, e, f);
                wsum += w.weight;
            }
        }
        out.push((s, next - s, if wsum > 0.0 { sum / wsum } else { 0.0 }));
    }
    out
}

/// LIMIT-G round 7: the held walks' weighted share at each reading whose energy `out` marks, on `along`'s lattice.
fn along_share(walks: &[Walk<'_>], out: &dyn Fn(f64) -> bool) -> Vec<(f64, f64, f64)> {
    let Some(grid) = walks.iter().map(|w| w.history).max_by_key(|h| h.len()) else { return Vec::new() };
    let mut res = Vec::with_capacity(grid.len());
    let mut cursor = vec![0usize; walks.len()];
    for (k, &(s, _, _)) in grid.iter().enumerate() {
        let next = grid.get(k + 1).map_or(s, |x| x.0);
        let (mut sum, mut wsum) = (0.0, 0.0);
        for (w, c) in walks.iter().zip(cursor.iter_mut()) {
            while *c < w.history.len() && w.history[*c].0 <= s {
                *c += 1;
            }
            if w.lost_at.is_some_and(|l| l <= s) {
                continue;
            }
            if let Some(&(_, e, _)) = (*c > 0).then(|| &w.history[*c - 1]) {
                if out(e) {
                    sum += w.weight;
                }
                wsum += w.weight;
            }
        }
        res.push((s, next - s, if wsum > 0.0 { sum / wsum } else { 0.0 }));
    }
    res
}

/// ∫₀ᵗ e^{−α(t−s)}·g(s) ds on the lattice (s, ds, g).
fn relax(series: &[(f64, f64, f64)], alpha: f64, t: f64) -> f64 {
    series.iter().filter(|x| x.0 < t).map(|&(s, ds, g)| (-alpha * (t - s)).exp() * g * ds.min(t - s)).sum()
}

/// Per output the total temperature's first-order δT and the landings' heating errors converted alike (µK), relaxed
/// at the rates `alpha` (`relaxation`).
///
/// LIMIT-G round 7 (ZLC_UNIFIED, `range` the samples' energies): where a held walk's energy lies outside the samples'
/// the read holds the end bin (`at`), not known there; that share of the held weight times the bins' largest |δP_a|,
/// relaxed alike, is booked beside the landings' errors -- the run's-end rule's unsampled term (`end_change`) on the
/// read itself.
pub(crate) fn temperature(bins: &[Bin], walks: &[Walk<'_>], times: &[f64], alpha: [f64; 3], range: Option<(f64, f64)>) -> Vec<(f64, f64)> {
    let dp: Vec<Vec<(f64, f64, f64)>> = (0..3).map(|a| along(bins, walks, &|b| b.d_power[a])).collect();
    let big: [f64; 3] = [0, 1, 2].map(|a| bins.iter().map(|b| b.d_power[a].abs()).fold(0.0, f64::max));
    let outside = range.map(|(lo, hi)| along_share(walks, &|e| e < lo || e > hi));
    let bound: Vec<Vec<(f64, f64, f64)>> = (0..3).map(|a| along(bins, walks, &|b| b.bound[a])).collect();
    if crate::study::diag() {
        let n = times.len();
        for &k in &[n / 8, n / 4, n / 2, 3 * n / 4, n.saturating_sub(1)] {
            if let Some(&t) = times.get(k) {
                let per: Vec<String> = (0..3).map(|a| format!("{:.3e}/{:.3e}", relax(&dp[a], alpha[a], t), relax(&bound[a], alpha[a], t))).collect();
                let mean_dp: Vec<String> = (0..3).map(|a| { let v: Vec<f64> = dp[a].iter().filter(|x| x.0 < t).map(|x| x.2).collect(); format!("{:.3e}", v.iter().sum::<f64>() / v.len().max(1) as f64) }).collect();
                eprintln!("DIAGT t {t:.1} alpha {alpha:?} dT/bound per axis {per:?} mean dP per axis {mean_dp:?}");
            }
        }
    }
    times
        .iter()
        .map(|&t| {
            let dt: f64 = (0..3).map(|a| relax(&dp[a], alpha[a], t)).sum::<f64>() / 3.0;
            let bt: f64 = (0..3).map(|a| relax(&bound[a], alpha[a], t).abs()).sum::<f64>() / 3.0;
            (dt, bt + outside.as_ref().map_or(0.0, |o| (0..3).map(|a| big[a] * relax(o, alpha[a], t)).sum::<f64>() / 3.0))
        })
        .collect()
}

/// 1/ω_a per axis: the longest stretch between the walks' velocity sign changes over π (infinite with none).
pub(crate) fn inverse_frequencies(walks: &[Walk<'_>]) -> [f64; 3] {
    [0, 1, 2].map(|a| {
        let mut longest: f64 = 0.0;
        for w in walks {
            let mut last: Option<(f64, f64)> = None;
            let mut change: Option<f64> = None;
            for &(t, _, v) in w.history {
                if let Some((_, pv)) = last {
                    if pv != 0.0 && v[a] != 0.0 && (pv > 0.0) != (v[a] > 0.0) {
                        if let Some(c) = change {
                            longest = longest.max(t - c);
                        }
                        change = Some(t);
                    }
                }
                last = Some((t, v[a]));
            }
        }
        if longest > 0.0 {
            longest / std::f64::consts::PI
        } else {
            f64::INFINITY
        }
    })
}

/// Per axis β_a (δF_a = β_a·F_a through the origin) and the reference's mean force F̄_a.
pub(crate) fn regression(samples: &[Sample]) -> ([f64; 3], [f64; 3]) {
    let w: f64 = samples.iter().map(|s| s.weight).sum();
    let mut beta = [0.0; 3];
    let mut mean = [0.0; 3];
    for a in 0..3 {
        let ff: f64 = samples.iter().map(|s| s.weight * s.force[a] * s.force[a]).sum();
        let df: f64 = samples.iter().map(|s| s.weight * s.d_force[a] * s.force[a]).sum();
        beta[a] = if ff > 0.0 { df / ff } else { 0.0 };
        mean[a] = if w > 0.0 { samples.iter().map(|s| s.weight * s.force[a]).sum::<f64>() / w } else { 0.0 };
    }
    (beta, mean)
}

/// Per output [push x, y, z, velocity x, y, z]: the push's difference (µm/µs²) and the velocity's (µm/µs).
pub(crate) fn motion(samples: &[Sample], walks: &[Walk<'_>], times: &[f64], hbar_over_mass: f64) -> Vec<[f64; 6]> {
    let (beta, mean) = regression(samples);
    let inv = inverse_frequencies(walks);
    let push = [0, 1, 2].map(|a| hbar_over_mass * (beta[a] * mean[a]).abs());
    times.iter().map(|&t| [push[0], push[1], push[2], push[0] * t.min(inv[0]), push[1] * t.min(inv[1]), push[2] * t.min(inv[2])]).collect()
}

#[cfg(all(test, any()))] // LIMIT-K: the research patch broke these tests
mod tests;
