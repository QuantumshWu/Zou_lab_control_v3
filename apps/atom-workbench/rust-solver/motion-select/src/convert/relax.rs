//! The temperature's and the motion's conversions (spec `17_select.md` §2.3–§2.4) 【R1 §2.2, §5】.
//!
//! - **Temperature**: dδT_a/dt = δP_a − α̃_a·δT_a with the tangent α̃_a = −∂(H_a + W_a)/∂T_a, read as the weighted
//!   least-squares slope of the reference's P_a = H_a + W_a on the samples' energy (taken to a temperature by the
//!   three axes' share, T = E/3k_B: the slope's unit alone, its offset is not read); δP_a(s) the bins' δP at the
//!   walks' energy at s, the held walks' weighted mean; δT_a(t) = ∫₀ᵗ e^{−α̃_a(t−s)}·δP_a(s) ds by the walks' reading
//!   lattice; the landings' errors on H_a converted alike and added. Only the total T, the axes' mean, has a target.
//! - **Push and mean velocity**: the force differences regressed on the reference force through the origin, δF_a =
//!   β_a·F_a, the push's difference (ħ/m)·|β_a·F̄_a| (a force scaled by 1 + β_a scales the push by it: time scaling);
//!   integrated to the velocity's over min(t, 1/ω_a), ω_a = π/(the longest stretch between the walks' velocity sign
//!   changes on the axis).

use super::dual::Walk;
use super::pool::{at, Bin, Sample};
use motion_core::units::KT_PER_UK;

/// α̃_a per axis: minus the weighted least-squares slope of P_a on T = E/(3k_B). Zero where the energies do not
/// spread.
pub(crate) fn tangents(samples: &[Sample]) -> [f64; 3] {
    let w: f64 = samples.iter().map(|s| s.weight).sum();
    if w <= 0.0 {
        return [0.0; 3];
    }
    let t = |s: &Sample| s.energy / (3.0 * KT_PER_UK);
    let tm = samples.iter().map(|s| s.weight * t(s)).sum::<f64>() / w;
    let var: f64 = samples.iter().map(|s| s.weight * (t(s) - tm).powi(2)).sum();
    [0, 1, 2].map(|a| {
        if var <= 0.0 {
            return 0.0;
        }
        let pm = samples.iter().map(|s| s.weight * s.power[a]).sum::<f64>() / w;
        let cov: f64 = samples.iter().map(|s| s.weight * (t(s) - tm) * (s.power[a] - pm)).sum();
        -cov / var
    })
}

/// A bin quantity along time: at each reading s of the walks, the held walks' weighted mean at their energy.
fn along(bins: &[Bin], walks: &[Walk<'_>], f: &dyn Fn(&Bin) -> f64) -> Vec<(f64, f64, f64)> {
    // The lattice: the first walk's reading times (every walk read at the same times; held walks only).
    let Some(grid) = walks.iter().map(|w| w.history).max_by_key(|h| h.len()) else { return Vec::new() };
    let mut out = Vec::with_capacity(grid.len());
    for (k, &(s, _, _)) in grid.iter().enumerate() {
        let next = grid.get(k + 1).map_or(s, |x| x.0);
        let (mut sum, mut wsum) = (0.0, 0.0);
        for w in walks {
            if w.lost_at.is_some_and(|l| l <= s) {
                continue;
            }
            if let Some(&(_, e, _)) = w.history.iter().take_while(|x| x.0 <= s).last() {
                sum += w.weight * at(bins, e, f);
                wsum += w.weight;
            }
        }
        out.push((s, next - s, if wsum > 0.0 { sum / wsum } else { 0.0 }));
    }
    out
}

/// ∫₀ᵗ e^{−α(t−s)}·g(s) ds on the lattice (s, ds, g).
fn relax(series: &[(f64, f64, f64)], alpha: f64, t: f64) -> f64 {
    series.iter().filter(|x| x.0 < t).map(|&(s, ds, g)| (-alpha * (t - s)).exp() * g * ds.min(t - s)).sum()
}

/// Per output the total temperature's first-order δT and the landings' heating errors converted alike (µK).
pub(crate) fn temperature(bins: &[Bin], samples: &[Sample], walks: &[Walk<'_>], times: &[f64]) -> Vec<(f64, f64)> {
    let alpha = tangents(samples);
    let dp: Vec<Vec<(f64, f64, f64)>> = (0..3).map(|a| along(bins, walks, &|b| b.d_power[a])).collect();
    let bound: Vec<Vec<(f64, f64, f64)>> = (0..3).map(|a| along(bins, walks, &|b| b.bound[a])).collect();
    times
        .iter()
        .map(|&t| {
            let dt: f64 = (0..3).map(|a| relax(&dp[a], alpha[a], t)).sum::<f64>() / 3.0;
            let bt: f64 = (0..3).map(|a| relax(&bound[a], alpha[a], t).abs()).sum::<f64>() / 3.0;
            (dt, bt)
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

#[cfg(test)]
mod tests;
