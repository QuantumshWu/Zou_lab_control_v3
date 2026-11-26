//! A candidate's model error per output time and reading (spec `17_select.md` §2): the shown rows read on the paths
//! (§2.1), the loss by the dual (§2.2), the temperature (§2.3), the push and the mean velocity (§2.4), each with its
//! second-order terms x·|δ| and e_path (§2.5); and the readings the verdict is taken on (§3).

use crate::convert::{self, ModelErrors};
use crate::nominate::decays;
use crate::paths::{Accounts, Paths};
use super::Floors;
use motion_atom::Atom;
use motion_core::units::{CONFIDENCE, KT_PER_UK, POPULATION_TARGET, TEMPERATURE_TARGET};
use motion_stats::{jackknife, normal_tail, student_t_quantile, Quantity, Read};

/// What the second-order terms read of G (spec §2.5): x̄_G, G's relative scattering difference to the reference,
/// and per output |A_T,G|/T_ref.
#[derive(Clone, Debug, Default)]
pub(crate) struct OfG {
    pub x: f64,
    pub relative_t: Vec<f64>,
    /// The targets' floors (`01_principles.md` §2).
    pub floors: Floors,
    /// The pilot model's trajectories' course the temperature's relaxation reads (`convert::Course`).
    pub course: convert::Course,
}

/// One look of a candidate: its quantity, output, the reading of its A and its target.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Look {
    pub quantity: Quantity,
    pub output: usize,
    pub read: Read,
    pub target: f64,
    /// The part e_nodes holds of the read, and whether its 4h order check was asymptotic (spec §11: h is halved only
    /// where e_nodes decides a verdict and the check is not asymptotic).
    pub nodes: f64,
    pub asymptotic: bool,
}

/// The windows an output time reads (spec 16 §9.1; V3 select.rs l.133–136; the windows are times on the run, their
/// segment in their id): the one holding it; before a segment's first window, that window; past the run's-end
/// segment's start T − L its windows alone; between the start segment's last window and T − L both segments' last
/// windows, the larger read by the caller; else the last before it.
pub(super) fn windows_of(paths: &Paths, t: f64) -> Vec<usize> {
    let late = |wi: usize| paths.window_ids[wi] >> 32 == 1;
    let pick = |of: &dyn Fn(usize) -> bool| -> Option<usize> {
        let ws: Vec<usize> = (0..paths.windows.len()).filter(|&i| of(i)).collect();
        ws.iter().copied().find(|&i| paths.windows[i].0 <= t && t <= paths.windows[i].1).or_else(|| ws.iter().copied().rev().find(|&i| paths.windows[i].1 < t)).or_else(|| ws.first().copied())
    };
    match paths.late {
        Some(from) if t >= from => pick(&late).into_iter().collect(),
        Some(_) => {
            let start = pick(&|i| !late(i));
            let inside = start.is_some_and(|i| t <= paths.windows[i].1);
            let end_last = (0..paths.windows.len()).rev().find(|&i| late(i));
            start.into_iter().chain(end_last.filter(|_| !inside)).collect()
        }
        None => pick(&|_| true).into_iter().collect(),
    }
}

/// The relative scattering difference of model m to the reference, Σ_e Γ_e(n_e^m − n_e^ref)/Σ_e Γ_e n_e^ref over
/// every path window, weighted.
pub(crate) fn relative_scattering(accounts: &Accounts, atom: &Atom, m: usize) -> f64 {
    let gamma = decays(atom);
    let (mut diff, mut base) = (0.0, 0.0);
    for r in accounts.walks.iter().filter(|w| w.model == 0) {
        let Some(c) = accounts.walks.iter().find(|w| w.model == m && w.path == r.path && w.window == r.window) else { continue };
        let wgt = accounts.paths.as_ref().map_or(1.0, |p| p.set.paths[r.path].weight);
        for (e, g) in gamma.iter().enumerate() {
            diff += wgt * g * (c.rows.get(e).copied().unwrap_or(0.0) - r.rows.get(e).copied().unwrap_or(0.0));
            base += wgt * g * r.rows.get(e).copied().unwrap_or(0.0);
        }
    }
    if base > 0.0 {
        (diff / base).abs()
    } else {
        0.0
    }
}

/// The walks' kinetic temperature (µK) at each output: over the readings inside the windows the output reads
/// (`windows_of`, the same windows its rows read), at each reading the held walks' weighted velocity variance,
/// k_BT = m·Var v, the axes' mean, averaged over those readings (the reference's T for the relative terms and T's
/// allowance; the window's cloud motion is not taken out here). Not the one reading at the output: the paths are a few
/// walks (PGC3D: 4, about 9 degrees of freedom a reading), whose instantaneous variance fell to 1.4 µK between 9.4 and
/// 4.6 and made e_path's |A_T|/T_ref 2.43 (AUDIT2_refnode_measured §14.2); the window's mean is the functional every
/// other path reading is booked by.
pub(crate) fn walked_temperature(accounts: &Accounts, times: &[f64]) -> Vec<f64> {
    let Some(paths) = accounts.paths.as_ref() else { return vec![0.0; times.len()] };
    let hm = accounts.hbar_over_mass;
    let at = |t: f64| -> Option<f64> {
        let (mut w, mut m1, mut m2) = (0.0, [0.0; 3], [0.0; 3]);
        for p in &paths.set.paths {
            if p.lost_at.is_some_and(|l| l <= t) {
                continue;
            }
            if let Some(&(_, _, v)) = p.history.iter().take_while(|x| x.0 <= t).last() {
                w += p.weight;
                for a in 0..3 {
                    m1[a] += p.weight * v[a];
                    m2[a] += p.weight * v[a] * v[a];
                }
            }
        }
        (w > 0.0 && hm > 0.0).then(|| (0..3).map(|a| (m2[a] / w - (m1[a] / w).powi(2)).max(0.0) / (hm * KT_PER_UK)).sum::<f64>() / 3.0)
    };
    let readings: Vec<f64> = paths.set.paths.iter().map(|p| &p.history).max_by_key(|h| h.len()).map(|h| h.iter().map(|x| x.0).collect()).unwrap_or_default();
    times
        .iter()
        .map(|&t| {
            let windows = windows_of(paths, t);
            let inner: Vec<f64> = readings.iter().copied().filter(|&u| windows.iter().any(|&wi| paths.windows[wi].0 <= u && u <= paths.windows[wi].1)).filter_map(at).collect();
            if inner.is_empty() {
                at(t).unwrap_or(0.0)
            } else {
                inner.iter().sum::<f64>() / inner.len() as f64
            }
        })
        .collect()
}

/// The walks' mean velocity (µm/µs) at each output: the held walks' weighted mean.
pub(crate) fn walked_velocity(accounts: &Accounts, times: &[f64]) -> Vec<[f64; 3]> {
    let Some(paths) = accounts.paths.as_ref() else { return vec![[0.0; 3]; times.len()] };
    times
        .iter()
        .map(|&t| {
            let (mut w, mut m) = (0.0, [0.0; 3]);
            for p in paths.set.paths.iter().filter(|p| !p.lost_at.is_some_and(|l| l <= t)) {
                if let Some(&(_, _, v)) = p.history.iter().take_while(|x| x.0 <= t).last() {
                    w += p.weight;
                    for a in 0..3 {
                        m[a] += p.weight * v[a];
                    }
                }
            }
            if w > 0.0 {
                [m[0] / w, m[1] / w, m[2] / w]
            } else {
                [0.0; 3]
            }
        })
        .collect()
}

/// The reference's push (µm/µs²): (ħ/m)·F̄ over its path windows, weighted.
pub(crate) fn reference_push(accounts: &Accounts) -> [f64; 3] {
    let (mut w, mut f) = (0.0, [0.0; 3]);
    for r in accounts.walks.iter().filter(|x| x.model == 0) {
        let wgt = accounts.paths.as_ref().map_or(1.0, |p| p.set.paths[r.path].weight);
        w += wgt;
        for a in 0..3 {
            f[a] += wgt * r.force[a];
        }
    }
    let hm = accounts.hbar_over_mass;
    if w > 0.0 {
        [hm * f[0] / w, hm * f[1] / w, hm * f[2] / w]
    } else {
        [0.0; 3]
    }
}

/// √(a² + b²).
fn allowance(relative: f64, floor: f64) -> f64 {
    relative.hypot(floor)
}

/// The walks' loss curve (the strata's weights).
fn walked_loss(accounts: &Accounts, t: f64) -> f64 {
    let Some(paths) = accounts.paths.as_ref() else { return 0.0 };
    let total: f64 = paths.set.paths.iter().map(|p| p.weight).sum();
    let lost: f64 = paths.set.paths.iter().filter(|p| p.lost_at.is_some_and(|l| l <= t)).map(|p| p.weight).sum();
    if total > 0.0 {
        lost / total
    } else {
        0.0
    }
}

/// The candidate m's model errors per output and its looks (spec §2–§3). `of_g` none when m is G itself (its own
/// terms then are read from it). Work: none counted (the conversions' are negligible).
pub(crate) fn errors(accounts: &Accounts, m: usize, times: &[f64], of_g: &OfG) -> (Vec<ModelErrors>, Vec<Look>) {
    let (tail, _) = normal_tail(CONFIDENCE);
    let Some(paths) = accounts.paths.as_ref() else { return (Vec::new(), Vec::new()) };
    let acc = &accounts.models[m];
    let mut groups: Vec<usize> = paths.set.paths.iter().map(|p| p.group).collect();
    groups.sort_unstable();
    groups.dedup();
    let nu = (groups.len().max(2) - 1) as f64;
    let q = student_t_quantile(nu, 0.5 * tail);
    // The rows' signed differences per window: the weighted mean and its group jackknife.
    let rows = accounts.walks.iter().filter(|w| w.model == 0).map(|w| w.rows.len()).max().unwrap_or(0);
    let nw = paths.windows.len();
    let mut mean = vec![vec![0.0; rows]; nw];
    let mut se = vec![vec![f64::INFINITY; rows]; nw];
    for wi in 0..nw {
        let pairs: Vec<(usize, &Vec<f64>, &Vec<f64>)> = accounts
            .walks
            .iter()
            .filter(|w| w.model == 0 && w.window == wi)
            .filter_map(|r| accounts.walks.iter().find(|c| c.model == m && c.path == r.path && c.window == wi).map(|c| (r.path, &r.rows, &c.rows)))
            .collect();
        let avg = |keep: &dyn Fn(usize) -> bool, s: usize| -> f64 {
            let (mut a, mut w) = (0.0, 0.0);
            for &(p, r, c) in pairs.iter().filter(|x| keep(x.0)) {
                let wgt = paths.set.paths[p].weight;
                a += wgt * (c[s] - r[s]);
                w += wgt;
            }
            if w > 0.0 {
                a / w
            } else {
                0.0
            }
        };
        for s in 0..rows {
            mean[wi][s] = avg(&|_| true, s);
            if groups.len() >= 2 {
                let loo: Vec<f64> = groups.iter().map(|&g| avg(&|p| paths.set.paths[p].group != g, s)).collect();
                se[wi][s] = jackknife(&loo);
            }
        }
    }
    let (loss, dl, _) = convert::loss(accounts, m, times);
    let (temp, dt, _) = convert::temperature(accounts, m, times, &of_g.course);
    let (motion, _) = convert::motion(accounts, m, times);
    let t_ref = walked_temperature(accounts, times);
    let v_ref = walked_velocity(accounts, times);
    let push_ref = reference_push(accounts);
    let dl_series: Vec<(f64, f64)> = times.iter().copied().zip(dl.iter().copied()).collect();
    let dt_series: Vec<(f64, f64)> = times.iter().copied().zip(dt.iter().copied()).collect();
    let mut out = Vec::with_capacity(times.len());
    let mut looks = Vec::new();
    let parts_of = |wi: usize| {
        acc.e_fold.get(wi).copied().unwrap_or(0.0) + acc.e_nodes.get(wi).copied().unwrap_or(0.0) + acc.e_ad.get(wi).copied().unwrap_or(0.0) + acc.e_fibre.get(wi).copied().unwrap_or(0.0)
    };
    let a_of = |wi: usize, s: usize| mean[wi][s].abs() + if se[wi][s].is_finite() { q * se[wi][s] } else { 0.0 } + parts_of(wi);
    // Of the windows an output time reads, row s's larger (spec 16 §9.1).
    let read_at = |u: f64, s: usize| -> usize { windows_of(paths, u).into_iter().max_by(|&x, &y| a_of(x, s).total_cmp(&a_of(y, s))).unwrap_or(0) };
    for (k, &t) in times.iter().enumerate() {
        let rel_t = of_g.relative_t.get(k).copied().unwrap_or(0.0);
        let mut entries = Vec::with_capacity(rows + 8);
        for s in 0..rows {
            let wi = read_at(t, s);
            let parts = parts_of(wi);
            let series: Vec<(f64, f64)> = times.iter().map(|&u| (u, mean[read_at(u, s)][s])).collect();
            let (_, e_path) = convert::second_order(0.0, 0.0, &series, t, false, of_g.x, rel_t);
            let d = mean[wi][s].abs();
            let a = a_of(wi, s);
            entries.push((Quantity::Row(s), a, e_path));
            looks.push(Look {
                quantity: Quantity::Row(s),
                output: k,
                read: Read { x: d + parts, se: se[wi][s], nu },
                target: POPULATION_TARGET,
                nodes: acc.e_nodes.get(wi).copied().unwrap_or(0.0),
                asymptotic: acc.nodes_asymptotic.get(wi).copied().unwrap_or(true),
            });
        }
        // The loss (spec §2.2, §2.5): x = |δL|/L.
        let l = walked_loss(accounts, t);
        let x = if l > 0.0 { dl[k].abs() / l } else { 0.0 };
        let (xd, e_path) = convert::second_order(x, dl[k], &dl_series, t, true, of_g.x, rel_t);
        entries.push((Quantity::Loss, loss[k].0 + xd, e_path));
        looks.push(Look {
            quantity: Quantity::Loss,
            output: k,
            read: Read { x: loss[k].0 + xd, se: loss[k].1, nu },
            target: POPULATION_TARGET,
            nodes: 0.0,
            asymptotic: true,
        });
        // The total temperature: x = |δT/T|.
        let x = if t_ref[k] > 0.0 { dt[k].abs() / t_ref[k] } else { 0.0 };
        let (xd, e_path) = convert::second_order(x, dt[k], &dt_series, t, true, of_g.x, rel_t);
        entries.push((Quantity::Temperature, temp[k].0 + xd, e_path));
        // T's allowance √((0.1·T)² + T_sc²) (spec 01 §2).
        let t_target = allowance(TEMPERATURE_TARGET * t_ref[k], of_g.floors.t_sc);
        if t_target > 0.0 {
            looks.push(Look {
                quantity: Quantity::Temperature,
                output: k,
                read: Read { x: temp[k].0 + xd, se: temp[k].1, nu },
                target: t_target,
                nodes: 0.0,
                asymptotic: true,
            });
        }
        // The push and the mean velocity per axis (instantaneous readings), relative 0.1 with the floors v_sc and
        // v_sc/h (spec 01 §2); no push at t = 0.
        let v_sc = (KT_PER_UK * of_g.floors.t_sc * accounts.hbar_over_mass).max(0.0).sqrt();
        let push_floor = if of_g.floors.half_width > 0.0 { v_sc / of_g.floors.half_width } else { 0.0 };
        for a in 0..3 {
            for (j, quantity, value, floor) in [
                (a, Quantity::Push(a), push_ref[a], push_floor),
                (a + 3, Quantity::Velocity(a), v_ref[k][a], v_sc),
            ] {
                let series: Vec<(f64, f64)> = times.iter().zip(&motion).map(|(&u, v)| (u, v[j].0)).collect();
                let (_, e_path) = convert::second_order(0.0, 0.0, &series, t, false, of_g.x, rel_t);
                entries.push((quantity, motion[k][j].0, e_path));
                let target = allowance(TEMPERATURE_TARGET * value.abs(), floor);
                if target > 0.0 && !(matches!(quantity, Quantity::Push(_)) && t == 0.0) {
                    looks.push(Look { quantity, output: k, read: Read { x: motion[k][j].0, se: motion[k][j].1, nu }, target, nodes: 0.0, asymptotic: true });
                }
            }
        }
        out.push(ModelErrors { t, entries });
    }
    (out, looks)
}
