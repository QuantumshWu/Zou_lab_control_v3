//! A candidate's model error per output time and reading (spec `17_select.md` §2): the shown rows read on the paths
//! (§2.1), the loss by the dual (§2.2), the temperature (§2.3), the push and the mean velocity (§2.4), each with its
//! second-order terms x·|δ| and e_path (§2.5); and the readings the verdict is taken on (§3).

use crate::convert::{self, ModelErrors};
use crate::nominate::decays;
use crate::paths::Accounts;
use motion_atom::Atom;
use motion_core::units::{CONFIDENCE, KT_PER_UK, POPULATION_TARGET, TEMPERATURE_TARGET};
use motion_stats::{jackknife, normal_tail, student_t_quantile, Quantity, Read};

/// What the second-order terms read of G (spec §2.5): x̄_G, G's relative scattering difference to the reference,
/// and per output |A_T,G|/T_ref.
#[derive(Clone, Debug, Default)]
pub(crate) struct OfG {
    pub x: f64,
    pub relative_t: Vec<f64>,
}

/// One look of a candidate: its quantity, output, the reading of its A and its target.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Look {
    pub quantity: Quantity,
    pub output: usize,
    pub read: Read,
    pub target: f64,
}

/// The window of an output time: the one holding it (the windows are offsets from a path's start), else the last
/// before it, else the first.
fn window_of(windows: &[(f64, f64)], t: f64) -> usize {
    windows.iter().position(|w| w.0 <= t && t <= w.1).or_else(|| windows.iter().rposition(|w| w.1 < t)).unwrap_or(0)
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

/// The walks' kinetic temperature (µK) at each output: the held walks' weighted velocity variance, k_BT = m·Var v,
/// the axes' mean (the reference's T for the relative terms; the window's cloud motion is not taken out here).
pub(crate) fn walked_temperature(accounts: &Accounts, times: &[f64]) -> Vec<f64> {
    let Some(paths) = accounts.paths.as_ref() else { return vec![0.0; times.len()] };
    let hm = accounts.hbar_over_mass;
    times
        .iter()
        .map(|&t| {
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
            if w <= 0.0 || hm <= 0.0 {
                return 0.0;
            }
            (0..3).map(|a| (m2[a] / w - (m1[a] / w).powi(2)).max(0.0) / (hm * KT_PER_UK)).sum::<f64>() / 3.0
        })
        .collect()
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
    let (temp, dt, _) = convert::temperature(accounts, m, times);
    let (motion, _) = convert::motion(accounts, m, times);
    let t_ref = walked_temperature(accounts, times);
    let dl_series: Vec<(f64, f64)> = times.iter().copied().zip(dl.iter().copied()).collect();
    let dt_series: Vec<(f64, f64)> = times.iter().copied().zip(dt.iter().copied()).collect();
    let mut out = Vec::with_capacity(times.len());
    let mut looks = Vec::new();
    for (k, &t) in times.iter().enumerate() {
        let wi = window_of(&paths.windows, t);
        let parts = acc.e_fold.get(wi).copied().unwrap_or(0.0)
            + acc.e_nodes.get(wi).copied().unwrap_or(0.0)
            + acc.e_ad.get(wi).copied().unwrap_or(0.0)
            + acc.e_fibre.get(wi).copied().unwrap_or(0.0);
        let rel_t = of_g.relative_t.get(k).copied().unwrap_or(0.0);
        let mut entries = Vec::with_capacity(rows + 8);
        for s in 0..rows {
            let series: Vec<(f64, f64)> = times.iter().map(|&u| (u, mean[window_of(&paths.windows, u)][s])).collect();
            let (_, e_path) = convert::second_order(0.0, 0.0, &series, t, false, of_g.x, rel_t);
            let d = mean[wi][s].abs();
            let a = d + if se[wi][s].is_finite() { q * se[wi][s] } else { 0.0 } + parts;
            entries.push((Quantity::Row(s), a, e_path));
            looks.push(Look { quantity: Quantity::Row(s), output: k, read: Read { x: d + parts, se: se[wi][s], nu }, target: POPULATION_TARGET });
        }
        // The loss (spec §2.2, §2.5): x = |δL|/L.
        let l = walked_loss(accounts, t);
        let x = if l > 0.0 { dl[k].abs() / l } else { 0.0 };
        let (xd, e_path) = convert::second_order(x, dl[k], &dl_series, t, true, of_g.x, rel_t);
        entries.push((Quantity::Loss, loss[k].0 + xd, e_path));
        looks.push(Look { quantity: Quantity::Loss, output: k, read: Read { x: loss[k].0 + xd, se: loss[k].1, nu }, target: POPULATION_TARGET });
        // The total temperature: x = |δT/T|.
        let x = if t_ref[k] > 0.0 { dt[k].abs() / t_ref[k] } else { 0.0 };
        let (xd, e_path) = convert::second_order(x, dt[k], &dt_series, t, true, of_g.x, rel_t);
        entries.push((Quantity::Temperature, temp[k].0 + xd, e_path));
        if t_ref[k] > 0.0 {
            looks.push(Look {
                quantity: Quantity::Temperature,
                output: k,
                read: Read { x: temp[k].0 + xd, se: temp[k].1, nu },
                target: TEMPERATURE_TARGET * t_ref[k],
            });
        }
        // The push and the mean velocity per axis (instantaneous readings).
        for a in 0..3 {
            for (j, quantity) in [(a, Quantity::Push(a)), (a + 3, Quantity::Velocity(a))] {
                let series: Vec<(f64, f64)> = times.iter().zip(&motion).map(|(&u, v)| (u, v[j].0)).collect();
                let (_, e_path) = convert::second_order(0.0, 0.0, &series, t, false, of_g.x, rel_t);
                entries.push((quantity, motion[k][j].0, e_path));
            }
        }
        out.push(ModelErrors { t, entries });
    }
    (out, looks)
}
