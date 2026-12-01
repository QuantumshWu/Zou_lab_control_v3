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
    /// LIMIT-M7 (ZLC_M7MAPS): the part e_fold holds of the read (rows; nought elsewhere).
    pub fold: f64,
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
            if let Some(&(_, _, v)) = p.history[..p.history.partition_point(|x| x.0 <= t)].last() {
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
                if let Some(&(_, _, v)) = p.history[..p.history.partition_point(|x| x.0 <= t)].last() {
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
    // LIMIT-Y6 (ZLC_Y6=loss): each walk once (its run's-end path is the same walk).
    let one = |p: &&crate::paths::Path| !(crate::study::y6("loss") && p.late);
    let total: f64 = paths.set.paths.iter().filter(one).map(|p| p.weight).sum();
    let lost: f64 = paths.set.paths.iter().filter(one).filter(|p| p.lost_at.is_some_and(|l| l <= t)).map(|p| p.weight).sum();
    if total > 0.0 {
        lost / total
    } else {
        0.0
    }
}

/// The candidate m's model errors per output and its looks (spec §2–§3). `of_g` none when m is G itself (its own
/// terms then are read from it). Work: none counted (the conversions' are negligible).
pub(crate) fn errors(accounts: &Accounts, m: usize, times: &[f64], of_g: &OfG) -> (Vec<ModelErrors>, Vec<Look>) {
    let _gk = motion_core::kt::enter(motion_core::kt::ERRORS);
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
    // LIMIT-Y5 (ZLC_Y5=empty): the windows no walk reads.
    let mut unread = vec![false; nw];
    for wi in 0..nw {
        let pairs: Vec<(usize, &Vec<f64>, &Vec<f64>)> = accounts
            .walks
            .iter()
            .filter(|w| w.model == 0 && w.window == wi)
            .filter_map(|r| accounts.walks.iter().find(|c| c.model == m && c.path == r.path && c.window == wi).map(|c| (r.path, &r.rows, &c.rows)))
            .collect();
        unread[wi] = pairs.is_empty();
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
    if crate::study::diag() {
        for wi in 0..nw {
            let (j, top) = (0..rows).map(|r| (r, mean[wi][r].abs())).fold((0, 0.0), |b, x| if x.1 > b.1 { x } else { b });
            eprintln!("DIAGWIN model {m} window {wi} id {:#x} [{:.2}, {:.2}] row {j}: |mean| {:.4e} q*se {:.4e} (q {:.2}) e_fold {:.2e} e_nodes {:.2e} e_ad {:.2e} e_fibre {:.2e}", paths.window_ids[wi], paths.windows[wi].0, paths.windows[wi].1, top, q * se[wi][j], q, acc.e_fold.get(wi).copied().unwrap_or(0.0), acc.e_nodes.get(wi).copied().unwrap_or(0.0), acc.e_ad.get(wi).copied().unwrap_or(0.0), acc.e_fibre.get(wi).copied().unwrap_or(0.0));
        }
    }
    // LIMIT-Y5 (ZLC_Y5=empty): an unread window takes its segment's neighbouring read windows; the change across the
    // gap booked whole (`gap`, into the rows' read beside the other bookings).
    let mut gap = vec![vec![0.0; rows]; nw];
    if crate::study::y5("empty") && unread.iter().any(|&u| u) {
        let seg = |wi: usize| paths.window_ids[wi] >> 32;
        let read_ws: Vec<usize> = (0..nw).filter(|&i| !unread[i]).collect();
        let mut filled = 0;
        for wi in (0..nw).filter(|&i| unread[i]) {
            let prev = read_ws.iter().copied().filter(|&i| seg(i) == seg(wi) && paths.windows[i].1 <= paths.windows[wi].0).max_by(|&a, &b| paths.windows[a].0.total_cmp(&paths.windows[b].0));
            let next = read_ws.iter().copied().filter(|&i| seg(i) == seg(wi) && paths.windows[i].0 >= paths.windows[wi].1).min_by(|&a, &b| paths.windows[a].0.total_cmp(&paths.windows[b].0));
            for s in 0..rows {
                let ends: Vec<usize> = prev.into_iter().chain(next).collect();
                let Some(&pick) = ends.iter().max_by(|&&a, &&b| (mean[a][s].abs() + q * se[a][s]).total_cmp(&(mean[b][s].abs() + q * se[b][s]))) else { continue };
                mean[wi][s] = mean[pick][s];
                se[wi][s] = se[pick][s];
                gap[wi][s] = match (prev, next) {
                    (Some(a), Some(b)) => (mean[b][s] - mean[a][s]).abs(),
                    _ => mean[pick][s].abs(),
                };
            }
            filled += 1;
        }
        eprintln!("Y5 empty windows: {filled} of {nw} unread, filled from their neighbours (model {m})");
    }
    crate::study::yt("errors rows");
    // LIMIT-Y3 research (ZLC_Y3LOSSN): the loss look's node error (`convert::loss_nodes`), booked as the rows' is.
    // LIMIT-Y4 research: the loss conversion's resolution done twice (ZLC_Y4=bins), the push's and the velocity's node
    // error (ZLC_Y4=motion), X1's rows estimate on a frozen walk (ZLC_Y4=xad), the rows' run's-end change where the
    // run's end is not walked (ZLC_Y4=late) -- each booked into its look's read.
    let want_ln = std::env::var("ZLC_Y3LOSSN").is_ok();
    let want_lb = crate::study::y4("bins");
    let want_mn = crate::study::y4("motion") && !accounts.nodes2.is_empty();
    // LIMIT-K round 8 (ZLC_K8JACK): the conversions are independent -- side by side (research/merge: the flow line's
    // extra conversions in the same join).
    let (((loss, dl, _), loss_nodes, loss_bins), ((temp, dt, _), (motion, _), motion_nodes)) = if convert::k8_jack() {
        rayon::join(
            || {
                let (a, (b, c)) = rayon::join(|| convert::loss(accounts, m, times), || rayon::join(|| if want_ln { convert::loss_nodes(accounts, m, times) } else { Vec::new() }, || if want_lb { convert::loss_bins(accounts, m, times) } else { Vec::new() }));
                (a, b, c)
            },
            || {
                let (a, (b, c)) = rayon::join(|| convert::temperature(accounts, m, times), || rayon::join(|| convert::motion(accounts, m, times), || if want_mn { convert::motion_nodes(accounts, m, times) } else { Vec::new() }));
                (a, b, c)
            },
        )
    } else {
        let l = convert::loss(accounts, m, times);
        let ln = if want_ln { convert::loss_nodes(accounts, m, times) } else { Vec::new() };
        crate::study::yt("errors loss");
        let lb = if want_lb { convert::loss_bins(accounts, m, times) } else { Vec::new() };
        let mn = if want_mn { convert::motion_nodes(accounts, m, times) } else { Vec::new() };
        let t = convert::temperature(accounts, m, times);
        crate::study::yt("errors temperature");
        let mo = convert::motion(accounts, m, times);
        ((l, ln, lb), (t, mo, mn))
    };
    let xad_rows = if crate::study::y4("xad") && crate::study::noorders() { *crate::study::PROBE_XAD_ROWS.lock().unwrap() } else { 0.0 };
    let late_rows: Option<(f64, Vec<f64>)> = if crate::study::y4("late") && paths.late.is_none() { crate::study::LATE_ROWS.lock().unwrap().clone() } else { None };
    let row_extra = |t: f64, s: usize| -> f64 { xad_rows + late_rows.as_ref().filter(|l| t >= l.0).and_then(|l| l.1.get(s).copied()).unwrap_or(0.0) };
    let gap = &gap;
    crate::study::yt("errors motion");
    let t_ref = walked_temperature(accounts, times);
    crate::study::yt("errors walked T");
    let v_ref = walked_velocity(accounts, times);
    let push_ref = reference_push(accounts);
    let dl_series: Vec<(f64, f64)> = times.iter().copied().zip(dl.iter().copied()).collect();
    let dt_series: Vec<(f64, f64)> = times.iter().copied().zip(dt.iter().copied()).collect();
    let mut out = Vec::with_capacity(times.len());
    let mut looks = Vec::new();
    let mut extras: Vec<(Quantity, usize, f64)> = Vec::new();
    let parts_of = |wi: usize| {
        acc.e_fold.get(wi).copied().unwrap_or(0.0) + acc.e_nodes.get(wi).copied().unwrap_or(0.0) + acc.e_ad.get(wi).copied().unwrap_or(0.0) + acc.e_fibre.get(wi).copied().unwrap_or(0.0)
    };
    let a_of = |wi: usize, s: usize| mean[wi][s].abs() + if se[wi][s].is_finite() { q * se[wi][s] } else { 0.0 } + parts_of(wi);
    // Of the windows an output time reads, row s's larger (spec 16 §9.1).
    let read_at = |u: f64, s: usize| -> usize { windows_of(paths, u).into_iter().max_by(|&x, &y| a_of(x, s).total_cmp(&a_of(y, s))).unwrap_or(0) };
    // LIMIT-Y (ZLC_YERR): the series over the outputs do not depend on the output read; made once.
    let yerr = std::env::var("ZLC_YERR").is_ok();
    let row_series: Vec<Vec<(f64, f64)>> = if yerr { (0..rows).map(|s| times.iter().map(|&u| (u, mean[read_at(u, s)][s])).collect()).collect() } else { Vec::new() };
    let motion_series: Vec<Vec<(f64, f64)>> = if yerr { (0..6).map(|j| times.iter().zip(&motion).map(|(&u, v)| (u, v[j].0)).collect()).collect() } else { Vec::new() };
    for (k, &t) in times.iter().enumerate() {
        let rel_t = of_g.relative_t.get(k).copied().unwrap_or(0.0);
        let mut entries = Vec::with_capacity(rows + 8);
        for s in 0..rows {
            let wi = read_at(t, s);
            let parts = parts_of(wi);
            let series: Vec<(f64, f64)> = if yerr { Vec::new() } else { times.iter().map(|&u| (u, mean[read_at(u, s)][s])).collect() };
            let (_, e_path) = convert::second_order(0.0, 0.0, if yerr { &row_series[s] } else { &series }, t, false, of_g.x, rel_t);
            let d = mean[wi][s].abs();
            let extra = row_extra(t, s) + gap[wi][s];
            extras.push((Quantity::Row(s), k, extra));
            let a = a_of(wi, s) + extra;
            entries.push((Quantity::Row(s), a, e_path));
            looks.push(Look {
                quantity: Quantity::Row(s),
                output: k,
                read: Read { x: d + parts + extra, se: se[wi][s], nu },
                target: POPULATION_TARGET,
                nodes: acc.e_nodes.get(wi).copied().unwrap_or(0.0),
                asymptotic: acc.nodes_asymptotic.get(wi).copied().unwrap_or(true),
                fold: acc.e_fold.get(wi).copied().unwrap_or(0.0),
            });
        }
        // The loss (spec §2.2, §2.5): x = |δL|/L.
        let l = walked_loss(accounts, t);
        let x = if l > 0.0 { dl[k].abs() / l } else { 0.0 };
        let (xd, e_path) = convert::second_order(x, dl[k], &dl_series, t, true, of_g.x, rel_t);
        let (l_nodes, l_asymptotic) = loss_nodes.get(k).copied().unwrap_or((0.0, true));
        let l_bins = loss_bins.get(k).copied().unwrap_or(0.0);
        extras.push((Quantity::Loss, k, l_bins));
        entries.push((Quantity::Loss, loss[k].0 + xd + l_nodes + l_bins, e_path));
        looks.push(Look {
            quantity: Quantity::Loss,
            output: k,
            read: Read { x: loss[k].0 + xd + l_nodes + l_bins, se: loss[k].1, nu },
            target: POPULATION_TARGET,
            nodes: l_nodes,
            asymptotic: l_asymptotic,
            fold: 0.0,
        });
        // The total temperature: x = |δT/T|.
        // LIMIT-G round 5 (ZLC_T2READ): T_ref of the second order from the run's linear fit of the walked temperature
        // over the outputs (not one window's few walks); the second-order term's own error by the delta method
        // (se·2x) into the read's se; where x ≥ 1 the expansion does not converge and the read is the first order alone
        // (good for "clearly beyond" only).
        let t2read = std::env::var("ZLC_T2READ").is_ok();
        let t_fit = if t2read { t_fit_at(times, &t_ref, t) } else { t_ref[k] };
        let x = if t_fit > 0.0 { dt[k].abs() / t_fit } else { 0.0 };
        let (xd, e_path) = convert::second_order(x, dt[k], &dt_series, t, true, of_g.x, rel_t);
        let (xd, se_t) = if t2read { if x < 1.0 { (xd, temp[k].1 * (1.0 + 2.0 * x)) } else { (0.0, temp[k].1) } } else { (xd, temp[k].1) };
        // The second order only adds (x·|δT| ≥ 0): the first order is the read's lower part, and where it alone is
        // clearly past the target the read is that, with its own se ("clearly beyond" on the first order).
        let t_target_here = allowance(TEMPERATURE_TARGET * t_ref[k], of_g.floors.t_sc);
        let (xd, se_t) = if t2read && temp[k].0 - CONFIDENCE * temp[k].1 > t_target_here { (0.0, temp[k].1) } else { (xd, se_t) };
        entries.push((Quantity::Temperature, temp[k].0 + xd, e_path));
        // T's allowance √((0.1·T)² + T_sc²) (spec 01 §2).
        let t_target = allowance(TEMPERATURE_TARGET * t_ref[k], of_g.floors.t_sc);
        if std::env::var("ZLC_TDIAG").is_ok() && (k % 40 == 0 || k + 1 == times.len() || (m >= 2 && std::env::var("ZLC_TDIAG").as_deref() == Ok("all"))) {
            eprintln!("TDIAG model {m} t {t:.1}: first-order |dT|+bound {:.3e} (se {:.3e}), dT {:.3e}, T_ref {:.3e}, x {:.3e}, second-order x|dT| {:.3e}, read {:.3e}, target {:.3e}", temp[k].0, temp[k].1, dt[k], t_fit, x, xd, temp[k].0 + xd, t_target);
        }
        // LIMIT-G round 4 (ZLC_TNODES): the temperature's node error, the probe's relative rate-and-force error times
        // T_ref, booked into its read and marked as e_nodes (h halved where it decides the verdict).
        let t_nodes = if std::env::var("ZLC_TNODES").is_ok() { *crate::study::PROBE_MOTION.lock().unwrap() * t_ref[k] } else { 0.0 };
        // LIMIT-G round 5 (ZLC_TXAD): on a frozen walk (no order solved) X¹'s two-level estimate at the probe, times
        // T_ref, booked into the temperature's read as its e_nodes is (the same reading's account completed).
        let t_nodes = t_nodes + if std::env::var("ZLC_TXAD").is_ok() && crate::study::noorders() { *crate::study::PROBE_XAD.lock().unwrap() * t_ref[k] } else { 0.0 };
        if std::env::var("ZLC_TDIAG").as_deref() == Ok("all") && m >= 1 {
            eprintln!("TNODEX model {m} t {t:.1}: t_nodes {t_nodes:.6e} T_fit {t_fit:.6e} T_ref {:.6e} target {t_target:.6e}", t_ref[k]);
        }
        if t_target > 0.0 {
            looks.push(Look {
                quantity: Quantity::Temperature,
                output: k,
                read: Read { x: temp[k].0 + xd + t_nodes, se: se_t, nu },
                target: t_target,
                nodes: t_nodes,
                asymptotic: t_nodes == 0.0,
                fold: 0.0,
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
                let series: Vec<(f64, f64)> = if yerr { Vec::new() } else { times.iter().zip(&motion).map(|(&u, v)| (u, v[j].0)).collect() };
                let (_, e_path) = convert::second_order(0.0, 0.0, if yerr { &motion_series[j] } else { &series }, t, false, of_g.x, rel_t);
                let (m_nodes, m_asymptotic) = motion_nodes.get(k).map_or((0.0, true), |v| v[j]);
                entries.push((quantity, motion[k][j].0 + m_nodes, e_path));
                let target = allowance(TEMPERATURE_TARGET * value.abs(), floor);
                if target > 0.0 && !(matches!(quantity, Quantity::Push(_)) && t == 0.0) {
                    looks.push(Look { quantity, output: k, read: Read { x: motion[k][j].0 + m_nodes, se: motion[k][j].1, nu }, target, nodes: m_nodes, asymptotic: m_asymptotic, fold: 0.0 });
                }
            }
        }
        out.push(ModelErrors { t, entries });
    }
    *crate::study::Y4_EXTRA.lock().unwrap() = extras;
    (out, looks)
}

/// LIMIT-G round 5: the walked temperature's least-squares line over the outputs (those with T > 0), at t.
fn t_fit_at(times: &[f64], t_ref: &[f64], t: f64) -> f64 {
    let pts: Vec<(f64, f64)> = times.iter().zip(t_ref).filter(|(_, &y)| y > 0.0).map(|(&a, &b)| (a, b)).collect();
    if pts.len() < 2 {
        return pts.first().map_or(0.0, |p| p.1);
    }
    let n = pts.len() as f64;
    let (tm, ym) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    let var: f64 = pts.iter().map(|p| (p.0 - tm).powi(2)).sum();
    let slope = if var > 0.0 { pts.iter().map(|p| (p.0 - tm) * (p.1 - ym)).sum::<f64>() / var } else { 0.0 };
    (ym + slope * (t - tm)).max(0.0)
}

