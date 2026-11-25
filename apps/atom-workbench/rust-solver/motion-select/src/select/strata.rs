//! The paths drawn from run-level trajectories (spec `16_refold_paths.md` §6, §9): the scout's (the selection) or the
//! pilot's (the recheck). Two strata by dwell -- held to the end, lost --, half the paths each (all from one where the
//! other is empty), each weighted by its stratum's share over its paths; each path cut to L from a start drawn
//! uniformly on its walk by the `Resample` stream, nodes at the walk's readings, the windows 4 readings wide (the
//! readings are spaced no more than a quarter of the shortest temperature window, `15_stats.md` §5) from τ_mem on.

use crate::paths::{Path, PathSet, Paths};
use motion_atom::GROUND;
use motion_core::units::{GROUP, SEED};
use super::Walks;
use motion_core::{Purpose, Stream, Vec3};
use motion_model::Model;
use motion_step::{Fate, Outcome, Trajectory};

/// The walks' loss times (none where held), and the walks' end on the run.
fn lost_at(o: &Outcome) -> Option<f64> {
    match o.fate {
        Fate::Lost { t } => Some(t),
        _ => None,
    }
}

/// A reading's ground populations over their sum (the rows' first GROUND).
fn ground(rows: &[f64]) -> [f64; GROUND] {
    let total: f64 = rows.iter().take(GROUND).sum();
    let mut p = [0.0; GROUND];
    for (o, r) in p.iter_mut().zip(rows) {
        *o = if total > 0.0 { r / total } else { 1.0 / GROUND as f64 };
    }
    p
}

/// The reading spacing h of the runs: their first two readings' (µs).
pub(crate) fn spacing(runs: &[(Trajectory, Outcome)]) -> f64 {
    runs.iter().find_map(|(_, o)| (o.readings.len() >= 2).then(|| o.readings[1].t - o.readings[0].t)).unwrap_or(1.0)
}

/// n paths of length `length` from the runs on `model` (the model they ran on; its scene and depths give the loss
/// energies), the run's length `run` and τ_mem `memory`. Guarantee: a pure function of its inputs (the starts by
/// the `Resample` stream of each walk). Work: none counted (the loss energies' few per reading).
pub(crate) fn draw(
    runs: &[(Trajectory, Outcome)],
    model: &Model,
    walks: &dyn Walks,
    n: usize,
    length: f64,
    run: f64,
    memory: f64,
) -> Result<Paths, String> {
    let held: Vec<usize> = (0..runs.len()).filter(|&i| lost_at(&runs[i].1).is_none() && runs[i].1.readings.len() >= 2).collect();
    let lost: Vec<usize> = (0..runs.len()).filter(|&i| lost_at(&runs[i].1).is_some() && runs[i].1.readings.len() >= 2).collect();
    let total = (held.len() + lost.len()).max(1) as f64;
    let (n_held, n_lost) = match (held.is_empty(), lost.is_empty()) {
        (false, false) => (n - n / 2, n / 2),
        (false, true) => (n, 0),
        (true, false) => (0, n),
        (true, true) => (0, 0),
    };
    let (n_held, n_lost) = (n_held.min(held.len()), n_lost.min(lost.len()));
    let mut set = PathSet::default();
    for (stratum, take, lost_stratum) in [(&held, n_held, false), (&lost, n_lost, true)] {
        if take == 0 {
            continue;
        }
        let share = stratum.len() as f64 / total;
        for &i in stratum.iter().take(take) {
            set.paths.push(path(&runs[i], model, walks, share / take as f64, lost_stratum, length)?);
        }
    }
    let h = spacing(runs);
    let width = 4.0 * h;
    let mut windows = Vec::new();
    let mut w0 = memory.min(length);
    while w0 + width <= length + 0.5 * h {
        windows.push((w0, (w0 + width).min(length)));
        w0 += width;
    }
    if windows.is_empty() {
        windows.push((0.0, length));
    }
    Ok(Paths { set, spacing: h, length, windows, run, substeps: 1 })
}

/// One path of a walk (spec §9–§10).
fn path(run: &(Trajectory, Outcome), model: &Model, walks: &dyn Walks, weight: f64, lost: bool, length: f64) -> Result<Path, String> {
    let (traj, outcome) = run;
    let depths = model.depths();
    let hm = model.scene().hbar_over_mass();
    let end = lost_at(outcome).unwrap_or_else(|| outcome.readings.last().map_or(0.0, |r| r.t));
    let history: Vec<(f64, f64, Vec3)> = outcome
        .readings
        .iter()
        .filter(|r| r.held)
        .map(|r| {
            let (loss, _) = model.scene().loss_energy(&depths, &r.r, &r.kappa, &ground(&r.rows));
            (r.t, loss.energy, [hm * r.kappa[0], hm * r.kappa[1], hm * r.kappa[2]])
        })
        .collect();
    // The start drawn uniformly on [first reading, end − L] (the lost stratum's paths thereby reach their loss when
    // the walk is short).
    let first = outcome.readings.first().map_or(0.0, |r| r.t);
    let room = (end - length - first).max(0.0);
    let mut stream = Stream::new(SEED, Purpose::Resample, traj.start.trajectory);
    let start = first + room * stream.uniform();
    let nodes: Vec<(f64, Vec3, Vec3)> =
        outcome.readings.iter().filter(|r| r.held && r.t >= start && r.t <= start + length).map(|r| (r.t, r.r, r.kappa)).collect();
    let start = nodes.first().map_or(start, |n| n.0);
    // The ground block at the start, coherences included, by the walk's replay (spec §10).
    let block = walks.state_at(run, start)?.ground;
    Ok(Path {
        walk: traj.start.trajectory,
        group: traj.start.trajectory as usize / GROUP,
        lost,
        weight,
        start,
        nodes,
        ground: block,
        history,
        lost_at: lost_at(outcome),
    })
}

/// The paths at the node spacing h and V's sub-steps `substeps` (the probe's, `select::probe_spacing`): a node every h
/// from each path's start to its length, its state by the walk's replay (`Walks::state_at`, any time on the walk), the
/// windows as they were. Precondition: every path's walk among `runs`. Work: none counted here (the replays are the
/// solve's).
pub(crate) fn at_spacing(paths: &Paths, runs: &[(Trajectory, Outcome)], walks: &dyn Walks, h: f64, substeps: usize) -> Result<Paths, String> {
    let mut out = paths.clone();
    for p in out.set.paths.iter_mut() {
        let run = runs.iter().find(|(t, _)| t.start.trajectory == p.walk).ok_or("a path's walk is not among the runs")?;
        let end = p.nodes.last().map_or(p.start, |n| n.0);
        let mut nodes = Vec::new();
        let mut k = 0usize;
        loop {
            let t = p.start + h * k as f64;
            if t > end + motion_core::units::rounding(1) * end.abs().max(1.0) {
                break;
            }
            // The path's last node is its walk's own reading; a time within the round-off of it reads that node.
            let near_end = (end - t).abs() <= motion_core::units::rounding(4) * end.abs().max(1.0);
            if near_end {
                if let Some(&last) = p.nodes.last() {
                    nodes.push(last);
                }
                break;
            }
            let s = walks.state_at(run, t)?;
            if !s.held {
                break;
            }
            nodes.push((s.t, s.r, s.kappa));
            k += 1;
        }
        p.nodes = nodes;
    }
    out.spacing = h;
    out.substeps = substeps;
    Ok(out)
}

/// The paths with h halved (spec §11: where e_nodes decides a verdict and its 4h check is not asymptotic): a node at
/// every middle between two nodes, its state by the walk's replay (`Walks::state_at`); the windows as they were.
/// Precondition: every path's walk among `runs`. Work: none counted here (the replays are the solve's).
pub(crate) fn refine(paths: &Paths, runs: &[(Trajectory, Outcome)], walks: &dyn Walks) -> Result<Paths, String> {
    let mut out = paths.clone();
    for p in out.set.paths.iter_mut() {
        let run = runs.iter().find(|(t, _)| t.start.trajectory == p.walk).ok_or("a path's walk is not among the runs")?;
        let mut nodes = Vec::with_capacity(2 * p.nodes.len());
        for (k, &a) in p.nodes.iter().enumerate() {
            nodes.push(a);
            if let Some(b) = p.nodes.get(k + 1) {
                let s = walks.state_at(run, 0.5 * (a.0 + b.0))?;
                if s.held {
                    nodes.push((s.t, s.r, s.kappa));
                }
            }
        }
        p.nodes = nodes;
    }
    out.spacing *= 0.5;
    Ok(out)
}
