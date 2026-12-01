//! The paths drawn from run-level trajectories (spec `16_refold_paths.md` §6, §9.1): the scout's (the selection) or
//! the pilot's (the recheck). Two strata by dwell -- held to the end, lost --, half the walks each (all from one where
//! the other is empty), each weighted by its stratum's share over its walks; each walk's start segment from its first
//! reading to L and, where T > 2L, its run's end [T − L, T] (`with_late`); nodes at the walk's readings; the windows 4
//! readings wide (the readings are spaced no more than a quarter of the shortest temperature window, `15_stats.md` §5)
//! on the prototype's octave grid from each segment's origin, cut by τ₀ and the trajectories' step (`grid`).

use crate::paths::{Path, PathSet, Paths};
use motion_atom::GROUND;
use motion_core::units::GROUP;
use super::Walks;
use motion_core::Vec3;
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

/// The window grid of one segment, the prototype's and V3's (impl-s paths.rs l.2466–2482, V3 paths.rs l.2400–2416): the
/// windows (0, e₁], (e₁, 2e₁], … doubling up to the segment's length, e₁ the anchor τ₀ halved down to the first at most
/// four steps `step` (the trajectories' step) -- the start's transient resolved where it changes fastest, the error's
/// approach to its stationary value in octaves --, the last window cut at the length; from the segment's `origin`, ids
/// `segment`·2³² + j. Independent of the outputs' spacing. One window over the segment where τ₀ is not positive.
pub(crate) fn grid(origin: f64, anchor: f64, length: f64, step: f64, segment: u64) -> Vec<((f64, f64), u64)> {
    if !(anchor > 0.0 && anchor.is_finite() && step > 0.0 && length > 0.0) {
        return vec![((origin, origin + length), (segment << 32) | u64::from(u32::MAX))];
    }
    let mut e = anchor;
    while e > 4.0 * step {
        e *= 0.5;
    }
    let mut edges = vec![0.0];
    while e < length {
        edges.push(e);
        e *= 2.0;
    }
    edges.push(length);
    edges.windows(2).enumerate().map(|(j, w)| ((origin + w[0], origin + w[1]), (segment << 32) | j as u64)).collect()
}

/// The paths' windows: the start segment's grid from the run's origin, the run's end's from T − L where its paths are
/// walked. `anchor` τ₀, `memory` the current τ_mem (the energy rates' windows from it on, `Paths::memory`).
pub(crate) fn windows(paths: &mut Paths, anchor: f64, memory: f64) {
    let mut all = grid(0.0, anchor, paths.length, paths.step, 0);
    if let Some(late) = paths.late {
        // LIMIT-M3 (ZLC_M3LATE): the run's end's grid to T (its length the reference's L, T − its start).
        let ll = if m3late() { paths.run - late } else { paths.length };
        all.extend(grid(late, anchor, ll, paths.step, 1));
    }
    paths.windows = all.iter().map(|x| x.0).collect();
    paths.window_ids = all.iter().map(|x| x.1).collect();
    paths.memory = memory;
}

/// n start-segment paths of length `length` from the runs on `model` (the model they ran on; its scene and depths give
/// the loss energies), the run's length `run`, τ₀ `anchor` and the current τ_mem `memory` (spec §9.1: each from its
/// walk's first reading to L, nodes at the walk's readings; the run's end's are `with_late`'s). Guarantee: a pure
/// function of its inputs. Work: none counted (the loss energies' few per reading).
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw(
    runs: &[(Trajectory, Outcome)],
    model: &Model,
    walks: &dyn Walks,
    n: usize,
    length: f64,
    run: f64,
    anchor: f64,
    memory: f64,
    step: f64,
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
    // LIMIT-G round 6 (ZLC_TSAMP=prefix): every scout run's history (t, loss energy, velocity), for the offline readings.
    if let Ok(prefix) = std::env::var("ZLC_TSAMP") {
        use std::io::Write;
        let depths = model.depths();
        let hm = model.scene().hbar_over_mass();
        if let Ok(mut f) = std::fs::File::create(format!("{prefix}_hist.tsv")) {
            let _ = writeln!(f, "walk	group	lost_at	t	E	vx	vy	vz	rx	ry	rz");
            for (traj, outcome) in runs {
                let la = lost_at(outcome).unwrap_or(-1.0);
                for r in outcome.readings.iter().filter(|r| r.held) {
                    let (loss, _) = model.scene().loss_energy(&depths, &r.r, &r.kappa, &ground(&r.rows));
                    let _ = writeln!(f, "{}	{}	{}	{}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}", traj.start.trajectory, traj.start.trajectory as usize / GROUP, la, r.t, loss.energy, hm * r.kappa[0], hm * r.kappa[1], hm * r.kappa[2], r.r[0], r.r[1], r.r[2]);
                }
            }
        }
    }
    let mut set = PathSet::default();
    for (stratum, take, lost_stratum) in [(&held, n_held, false), (&lost, n_lost, true)] {
        if take == 0 {
            continue;
        }
        let share = stratum.len() as f64 / total;
        // LIMIT-G round 4 (ZLC_PATHS_SKIP=k): the paths from the stratum's (k+1)-th walk on, for a selection split by walks.
        let skip: usize = std::env::var("ZLC_PATHS_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        // LIMIT-G round 7 research (ZLC_SKIP_WALKS=a,b): walks the reference's walk refuses left out of a split run.
        let bad: Vec<u64> = std::env::var("ZLC_SKIP_WALKS").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
        for &i in stratum.iter().filter(|&&i| !bad.contains(&(runs[i].0.start.trajectory as u64))).skip(skip).take(take) {
            if let Some(p) = path(&runs[i], model, walks, share / take as f64, lost_stratum, None, length)? {
                set.paths.push(p);
            }
        }
    }
    let mut paths = Paths { set, spacing: spacing(runs), length, windows: Vec::new(), window_ids: Vec::new(), run, late: None, substeps: 1, step, memory };
    windows(&mut paths, anchor, memory);
    Ok(paths)
}

/// LIMIT-G round 6 research: every run's held readings as (t, loss energy, velocity), as a path's history.
pub(crate) fn histories(runs: &[(Trajectory, Outcome)], model: &Model) -> Vec<Vec<(f64, f64, Vec3)>> {
    let depths = model.depths();
    let hm = model.scene().hbar_over_mass();
    runs.iter()
        .map(|(_, o)| {
            o.readings
                .iter()
                .filter(|r| r.held)
                .map(|r| {
                    let (loss, _) = model.scene().loss_energy(&depths, &r.r, &r.kappa, &ground(&r.rows));
                    (r.t, loss.energy, [hm * r.kappa[0], hm * r.kappa[1], hm * r.kappa[2]])
                })
                .collect()
        })
        .collect()
}

/// LIMIT-G round 11 (ZLC_TRESP): the scout ensemble for the temperature's response -- every run's every reading (t,
/// held, loss energy, r, v), its group.
pub(crate) fn ensemble(runs: &[(Trajectory, Outcome)], model: &Model) -> crate::convert::response::Ensemble {
    let depths = model.depths();
    let hm = model.scene().hbar_over_mass();
    let walks = runs
        .iter()
        .map(|(_, o)| {
            o.readings
                .iter()
                .map(|r| {
                    let e = if r.held { model.scene().loss_energy(&depths, &r.r, &r.kappa, &ground(&r.rows)).0.energy } else { 0.0 };
                    (r.t, r.held, e, r.r, [hm * r.kappa[0], hm * r.kappa[1], hm * r.kappa[2]])
                })
                .collect()
        })
        .collect();
    let groups = runs.iter().map(|(t, _)| t.start.trajectory as usize / GROUP).collect();
    crate::convert::response::Ensemble { walks, groups, hm_kt: hm * motion_core::units::KT_PER_UK }
}

/// The paths with their walks' run's-end segments [T − L, T] beside the start segments where T > 2L (spec §9.1): one
/// for each start segment's walk that holds its atom past T − L, to its loss or T, its start state the walk's replay
/// at T − L, its weight and group its walk's; the windows again. None added where T ≤ 2L. Precondition: no run's-end
/// segment yet. Work: none counted (the replays are the solve's).
/// LIMIT-M3 (decision 3, ZLC_M3LATE): `late_length` the run's end's length where given -- the reference's L, the same
/// for every candidate and not moved by a candidate's τ_mem (its last bits set no start) -- its start T − late_length.
pub(crate) fn with_late(paths: &Paths, runs: &[(Trajectory, Outcome)], model: &Model, walks: &dyn Walks, anchor: f64, memory: f64, late_length: Option<f64>) -> Result<Paths, String> {
    let mut out = paths.clone();
    if !(paths.run > 2.0 * paths.length) {
        return Ok(out);
    }
    let from = paths.run - late_length.map_or(paths.length, |l| l.min(paths.length));
    for p in paths.set.paths.iter().filter(|p| !p.late) {
        let run = runs.iter().find(|(t, _)| t.start.trajectory == p.walk).ok_or("a path's walk is not among the runs")?;
        if let Some(late) = path(run, model, walks, p.weight, p.lost, Some(from), paths.length)? {
            out.set.paths.push(late);
        }
    }
    out.late = Some(from);
    windows(&mut out, anchor, memory);
    Ok(out)
}

/// The stretch [from, to] of walk `walk` as a path (the probe's, spec §11): its start state the walk's replay at
/// `from`, nodes at the walk's readings; none where the walk holds no reading there. Work: none counted.
pub(crate) fn stretch(runs: &[(Trajectory, Outcome)], model: &Model, walks: &dyn Walks, walk: u64, from: f64, to: f64) -> Result<Option<Path>, String> {
    let run = runs.iter().find(|(t, _)| t.start.trajectory == walk).ok_or("a path's walk is not among the runs")?;
    Ok(path(run, model, walks, 1.0, false, Some(from), to - from)?.map(|p| Path { late: false, ..p }))
}

/// One path of a walk (spec §9–§10): its start segment (`from` none: from its first reading to L) or its run's end
/// (from T − L to T); none where the walk holds no reading there.
fn path(run: &(Trajectory, Outcome), model: &Model, walks: &dyn Walks, weight: f64, lost: bool, from: Option<f64>, length: f64) -> Result<Option<Path>, String> {
    let (traj, outcome) = run;
    let depths = model.depths();
    let hm = model.scene().hbar_over_mass();
    let history: Vec<(f64, f64, Vec3)> = outcome
        .readings
        .iter()
        .filter(|r| r.held)
        .map(|r| {
            let (loss, _) = model.scene().loss_energy(&depths, &r.r, &r.kappa, &ground(&r.rows));
            (r.t, loss.energy, [hm * r.kappa[0], hm * r.kappa[1], hm * r.kappa[2]])
        })
        .collect();
    let (lo, hi) = match from {
        None => (outcome.readings.first().map_or(0.0, |r| r.t), length),
        Some(f) => (f, f + length),
    };
    let mut nodes: Vec<(f64, Vec3, Vec3)> = outcome.readings.iter().filter(|r| r.held && r.t >= lo && r.t <= hi).map(|r| (r.t, r.r, r.kappa)).collect();
    if std::env::var("ZLC_FLOQPATH").is_ok() || std::env::var("ZLC_FLOQNODE").is_ok() {
        let mut g = crate::study_floq::READINGS.lock().unwrap();
        if g.is_none() {
            let all: Vec<(f64, Vec3, Vec3)> = outcome.readings.iter().take_while(|r| r.held).map(|r| (r.t, r.r, r.kappa)).collect();
            eprintln!("FLOQPATH readings: walk {}, {} held readings, t {:.3}..{:.3} us", traj.start.trajectory, all.len(), all.first().map_or(0.0, |x| x.0), all.last().map_or(0.0, |x| x.0));
            *g = Some((all, hm));
        }
    }
    // The run's end starts at T − L itself, its state the walk's replay there (spec §9.1, §10).
    let start = match from {
        None => match nodes.first() {
            Some(n) => n.0,
            None => return Ok(None),
        },
        Some(f) => {
            // LIMIT-G round 7 research: a walk lost before T − L has no run's end (its replay there is refused).
            if nodes.is_empty() {
                return Ok(None);
            }
            let s = walks.state_at(run, f)?;
            if !s.held || nodes.is_empty() {
                return Ok(None);
            }
            if nodes[0].0 > f {
                nodes.insert(0, (s.t, s.r, s.kappa));
            }
            f
        }
    };
    let block = walks.state_at(run, start)?.ground;
    Ok(Some(Path {
        walk: traj.start.trajectory,
        group: traj.start.trajectory as usize / GROUP,
        lost,
        late: from.is_some(),
        weight,
        start,
        nodes,
        ground: block,
        history,
        lost_at: lost_at(outcome),
    }))
}

/// The paths at the node spacing h and V's sub-steps `substeps` (the probe's, `select::probe_spacing`): a node every h
/// from each path's start to the time it is to reach -- a start segment L (the paths' `length`), the run's end T --,
/// the last node at that time itself (a walk that ended before -- lost, unresolved, failed -- its lattice's nodes
/// before its end), each state by the walk's replay (`Walks::state_at`, any time on the walk); the windows as they
/// were. Not the walk's last reading: the nodes do not move with the outputs'
/// spacing (the coordinator's ruling of 2026-11-26). Precondition: every path's walk among `runs`. Work: none counted
/// here (the replays are the solve's).
pub(crate) fn at_spacing(paths: &Paths, runs: &[(Trajectory, Outcome)], walks: &dyn Walks, h: f64, substeps: usize) -> Result<Paths, String> {
    let mut out = paths.clone();
    for p in out.set.paths.iter_mut() {
        let run = runs.iter().find(|(t, _)| t.start.trajectory == p.walk).ok_or("a path's walk is not among the runs")?;
        let to = if p.late { paths.run } else { paths.length.min(paths.run) };
        // A walk that ended before (lost, unresolved, failed): its nodes on the lattice before that time, none at it.
        let ended = match &run.1.fate {
            Fate::Held => None,
            Fate::Lost { t } | Fate::Unresolved { t } | Fate::Failed { t, .. } => Some(*t),
        };
        let cut = ended.filter(|&e| e < to);
        let mut nodes = Vec::new();
        let mut k = 0usize;
        // LIMIT-G round 6 (ZLC_BATCHREPLAY): the lattice's times first, their states by one replay a checkpoint's stretch.
        if std::env::var("ZLC_BATCHREPLAY").is_ok() {
            let mut times = Vec::new();
            loop {
                let t = p.start + h * k as f64;
                if cut.is_some_and(|e| t >= e) {
                    break;
                }
                let last = cut.is_none() && t >= to - motion_core::units::rounding(4) * to.abs().max(1.0);
                times.push(if last { to } else { t });
                if last {
                    break;
                }
                k += 1;
            }
            let states = walks.states_at(run, &times)?;
            if std::env::var("ZLC_NODECHECK").is_ok() {
                let mut bad = 0;
                for (s, &t) in states.iter().zip(&times) {
                    let o = walks.state_at(run, t)?;
                    if o.t != s.t || o.r != s.r || o.kappa != s.kappa || o.ground != s.ground { bad += 1; }
                }
                eprintln!("NODECHECK path walk {} late {}: {} nodes, {} differ", p.walk, p.late, times.len(), bad);
            }
            for s in states {
                if !s.held {
                    break;
                }
                nodes.push((s.t, s.r, s.kappa));
            }
            p.nodes = nodes;
            continue;
        }
        loop {
            let t = p.start + h * k as f64;
            if cut.is_some_and(|e| t >= e) {
                break;
            }
            // The last node at the time it is to reach itself; a time within the round-off of it is it.
            let last = cut.is_none() && t >= to - motion_core::units::rounding(4) * to.abs().max(1.0);
            let s = walks.state_at(run, if last { to } else { t })?;
            if !s.held {
                break;
            }
            nodes.push((s.t, s.r, s.kappa));
            if last {
                break;
            }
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

/// LIMIT-M3 (decision 3, ZLC_M3LATE): the run's end starts at T − L_ref, L_ref = 5·(the reference's longest τ_mem: its
/// starts' τ₀ and its walked nodes'), the same for every candidate; a candidate's τ_mem lengthens the start segments
/// alone.
pub(crate) fn m3late() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M3LATE").is_ok() || crate::study::m5flow())
}
