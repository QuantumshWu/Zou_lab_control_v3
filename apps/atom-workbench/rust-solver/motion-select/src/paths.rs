//! The reference and the candidates advanced along the paths (spec `16_refold_paths.md` §1, §4, §9–§12). Owner
//! (`20_ownership.md` §1–§2) of the variants and their advance, the hand-over and the record's T, the Sites' slimming
//! and holding, the windows' entry states, the cells, e_nodes, e_steps, e_fold, e_fibre, the start, the landings,
//! the temperature scan's T, and of the judgements "节点间距要不要减半" (the caller halves h) and "从哪个入口重扫".
//!
//! **What** (§1): a candidate's model error A = |E_cand[O] − E_ref[O]|, the reference the 32-state model. At the dual
//! expansion's first order A is the difference of "the internal state's action on the motion, given the path": along a
//! frozen path a linear functional of ρ, deterministic; the statistics come from between paths alone. 【U §4.1】 The
//! reference and the candidates walk the same paths, the same nodes, and read the same readings.
//!
//! **One path** (§9.2, `run_one`):
//! - P0 the cut's pre-scan: every `CUT_EVERY`-th node its cut (§4.3), the majority k_P;
//! - P1 one forward scan, every variant at once (`scan.rs`; nodes made in blocks, held in a window);
//! - P2 whether the cut is usable (§4.5, §7.4, §7.5) window by window: the earliest window where it is not is
//!   rescanned from its entry to the path's end with P grown by the next ground-like pair, the whole sector once P
//!   holds them all (§9.10); before it, windows, accounts and records are reused;
//! - P3 the temperature's two backward sweeps per axis on the records alone (`record.rs`);
//! - P4 the windows' accounts (§11); the landings (§12) once every model has walked the path (`landed.rs`).
//!
//! **Longer paths** (§6, §9.1; the coordinator's rulings of 2026-11-25, round 12): a model's walks are kept (`Kept`)
//! while L may grow. A start segment is extended from each variant's last station before its old last node
//! (`scan::Station`): the Sites from the earliest station made again, the old last node's with its new neighbour, what
//! the variants read past their stations read again, P as it stood, then P2 over every window (`extend_path`). A
//! run's end whose start T − L moved is walked whole again.
//!
//! **Errors** (§11): e_nodes -- A at h (V) and 2h (V₂), once more at 4h (V₄), `order_check`: asymptotic |ΔA|/3
//! (`richardson`), otherwise |ΔA|; e_steps V against V_F at second order in the sub-steps; e_fold §7.4; e_ad = |A_V − A_A| with
//! a₁ = |A_A − A_N|, booked e_ad·max(1, q̂/(1 − q̂)); e_fibre §10. Each per window, the paths' weighted mean; A's
//! statistics from between paths.

pub(crate) mod cell;
pub(crate) mod hand;
pub(crate) mod lab;
mod landed;
mod parts;
pub(crate) mod read;
pub(crate) mod record;
pub(crate) mod scan;
pub(crate) mod site;
pub(crate) mod slow_set;
pub(crate) mod start;

pub(crate) use site::ground_pairs;

use motion_core::{Mat, Vec3, Work, C64};
use motion_model::riccati::{self, Sector, Spectrum};
use motion_model::{decompose, refine_ground, Model, Node};
use motion_stats::{order_check, richardson, Order};
use rayon::prelude::*;
use read::Read;
use record::{Maps, Record};
use scan::{scan, Begin, Check, Landed, Scanned, Station};
use site::{ground_order, A, N, V, V2, V4, VARIANTS, VF};
use slow_set::{cut, majority};
use std::collections::BTreeMap;

/// The cut's pre-scan interval (spec 10 §1 `CUT_EVERY`; motion-core's `units` its home once it takes it).
const CUT_EVERY: usize = 4;

/// One path: a scout trajectory cut to the length L (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// The walk (the scout trajectory's number).
    pub walk: u64,
    /// The walk's group (its Latin-hypercube group of `GROUP` trajectories): the jackknife's unit.
    pub group: usize,
    /// Whether its stratum is the lost one.
    pub lost: bool,
    /// Whether it is its walk's run's-end segment [T − L, T] (spec §9.1), not its start segment.
    pub late: bool,
    /// Its weight (its stratum's share over the stratum's paths).
    pub weight: f64,
    /// The path's start time on its walk (µs): its first reading's for the start segment, T − L for the run's end.
    pub start: f64,
    /// Its nodes (t µs, r µm, κ 1/µm), every h, from the start.
    pub nodes: Vec<(f64, Vec3, Vec3)>,
    /// The scout trajectory's ground block at the start (8 × 8 row-major, trace one).
    pub ground: Vec<C64>,
    /// The whole walk on the run to its loss: (t µs, the loss energy rad/µs, the velocity µm/µs) per scout reading.
    pub history: Vec<(f64, f64, Vec3)>,
    /// The walk's loss time (µs), none where held.
    pub lost_at: Option<f64>,
}

/// The paths drawn from the scout (spec §9).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PathSet {
    pub paths: Vec<Path>,
}

/// What `run` takes: the paths, their node spacing h, their length L and the windows (spec §9, §6).
#[derive(Clone, Debug, PartialEq)]
pub struct Paths {
    pub set: PathSet,
    /// h (µs).
    pub spacing: f64,
    /// L = min(T, 5τ_mem) (µs).
    pub length: f64,
    /// The windows (start, end), times on the run (µs): each segment's octaves from its origin, the first τ₀ halved
    /// to the first at most four steps `step`, doubling to L (`strata::grid`; the prototype's and V3's).
    pub windows: Vec<(f64, f64)>,
    /// Per window its place in the grid, the segment (0 the start, 1 the run's end) × 2³² + j: the landings' seed
    /// and the entries' key (spec §9.1, §12).
    pub window_ids: Vec<u64>,
    /// The run's-end segment's start T − L (µs), where its paths are walked (spec §9.1).
    pub late: Option<f64>,
    /// The run's length T (µs).
    pub run: f64,
    /// V's sub-steps a half cell, every model's (spec §9.5; the probe's, `probe`).
    pub substeps: usize,
    /// The trajectories' step τ₀ (µs) the windows are cut by (the walks' own, the prototype's `step`).
    pub step: f64,
    /// The current τ_mem (µs): the windows from it on in their segment are the energy rates' (the loss's and T's
    /// samples, `convert::pool`; the prototype's T read past the memory time).
    pub memory: f64,
}

/// One model's account on the paths (spec §13): the shown rows' A and its parts per window, the paths' weighted
/// means (row units, the largest row's).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Account {
    /// A, the paths' weighted mean (row units), per window.
    pub a: Vec<f64>,
    pub e_nodes: Vec<f64>,
    pub e_steps: Vec<f64>,
    pub e_fold: Vec<f64>,
    pub e_ad: Vec<f64>,
    pub e_fibre: Vec<f64>,
    /// Per window whether every path's 4h order check of e_nodes was asymptotic (spec §11).
    pub nodes_asymptotic: Vec<bool>,
    /// Per window, per path the path's own A (for the statistics between paths).
    pub per_window: Vec<Vec<f64>>,
}

/// Per path, model and window the quantities the conversions read (`17_select.md` §2).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct WalkWindow {
    pub path: usize,
    pub model: usize,
    pub window: usize,
    /// The loss energy (rad/µs) by `Scene::loss_energy`.
    pub energy: f64,
    /// H_a = (ħ/m)(2D_loc,a + J_lin,a)/k_B with the landings' white part (µK/µs), W_a = 2v_aF̄_a/k_B (µK/µs), and the
    /// landings' error on H_a (µK/µs, the landing check's, spec 16 §12; the prototype's q_error, impl-s paths.rs
    /// heating_at).
    pub heating: Vec3,
    pub power: Vec3,
    pub heating_error: Vec3,
    /// The mean force F̄ (1/µm/µs), the velocity (µm/µs) and the trap force −∇V_loss (1/µm/µs).
    pub force: Vec3,
    pub velocity: Vec3,
    pub trap_force: Vec3,
    /// The shown rows (32).
    pub rows: Vec<f64>,
    /// LIMIT-Z research: the photon rate tr(Γρ) (1/µs) of V's read at the node (nodes only; zero elsewhere).
    pub rate: f64,
    /// LIMIT-Y (ZLC_YJF): the heating's J_lin part and the coherent force's counterpart J_F (µK/µs, nodes only).
    pub jlin: Vec3,
    pub jf: Vec3,
    pub jlc: Vec3,
}

/// `run`'s output (spec §13): per model its account, and the per-window quantities.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Accounts {
    /// Per model, in the order given: the reference first.
    pub models: Vec<Account>,
    pub walks: Vec<WalkWindow>,
    /// Per path, model and node V recorded: that node's energy rates as a window's (`window` the node's place on the
    /// path, `rows` empty), the landings' white part and error of the window holding it beside -- the loss's and T's
    /// samples (`convert::pool`), on the finest unit the rates stand on.
    pub nodes: Vec<WalkWindow>,
    /// LIMIT-Y3 research (ZLC_Y3LOSSN=var): V₂'s and V₄'s node samples (their own F̄ and D_loc at the nodes they stand
    /// at; the rest V's), for the loss look's node error. Empty otherwise.
    pub nodes2: Vec<WalkWindow>,
    pub nodes4: Vec<WalkWindow>,
    /// The paths walked (their weights, groups, histories), as given.
    pub paths: Option<Paths>,
    /// The loss energy's escape value (rad/µs) and ħ/m (µm²/µs).
    pub escape: f64,
    pub hbar_over_mass: f64,
    /// The longest τ_mem over the path nodes of every model (µs) (spec §6).
    pub memory: f64,
    /// LIMIT-M3 (decision 3): per model its longest τ_mem over the path nodes (µs) -- the reference's (model 0) sets
    /// the run's end's start (ZLC_M3LATE).
    pub memories: Vec<f64>,
    /// Whether the node spacing h is too coarse on some path of some model (§11 before §7.4): the selection halves h
    /// and walks again before it reads the accounts.
    pub coarse: bool,
    /// Per model its counted work on the paths (the selection's W and doubling read it).
    pub work: Vec<Work>,
}

/// One path's walk of one model: its windows' readings and parts, and what the landings read.
#[derive(Clone)]
struct PathModel {
    /// Per window the mean rows of N, A and V; none where the window holds no node.
    rows: Vec<Option<[Vec<f64>; 3]>>,
    rows_2h: Vec<Option<Vec<f64>>>,
    rows_4h: Vec<Option<Vec<f64>>>,
    rows_sub: Vec<Option<Vec<f64>>>,
    /// Per variant V, V₂, V₄, V_F its window means of [photon rate, F_x, F_y, F_z] (the probe's motion).
    motion: [Vec<Option<[f64; 4]>>; 4],
    /// Per window the lattice rounding of N, A and V (relative).
    round: Vec<f64>,
    e_fold: Vec<f64>,
    e_fibre: f64,
    windows: Vec<Option<WalkWindow>>,
    /// Per node V recorded its energy rates (`Accounts::nodes`).
    nodes: Vec<WalkWindow>,
    nodes2: Vec<WalkWindow>,
    nodes4: Vec<WalkWindow>,
    memory: f64,
    work: Work,
    /// Whether a variant left the densities on this path within the h side (`slow_set::left`): the caller halves h.
    coarse: bool,
    /// Per node made: its slow set's size (none on the whole sector) and whether it separated; V's ρ_lab per node;
    /// the landings read at the marked nodes.
    slow_at: BTreeMap<usize, (Option<usize>, bool)>,
    rho_at: BTreeMap<usize, std::sync::Arc<Mat>>,
    landed: Vec<Landed>,
}

/// The rows' share of a slow set's own accounts: s⁴ of the population target, s = `STEP_SHARE` (spec §7.5,
/// `TOLERANCE`). A value derived from the units' constants; motion-core's `units` is its home once it takes it.
pub(crate) fn share() -> f64 {
    use motion_core::units::{POPULATION_TARGET, STEP_SHARE};
    STEP_SHARE.powi(4) * POPULATION_TARGET
}

/// The largest row difference |a − b|.
fn row_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// Whether a time on the run is inside a window (the windows are times on the run, spec §9.1).
fn inside(t: f64, w: (f64, f64)) -> bool {
    t >= w.0 && t <= w.1
}

/// The mean rows of a variant's reads inside a window.
fn window_rows(reads: &[(usize, Read)], w: (f64, f64)) -> Option<Vec<f64>> {
    let inner: Vec<&Read> = reads.iter().map(|(_, r)| r).filter(|r| inside(r.t, w)).collect();
    let first = inner.first()?;
    let c = inner.len() as f64;
    let mut m = vec![0.0; first.rows.len()];
    for r in &inner {
        for (o, v) in m.iter_mut().zip(&r.rows) {
            *o += v / c;
        }
    }
    Some(m)
}

/// The window mean of a variant's [photon rate, F_x, F_y, F_z]; none where the window holds no read.
fn window_motion(reads: &[(usize, Read)], w: (f64, f64)) -> Option<[f64; 4]> {
    let inner: Vec<&Read> = reads.iter().map(|(_, r)| r).filter(|r| inside(r.t, w)).collect();
    if inner.is_empty() {
        return None;
    }
    let c = inner.len() as f64;
    let mut m = [0.0; 4];
    for r in &inner {
        m[0] += r.rate / c;
        for a in 0..3 {
            m[1 + a] += r.force[a] / c;
        }
    }
    Some(m)
}

/// The rate's and the force's share of the discretization's accounts: s⁴ of T's target, relative (the prototype's
/// `MOTION_TOLERANCE`, impl-s select.rs l.248; spec 16 §11 as the coordinator completes it, 2026-11-25).
pub(crate) fn motion_share() -> f64 {
    use motion_core::units::{STEP_SHARE, TEMPERATURE_TARGET};
    STEP_SHARE.powi(4) * TEMPERATURE_TARGET
}

/// The discretization's two accounts of a candidate's A on a probe (spec 16 §11; the prototype's `spacing`, impl-s
/// select.rs l.746–774): e_nodes (V, V₂, V₄ by `order_check`: |ΔA|/3 asymptotic, |ΔA| otherwise) and e_steps (V
/// against V_F, second order by `richardson`), each as [the shown rows' largest (absolute), the photon rate's and the
/// force's largest relative to the reference's own]; over the probe's one path and window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ProbeErrors {
    pub nodes: [f64; 2],
    pub steps: [f64; 2],
    /// LIMIT-G round 6: the model difference itself at h (rows' largest |A|; rate and force relative, as nodes[1]).
    pub diff: [f64; 2],
}

/// The probe's slow set (the prototype's, impl-s select.rs l.760: the reference's `slow_set` on the probe at its
/// coarsest level, the majority of the cuts every 4 nodes): P0's majority on the reference over `path` (`pre_scan`).
/// Work: the pre-scan's, counted.
pub(crate) fn probe_cut(path: &Path, reference: &Model) -> Result<(usize, Work), String> {
    let (inputs, work) = pre_scan(path, reference, 0)?;
    Ok((majority_above(&inputs, 0).ok_or("no cut at the probe's nodes")?, work))
}

/// `ProbeErrors` of `pilot` against `reference` on the probe `paths` (one path, one window), each model walked on the
/// slow set of `k` ground-like pairs fixed (`probe_cut`): no P2 -- the probe sets the node spacing alone; whether
/// the slow set holds is P2's on the walks proper (the prototype's `spacing`, impl-s select.rs l.763–764). Work: the
/// two models' walks, counted.
pub(crate) fn probe(paths: &Paths, reference: &Model, pilot: &Model, k: usize) -> Result<(ProbeErrors, Work), String> {
    if crate::study::m5flow() && paths.set.paths.len() > 1 {
        return probe_mean(paths, reference, pilot, k);
    }
    let path = paths.set.paths.first().ok_or("a probe without its path")?;
    crate::selk::dump_paths(paths, "probe");
    let ((r, w1), (c, w2)) = if std::env::var("ZLC_YJOIN").is_ok() {
        let (a, b) = rayon::join(|| run_fixed(paths, path, reference, true, k), || run_fixed(paths, path, pilot, false, k));
        (a?, b?)
    } else {
        (run_fixed(paths, path, reference, true, k)?, run_fixed(paths, path, pilot, false, k)?)
    };
    if crate::study::diag() {
        eprintln!("DIAGPROBE windows {:?}; ref rows Some {:?} 2h {:?}; pilot rows {:?} 2h {:?}; path nodes {} t {:?}", paths.windows, r.rows.iter().map(|x| x.is_some()).collect::<Vec<_>>(), r.rows_2h.iter().map(|x| x.is_some()).collect::<Vec<_>>(), c.rows.iter().map(|x| x.is_some()).collect::<Vec<_>>(), c.rows_2h.iter().map(|x| x.is_some()).collect::<Vec<_>>(), path.nodes.len(), (path.nodes.first().map(|n| n.0), path.nodes.last().map(|n| n.0)));
    }
    let mut e = ProbeErrors::default();
    let order = |a: f64, b: f64, c: f64| crate::study::node_error(a, b, c).0;
    for wi in 0..paths.windows.len() {
        let rows = |cm: &PathModel, x: usize| -> Option<Vec<f64>> {
            match x {
                0 => cm.rows[wi].as_ref().map(|z| z[2].clone()),
                1 => cm.rows_2h[wi].clone(),
                2 => cm.rows_4h[wi].clone(),
                _ => cm.rows_sub[wi].clone(),
            }
        };
        let diff = |x: usize| -> Option<Vec<f64>> { Some(difference(&rows(&c, x)?, &rows(&r, x)?)) };
        if crate::study::diag() {
            let mx = |v: &Option<Vec<f64>>| v.as_ref().map(|v| v.iter().fold(0.0f64, |m, x| m.max(x.abs())));
            eprintln!("DIAGPROBEA window {wi}: max|A| V {:?} V2 {:?} V4 {:?} VF {:?}; ref rows V {:?}; reads ref V {} cand V {}", mx(&diff(0)), mx(&diff(1)), mx(&diff(2)), mx(&diff(3)), rows(&r, 0).map(|v| v.iter().take(8).map(|x| format!("{x:.4}")).collect::<Vec<_>>()), r.rows.len(), c.rows.len());
        }
        // LIMIT-M4 (ZLC_M4PROBEWIN): a window the 2h variant holds no read of is booked as the verdict books it
        // (`Y4=edge`): its node error not measured, the read itself whole.
        if crate::study::m4probewin() && crate::study::y4("edge") && diff(1).is_none() {
            if let Some(a) = diff(0) {
                let whole = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                e.diff[0] = e.diff[0].max(whole);
                e.nodes[0] = e.nodes[0].max(whole);
            }
        }
        if let (Some(a), Some(b)) = (diff(0), diff(1)) {
            e.diff[0] = e.diff[0].max(a.iter().fold(0.0f64, |m, x| m.max(x.abs())));
            let nodes = match diff(2) {
                Some(c4) => a.iter().zip(&b).zip(&c4).map(|((x, y), z)| order(*x, *y, *z)).fold(0.0, f64::max),
                None => row_gap(&a, &b),
            };
            e.nodes[0] = e.nodes[0].max(nodes);
            if let Some(f) = diff(3) {
                e.steps[0] = e.steps[0].max(a.iter().zip(&f).map(|(x, y)| richardson(x - y, 2.0, 2.0).abs()).fold(0.0, f64::max));
            }
        }
        let motion = |cm: &PathModel, x: usize| cm.motion[x].get(wi).copied().flatten();
        let (Some(rv), Some(cv)) = (motion(&r, 0), motion(&c, 0)) else { continue };
        let force_scale = rv[1..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let scale = [rv[0].abs(), force_scale, force_scale, force_scale];
        let d = |x: usize| -> Option<[f64; 4]> {
            let (cx, rx) = (motion(&c, x)?, motion(&r, x)?);
            Some(std::array::from_fn(|i| cx[i] - rx[i]))
        };
        let a = [cv[0] - rv[0], cv[1] - rv[1], cv[2] - rv[2], cv[3] - rv[3]];
        for i in 0..4 {
            if !(scale[i] > 0.0) {
                continue;
            }
            e.diff[1] = e.diff[1].max(a[i].abs() / scale[i]);
            if let Some(b) = d(1) {
                let nodes = match d(2) {
                    Some(c4) => order(a[i], b[i], c4[i]),
                    None => (a[i] - b[i]).abs(),
                };
                e.nodes[1] = e.nodes[1].max(nodes / scale[i]);
            }
            if let Some(f) = d(3) {
                e.steps[1] = e.steps[1].max(richardson(a[i] - f[i], 2.0, 2.0).abs() / scale[i]);
            }
        }
    }
    Ok((e, w1 + w2))
}

/// LIMIT-M5 (ZLC_M5FLOW): the probe on every start path, read as the verdict reads -- per window and variant the mean
/// over the paths of the model's difference (the verdict's reading is the paths' mean, U1), its node error the two-pass
/// difference of those means (h, 2h; 4h for the order), its sub-steps' likewise; a window or variant is read over the
/// paths that hold the variant's h read, and taken only where every one of them holds this variant too (else not read,
/// booked as `probe` books a missing 2h variant). The paths walked one after another, each on the whole pool (`run_fixed`),
/// summed in their order: the same numbers on any thread count.
fn probe_mean(paths: &Paths, reference: &Model, pilot: &Model, k: usize) -> Result<(ProbeErrors, Work), String> {
    crate::selk::dump_paths(paths, "probe");
    let mut work = Work::default();
    let mut pairs: Vec<(PathModel, PathModel)> = Vec::with_capacity(paths.set.paths.len());
    for path in &paths.set.paths {
        if path.nodes.is_empty() {
            continue;
        }
        let ((r, w1), (c, w2)) = if std::env::var("ZLC_YJOIN").is_ok() {
            let (a, b) = rayon::join(|| run_fixed(paths, path, reference, true, k), || run_fixed(paths, path, pilot, false, k));
            (a?, b?)
        } else {
            (run_fixed(paths, path, reference, true, k)?, run_fixed(paths, path, pilot, false, k)?)
        };
        work += w1 + w2;
        pairs.push((r, c));
    }
    if pairs.is_empty() {
        return Err("a probe without its paths".into());
    }
    let mut e = ProbeErrors::default();
    let order = |a: f64, b: f64, c: f64| crate::study::node_error(a, b, c).0;
    let rows = |cm: &PathModel, wi: usize, x: usize| -> Option<Vec<f64>> {
        match x {
            0 => cm.rows[wi].as_ref().map(|z| z[2].clone()),
            1 => cm.rows_2h[wi].clone(),
            2 => cm.rows_4h[wi].clone(),
            _ => cm.rows_sub[wi].clone(),
        }
    };
    let motion = |cm: &PathModel, wi: usize, x: usize| cm.motion[x].get(wi).copied().flatten();
    for wi in 0..paths.windows.len() {
        // The paths that read this window at h on both models.
        let held: Vec<&(PathModel, PathModel)> = pairs.iter().filter(|(r, c)| rows(r, wi, 0).is_some() && rows(c, wi, 0).is_some()).collect();
        let diff = |x: usize| -> Option<Vec<f64>> {
            if held.is_empty() {
                return None;
            }
            let mut sum: Option<Vec<f64>> = None;
            for (r, c) in &held {
                let d = difference(&rows(c, wi, x)?, &rows(r, wi, x)?);
                match sum.as_mut() {
                    None => sum = Some(d),
                    Some(s) => {
                        if s.len() != d.len() {
                            return None;
                        }
                        for (a, b) in s.iter_mut().zip(&d) {
                            *a += b;
                        }
                    }
                }
            }
            let n = held.len() as f64;
            sum.map(|v| v.into_iter().map(|x| x / n).collect())
        };
        if crate::study::m4probewin() && crate::study::y4("edge") && diff(1).is_none() {
            if let Some(a) = diff(0) {
                let whole = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                e.diff[0] = e.diff[0].max(whole);
                e.nodes[0] = e.nodes[0].max(whole);
            }
        }
        if let (Some(a), Some(b)) = (diff(0), diff(1)) {
            e.diff[0] = e.diff[0].max(a.iter().fold(0.0f64, |m, x| m.max(x.abs())));
            let nodes = match diff(2) {
                Some(c4) => a.iter().zip(&b).zip(&c4).map(|((x, y), z)| order(*x, *y, *z)).fold(0.0, f64::max),
                None => row_gap(&a, &b),
            };
            e.nodes[0] = e.nodes[0].max(nodes);
            if let Some(f) = diff(3) {
                e.steps[0] = e.steps[0].max(a.iter().zip(&f).map(|(x, y)| richardson(x - y, 2.0, 2.0).abs()).fold(0.0, f64::max));
            }
        }
        // The rate and force: the paths' means likewise, relative to the reference's mean scale.
        let mheld: Vec<&(PathModel, PathModel)> = pairs.iter().filter(|(r, c)| motion(r, wi, 0).is_some() && motion(c, wi, 0).is_some()).collect();
        if mheld.is_empty() {
            continue;
        }
        let n = mheld.len() as f64;
        let mut rv = [0.0f64; 4];
        for (r, _) in &mheld {
            let v = motion(r, wi, 0).expect("held");
            for i in 0..4 {
                rv[i] += v[i] / n;
            }
        }
        let d = |x: usize| -> Option<[f64; 4]> {
            let mut s = [0.0f64; 4];
            for (r, c) in &mheld {
                let (cx, rx) = (motion(c, wi, x)?, motion(r, wi, x)?);
                for i in 0..4 {
                    s[i] += (cx[i] - rx[i]) / n;
                }
            }
            Some(s)
        };
        let force_scale = rv[1..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let scale = [rv[0].abs(), force_scale, force_scale, force_scale];
        let Some(a) = d(0) else { continue };
        for i in 0..4 {
            if !(scale[i] > 0.0) {
                continue;
            }
            e.diff[1] = e.diff[1].max(a[i].abs() / scale[i]);
            if let Some(b) = d(1) {
                let nodes = match d(2) {
                    Some(c4) => order(a[i], b[i], c4[i]),
                    None => (a[i] - b[i]).abs(),
                };
                e.nodes[1] = e.nodes[1].max(nodes / scale[i]);
            }
            if let Some(f) = d(3) {
                e.steps[1] = e.steps[1].max(richardson(a[i] - f[i], 2.0, 2.0).abs() / scale[i]);
            }
        }
    }
    Ok((e, work))
}

/// LIMIT-G round 5 research: X¹'s two-level estimate at the probe -- the pilot-against-reference rate and force walked
/// as they are and again with no order solved (`study::FORCE_FROZEN`), their largest change relative to the force's
/// scale (the rate's to its own), as `probe` reads e_nodes[1]; and the rows' likewise.
pub(crate) fn probe_orders(paths: &Paths, reference: &Model, pilot: &Model, k: usize) -> Result<([f64; 2], Work), String> {
    let path = paths.set.paths.first().ok_or("a probe without its path")?;
    crate::selk::dump_paths(paths, "porders");
    crate::study::FORCE_ORDERS.store(true, std::sync::atomic::Ordering::Relaxed);
    if crate::study::xsame() {
        crate::study::FORCE_KAF.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let yjoin = std::env::var("ZLC_YJOIN").is_ok();
    let pair = || -> Result<_, String> {
        if yjoin {
            let (a, b) = rayon::join(|| run_fixed(paths, path, reference, true, k), || run_fixed(paths, path, pilot, false, k));
            Ok((a?, b?))
        } else {
            Ok((run_fixed(paths, path, reference, true, k)?, run_fixed(paths, path, pilot, false, k)?))
        }
    };
    let solved = pair();
    crate::study::FORCE_ORDERS.store(false, std::sync::atomic::Ordering::Relaxed);
    crate::study::FORCE_KAF.store(false, std::sync::atomic::Ordering::Relaxed);
    let ((r, w1), (c, w2)) = solved?;
    crate::study::FORCE_FROZEN.store(true, std::sync::atomic::Ordering::Relaxed);
    let frozen = pair();
    crate::study::FORCE_FROZEN.store(false, std::sync::atomic::Ordering::Relaxed);
    let ((rf, w3), (cf, w4)) = frozen?;
    let mut e = [0.0f64; 2];
    for wi in 0..paths.windows.len() {
        let rows = |cm: &PathModel| cm.rows[wi].as_ref().map(|z| z[2].clone());
        if let (Some(a), Some(b), Some(fa), Some(fb)) = (rows(&c), rows(&r), rows(&cf), rows(&rf)) {
            let d1 = difference(&a, &b);
            let d0 = difference(&fa, &fb);
            e[0] = e[0].max(d1.iter().zip(&d0).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max));
        }
        let motion = |cm: &PathModel| cm.motion[0].get(wi).copied().flatten();
        let (Some(rv), Some(cv), Some(rvf), Some(cvf)) = (motion(&r), motion(&c), motion(&rf), motion(&cf)) else { continue };
        let force_scale = rv[1..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let scale = [rv[0].abs(), force_scale, force_scale, force_scale];
        for i in 0..4 {
            if scale[i] > 0.0 {
                e[1] = e[1].max(((cv[i] - rv[i]) - (cvf[i] - rvf[i])).abs() / scale[i]);
            }
        }
    }
    Ok((e, w1 + w2 + w3 + w4))
}

/// The lattice rounding of a window (relative): the largest accumulated rounding of the given variants' reads in it
/// (spec §7.4 "同窗格子舍入"); 0 where the window holds none.
fn window_round(reads: &[&[(usize, Read)]], w: (f64, f64)) -> f64 {
    reads.iter().flat_map(|r| r.iter()).map(|(_, r)| r).filter(|r| inside(r.t, w)).map(|r| r.round).fold(0.0, f64::max)
}

/// The landing nodes marked before the scan (§12): per window the node nearest its drawn time and the next one.
pub(crate) fn marked(paths: &Paths, path: &Path) -> Vec<usize> {
    let mut out = Vec::new();
    if crate::study::noland() {
        return out;
    }
    for (wi, _) in paths.windows.iter().enumerate() {
        if let Some((i, j)) = landed::drawn(paths, path, wi) {
            out.push(i);
            out.extend(j);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The cut's inputs at one node (§4.3): the ground-like pairs' |μ| ascending, the populations' largest |μ| (the
/// floor) and the optical gap.
struct CutInputs {
    moduli: Vec<f64>,
    floor: f64,
    gap: f64,
}

impl CutInputs {
    /// A sector's μ part's (`Sector::spectrum`, the pre-scan's).
    fn of(spectrum: &Spectrum) -> CutInputs {
        CutInputs::of_places(spectrum.pairs(), &spectrum.mu, &spectrum.ground_like)
    }

    /// The places' (a, b), their μ and which are ground-like (a spectrum's, or a whole sector's at hand).
    fn of_places(pairs: &[(usize, usize)], mu: &[C64], ground_like: &[bool]) -> CutInputs {
        let (order, moduli) = ground_order(mu, ground_like);
        let floor = order.iter().filter(|&&i| pairs[i].0 == pairs[i].1).map(|&i| mu[i].abs()).fold(0.0, f64::max);
        let gap = (0..mu.len()).filter(|&i| !ground_like[i]).map(|i| mu[i].abs()).fold(f64::INFINITY, f64::min);
        CutInputs { moduli, floor, gap }
    }
}

/// The majority over the pre-scan's nodes of their cuts above `above` pairs (P0's with 0; §9.10's `cut_above`); none
/// where every node's P holds all its ground-like pairs already.
fn majority_above(inputs: &[CutInputs], above: usize) -> Option<usize> {
    let cuts: Vec<usize> = inputs.iter().filter_map(|c| cut(&c.moduli, c.floor, c.gap, above)).collect();
    (!cuts.is_empty()).then(|| majority(&cuts))
}

/// P0 (§9.2): the cut's inputs at every `CUT_EVERY`-th node from node `from` on (0, or an extension's first new node),
/// on the reference `cuts` (its ground refinement): the slow set every model takes on the path (the prototype's,
/// impl-s paths.rs l.986–988 "the same for every model judged on the path", select.rs l.866–867).
/// Work: per such node the point node, the block decomposition with the refinement, and the sector's μ part
/// (`Sector::spectrum`, no C). Err where a node cannot be made.
fn pre_scan(path: &Path, reference: &Model, from: usize) -> Result<(Vec<CutInputs>, Work), String> {
    let mut work = Work::default();
    let mut cuts = Vec::new();
    let making = site_making(reference, true);
    for &(t, r, kappa) in path.nodes.iter().enumerate().filter(|(i, _)| *i >= from && i % CUT_EVERY == 0).map(|(_, n)| n) {
        let node = reference.point_node(r, kappa, t, site::BARE)?;
        work += node.work();
        let (spectrum, w) = node_spectrum(&node, &making)?;
        work += w;
        cuts.push(CutInputs::of(&spectrum));
    }
    Ok((cuts, work))
}

/// A model's making (`site::Making`).
fn site_making(model: &Model, reference: bool) -> site::Making<'_> {
    let blocks = &model.structure().blocks;
    // LIMIT-Y6 research (ZLC_Y6=splitsite): a split model of one exact block closed on its parts.
    let blocks: &[Vec<usize>] = if crate::study::y6("splitsite") && model.split().split && blocks.len() == 1 && model.split().parts.len() == 1 { &model.split().parts[0] } else { blocks };
    let states = &model.retained().states;
    site::Making {
        blocks,
        ground: reference.then(|| blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < motion_atom::GROUND).count()).collect()),
        hbar_over_mass: model.scene().hbar_over_mass(),
        p_states: states,
        q_states: &model.fold_plan().q,
    }
}

/// A node's Ĝ(t) decomposition (refined where the making says) and its sector. Work: counted.
fn node_sector(node: &Node, making: &site::Making<'_>) -> Result<(Sector, Work), String> {
    let (eig, work) = node_eig(node, making)?;
    let (sector, w) = Sector::of(node, &eig, node.t)?;
    Ok((sector, work + w))
}

/// A node's Ĝ(t) decomposition (refined where the making says) and its sector's μ part (the pre-scan's). Work:
/// counted.
fn node_spectrum(node: &Node, making: &site::Making<'_>) -> Result<(Spectrum, Work), String> {
    let (eig, work) = node_eig(node, making)?;
    let (spectrum, w) = Sector::spectrum(node, &eig, node.t)?;
    Ok((spectrum, work + w))
}

/// A node's Ĝ(t) decomposition, refined where the making says. Work: counted.
fn node_eig(node: &Node, making: &site::Making<'_>) -> Result<(motion_model::BlockEig, Work), String> {
    let n = node.dimension();
    let (g0, _) = motion_model::riccati::generator_at(node, node.t);
    let mut work = Work(motion_core::COMPLEX * (node.beats().len() * n * n) as f64);
    let (mut eig, w) = decompose(&g0, making.blocks).map_err(|e| format!("the block decomposition did not converge ({e:?})"))?;
    work += w;
    if let Some(ground) = &making.ground {
        work += refine_ground(&mut eig, &g0, ground).map_err(|e| format!("the ground refinement did not converge ({e:?})"))?;
    }
    Ok((eig, work))
}

/// The rescan's merge (§9.10): what the first scan left before the entry, the rescan's from it on.
fn merge(old: Scanned, new: Scanned, entry: &[(usize, Vec<C64>); VARIANTS], window: u64) -> Scanned {
    let from = entry[V].0;
    let mut reads: [Vec<(usize, Read)>; VARIANTS] = Default::default();
    for (v, (o, n)) in old.reads.into_iter().zip(new.reads).enumerate() {
        reads[v] = o.into_iter().filter(|(i, _)| *i < entry[v].0).chain(n).collect();
    }
    let mut entries = new.entries;
    for (id, e) in old.entries.into_iter().filter(|(id, _)| *id < window) {
        entries.insert(id, e);
    }
    let mut separated = old.separated;
    separated.retain(|&i, _| i < from);
    separated.extend(new.separated);
    let mut slow_k = old.slow_k;
    slow_k.retain(|&i, _| i < from);
    slow_k.extend(new.slow_k);
    let mut checked = old.checked;
    checked.retain(|&i, _| i < from);
    checked.extend(new.checked);
    let mut maps = old.maps;
    let shift = maps.append(new.maps);
    Scanned {
        reads,
        records: old.records.into_iter().filter(|(i, _)| *i < from).chain(new.records.into_iter().map(|(i, r)| (i, r.moved(shift)))).collect(),
        maps,
        checks: old.checks.into_iter().filter(|c| c.node < from).chain(new.checks).collect(),
        landed: old.landed.into_iter().filter(|l| l.node < from).chain(new.landed).collect(),
        entries,
        separated,
        slow_k,
        checked,
        e_fibre: old.e_fibre.max(new.e_fibre),
        start: old.start,
        memory: old.memory.max(new.memory),
        work: old.work + new.work,
        bridge: None,
        pending_in: None,
        stations: new.stations,
    }
}

/// One model along one path on the slow set of `k` ground-like pairs, P not grown (the probe's, `probe`): the scan,
/// P3 and the windows' parts (P4 but the landings). Work: counted.
fn run_fixed(paths: &Paths, path: &Path, model: &Model, reference: bool, k: usize) -> Result<(PathModel, Work), String> {
    if path.nodes.is_empty() {
        return Err("a path without nodes".into());
    }
    let landing = marked(paths, path);
    // One job at a time on the pool (the probe): the pool's every thread its Sites' width.
    let s = scan(paths, path, model, reference, k, false, false, paths.substeps.max(1), 0, Begin::Scout(path.ground.clone()), &landing, None, &Width::fixed(rayon::current_num_threads()))?;
    if crate::study::diag() {
        let rv = &s.reads[V];
        let show: Vec<String> = rv.iter().map(|(i, r)| format!("n{i} t{:.2} r7 {:.6} r3 {:.6}", r.t, r.rows.get(7).copied().unwrap_or(0.0), r.rows.get(3).copied().unwrap_or(0.0))).collect();
        eprintln!("DIAGRUNFIXED model states {} reference {} k {} start {} reads/variant {:?} separated {:?} V reads {:?}", model.retained().states.len(), reference, k, s.start, s.reads.iter().map(|r| r.len()).collect::<Vec<_>>(), s.separated.values().filter(|&&x| x).count(), show);
    }
    let mut pw = PathWalk { s, inputs: Vec::new(), k, whole: false, coarse: false, nodes: path.nodes.len(), start: path.start, work: Work::default(), sweep: None };
    finish(paths, path, model, &mut pw)
}

/// The Sites a path job makes at once (§9.7, the scan's pipeline reach): the pool's threads over the path jobs still
/// advancing, one at least, read again at every hand-out -- a job done leaves its threads to the ones still walking.
/// The scan's result does not depend on it (its work booked in node order).
pub(crate) struct Width {
    threads: usize,
    advancing: std::sync::atomic::AtomicUsize,
}

impl Width {
    /// A width that stays `width` (one job at a time, or a test's).
    pub(crate) fn fixed(width: usize) -> Width {
        Width { threads: width, advancing: std::sync::atomic::AtomicUsize::new(1) }
    }
    /// The pool's threads over `advancing` jobs.
    fn shared(advancing: usize) -> Width {
        Width { threads: rayon::current_num_threads(), advancing: std::sync::atomic::AtomicUsize::new(advancing.max(1)) }
    }
    /// The width now.
    pub(crate) fn now(&self) -> usize {
        static MUL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let mul = *MUL.get_or_init(|| std::env::var("ZLC_WIDTH_MUL").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
        mul * self.threads.div_ceil(self.advancing.load(std::sync::atomic::Ordering::Relaxed).max(1)).max(1)
    }
    /// An advancing job done.
    fn done(&self) {
        let _ = self.advancing.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| Some(n.saturating_sub(1).max(1)));
    }
}

/// One model's walk of one path as it stands (spec §6, §9.2): the scan, the cut's pre-scan inputs, P, the path's
/// node count, and the work so far -- what an extension goes on from. Let go once the paths are final.
pub(crate) struct PathWalk {
    s: Scanned,
    inputs: Vec<CutInputs>,
    k: usize,
    whole: bool,
    coarse: bool,
    nodes: usize,
    /// The path's start (µs): a run's-end segment whose start moved is walked whole again (spec §9.1).
    start: f64,
    work: Work,
    /// P3's sweeps on the scan's records as they stand, kept while the scan does not change (the coordinator's ruling
    /// of 2026-11-25, round 17 supplement 3: what was computed is not computed again; P4 reads the windows anew).
    sweep: Option<std::sync::Arc<record::Sweep>>,
}

/// P2 (§9.2, §9.10) on a scan: grow P from the earliest unusable window's entry by the cut above it (`cut_above`: the
/// same rule over the larger cuts, the majority), the whole sector once P holds every ground-like pair; bounded by
/// their count. The densities first (`slow_set::left`: h halved by the caller where the h side holds the excursion,
/// else P grown at that window), then the structure's accounts. Work: the rescans', in the scan's.
fn settle(paths: &Paths, path: &Path, model: &Model, reference: bool, landing: &[usize], pw: &mut PathWalk, width: &Width) -> Result<(), String> {
    if crate::study::direct() && reference {
        pw.coarse = false;
        return Ok(());
    }
    let base = paths.substeps.max(1);
    let inputs = &pw.inputs;
    let grows = |k: usize| majority_above(inputs, k).is_some();
    let at_of = |s: &Scanned| -> Option<Option<Option<usize>>> {
        match slow_set::left(paths, s) {
            Some(slow_set::Left::H) => None,
            Some(slow_set::Left::P(wi)) => Some(Some(slow_set::usable(paths, path, s).map_or(Some(wi), |u| u.map(|x| x.min(wi))))),
            None => Some(slow_set::usable(paths, path, s)),
        }
    };
    let mut next = at_of(&pw.s);
    // LIMIT-M5 (with ZLC_Y7=nodegap): the prototype stops before a node that does not separate without asking whether a
    // larger cut would (it cannot walk a node on the whole sector); the product's Site asks it. So where P would grow,
    // the stretch is scanned again at the same P on the product first (`scanp::FORCE_PRODUCT`): a node no larger cut
    // separates is walked there on the whole sector and the scan goes on; only where it stops at the same place again
    // (a larger cut separates) does P grow, as before. Once per window the scan grows P from (LIMIT-M5's first try
    // counted the nodes checked instead, and on tilt0 seed 7 rescanned one window seven times without end).
    let same_first = crate::study::y7("nodegap");
    let mut tried_same: Vec<Option<usize>> = Vec::new();
    while let Some(Some(at)) = next {
        let old_k = (pw.k, pw.whole);
        let same = same_first && !pw.whole && !tried_same.contains(&at);
        if same {
            tried_same.push(at);
        } else if let Some(above) = majority_above(inputs, pw.k) {
            pw.k = above;
        } else if !pw.whole {
            pw.whole = true;
        } else {
            break;
        }
        let (k, whole) = (pw.k, pw.whole);
        motion_core::trace::line("select", || {
            let from = at.map_or("the path's start".to_string(), |wi| format!("window {wi}"));
            format!("P grown on walk {} ({}), {}: {} → {}, from {from}", path.walk, if path.late { "run's end" } else { "start" }, if reference { "reference" } else { "model" }, old_k.0, if whole { "the whole sector".to_string() } else { k.to_string() })
        });
        let entry = at.and_then(|wi| pw.s.entries.get(&paths.window_ids[wi])?.iter().cloned().collect::<Option<Vec<_>>>().map(|e| (paths.window_ids[wi], e)));
        let s = std::mem::replace(&mut pw.s, empty_scan());
        pw.sweep = None;
        pw.s = match entry {
            Some((id, e)) if e[V].0 > 0 => {
                let e: [(usize, Vec<C64>); VARIANTS] = e.try_into().expect("one per variant");
                let from = e[V].0;
                // LIMIT-Y2 (ZLC_YBRIDGE): the bridge's node before the entry made on the slow set its record stands on
                // (the scan that made the records before the entry: P may have grown several times from one window,
                // the records before it all from the first scan), not the last scan's.
                let bridge_k = if std::env::var("ZLC_YBRIDGE").is_ok() && from > 0 {
                    match s.slow_k.get(&(from - 1)) {
                        Some(Some(kb)) => (*kb, false),
                        Some(None) => (old_k.0, true),
                        None => old_k,
                    }
                } else {
                    old_k
                };
                if std::env::var("ZLC_YBRIDGE").is_ok() && bridge_k != old_k {
                    eprintln!("YBRIDGE walk {} entry {from}: the bridge on the records' slow set {:?}, not the last scan's {:?}", path.walk, bridge_k, old_k);
                }
                let new = scan(paths, path, model, reference, k, whole, grows(k), base, from, Begin::Entry(e.clone()), landing, Some(bridge_k), width)?;
                let bridge = new.bridge.clone();
                let mut s = merge(s, new, &e, id);
                if let Some((hand, u_in)) = bridge {
                    if s.records.iter().any(|(i, _)| *i + 1 == from) {
                        let hand = s.maps.put(&hand);
                        if let Some((_, r)) = s.records.iter_mut().rev().find(|(i, _)| *i + 1 == from) {
                            r.hand = Some(hand);
                        }
                    }
                    if s.records.iter().any(|(i, _)| *i == from) {
                        let u_in = s.maps.put(&u_in);
                        if let Some((_, r)) = s.records.iter_mut().find(|(i, _)| *i == from) {
                            r.u_in = Some(u_in);
                        }
                    }
                }
                s
            }
            _ => {
                crate::selk::scanp::FORCE_PRODUCT.with(|f| f.set(same));
                let new = scan(paths, path, model, reference, k, whole, grows(k), base, 0, Begin::Scout(path.ground.clone()), landing, None, width);
                crate::selk::scanp::FORCE_PRODUCT.with(|f| f.set(false));
                let new = new?;
                Scanned { work: s.work + new.work, ..new }
            }
        };
        next = at_of(&pw.s);
    }
    pw.coarse = next.is_none();
    Ok(())
}

/// A scan holding nothing (a placeholder while P2 takes the scan apart).
fn empty_scan() -> Scanned {
    Scanned {
        reads: Default::default(),
        records: Vec::new(),
        maps: Maps::default(),
        checks: Vec::new(),
        landed: Vec::new(),
        entries: BTreeMap::new(),
        separated: BTreeMap::new(),
        slow_k: BTreeMap::new(),
        checked: BTreeMap::new(),
        bridge: None,
        e_fibre: 0.0,
        start: 0,
        memory: 0.0,
        work: Work::default(),
        pending_in: None,
        stations: Default::default(),
    }
}

/// P0–P2 of one model along one path (spec §9.2). Work: counted, in the walk.
fn walk_path(paths: &Paths, path: &Path, model: &Model, reference: bool, cuts: &Model, width: &Width) -> Result<PathWalk, String> {
    walk_path_at(paths, path, model, reference, cuts, None, width)
}

/// `walk_path` from P0's majority on the reference `cuts` (every model's slow set on the path, `pre_scan`), or from
/// `cut` (a test's stand-in for a majority other than the path's own); P grows along the reference's cuts (§9.10).
fn walk_path_at(paths: &Paths, path: &Path, model: &Model, reference: bool, cuts: &Model, cut: Option<usize>, width: &Width) -> Result<PathWalk, String> {
    if path.nodes.is_empty() {
        return Err("a path without nodes".into());
    }
    let landing = marked(paths, path);
    let (inputs, work) = pre_scan(path, cuts, 0)?;
    let k = match cut {
        Some(k) => k,
        None => majority_above(&inputs, 0).ok_or("no cut at the path's nodes")?,
    };
    let s = scan(paths, path, model, reference, k, false, majority_above(&inputs, k).is_some(), paths.substeps.max(1), 0, Begin::Scout(path.ground.clone()), &landing, None, width)?;
    let mut pw = PathWalk { s, inputs, k, whole: false, coarse: false, nodes: path.nodes.len(), start: path.start, work, sweep: None };
    settle(paths, path, model, reference, &landing, &mut pw, width)?;
    Ok(pw)
}

/// An extension of a walked path (spec §6, the coordinator's rulings of 2026-11-25, round 12): `path` the longer path,
/// its first nodes the walked path's but its last (made again with its new neighbour). The pre-scan on the new nodes
/// alone, P as it stood (k_P not taken again: the new windows go through P2); each variant on from its last station
/// before the old last node (`Scanned::stations`), the Sites from the earliest station made again (the same as before
/// but the old last node's, which now has its next neighbour), the reads, records, checks and landings past each
/// station dropped and read again; then P2 over every window. Where a station is missing the path is walked whole
/// again. Precondition: `path` the walked path extended along its walk. Work: the new nodes' and the stretches' again,
/// counted (the latter in `again` too).
fn extend_path(paths: &Paths, path: &Path, model: &Model, reference: bool, cuts: &Model, mut pw: PathWalk, width: &Width) -> Result<PathWalk, String> {
    if path.nodes.len() <= pw.nodes {
        // Nothing new on this path (its walk ends here, or only the windows moved): P2 over the windows as they are now.
        let landing = marked(paths, path);
        settle(paths, path, model, reference, &landing, &mut pw, width)?;
        return Ok(pw);
    }
    let Some(stations) = pw.s.stations.iter().cloned().collect::<Option<Vec<Station>>>() else {
        return walk_path(paths, path, model, reference, cuts, width);
    };
    let stations: [Station; VARIANTS] = stations.try_into().expect("one per variant");
    let landing = marked(paths, path);
    let (more, w) = pre_scan(path, cuts, pw.nodes)?;
    pw.inputs.extend(more);
    pw.work += w;
    let from = stations.iter().map(|s| s.at).min().expect("variants");
    let mut old = std::mem::replace(&mut pw.s, empty_scan());
    // Drop what each variant read past its station; V's record at its station loses its U_out and T (the next
    // stretch writes them).
    for v in 0..VARIANTS {
        let at = stations[v].at;
        old.reads[v].retain(|(i, _)| *i <= at);
        for e in old.entries.values_mut() {
            if e[v].as_ref().is_some_and(|(i, _)| *i > at) {
                e[v] = None;
            }
        }
    }
    let v_at = stations[V].at;
    old.records.retain(|(i, _)| *i <= v_at);
    old.checks.retain(|c| c.node <= v_at);
    old.landed.retain(|l| l.node <= v_at);
    let record = old.records.pop().filter(|(i, _)| *i == v_at).map(|(i, mut r)| {
        r.u_out = None;
        r.hand = None;
        (i, r)
    });
    let grows = majority_above(&pw.inputs, pw.k).is_some();
    let start = old.start;
    let new = scan(paths, path, model, reference, pw.k, pw.whole, grows, paths.substeps.max(1), from, Begin::Resume { stations, start, record, maps: std::mem::take(&mut old.maps) }, &landing, None, width)?;
    let mut entries = old.entries;
    for (id, e) in new.entries {
        let held = entries.entry(id).or_insert_with(Default::default);
        for v in 0..VARIANTS {
            if held[v].is_none() {
                held[v] = e[v].clone();
            }
        }
    }
    let keep = |m: BTreeMap<usize, bool>, n: BTreeMap<usize, bool>| -> BTreeMap<usize, bool> { m.into_iter().filter(|(i, _)| *i < from).chain(n).collect() };
    let mut reads = old.reads;
    for (r, n) in reads.iter_mut().zip(new.reads) {
        r.extend(n);
    }
    pw.sweep = None;
    pw.s = Scanned {
        reads,
        records: old.records.into_iter().chain(new.records).collect(),
        maps: new.maps,
        checks: old.checks.into_iter().chain(new.checks).collect(),
        landed: old.landed.into_iter().chain(new.landed).collect(),
        entries,
        separated: keep(old.separated, new.separated),
        slow_k: old.slow_k.into_iter().filter(|(i, _)| *i < from).chain(new.slow_k).collect(),
        checked: keep(old.checked, new.checked),
        bridge: None,
        e_fibre: old.e_fibre,
        start,
        memory: old.memory.max(new.memory),
        work: old.work + new.work,
        pending_in: None,
        stations: new.stations,
    };
    pw.nodes = path.nodes.len();
    settle(paths, path, model, reference, &landing, &mut pw, width)?;
    Ok(pw)
}

/// P3–P4 of a walked path (spec §9.2): the temperature's sweeps on the records and the windows' parts (the landings
/// but). Work: the sweeps', counted, beside the walk's.
fn finish(paths: &Paths, path: &Path, model: &Model, pw: &mut PathWalk) -> Result<(PathModel, Work), String> {
    let mut work = pw.work + pw.s.work;
    // P3: the temperature's sweeps on the records, once while the scan stands.
    let sweep = match &pw.sweep {
        Some(kept) => kept.clone(),
        None => {
            let records: Vec<&Record> = pw.s.records.iter().map(|(_, r)| r).collect();
            // LIMIT-K round 4 (ZLC_KREFNOJLIN): the reference's sweep without J_lin (its maps and sources let go), the
            // prototype's reference records' reading made on the product's own scan.
            let bare: Vec<Record> = if std::env::var("ZLC_KREFNOJLIN").is_ok() && model.retained().states.len() == motion_atom::STATES {
                records.iter().map(|r| Record { u_in: None, u_out: None, hand: None, force: Default::default(), source: Default::default(), ..(*r).clone() }).collect()
            } else {
                Vec::new()
            };
            let records: Vec<&Record> = if bare.is_empty() { records } else { bare.iter().collect() };
            let (made, w) = { let _gk = motion_core::kt::enter(motion_core::kt::SWEEP); record::sweep(&records, &pw.s.maps, model.scene().hbar_over_mass())? };
            work += w;
            let made = std::sync::Arc::new(made);
            pw.sweep = Some(made.clone());
            made
        }
    };
    let s = &pw.s;
    let coarse = pw.coarse;
    // P4: the windows.
    let c_hat = s.checks.iter().map(|c| c.ratio).fold(0.0, f64::max);
    let grown = 1.0 / (1.0 - c_hat.max(riccati::MAP_AGAIN));
    let nw = paths.windows.len();
    let mut pm = PathModel {
        rows: Vec::with_capacity(nw),
        rows_2h: Vec::with_capacity(nw),
        rows_4h: Vec::with_capacity(nw),
        rows_sub: Vec::with_capacity(nw),
        motion: Default::default(),
        round: Vec::with_capacity(nw),
        e_fold: Vec::with_capacity(nw),
        e_fibre: s.e_fibre,
        windows: Vec::with_capacity(nw),
        nodes: s_nodes(&pw.s, &sweep),
        nodes2: if y3_variants() { s_nodes_variant(&pw.s, &sweep, V2, model.scene().hbar_over_mass()) } else { Vec::new() },
        nodes4: if y3_variants() { s_nodes_variant(&pw.s, &sweep, V4, model.scene().hbar_over_mass()) } else { Vec::new() },
        memory: s.memory,
        coarse,
        work,
        slow_at: s.separated.iter().map(|(&i, &sep)| (i, (s.slow_k.get(&i).copied().flatten(), sep))).collect(),
        rho_at: s.reads[V].iter().filter_map(|(i, r)| Some((*i, r.rho.clone()?))).collect(),
        landed: s.landed.clone(),
    };
    for (wi, &win) in paths.windows.iter().enumerate() {
        let rows: Option<Vec<Vec<f64>>> = [N, A, V].iter().map(|&v| window_rows(&s.reads[v], win)).collect();
        let a1 = rows.as_ref().map_or(0.0, |z| row_gap(&z[1], &z[0]));
        pm.rows.push(rows.map(|z| [z[0].clone(), z[1].clone(), z[2].clone()]));
        pm.rows_2h.push(window_rows(&s.reads[V2], win));
        pm.rows_4h.push(window_rows(&s.reads[V4], win));
        pm.rows_sub.push(window_rows(&s.reads[VF], win));
        for (slot, &v) in [V, V2, V4, VF].iter().enumerate() {
            pm.motion[slot].push(window_motion(&s.reads[v], win));
        }
        pm.round.push(window_round(&[&s.reads[N], &s.reads[A], &s.reads[V]], win));
        // e_fold = max d_k/(1 − max(ĉ, MAP_AGAIN)) + e_solve·a₁ (§7.4).
        let inner: Vec<&Check> = s.checks.iter().filter(|c| inside(path.nodes[c.node].0, win)).collect();
        let d = inner.iter().map(|c| c.d).fold(0.0, f64::max);
        let solve = inner.iter().map(|c| c.solve).fold(0.0, f64::max);
        pm.e_fold.push(if c_hat < 1.0 { d * grown + solve * a1 } else { f64::INFINITY });
        // LIMIT-M3 (measurement only, ZLC_M3FOLDDIAG): e_fold's parts per path and window.
        if std::env::var_os("ZLC_M3FOLDDIAG").is_some() {
            eprintln!("M3FOLD states {} walk {} late {} window {wi} nodes {} d {d:.6e} solve {solve:.6e} a1 {a1:.6e} c_hat {c_hat:.6e} e_fold {:.6e}", model.retained().states.len(), path.walk, path.late as u8, inner.len(), pm.e_fold[wi]);
        }
        // The window's own place in `Paths::windows`: the conversions pair the reference's and a candidate's records
        // window by window by it (spec 17 §2).
        let mut ww = WalkWindow { window: wi, ..WalkWindow::default() };
        let mut count = 0.0;
        for (k, (i, r)) in s.records.iter().enumerate() {
            if !inside(r.t, win) {
                continue;
            }
            let read = s.reads[V].iter().find(|(j, _)| j == i).map(|(_, x)| x);
            ww.energy += r.energy;
            for a in 0..3 {
                ww.heating[a] += sweep.heating[k][a];
                ww.power[a] += sweep.power[k][a];
                ww.force[a] += r.mean_force[a];
                ww.velocity[a] += r.velocity[a];
                ww.trap_force[a] += r.trap_force[a];
            }
            if let Some(read) = read {
                if ww.rows.is_empty() {
                    ww.rows = vec![0.0; read.rows.len()];
                }
                for (o, x) in ww.rows.iter_mut().zip(&read.rows) {
                    *o += x;
                }
            }
            count += 1.0;
        }
        if count > 0.0 {
            ww.energy /= count;
            for a in 0..3 {
                ww.heating[a] /= count;
                ww.power[a] /= count;
                ww.heating_error[a] /= count;
                ww.force[a] /= count;
                ww.velocity[a] /= count;
                ww.trap_force[a] /= count;
            }
            for o in ww.rows.iter_mut() {
                *o /= count;
            }
            pm.windows.push(Some(ww));
        } else {
            pm.windows.push(None);
        }
    }
    Ok((pm, work))
}

/// Per node V recorded its energy rates (`Accounts::nodes`): the loss energy, H_a and W_a from the sweeps, F̄, v and the
/// trap's force.
fn s_nodes(s: &Scanned, sweep: &record::Sweep) -> Vec<WalkWindow> {
    // LIMIT-Z research (ZLC_RPDUMP): V's photon rate and rows at the node beside its energy rates.
    let dump = std::env::var("ZLC_RPDUMP").is_ok();
    let reads: std::collections::HashMap<usize, &Read> = if dump { s.reads[V].iter().map(|(i, r)| (*i, r)).collect() } else { Default::default() };
    s.records
        .iter()
        .enumerate()
        .map(|(k, (i, r))| WalkWindow {
            window: *i,
            energy: r.energy,
            heating: sweep.heating[k],
            power: sweep.power[k],
            force: r.mean_force,
            velocity: r.velocity,
            trap_force: r.trap_force,
            rate: reads.get(i).map_or(0.0, |x| x.rate),
            rows: reads.get(i).map_or_else(Vec::new, |x| x.rows.clone()),
            jlin: sweep.jlin.get(k).copied().unwrap_or_default(),
            jf: sweep.jf.get(k).copied().unwrap_or_default(),
            jlc: sweep.jlc.get(k).copied().unwrap_or_default(),
            ..WalkWindow::default()
        })
        .collect()
}

/// LIMIT-Y3 research: whether the loss's node error reads the variants' own walks (ZLC_Y3LOSSN=var).
pub(crate) fn y3_variants() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_Y3LOSSN").as_deref() == Ok("var"))
}

/// LIMIT-Y3 research (ZLC_Y3LOSSN=var): variant v's node samples -- at each node v stands at and V recorded, V's
/// sample with v's own F̄ (and so W_a = 2v_aF̄_a/k_B) and v's own D_loc in H_a (the J_lin part V's).
fn s_nodes_variant(s: &Scanned, sweep: &record::Sweep, v: usize, hm: f64) -> Vec<WalkWindow> {
    let at: std::collections::HashMap<usize, usize> = s.records.iter().enumerate().map(|(k, (i, _))| (*i, k)).collect();
    s.reads[v]
        .iter()
        .filter_map(|(i, read)| {
            let k = *at.get(i)?;
            let r = &s.records[k].1;
            let mut heating = sweep.heating[k];
            let mut power = [0.0; 3];
            for a in 0..3 {
                heating[a] += hm * 2.0 * (read.diffusion[a] - r.diffusion[a]) / motion_core::units::KT_PER_UK;
                power[a] = 2.0 * r.velocity[a] * read.force[a] / motion_core::units::KT_PER_UK;
            }
            Some(WalkWindow { window: *i, energy: r.energy, heating, power, force: read.force, velocity: r.velocity, trap_force: r.trap_force, ..WalkWindow::default() })
        })
        .collect()
}

/// The difference of two models' rows (candidate − reference).
fn difference(c: &[f64], r: &[f64]) -> Vec<f64> {
    c.iter().zip(r).map(|(a, b)| a - b).collect()
}

/// The reference and every candidate advanced along the paths (spec §9–§12, §13). Precondition: `models[0]` the
/// 32-state reference. Guarantee: every model on the same paths, nodes and readings; the parts booked per window;
/// bit-for-bit reproducible (parallel between the models and between paths, reduced in fixed order). Work: the
/// nodes', cells', folds' and solves' counted work.
pub fn run(paths: &Paths, models: &[&Model]) -> Result<(Accounts, Work), String> {
    // The models walked side by side (spec §9.8), collected in their order.
    let walked: Vec<Result<(ModelWalk, Work), String>> = models.par_iter().enumerate().map(|(m, model)| walk_model(paths, model, m == 0, models[0])).collect();
    let mut work = Work::default();
    let mut walks = Vec::with_capacity(models.len());
    for r in walked {
        let (w, wk) = r?;
        work += wk;
        walks.push(w);
    }
    let (accounts, wk) = combine(paths, models, walks)?;
    Ok((accounts, work + wk))
}

/// One model walked along every path, before the landings and the accounts (`run`'s first half; the selection keeps
/// the reference's and G's to combine with each candidate's in turn, spec 17 §4).
#[derive(Clone)]
pub(crate) struct ModelWalk {
    per_path: Vec<PathModel>,
}

impl ModelWalk {
    /// The walk's counted work.
    pub(crate) fn work(&self) -> Work {
        self.per_path.iter().map(|p| p.work).sum()
    }
}

/// One model along every path, parallel between paths, in path order. `reference`: the 32-state reference (its
/// ground refinement). Work: the paths', counted.
pub(crate) fn walk_model(paths: &Paths, model: &Model, reference: bool, cuts: &Model) -> Result<(ModelWalk, Work), String> {
    let (walk, _, work) = walk_kept(paths, model, reference, cuts, None)?;
    Ok((walk, work))
}

/// A model's walks of the paths kept for an extension (spec §6), path by path as `Paths::set` lists them. Let go once
/// the paths are final.
pub(crate) struct Kept {
    per_path: Vec<((u64, bool), PathWalk)>,
}

#[cfg(test)]
impl Kept {
    /// Per path its P (k_P) and its scan's last-station nodes.
    pub(crate) fn cuts(&self) -> Vec<usize> {
        self.per_path.iter().map(|(_, p)| p.k).collect()
    }
    /// The paths walked from P = `k` ground-like pairs instead of P0's majority (a test's stand-in for a majority
    /// that moves as the path grows), kept.
    pub(crate) fn walked_at(paths: &Paths, model: &Model, reference: bool, cuts: &Model, k: usize) -> Result<Kept, String> {
        let per_path = paths.set.paths.iter().map(|p| Ok(((p.walk, p.late), walk_path_at(paths, p, model, reference, cuts, Some(k), &Width::fixed(1))?))).collect::<Result<Vec<_>, String>>()?;
        Ok(Kept { per_path })
    }
    /// The paths walked one after another, each path's Sites `width` at once (a test's handle on the block's width).
    pub(crate) fn walked_with_width(paths: &Paths, model: &Model, reference: bool, cuts: &Model, width: usize) -> Result<ModelWalk, String> {
        let mut per_path = Vec::new();
        for p in &paths.set.paths {
            let pw = walk_path(paths, p, model, reference, cuts, &Width::fixed(width))?;
            let mut pw = pw;
            per_path.push(finish(paths, p, model, &mut pw)?.0);
        }
        Ok(ModelWalk { per_path })
    }
    /// Whether some path asks h halved.
    pub(crate) fn coarse(&self) -> bool {
        self.per_path.iter().any(|(_, p)| p.coarse)
    }
    /// Whether P2 finds every window of every path usable.
    pub(crate) fn usable(&self, paths: &Paths) -> bool {
        self.per_path.iter().zip(&paths.set.paths).all(|((_, p), path)| slow_set::usable(paths, path, &p.s).is_none())
    }
}

/// One model along every path, kept for an extension (spec §6): `walk_kept_many` of one model.
pub(crate) fn walk_kept(paths: &Paths, model: &Model, reference: bool, cuts: &Model, kept: Option<Kept>) -> Result<(ModelWalk, Kept, Work), String> {
    walk_kept_many(paths, cuts, vec![(model, reference, kept)]).pop().expect("one model")
}

/// Several models along every path, kept for an extension (spec §6): each path the kept walk of the same walk and
/// segment extended (`extend_path`) -- a run's end whose start moved with L walked whole again (§9.1: the replay's
/// state at the new T − L is not the model's own there) --, a new one walked (`walk_path`); then P3–P4 on each. One
/// job a model's path, handed to the pool first in first out in the given order (the coordinator's ruling of
/// 2026-11-25, round 17: the heavy jobs -- the reference's, given first -- taken first). Per model in its order, in
/// path order. Work: per model the paths' new work, counted (an extended path's what the extension added).
pub(crate) fn walk_kept_many(paths: &Paths, cuts: &Model, mut models: Vec<(&Model, bool, Option<Kept>)>) -> Vec<Result<(ModelWalk, Kept, Work), String>> {
    let np = paths.set.paths.len();
    for (m, _, _) in models.iter() {
        crate::study::register_waves(m);
    }
    let mut olds: Vec<BTreeMap<(u64, bool), PathWalk>> = Vec::with_capacity(models.len());
    let mut jobs: Vec<(usize, usize, Option<PathWalk>)> = Vec::with_capacity(models.len() * np);
    for (m, (_, _, kept)) in models.iter_mut().enumerate() {
        let mut old: BTreeMap<(u64, bool), PathWalk> = kept.take().map(|k| k.per_path.into_iter().collect()).unwrap_or_default();
        for (pi, p) in paths.set.paths.iter().enumerate() {
            jobs.push((m, pi, old.remove(&(p.walk, p.late))));
        }
        olds.push(old);
    }
    type Done = Result<(PathModel, PathWalk, Work), String>;
    let results: Vec<std::sync::Mutex<Option<Done>>> = (0..jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();
    // Each path's Sites made this many at once on the same pool: the threads the paths to advance leave -- a job
    // counts where its path has nodes to walk (new, longer, or its start moved), not one whose kept walk only takes P2
    // again (spec 16 §9.7, the coordinator's rulings of 2026-11-25, round 17 supplements 1–2) --, one at least, taken
    // again at every hand-out (`Width`: a job done leaves its threads to the ones still walking).
    let advances = |pi: usize, before: &Option<PathWalk>| {
        let path = &paths.set.paths[pi];
        before.as_ref().is_none_or(|b| b.start != path.start || path.nodes.len() > b.nodes)
    };
    let width = Width::shared(jobs.iter().filter(|(_, pi, before)| advances(*pi, before)).count());
    // LIMIT-Y5 research (ZLC_Y5=jobs): each job's start, end, thread CPU, pool thread and width.
    let y5_t0 = std::time::Instant::now();
    if crate::study::y5("jobs") {
        eprintln!("Y5WALK begin: {} jobs, advancing {}, pool threads {}, width {}, process CPU {:.3}", jobs.len(), jobs.iter().filter(|(_, pi, before)| advances(*pi, before)).count(), rayon::current_num_threads(), width.now(), crate::study::process_cpu());
    }
    // LIMIT-Y2 (ZLC_YALL): one OS thread a job (its scan's nodes made on the pool from outside it, its walk on its
    // own thread), so no job's walk waits under another's on a pool thread's stack (rayon's nested blocking).
    let one_job = |slot: usize, m: usize, pi: usize, before: Option<PathWalk>| {
        let (model, reference) = (models[m].0, models[m].1);
        let results = &results;
        let width = &width;
        let advancing = advances(pi, &before);
                let path = &paths.set.paths[pi];
                let run = || -> Done {
                    let had = before.as_ref().filter(|b| b.start == path.start).map_or(Work::default(), |b| b.work + b.s.work);
                    let pw = match before.filter(|b| b.start == path.start) {
                        Some(b) => extend_path(paths, path, model, reference, cuts, b, width)?,
                        None => walk_path(paths, path, model, reference, cuts, width)?,
                    };
                    let mut pw = pw;
                    let (pm, w) = finish(paths, path, model, &mut pw)?;
                    // What this call added: the walk's growth and the sweeps (made again on every finish).
                    Ok((pm, pw, Work(w.0 - had.0)))
                };
                let __tj = std::time::Instant::now();
                let (y5_s, y5_c, y5_th, y5_w) = (y5_t0.elapsed().as_secs_f64(), crate::study::thread_cpu(), rayon::current_thread_index(), width.now());
                let done = run();
                if crate::study::y5("jobs") {
                    eprintln!("Y5JOB model {m} path {pi} late {} advancing {advancing} start {y5_s:.3} end {:.3} thread_cpu {:.3} thread {:?} width {y5_w} nodes {}", path.late, y5_t0.elapsed().as_secs_f64(), crate::study::thread_cpu() - y5_c, y5_th, path.nodes.len());
                }
                if std::env::var("ZLC_PATHTIMES").is_ok() {
                    // LIMIT-G round 8 research: per job its wall and its thread's CPU, its work and its nodes.
                    if let Ok((_, pw, w)) = &done {
                        eprintln!("PATHTIME states {} path {} late {} nodes {} wall {:.3} work {:.4e} k {}", model.retained().states.len(), pi, path.late, pw.nodes, __tj.elapsed().as_secs_f64(), w.0, pw.k);
                    }
                }
                if advancing {
                    width.done();
                }
                *results[slot].lock().expect("a job's slot") = Some(done);
    };
    if std::env::var("ZLC_YALL").is_ok() {
        std::thread::scope(|ts| {
            for (slot, (m, pi, before)) in jobs.into_iter().enumerate() {
                let one_job = &one_job;
                ts.spawn(move || one_job(slot, m, pi, before));
            }
        });
    } else {
        rayon::scope_fifo(|scope| {
            for (slot, (m, pi, before)) in jobs.into_iter().enumerate() {
                let one_job = &one_job;
                scope.spawn_fifo(move |_| one_job(slot, m, pi, before));
            }
        });
    }
    let mut results = results.into_iter().map(|r| r.into_inner().expect("a job's slot").expect("every job ran"));
    let mut out = Vec::with_capacity(models.len());
    for old in olds {
        let mut walk = Vec::with_capacity(np);
        let mut keep = Vec::with_capacity(np);
        let mut work = Work::default();
        let mut failed = None;
        for p in &paths.set.paths {
            match results.next().expect("one a path") {
                Ok((pm, pw, w)) => {
                    work += w;
                    walk.push(pm);
                    keep.push(((p.walk, p.late), pw));
                }
                Err(e) => failed = failed.or(Some(e)),
            }
        }
        // The kept walks of paths not in this set stay kept (a start-segment walk leaves the run's ends for the next).
        keep.extend(old);
        out.push(match failed {
            Some(e) => Err(e),
            None => Ok((ModelWalk { per_path: walk }, Kept { per_path: keep }, work)),
        });
    }
    out
}

/// The landings and the accounts of walked models (`run`'s second half). Precondition: `walks[m]` of `models[m]`
/// on `paths`, `models[0]` the reference. Work: the landings' rebuilt nodes, counted.
pub(crate) fn combine(paths: &Paths, models: &[&Model], walks: Vec<ModelWalk>) -> Result<(Accounts, Work), String> {
    let np = paths.set.paths.len();
    let mut by_path: Vec<Vec<PathModel>> = (0..np).map(|_| Vec::with_capacity(models.len())).collect();
    for w in walks {
        for (pi, pm) in w.per_path.into_iter().enumerate() {
            by_path[pi].push(pm);
        }
    }
    let per_path: Vec<Result<(Vec<PathModel>, Work), String>> = paths
        .set
        .paths
        .par_iter()
        .zip(by_path.into_par_iter())
        .map(|(path, mut out)| {
            let seen: Vec<landed::Seen<'_>> = out.iter().map(|pm| landed::Seen { slow_at: &pm.slow_at, rho_at: &pm.rho_at, landed: &pm.landed }).collect();
            let (d, work) = landed::diffusions(paths, path, models, &seen)?;
            for (m, per_window) in d.into_iter().enumerate() {
                let hm = models[m].scene().hbar_over_mass();
                for (wi, x) in per_window.into_iter().enumerate() {
                    let Some((white, error)) = x else { continue };
                    let win = paths.windows[wi];
                    let inside_win = |node: &WalkWindow| inside(path.nodes[node.window].0, win);
                    let pm = &mut out[m];
                    for ww in pm.windows[wi].iter_mut().chain(pm.nodes.iter_mut().filter(|n| inside_win(n))).chain(pm.nodes2.iter_mut().filter(|n| inside_win(n))).chain(pm.nodes4.iter_mut().filter(|n| inside_win(n))) {
                        for a in 0..3 {
                            ww.heating[a] += hm * 2.0 * white[a] / motion_core::units::KT_PER_UK;
                            ww.heating_error[a] += hm * 2.0 * error[a] / motion_core::units::KT_PER_UK;
                        }
                    }
                }
            }
            Ok((out, work))
        })
        .collect();
    let mut work = Work::default();
    let mut all = Vec::with_capacity(per_path.len());
    let mut per_model = vec![Work::default(); models.len()];
    for r in per_path {
        let (pms, w) = r?;
        work += w;
        for (m, pm) in pms.iter().enumerate() {
            per_model[m] += pm.work;
        }
        all.push(pms);
    }
    let nw = paths.windows.len();
    let mut accounts = Accounts {
        models: Vec::with_capacity(models.len()),
        walks: Vec::new(),
        nodes: Vec::new(),
        nodes2: Vec::new(),
        nodes4: Vec::new(),
        paths: Some(paths.clone()),
        escape: 0.0,
        hbar_over_mass: models.first().map(|m| m.scene().hbar_over_mass()).unwrap_or(0.0),
        memory: 0.0,
        memories: vec![0.0; models.len()],
        coarse: all.iter().flatten().any(|pm| pm.coarse),
        work: per_model,
    };
    for (pi, pms) in all.iter().enumerate() {
        for (mi, pm) in pms.iter().enumerate() {
            accounts.memory = accounts.memory.max(pm.memory);
            accounts.memories[mi] = accounts.memories[mi].max(pm.memory);
            for w in pm.windows.iter().flatten() {
                accounts.walks.push(WalkWindow { path: pi, model: mi, ..w.clone() });
            }
            for w in &pm.nodes {
                accounts.nodes.push(WalkWindow { path: pi, model: mi, ..w.clone() });
            }
            for w in &pm.nodes2 {
                accounts.nodes2.push(WalkWindow { path: pi, model: mi, ..w.clone() });
            }
            for w in &pm.nodes4 {
                accounts.nodes4.push(WalkWindow { path: pi, model: mi, ..w.clone() });
            }
        }
    }
    // The escape value: the loss energy's far value, one for the scene.
    if let (Some(model), Some(path)) = (models.first(), paths.set.paths.first()) {
        if let Some(&(_, r, k)) = path.nodes.first() {
            let even = [1.0 / motion_atom::GROUND as f64; motion_atom::GROUND];
            let (loss, w) = model.scene().loss_energy(&model.depths(), &r, &k, &even);
            work += w;
            accounts.escape = loss.escape;
        }
    }
    for mi in 0..models.len() {
        let mut acc = Account { per_window: vec![vec![0.0; np]; nw], ..Account::default() };
        for wi in 0..nw {
            let mut sums = [0.0f64; 6];
            let mut total = 0.0;
            let mut window_asymptotic = true;
            for pi in 0..np {
                let (r, c) = (&all[pi][0], &all[pi][mi]);
                let (Some(rr), Some(cr)) = (&r.rows[wi], &c.rows[wi]) else { continue };
                let d1 = difference(&cr[2], &rr[2]);
                let a = if mi == 0 { 0.0 } else { d1.iter().fold(0.0f64, |m, x| m.max(x.abs())) };
                let level = |x: &Option<Vec<f64>>, y: &Option<Vec<f64>>| match (x, y) {
                    (Some(x), Some(y)) => Some(difference(x, y)),
                    _ => None,
                };
                // e_nodes: h, 2h, 4h by `order_check` (spec §11).
                let (e_nodes, asymptotic) = match (level(&c.rows_2h[wi], &r.rows_2h[wi]), level(&c.rows_4h[wi], &r.rows_4h[wi])) {
                    (Some(d2), Some(d4)) => d1.iter().zip(&d2).zip(&d4).fold((0.0f64, true), |(e, all), ((a, b), c)| {
                        let (x, asymptotic) = crate::study::node_error(*a, *b, *c);
                        (e.max(x), all && asymptotic)
                    }),
                    (Some(d2), None) => (row_gap(&d1, &d2), false),
                    // LIMIT-Y4 (ZLC_Y4=edge): a window the 2h variant holds no read of (a segment's first outputs on
                    // a coarse lattice): its node error is not measured -- booked whole as the read itself, not
                    // asymptotic (h halved where it decides, by the halving's work against what it saves).
                    _ if crate::study::y4("edge") && mi > 0 => (d1.iter().fold(0.0f64, |m, x| m.max(x.abs())), false),
                    _ => (0.0, true),
                };
                window_asymptotic &= asymptotic;
                // e_steps: V against V_F at second order in the sub-steps (each frozen at its own middle, §9.5, §11).
                let e_steps = match level(&c.rows_sub[wi], &r.rows_sub[wi]) {
                    Some(ds) => ds.iter().zip(&d1).map(|(a, b)| richardson(b - a, 2.0, 2.0).abs()).fold(0.0, f64::max),
                    None => 0.0,
                };
                // e_ad = |A_V − A_A|, a₁ = |A_A − A_N|, booked e_ad·max(1, q̂/(1 − q̂)) (§7.3–§7.4).
                let (a_n, a_a) = (difference(&cr[0], &rr[0]), difference(&cr[1], &rr[1]));
                let e_ad = row_gap(&d1, &a_a);
                let a1 = row_gap(&a_a, &a_n);
                // q̂ not read where both are within the window lattice's rounding (§7.4), both models'.
                let largest = cr[2].iter().chain(&rr[2]).fold(0.0f64, |m, x| m.max(x.abs()));
                let floor = (c.round[wi] + r.round[wi]) * largest;
                let e_ad = if a1 <= floor && e_ad <= floor {
                    e_ad
                } else {
                    let q = if a1 > 0.0 { e_ad / a1 } else { f64::INFINITY };
                    if q < 1.0 { e_ad * (q / (1.0 - q)).max(1.0) } else if crate::study::yusable() { a1 + e_ad } else { f64::INFINITY }
                };
                let e_fold = c.e_fold[wi] + r.e_fold[wi];
                let e_fibre = c.e_fibre + r.e_fibre;
                if crate::study::diag() && mi > 0 {
                    eprintln!("DIAGFOLD model {mi} window {wi} path {pi} e_fold cand {:.3e} ref {:.3e}", c.e_fold[wi], r.e_fold[wi]);
                    let g = |x: &[f64], y: &[f64]| x.iter().zip(y).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                    eprintln!("DIAGCOMB model {mi} window {wi} [{:.2},{:.2}] path {pi} late {} A {a:.3e} a1 {a1:.3e} e_ad {:.3e} e_nodes {e_nodes:.3e} e_steps {e_steps:.3e} e_fold {e_fold:.3e} refVN {:.3e} candVN {:.3e} refVA {:.3e}", paths.windows[wi].0, paths.windows[wi].1, paths.set.paths[pi].late, row_gap(&d1, &a_a), g(&rr[2], &rr[0]), g(&cr[2], &cr[0]), g(&rr[2], &rr[1]));
                }
                let wgt = paths.set.paths[pi].weight;
                for (s, v) in sums.iter_mut().zip([a, e_nodes, e_steps, e_fold, e_ad, e_fibre]) {
                    *s += wgt * v;
                }
                total += wgt;
                acc.per_window[wi][pi] = a;
            }
            let mean = |s: f64| if total > 0.0 { s / total } else { 0.0 };
            acc.a.push(mean(sums[0]));
            acc.e_nodes.push(mean(sums[1]));
            acc.e_steps.push(mean(sums[2]));
            acc.e_fold.push(mean(sums[3]));
            acc.e_ad.push(mean(sums[4]));
            acc.e_fibre.push(mean(sums[5]));
            acc.nodes_asymptotic.push(window_asymptotic);
        }
        accounts.models.push(acc);
    }
    Ok((accounts, work))
}

/// τ_mem at one node of a model (spec §6: the selection's first estimate, at the scout's start): `memory_at` on the
/// model's own point node. Work: the node's, counted (the frame's not returned by `memory_at`).
pub(crate) fn initial_memory(model: &Model, t: f64, r: Vec3, kappa: Vec3) -> (f64, Work) {
    let Ok(node) = model.point_node(r, kappa, t, site::BARE) else { return (f64::INFINITY, Work::default()) };
    let work = node.work();
    let blocks = &model.structure().blocks;
    (memory_at(&node, blocks, model.scene().hbar_over_mass()), work)
}

/// τ_mem at a node at hand (spec §6; the split's prior reads it at the structure point, `12_structure_fold.md` §6.4):
/// the node's decomposition with the reference's ground refinement (each block's ground count, its node states below
/// `GROUND`), the sector, the slow set by the cut (§4.3), the fold, the node check and `riccati::memory` on eig(Λ_k).
/// Infinite where the node does not separate. Precondition: the node's states P ground first. Work: not returned.
pub fn memory_at(node: &Node, blocks: &[Vec<usize>], hbar_over_mass: f64) -> f64 {
    let ground: Vec<usize> = blocks.iter().map(|b| b.iter().filter(|&&i| i < motion_atom::GROUND).count()).collect();
    let making = site::Making { blocks, ground: Some(ground), hbar_over_mass, p_states: &[], q_states: &[] };
    let Ok((sector, _)) = node_sector(node, &making) else { return f64::INFINITY };
    let c = CutInputs::of_places(sector.pairs(), &sector.mu, &sector.ground_like);
    let Some(k) = cut(&c.moduli, c.floor, c.gap, 0) else { return f64::INFINITY };
    let p = site::slow_set(&sector, k);
    let Ok((fold, _)) = riccati::fold_slow(&sector, &p) else { return f64::INFINITY };
    match riccati::separated(&fold, &[]) {
        (true, Some(e), _) => riccati::memory(&e.values),
        _ => f64::INFINITY,
    }
}

/// LIMIT-Z research: the slow generator's decay rates −Re λ (1/µs) at one node of `model`, the trace mode taken out,
/// slowest first (`memory_at`'s eigenvalues); empty where the node does not separate.
pub(crate) fn decay_rates(model: &Model, t: f64, r: Vec3, kappa: Vec3) -> Vec<f64> {
    let Ok(node) = model.point_node(r, kappa, t, site::BARE) else { return Vec::new() };
    let blocks = &model.structure().blocks;
    let ground: Vec<usize> = blocks.iter().map(|b| b.iter().filter(|&&i| i < motion_atom::GROUND).count()).collect();
    let making = site::Making { blocks, ground: Some(ground), hbar_over_mass: model.scene().hbar_over_mass(), p_states: &[], q_states: &[] };
    let Ok((sector, _)) = node_sector(&node, &making) else { return Vec::new() };
    let c = CutInputs::of_places(sector.pairs(), &sector.mu, &sector.ground_like);
    let Some(k) = cut(&c.moduli, c.floor, c.gap, 0) else { return Vec::new() };
    let p = site::slow_set(&sector, k);
    let Ok((fold, _)) = riccati::fold_slow(&sector, &p) else { return Vec::new() };
    match riccati::separated(&fold, &[]) {
        (true, Some(e), _) => {
            let v = &e.values;
            if v.len() <= 1 {
                return Vec::new();
            }
            let trace = (0..v.len()).min_by(|&a, &b| v[a].abs().total_cmp(&v[b].abs())).unwrap();
            let mut rates: Vec<f64> = v.iter().enumerate().filter(|&(i, _)| i != trace).map(|(_, x)| -x.re).collect();
            rates.sort_by(f64::total_cmp);
            rates
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests;

/// LIMIT-K research: the slow set's size by the cut at one node (the walk's own rule at its first node).
pub(crate) fn study_cut(node: &Node, making: &site::Making<'_>) -> Option<usize> {
    let (sector, _) = node_sector(node, making).ok()?;
    let c = CutInputs::of_places(sector.pairs(), &sector.mu, &sector.ground_like);
    cut(&c.moduli, c.floor, c.gap, 0)
}
