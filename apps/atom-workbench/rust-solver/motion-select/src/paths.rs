//! The reference and the candidates advanced along the paths (spec `16_refold_paths.md` §1, §4, §6, §7, §9–§11).
//! Owner (`20_ownership.md` §1–§2) of "τ_mem" (`memory`), "X¹、Ẍ、Z²、e_ad、q̂" (through `riccati::solve_s`),
//! "格子推进、e_nodes、e_steps、e_fold、e_fibre", and of the judgement "节点间距要不要减半". The slow set is in
//! `paths/slow_set.rs`, the start in `paths/start.rs`; a node as a model sees it in `paths/frame.rs`, the lattice
//! step in `paths/cell.rs`, one model's walk and the temperature's sweeps in `paths/advance.rs`.
//!
//! **What** (§1): a candidate's model error A = |E_cand[O] − E_ref[O]|, the reference the 32-state model. At the dual
//! expansion's first order A is the difference of "the internal state's action on the motion, given the path": along a
//! frozen path a linear functional of ρ, deterministic; the statistics come from between paths alone. 【U §4.1】 The
//! reference and the candidates walk the same paths, the same nodes, and read the same readings.
//!
//! **τ_mem** (§6, `memory`, the one implementation): 1/(Λ's slowest nonzero decay rate), the trace mode removed. At the
//! selection's start estimated on the scout start's node, the path length L = min(T, 5τ_mem); after the paths, the
//! longest τ_mem over the reference's and every candidate's Λ on the path nodes (`Accounts::memory`); where 5 times it
//! exceeds L the caller extends the paths along their walks. The split's prior calls the same function at the
//! structure point (`12_structure_fold.md` §6.4).
//!
//! **The adiabatic order** (§7): X¹ = −𝒮⁻²·Ric(L̇), L̇ = ∂ₜL + v·∇L; advanced by Λ_lag = Λ + L_PQ·X¹, read lifted by
//! X + X¹. Between nodes the manifold to second-order time Taylor, X + (t − tₙ)Ẋ + ½(t − tₙ)²Ẍ + X¹. Z²:
//! 𝒮(Z²) = Ż¹ + Z¹·L_PQ·Z¹, at every node; e_ad = |A(X + Z¹ + Z²) − A(X + Z¹)|, a₁ = |A(X + Z¹) − A(X)|. q̂ per window
//! from its own e_ad and a₁ (not read where both are within the window lattice's round-off); booked
//! e_ad·max(1, q̂/(1 − q̂)); q̂ ≥ 1 grows P, else the whole sector, then judged again. e_fold likewise.
//!
//! **Advancing** (§9): nodes every h along a path; the lattice step one way for the slow block and the whole sector
//! (`cell.rs`); advanced and read on P by Λ_lag, lifted by X + X¹. Parallel between paths, reduced in path order.
//!
//! **Errors** (§11): e_nodes -- A at h and 2h, one more advance at 4h (nodes at hand), `order_check`: asymptotic
//! |ΔA|/3 (`richardson`), otherwise |ΔA|; e_steps the lattice's sub-steps, h/2h alike; e_fold §3.2, §7.4; e_ad §7.4;
//! e_fibre §10. Each per window, the paths' weighted mean; A's statistics from between paths.

mod advance;
mod cell;
mod frame;
mod lab;
mod landed;
mod parts;
mod slow_set;
mod start;

use advance::{walk, NodeRead, Walked};
use frame::{base, slow, Frame};
use motion_core::{eig, Vec3, Work, C64};
use motion_model::riccati::Fold;
use motion_model::Model;
use motion_stats::{order_check, richardson, Order};
use rayon::prelude::*;
use slow_set::{cut, majority, usable, Usable};

/// One path: a scout trajectory cut to the length L (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// The walk (the scout trajectory's number).
    pub walk: u64,
    /// The walk's group (its Latin-hypercube group of `GROUP` trajectories): the jackknife's unit.
    pub group: usize,
    /// Whether its stratum is the lost one.
    pub lost: bool,
    /// Its weight (its stratum's share over the stratum's paths).
    pub weight: f64,
    /// The path's start time on its walk (µs).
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
    /// The windows (start, end) (µs), offsets from each path's start, from τ_mem on.
    pub windows: Vec<(f64, f64)>,
    /// The run's length T (µs).
    pub run: f64,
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
    /// H_a = (ħ/m)(2D_loc,a + J_lin,a)/k_B (µK/µs), W_a = 2v_aF̄_a/k_B (µK/µs), the J_M bound per axis (µK/µs).
    pub heating: Vec3,
    pub power: Vec3,
    pub memory_bound: Vec3,
    /// The mean force F̄ (1/µm/µs), the velocity (µm/µs) and the trap force −∇V_loss (1/µm/µs).
    pub force: Vec3,
    pub velocity: Vec3,
    pub trap_force: Vec3,
    /// The shown rows (32).
    pub rows: Vec<f64>,
}

/// `run`'s output (spec §13): per model its account, and the per-window quantities.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Accounts {
    /// Per model, in the order given: the reference first.
    pub models: Vec<Account>,
    pub walks: Vec<WalkWindow>,
    /// The paths walked (their weights, groups, histories), as given.
    pub paths: Option<Paths>,
    /// The loss energy's escape value (rad/µs) and ħ/m (µm²/µs).
    pub escape: f64,
    pub hbar_over_mass: f64,
    /// The longest τ_mem over the path nodes of every model (µs) (spec §6).
    pub memory: f64,
    /// Per model its counted work on the paths (the selection's W and doubling read it).
    pub work: Vec<Work>,
}

/// One path's walk of one model: its windows' readings and parts.
#[derive(Clone)]
struct PathModel {
    /// Per window the mean rows lifted by X, X + X¹, X + X¹ + Z²; none where the window holds no node.
    rows: Vec<Option<[Vec<f64>; 3]>>,
    rows_2h: Vec<Option<Vec<f64>>>,
    rows_4h: Vec<Option<Vec<f64>>>,
    rows_sub: Vec<Option<Vec<f64>>>,
    e_fold: Vec<f64>,
    e_fibre: f64,
    windows: Vec<Option<WalkWindow>>,
    memory: f64,
    work: Work,
    /// The slow set's size, the path's count of maps and the visited nodes (for the landings, `landed.rs`).
    k: usize,
    maps: usize,
    states: Vec<landed::NodeState>,
}

/// The rows' share of a slow set's own accounts: s⁴ of the population target, s = `STEP_SHARE` (the prototype's
/// `units::TOLERANCE`, s⁴·POPULATION_TARGET; its rate's MOTION_TOLERANCE, s⁴·TEMPERATURE_TARGET, has no reading here:
/// the accounts the cut is judged on are the rows'). A value derived from the units' constants; motion-core's `units`
/// is its home once it takes it.
pub(crate) fn share() -> f64 {
    use motion_core::units::{POPULATION_TARGET, STEP_SHARE};
    STEP_SHARE.powi(4) * POPULATION_TARGET
}

/// Whether a read's time (an offset from the path's start) is inside a window.
fn inside(read: &NodeRead, start: f64, w: (f64, f64)) -> bool {
    let t = read.t - start;
    t >= w.0 && t <= w.1
}

/// The mean of the reads' rows at the nodes in a window, per lift (0: X, 1: X + X¹, 2: X + X¹ + Z²).
fn window_rows(reads: &[NodeRead], start: f64, w: (f64, f64), lift: usize) -> Option<Vec<f64>> {
    let inner: Vec<&NodeRead> = reads.iter().filter(|r| inside(r, start, w)).collect();
    let first = inner.first()?;
    let c = inner.len() as f64;
    let mut m = vec![0.0; first.rows[lift].len()];
    for r in &inner {
        for (o, v) in m.iter_mut().zip(&r.rows[lift]) {
            *o += v / c;
        }
    }
    Some(m)
}

/// The largest row difference |a − b|.
fn row_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// One model along one path (spec §4, §9–§11): the cut by majority, the slow set grown while its accounts say so,
/// else the whole sector; the walks at h, 2h, 4h and at two sub-steps; the temperature's sweeps.
fn path_model(paths: &Paths, path: &Path, model: &Model, reference: bool) -> Result<(PathModel, Work), String> {
    let mut work = Work::default();
    if path.nodes.is_empty() {
        return Err("a path without nodes".into());
    }
    let make = |t: f64, r: Vec3, kappa: Vec3| base(model, reference, t, r, kappa);
    // The cut every 4 nodes, the majority (spec §4.3–§4.4); those nodes made for the cut alone.
    let mut cuts = Vec::new();
    let mut most = usize::MAX;
    for &(t, r, kappa) in path.nodes.iter().step_by(4) {
        let (b, w) = make(t, r, kappa)?;
        work += w;
        cuts.push(cut(&b.moduli, b.floor, b.gap));
        most = most.min(b.order.len());
    }
    let mut k = majority(&cuts);
    let mut whole = false;
    // The maps' rule (PLAN_FINAL l.364–365): one map past the closed first at every node; where the path's largest
    // ratio -- q̂ = ‖X̃₂ − X̃₁‖/‖X̃₁‖ at one map, the last ratio of changes beyond -- is MAP_AGAIN or more, one map more
    // at every node of the path, and so on.
    let mut maps = 1;
    loop {
        let (frames, w) = frame::frames(&path.nodes, &make, k, whole, Some(maps))?;
        work += w;
        let ratio = frames
            .iter()
            .filter_map(|f| f.slow.as_ref())
            .map(|s| if maps == 1 { s.fold.errors.q_hat } else { s.fold.errors.map_ratio })
            .fold(0.0, f64::max);
        if !whole && ratio >= motion_model::riccati::MAP_AGAIN && ratio.is_finite() {
            maps += 1;
            continue;
        }
        // The start on the first separated node (spec §10); the whole sector starts at the first node.
        let first = frames.iter().position(|f| f.slow.is_some() || whole).unwrap_or(0);
        let frames: Vec<Frame> = frames.into_iter().skip(first).collect();
        if frames.is_empty() {
            return Err("a path without a separated node".into());
        }
        let (st, w) = start::start(&frames[0], &path.ground)?;
        work += w;
        let (main, w) = walk(&frames, st.rho.clone(), 1, 1)?;
        work += w;
        // e_ad's q̂ per window on this model's own readings (spec §7.4), not read within the lattice's round-off.
        let mut q_ad: f64 = 0.0;
        let mut e_ad_booked: f64 = 0.0;
        for &win in &paths.windows {
            let lifted: Option<Vec<Vec<f64>>> = (0..3).map(|l| window_rows(&main.reads, path.start, win, l)).collect();
            let Some(z) = lifted else { continue };
            let a1 = row_gap(&z[1], &z[0]);
            let e_ad = row_gap(&z[2], &z[1]);
            let floor = motion_core::units::rounding(main.reads.len()) * z[1].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            if a1 > floor || e_ad > floor {
                let q = if a1 > 0.0 { e_ad / a1 } else { f64::INFINITY };
                q_ad = q_ad.max(q);
                e_ad_booked = e_ad_booked.max(if q < 1.0 { e_ad * (q / (1.0 - q)).max(1.0) } else { f64::INFINITY });
            }
        }
        // e_fold's q̂: the map's relative k/k+1 change, the path's largest (spec §7.4).
        // e_fold's q̂: the first map's ‖X̃₂ − X̃₁‖/‖X̃₁‖, the path's largest (spec §7.4).
        let q_fold = frames.iter().filter_map(|f| f.slow.as_ref()).map(|s| s.fold.errors.q_hat).fold(0.0, f64::max);
        // The per-node check is taken node by node (an unseparated node takes the whole sector, spec §5), so the
        // stretch's check holds here. The booked e_ad and the start's e_fibre against their share, the rows' `share`
        // (PLAN_FINAL l.358 "它的记账不超过份额", l.389 "e_fibre 过份额时这条路径加大 P").
        if !whole {
            let within = |x: f64| x <= share();
            match usable(true, q_fold, q_ad, within(e_ad_booked), within(st.e_fibre), k < most) {
                Usable::Use => {}
                Usable::Grow => {
                    k += 1;
                    continue;
                }
                Usable::Whole => {
                    whole = true;
                    continue;
                }
            }
        }
        // The node spacing's and the sub-steps' levels (spec §11).
        let (w2, w) = walk(&frames, st.rho.clone(), 2, 1)?;
        work += w;
        let (w4, w) = walk(&frames, st.rho.clone(), 4, 1)?;
        work += w;
        let (ws, w) = walk(&frames, st.rho.clone(), 1, 2)?;
        work += w;
        let velocity: Vec<Vec3> = main.visited.iter().map(|&i| frames[i].base.v).collect();
        let (sw, w) = advance::sweep(model, &frames, &main, &velocity)?;
        work += w;
        let mut longest: f64 = 0.0;
        for s in frames.iter().filter_map(|f| f.slow.as_ref()) {
            let (m, w) = memory_of_generator(&s.fold.lambda);
            work += w;
            if m.is_finite() {
                longest = longest.max(m);
            }
        }
        let mut pm = summarize(paths, path, &frames, &main, &w2, &w4, &ws, &sw, st.e_fibre);
        pm.k = k;
        pm.maps = maps;
        pm.states = main
            .visited
            .iter()
            .zip(&main.reads)
            .map(|(&i, r)| landed::NodeState { t: r.t, separated: frames[i].slow.is_some(), rho: r.rho.clone() })
            .collect();
        pm.memory = longest;
        pm.work = work;
        return Ok((pm, work));
    }
}

/// The windows' means of one model's walks on one path.
#[allow(clippy::too_many_arguments)]
fn summarize(
    paths: &Paths,
    path: &Path,
    frames: &[Frame],
    main: &Walked,
    w2: &Walked,
    w4: &Walked,
    ws: &Walked,
    sw: &advance::Sweep,
    e_fibre: f64,
) -> PathModel {
    let nw = paths.windows.len();
    let mut pm = PathModel {
        rows: Vec::with_capacity(nw),
        rows_2h: Vec::with_capacity(nw),
        rows_4h: Vec::with_capacity(nw),
        rows_sub: Vec::with_capacity(nw),
        e_fold: Vec::with_capacity(nw),
        e_fibre,
        windows: Vec::with_capacity(nw),
        memory: 0.0,
        work: Work::default(),
        k: 0,
        maps: 1,
        states: Vec::new(),
    };
    for (wi, &win) in paths.windows.iter().enumerate() {
        let lifted: Option<Vec<Vec<f64>>> = (0..3).map(|l| window_rows(&main.reads, path.start, win, l)).collect();
        let rows = lifted.map(|z| [z[0].clone(), z[1].clone(), z[2].clone()]);
        pm.rows_2h.push(window_rows(&w2.reads, path.start, win, 2));
        pm.rows_4h.push(window_rows(&w4.reads, path.start, win, 2));
        pm.rows_sub.push(window_rows(&ws.reads, path.start, win, 2));
        // e_fold = |D_k|·max(1, q̂/(1 − q̂)) (spec §7.4), q̂ the window's largest first-map ratio; |D_k| by the first
        // map's check on the node's own state (PLAN_FINAL l.364): the rows' instantaneous change on [0; ΔX̃ρ_P] plus
        // |r·ΔΛρ_P|·min(t, 1/ν_min), t the time from the path's start, 1/ν_min the node's τ_mem; plus the solves'
        // error times a₁ (§3.3).
        let a1 = rows.as_ref().map(|r| row_gap(&r[1], &r[0])).unwrap_or(0.0);
        let mut e_fold: f64 = 0.0;
        let mut d_k: f64 = 0.0;
        let mut q_hat: f64 = 0.0;
        let mut solves: f64 = 0.0;
        let mut ww = WalkWindow { window: wi, ..WalkWindow::default() };
        let mut count = 0.0;
        for (k, &i) in main.visited.iter().enumerate() {
            let rd = &main.reads[k];
            if !inside(rd, path.start, win) {
                continue;
            }
            if let Some(s) = &frames[i].slow {
                let x = &main.states[k];
                let fun = &frames[i].base.functionals;
                let mut w0 = Work::default();
                let tr = parts::dot(&parts::slow_functional(&fun.trace, &s.p, &s.q, &advance::graph(s, 0.0, false), &mut w0), x, &mut w0).re;
                let (dl, _) = s.step_lambda.apply(x);
                let (inst, _) = s.step_rows.apply(x);
                let span = (rd.t - path.start).min(s.memory);
                let z = advance::graph(s, 0.0, false);
                for (r, f) in fun.rows.iter().enumerate() {
                    let rs = parts::slow_functional(f, &s.p, &s.q, &z, &mut w0);
                    let state = parts::dot(&rs, &dl, &mut w0).abs() * span;
                    d_k = d_k.max((inst[r].abs() + state) / tr.abs());
                }
                q_hat = q_hat.max(s.fold.errors.q_hat);
                solves = solves.max(s.solve_error);
            }
            ww.energy += sw.energy[k];
            for a in 0..3 {
                ww.heating[a] += sw.heating[k][a];
                ww.power[a] += sw.power[k][a];
                ww.memory_bound[a] += sw.bound[k][a];
                ww.force[a] += rd.force[a];
                ww.velocity[a] += frames[i].base.v[a];
                ww.trap_force[a] += sw.trap_force[k][a];
            }
            if ww.rows.is_empty() {
                ww.rows = vec![0.0; rd.rows[2].len()];
            }
            for (o, x) in ww.rows.iter_mut().zip(&rd.rows[2]) {
                *o += x;
            }
            count += 1.0;
        }
        e_fold = e_fold.max(if q_hat < 1.0 { d_k * (q_hat / (1.0 - q_hat)).max(1.0) } else { f64::INFINITY } + solves * a1);
        pm.e_fold.push(e_fold);
        if count > 0.0 {
            ww.energy /= count;
            for a in 0..3 {
                ww.heating[a] /= count;
                ww.power[a] /= count;
                ww.memory_bound[a] /= count;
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
        pm.rows.push(rows);
    }
    pm
}

/// The difference of two models' rows (candidate − reference).
fn difference(c: &[f64], r: &[f64]) -> Vec<f64> {
    c.iter().zip(r).map(|(a, b)| a - b).collect()
}

/// The reference and every candidate advanced along the paths (spec §9–§11, §13). Owner: "格子推进、e_nodes、
/// e_steps、e_fold、e_fibre"; judgement "节点间距要不要减半" (the caller, `select`, halves h where e_nodes decides a
/// verdict). Precondition: `models[0]` the 32-state reference. Guarantee: every model on the same paths, nodes and
/// readings; the parts booked per window; bit-for-bit reproducible (parallel between paths, reduced in path order).
/// Work: the lattices', folds' and solves' counted work.
pub fn run(paths: &Paths, models: &[&Model]) -> Result<(Accounts, Work), String> {
    let mut work = Work::default();
    let mut walks = Vec::with_capacity(models.len());
    for (m, model) in models.iter().enumerate() {
        let (w, wk) = walk_model(paths, model, m == 0)?;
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

/// One model along every path (spec §9–§11), parallel between paths, in path order. `reference`: the 32-state
/// reference (its ground refinement). Work: the paths', counted.
pub(crate) fn walk_model(paths: &Paths, model: &Model, reference: bool) -> Result<(ModelWalk, Work), String> {
    let per_path: Vec<Result<(PathModel, Work), String>> =
        paths.set.paths.par_iter().map(|path| path_model(paths, path, model, reference)).collect();
    let mut work = Work::default();
    let mut out = Vec::with_capacity(per_path.len());
    for r in per_path {
        let (pm, w) = r?;
        work += w;
        out.push(pm);
    }
    Ok((ModelWalk { per_path: out }, work))
}

/// The landings and the accounts of walked models (`run`'s second half). Precondition: `walks[m]` of `models[m]`
/// on `paths`, `models[0]` the reference. Work: the landings', counted.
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
            let mut work = Work::default();
            // The landings, every model at the same separated node (spec §12).
            let lw: Vec<landed::Walk<'_>> = models
                .iter()
                .zip(out.iter_mut())
                .enumerate()
                .map(|(m, (model, pm))| {
                    let make = move |t: f64, r: Vec3, kappa: Vec3| base(model, m == 0, t, r, kappa);
                    landed::Walk { make: Box::new(make), k: pm.k, maps: pm.maps, nodes: std::mem::take(&mut pm.states) }
                })
                .collect();
            let (d, w) = landed::diffusions(path, &paths.windows, &lw);
            work += w;
            for (m, per_window) in d.into_iter().enumerate() {
                let hm = models[m].scene().hbar_over_mass();
                for (wi, x) in per_window.into_iter().enumerate() {
                    let (Some((white, error)), Some(ww)) = (x, out[m].windows[wi].as_mut()) else { continue };
                    for a in 0..3 {
                        ww.heating[a] += hm * 2.0 * white[a] / motion_core::units::KT_PER_UK;
                        ww.memory_bound[a] += hm * 2.0 * error[a] / motion_core::units::KT_PER_UK;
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
    let np = paths.set.paths.len();
    let mut accounts = Accounts {
        models: Vec::with_capacity(models.len()),
        walks: Vec::new(),
        paths: Some(paths.clone()),
        escape: 0.0,
        hbar_over_mass: models.first().map(|m| m.scene().hbar_over_mass()).unwrap_or(0.0),
        memory: 0.0,
        work: per_model,
    };
    for (pi, pms) in all.iter().enumerate() {
        for (mi, pm) in pms.iter().enumerate() {
            accounts.memory = accounts.memory.max(pm.memory);
            for w in pm.windows.iter().flatten() {
                accounts.walks.push(WalkWindow { path: pi, model: mi, ..w.clone() });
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
                    (Some(d2), Some(d4)) => d1.iter().zip(&d2).zip(&d4).fold((0.0f64, true), |(e, all), ((a, b), c)| match order_check(*a, *b, *c) {
                        Order::Asymptotic => (e.max(richardson(a - b, 2.0, 2.0).abs()), all),
                        Order::NotAsymptotic => (e.max((a - b).abs()), false),
                    }),
                    (Some(d2), None) => (row_gap(&d1, &d2), false),
                    _ => (0.0, true),
                };
                window_asymptotic &= asymptotic;
                // e_steps: one against two sub-steps a cell, h/2h alike.
                let e_steps = match level(&c.rows_sub[wi], &r.rows_sub[wi]) {
                    Some(ds) => ds.iter().zip(&d1).map(|(a, b)| richardson(b - a, 2.0, 2.0).abs()).fold(0.0, f64::max),
                    None => 0.0,
                };
                // e_ad = |A(X + Z¹ + Z²) − A(X + Z¹)|, a₁ = |A(X + Z¹) − A(X)|, booked e_ad·max(1, q̂/(1 − q̂)).
                let (a0, a1v, a2) = (difference(&cr[0], &rr[0]), difference(&cr[1], &rr[1]), d1.clone());
                let e_ad = row_gap(&a2, &a1v);
                let a1 = row_gap(&a1v, &a0);
                let q = if a1 > 0.0 { e_ad / a1 } else { 0.0 };
                let e_ad = if q < 1.0 { e_ad * (q / (1.0 - q)).max(1.0) } else { f64::INFINITY };
                let e_fold = c.e_fold[wi] + r.e_fold[wi];
                let e_fibre = c.e_fibre + r.e_fibre;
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

/// τ_mem at one node of a model (spec §6: the selection's first estimate, at the scout's start): the node's exact
/// fold on all its ground-like pairs, read by `memory`; infinite where the node does not separate. Work: the
/// node's, the fold's and the decomposition's, counted.
pub(crate) fn initial_memory(model: &Model, t: f64, r: Vec3, kappa: Vec3) -> (f64, Work) {
    let Ok((b, mut work)) = base(model, true, t, r, kappa) else { return (f64::INFINITY, Work::default()) };
    let (s, w) = slow(&b, b.order.len());
    work += w;
    match s {
        Some(s) => {
            let (m, w) = memory_of_generator(&s.fold.lambda);
            (m, work + w)
        }
        None => (f64::INFINITY, work),
    }
}

/// τ_mem at a node at hand, by the selection's own node frame (spec §6; the split's prior reads it at the structure
/// point, `12_structure_fold.md` §6.4; the audit of 2026-11-25, item 26: one construction, not a second): the node's
/// base on its blocks with the reference's ground refinement (each block's ground count, its node states below
/// `GROUND`), the slow set by the cut (§4.3), its exact fold, `memory` on its Λ. Infinite where the node does not
/// separate. Precondition: the node's states P ground first (the reference's at the structure point). Work: the
/// node's frame and fold, not returned (the caller's prior counts none).
pub fn memory_at(node: motion_model::Node, blocks: &[Vec<usize>], classes: &[motion_model::Class], hbar_over_mass: f64) -> f64 {
    let ground: Vec<usize> = blocks.iter().map(|b| b.iter().filter(|&&i| i < motion_atom::GROUND).count()).collect();
    let Ok((b, _)) = frame::base_of(node, blocks, Some(&ground), classes, hbar_over_mass) else { return f64::INFINITY };
    let (s, _) = slow(&b, cut(&b.moduli, b.floor, b.gap));
    match s {
        Some(s) => memory_of_generator(&s.fold.lambda).0,
        None => f64::INFINITY,
    }
}

/// τ_mem = 1/(Λ's slowest nonzero decay rate), the trace mode removed (spec §6). Owner: "τ_mem", the one
/// implementation. Precondition: `fold` a node's exact fold. Guarantee: finite and > 0 where Λ has a nonzero decay
/// beside its trace mode (the eigenvalue of least modulus), else infinite. Work: one s-dimensional eigen-decomposition.
pub fn memory(fold: &Fold) -> (f64, Work) {
    memory_of_generator(&fold.lambda)
}

/// τ_mem of a slow generator Λ (s × s), `memory`'s body.
pub(crate) fn memory_of_generator(lambda: &motion_core::Mat) -> (f64, Work) {
    let Ok((e, work)) = eig(lambda) else { return (f64::INFINITY, Work::default()) };
    let rates: Vec<f64> = e.values.iter().map(|l| -l.re).collect();
    let moduli: Vec<f64> = e.values.iter().map(|l| l.abs()).collect();
    (memory_of(&rates, &moduli), work)
}

/// 1/(the slowest positive rate) of the eigenvalues but the trace mode (the least modulus), infinite with none.
fn memory_of(rates: &[f64], moduli: &[f64]) -> f64 {
    let trace_mode = moduli.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
    let slowest = rates
        .iter()
        .enumerate()
        .filter(|(i, _)| Some(*i) != trace_mode)
        .map(|(_, &r)| r)
        .filter(|&r| r > 0.0)
        .fold(f64::INFINITY, f64::min);
    if slowest.is_finite() {
        1.0 / slowest
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests;
