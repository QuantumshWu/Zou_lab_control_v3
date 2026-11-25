//! One forward scan of one model along one path (spec `16_refold_paths.md` §9.2 P1, §9.4–§9.9): every variant at
//! once; the nodes made in blocks of B = 2 × the pool's threads and taken in node order; a node's Rates kept with it
//! until the next block's Site needs it; a Site let go once the slowest variant has passed it, so at most 4 + 1 + B are
//! held (§9.7). One layer of parallelism only, between the paths (`walk_model`): with the blocks in parallel too the
//! pool was oversubscribed (PGC3D, 2026-11-25: a slow Site 0.70 s of thread time with both layers, 0.115 s serial;
//! in 150 s the paths alone reached h = 2.5 µs at 0.093 s a Site, the blocks alone h = 5 µs at 0.13 s), the
//! coordinator's ruling: the one layer of least total time.
//!
//! Each variant v is advanced from node to node by its cell (§9.5): from its node to the boundary half way to the
//! next visited node, handed over there (§9.6), on by the next node's cell to it, read there (§9.9). The value variant
//! V also writes the scan record (U in two halves, T, the covectors, ρ_lab, the J_M forms; `record.rs`), takes the
//! sufficiency check d_k at its nodes (§7.4) and the landings at the marked nodes (§12). At every window's first
//! separated node each variant's lifted state is kept: the entry of a rescan (§9.10).

use super::hand::{full, matrix, Transfer};
use super::read::{reading, rows_of, Read};
use super::record::{record, Record};
use super::site::{order_of, stride, substeps, Kind, Making, Site, A, N, V, VARIANTS};
use motion_model::riccati::Rates;
use motion_model::NodeRef;
use super::start::{enter, Target};
use super::{Path, Paths};
use crate::landing::Landing;
use motion_core::{Mat, Vec3, Work, C64};
use motion_model::Model;
use std::collections::BTreeMap;

/// Where the variants begin: the scout's ground block at the path's first separated node, or a rescan's entry (per
/// variant its node and lifted state, §9.10).
pub(crate) enum Begin {
    Scout(Vec<C64>),
    Entry([(usize, Vec<C64>); VARIANTS]),
}

/// The sufficiency check at one of V's nodes (§7.4): d_k, the node's 𝒮 solve error and the map's last ratio c_k.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Check {
    pub node: usize,
    pub d: f64,
    pub solve: f64,
    pub ratio: f64,
}

/// A landing read at a marked node (§12): n_opt, the dual's error, and Σ_c b_c,a²·λ_c per axis.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Landed {
    pub node: usize,
    pub excess: f64,
    pub error: f64,
    pub kicks: Vec3,
}

/// What one scan leaves (from its first node on).
pub(crate) struct Scanned {
    /// Per variant its readings, by node.
    pub reads: [Vec<(usize, Read)>; VARIANTS],
    /// V's records, by node, consecutive.
    pub records: Vec<(usize, Record)>,
    pub checks: Vec<Check>,
    pub landed: Vec<Landed>,
    /// Per window, per variant the entry (node, lifted state) where the window holds one of the variant's
    /// separated nodes.
    pub entries: Vec<[Option<(usize, Vec<C64>)>; VARIANTS]>,
    /// Per node made whether it is on its slow block (a landing can read it), and its slow set's size (none on the
    /// whole sector).
    pub separated: BTreeMap<usize, bool>,
    pub slow_k: BTreeMap<usize, Option<usize>>,
    /// Per node made its node check (§5; none on a whole-sector scan).
    pub checked: BTreeMap<usize, bool>,
    /// A rescan's bridge (§9.10): T from the node before the entry (its old P) into the entry node, and the entry
    /// node's U_in, so the records stay one chain.
    pub bridge: Option<(Mat, Mat)>,
    /// The start's (or the entry's) e_fibre and the node it was read at.
    pub e_fibre: f64,
    pub start: usize,
    /// The longest τ_mem of the slow nodes.
    pub memory: f64,
    pub work: Work,
    /// V's map into the node it is handed to, until it is read there.
    pub(crate) pending_in: Option<(usize, Mat)>,
}

/// One variant on its way.
struct Walker {
    at: usize,
    x: Vec<C64>,
    done: bool,
    /// The lattice rounding accumulated from the start (relative).
    round: f64,
}

/// The scan of `model` along `path` from node `from` on, with the slow set of `k` ground-like pairs (all the sector
/// where `whole`), V's sub-steps `base` a half cell; `landing` the nodes marked for the dual; `bridge` a rescan's old (k, whole), its node before the
/// entry made again with them for the bridge. Where a node does not separate and P `can_grow`, the scan ends before
/// it (its check kept false: P grows from its window's entry, §4.5, §9.10). Err where a node cannot be made, or where
/// no node separates and P cannot grow. Work: every node's, cell's, hand-over's and reading's, counted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan(paths: &Paths, path: &Path, model: &Model, reference: bool, k: usize, whole: bool, can_grow: bool, base: usize, from: usize, begin: Begin, landing: &[usize], bridge: Option<(usize, bool)>) -> Result<Scanned, String> {
    let nodes = &path.nodes;
    let path_end = nodes.len().checked_sub(1).ok_or("a path without nodes")?;
    // The scan's last node: the path's, or the one before a node that failed its check while P can grow.
    let mut last = path_end;
    let mut stopped = false;
    let block = 2 * rayon::current_num_threads();
    let blocks = &model.structure().blocks;
    let states = &model.retained().states;
    let making = Making {
        blocks,
        ground: reference.then(|| blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < motion_atom::GROUND).count()).collect()),
        hbar_over_mass: model.scene().hbar_over_mass(),
        p_states: states,
        q_states: &model.fold_plan().q,
    };
    let mut work = Work::default();
    let mut made_nodes: BTreeMap<usize, (NodeRef, Rates)> = BTreeMap::new();
    let mut sites: BTreeMap<usize, Site> = BTreeMap::new();
    let mut made = from;
    let mut out = Scanned {
        reads: Default::default(),
        records: Vec::new(),
        checks: Vec::new(),
        landed: Vec::new(),
        entries: vec![Default::default(); paths.windows.len()],
        separated: BTreeMap::new(),
        slow_k: BTreeMap::new(),
        checked: BTreeMap::new(),
        bridge: None,
        e_fibre: 0.0,
        start: from,
        memory: 0.0,
        work: Work::default(),
        pending_in: None,
    };
    let mut walkers: Option<Vec<Walker>> = None;
    let mut entry_states: Option<[(usize, Vec<C64>); VARIANTS]> = match &begin {
        Begin::Entry(e) => Some(e.clone()),
        Begin::Scout(_) => None,
    };
    let mut t_start = nodes[from].0;
    // The bridge's node before the entry, on the old slow set.
    let mut before: Option<Site> = None;
    if let (Some((ok, ow)), true) = (bridge, from > 0) {
        let lo = from.saturating_sub(2);
        for i in lo..=from.min(path_end) {
            let (t, r, kappa) = nodes[i];
            let node = model.point_node(r, kappa, t, if i >= from { super::site::READ } else { super::site::BARE })?;
            work += node.work();
            let (rates, w) = Rates::of(&node, kappa.map(|x| making.hbar_over_mass * x), t);
            work += w;
            made_nodes.insert(i, (node, rates));
        }
        let (node, at) = &made_nodes[&(from - 1)];
        let lo_r = if from >= 2 { made_nodes.get(&(from - 2)).map(|x| &x.1) } else { None };
        let hi_r = made_nodes.get(&from).map(|x| &x.1);
        let (site, w) = Site::make(node, lo_r, at, hi_r, &making, ok, ow, false, false)?;
        work += w;
        before = site;
        made_nodes.retain(|&i, _| i + 1 >= from);
    }
    loop {
        if walkers.as_ref().is_some_and(|w| w.iter().all(|w| w.done)) {
            break;
        }
        if made <= last && !stopped {
            let upto = (made + block).min(last + 1);
            let need: Vec<usize> = (made.saturating_sub(1)..=upto.min(last)).filter(|i| !made_nodes.contains_key(i)).collect();
            let built: Vec<Result<((NodeRef, Rates), Work), String>> = need
                .iter()
                .map(|&i| {
                    let (t, r, kappa) = nodes[i];
                    let node = model.point_node(r, kappa, t, super::site::READ)?;
                    let mut work = node.work();
                    let (rates, w) = Rates::of(&node, kappa.map(|k| making.hbar_over_mass * k), t);
                    work += w;
                    Ok(((node, rates), work))
                })
                .collect();
            for (&i, r) in need.iter().zip(built) {
                let (r, w) = r?;
                work += w;
                made_nodes.insert(i, r);
            }
            let range: Vec<usize> = (made..upto).collect();
            let made_sites: Vec<Result<(Option<Site>, Work), String>> = range
                .iter()
                .map(|&i| {
                    let (node, at) = &made_nodes[&i];
                    let lo = if i > 0 { made_nodes.get(&(i - 1)).map(|x| &x.1) } else { None };
                    let hi = if i < last { made_nodes.get(&(i + 1)).map(|x| &x.1) } else { None };
                    Site::make(node, lo, at, hi, &making, k, whole, i == from || landing.contains(&i), can_grow)
                })
                .collect();
            for (&i, s) in range.iter().zip(made_sites) {
                let (s, w) = s?;
                work += w;
                let Some(s) = s else {
                    out.checked.insert(i, false);
                    stopped = true;
                    last = i.saturating_sub(1);
                    break;
                };
                out.separated.insert(i, s.slow());
                out.slow_k.insert(i, if let Kind::Slow(sl) = &s.kind { Some(sl.p().len()) } else { None });
                if !whole {
                    out.checked.insert(i, s.separated());
                }
                if let Kind::Slow(sl) = &s.kind {
                    if sl.memory.is_finite() {
                        out.memory = out.memory.max(sl.memory);
                    }
                }
                sites.insert(i, s);
            }
            made_nodes.retain(|&i, _| i + 1 >= upto);
            made = if stopped { last + 1 } else { upto };
            if stopped && sites.keys().next().map_or(true, |&i| i > last) {
                // Nothing before the failed node to walk.
                out.work = work;
                return Ok(out);
            }
            if let (Some(b), Some(sb)) = (before.take(), sites.get(&from)) {
                let delta = 0.5 * (sb.t - b.t);
                let z = match &b.kind {
                    Kind::Slow(sl) => Some(sl.lift(0, delta, &mut work)),
                    Kind::Whole(_) => None,
                };
                let (t, w) = Transfer::of(&b, sb)?;
                work += w;
                let (hand, w) = matrix(&t, &b, z.as_ref());
                work += w;
                let (u_in, _, w) = cell(sb, 0).map(-delta, 0.0, substeps(V, base))?;
                work += w;
                out.bridge = Some((hand, u_in));
            }
        }
        // The start: the first separated node (any node on the whole sector), or each variant's entry.
        if walkers.is_none() {
            match &begin {
                Begin::Scout(ground) => {
                    let first = sites.iter().find(|(_, s)| s.separated() || whole).map(|(&i, _)| i);
                    match first {
                        Some(i) => {
                            let site = sites.get_mut(&i).expect("made");
                            let mut ws = Vec::with_capacity(VARIANTS);
                            for v in 0..VARIANTS {
                                let (x, e_fibre, wk) = enter(site, Target::Ground(ground), order_of(v), v == V)?;
                                work += wk;
                                if v == V {
                                    out.e_fibre = e_fibre;
                                }
                                ws.push(Walker { at: i, x, done: false, round: 0.0 });
                            }
                            out.start = i;
                            t_start = nodes[i].0;
                            walkers = Some(ws);
                            arrive_all(&mut out, &sites, walkers.as_mut().expect("set"), path, paths, model, t_start, landing, &mut work)?;
                        }
                        None if stopped => {
                            out.work = work;
                            return Ok(out);
                        }
                        None if made > last => return Err("a path without a separated node".into()),
                        None => {
                            sites.clear();
                            continue;
                        }
                    }
                }
                Begin::Entry(_) => {
                    let states = entry_states.take().expect("once");
                    let mut ws = Vec::with_capacity(VARIANTS);
                    for (v, (i, w)) in states.into_iter().enumerate() {
                        if !sites.contains_key(&i) {
                            if stopped {
                                out.work = work;
                                return Ok(out);
                            }
                            return Err("a rescan's entry beyond its first block".into());
                        }
                        let site = sites.get_mut(&i).expect("made");
                        let (x, e_fibre, wk) = enter(site, Target::Full(&w), order_of(v), v == V)?;
                        work += wk;
                        if v == V {
                            out.e_fibre = e_fibre;
                            out.start = i;
                        }
                        ws.push(Walker { at: i, x, done: false, round: 0.0 });
                    }
                    walkers = Some(ws);
                    arrive_all(&mut out, &sites, walkers.as_mut().expect("set"), path, paths, model, t_start, landing, &mut work)?;
                }
            }
        }
        let ws = walkers.as_mut().expect("started");
        for v in 0..VARIANTS {
            loop {
                let w = &ws[v];
                if w.done {
                    break;
                }
                let next = w.at + stride(v);
                if next > last {
                    ws[v].done = true;
                    break;
                }
                if next >= made {
                    break;
                }
                let (x, round, w) = advance(&sites, &mut out, v, ws[v].at, next, &ws[v].x, base)?;
                work += w;
                ws[v].at = next;
                ws[v].x = x;
                ws[v].round += round;
                work += arrive(&mut out, &sites, v, next, &ws[v].x, ws[v].round, path, paths, model, t_start, landing)?;
            }
        }
        // Let go of the sites no variant needs (and of the folds no start or landing reads).
        let keep_from = ws.iter().filter(|w| !w.done).map(|w| w.at).min().unwrap_or(usize::MAX);
        sites.retain(|&i, _| i >= keep_from);
        for (&i, s) in sites.iter_mut() {
            if i != out.start && !landing.contains(&i) {
                s.dual = None;
            }
        }
    }
    out.work = work;
    Ok(out)
}

/// The first reads of every variant at its start node.
#[allow(clippy::too_many_arguments)]
fn arrive_all(out: &mut Scanned, sites: &BTreeMap<usize, Site>, ws: &mut [Walker], path: &Path, paths: &Paths, model: &Model, t_start: f64, landing: &[usize], work: &mut Work) -> Result<(), String> {
    for (v, w) in ws.iter().enumerate() {
        *work += arrive(out, sites, v, w.at, &w.x, w.round, path, paths, model, t_start, landing)?;
    }
    Ok(())
}

/// Variant v from node a to node b: a's cell to the boundary, the hand-over, b's cell to b (§9.5, §9.6); V's maps
/// recorded. Work: counted.
fn advance(sites: &BTreeMap<usize, Site>, out: &mut Scanned, v: usize, a: usize, b: usize, x: &[C64], base: usize) -> Result<(Vec<C64>, f64, Work), String> {
    let mut work = Work::default();
    let (sa, sb) = (&sites[&a], &sites[&b]);
    let delta = 0.5 * (sb.t - sa.t);
    let (o, n_sub) = (order_of(v), substeps(v, base));
    let cell_a = cell(sa, o);
    let cell_b = cell(sb, o);
    let z = match &sa.kind {
        Kind::Slow(s) => Some(s.lift(o, delta, &mut work)),
        Kind::Whole(_) => None,
    };
    let (t, w) = Transfer::of(sa, sb)?;
    work += w;
    if v == V {
        let (u_out, r1, w1) = cell_a.map(0.0, delta, n_sub)?;
        let (hand, w2) = matrix(&t, sa, z.as_ref());
        let (u_in, r2, w3) = cell_b.map(-delta, 0.0, n_sub)?;
        work += w1 + w2 + w3;
        let round = r1 + r2;
        let (x1, w1) = u_out.apply(x);
        let (x2, w2) = hand.apply(&x1);
        let (x3, w3) = u_in.apply(&x2);
        work += w1 + w2 + w3;
        if let Some((_, r)) = out.records.last_mut().filter(|(i, _)| *i == a) {
            r.u_out = Some(u_out);
            r.hand = Some(hand);
        }
        out.pending_in = Some((b, u_in));
        return Ok((x3, round, work));
    }
    let (x1, r1, w1) = cell_a.advance(x, 0.0, delta, n_sub)?;
    let (wf, w2) = full(sa, &x1, z.as_ref());
    let (x2, w3) = t.apply(&wf);
    let (x3, r2, w4) = cell_b.advance(&x2, -delta, 0.0, n_sub)?;
    work += w1 + w2 + w3 + w4;
    Ok((x3, r1 + r2, work))
}

/// A site's cell for the lift order o (the whole sector's one cell for every variant).
fn cell(site: &Site, o: usize) -> &super::cell::Cell {
    match &site.kind {
        Kind::Slow(s) => &s.cells[o],
        Kind::Whole(c) => c,
    }
}

/// Variant v read at node i (§9.9); V's record, sufficiency and landing; the window entries. Work: counted.
#[allow(clippy::too_many_arguments)]
fn arrive(out: &mut Scanned, sites: &BTreeMap<usize, Site>, v: usize, i: usize, x: &[C64], round: f64, path: &Path, paths: &Paths, model: &Model, t_start: f64, landing: &[usize]) -> Result<Work, String> {
    let mut work = Work::default();
    let site = &sites[&i];
    let o = order_of(v);
    let z = match &site.kind {
        Kind::Slow(s) => Some(s.lift(o, 0.0, &mut work)),
        Kind::Whole(_) => None,
    };
    let (w, wk) = full(site, x, z.as_ref());
    work += wk;
    let (mut read, wk) = reading(site, &w, v != A && v != N);
    read.round = round;
    work += wk;
    // The window entries: the first separated node of each window the variant reads.
    let offset = site.t - path.start;
    for (wi, win) in paths.windows.iter().enumerate() {
        if offset >= win.0 && offset <= win.1 && site.separated() && out.entries[wi][v].is_none() {
            out.entries[wi][v] = Some((i, w.clone()));
        }
    }
    if v == V {
        let (mut rec, wk) = record(site, x, &read, model);
        work += wk;
        if let Some((b, u_in)) = out.pending_in.take() {
            if b == i {
                rec.u_in = Some(u_in);
            }
        }
        out.records.push((i, rec));
        if let Kind::Slow(s) = &site.kind {
            let (d, wk) = sufficiency(site, s, x, read.trace, (site.t - t_start).min(s.memory));
            work += wk;
            out.checks.push(Check { node: i, d, solve: s.solve_error, ratio: s.fold.c });
            if landing.contains(&i) {
                if let Some(l) = landed(site, &read.rho, &mut work) {
                    out.landed.push(Landed { node: i, ..l });
                }
            }
        }
    }
    out.reads[v].push((i, read));
    Ok(work)
}

/// d_k at a node (§7.4): inst_r = rows of [0; ΔX̃ρ_P] over tr; rate_r = |rows of the lifted B_S·C_F·ΔX̃ρ_P| over tr;
/// d_k = max_r |inst_r| + rate_r·span, span = min(t − t_start, 1/ν_min). Work: ≈ 2q·s + r·q + s·r and two readings.
fn sufficiency(site: &Site, s: &super::site::Slow, x: &[C64], trace: f64, span: f64) -> (f64, Work) {
    let mut work = Work::default();
    let d = site.sector.dimension;
    let (u1, w) = s.fold.dx.apply(x);
    work += w;
    let zero = vec![C64::ZERO; s.p().len()];
    let inst_w = super::parts::assemble(d, s.p(), &s.q, &zero, &u1);
    let (inst, _, w) = rows_of(site, &inst_w);
    work += w;
    let (cu, w1) = s.fold.c_f.apply(&u1);
    let (u2, w2) = s.fold.b_s.apply(&cu);
    work += w1 + w2;
    let z = s.lift(V, 0.0, &mut work);
    let (rate_w, w) = full(site, &u2, Some(&z));
    work += w;
    let (rate, _, w) = rows_of(site, &rate_w);
    work += w;
    let dk = inst.iter().zip(&rate).map(|(a, b)| (a.abs() + b.abs() * span) / trace.abs()).fold(0.0, f64::max);
    (dk, work)
}

/// The landing at a marked separated node (§12): ρ_L = Σ_c L_cρL_c†/λ, n_opt by `Landing::at` on the node's dual,
/// and Σ_c b_c,a²·λ_c. None where nothing scatters or the node holds no dual. Work: counted.
pub(crate) fn landed(site: &Site, rho: &Mat, work: &mut Work) -> Option<Landed> {
    let dual = site.dual.as_ref()?;
    let Kind::Slow(s) = &site.kind else { return None };
    let n = rho.rows;
    let mut l = Mat::zeros(n, n);
    let mut rate = 0.0;
    let mut kicks = [0.0; 3];
    for j in &site.lab.jumps {
        let (kick, lambda, w) = super::lab::kick(j, rho);
        *work += w;
        let (lr, w1) = Mat::mul(&j.value, rho);
        let (lrl, w2) = Mat::mul(&lr, &j.value.adjoint());
        *work += w1 + w2;
        *work += l.add_scaled(C64::ONE, &lrl);
        rate += lambda;
        for a in 0..3 {
            kicks[a] += kick[a] * kick[a] * lambda;
        }
    }
    if rate <= 0.0 {
        return None;
    }
    for x in l.data.iter_mut() {
        *x = x.scale(1.0 / rate);
    }
    let (landing, w) = Landing::at(&site.sector, &site.eig, &s.fold, dual, &l).ok()?;
    *work += w;
    Some(Landed { node: 0, excess: landing.excess, error: landing.error, kicks })
}
