//! One forward scan of one model along one path (spec `16_refold_paths.md` §9.2 P1, §9.4–§9.9): every variant at
//! once; the nodes made in blocks of B = 2 -- F7's least look-ahead, whatever the pool (the coordinator's ruling of
//! 2026-11-25, round 17: the blocks are made in sequence, so a larger B only held more Sites: PGC3D's run's end at 16
//! threads 66.9 s with B = 32, 24.6 s with B = 8) -- and taken in node order; a node's Rates kept with it until the
//! next block's Site needs it; a Site let go once the slowest variant has passed it, so at most 4 + 1 + B are held
//! (§9.7). One layer of parallelism only, between the paths (`walk_model`): with the blocks in parallel too the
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
use super::record::{record, Maps, Record};
use super::site::{order_of, stride, substeps, Kind, Making, Site, A, N, V, VARIANTS, VF};
use motion_model::riccati::Rates;
use motion_model::NodeRef;
use super::start::{enter, Target};
use super::{Path, Paths};
use crate::landing::Landing;
use motion_core::{Mat, Vec3, Work, C64};
use motion_model::Model;
use std::collections::BTreeMap;

/// Where the variants begin: the scout's ground block at the path's first separated node, a rescan's entry (per
/// variant its node and lifted state, §9.10), or an extension's stations (§6: per variant its last station before the
/// old path's last node, the path's start node, and V's record at its station, whose U_out and T the next stretch
/// writes).
pub(crate) enum Begin {
    Scout(Vec<C64>),
    Entry([(usize, Vec<C64>); VARIANTS]),
    Resume { stations: [Station; VARIANTS], start: usize, record: Option<(usize, Record)>, maps: Maps },
}

/// A variant's state at a node it stood at (spec §6, §14 "路径末端的态"): the node, the state (s, or d on the whole
/// sector) and the lattice rounding accumulated from the start.
#[derive(Clone, Debug)]
pub(crate) struct Station {
    pub at: usize,
    pub x: Vec<C64>,
    pub round: f64,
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
    /// V's records, by node, consecutive; their maps in `maps`.
    pub records: Vec<(usize, Record)>,
    /// The path's block of the records' maps (an extension's: the walk's it goes on from).
    pub maps: Maps,
    pub checks: Vec<Check>,
    pub landed: Vec<Landed>,
    /// Per window (by its place in the grid, `Paths::window_ids`), per variant the entry (node, lifted state) where
    /// the window holds one of the variant's separated nodes.
    pub entries: BTreeMap<u64, [Option<(usize, Vec<C64>)>; VARIANTS]>,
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
    /// Per variant its last station before the path's last node (where it stood at the last node, the one before),
    /// kept for an extension alone (§6, §9.10); none where the scan stopped short or the variant never stood before
    /// the last node.
    pub stations: [Option<Station>; VARIANTS],
}

/// One variant on its way.
struct Walker {
    at: usize,
    x: Vec<C64>,
    done: bool,
    /// The lattice rounding accumulated from the start (relative).
    round: f64,
    /// Its station before the last advance.
    prev: Option<Station>,
}

/// The scan of `model` along `path` from node `from` on, with the slow set of `k` ground-like pairs (all the sector
/// where `whole`), V's sub-steps `base` a half cell; `landing` the nodes marked for the dual; `bridge` a rescan's old (k, whole), its node before the
/// entry made again with them for the bridge. Where a node does not separate and P `can_grow`, the scan ends before
/// it (its check kept false: P grows from its window's entry, §4.5, §9.10). Err where a node cannot be made, or where
/// no node separates and P cannot grow. Work: every node's, cell's, hand-over's and reading's, counted.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan(paths: &Paths, path: &Path, model: &Model, reference: bool, k: usize, whole: bool, can_grow: bool, base: usize, from: usize, mut begin: Begin, landing: &[usize], bridge: Option<(usize, bool)>, width: &super::Width) -> Result<Scanned, String> {
    // LIMIT-K round 4 (ZLC_KPROTO): the reference's scan on the prototype's nodes (selk::scanp; None: not handled).
    if crate::selk::scanp::wanted_cand(reference, whole, bridge.is_some(), &begin) {
        if let Some(r) = crate::selk::scanp::scan_cand(paths, path, model, k, can_grow, base, from, &mut begin, landing) {
            return r;
        }
    }
    if crate::selk::scanp::wanted(reference, whole, bridge.is_some(), &begin) {
        if let Some(r) = crate::selk::scanp::scan_ref(paths, path, model, k, can_grow, base, from, &mut begin, landing) {
            return r;
        }
    }
    use motion_core::kt;
    let kb = if reference { kt::P_BASE } else { kt::C_BASE };
    let _gk = kt::enter(kb + kt::OTHER);
    let nodes = &path.nodes;
    let path_end = nodes.len().checked_sub(1).ok_or("a path without nodes")?;
    // The scan's last node: the path's, or the one before a node that failed its check while P can grow.
    let mut last = path_end;
    let mut stopped = false;
    // The pipeline's reach: `width` Sites in the making at once (the threads the path jobs leave, `walk_kept_many`),
    // F7's least look-ahead 2 at least (the next node's Rates made before a node's Site) (spec 16 §9.7).
    let block_now = || width.now().max(2);
    let blocks = &model.structure().blocks;
    // LIMIT-Y6 research (ZLC_Y6=splitsite): a split model of one exact block walked on its parts (`site_making`'s).
    let blocks: &[Vec<usize>] = if crate::study::y6("splitsite") && model.split().split && blocks.len() == 1 && model.split().parts.len() == 1 { &model.split().parts[0] } else { blocks };
    let states = &model.retained().states;
    let making = Making {
        blocks,
        ground: reference.then(|| blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < motion_atom::GROUND).count()).collect()),
        hbar_over_mass: model.scene().hbar_over_mass(),
        p_states: states,
        q_states: &model.fold_plan().q,
    };
    if let Ok(span) = std::env::var("ZLC_FLOQNODE") {
        let span: f64 = span.parse().unwrap_or(50.0);
        let want_n: usize = std::env::var("ZLC_FLOQPATH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        static TESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if states.len() == want_n && crate::study_floq::READINGS.lock().unwrap().is_some() && !TESTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
            let gs: Vec<usize> = (0..states.len()).filter(|&j| states[j] < motion_atom::GROUND).collect();
            let make = |t: f64| -> Option<motion_model::NodeRef> {
                let (r, kappa) = crate::study_floq::interp(t)?;
                model.point_node(r, kappa, t, super::site::BARE).ok()
            };
            crate::study_floq::node_spacing_test(&make, &gs, span);
        }
    }
    if std::env::var("ZLC_FLOQPATH").is_ok() {
        let want_n: usize = std::env::var("ZLC_FLOQPATH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        static WALKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if states.len() == want_n && !WALKED.swap(true, std::sync::atomic::Ordering::SeqCst) {
            let gs: Vec<usize> = (0..states.len()).filter(|&j| states[j] < motion_atom::GROUND).collect();
            eprintln!("FLOQPATH path: {} nodes, t {:.3}..{:.3} us, first spacing {:.4} us", nodes.len(), nodes[0].0, nodes[nodes.len() - 1].0, nodes.get(1).map_or(0.0, |x| x.0 - nodes[0].0));
            let fine = crate::study_floq::fine_nodes();
            let list: &[(f64, motion_core::Vec3, motion_core::Vec3)] = if fine.is_empty() { nodes } else { &fine };
            eprintln!("FLOQPATH walking {} nodes ({}), t {:.3}..{:.3}", list.len(), if fine.is_empty() { "the path's" } else { "fine, Hermite between the walk's readings" }, list[0].0, list[list.len() - 1].0);
            for &(t, r, kappa) in list.iter() {
                let Ok(node) = model.point_node(r, kappa, t, super::site::BARE) else { eprintln!("FLOQPATH: node failed at {t}"); break };
                crate::study_floq::path_node(&node, t, &gs);
                if crate::study_floq::PATH.lock().unwrap().as_ref().is_some_and(|r| r.done()) { break; }
            }
            eprintln!("FLOQPATH path walk over");
        }
    }
    let mut work = Work::default();
    let mut made_nodes: BTreeMap<usize, (NodeRef, Rates)> = BTreeMap::new();
    let mut sites: BTreeMap<usize, Site> = BTreeMap::new();
    let mut made = from;
    let mut out = Scanned {
        reads: Default::default(),
        records: Vec::new(),
        maps: match &mut begin {
            Begin::Resume { maps, .. } => std::mem::take(maps),
            _ => Maps::default(),
        },
        checks: Vec::new(),
        landed: Vec::new(),
        entries: BTreeMap::new(),
        separated: BTreeMap::new(),
        slow_k: BTreeMap::new(),
        checked: BTreeMap::new(),
        bridge: None,
        e_fibre: 0.0,
        start: from,
        memory: 0.0,
        work: Work::default(),
        pending_in: None,
        stations: Default::default(),
    };
    let mut walkers: Option<Vec<Walker>> = None;
    // LIMIT-G round 4 (ZLC_LEAN): V's states by node, which A, N and V_F take on frozen nodes.
    let mut vx: BTreeMap<usize, (Vec<C64>, f64)> = BTreeMap::new();
    let begin_nodes: Vec<usize> = match &begin { Begin::Entry(e) => e.iter().map(|x| x.0).collect(), _ => Vec::new() };
    let mut entry_states: Option<[(usize, Vec<C64>); VARIANTS]> = match &begin {
        Begin::Entry(e) => Some(e.clone()),
        Begin::Scout(_) | Begin::Resume { .. } => None,
    };
    let mut t_start = nodes[from].0;
    // An extension goes on from its stations as they stood (no entry solved: the same P, the same states).
    if let Begin::Resume { stations, start, record, .. } = &begin {
        walkers = Some(stations.iter().map(|s| Walker { at: s.at, x: s.x.clone(), done: false, round: s.round, prev: None }).collect());
        out.start = *start;
        t_start = nodes[*start].0;
        out.records.extend(record.iter().cloned());
    }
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
    // The nodes and their Sites made ahead as a pipeline on the pool (spec 16 §9.7; the coordinator's ruling of
    // 2026-11-25, round 17 supplement 3): a node's point node and Rates (stage A), then its Site once its neighbours'
    // Rates stand (stage B), at most `block` Sites ahead of the variants; each taken in node order as soon as it is
    // made, no block waiting for its slowest. Each Site depends on its own node and its neighbours' Rates alone, and
    // the work is booked in node order: the result is the one made one by one, bit for bit.
    type Point = std::sync::Arc<(NodeRef, Rates)>;
    type MadeSite = Result<(Option<Site>, Work), String>;
    let count = nodes.len();
    let stage_a: Vec<std::sync::Mutex<Option<Result<(Point, Work), String>>>> = (0..count).map(|_| std::sync::Mutex::new(None)).collect();
    let stage_b: Vec<std::sync::Mutex<Option<MadeSite>>> = (0..count).map(|_| std::sync::Mutex::new(None)).collect();
    let mut points: BTreeMap<usize, Point> = made_nodes.into_iter().map(|(i, p)| (i, std::sync::Arc::new(p))).collect();
    let mut spawned_a: Vec<bool> = (0..count).map(|i| points.contains_key(&i)).collect();
    let mut spawned_b = vec![false; count];
    let making_ref = &making;
    // LIMIT-G round 9 (ZLC_SYNCENTRY): a rescan's entry nodes -- its start -- and their neighbours' points made here,
    // in the caller's thread, before any is handed to the pool: the entry stands when the walkers start, the bridge
    // taken onto it as it stands (LIMIT-G §56: the race of an entry's Site still on the pool).
    let sync_upto: Option<usize> = if std::env::var("ZLC_SYNCENTRY").is_ok() { begin_nodes.iter().copied().max() } else { None };
    let __scan_t = std::time::Instant::now();
    // LIMIT-Y2 (ZLC_YALL): every node of the scan made first -- all the points on the pool at once, then all the
    // Sites -- and only then walked in node order (the loop below finds every slot filled and spawns nothing).
    let yall = std::env::var("ZLC_YALL").is_ok() && sync_upto.is_none() && !stopped;
    let mut yall_built = 0.0;
    if yall {
        use rayon::prelude::*;
        let lo_i = made.saturating_sub(1);
        let want: Vec<usize> = (lo_i..=last).filter(|i| !points.contains_key(i)).collect();
        let made_points: Vec<(usize, Result<(Point, Work), String>)> = want
            .par_iter()
            .map(|&i| {
                let (t, r, kappa) = nodes[i];
                crate::study::set_big(reference);
                let made = (|| -> Result<(Point, Work), String> {
                    let node = model.point_node(r, kappa, t, super::site::READ)?;
                    let mut work = node.work();
                    let (rates, w) = if crate::study::lean() { (Rates::bare(t, kappa.map(|k| making_ref.hbar_over_mass * k)), motion_core::Work::default()) } else { Rates::of(&node, kappa.map(|k| making_ref.hbar_over_mass * k), t) };
                    work += w;
                    Ok((std::sync::Arc::new((node, rates)), work))
                })();
                (i, made)
            })
            .collect();
        for (i, m) in made_points {
            spawned_a[i] = true;
            *stage_a[i].lock().expect("a point's slot") = Some(m);
        }
        // The points in order (their work booked in node order), as the loop takes them.
        for i in lo_i..=last {
            if points.contains_key(&i) {
                continue;
            }
            let Some(done) = stage_a[i].lock().expect("a point's slot").take() else { break };
            let (pt, w) = done?;
            work += w;
            points.insert(i, pt);
        }
        let sites_made: Vec<(usize, MadeSite)> = (made..=last)
            .into_par_iter()
            .filter_map(|i| {
                let lo = if i > 0 { points.get(&(i - 1)).cloned() } else { None };
                let hi = if i < last { points.get(&(i + 1)).cloned() } else { None };
                let at = points.get(&i).cloned()?;
                if !(i == 0 || lo.is_some()) || !(i >= last || hi.is_some()) {
                    return None;
                }
                let dual = i == from || landing.contains(&i) || std::env::var("ZLC_YJF").is_ok();
                crate::study::set_big(reference);
                Some((i, Site::make(&at.0, lo.as_ref().map(|p| &p.1), &at.1, hi.as_ref().map(|p| &p.1), making_ref, k, whole, dual, can_grow)))
            })
            .collect();
        let mut sites_made = sites_made;
        if std::env::var("ZLC_YPRE").is_ok() && !crate::study::nojlin() && !crate::study::slow_interp() && !crate::study::interp() {
            // LIMIT-Y2 (ZLC_YPRE): V's stretches between neighbours (U_out, T, U_in) and the record's covectors made
            // here on the pool, as `advance` and `record` make them, so V's walk reads them.
            let made_sites: BTreeMap<usize, &Site> = sites_made.iter().filter_map(|(i, m)| match m { Ok((Some(s), _)) => Some((*i, s)), _ => None }).collect();
            let n_sub = substeps(V, base);
            let pairs: Vec<(usize, Result<(Mat, Mat, f64, Mat, f64, Work), String>)> = made_sites
                .keys()
                .copied()
                .filter(|i| made_sites.contains_key(&(i + 1)))
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|a| {
                    let (sa, sb) = (made_sites[&a], made_sites[&(a + 1)]);
                    let r = (|| -> Result<(Mat, Mat, f64, Mat, f64, Work), String> {
                        let mut work = Work::default();
                        let delta = 0.5 * (sb.t - sa.t);
                        let z_made: Option<Mat> = match &sa.kind {
                            Kind::Slow(_) if crate::study::lean() => None,
                            Kind::Slow(s) => Some(s.lift(0, delta, &mut work)),
                            Kind::Whole(_) => None,
                        };
                        let z: Option<&Mat> = match (&sa.kind, &z_made) {
                            (_, Some(m)) => Some(m),
                            (Kind::Slow(s), None) => Some(&s.fold.x),
                            _ => None,
                        };
                        let (t, w) = Transfer::of(sa, sb)?;
                        work += w;
                        let (u_out, r1, w1) = cell(sa, 0).map(0.0, delta, n_sub)?;
                        let (hand, w2) = matrix(&t, sa, z);
                        let (u_in, r2, w3) = cell(sb, 0).map(-delta, 0.0, n_sub)?;
                        work += w1 + w2 + w3;
                        Ok((u_out, hand, r1, u_in, r2, work))
                    })();
                    (a, r)
                })
                .collect();
            let covs: Vec<(usize, [Vec<C64>; 3], Work)> = made_sites
                .iter()
                .filter(|(_, s)| s.lab.force.is_some())
                .map(|(i, s)| (*i, *s))
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(i, s)| {
                    let mut w = Work::default();
                    let f = super::record::covectors_lifted(s, &mut w);
                    (i, f, w)
                })
                .collect();
            drop(made_sites);
            let mut by: BTreeMap<usize, &mut Site> = sites_made.iter_mut().filter_map(|(i, m)| match m { Ok((Some(s), _)) => Some((*i, s)), _ => None }).collect();
            for (a, r) in pairs {
                if let Ok((u_out, hand, r1, u_in, r2, w)) = r {
                    work += w;
                    if let Some(s) = by.get_mut(&a) {
                        s.pre_v = Some((u_out, hand, r1));
                    }
                    if let Some(s) = by.get_mut(&(a + 1)) {
                        s.pre_in = Some((u_in, r2));
                    }
                }
            }
            for (i, f, w) in covs {
                work += w;
                if let Some(s) = by.get_mut(&i) {
                    s.pre_force = Some(f);
                }
            }
        }
        for (i, m) in sites_made {
            spawned_b[i] = true;
            *stage_b[i].lock().expect("a Site's slot") = Some(m);
        }
        yall_built = __scan_t.elapsed().as_secs_f64();
    }
    // LIMIT-Y2: in place (the same as `scope` on a pool thread; on a job's own thread under ZLC_YALL its walk stays there).
    let early = rayon::in_place_scope(|scope| -> Result<bool, String> {
        let (stage_a, stage_b) = (&stage_a, &stage_b);
        loop {
            if walkers.as_ref().is_some_and(|w| w.iter().all(|w| w.done)) {
                break;
            }
            // The width as it stands at this hand-out (`Width`).
            let block = block_now();
            let mut progressed = false;
            if made <= last && !stopped {
                // Stage A: the points from the node before `made` up to `block` + 1 ahead, in order.
                let ahead = (made + block).max(sync_upto.map_or(0, |m| m + 1)).min(last);
                for i in made.saturating_sub(1)..=ahead {
                    if !spawned_a[i] {
                        spawned_a[i] = true;
                        let (t, r, kappa) = nodes[i];
                        let inline = sync_upto.is_some_and(|m| i <= m + 1);
                        let job = move || {
                            let made = (|| -> Result<(Point, Work), String> {
                                crate::study::set_big(reference);
                                let __t = crate::study::T::new();
                                let kb = if reference { motion_core::kt::P_BASE } else { motion_core::kt::C_BASE };
                                let _gp = motion_core::kt::enter(kb + motion_core::kt::POINT);
                                let node = model.point_node(r, kappa, t, super::site::READ)?;
                                drop(_gp);
                                let _gr = motion_core::kt::enter(kb + motion_core::kt::RATES);
                                let mut work = node.work();
                                __t.add("F1 point node", work.0);
                                let __t = crate::study::T::new();
                                let (rates, w) = if crate::study::lean() { (Rates::bare(t, kappa.map(|k| making_ref.hbar_over_mass * k)), motion_core::Work::default()) } else { Rates::of(&node, kappa.map(|k| making_ref.hbar_over_mass * k), t) };
                                work += w;
                                __t.add("F2 rates", w.0);
                                Ok((std::sync::Arc::new((node, rates)), work))
                            })();
                            *stage_a[i].lock().expect("a point's slot") = Some(made);
                        };
                        if inline { job() } else { scope.spawn(move |_| job()) }
                    }
                }
                // The points made, taken in order (their work booked in node order).
                for i in made.saturating_sub(1)..=ahead {
                    if points.contains_key(&i) {
                        continue;
                    }
                    let Some(done) = stage_a[i].lock().expect("a point's slot").take() else { break };
                    let (p, w) = done?;
                    work += w;
                    points.insert(i, p);
                    progressed = true;
                }
                // Stage B: the Sites whose neighbours' points stand, at most `block` ahead.
                for i in made..(made + block).max(sync_upto.map_or(0, |m| m + 1)).min(last + 1) {
                    if spawned_b[i] {
                        continue;
                    }
                    let lo = if i > 0 { points.get(&(i - 1)).cloned() } else { None };
                    let hi = if i < last { points.get(&(i + 1)).cloned() } else { None };
                    let (Some(at), true, true) = (points.get(&i).cloned(), i == 0 || lo.is_some(), i >= last || hi.is_some()) else { continue };
                    spawned_b[i] = true;
                    let dual = i == from || landing.contains(&i) || std::env::var("ZLC_YJF").is_ok();
                    let inline = sync_upto.is_some_and(|m| i <= m);
                    let job = move || {
                        crate::study::set_big(reference);
                        let __t = crate::study::T::new();
                        let _gs = motion_core::kt::enter(if reference { motion_core::kt::P_BASE } else { motion_core::kt::C_BASE } + motion_core::kt::SITE);
                        let made = Site::make(&at.0, lo.as_ref().map(|p| &p.1), &at.1, hi.as_ref().map(|p| &p.1), making_ref, k, whole, dual, can_grow);
                        if let Ok((_, w)) = &made { __t.add("=Site::make total", w.0); }
                        drop(_gs);
                        *stage_b[i].lock().expect("a Site's slot") = Some(made);
                    };
                    if inline { job() } else { scope.spawn(move |_| job()) }
                }
                // The Sites made, taken in node order as they come.
                while made <= last {
                    let Some(done) = stage_b[made].lock().expect("a Site's slot").take() else { break };
                    progressed = true;
                    let i = made;
                    let (s, w) = done?;
                    work += w;
                    let Some(s) = s else {
                        out.checked.insert(i, false);
                        stopped = true;
                        last = i.saturating_sub(1);
                        made = last + 1;
                        break;
                    };
                    out.separated.insert(i, s.slow());
                    out.slow_k.insert(i, if let Kind::Slow(sl) = &s.kind { Some(sl.p().len()) } else { None });
                    // LIMIT-K round 5 (ZLC_KDIMS): a candidate's node shape, once a scan.
                    if !reference && i == from && std::env::var("ZLC_KDIMS").is_ok() {
                        eprintln!("KDIMS candidate {} states node {i}: sector d {} kind {} n {}", model.retained().states.len(), s.sector.dimension, match &s.kind { Kind::Slow(sl) => format!("slow s {}", sl.p().len()), Kind::Whole(_) => "whole".into() }, s.lab.decay.rows);
                    }
                    if !whole {
                        out.checked.insert(i, s.separated() || s.y7_nogap());
                    }
                    if let Kind::Slow(sl) = &s.kind {
                        if sl.memory.is_finite() {
                            out.memory = out.memory.max(sl.memory);
                        }
                    }
                    if std::env::var("ZLC_YSIZE").is_ok() {
                        crate::study::size_report("made", reference, &s);
                    }
                    sites.insert(i, s);
                    made = i + 1;
                }
                points.retain(|&i, _| i + 1 >= made);
                if stopped && sites.keys().next().map_or(true, |&i| i > last) {
                    // Nothing before the failed node to walk.
                    out.work = work;
                    return Ok(true);
                }
                // LIMIT-G round 8 (ZLC_ENTRYWAIT): the bridge's node a taken only once node `from`'s Site is made.
                let wait = std::env::var("ZLC_ENTRYWAIT").is_ok() && !sites.contains_key(&from);
                let ready = sites.contains_key(&from) && !wait;
                if let (Some(b), Some(sb)) = (if ready || std::env::var("ZLC_SYNCENTRY").is_err() { before.take() } else { None }, sites.get(&from)) {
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
            if !progressed && walkers.is_none() && made <= last && !stopped && !sites.contains_key(&made.saturating_sub(1)) {
                // Nothing made yet to start from: help the pool, then look again.
                let _gw = kt::enter(kb + kt::WAIT);
                let __t = std::time::Instant::now();
                let __y = rayon::yield_now();
                let __dt = __t.elapsed().as_secs_f64();
                crate::study::set_big(reference);
                match __y {
                    Some(rayon::Yield::Executed) => crate::study::add("=scan yield: ran a task", 0.0, __dt),
                    _ => {
                        std::thread::yield_now();
                        crate::study::add("=scan yield: idle", 0.0, __t.elapsed().as_secs_f64());
                    }
                }
                continue;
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
                                    ws.push(Walker { at: i, x, done: false, round: 0.0, prev: None });
                                }
                                out.start = i;
                                t_start = nodes[i].0;
                                walkers = Some(ws);
                                { let _ga = kt::enter(kb + kt::READ); arrive_all(&mut out, &sites, walkers.as_mut().expect("set"), paths, model, t_start, landing, &mut work)?; }
                            }
                            None if stopped => {
                                out.work = work;
                                return Ok(true);
                            }
                            None if made > last => return Err("a path without a separated node".into()),
                            None => {
                                sites.clear();
                                continue;
                            }
                        }
                    }
                    Begin::Resume { .. } => return Err("an extension's stations not set".into()),
                    Begin::Entry(_) if std::env::var("ZLC_ENTRYWAIT").is_ok()
                        && entry_states.as_ref().is_some_and(|st| st.iter().any(|(i, _)| !sites.contains_key(i) && *i >= made))
                        && !stopped =>
                    {
                        // LIMIT-G round 8: an entry node not made yet (its Site still being made on the pool, the
                        // point nodes ahead of it): wait for it, not "beyond its first block".
                        let _ = rayon::yield_now();
                        continue;
                    }
                    Begin::Entry(_) => {
                        let states = entry_states.take().expect("once");
                        let mut ws = Vec::with_capacity(VARIANTS);
                        for (v, (i, w)) in states.into_iter().enumerate() {
                            if !sites.contains_key(&i) {
                                if stopped {
                                    out.work = work;
                                    return Ok(true);
                                }
                                eprintln!("DIAGENTRY variant {v} entry node {i}; from {from}; made {made}; sites {:?}; points {:?}; entries {:?}", sites.keys().collect::<Vec<_>>(), points.keys().collect::<Vec<_>>(), begin_nodes);
                                return Err("a rescan's entry beyond its first block".into());
                            }
                            let site = sites.get_mut(&i).expect("made");
                            let (x, e_fibre, wk) = enter(site, Target::Full(&w), order_of(v), v == V)?;
                            work += wk;
                            if v == V {
                                out.e_fibre = e_fibre;
                                out.start = i;
                            }
                            ws.push(Walker { at: i, x, done: false, round: 0.0, prev: None });
                        }
                        walkers = Some(ws);
                        { let _ga = kt::enter(kb + kt::READ); arrive_all(&mut out, &sites, walkers.as_mut().expect("set"), paths, model, t_start, landing, &mut work)?; }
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
                    if crate::study::lean() && (v == A || v == N || v == VF) && matches!(sites[&ws[v].at].kind, Kind::Slow(_)) && matches!(sites[&next].kind, Kind::Slow(_)) {
                        if !vx.contains_key(&ws[v].at) && ws[V].at == ws[v].at {
                            vx.insert(ws[V].at, (ws[V].x.clone(), ws[V].round));
                        }
                        static CHECKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                        if let Some((xv, _)) = vx.get(&ws[v].at) {
                            if CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
                                let d = xv.iter().zip(&ws[v].x).map(|(a, b)| (*a - *b).norm_sqr()).sum::<f64>().sqrt();
                                let nrm = xv.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
                                eprintln!("LEANCHECK variant {v} at node {}: |x - x_V| {d:.3e} (|x_V| {nrm:.3e})", ws[v].at);
                            }
                        }
                        let Some((x, round)) = vx.get(&next).cloned() else { break };
                        ws[v].prev = Some(Station { at: ws[v].at, x: ws[v].x.clone(), round: ws[v].round });
                        ws[v].at = next;
                        ws[v].x = x;
                        ws[v].round = round;
                        let __w = { let _ga = kt::enter(kb + kt::READ); arrive(&mut out, &sites, v, next, &ws[v].x, ws[v].round, paths, model, t_start, landing)? };
                        work += __w;
                        continue;
                    }
                    crate::study::set_big(reference);
                    let __t = crate::study::T::new();
                    let (x, round, w) = { let _gv = kt::enter(kb + kt::ADV); advance(&sites, &mut out, v, ws[v].at, next, &ws[v].x, base)? };
                    work += w;
                    __t.add(["adv V(maps)", "adv A", "adv N", "adv V2", "adv V4", "adv VF"][v], w.0);
                    ws[v].prev = Some(Station { at: ws[v].at, x: ws[v].x.clone(), round: ws[v].round });
                    ws[v].at = next;
                    ws[v].x = x;
                    ws[v].round += round;
                    if v == V && crate::study::lean() {
                        if !vx.contains_key(&ws[V].prev.as_ref().map_or(usize::MAX, |p| p.at)) {
                            if let Some(p) = &ws[V].prev { vx.insert(p.at, (p.x.clone(), p.round)); }
                        }
                        vx.insert(next, (ws[V].x.clone(), ws[V].round));
                    }
                    crate::study::set_big(reference);
                    let __t = crate::study::T::new();
                    let __w = { let _ga = kt::enter(kb + kt::READ); arrive(&mut out, &sites, v, next, &ws[v].x, ws[v].round, paths, model, t_start, landing)? };
                    work += __w;
                    __t.add(["=arrive V", "arrive A", "arrive N", "arrive V2", "arrive V4", "arrive VF"][v], __w.0);
                }
            }
            // Let go of the sites no variant needs (and of the folds no start or landing reads).
            let keep_from = ws.iter().filter(|w| !w.done).map(|w| w.at).min().unwrap_or(usize::MAX);
            if std::env::var("ZLC_YSIZE").is_ok() {
                for (_, s) in sites.range(..keep_from) {
                    crate::study::size_report("let go", reference, s);
                }
            }
            sites.retain(|&i, _| i >= keep_from);
            vx.retain(|&i, _| i >= keep_from);
            for (&i, s) in sites.iter_mut() {
                if i != out.start && !landing.contains(&i) && std::env::var("ZLC_YJF").is_err() {
                    s.dual = None;
                }
            }
            if !progressed && !stopped && made <= last {
                // Waiting for the next Site: help the pool, then look again.
                let _gw = kt::enter(kb + kt::WAIT);
                let __t = std::time::Instant::now();
                let __y = rayon::yield_now();
                let __dt = __t.elapsed().as_secs_f64();
                crate::study::set_big(reference);
                match __y {
                    Some(rayon::Yield::Executed) => crate::study::add("=scan yield: ran a task", 0.0, __dt),
                    _ => {
                        std::thread::yield_now();
                        crate::study::add("=scan yield: idle", 0.0, __t.elapsed().as_secs_f64());
                    }
                }
            }
        }
        Ok(false)
    })?;
    crate::study::set_big(reference);
    crate::study::add("=scan wall (per scan)", 0.0, __scan_t.elapsed().as_secs_f64());
    if yall && std::env::var("ZLC_YALL_LOG").is_ok() {
        eprintln!("YALL scan {} nodes {}..={}: built {:.3} s, walked {:.3} s", if reference { "reference" } else { "candidate" }, from, last, yall_built, __scan_t.elapsed().as_secs_f64() - yall_built);
    }
    if early {
        return Ok(out);
    }
    // The stations an extension goes on from (§6): each variant's last before the path's last node.
    if !stopped {
        if let Some(ws) = walkers {
            for (v, w) in ws.into_iter().enumerate() {
                out.stations[v] = if w.at == path_end { w.prev } else { Some(Station { at: w.at, x: w.x, round: w.round }) };
            }
        }
    }
    out.work = work;
    Ok(out)
}

/// The first reads of every variant at its start node.
#[allow(clippy::too_many_arguments)]
fn arrive_all(out: &mut Scanned, sites: &BTreeMap<usize, Site>, ws: &mut [Walker], paths: &Paths, model: &Model, t_start: f64, landing: &[usize], work: &mut Work) -> Result<(), String> {
    for (v, w) in ws.iter().enumerate() {
        *work += arrive(out, sites, v, w.at, &w.x, w.round, paths, model, t_start, landing)?;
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
    if v == V && !crate::study::nojlin() && b == a + 1 {
        if let (Some((u_out, hand, r1)), Some((u_in, r2))) = (&sa.pre_v, &sb.pre_in) {
            // LIMIT-Y2 (ZLC_YPRE): the stretch made with the nodes (its work booked there).
            let (x1, w1) = u_out.apply(x);
            let (x2, w2) = hand.apply(&x1);
            let (x3, w3) = u_in.apply(&x2);
            work += w1 + w2 + w3;
            if out.records.last().is_some_and(|(i, _)| *i == a) {
                let (u_out, hand) = (out.maps.put(u_out), out.maps.put(hand));
                let (_, r) = out.records.last_mut().expect("the node's record");
                r.u_out = Some(u_out);
                r.hand = Some(hand);
            }
            out.pending_in = Some((b, u_in.clone()));
            return Ok((x3, r1 + r2, work));
        }
    }
    let __t = crate::study::T::new();
    let __w0 = work.0;
    // LIMIT-G round 4 (ZLC_LEAN): on a frozen node Z = X̃ itself (every order nought), read in place, not copied.
    let z_made: Option<Mat> = match &sa.kind {
        Kind::Slow(_) if crate::study::lean() => None,
        Kind::Slow(s) => Some(s.lift(o, delta, &mut work)),
        Kind::Whole(_) => None,
    };
    let z: Option<&Mat> = match (&sa.kind, &z_made) {
        (_, Some(m)) => Some(m),
        (Kind::Slow(s), None) => Some(&s.fold.x),
        _ => None,
    };
    if v == V { __t.add(" .advV lift Z", work.0 - __w0); }
    let __t = crate::study::T::new();
    let (t, w) = Transfer::of(sa, sb)?;
    work += w;
    if v == V { __t.add(" .advV transfer", w.0); }
    if crate::study::slow_interp() {
        if let (Kind::Slow(slo_a), Kind::Slow(slo_b)) = (&sa.kind, &sb.kind) {
            let h = sb.t - sa.t;
            let (hand, back) = if std::env::var("ZLC_DIFFMAN").is_ok() && slo_a.p().len() == slo_b.p().len() {
                // LIMIT-G: b's manifold [I; X̃_b] brought to a's dressed coordinates, its P part u_P: the b slow
                // coordinates of an a-coordinate state on b's manifold are u_P⁻¹ x (hand), b's Λ in a's u_P Λ_b u_P⁻¹.
                let (tb, w) = Transfer::of(sb, sa)?;
                work += w;
                let d = sa.sector.dimension;
                let s = slo_a.p().len();
                let mut up = Mat::zeros(s, s);
                for j in 0..s {
                    let mut e = vec![C64::ZERO; s];
                    e[j] = C64::ONE;
                    let xq: Vec<C64> = (0..slo_b.q.len()).map(|r| slo_b.fold.x[(r, j)]).collect();
                    let col_b = super::parts::assemble(d, slo_b.p(), &slo_b.q, &e, &xq);
                    let (col_a, w) = tb.apply_blocks(&col_b);
                    work += w;
                    for (i, &pi) in slo_a.p().iter().enumerate() {
                        up[(i, j)] = col_a[pi];
                    }
                }
                let inv = inverse(&up).ok_or("LIMIT-G: u_P singular")?;
                work += Work(motion_core::COMPLEX * (s * s * s) as f64);
                (inv, up)
            } else {
                let za = slo_a.lift(o, 0.0, &mut work);
                let zb = slo_b.lift(o, 0.0, &mut work);
                let (hand, w1) = matrix(&t, sa, Some(&za));
                let (tb, w2) = Transfer::of(sb, sa)?;
                let (back, w3) = matrix(&tb, sb, Some(&zb));
                work += w1 + w2 + w3;
                (hand, back)
            };
            let la = &slo_a.fold.lambda;
            let (m1, w4) = Mat::mul(&slo_b.fold.lambda, &hand);
            let (lb, w5) = Mat::mul(&back, &m1);
            let (p1, w6) = Mat::mul(&lb, la);
            let (p2, w7) = Mat::mul(la, &lb);
            work += w4 + w5 + w6 + w7;
            let n = la.rows;
            let mut g = Mat::zeros(n, n);
            for i in 0..n * n {
                g.data[i] = (la.data[i] + lb.data[i]).scale(0.5) + (p1.data[i] - p2.data[i]).scale(h / 12.0);
            }
            let zero = Mat::zeros(n, n);
            let (cellm, _) = super::cell::cells(&g, &zero, &zero)?;
            if v == V && !crate::study::nojlin() {
                let (u_out, r1, w1) = cellm.map(0.0, h, 1)?;
                let u_in = Mat::identity(hand.rows);
                let (x1, w2) = u_out.apply(x);
                let (x3, w3) = hand.apply(&x1);
                work += w1 + w2 + w3;
                if out.records.last().is_some_and(|(i, _)| *i == a) {
                    let (u_out, hand) = (out.maps.put(&u_out), out.maps.put(&hand));
                    let (_, r) = out.records.last_mut().expect("the node's record");
                    r.u_out = Some(u_out);
                    r.hand = Some(hand);
                }
                out.pending_in = Some((b, u_in));
                return Ok((x3, r1, work));
            }
            let (x1, r1, w1) = cellm.advance(x, 0.0, h, 1)?;
            let (x3, w2) = hand.apply(&x1);
            work += w1 + w2;
            return Ok((x3, r1, work));
        }
    }
    if crate::study::interp() {
        let (tb, w) = Transfer::of(sb, sa)?;
        work += w;
        static CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !CHECKED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let (p, _) = t.apply(x);
            let (q, _) = t.apply_blocks(x);
            let diff = p.iter().zip(&q).map(|(a, b)| (*a - *b).norm_sqr()).fold(0.0f64, f64::max).sqrt();
            let (back, _) = tb.apply_blocks(&q);
            let inv = back.iter().zip(x).map(|(a, b)| (*a - *b).norm_sqr()).fold(0.0f64, f64::max).sqrt();
            eprintln!("INTERPCHECK blockwise vs elementwise {diff:.3e}; T_ba T_ab - I on x {inv:.3e}; |x| {:.3e}", x.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt());
        }
        let ab = |y: &[C64], wk: &mut Work| { let (r, w) = t.apply_blocks(y); *wk += w; r };
        let ba = |y: &[C64], wk: &mut Work| { let (r, w) = tb.apply_blocks(y); *wk += w; r };
        if let Some(ya) = super::cell::interp_advance(cell_a, cell_b, &ab, &ba, x, sb.t - sa.t, 2 * n_sub, &mut work) {
            let (yb, w) = t.apply_blocks(&ya);
            work += w;
            return Ok((yb, 0.0, work));
        }
    }
    if v == V && !crate::study::nojlin() {
        let __t = crate::study::T::new();
        let (u_out, r1, w1) = cell_a.map(0.0, delta, n_sub)?;
        __t.add(" .advV cell maps (out)", w1.0);
        let __t = crate::study::T::new();
        let (hand, w2) = matrix(&t, sa, z);
        __t.add(" .advV hand matrix", w2.0);
        let __t = crate::study::T::new();
        let (u_in, r2, w3) = cell_b.map(-delta, 0.0, n_sub)?;
        __t.add(" .advV cell maps (in)", w3.0);
        work += w1 + w2 + w3;
        let round = r1 + r2;
        let (x1, w1) = u_out.apply(x);
        let (x2, w2) = hand.apply(&x1);
        let (x3, w3) = u_in.apply(&x2);
        work += w1 + w2 + w3;
        if out.records.last().is_some_and(|(i, _)| *i == a) {
            let (u_out, hand) = (out.maps.put(&u_out), out.maps.put(&hand));
            let (_, r) = out.records.last_mut().expect("the node's record");
            r.u_out = Some(u_out);
            r.hand = Some(hand);
        }
        out.pending_in = Some((b, u_in));
        return Ok((x3, round, work));
    }
    let (x1, r1, w1) = cell_a.advance(x, 0.0, delta, n_sub)?;
    let (wf, w2) = full(sa, &x1, z);
    let (x2, w3) = t.apply(&wf);
    let (x3, r2, w4) = cell_b.advance(&x2, -delta, 0.0, n_sub)?;
    if crate::study::diag() {
        let fin = |v: &[C64]| v.iter().all(|z| z.re.is_finite() && z.im.is_finite());
        if fin(x) && !fin(&x3) {
            let lam = match &sa.kind { Kind::Slow(sl) => format!("slow k {}", sl.p().len()), Kind::Whole(_) => "whole".into() };
            let zf = z.map(|m| m.data.iter().all(|q| q.re.is_finite() && q.im.is_finite()));
            eprintln!("DIAGNAN variant {v} {a}->{b} t {:.2}->{:.2} delta {delta:.3} n_sub {n_sub} kind {lam}: after cell_a {} lift finite {:?} after full {} after transfer {} after cell_b {}; |x| {:.3e} |x1| {:.3e}", sa.t, sb.t, fin(&x1), zf, fin(&wf), fin(&x2), fin(&x3), x.iter().map(|q| q.norm_sqr()).sum::<f64>().sqrt(), x1.iter().map(|q| q.norm_sqr()).sum::<f64>().sqrt());
        }
    }
    work += w1 + w2 + w3 + w4;
    Ok((x3, r1 + r2, work))
}

/// LIMIT-G: a small complex inverse by Gauss–Jordan with partial pivoting.
fn inverse(a: &Mat) -> Option<Mat> {
    let n = a.rows;
    let mut m = a.clone();
    let mut inv = Mat::identity(n);
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| m[(x, c)].norm_sqr().total_cmp(&m[(y, c)].norm_sqr()))?;
        if m[(p, c)].norm_sqr() == 0.0 {
            return None;
        }
        if p != c {
            for k in 0..n {
                let (x, y) = (m[(c, k)], m[(p, k)]);
                m[(c, k)] = y;
                m[(p, k)] = x;
                let (x, y) = (inv[(c, k)], inv[(p, k)]);
                inv[(c, k)] = y;
                inv[(p, k)] = x;
            }
        }
        let piv = C64::ONE / m[(c, c)];
        for k in 0..n {
            m[(c, k)] = m[(c, k)] * piv;
            inv[(c, k)] = inv[(c, k)] * piv;
        }
        for r in 0..n {
            if r != c {
                let f = m[(r, c)];
                if f != C64::ZERO {
                    for k in 0..n {
                        m[(r, k)] = m[(r, k)] - f * m[(c, k)];
                        inv[(r, k)] = inv[(r, k)] - f * inv[(c, k)];
                    }
                }
            }
        }
    }
    Some(inv)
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
fn arrive(out: &mut Scanned, sites: &BTreeMap<usize, Site>, v: usize, i: usize, x: &[C64], round: f64, paths: &Paths, model: &Model, t_start: f64, landing: &[usize]) -> Result<Work, String> {
    let mut work = Work::default();
    let site = &sites[&i];
    let o = order_of(v);
    let z = match &site.kind {
        Kind::Slow(s) => Some(s.lift(o, 0.0, &mut work)),
        Kind::Whole(_) => None,
    };
    let __t = crate::study::T::new();
    let (w, wk) = full(site, x, z.as_ref());
    work += wk;
    let (mut read, rho, wk) = reading(site, &w, v != A && v != N);
    read.round = round;
    work += wk;
    if v == V { __t.add("arrive V: lift+read", work.0); }
    // The window entries: the first separated node of each window the variant reads.
    for (wi, win) in paths.windows.iter().enumerate() {
        if site.t >= win.0 && site.t <= win.1 && site.separated() {
            let held = out.entries.entry(paths.window_ids[wi]).or_insert_with(Default::default);
            if held[v].is_none() {
                held[v] = Some((i, w.clone()));
            }
        }
    }
    if v == V {
        let __t = crate::study::T::new();
        let (mut rec, wk) = record(site, &read, &rho, model);
        work += wk;
        __t.add("arrive V: record", wk.0);
        if let Some((b, u_in)) = out.pending_in.take() {
            if b == i {
                rec.u_in = Some(out.maps.put(&u_in));
            }
        }
        out.records.push((i, rec));
        if let Kind::Slow(s) = &site.kind {
            let __t = crate::study::T::new();
            let (d, wk) = sufficiency(site, s, x, read.trace, (site.t - t_start).min(s.memory));
            work += wk;
            __t.add("arrive V: sufficiency", wk.0);
            out.checks.push(Check { node: i, d, solve: s.solve_error, ratio: s.fold.c });
            if landing.contains(&i) {
                let __t = crate::study::T::new();
                let __w0 = work.0;
                let __l = landed(site, &rho, &mut work);
                __t.add("arrive V: landing", work.0 - __w0);
                if let Some(l) = __l {
                    out.landed.push(Landed { node: i, ..l });
                }
            }
        }
    }
    if v == V {
        read.rho = Some(std::sync::Arc::new(rho));
    }
    out.reads[v].push((i, read));
    Ok(work)
}

/// d_k at a node (§7.4): inst_r = rows of [0; ΔX̃ρ_P] over tr; rate_r = |rows of the lifted B_S·C_F·ΔX̃ρ_P| over tr;
/// d_k = max_r |inst_r| + rate_r·span, span = min(t − t_start, 1/ν_min). Work: ≈ 2q·s + r·q + s·r and two readings.
fn sufficiency(site: &Site, s: &super::site::Slow, x: &[C64], trace: f64, span: f64) -> (f64, Work) {
    let mut work = Work::default();
    if let Some((ri, rr)) = &s.suff {
        // LIMIT-Y2 (ZLC_YSMALL): the two row maps made at the node.
        let (inst, w1) = ri.apply(x);
        let (rate, w2) = rr.apply(x);
        work += w1 + w2;
        let dk = inst.iter().zip(&rate).map(|(a, b)| (a.abs() + b.abs() * span) / trace.abs()).fold(0.0, f64::max);
        return (dk, work);
    }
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
        let (lr, w1) = j.mul(None, rho);
        let (lrl, w2) = j.mul_adjoint(&lr);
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
