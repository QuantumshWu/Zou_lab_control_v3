//! LIMIT-K round 4 (ZLC_KPROTO): the reference's scan on the prototype's nodes, in the product's selection. Every
//! output of `paths::scan::scan` the selection reads is made here, or said why not:
//! - reads of every variant (rows, rate, F̄, D with K_f, the ground populations, trace, the lattice rounding, V's lab
//!   density): from the prototype's node and the product's own cells (`cells_on` on eig(Λ): the frozen cell exact,
//!   its rounding κ₂(W)·u·(1 + |δ|·spread) as the product's; with orders the Magnus cell on Λ_lag + τΛ̃₁);
//! - V's records: the loss energy, trap force and curvature, velocity, D, F̄ (the temperature's); no maps and no J_lin
//!   sources: the reference's J_lin is physically nought (LIMIT_K §1.3; Y §7.1 measured 1e-6 µK/µs) -- `record::sweep`
//!   reads a record set without maps as J_lin = 0 (ZLC_KPROTO);
//! - the sufficiency check d_k at V's nodes (ΔX̃ and B_S·C_F on the prototype's node, the product's formula), the
//!   map's ratio (one map: 0, as `fold_slow`'s k = 1 branch), the solve error (frozen: 0);
//! - the node check, P's size, τ_mem (eig(Λ_k), `riccati::memory`), the windows' entries, the stations;
//! - the landings at the marked nodes and the start's e_fibre: the product's own Site at those few nodes (dual).
//! Orders (no ZLC_NOORDERS): every V-type variant is the A variant (X¹ + Λ̃₁ + δẊ, no Z²/Ẍ/Λ̃₂: LIMIT_K §11.1).
//! The nodes are made in segments of ZLC_KSEG (default 32) on the pool, advanced, and let go (streaming).
//! Not handled (the product's scan runs instead): a rescan's entry, a bridge, the whole sector, a node that does not
//! separate where P cannot grow.

use super::kernel::{self, KNode, Opts, Scratch, Tally};
use crate::paths::cell::{cells, cells_on, Cell};
use crate::paths::read::Read;
use crate::paths::record::Record;
use crate::paths::scan::{Begin, Check, Scanned, Station};
use crate::paths::site::{order_of, stride, substeps, Kind, Making, Site, A, N, READ, V, VARIANTS, VF};
use crate::paths::{Path, Paths};
use motion_atom::GROUND;
use motion_core::{Lu, Mat, Work, C64};
use motion_model::riccati::Rates;
use motion_model::Model;
use std::collections::BTreeMap;

/// Whether the prototype takes this scan.
thread_local! {
    /// LIMIT-M5 (with ZLC_Y7=nodegap): this thread's next scan on the product (`paths::settle`'s rescan at the same P).
    pub(crate) static FORCE_PRODUCT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn wanted(reference: bool, whole: bool, bridge: bool, begin: &Begin) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_KPROTO").is_ok()) && !FORCE_PRODUCT.with(|f| f.get()) && reference && !whole && !bridge && !matches!(begin, Begin::Entry(_))
}

/// LIMIT-K round 6 (item 4, ZLC_K6CAND): whether the prototype takes this candidate's scan (as `wanted`, not the
/// reference).
pub(crate) fn wanted_cand(reference: bool, whole: bool, bridge: bool, begin: &Begin) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_K6CAND").is_ok() && std::env::var("ZLC_KPROTO").is_ok()) && !FORCE_PRODUCT.with(|f| f.get()) && !reference && !whole && !bridge && !matches!(begin, Begin::Entry(_))
}

/// The class of a part: the reference's or the candidate's.
fn cls(cand: bool, r: usize, c: usize) -> usize {
    if cand {
        c
    } else {
        r
    }
}

/// Seconds of the prototype's scans (all threads) and their nodes, for the measurements.
pub(crate) static NODES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) static FALLBACKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// One node as the scan holds it.
struct PNode {
    t: f64,
    r: [f64; 3],
    kappa: [f64; 3],
    vel: [f64; 3],
    kn: KNode,
    /// The cells by order: V/A (Λ or Λ_lag), N (Λ_k).
    cell_v: Cell,
    cell_n: Option<Cell>,
    memory: f64,
    separated: bool,
    /// The largest 𝒮 solve error (orders), the map's ratio q̂ = ‖ΔX̃‖/‖X̃‖ where more maps are asked (no ZLC_XLEVEL).
    solve_err: f64,
    ratio: f64,
    /// LIMIT-K round 6 (item 1): what the reads at this node need, made with the node (on the pool).
    ro: ReadOps,
    /// LIMIT-K round 6 (item 4): a candidate's shown lift and V's force covectors on the slow coordinates.
    cx: Option<CandX>,
    /// LIMIT-M3 (ZLC_M3JLIN): the reference's V force covectors (its records' J_lin).
    rcov: Option<[Vec<C64>; 3]>,
    /// The node's index on the path.
    idx: usize,
    /// LIMIT-K round 7 (item 2, ZLC_K7TAYLOR): a frozen node's two exponentials e^{Λδ} (Taylor, `expo`), no eig(Λ):
    /// (δ, map, rounding) from the previous boundary and to the next one.
    ex: Option<Taylor>,
    /// LIMIT-M6 (ZLC_M6NEST): the node's point key where it may be kept for another spacing, and whether it was made
    /// with a landing's extras (`keeps`).
    nkey: Option<NestKey>,
    made_keep: bool,
    /// LIMIT-M6: the counted multiply-adds the node cost when made (a node taken again costs none; its first making
    /// stays the lattice's, `NEST_REUSED`).
    built: f64,
}

/// LIMIT-M6 (research, ZLC_M6NEST): a node's value depends on its point (t, r, κ), the model, the slow set's size, the
/// orders and -- with the cell's second order -- its neighbours' points; not on the spacing otherwise. A node made at
/// h is the even node of h/2: kept, it is taken again instead of made again (B, LIMIT_M6 §5).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct NestKey {
    model: u64,
    cand: bool,
    k: usize,
    lag: bool,
    t: u64,
    r: [u64; 3],
    kappa: [u64; 3],
}

pub(crate) fn m6nest() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M6NEST").is_ok())
}

fn m6nest_ref() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M6NEST").as_deref() == Ok("ref"))
}

/// The kept nodes, each with the epoch (spacing changes so far) it was last made or taken in.
static NEST: std::sync::Mutex<Option<std::collections::HashMap<NestKey, (u64, PNode)>>> = std::sync::Mutex::new(None);
static NEST_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Nodes taken from the kept ones, made, and the most bytes kept (measurement).
pub(crate) static NEST_TAKEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) static NEST_PUT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) static NEST_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The counted multiply-adds of the nodes taken again since the last `nest_reused_take` (f64 bits): what they cost
/// when made, the lattice's work a halving's price is reckoned on.
static NEST_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) fn nest_reused_take() -> f64 {
    f64::from_bits(NEST_REUSED.swap(0, std::sync::atomic::Ordering::Relaxed))
}

fn nest_key(model: &Model, cand: bool, k: usize, lag: bool, path: &Path, i: usize) -> NestKey {
    let (t, r, kappa) = path.nodes[i];
    let mut h = 0xcbf29ce484222325u64;
    for &x in &model.retained().states {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    NestKey { model: h, cand, k, lag, t: t.to_bits(), r: r.map(f64::to_bits), kappa: kappa.map(f64::to_bits) }
}

fn nest_take(key: &NestKey, keep: bool) -> Option<PNode> {
    let mut g = NEST.lock().unwrap();
    let map = g.as_mut()?;
    match map.get(key) {
        Some((_, p)) if p.made_keep || !keep => {}
        _ => return None,
    }
    NEST_TAKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut p = map.remove(key).map(|x| x.1)?;
    if let Some(ex) = &mut p.ex {
        if ex.pw.p[0].data.is_empty() {
            ex.pw = super::expo::powers(&p.kn.lambda);
        }
    }
    let _ = NEST_REUSED.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |b| Some((f64::from_bits(b) + p.built).to_bits()));
    Some(p)
}

fn nest_put(mut p: PNode) {
    let Some(key) = p.nkey else { return };
    if m7compact() {
        compact(&mut p, key.lag);
        // Measurement: the kept nodes' bytes by part (printed when the kept ones are let go).
        let m = |x: &Mat| 16 * x.data.len();
        let k = &p.kn;
        let jumps = k.lab.jumps.iter().map(|j| 16 * (j.at.len() + j.value.len() + j.gradient.iter().map(|g| g.len()).sum::<usize>())).sum::<usize>();
        let ex = p.ex.as_ref().map_or(0, |e| e.pw.p.iter().map(m).sum::<usize>());
        let parts = [m(&k.x), m(&k.x1) + m(&k.xdot), m(&k.v) + m(&k.w) + m(&k.lambda) + m(&k.lambda_lag) + m(&k.ltilde1), m(&p.ro.ops) + m(&p.ro.vh), p.cell_v.study_bytes() + p.cell_n.as_ref().map_or(0, |c| c.study_bytes()), ex, jumps, k.suff.as_ref().map_or(0, |e| m(&e.0) + m(&e.1)), pnode_bytes(&p)];
        let mut g = M7PARTS.lock().unwrap();
        g.0 += 1;
        for (a, b) in g.1.iter_mut().zip(parts) {
            *a += b as f64;
        }
    }
    let epoch = NEST_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
    let mut g = NEST.lock().unwrap();
    let map = g.get_or_insert_with(Default::default);
    NEST_PUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    map.insert(key, (epoch, p));
}

/// LIMIT-M7 (research, ZLC_M7COMPACT, with ZLC_M6NEST): a node kept for another spacing holds only what the walk
/// and the reads take of it, in buffers of its own size (`compact`).
pub(crate) fn m7compact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7COMPACT").is_ok())
}

/// LIMIT-M7 (measurement): kept nodes and their bytes by part (X; X¹ + Ẋ; V, W, Λs; read table; cells; Taylor powers;
/// jumps; sufficiency covectors; all).
pub(crate) static M7PARTS: std::sync::Mutex<(usize, [f64; 9])> = std::sync::Mutex::new((0, [0.0; 9]));
pub(crate) fn m7parts_line() -> String {
    let g = M7PARTS.lock().unwrap();
    let n = g.0.max(1) as f64;
    let names = ["X", "X1+Xdot", "V,W,Lambda", "read table", "cells", "Taylor powers", "jumps", "suff covectors", "all"];
    format!("M7 kept node bytes (mean over {} put): {}", g.0, names.iter().zip(g.1.iter()).map(|(a, b)| format!("{a} {:.1} KB", b / n / 1024.0)).collect::<Vec<_>>().join(", "))
}

/// A matrix moved to a buffer of its own size (the thread's resident buffer it held goes back to the storage).
fn exact(m: &mut Mat) {
    if m.data.capacity() > m.data.len() {
        let own = Mat { rows: m.rows, cols: m.cols, data: m.data.clone() };
        super::ws::give(std::mem::replace(m, own));
    }
}

/// LIMIT-M7 (ZLC_M7COMPACT): what a node kept for another spacing holds -- the slow coordinates' lifts X, X¹, Ẋ, V
/// and W, the cells' generators and frozen decomposition, the read table, the records' covectors -- and no more: the
/// sufficiency's ΔX̃ (q × s) and (B·C_F)_S (s × q) folded into the two m × s covector blocks its reads take
/// (`KNode::suff`: E_i = D_Q·ΔX̃, E_r = (D_P + D_Q·X_V)·((B·C_F)_S·ΔX̃), D[a, (b, c)] = V_ab·conj(V_ac), X_V V's lift),
/// the cells' stretch caches and a frozen node's Taylor exponentials by half-spacing let go (spacing's), every kept
/// matrix in a buffer of its own size.
fn compact(p: &mut PNode, lag: bool) {
    compact_with(p, lag, !m7late());
}

/// LIMIT-M7 (ZLC_M7COMPACT=late): the sufficiency's covectors made only for the nodes still kept when the spacing
/// halves (`nest_epoch`, on the pool) -- the nodes of a round no halving follows never pay for them.
fn m7late() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7COMPACT").as_deref() == Ok("late"))
}

fn compact_with(p: &mut PNode, lag: bool, covectors: bool) {
    let kn = &mut p.kn;
    if covectors && kn.suff.is_none() && !kn.dx.data.is_empty() {
        let (m, s, qn) = (kn.m, kn.p.len(), kn.q.len());
        let mut dq = Mat::zeros(m, qn);
        let mut dp = Mat::zeros(m, s);
        for a in 0..m {
            let row = &kn.v.data[a * m..(a + 1) * m];
            for (fi, &pl) in kn.q.iter().enumerate() {
                dq.data[a * qn + fi] = row[pl / m] * row[pl % m].conj();
            }
            for (j, &pl) in kn.p.iter().enumerate() {
                dp.data[a * s + j] = row[pl / m] * row[pl % m].conj();
            }
        }
        let (ei, _) = Mat::mul(&dq, &kn.dx);
        let with1 = lag && order_of(V) <= 1;
        let xl = if with1 {
            let mut z = kn.x.clone();
            z.add_scaled(C64::ONE, &kn.x1);
            z
        } else {
            kn.x.clone()
        };
        let (mut g, _) = Mat::mul(&dq, &xl);
        g.add_scaled(C64::ONE, &dp);
        let sx = if kn.bscf.data.is_empty() {
            // (B·C_F)_S column by column where it was not kept (`bs_cf`).
            let mut out = Mat::zeros(s, s);
            for j in 0..s {
                let col: Vec<C64> = (0..qn).map(|fi| kn.dx.data[fi * s + j]).collect();
                let (u2, _) = kn.bs_cf(&col);
                for i in 0..s {
                    out.data[i * s + j] = u2[i];
                }
            }
            out
        } else {
            Mat::mul(&kn.bscf, &kn.dx).0
        };
        let (er, _) = Mat::mul(&g, &sx);
        kn.suff = Some((ei, er));
        super::ws::give(std::mem::take(&mut kn.dx));
        super::ws::give(std::mem::take(&mut kn.bscf));
    }
    for mm in [&mut kn.x, &mut kn.x1, &mut kn.xdot, &mut kn.v, &mut kn.w, &mut kn.lambda, &mut kn.lambda_lag, &mut kn.ltilde1] {
        exact(mm);
    }
    // The jumps' elements whose column lies off the block let go: every reader of a kept node takes them on a ρ (or
    // ρL†) nought there (`sources_m7`, `landed`, `kick`), where they add only noughts that leave each sum as it was.
    if m7src() {
        let mut on = vec![false; kn.n];
        for &x in &kn.states {
            on[x] = true;
        }
        for j in kn.lab.jumps.iter_mut() {
            let keep: Vec<bool> = j.at.iter().map(|&(_, c)| on[c]).collect();
            let mut it = keep.iter();
            j.at.retain(|_| *it.next().unwrap());
            let mut it = keep.iter();
            j.value.retain(|_| *it.next().unwrap());
            for g in j.gradient.iter_mut() {
                let mut it = keep.iter();
                g.retain(|_| *it.next().unwrap());
                g.shrink_to_fit();
            }
            j.at.shrink_to_fit();
            j.value.shrink_to_fit();
        }
    }
    exact(&mut p.ro.ops);
    exact(&mut p.ro.vh);
    p.cell_v.drop_caches();
    if let Some(c) = &p.cell_n {
        c.drop_caches();
    }
    if let Some(ex) = &mut p.ex {
        ex.maps.lock().unwrap().clear();
        // Λ's powers made again from Λ when taken (`nest_take`: the same function on the same Λ, the same bits).
        for m in ex.pw.p.iter_mut() {
            super::ws::give(std::mem::take(m));
        }
    }
    // A landing's or the start's extras (the dual, C, W_g, K): let go -- taken again at a node the new spacing reads a
    // landing at, the node is made again with them (`nest_take` takes a kept node for such a node only where made so).
    if p.made_keep {
        let k = &mut p.kn;
        for m in [&mut k.y, &mut k.dy, &mut k.c_s, &mut k.c_f, &mut k.wg, &mut k.kmat] {
            super::ws::give(std::mem::take(m));
        }
        p.made_keep = false;
    }
}

/// LIMIT-M7: d_k from a kept node's covectors (`compact`): max over the block's states of (|E_i·x| + |E_r·x|·span)/|tr|.
fn suff_d(e: &(Mat, Mat), x: &[C64], m: usize, trace: f64, span: f64) -> f64 {
    let s = x.len();
    (0..m)
        .map(|a| {
            let (mut ri, mut rr) = (C64::ZERO, C64::ZERO);
            for j in 0..s {
                ri = ri.mul_add(e.0.data[a * s + j], x[j]);
                rr = rr.mul_add(e.1.data[a * s + j], x[j]);
            }
            (ri.abs() + rr.abs() * span) / trace.abs()
        })
        .fold(0.0, f64::max)
}

/// LIMIT-M7: a kept node's bytes -- its kernel's matrices (`KNode::bytes`), the read table, the cells with their
/// caches, a frozen node's Taylor powers and exponentials.
fn pnode_bytes(p: &PNode) -> usize {
    let m = |x: &Mat| 16 * x.data.len();
    let ex = p.ex.as_ref().map_or(0, |e| e.pw.p.iter().map(m).sum::<usize>() + e.maps.lock().unwrap().iter().map(|(_, x, _)| m(x)).sum::<usize>());
    p.kn.bytes() + m(&p.ro.ops) + m(&p.ro.vh) + p.cell_v.study_bytes() + p.cell_n.as_ref().map_or(0, |c| c.study_bytes()) + ex
}

/// LIMIT-M6: the spacing changed: the kept nodes not made or taken since the change before let go (they lie on no
/// path the walks at the new spacing read); returns (kept, bytes).
pub(crate) fn nest_epoch() -> (usize, usize) {
    let e = NEST_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let mut g = NEST.lock().unwrap();
    let Some(map) = g.as_mut() else { return (0, 0) };
    map.retain(|_, (pe, _)| *pe + 1 >= e);
    if m7compact() && m7late() {
        use rayon::prelude::*;
        let mut all: Vec<&mut PNode> = map.values_mut().map(|(_, p)| p).collect();
        all.par_iter_mut().for_each(|p| {
            let lag = p.nkey.is_some_and(|k| k.lag);
            compact_with(p, lag, true);
        });
    }
    let bytes = map.values().map(|(_, p)| pnode_bytes(p)).sum::<usize>();
    NEST_PEAK.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
    (map.len(), bytes)
}

/// LIMIT-M6: every kept node let go (the orders changed: no key can be taken again; or the selection ends).
pub(crate) fn nest_clear() {
    let mut g = NEST.lock().unwrap();
    if let Some(map) = g.as_ref() {
        let bytes = map.values().map(|(_, p)| pnode_bytes(p)).sum::<usize>();
        NEST_PEAK.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
    }
    *g = None;
}

/// LIMIT-K round 7 (item 2): a frozen node's Taylor exponentials: Λ's powers, and e^{Λδ} by half-spacing δ as the
/// stretches ask them (the two neighbours' made with the node; the h/2h variants' strides 2 and 4 on demand).
struct Taylor {
    pw: super::expo::Powers,
    maps: std::sync::Mutex<Vec<(f64, Mat, f64)>>,
}

impl Taylor {
    fn with<R>(&self, delta: f64, f: impl FnOnce(&Mat, f64) -> R) -> R {
        let mut m = self.maps.lock().unwrap();
        if let Some((_, e, r)) = m.iter().find(|(d, _, _)| *d == delta) {
            return f(e, *r);
        }
        K7_TAYLOR_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let k = self.pw.p[0].rows;
        let (mut e, mut tmp) = (super::ws::zeros(k, k).into_mat(), super::ws::zeros(k, k));
        let r = super::expo::expm(&self.pw, delta, &mut e, &mut tmp);
        let out = f(&e, r);
        m.push((delta, e, r));
        out
    }
}

/// LIMIT-K round 7 (item 2): exponentials made beyond the two a node makes (the strides 2 and 4).
pub(crate) static K7_TAYLOR_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// LIMIT-K round 6 (item 4): what a candidate's node adds -- the shown lift (STATES × n: the retained states' rows the
/// identity, the folded-out states' rows the node's lift, the product's `shown_lift`) and the record's force covectors
/// f_P + f_Q·Z on V's lift (f_(ab) = (V†F_aV)_ba on the places, the product's `force_covectors`).
struct CandX {
    lift: Mat,
    cov: [Vec<C64>; 3],
}

fn cand_extra(kn: &KNode, node: &motion_model::Node, model: &Model, lag: bool) -> CandX {
    let n = node.dimension();
    let mut lift = Mat::zeros(motion_atom::STATES, n);
    for (pi, &st) in model.retained().states.iter().enumerate() {
        lift[(st, pi)] = C64::ONE;
    }
    if let Some((l, _)) = node.lift() {
        for (qi, &st) in model.fold_plan().q.iter().enumerate().take(l.len() / n.max(1)) {
            for pi in 0..n {
                lift[(st, pi)] = l[qi * n + pi];
            }
        }
    }
    CandX { lift, cov: force_cov(kn, n, lag) }
}

/// V's force covectors f_P + f_Q·Z on the slow coordinates (f_(ab) = (V†F_aV)_ba on the places, Z = V's lift at
/// δ = 0; the product's `force_covectors`): a candidate's (`cand_extra`) and, LIMIT-M3 (ZLC_M3JLIN), the reference's.
fn force_cov(kn: &KNode, n: usize, lag: bool) -> [Vec<C64>; 3] {
    let (m, s, qn) = (kn.m, kn.p.len(), kn.q.len());
    let st = &kn.states;
    let f = kn.lab.force.as_ref().expect("a read node holds its probes");
    let vh = kn.v.adjoint();
    let mut ob = Mat::zeros(m, m);
    let mut fq = Mat::zeros(3, qn);
    let mut fp = Mat::zeros(3, s);
    for ax in 0..3 {
        for a in 0..m {
            for b in 0..m {
                ob.data[a * m + b] = f[ax].data[st[a] * n + st[b]];
            }
        }
        let (t1, _) = Mat::mul(&vh, &ob);
        let (t2, _) = Mat::mul(&t1, &kn.v);
        for (j, &pl) in kn.p.iter().enumerate() {
            fp.data[ax * s + j] = t2.data[(pl % m) * m + pl / m];
        }
        for (fi, &pl) in kn.q.iter().enumerate() {
            fq.data[ax * qn + fi] = t2.data[(pl % m) * m + pl / m];
        }
    }
    // Z = V's lift at δ = 0: X, with X¹ where the orders are solved.
    let mut z = kn.x.clone();
    if lag {
        z.add_scaled(C64::ONE, &kn.x1);
    }
    let (prod, _) = Mat::mul(&fq, &z);
    [0, 1, 2].map(|ax| (0..s).map(|j| fp.data[ax * s + j] + prod.data[ax * s + j]).collect())
}

/// LIMIT-K round 6 (item 1): a node's reads are linear in the lifted state; what does not depend on the state is made
/// once per node: V† and the read operators on the block as the columns of an m² × nops matrix (row b·m + a holds
/// O[a, b], so tr(O·ρ̂) is ρ̂ row-major times the column): Γ; with the probes F_a and D_a; with K_f, K_f,a and the
/// product (K_f F)_a on the block (K_f is nought off the block, so the block product is the n × n one's block).
struct ReadOps {
    vh: Mat,
    ops: Mat,
    temp: bool,
    kf: bool,
}

fn read_ops(kn: &KNode, cand: bool) -> ReadOps {
    let _g = (!cand).then(|| motion_core::kt::enter(motion_core::kt::R_READ_OPS));
    let (m, n) = (kn.m, kn.n);
    let st = &kn.states;
    let vh = kn.v.adjoint();
    let temp = kn.lab.force.is_some() && kn.lab.diffusion.is_some();
    let kf = temp && kn.kf.is_some();
    let nops = 1 + if temp { 6 } else { 0 } + if kf { 6 } else { 0 };
    let mut ops = super::ws::zeros(m * m, nops).into_mat();
    let put = |ops: &mut Mat, c: usize, o: &Mat| {
        for a in 0..m {
            for b in 0..m {
                ops.data[(b * m + a) * nops + c] = o.data[st[a] * n + st[b]];
            }
        }
    };
    put(&mut ops, 0, &kn.lab.decay);
    if temp {
        let (f, dd) = (kn.lab.force.as_ref().unwrap(), kn.lab.diffusion.as_ref().unwrap());
        for a in 0..3 {
            put(&mut ops, 1 + a, &f[a]);
            put(&mut ops, 4 + a, &dd[a]);
        }
        if let Some(kfm) = &kn.kf {
            let blk = |o: &Mat| -> Mat {
                let mut b = Mat::zeros(m, m);
                for i in 0..m {
                    for j in 0..m {
                        b.data[i * m + j] = o.data[st[i] * n + st[j]];
                    }
                }
                b
            };
            for a in 0..3 {
                put(&mut ops, 7 + a, &kfm[a]);
                let (prod, _) = Mat::mul(&blk(&kfm[a]), &blk(&f[a]));
                for i in 0..m {
                    for j in 0..m {
                        ops.data[(j * m + i) * nops + 10 + a] = prod.data[i * m + j];
                    }
                }
            }
        }
    }
    ReadOps { vh, ops, temp, kf }
}

/// The prototype's point node (item 3): no lift, every probe part.
const SEL: motion_model::Making = motion_model::Making { lift: false, probes: motion_model::Probing::ALL };

/// LIMIT-K round 7 (item 5): nodes made again because the sector left the mask.
pub(crate) static K7_REMADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn k7_taylor() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_K7TAYLOR").is_ok())
}
thread_local! {
    static K7_EIG: std::cell::RefCell<(motion_core::EigScratch, Vec<C64>)> = std::cell::RefCell::new((motion_core::EigScratch::new(), Vec::new()));
}
fn k7_block() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_K7BLOCK").is_ok())
}

fn point_full() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("ZLC_K6POINT0").is_ok())
}

/// LIMIT-K round 8: the next segment made while this one is walked (ZLC_K8PIPE), read once.
fn k8_pipe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_K8PIPE").is_ok())
}

/// LIMIT-M2 (item 1, ZLC_M2ORD2): the cell's second order (Ẍ, Λ̃₂) on the prototype's nodes, from the node's and its
/// neighbours' Rates (stage A makes every node's point node and Rates, stage B the kernels), as the product's Site.
pub(crate) fn ord2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M2ORD2").is_ok()) || crate::study::ORD2_UP.load(std::sync::atomic::Ordering::Relaxed)
}

/// LIMIT-M2: a node's point node made ahead (stage A) and the Rates the kernel reads (its own and its neighbours').
struct Pre<'a> {
    node: Option<(Option<Vec<bool>>, motion_model::NodeRef)>,
    at: &'a Rates,
    lo: Option<&'a Rates>,
    hi: Option<&'a Rates>,
}

/// The point node at path node i (the probe sums on `on`'s states where given: ZLC_K7BLOCK).
fn point_node(model: &Model, path: &Path, i: usize, cand: bool, on: Option<&[bool]>) -> Result<motion_model::NodeRef, String> {
    let (t, r, kappa) = path.nodes[i];
    let _g = motion_core::kt::enter(cls(cand, motion_core::kt::R_POINT, motion_core::kt::K_POINT));
    // LIMIT-K round 6 (item 3): the prototype reads no lift (its reads are V·x̂·V† on the block) and D_loc's diagonal
    // alone: the node made without the lift and with the diagonal sums (ZLC_K6POINT0: as the round-5 READ).
    // LIMIT-K round 7 (item 5, ZLC_K7BLOCK): the probe sums on the sector's block alone (the thread's last sector).
    let made = || {
        if point_full() {
            model.point_node(r, kappa, t, READ)
        } else if cand {
            // A candidate's rows read the folded-out states through the node's lift.
            motion_model::with_diag_probes(|| model.point_node(r, kappa, t, READ))
        } else {
            motion_model::with_diag_probes(|| model.point_node(r, kappa, t, SEL))
        }
    };
    match on {
        Some(on) => motion_model::with_probe_states(on, made),
        None => made(),
    }
}

/// LIMIT-M2 stage A: the point node at i (with the thread's mask) and its Rates.
fn point_rates(model: &Model, path: &Path, i: usize, cand: bool) -> Result<(Option<Vec<bool>>, motion_model::NodeRef, Rates), String> {
    let blocks = &model.structure().blocks;
    let states = &model.retained().states;
    let mask = if k7_block() { super::kernel::last_sector_states(blocks, states.len()) } else { None };
    let node = point_node(model, path, i, cand, mask.as_deref())?;
    let (t, _, kappa) = path.nodes[i];
    let hm = model.scene().hbar_over_mass();
    let _g = motion_core::kt::enter(cls(cand, motion_core::kt::R_KERNEL, motion_core::kt::K_KERNEL));
    let t0 = std::time::Instant::now();
    let (rates, _) = Rates::of(&node, kappa.map(|x| hm * x), t);
    if m2t() {
        let mut tl = Tally::default();
        tl.secs[10] = t0.elapsed().as_secs_f64();
        m2t_add(cand, &tl);
    }
    Ok((mask, node, rates))
}

/// LIMIT-M2 (measurement only, ZLC_M2T): the kernel's parts summed over the nodes made (reference, candidate).
pub(crate) static M2T: [std::sync::Mutex<Option<Tally>>; 2] = [std::sync::Mutex::new(None), std::sync::Mutex::new(None)];
pub(crate) fn m2t() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M2T").is_ok())
}
pub(crate) fn m2t_line() -> Option<String> {
    if !m2t() {
        return None;
    }
    let f = |i: usize| M2T[i].lock().unwrap().as_ref().map_or("none".to_string(), |t| t.line());
    let c = |i: usize| M8COLD[i].lock().unwrap().as_ref().map_or("none".to_string(), |t| t.line());
    let e = |i: usize| {
        let x = &crate::paths::cell::M8EIG[i];
        let n = x[0].load(std::sync::atomic::Ordering::Relaxed);
        format!("{n} calls {:.1} us each (same middle and length found {})", x[1].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-3 / n.max(1) as f64, x[2].load(std::sync::atomic::Ordering::Relaxed))
    };
    Some(format!("M2T reference {}
M2T candidate {}
M8COLD reference {}
M8EIG sub-steps {}; frozen {}", f(0), f(1), c(0), e(0), e(1)))
}
/// LIMIT-M8 (measurement only, ZLC_M8TWICE with ZLC_M2T): the first of two makings of each node, summed.
pub(crate) static M8COLD: [std::sync::Mutex<Option<Tally>>; 2] = [std::sync::Mutex::new(None), std::sync::Mutex::new(None)];
fn m8twice() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M8TWICE").is_ok())
}
fn m2t_add(cand: bool, t: &Tally) {
    let mut g = M2T[cand as usize].lock().unwrap();
    g.get_or_insert_with(Tally::default).merge(t);
}

/// LIMIT-M2 (item 3, ZLC_M2CANDX): the prototype takes the candidates with excited states too (with K_f).
fn m2candx() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M2CANDX").is_ok())
}

/// LIMIT-M2 (item 2, ZLC_M2LAND): the reference's landings and its start's e_fibre on the prototype's node.
fn m2land() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M2LAND").is_ok())
}

/// LIMIT-M3 (decision 1, ZLC_M3JLIN): the reference's records on the prototype hold J_lin's maps and sources as a
/// candidate's do (V's force covectors on its lift, the sources, V advanced by its maps), so that its J_lin is read
/// by the same definition as the product's -- not taken as nought.
pub(crate) fn m3jlin() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M3JLIN").is_ok() && !crate::study::nojlin())
}

/// LIMIT-M3 (item 5, ZLC_M3VPAR): the six variants of a path advanced side by side (`scan_impl`'s walk).
fn m3vpar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M3VPAR").is_ok())
}

/// LIMIT-M2 (item 4, ZLC_M2STREAM=<mul>): the nodes made as a stream (module text of `Stream`); None: by segments.
fn stream_mul() -> Option<f64> {
    static S: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("ZLC_M2STREAM").ok().map(|v| v.parse().unwrap_or(1.0)))
}

/// LIMIT-M2 (item 4): the prototype's scans making their nodes as a stream now (the window's divisor).
static STREAMING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// LIMIT-M2 (item 4): a stream task's per-thread buffers, taken out while the task runs (a task the thread runs while it
/// waits inside another finds none and makes its own).
thread_local! {
    static STREAM_SCRATCH: std::cell::RefCell<Option<(Scratch, Tally)>> = const { std::cell::RefCell::new(None) };
}

fn with_scratch<R>(f: impl FnOnce(&mut Scratch, &mut Tally) -> R) -> R {
    let mut st = STREAM_SCRATCH.with(|c| c.borrow_mut().take()).unwrap_or_default();
    let r = f(&mut st.0, &mut st.1);
    STREAM_SCRATCH.with(|c| *c.borrow_mut() = Some(st));
    r
}

type PointMade = Result<(Option<Vec<bool>>, motion_model::NodeRef, Rates), String>;

/// LIMIT-M2 (item 4): one scan's node stream: per node its slots (stage A: point node and Rates, where the second order
/// is made; stage B: the node), what was handed to the pool, and the Rates and point nodes taken from stage A.
struct Stream {
    a: std::sync::Arc<Vec<std::sync::Mutex<Option<PointMade>>>>,
    b: std::sync::Arc<Vec<std::sync::Mutex<Option<Result<(PNode, f64), String>>>>>,
    spawned_a: Vec<bool>,
    spawned_b: Vec<bool>,
    rates: BTreeMap<usize, std::sync::Arc<Rates>>,
    points: BTreeMap<usize, (Option<Vec<bool>>, motion_model::NodeRef)>,
    mul: f64,
}

impl Stream {
    fn new(count: usize, mul: f64) -> Stream {
        Stream {
            a: std::sync::Arc::new((0..count).map(|_| std::sync::Mutex::new(None)).collect()),
            b: std::sync::Arc::new((0..count).map(|_| std::sync::Mutex::new(None)).collect()),
            spawned_a: vec![false; count],
            spawned_b: vec![false; count],
            rates: BTreeMap::new(),
            points: BTreeMap::new(),
            mul,
        }
    }

    fn window(&self) -> usize {
        let active = STREAMING.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;
        ((self.mul * rayon::current_num_threads() as f64 / active).ceil() as usize).max(2)
    }
}

fn seg_len() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("ZLC_KSEG").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}

#[allow(clippy::too_many_arguments)]
fn make(model: &Model, path: &Path, i: usize, k: usize, lag: bool, cand: bool, sc: &mut Scratch, tl: &mut Tally) -> Result<PNode, String> {
    make_with(model, path, i, k, lag, cand, None, sc, tl)
}

/// LIMIT-M2 (item 2): whether node i of a scan from `from` is one a landing or the start reads on the prototype (its
/// dual's second iterate made, its dual, C, W_g and K kept).
fn keeps(cand: bool, i: usize, from: usize, landing: &[usize]) -> bool {
    // A candidate's node holds the dual only with K_f (one with excited states, ZLC_M2CANDX: `make_with`).
    m2land() && (i == from || landing.contains(&i)) && (!cand || m2candx() || m3gland())
}

/// LIMIT-M3 (item 4, ZLC_M3GLAND, with ZLC_M2LAND): a ground-only candidate's (G's) landing and start nodes made with
/// the dual (the kernel's K_f block run there, its K_f then dropped: G's reads take none, as the product's), so that
/// its landings and start's e_fibre are read on the prototype's node, not on a product Site.
fn m3gland() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M3GLAND").is_ok())
}

thread_local! {
    /// LIMIT-M2 (item 2): the node being made is one a landing or the start reads (`keeps`).
    static KEEP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `make`, with the point node and the Rates made ahead (LIMIT-M2 stage A) where `pre` is given.
#[allow(clippy::too_many_arguments)]
fn make_with(model: &Model, path: &Path, i: usize, k: usize, lag: bool, cand: bool, mut pre: Option<Pre<'_>>, sc: &mut Scratch, tl: &mut Tally) -> Result<PNode, String> {
    // LIMIT-M2 (item 2): read first (a task this thread runs while it waits inside may set it again).
    let keep = KEEP.with(|c| c.replace(false));
    let (t, r, kappa) = path.nodes[i];
    // LIMIT-M6 (ZLC_M6NEST): a node at this point kept from another spacing (not with the cell's second order: its
    // value reads the neighbours').
    // ZLC_M6NEST=ref: the reference's nodes alone (each costs ~10 times a candidate's; LIMIT_M6 §5.4: kept whole, every
    // model's nodes did not fit in memory past the second halving).
    let nkey = (m6nest() && !(ord2() && lag) && !(cand && m6nest_ref())).then(|| nest_key(model, cand, k, lag, path, i));
    if let Some(key) = &nkey {
        // Whether this node is made with a landing's extras (as below: `keep && kf`).
        let excited = model.retained().states.iter().any(|&st| st >= GROUND);
        let keep_made = keep && (!cand || (excited && m2candx()) || (cand && !excited && keep && m3gland()));
        if let Some(mut p) = nest_take(key, keep_made) {
            p.idx = i;
            return Ok(p);
        }
    }
    let blocks = &model.structure().blocks;
    let states = &model.retained().states;
    let point = |on: Option<&[bool]>| point_node(model, path, i, cand, on);
    let (mask, mut node) = match pre.as_mut().and_then(|p| p.node.take()) {
        Some(made) => made,
        None => {
            let mask = if k7_block() { super::kernel::last_sector_states(blocks, states.len()) } else { None };
            let node = point(mask.as_deref())?;
            (mask, node)
        }
    };
    let o2 = pre.as_ref().map(|p| super::kernel::Ord2 { at: p.at, lo: p.lo, hi: p.hi });
    let hm = model.scene().hbar_over_mass();
    let vel = kappa.map(|x| hm * x);
    let ground: Vec<usize> = blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < GROUND).count()).collect();
    // A candidate: no K_f (the product's `with_fast` makes none on a model without excited states) and no ground
    // refinement (the product makes a candidate's sites without the reference's ground counts).
    // LIMIT-M2 (item 3): a candidate with excited states takes K_f (the product's `with_fast`), as the reference.
    let excited = states.iter().any(|&st| st >= GROUND);
    let g_dual = cand && !excited && keep && m3gland();
    let kf = !cand || (excited && m2candx()) || g_dual;
    let keep = keep && kf;
    let o = Opts { k, kf, judge: true, dual_map: keep };
    let kernel_of = |node: &motion_model::NodeRef, sc: &mut Scratch, tl: &mut Tally| {
        super::kernel::SOLVE_ERR.with(|e| e.set(0.0));
        let _g = motion_core::kt::enter(cls(cand, motion_core::kt::R_KERNEL, motion_core::kt::K_KERNEL));
        super::kernel::NO_REFINE.with(|c| c.set(cand));
        super::kernel::KEEP_CF.with(|c| c.set(true));
        let made = if m2t() {
            if m8twice() {
                // LIMIT-M8 (measurement only, ZLC_M8TWICE): the node made once more before, its parts summed apart
                // (`M8COLD`), its matrices given back: the counted node below is made warm.
                let mut tc = Tally::default();
                if let Ok(mut k0) = kernel::build_with2(node, lag.then_some(vel), o2.as_ref().filter(|_| lag), blocks, &ground, &o, sc, &mut tc) {
                    k0.give_back();
                }
                tc.nodes = 1;
                let mut g = M8COLD[cand as usize].lock().unwrap();
                g.get_or_insert_with(Tally::default).merge(&tc);
            }
            let mut tn = Tally::default();
            let made = kernel::build_with2(node, lag.then_some(vel), o2.as_ref().filter(|_| lag), blocks, &ground, &o, sc, &mut tn);
            tn.nodes = 1;
            m2t_add(cand, &tn);
            tl.merge(&tn);
            made
        } else {
            kernel::build_with2(node, lag.then_some(vel), o2.as_ref().filter(|_| lag), blocks, &ground, &o, sc, tl)
        };
        super::kernel::NO_REFINE.with(|c| c.set(false));
        super::kernel::KEEP_CF.with(|c| c.set(false));
        made
    };
    let mut kn = kernel_of(&node, sc, tl)?;
    if let Some(on) = &mask {
        // The sector moved off the mask (a channel's pattern changed): the node again with every place summed.
        if kn.states.iter().any(|&x| !on[x]) {
            K7_REMADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            node = point(None)?;
            kn = kernel_of(&node, sc, tl)?;
        }
    }
    if g_dual {
        // LIMIT-M3 (item 4): G reads no K_f; its dual, C and K stay for the landing.
        if let Some(k) = kn.kf.take() {
            for m in k {
                super::ws::give(m);
            }
        }
    }
    let _g = motion_core::kt::enter(cls(cand, motion_core::kt::R_CELLS, motion_core::kt::K_CELLS));
    let solve_err = if lag { super::kernel::SOLVE_ERR.with(|e| e.get()) } else { 0.0 };
    let ratio = super::kernel::MAP_RATIO.with(|c| c.get());
    // F9 as the product's `riccati::separated` with no sep reading: eig(Λ_k), P's displacement below the least
    // distance of Λ's eigenvalues to μ_F.
    // LIMIT-K round 7 (item 2, ZLC_K7TAYLOR): on a frozen node the scan reads Λ's values alone (memory, separation:
    // `eigvals_in`, the same values bit for bit) and e^{Λδ} for the node's two half-spacings (Taylor); no eigenvectors.
    let s = kn.p.len();
    let zero = Mat::zeros(s, s);
    let taylor = !lag && k7_taylor();
    let mut ex = None;
    let (values, e) = if taylor {
        let vals = K7_EIG.with(|c| {
            let (es, vals) = &mut *c.borrow_mut();
            motion_core::eigvals_in(&kn.lambda, es, vals).map(|_| vals.clone())
        });
        (vals.map_err(|e| format!("eig(Λ) {e:?}"))?, None)
    } else {
        let (e, _) = motion_core::eig(&kn.lambda).map_err(|e| format!("eig(Λ) {e:?}"))?;
        (e.values.clone(), Some(e))
    };
    let near = |v: C64, of: &[C64]| of.iter().map(|m| (*m - v).abs()).fold(f64::INFINITY, f64::min);
    let moved = values.iter().map(|&v| near(v, &kn.mu_s)).fold(0.0, f64::max);
    let sep = values.iter().map(|&v| near(v, &kn.mu_f)).fold(f64::INFINITY, f64::min);
    let separated = moved < sep;
    let memory = motion_model::riccati::memory(&values);
    let (cell_v, cell_n) = if lag {
        let e = e.expect("decomposed");
        // ZLC_XSAME / ZLC_KAFROZEN: the frozen cells (Λ̃₁ = 0), the product's `site` likewise.
        let lt1 = if crate::study::kafrozen() { &zero } else { &kn.ltilde1 };
        // LIMIT-M2: Λ̃₂ where made (ZLC_M2ORD2; none with ZLC_KANO2, as the product's `site`).
        let lt2 = if crate::study::kafrozen() || crate::study::kano2() || kn.ltilde2.data.is_empty() { &zero } else { &kn.ltilde2 };
        let (cv, _) = cells(&kn.lambda_lag, lt1, lt2)?;
        let (cn, _) = cells_on(&kn.lambda, lt1, lt2, &e, Work::default())?;
        (cv, Some(cn))
    } else if let Some(e) = e {
        // Frozen: V's and N's cells are the same cell (Λ, no Λ̃): made once (LIMIT-K round 6, item 2).
        let (cv, _) = cells_on(&kn.lambda, &zero, &zero, &e, Work::default())?;
        (cv, None)
    } else {
        // The cell kept for any stretch other than the two half-spacings (it decomposes on demand).
        let pw = super::expo::powers(&kn.lambda);
        let dp = if i > 0 { 0.5 * (t - path.nodes[i - 1].0) } else { 0.0 };
        let dn = if i + 1 < path.nodes.len() { 0.5 * (path.nodes[i + 1].0 - t) } else { 0.0 };
        let (mut ep, mut en, mut tmp) = (super::ws::zeros(s, s).into_mat(), super::ws::zeros(s, s).into_mat(), super::ws::zeros(s, s));
        let rp = super::expo::expm(&pw, dp, &mut ep, &mut tmp);
        let rn = super::expo::expm(&pw, dn, &mut en, &mut tmp);
        ex = Some(Taylor { pw, maps: std::sync::Mutex::new(vec![(dp, ep, rp), (dn, en, rn)]) });
        let (cv, _) = cells(&kn.lambda, &zero, &zero)?;
        (cv, None)
    };
    let ro = read_ops(&kn, cand);
    let cx = cand.then(|| cand_extra(&kn, &node, model, lag));
    let rcov = (!cand && m3jlin()).then(|| force_cov(&kn, node.dimension(), lag));
    // LIMIT-K round 7 (item 1, ZLC_K7WS): what the scan reads no more goes back to this (the making) thread's storage
    // now: the dual, C_S, K's matrix, the lab's composed operators and K_f (the read table holds them), and on the
    // reference C_F and W_g (its sufficiency reads (B·C_F)_S).
    if super::ws::on() && std::env::var_os("ZLC_K6OLDREAD").is_none() && !k6_check() && !keep {
        kn.give_unread(cand);
    }
    drop(_g);
    if let Some(f) = m6_nodehash() {
        // LIMIT-M6 (measurement only, ZLC_M6NODEHASH=<file>): the node's values hashed with its point, to read whether
        // a node at the same point is the same node at another spacing (B's premise (i)).
        fn eat(h: &mut u64, m: &Mat) {
            for z in &m.data {
                for b in [z.re.to_bits(), z.im.to_bits()] {
                    *h = (*h ^ b).wrapping_mul(0x100000001b3);
                }
            }
        }
        let mut h = 0xcbf29ce484222325u64;
        let k = &kn;
        for m in [&k.v, &k.w, &k.x, &k.dx, &k.lambda, &k.x1, &k.xdot, &k.lambda_lag, &k.ltilde1] {
            eat(&mut h, m);
        }
        let h1 = h;
        for m in [&k.xddot, &k.ltilde2] {
            eat(&mut h, m);
        }
        let line = format!("{}	{}	{}	{}	{:016x}	{:016x}	{:016x}	{:016x}	{:016x}	{:016x}	{}	{}
", cand as u8, k.p.len(), lag as u8, i, t.to_bits(), r[0].to_bits() ^ r[1].to_bits().rotate_left(21) ^ r[2].to_bits().rotate_left(42), kappa[0].to_bits() ^ kappa[1].to_bits().rotate_left(21) ^ kappa[2].to_bits().rotate_left(42), h1, h, memory.to_bits(), k.xddot.data.is_empty() as u8, model.retained().states.len());
        use std::io::Write;
        let _ = f.lock().unwrap().write_all(line.as_bytes());
    }
    Ok(PNode { t, r, kappa, vel, kn, cell_v, cell_n, memory, separated, solve_err, ratio, ro, cx, rcov, idx: i, ex, nkey, made_keep: keep, built: 0.0 })
}

/// LIMIT-M6 (measurement only): the node-hash file (ZLC_M6NODEHASH).
fn m6_nodehash() -> Option<&'static std::sync::Mutex<std::fs::File>> {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("ZLC_M6NODEHASH").ok().and_then(|p| std::fs::File::create(p).ok()).map(std::sync::Mutex::new)).as_ref()
}

impl Drop for PNode {
    /// LIMIT-K round 7 (item 1, ZLC_K7WS): the node's matrices back to the dropping thread's storage.
    fn drop(&mut self) {
        if super::ws::on() {
            self.kn.give_back();
            super::ws::give(std::mem::take(&mut self.ro.ops));
            super::ws::give(std::mem::take(&mut self.ro.vh));
            if let Some(ex) = self.ex.take() {
                for (_, m, _) in ex.maps.into_inner().unwrap() {
                    super::ws::give(m);
                }
            }
        }
    }
}

impl PNode {
    /// LIMIT-K round 7 (item 2): the Taylor map of side 0 (from the previous boundary) or 1 (to the next) where its
    /// half-spacing is this stretch's.
    fn taylor_apply(&self, delta: f64, x: &[C64]) -> Option<(Vec<C64>, f64)> {
        self.ex.as_ref().map(|t| t.with(delta, |m, r| (m.apply(x).0, r)))
    }
    fn taylor_map(&self, delta: f64) -> Option<(Mat, f64)> {
        self.ex.as_ref().map(|t| t.with(delta, |m, r| (m.clone(), r)))
    }
    fn cell(&self, o: usize) -> &Cell {
        match (&self.cell_n, o) {
            (Some(c), 2) => c,
            _ => &self.cell_v,
        }
    }
    /// The full dressed coordinate (m × m) of x lifted by the order o's lift at the offset δ.
    fn lift(&self, x: &[C64], o: usize, lag: bool, delta: f64) -> Mat {
        let nd = &self.kn;
        let (m, s) = (nd.m, nd.p.len());
        let mut full = Mat::zeros(m, m);
        for (j, &pl) in nd.p.iter().enumerate() {
            full.data[pl] = x[j];
        }
        for (fi, &pl) in nd.q.iter().enumerate() {
            let mut acc = C64::ZERO;
            for (a, b) in nd.x.data[fi * s..(fi + 1) * s].iter().zip(x) {
                acc = acc.mul_add(*a, *b);
            }
            if lag && o <= 1 {
                for (a, b) in nd.x1.data[fi * s..(fi + 1) * s].iter().zip(x) {
                    acc = acc.mul_add(*a, *b);
                }
            }
            if lag && delta != 0.0 && !crate::study::kafrozen() {
                let mut d = C64::ZERO;
                for (a, b) in nd.xdot.data[fi * s..(fi + 1) * s].iter().zip(x) {
                    d = d.mul_add(*a, *b);
                }
                acc += d.scale(delta);
                // LIMIT-M2: ½δ²Ẍ where made.
                if !nd.xddot.data.is_empty() && !crate::study::kano2() {
                    let mut d2 = C64::ZERO;
                    for (a, b) in nd.xddot.data[fi * s..(fi + 1) * s].iter().zip(x) {
                        d2 = d2.mul_add(*a, *b);
                    }
                    acc += d2.scale(0.5 * delta * delta);
                }
            }
            full.data[pl] = acc;
        }
        full
    }
    /// The block's lab density V·ρ̂·V† (m × m).
    fn unembed(&self, full: &Mat) -> Mat {
        let (t1, _) = Mat::mul(&self.kn.v, full);
        Mat::mul(&t1, &self.kn.v.adjoint()).0
    }
    /// The sector vector (the product's place order) of a full dressed coordinate.
    fn sector(&self, full: &Mat) -> Vec<C64> {
        self.kn.places.iter().map(|&pl| full.data[pl]).collect()
    }
    /// The readings (the product's `read::reading`): rows, rate, with `temperature` F̄ and D (with K_f); the lab density
    /// n × n (trace one).
    fn reading(&self, full: &Mat, temperature: bool) -> (Read, Mat) {
        let nd = &self.kn;
        let (m, n) = (nd.m, nd.n);
        let rb = self.unembed(full);
        let tr: f64 = (0..m).map(|i| rb[(i, i)].re).sum();
        let st = &nd.states;
        let mut rho = Mat::zeros(n, n);
        for a in 0..m {
            for b in 0..m {
                rho.data[st[a] * n + st[b]] = rb.data[a * m + b].scale(1.0 / tr);
            }
        }
        let mut rows = vec![0.0; motion_atom::STATES.max(n)];
        for i in 0..n {
            rows[i] = rho[(i, i)].re;
        }
        rows.truncate(motion_atom::STATES);
        let rd = |o: &Mat| -> C64 {
            let mut acc = C64::ZERO;
            for a in 0..m {
                for b in 0..m {
                    acc = acc.mul_add(o[(st[a], st[b])], rho[(st[b], st[a])]);
                }
            }
            acc
        };
        let rate = rd(&nd.lab.decay).re;
        let (mut force, mut diffusion) = ([0.0; 3], [0.0; 3]);
        if let (true, Some(f), Some(dd)) = (temperature, &nd.lab.force, &nd.lab.diffusion) {
            for a in 0..3 {
                force[a] = rd(&f[a]).re;
                diffusion[a] = rd(&dd[a]).re;
                if let Some(kf) = &nd.kf {
                    let _gk = motion_core::kt::enter(motion_core::kt::R_READ_KFF);
                    let (kfa, _) = Mat::mul(&kf[a], &f[a]);
                    diffusion[a] += rd(&kfa).re - rd(&kf[a]).re * force[a];
                }
            }
        }
        let mut populations = [0.0; GROUND];
        let g = GROUND.min(n);
        let total: f64 = (0..g).map(|i| rho[(i, i)].re).sum();
        for (i, p) in populations.iter_mut().enumerate().take(g) {
            *p = rho[(i, i)].re / total;
        }
        (Read { t: self.t, rows, force, diffusion, rho: None, populations, trace: tr, rate, round: 0.0 }, rho)
    }
    /// LIMIT-M2 (item 2): whether this node holds what a landing and e_fibre read (its dual and its error, C, W_g, K).
    fn dual_held(&self) -> bool {
        self.kn.dual_err.is_some() && !self.kn.y.data.is_empty() && !self.kn.kmat.data.is_empty() && !self.kn.c_f.data.is_empty()
    }

    /// LIMIT-M2 (item 2): the landing at this node of V's lab density ρ (trace one), the product's `scan::landed`: the
    /// jumps' landed density Σ_c L_cρL_c†/λ, its n_opt by the prototype's `KNode::landing` (to rounding, LIMIT_K §14.1),
    /// its error n_opt times the dual's, the kicks Σ_c b_c,a²·λ_c.
    fn landed(&self, rho: &Mat) -> Option<crate::paths::scan::Landed> {
        let n = rho.rows;
        let mut l = Mat::zeros(n, n);
        let mut rate = 0.0;
        let mut kicks = [0.0; 3];
        for j in &self.kn.lab.jumps {
            let (kick, lambda, _) = crate::paths::lab::kick(j, rho);
            let (lr, _) = j.mul(None, rho);
            let (lrl, _) = j.mul_adjoint(&lr);
            l.add_scaled(C64::ONE, &lrl);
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
        let (excess, _) = self.kn.landing(&l);
        Some(crate::paths::scan::Landed { node: self.idx, excess, error: excess.abs() * self.kn.dual_err.unwrap_or(f64::INFINITY), kicks })
    }

    /// LIMIT-M2 (item 2): e_fibre of the start on V at this node (the product's `start::enter`, `Target::Ground`, fibre):
    /// the rest of the ground target past the least squares fit, its dressed coordinate, the fast fibre's part
    /// b_d = w_Q − X̃ρ_P ((I − YX̃)ρ_P = w_P − Y·w_Q) as [Y·b_d; b_d]; its largest shown row over the lifted start's trace.
    fn e_fibre(&self, ground: &[C64], sigma: &[C64], lag: bool) -> Result<f64, String> {
        let nd = &self.kn;
        let (n, m, s) = (nd.n, nd.m, nd.p.len());
        let g = GROUND.min(n);
        let lifted = self.lift(sigma, order_of(V), lag, 0.0);
        let rb = self.unembed(&lifted);
        let tr: f64 = (0..m).map(|a| rb[(a, a)].re).sum();
        let mut rest = Mat::zeros(m, m);
        let mut any = false;
        for i in 0..g {
            for l in 0..g {
                let (a, b) = (nd.local[i], nd.local[l]);
                if a == usize::MAX || b == usize::MAX {
                    continue;
                }
                let r = ground[i * GROUND + l] - rb[(a, b)];
                any |= r != C64::ZERO;
                rest[(a, b)] = r;
            }
        }
        if !any {
            return Ok(0.0);
        }
        let (t1, _) = Mat::mul(&nd.w, &rest);
        let (wd, _) = Mat::mul(&t1, &nd.w.adjoint());
        let wp: Vec<C64> = nd.p.iter().map(|&pl| wd.data[pl]).collect();
        let wq: Vec<C64> = nd.q.iter().map(|&pl| wd.data[pl]).collect();
        let (yx, _) = Mat::mul(&nd.y, &nd.x);
        let (yw, _) = nd.y.apply(&wq);
        let mut mm = Mat::identity(s);
        mm.add_scaled(-C64::ONE, &yx);
        let rhs: Vec<C64> = wp.iter().zip(&yw).map(|(x, y)| *x - *y).collect();
        let (lu, _) = Lu::factor(&mm).map_err(|_| "the fast fibre meets the slow block".to_string())?;
        let (rho_p, _) = lu.solve(&Mat { rows: s, cols: 1, data: rhs });
        let (xr, _) = nd.x.apply(&rho_p.data);
        let bd: Vec<C64> = wq.iter().zip(&xr).map(|(x, y)| *x - *y).collect();
        let (yb, _) = nd.y.apply(&bd);
        let mut fast = Mat::zeros(m, m);
        for (j, &pl) in nd.p.iter().enumerate() {
            fast.data[pl] = yb[j];
        }
        for (fi, &pl) in nd.q.iter().enumerate() {
            fast.data[pl] = bd[fi];
        }
        let fb = self.unembed(&fast);
        // The shown rows: a candidate's through its shown lift (the folded-out states' too), the reference's diagonal.
        let top = match &self.cx {
            Some(cx) => lift_rows(&cx.lift, &nd.states, m, n, &fb.data).iter().map(|x| x.abs()).fold(0.0, f64::max),
            None => (0..m).map(|a| fb[(a, a)].abs()).fold(0.0, f64::max),
        };
        Ok(top / tr.abs())
    }

    /// The start on this node of the order o (the product's `start::enter` least squares, `Target::Ground`).
    fn enter(&self, ground: &[C64], o: usize, lag: bool) -> Result<Vec<C64>, String> {
        let nd = &self.kn;
        let g = GROUND.min(nd.n);
        let s = nd.p.len();
        let gl: Vec<usize> = (0..g).map(|i| nd.local[i]).collect();
        let b: Vec<C64> = (0..g * g).map(|e| ground[(e / g) * GROUND + e % g]).collect();
        let mut a = Mat::zeros(g * g, s);
        for j in 0..s {
            let mut e = vec![C64::ZERO; s];
            e[j] = C64::ONE;
            let rb = self.unembed(&self.lift(&e, o, lag, 0.0));
            for i in 0..g {
                for l in 0..g {
                    a[(i * g + l, j)] = rb[(gl[i], gl[l])];
                }
            }
        }
        let ah = a.adjoint();
        let (ata, _) = Mat::mul(&ah, &a);
        let (atb, _) = ah.apply(&b);
        let (lu, _) = Lu::factor(&ata).map_err(|_| "P's ground part does not span its ground pairs".to_string())?;
        let (sigma, _) = lu.solve(&Mat { rows: s, cols: 1, data: atb });
        Ok(sigma.data)
    }
}

/// a → b for the order o: a's cell to the boundary, the lift there, the hand-over K = W_b·V_a, b's P, b's cell.
fn advance(a: &PNode, b: &PNode, x: &[C64], o: usize, lag: bool, nsub: usize, cand: bool) -> Result<(Vec<C64>, f64), String> {
    let _g = motion_core::kt::enter(cls(cand, motion_core::kt::R_ADV, motion_core::kt::K_ADV));
    let delta = 0.5 * (b.t - a.t);
    let (x1, r1) = match a.taylor_apply(delta, x) {
        Some(done) => done,
        None => {
            let (x1, r1, _) = a.cell(o).advance(x, 0.0, delta, nsub)?;
            (x1, r1)
        }
    };
    let _kh = motion_core::kt::enter(motion_core::kt::ADV_HAND);
    let full = a.lift(&x1, o, lag, delta);
    let (kk, _) = Mat::mul(&b.kn.w, &a.kn.v);
    let (t1, _) = Mat::mul(&kk, &full);
    let (rb, _) = Mat::mul(&t1, &kk.adjoint());
    let x2: Vec<C64> = b.kn.p.iter().map(|&pl| rb.data[pl]).collect();
    drop(_kh);
    let (x3, r2) = match b.taylor_apply(delta, &x2) {
        Some(done) => done,
        None => {
            let (x3, r2, _) = b.cell(o).advance(&x2, -delta, 0.0, nsub)?;
            (x3, r2)
        }
    };
    Ok((x3, r1 + r2))
}

/// d_k (the product's `sufficiency`): inst = rows of [0; ΔX̃x], rate = rows of V's lift of (B_S·C_F·ΔX̃x), over tr.
fn sufficiency(nd: &PNode, x: &[C64], lag: bool, trace: f64, span: f64) -> f64 {
    let kn = &nd.kn;
    if let Some(e) = &kn.suff {
        return suff_d(e, x, kn.m, trace, span);
    }
    let (u1, _) = kn.dx.apply(x);
    let (m, s) = (kn.m, kn.p.len());
    let mut inst = Mat::zeros(m, m);
    for (fi, &pl) in kn.q.iter().enumerate() {
        inst.data[pl] = u1[fi];
    }
    let ri = nd.unembed(&inst);
    let (u2, _) = kn.bs_cf(&u1);
    let _ = s;
    let rr = nd.unembed(&nd.lift(&u2, V, lag, 0.0));
    (0..m).map(|i| (ri[(i, i)].abs() + rr[(i, i)].abs() * span) / trace.abs()).fold(0.0, f64::max)
}

/// V's record at a node (the product's `record_rest` without the J_lin parts).
fn record_of(nd: &PNode, read: &Read, model: &Model) -> Record {
    let depths = model.depths();
    let (loss, _) = model.scene().loss_energy(&depths, &nd.r, &nd.kappa, &read.populations);
    let (wells, _) = model.scene().trap_potential(&depths, &nd.r);
    let mut trap_force = [0.0; 3];
    let mut curvature = [0.0; 3];
    for (well, &pg) in wells.iter().zip(read.populations.iter()) {
        for a in 0..3 {
            trap_force[a] -= pg * well.gradient[a];
            curvature[a] += pg * well.hessian[a][a];
        }
    }
    Record {
        t: nd.t,
        u_in: None,
        u_out: None,
        hand: None,
        force: Default::default(),
        source: Default::default(),
        source_f: None,
        source_jc: None,
        energy: loss.energy,
        trap_force,
        curvature,
        velocity: nd.vel,
        diffusion: read.diffusion,
        mean_force: read.force,
    }
}

/// The product's Site at one node (the landings, the start's e_fibre), with the dual.
fn product_site(model: &Model, path: &Path, i: usize, k: usize, lag: bool, cand: bool) -> Result<Option<Site>, String> {
    let blocks = &model.structure().blocks;
    let states = &model.retained().states;
    let making = Making {
        blocks,
        ground: (!cand).then(|| blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < GROUND).count()).collect()),
        hbar_over_mass: model.scene().hbar_over_mass(),
        p_states: states,
        q_states: &model.fold_plan().q,
    };
    let hm = making.hbar_over_mass;
    let rates = |j: usize| -> Result<(motion_model::NodeRef, Rates), String> {
        let (t, r, kappa) = path.nodes[j];
        let node = model.point_node(r, kappa, t, READ)?;
        let v = kappa.map(|x| hm * x);
        let rt = if lag { Rates::of(&node, v, t).0 } else { Rates::bare(t, v) };
        Ok((node, rt))
    };
    let at = rates(i)?;
    let lo = if lag && i > 0 { Some(rates(i - 1)?) } else { None };
    let hi = if lag && i + 1 < path.nodes.len() { Some(rates(i + 1)?) } else { None };
    let (site, _) = Site::make(&at.0, lo.as_ref().map(|x| &x.1), &at.1, hi.as_ref().map(|x| &x.1), &making, k, false, true, false)?;
    Ok(site)
}

struct Walker {
    at: usize,
    x: Vec<C64>,
    done: bool,
    round: f64,
    prev: Option<Station>,
}

/// The reference's scan on the prototype (module text); None where it is not handled (the product's scan then runs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_ref(paths: &Paths, path: &Path, model: &Model, k: usize, can_grow: bool, base: usize, from: usize, begin: &mut Begin, landing: &[usize]) -> Option<Result<Scanned, String>> {
    scan_impl(false, paths, path, model, k, can_grow, base, from, begin, landing)
}

/// LIMIT-K round 6 (item 4): a candidate's scan on the prototype (V's records with their maps and J_lin sources).
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_cand(paths: &Paths, path: &Path, model: &Model, k: usize, can_grow: bool, base: usize, from: usize, begin: &mut Begin, landing: &[usize]) -> Option<Result<Scanned, String>> {
    // Only a candidate of ground states alone (G): one with excited states takes K_f (the product's `with_fast`), not
    // checked here against the product -- its scan stays the product's.
    if model.retained().states.iter().any(|&st| st >= GROUND) && !m2candx() {
        return None;
    }
    scan_impl(true, paths, path, model, k, can_grow, base, from, begin, landing)
}

#[allow(clippy::too_many_arguments)]
fn scan_impl(cand: bool, paths: &Paths, path: &Path, model: &Model, k: usize, can_grow: bool, base: usize, from: usize, begin: &mut Begin, landing: &[usize]) -> Option<Result<Scanned, String>> {
    use rayon::prelude::*;
    let _gk = motion_core::kt::enter(cls(cand, motion_core::kt::R_OTHER, motion_core::kt::K_OTHER2));
    let lag = !crate::study::noorders();
    let lean = crate::study::lean() && !lag;
    let nodes = &path.nodes;
    let path_end = nodes.len().checked_sub(1)?;
    let mut last = path_end;
    let mut out = Scanned {
        reads: Default::default(),
        records: Vec::new(),
        maps: match begin {
            Begin::Resume { maps, .. } => std::mem::take(maps),
            _ => Default::default(),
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
    let mut t_start = nodes[from].0;
    let mut walkers: Option<Vec<Walker>> = None;
    let mut lo = from;
    if let Begin::Resume { stations, start, record, .. } = &*begin {
        walkers = Some(stations.iter().map(|s| Walker { at: s.at, x: s.x.clone(), done: false, round: s.round, prev: None }).collect());
        out.start = *start;
        t_start = nodes[*start].0;
        out.records.extend(record.iter().cloned());
        lo = stations.iter().map(|s| s.at).min().unwrap_or(from).min(from);
    }
    let ground_target: Option<Vec<C64>> = match &*begin {
        Begin::Scout(g) => Some(g.clone()),
        _ => None,
    };
    let mut held: BTreeMap<usize, PNode> = BTreeMap::new();
    let mut made = lo;
    let mut stopped = false;
    let mut cm = 0.0;
    let seg = seg_len();
    // V's states by node (the frozen run's A, N and V_F take them, the product's ZLC_LEAN).
    let mut vx: BTreeMap<usize, (Vec<C64>, f64)> = BTreeMap::new();
    // LIMIT-K round 6 (item 1): the arrivals, read per node in one batch (ZLC_K6OLDREAD: one by one, the round-5 way).
    let old_read = std::env::var("ZLC_K6OLDREAD").is_ok() && !cand;
    let mut pending: Vec<Arr> = Vec::new();
    let mut rs = RdScratch { cand, ..Default::default() };
    let streaming = stream_mul();
    struct Active(bool);
    impl Drop for Active {
        fn drop(&mut self) {
            if self.0 {
                STREAMING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    let _active = Active(streaming.is_some());
    if streaming.is_some() {
        STREAMING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let stream_cell: std::cell::RefCell<Option<Stream>> = std::cell::RefCell::new(streaming.map(|m| Stream::new(path_end + 1, m)));
    let result: Result<(), String> = rayon::in_place_scope(|scope| (|| {
        let stream_cell = &stream_cell;
        // LIMIT-M2 (item 4): hand out the nodes up to W ahead of `made` and take the made ones in order from `made`
        // (none where the next is not made yet).
        let take_stream = |made: usize, last: usize| -> Result<Vec<Result<(PNode, f64), String>>, String> {
            let mut guard = stream_cell.borrow_mut();
            let st = guard.as_mut().expect("streaming");
            let hi = (made + st.window() - 1).min(last);
            let two = ord2() && lag;
            if two {
                for j in made.saturating_sub(1)..=(hi + 1).min(path_end) {
                    if !st.spawned_a[j] {
                        st.spawned_a[j] = true;
                        let slots = st.a.clone();
                        scope.spawn(move |_| {
                            let made = point_rates(model, path, j, cand);
                            *slots[j].lock().unwrap() = Some(made);
                        });
                    }
                }
                for j in made.saturating_sub(1)..=(hi + 1).min(path_end) {
                    if st.rates.contains_key(&j) {
                        continue;
                    }
                    let got = st.a[j].lock().unwrap().take();
                    if let Some(r) = got {
                        let (mask, node, rates) = r?;
                        st.rates.insert(j, std::sync::Arc::new(rates));
                        if j >= made {
                            st.points.insert(j, (mask, node));
                        }
                    }
                }
                for i in made..=hi {
                    let ready = st.rates.contains_key(&i) && (i == 0 || st.rates.contains_key(&(i - 1))) && (i >= path_end || st.rates.contains_key(&(i + 1)));
                    if st.spawned_b[i] || !ready {
                        continue;
                    }
                    st.spawned_b[i] = true;
                    let node = st.points.remove(&i);
                    let at = st.rates[&i].clone();
                    let lo = if i > 0 { Some(st.rates[&(i - 1)].clone()) } else { None };
                    let up = if i < path_end { Some(st.rates[&(i + 1)].clone()) } else { None };
                    let slots = st.b.clone();
                    scope.spawn(move |_| {
                        let made = with_scratch(|sc, tl| {
                            let before = tl.total();
                            let pre = Pre { node, at: &at, lo: lo.as_deref(), hi: up.as_deref() };
                            KEEP.with(|c| c.set(keeps(cand, i, from, landing)));
                            make_with(model, path, i, k, lag, cand, Some(pre), sc, tl).map(|p| (p, tl.total() - before))
                        });
                        *slots[i].lock().unwrap() = Some(made);
                    });
                }
            } else {
                for i in made..=hi {
                    if !st.spawned_b[i] {
                        st.spawned_b[i] = true;
                        let slots = st.b.clone();
                        scope.spawn(move |_| {
                            let made = with_scratch(|sc, tl| {
                                let before = tl.total();
                                KEEP.with(|c| c.set(keeps(cand, i, from, landing)));
                                make(model, path, i, k, lag, cand, sc, tl).map(|p| (p, tl.total() - before))
                            });
                            *slots[i].lock().unwrap() = Some(made);
                        });
                    }
                }
            }
            let mut out = Vec::new();
            let mut i = made;
            while i <= last {
                let got = st.b[i].lock().unwrap().take();
                match got {
                    Some(r) => out.push(r),
                    None => break,
                }
                i += 1;
            }
            // The Rates a node still to be made reads: from the one before the next on.
            let keep = i.saturating_sub(1);
            st.rates.retain(|&j, _| j >= keep);
            Ok(out)
        };
        let mut took = true;
        // The nodes [a, z], made on the pool.
        let build_seg1 = |a: usize, z: usize| -> Vec<Result<(PNode, f64), String>> {
            let _gw = motion_core::kt::enter(motion_core::kt::R_SEGWAIT);
            (a..=z)
                .into_par_iter()
                .map_init(
                    || (Scratch::default(), Tally::default()),
                    |(sc, tl), i| {
                        let before = tl.total();
                        KEEP.with(|c| c.set(keeps(cand, i, from, landing)));
                        make(model, path, i, k, lag, cand, sc, tl).map(|p| (p, tl.total() - before))
                    },
                )
                .collect()
        };
        // LIMIT-M2 (ZLC_M2ORD2): the point nodes and Rates made ahead (stage A), kept past a segment for its last node's
        // and the next one's neighbours: node index -> (its point node until its kernel takes it, its Rates).
        let carry: std::sync::Mutex<(BTreeMap<usize, (Option<Vec<bool>>, motion_model::NodeRef)>, BTreeMap<usize, std::sync::Arc<Rates>>)> = std::sync::Mutex::new(Default::default());
        let two = ord2() && lag;
        let build_seg2 = |a: usize, z: usize| -> Vec<Result<(PNode, f64), String>> {
            let _gw = motion_core::kt::enter(motion_core::kt::R_SEGWAIT);
            let (lo_i, hi_i) = (a.saturating_sub(1), (z + 1).min(path_end));
            let need: Vec<usize> = {
                let c = carry.lock().unwrap();
                (lo_i..=hi_i).filter(|j| !c.1.contains_key(j)).collect()
            };
            let made: Vec<(usize, Result<(Option<Vec<bool>>, motion_model::NodeRef, Rates), String>)> = need.into_par_iter().map(|j| (j, point_rates(model, path, j, cand))).collect();
            {
                let mut c = carry.lock().unwrap();
                for (j, m) in made {
                    match m {
                        Ok((mask, node, rates)) => {
                            c.1.insert(j, std::sync::Arc::new(rates));
                            if j >= a {
                                c.0.insert(j, (mask, node));
                            }
                        }
                        Err(e) => return vec![Err(e)],
                    }
                }
            }
            let rates: BTreeMap<usize, std::sync::Arc<Rates>> = carry.lock().unwrap().1.range(lo_i..=hi_i).map(|(j, r)| (*j, r.clone())).collect();
            let built: Vec<Result<(PNode, f64), String>> = (a..=z)
                .into_par_iter()
                .map_init(
                    || (Scratch::default(), Tally::default()),
                    |(sc, tl), i| {
                        let before = tl.total();
                        let node = carry.lock().unwrap().0.remove(&i);
                        let pre = Pre { node, at: &rates[&i], lo: if i > 0 { Some(&*rates[&(i - 1)]) } else { None }, hi: if i < path_end { Some(&*rates[&(i + 1)]) } else { None } };
                        KEEP.with(|c| c.set(keeps(cand, i, from, landing)));
                        make_with(model, path, i, k, lag, cand, Some(pre), sc, tl).map(|p| (p, tl.total() - before))
                    },
                )
                .collect();
            let mut c = carry.lock().unwrap();
            c.1.retain(|&j, _| j >= z);
            c.0.retain(|&j, _| j > z);
            built
        };
        let build_seg = |a: usize, z: usize| -> Vec<Result<(PNode, f64), String>> { if two { build_seg2(a, z) } else { build_seg1(a, z) } };
        let mut ahead: Option<(usize, Vec<Result<(PNode, f64), String>>)> = None;
        loop {
            // LIMIT-M2 (item 4): nothing new taken the last time round: the pool helped (another task run here) while
            // the next node is being made.
            if streaming.is_some() && !took {
                let _gw = motion_core::kt::enter(motion_core::kt::R_SEGWAIT);
                if !matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
                    std::thread::yield_now();
                }
            }
            took = false;
            // The next segment, made on the pool (ZLC_K8PIPE: made while the one before is walked, below).
            if made <= last && !stopped {
                let (lo_seg, built) = match ahead.take() {
                    Some((a, built)) => (a, built),
                    None if streaming.is_some() => (made, take_stream(made, last)?),
                    None => (made, build_seg(made, (made + seg - 1).min(last))),
                };
                debug_assert_eq!(lo_seg, made);
                took = !built.is_empty();
                let hi = (made + built.len()).wrapping_sub(1);
                for (j, b) in built.into_iter().enumerate() {
                    let i = made + j;
                    let (mut p, c) = b?;
                    if c > 0.0 {
                        p.built = c;
                    }
                    cm += c;
                    NODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if !p.separated {
                        if can_grow && i >= from {
                            out.checked.insert(i, false);
                            stopped = true;
                            last = i.saturating_sub(1);
                            break;
                        }
                        return Err("KPROTO: a node that does not separate".into());
                    }
                    if i >= from {
                        out.separated.insert(i, true);
                        out.slow_k.insert(i, Some(p.kn.p.len()));
                        out.checked.insert(i, true);
                        if p.memory.is_finite() {
                            out.memory = out.memory.max(p.memory);
                        }
                    }
                    held.insert(i, p);
                }
                made = if stopped { last + 1 } else { hi.wrapping_add(1) };
            }
            if streaming.is_some() && !took && walkers.is_some() && made <= last && !stopped {
                continue;
            }
            if walkers.is_none() {
                let Some(&i) = held.keys().find(|&&i| i >= from && i <= last) else {
                    if stopped || made > last {
                        return Ok(());
                    }
                    continue;
                };
                let ground = ground_target.as_ref().ok_or("KPROTO: no start")?;
                let mut ws = Vec::with_capacity(VARIANTS);
                let _ge = motion_core::kt::enter(motion_core::kt::R_ENTER);
                for v in 0..VARIANTS {
                    let x = held[&i].enter(ground, order_of(v), lag)?;
                    ws.push(Walker { at: i, x, done: false, round: 0.0, prev: None });
                }
                // e_fibre: the product's own start (its dual), on V; LIMIT-M2 (item 2): the prototype's node where it holds
                // the dual.
                let _gp = motion_core::kt::enter(motion_core::kt::R_PSITE);
                if m2land() && held[&i].dual_held() {
                    out.e_fibre = held[&i].e_fibre(ground, &ws[V].x, lag)?;
                } else if let Some(mut site) = product_site(model, path, i, k, lag, cand)? {
                    let (_, e_fibre, _) = crate::paths::start::enter(&mut site, crate::paths::start::Target::Ground(ground), 0, true)?;
                    out.e_fibre = e_fibre;
                }
                drop(_gp);
                drop(_ge);
                out.start = i;
                t_start = nodes[i].0;
                vx.insert(i, (ws[V].x.clone(), 0.0));
                for v in 0..VARIANTS {
                    if old_read {
                        arrive(&mut out, &held, v, i, &ws[v].x, ws[v].round, paths, path, model, k, lag, t_start, landing)?;
                    } else {
                        pending.push(Arr { v, i, x: ws[v].x.clone(), round: ws[v].round });
                    }
                }
                walkers = Some(ws);
            }
            // LIMIT-K round 8 (ZLC_K8PIPE): the next segment made on the pool while this one is walked and read (two
            // stages: the slow variables' advance along the path is the only serial part; the nodes ahead of it are
            // independent). The walkers read only the nodes made before.
            let next = if k8_pipe() && made <= last && !stopped { Some((made, (made + seg - 1).min(last))) } else { None };
            let mut walk = || -> Result<(), String> {
                let ws = walkers.as_mut().expect("started");
                if lean && !vx.contains_key(&ws[V].at) {
                    vx.insert(ws[V].at, (ws[V].x.clone(), ws[V].round));
                }
                // LIMIT-M3 (item 5, ZLC_M3VPAR): the variants walk side by side on the pool -- each variant's advance
                // along the path is its own serial chain; one after another they made the path's serial part (tilt2:
                // 3.7 ms a node of 16.8), so few paths left could not fill the cores. Not where A, N, V_F copy V's
                // states (lean) or the arrivals are read one by one.
                if m3vpar() && !lean && !old_read {
                    let rs_m = std::sync::Mutex::new(&mut rs);
                    let held_r = &held;
                    let mut outs: Vec<Result<Vec<Arr>, String>> = (0..VARIANTS).map(|_| Ok(Vec::new())).collect();
                    rayon::scope(|sc| {
                        for (v, (w, o)) in ws.iter_mut().zip(outs.iter_mut()).enumerate() {
                            let rs_m = &rs_m;
                            sc.spawn(move |_| {
                                let mut arrs = Vec::new();
                                let r = (|| -> Result<(), String> {
                                    loop {
                                        if w.done {
                                            break;
                                        }
                                        let next = w.at + stride(v);
                                        if next > last {
                                            w.done = true;
                                            break;
                                        }
                                        if next >= made {
                                            break;
                                        }
                                        let (x, r) = if (cand || m3jlin()) && v == V && !crate::study::nojlin() && next == w.at + 1 {
                                            let mut g = rs_m.lock().unwrap();
                                            advance_mapped(&held_r[&w.at], &held_r[&next], &w.x, lag, substeps(v, base), &mut g)?
                                        } else {
                                            advance(&held_r[&w.at], &held_r[&next], &w.x, order_of(v), lag, substeps(v, base), cand)?
                                        };
                                        let round = w.round + r;
                                        w.prev = Some(Station { at: w.at, x: std::mem::take(&mut w.x), round: w.round });
                                        w.at = next;
                                        w.x = x;
                                        w.round = round;
                                        arrs.push(Arr { v, i: next, x: w.x.clone(), round });
                                    }
                                    Ok(())
                                })();
                                *o = r.map(|_| arrs);
                            });
                        }
                    });
                    for o in outs {
                        pending.extend(o?);
                    }
                    flush(&mut out, &held, &mut pending, &mut rs, paths, path, model, k, lag, t_start, landing)?;
                    return Ok(());
                }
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
                        let (x, round) = if lean && (v == A || v == N || v == VF) {
                            // Frozen: A, N and V_F are V's at the node (the product's ZLC_LEAN copies).
                            vx.get(&next).cloned().ok_or("KPROTO: V not at the node")?
                        } else {
                            let (x, r) = if (cand || m3jlin()) && v == V && !crate::study::nojlin() && next == ws[v].at + 1 {
                                advance_mapped(&held[&ws[v].at], &held[&next], &ws[v].x, lag, substeps(v, base), &mut rs)?
                            } else {
                                advance(&held[&ws[v].at], &held[&next], &ws[v].x, order_of(v), lag, substeps(v, base), cand)?
                            };
                            (x, ws[v].round + r)
                        };
                        ws[v].prev = Some(Station { at: ws[v].at, x: ws[v].x.clone(), round: ws[v].round });
                        ws[v].at = next;
                        ws[v].x = x;
                        ws[v].round = round;
                        if lean && v == V {
                            vx.insert(next, (ws[V].x.clone(), ws[V].round));
                        }
                        if old_read {
                            arrive(&mut out, &held, v, next, &ws[v].x, ws[v].round, paths, path, model, k, lag, t_start, landing)?;
                        } else {
                            pending.push(Arr { v, i: next, x: ws[v].x.clone(), round: ws[v].round });
                        }
                    }
                }
                flush(&mut out, &held, &mut pending, &mut rs, paths, path, model, k, lag, t_start, landing)?;
                Ok(())
            };
            let (built_next, walked) = match next {
                Some((a, z)) => {
                    let (w, b) = rayon::join(|| walk(), || Some((a, build_seg(a, z))));
                    (b, w)
                }
                None => (None, walk()),
            };
            walked?;
            ahead = built_next;
            let ws = walkers.as_mut().expect("started");
            if ws.iter().all(|w| w.done) {
                return Ok(());
            }
            let keep_from = ws.iter().filter(|w| !w.done).map(|w| w.at).min().unwrap_or(usize::MAX);
            if m6nest() {
                let gone: Vec<usize> = held.range(..keep_from).map(|(&i, _)| i).collect();
                for i in gone {
                    if let Some(p) = held.remove(&i) {
                        nest_put(p);
                    }
                }
            } else {
                held.retain(|&i, _| i >= keep_from);
            }
            vx.retain(|&i, _| i >= keep_from);
            if made > last && ahead.is_none() {
                return Err("KPROTO: walkers stuck".into());
            }
        }
    })());
    if m6nest() {
        for (_, p) in std::mem::take(&mut held) {
            nest_put(p);
        }
    }
    if let Err(e) = result {
        if e.starts_with("KPROTO") {
            FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!("KPROTO fallback to the product's scan: {e}");
            return None;
        }
        return Some(Err(e));
    }
    if !stopped {
        if let Some(ws) = walkers {
            for (v, w) in ws.into_iter().enumerate() {
                out.stations[v] = if w.at == path_end { w.prev } else { Some(Station { at: w.at, x: w.x, round: w.round }) };
            }
        }
    }
    out.work = Work(cm * motion_core::COMPLEX);
    Some(Ok(out))
}

/// The reads (and V's record, check, landing, the windows' entries) of variant v at node i.
#[allow(clippy::too_many_arguments)]
fn arrive(out: &mut Scanned, held: &BTreeMap<usize, PNode>, v: usize, i: usize, x: &[C64], round: f64, paths: &Paths, path: &Path, model: &Model, k: usize, lag: bool, t_start: f64, landing: &[usize]) -> Result<(), String> {
    let _g = motion_core::kt::enter(motion_core::kt::R_READ);
    let nd = &held[&i];
    let o = order_of(v);
    let full = nd.lift(x, o, lag, 0.0);
    let (mut read, rho) = nd.reading(&full, v != A && v != N);
    read.round = round;
    for (wi, win) in paths.windows.iter().enumerate() {
        if nd.t >= win.0 && nd.t <= win.1 {
            let e = out.entries.entry(paths.window_ids[wi]).or_insert_with(Default::default);
            if e[v].is_none() {
                e[v] = Some((i, nd.sector(&full)));
            }
        }
    }
    if v == V {
        let _gr = motion_core::kt::enter(motion_core::kt::R_READ_REC);
        out.records.push((i, record_of(nd, &read, model)));
        drop(_gr);
        let span = (nd.t - t_start).min(nd.memory);
        let _gs = motion_core::kt::enter(motion_core::kt::R_READ_SUF);
        let d = sufficiency(nd, x, lag, read.trace, span);
        drop(_gs);
        out.checks.push(Check { node: i, d, solve: nd.solve_err, ratio: nd.ratio });
        if landing.contains(&i) && m2land() && nd.dual_held() {
            if let Some(l) = nd.landed(&rho) {
                out.landed.push(l);
            }
        } else if landing.contains(&i) {
            let _gp = motion_core::kt::enter(motion_core::kt::R_PSITE);
            if let Some(site) = product_site(model, path, i, k, lag, false)? {
                let mut w = Work::default();
                if let Some(l) = crate::paths::scan::landed(&site, &rho, &mut w) {
                    out.landed.push(crate::paths::scan::Landed { node: i, ..l });
                }
            }
        }
        read.rho = Some(std::sync::Arc::new(rho));
    }
    let _ = VF;
    out.reads[v].push((i, read));
    Ok(())
}

/// LIMIT-K round 6 (item 1): one arrival waiting for its node's batch.
struct Arr {
    v: usize,
    i: usize,
    x: Vec<C64>,
    round: f64,
}

/// The batch's buffers (one per scan, reused node to node).
#[derive(Default)]
struct RdScratch {
    s: Mat,
    xs: Mat,
    x1s: Mat,
    h: Mat,
    t: Mat,
    tv: Mat,
    rb: Mat,
    tr: Mat,
    /// LIMIT-K round 6 (item 4): a candidate's scan; V's maps by node (U_out and T of a → a + 1, U_in at b) until
    /// the records hold them.
    cand: bool,
    vmaps: BTreeMap<usize, (Mat, Mat)>,
    uin: BTreeMap<usize, Mat>,
}

/// A·x by the product kernel (one column).
fn gemv(a: &Mat, x: &[C64]) -> Vec<C64> {
    let col = Mat { rows: x.len(), cols: 1, data: x.to_vec() };
    Mat::mul(a, &col).0.data
}

fn reshape(m: &mut Mat, rows: usize, cols: usize) {
    m.rows = rows;
    m.cols = cols;
    m.data.clear();
    m.data.resize(rows * cols, C64::ZERO);
}

/// The waiting arrivals, node by node in ascending order and variant by variant: each variant's reads stay in node
/// order, V's records and checks too, and a window's entry is still each variant's first node in it.
#[allow(clippy::too_many_arguments)]
fn flush(out: &mut Scanned, held: &BTreeMap<usize, PNode>, pending: &mut Vec<Arr>, rs: &mut RdScratch, paths: &Paths, path: &Path, model: &Model, k: usize, lag: bool, t_start: f64, landing: &[usize]) -> Result<(), String> {
    if pending.is_empty() {
        return Ok(());
    }
    pending.sort_by_key(|a| (a.i, a.v));
    let mut lo = 0;
    while lo < pending.len() {
        let i = pending[lo].i;
        let mut hi = lo;
        while hi < pending.len() && pending[hi].i == i {
            hi += 1;
        }
        arrive_node(out, held, &pending[lo..hi], rs, paths, path, model, k, lag, t_start, landing)?;
        lo = hi;
    }
    pending.clear();
    attach_maps(out, rs);
    Ok(())
}

/// The reads of every variant arriving at one node, as linear functionals of the lifted states (item 1): the lifts of
/// all of them at once (X·[x_1 … x_k], and X¹ where the order takes it), V's two sufficiency matrices beside, one V·[…]
/// and one […]·V† for all, the operators' traces as one product with the node's operator columns. The round-5
/// `reading` and `sufficiency` by the same formulas, summed in another order (equal to rounding; ZLC_K6RDCHECK
/// compares every read with the round-5 code).
#[allow(clippy::too_many_arguments)]
fn arrive_node(out: &mut Scanned, held: &BTreeMap<usize, PNode>, arrs: &[Arr], rs: &mut RdScratch, paths: &Paths, path: &Path, model: &Model, k: usize, lag: bool, t_start: f64, landing: &[usize]) -> Result<(), String> {
    let cand = rs.cand;
    let _g = motion_core::kt::enter(cls(cand, motion_core::kt::R_READ, motion_core::kt::K_READ));
    let i = arrs[0].i;
    let nd = &held[&i];
    let kn = &nd.kn;
    let (m, n, s, mm) = (kn.m, kn.n, kn.p.len(), kn.m * kn.m);
    let ka = arrs.len();
    let vpos = arrs.iter().position(|a| a.v == V);
    // V's sufficiency: u1 = ΔX̃x (q), u2 = (B·C_F·u1)_S (s).
    let suff = vpos.filter(|_| kn.suff.is_none()).map(|p| {
        let u1 = gemv(&kn.dx, &arrs[p].x);
        let u2 = if kn.bscf.data.is_empty() { kn.bs_cf(&u1).0 } else { gemv(&kn.bscf, &u1) };
        (u1, u2)
    });
    let nl = ka + suff.is_some() as usize;
    let nf = nl + suff.is_some() as usize;
    reshape(&mut rs.s, s, nl);
    for (c, a) in arrs.iter().enumerate() {
        for j in 0..s {
            rs.s.data[j * nl + c] = a.x[j];
        }
    }
    if let Some((_, u2)) = &suff {
        for j in 0..s {
            rs.s.data[j * nl + ka] = u2[j];
        }
    }
    Mat::mul_into(&kn.x, &rs.s, &mut rs.xs);
    if lag {
        Mat::mul_into(&kn.x1, &rs.s, &mut rs.x1s);
    }
    // H (m × m·nf): column block c the full dressed coordinate of column c (the lifts, then V's ΔX̃x on Q).
    let wide = m * nf;
    reshape(&mut rs.h, m, wide);
    for c in 0..nl {
        // The sufficiency's lift is V's.
        let o = if c < ka { order_of(arrs[c].v) } else { order_of(V) };
        let with1 = lag && o <= 1;
        for (j, &pl) in kn.p.iter().enumerate() {
            rs.h.data[(pl / m) * wide + c * m + pl % m] = rs.s.data[j * nl + c];
        }
        for (fi, &pl) in kn.q.iter().enumerate() {
            let mut z = rs.xs.data[fi * nl + c];
            if with1 {
                z += rs.x1s.data[fi * nl + c];
            }
            rs.h.data[(pl / m) * wide + c * m + pl % m] = z;
        }
    }
    if let Some((u1, _)) = &suff {
        for (fi, &pl) in kn.q.iter().enumerate() {
            rs.h.data[(pl / m) * wide + nl * m + pl % m] = u1[fi];
        }
    }
    // T = V·H; its blocks stacked (m·nf × m); RB = (stacked)·V†: block c is V·full_c·V† (row-major, m² apart).
    Mat::mul_into(&kn.v, &rs.h, &mut rs.t);
    reshape(&mut rs.tv, m * nf, m);
    for c in 0..nf {
        for a in 0..m {
            rs.tv.data[(c * m + a) * m..(c * m + a + 1) * m].copy_from_slice(&rs.t.data[a * wide + c * m..a * wide + c * m + m]);
        }
    }
    Mat::mul_into(&rs.tv, &nd.ro.vh, &mut rs.rb);
    // The traces of the arrivals' blocks with the operators: (ka × m²)·(m² × nops).
    let rbk = Mat { rows: ka, cols: mm, data: std::mem::take(&mut rs.rb.data) };
    Mat::mul_into(&rbk, &nd.ro.ops, &mut rs.tr);
    rs.rb.data = rbk.data;
    let nops = nd.ro.ops.cols;
    let check = k6_check();
    for (c, a) in arrs.iter().enumerate() {
        let v = a.v;
        let rb = &rs.rb.data[c * mm..(c + 1) * mm];
        let tr: f64 = (0..m).map(|x| rb[x * m + x].re).sum();
        let inv = 1.0 / tr;
        let st = &kn.states;
        let mut rows = vec![0.0; motion_atom::STATES.max(n)];
        let mut rho_c: Option<Mat> = None;
        if let Some(cx) = &nd.cx {
            // The shown rows through the lift: (L·ρ·L†)_ss, ρ the lab density (trace one).
            let mut rho = Mat::zeros(n, n);
            for x in 0..m {
                for y in 0..m {
                    rho.data[st[x] * n + st[y]] = rb[x * m + y].scale(inv);
                }
            }
            for (sr, row) in rows.iter_mut().enumerate().take(cx.lift.rows) {
                let l = &cx.lift.data[sr * n..(sr + 1) * n];
                let mut acc = C64::ZERO;
                for ii in 0..n {
                    if l[ii] == C64::ZERO {
                        continue;
                    }
                    let mut inner = C64::ZERO;
                    for jj in 0..n {
                        inner = inner.mul_add(rho.data[ii * n + jj], l[jj].conj());
                    }
                    acc = acc.mul_add(l[ii], inner);
                }
                *row = acc.re;
            }
            rho_c = Some(rho);
        } else {
            for x in 0..m {
                rows[st[x]] = rb[x * m + x].scale(inv).re;
            }
        }
        rows.truncate(motion_atom::STATES);
        let tc = &rs.tr.data[c * nops..(c + 1) * nops];
        let rate = tc[0].scale(inv).re;
        let (mut force, mut diffusion) = ([0.0; 3], [0.0; 3]);
        if v != A && v != N && nd.ro.temp {
            for ax in 0..3 {
                force[ax] = tc[1 + ax].scale(inv).re;
                diffusion[ax] = tc[4 + ax].scale(inv).re;
                if nd.ro.kf {
                    diffusion[ax] += tc[10 + ax].scale(inv).re - tc[7 + ax].scale(inv).re * force[ax];
                }
            }
        }
        let mut populations = [0.0; GROUND];
        let g = GROUND.min(n);
        let diag = |x: usize| -> f64 { rho_c.as_ref().map_or(rows[x], |r| r.data[x * n + x].re) };
        let total: f64 = (0..g).map(diag).sum();
        for (x, p) in populations.iter_mut().enumerate().take(g) {
            *p = diag(x) / total;
        }
        let mut read = Read { t: nd.t, rows, force, diffusion, rho: None, populations, trace: tr, rate, round: a.round };
        for (wi, win) in paths.windows.iter().enumerate() {
            if nd.t >= win.0 && nd.t <= win.1 {
                let e = out.entries.entry(paths.window_ids[wi]).or_insert_with(Default::default);
                if e[v].is_none() {
                    let sec: Vec<C64> = kn.places.iter().map(|&pl| rs.h.data[(pl / m) * wide + c * m + pl % m]).collect();
                    e[v] = Some((i, sec));
                }
            }
        }
        let mut d_suff = 0.0;
        if v == V {
            let rho = match rho_c.take() {
                Some(r) => r,
                None => {
                    let mut rho = Mat::zeros(n, n);
                    for x in 0..m {
                        for y in 0..m {
                            rho.data[st[x] * n + st[y]] = rb[x * m + y].scale(inv);
                        }
                    }
                    rho
                }
            };
            let _gr = motion_core::kt::enter(cls(cand, motion_core::kt::R_READ_REC, motion_core::kt::K_SWEEP));
            let mut rec = record_of(nd, &read, model);
            if let Some(cx) = &nd.cx {
                rec.force = cx.cov.clone();
                rec.source = sources(nd, &rho);
                rec.u_in = rs.uin.remove(&i).map(|u| out.maps.put(&u));
            } else if let Some(cov) = &nd.rcov {
                rec.force = cov.clone();
                rec.source = sources(nd, &rho);
                rec.u_in = rs.uin.remove(&i).map(|u| out.maps.put(&u));
            }
            out.records.push((i, rec));
            drop(_gr);
            let span = (nd.t - t_start).min(nd.memory);
            let d = if let Some(e) = &kn.suff {
                suff_d(e, &a.x, m, tr, span)
            } else {
            let rr = &rs.rb.data[ka * mm..(ka + 1) * mm];
            let ri = &rs.rb.data[nl * mm..(nl + 1) * mm];
            match &nd.cx {
                // A candidate's rows through its shown lift (the product's `rows_of`), the folded-out states' too.
                Some(cx) => {
                    let (a, b) = (lift_rows(&cx.lift, st, m, n, ri), lift_rows(&cx.lift, st, m, n, rr));
                    a.iter().zip(&b).map(|(x, y)| (x.abs() + y.abs() * span) / tr.abs()).fold(0.0, f64::max)
                }
                None => (0..m).map(|x| (ri[x * m + x].abs() + rr[x * m + x].abs() * span) / tr.abs()).fold(0.0, f64::max),
            }
            };
            d_suff = d;
            out.checks.push(Check { node: i, d, solve: nd.solve_err, ratio: nd.ratio });
            if landing.contains(&i) && m2land() && nd.dual_held() {
                if let Some(l) = nd.landed(&rho) {
                    out.landed.push(l);
                }
            } else if landing.contains(&i) {
                let _gp = motion_core::kt::enter(motion_core::kt::R_PSITE);
                if let Some(site) = product_site(model, path, i, k, lag, cand)? {
                    let mut w = Work::default();
                    if let Some(l) = crate::paths::scan::landed(&site, &rho, &mut w) {
                        out.landed.push(crate::paths::scan::Landed { node: i, ..l });
                    }
                }
            }
            read.rho = Some(std::sync::Arc::new(rho));
        }
        if check && !cand {
            let _gc = motion_core::kt::enter(motion_core::kt::R_READ_CHECK);
            let o = order_of(v);
            let full = nd.lift(&a.x, o, lag, 0.0);
            let (old, rho_old) = nd.reading(&full, v != A && v != N);
            let rel = |x: f64, y: f64| (x - y).abs() / y.abs().max(1e-300);
            let mut w = K6CHECK.lock().unwrap();
            let dr = old.rows.iter().zip(&read.rows).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            w[0] = w[0].max(dr);
            w[1] = w[1].max(rel(read.rate, old.rate));
            let fs = old.force.iter().map(|x| x.abs()).fold(1e-300, f64::max);
            let ds = old.diffusion.iter().map(|x| x.abs()).fold(1e-300, f64::max);
            w[2] = w[2].max(old.force.iter().zip(&read.force).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / fs);
            w[3] = w[3].max(old.diffusion.iter().zip(&read.diffusion).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / ds);
            w[4] = w[4].max(rel(read.trace, old.trace));
            w[5] = w[5].max(old.populations.iter().zip(&read.populations).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max));
            if let Some(rn) = &read.rho {
                let sc = rho_old.data.iter().map(|z| z.abs()).fold(1e-300, f64::max);
                w[6] = w[6].max(rho_old.data.iter().zip(&rn.data).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / sc);
                let span = (nd.t - t_start).min(nd.memory);
                let d_old = sufficiency(nd, &a.x, lag, old.trace, span);
                w[7] = w[7].max(rel(d_suff, d_old));
            }
            w[8] += 1.0;
        }
        out.reads[v].push((i, read));
    }
    Ok(())
}

/// ZLC_K6RDCHECK: every batched read against the round-5 one (rows, rate, F̄, D, trace, populations, ρ, d; count).
pub(crate) static K6CHECK: std::sync::Mutex<[f64; 9]> = std::sync::Mutex::new([0.0; 9]);
fn k6_check() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("ZLC_K6RDCHECK").is_ok())
}
/// The check's line (the selection prints it at its end).
pub(crate) fn k6_check_line() -> Option<String> {
    if !k6_check() {
        return None;
    }
    let w = K6CHECK.lock().unwrap();
    Some(format!("K6RDCHECK reads {} : rows {:.3e} rate {:.3e} force {:.3e} D {:.3e} trace {:.3e} populations {:.3e} V rho {:.3e} check d {:.3e}", w[8], w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]))
}

/// LIMIT-K round 6 (item 4): the J_lin sources on P's places (the product's `record_rest`): src_a = Σ_c b_c,a·L_cρL_c† −
/// (Σ_c b_c,a·λ_c)·ρ, b_c,a = Im tr(∂_aL_c·ρL_c†)/λ_c, λ_c = tr(L_cρL_c†); then W·src·W† on the block at P's places.
fn sources(nd: &PNode, rho: &Mat) -> [Vec<C64>; 3] {
    if m7src() {
        return sources_m7(nd, rho);
    }
    let kn = &nd.kn;
    let (m, n) = (kn.m, kn.n);
    let mut work = Work::default();
    let mut src = [Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n)];
    let mut mean = [0.0; 3];
    for j in &kn.lab.jumps {
        let (a_mat, _) = j.mul_adjoint(rho);
        let (lrl, _) = j.mul(None, &a_mat);
        let rate = j.trace_with(None, &a_mat, &mut work).re;
        let mut bk = [0.0; 3];
        if rate > 0.0 {
            for (a, b) in bk.iter_mut().enumerate() {
                *b = j.trace_with(Some(a), &a_mat, &mut work).im / rate;
            }
        }
        for a in 0..3 {
            mean[a] += bk[a] * rate;
            src[a].add_scaled(C64::real(bk[a]), &lrl);
        }
    }
    let st = &kn.states;
    let wh = kn.w.adjoint();
    [0, 1, 2].map(|a| {
        src[a].add_scaled(C64::real(-mean[a]), rho);
        let mut blk = Mat::zeros(m, m);
        for x in 0..m {
            for y in 0..m {
                blk.data[x * m + y] = src[a].data[st[x] * n + st[y]];
            }
        }
        let (t1, _) = Mat::mul(&kn.w, &blk);
        let (e, _) = Mat::mul(&t1, &wh);
        kn.p.iter().map(|&pl| e.data[pl]).collect()
    })
}

/// LIMIT-M7 (research, ZLC_M7SRC): `sources` on the block alone -- ρ is nought off the block's states, so ρ·L†'s
/// rows off them are nought and every term they give leaves a sum as it was; the sources are read on the block: each
/// element the same sums in the same order, on the thread's buffers (the same bits).
fn m7src() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7SRC").is_ok())
}

thread_local! {
    #[allow(clippy::type_complexity)]
    static SRC: std::cell::RefCell<(Vec<(usize, usize, C64)>, Vec<crate::paths::lab::Sums>, Vec<C64>, Vec<C64>, Vec<usize>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

fn sources_m7(nd: &PNode, rho: &Mat) -> [Vec<C64>; 3] {
    let kn = &nd.kn;
    let (m, n) = (kn.m, kn.n);
    let st = &kn.states;
    let mut src = [vec![C64::ZERO; m * m], vec![C64::ZERO; m * m], vec![C64::ZERO; m * m]];
    let mut mean = [0.0; 3];
    SRC.with(|c| {
        let mut c = c.borrow_mut();
        let (by_k, sums, arows, lrl, pos) = &mut *c;
        pos.clear();
        pos.resize(n, usize::MAX);
        for (x, &s) in st.iter().enumerate() {
            pos[s] = x;
        }
        for j in &kn.lab.jumps {
            j.mul_adjoint_rows(rho, st, by_k, sums, arows);
            j.mul_on(arows, st, pos, sums, lrl);
            let rate = j.trace_with_rows(None, arows, pos).re;
            let mut bk = [0.0; 3];
            if rate > 0.0 {
                for (a, b) in bk.iter_mut().enumerate() {
                    *b = j.trace_with_rows(Some(a), arows, pos).im / rate;
                }
            }
            for a in 0..3 {
                mean[a] += bk[a] * rate;
                let alpha = C64::real(bk[a]);
                for (x, y) in src[a].iter_mut().zip(lrl.iter()) {
                    *x = x.mul_add(alpha, *y);
                }
            }
        }
    });
    let wh = kn.w.adjoint();
    [0, 1, 2].map(|a| {
        let mut blk = Mat::zeros(m, m);
        let alpha = C64::real(-mean[a]);
        for x in 0..m {
            for y in 0..m {
                blk.data[x * m + y] = src[a][x * m + y].mul_add(alpha, rho.data[st[x] * n + st[y]]);
            }
        }
        let (t1, _) = Mat::mul(&kn.w, &blk);
        let (e, _) = Mat::mul(&t1, &wh);
        kn.p.iter().map(|&pl| e.data[pl]).collect()
    })
}

/// LIMIT-K round 6 (item 4): V's stretch a → a + 1 of a candidate by its maps (the product's V advance): U_out = a's
/// cell to the boundary, T = P_b(K·[I; Z]·K†) (K = W_b·V_a, Z a's lift at the boundary), U_in = b's cell from the
/// boundary; the state through the three, the maps kept for the records (J_lin's backward sweep).
fn advance_mapped(a: &PNode, b: &PNode, x: &[C64], lag: bool, nsub: usize, rs: &mut RdScratch) -> Result<(Vec<C64>, f64), String> {
    let _g = motion_core::kt::enter(cls(rs.cand, motion_core::kt::R_ADV, motion_core::kt::K_ADV));
    let o = order_of(V);
    let delta = 0.5 * (b.t - a.t);
    let (u_out, r1) = match a.taylor_map(delta) {
        Some(done) => done,
        None => {
            let (u, r, _) = a.cell(o).map(0.0, delta, nsub)?;
            (u, r)
        }
    };
    let (u_in, r2) = match b.taylor_map(delta) {
        Some(done) => done,
        None => {
            let (u, r, _) = b.cell(o).map(-delta, 0.0, nsub)?;
            (u, r)
        }
    };
    let _kh = motion_core::kt::enter(motion_core::kt::ADV_HAND);
    let ka = &a.kn;
    let (m, sa, sb) = (ka.m, ka.p.len(), b.kn.p.len());
    // Z at the boundary (q × s): X, with X¹ and δ·Ẋ where the orders are solved (the product's `Slow::lift`).
    let mut z = ka.x.clone();
    if lag {
        z.add_scaled(C64::ONE, &ka.x1);
        if delta != 0.0 && !crate::study::kafrozen() {
            z.add_scaled(C64::real(delta), &ka.xdot);
            // LIMIT-M2: ½δ²Ẍ where made.
            if !ka.xddot.data.is_empty() && !crate::study::kano2() {
                z.add_scaled(C64::real(0.5 * delta * delta), &ka.xddot);
            }
        }
    }
    // H (m × m·s): column block j the full coordinate of a's slow unit j lifted.
    let wide = m * sa;
    let mut h = Mat::zeros(m, wide);
    for (j, &pl) in ka.p.iter().enumerate() {
        h.data[(pl / m) * wide + j * m + pl % m] = C64::ONE;
        for (fi, &ql) in ka.q.iter().enumerate() {
            h.data[(ql / m) * wide + j * m + ql % m] = z.data[fi * sa + j];
        }
    }
    let (kk, _) = Mat::mul(&b.kn.w, &ka.v);
    let mut hand = Mat::zeros(sb, sa);
    if m6hand() {
        // LIMIT-M6 (research, ZLC_M6HAND): only the rows of K·H that b's slow places read (their first index, the
        // ground-like dressed states: 8 of m), the same products on those rows -- each entry the same sum.
        let mut rows: Vec<usize> = b.kn.p.iter().map(|&pl| pl / m).collect();
        rows.sort_unstable();
        rows.dedup();
        let nr = rows.len();
        let mut at = vec![usize::MAX; m];
        for (k, &r) in rows.iter().enumerate() {
            at[r] = k;
        }
        let mut ks = Mat::zeros(nr, m);
        for (k, &r) in rows.iter().enumerate() {
            ks.data[k * m..(k + 1) * m].copy_from_slice(&kk.data[r * m..(r + 1) * m]);
        }
        let (t, _) = Mat::mul(&ks, &h);
        let mut tv = Mat::zeros(nr * sa, m);
        for j in 0..sa {
            for r in 0..nr {
                tv.data[(j * nr + r) * m..(j * nr + r + 1) * m].copy_from_slice(&t.data[r * wide + j * m..r * wide + j * m + m]);
            }
        }
        let (full, _) = Mat::mul(&tv, &kk.adjoint());
        for (i, &pl) in b.kn.p.iter().enumerate() {
            let (r, c) = (at[pl / m], pl % m);
            for j in 0..sa {
                hand.data[i * sa + j] = full.data[(j * nr + r) * m + c];
            }
        }
    } else {
    let (t, _) = Mat::mul(&kk, &h);
    let mut tv = Mat::zeros(m * sa, m);
    for j in 0..sa {
        for r in 0..m {
            tv.data[(j * m + r) * m..(j * m + r + 1) * m].copy_from_slice(&t.data[r * wide + j * m..r * wide + j * m + m]);
        }
    }
    let (full, _) = Mat::mul(&tv, &kk.adjoint());
    for (i, &pl) in b.kn.p.iter().enumerate() {
        for j in 0..sa {
            hand.data[i * sa + j] = full.data[j * m * m + pl];
        }
    }
    }
    let (x1, _) = u_out.apply(x);
    let (x2, _) = hand.apply(&x1);
    let (x3, _) = u_in.apply(&x2);
    rs.vmaps.insert(a.idx, (u_out, hand));
    rs.uin.insert(b.idx, u_in);
    Ok((x3, r1 + r2))
}

/// LIMIT-M6 (research): the hand-off's products on the rows b reads (ZLC_M6HAND).
fn m6hand() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M6HAND").is_ok())
}

/// V's U_out and T onto the records of their nodes (made where V left the node; the record may stand in an earlier
/// batch or come from a resumed scan).
fn attach_maps(out: &mut Scanned, rs: &mut RdScratch) {
    if rs.vmaps.is_empty() {
        return;
    }
    let keys: Vec<usize> = rs.vmaps.keys().copied().collect();
    for a in keys {
        if let Some(pos) = out.records.iter().rposition(|(i, _)| *i == a) {
            let (u_out, hand) = rs.vmaps.remove(&a).expect("held");
            let (uo, hd) = (out.maps.put(&u_out), out.maps.put(&hand));
            let r = &mut out.records[pos].1;
            r.u_out = Some(uo);
            r.hand = Some(hd);
        }
    }
}

/// The rows (L·M·L†)_ss of a block matrix M (m × m, the block's states `st` of n) through a shown lift L (rows × n).
fn lift_rows(lift: &Mat, st: &[usize], m: usize, n: usize, blk: &[C64]) -> Vec<C64> {
    let mut lab = vec![C64::ZERO; n * n];
    for x in 0..m {
        for y in 0..m {
            lab[st[x] * n + st[y]] = blk[x * m + y];
        }
    }
    (0..lift.rows)
        .map(|sr| {
            let l = &lift.data[sr * n..(sr + 1) * n];
            let mut acc = C64::ZERO;
            for i in 0..n {
                if l[i] == C64::ZERO {
                    continue;
                }
                let mut inner = C64::ZERO;
                for j in 0..n {
                    inner = inner.mul_add(lab[i * n + j], l[j].conj());
                }
                acc = acc.mul_add(l[i], inner);
            }
            acc
        })
        .collect()
}
