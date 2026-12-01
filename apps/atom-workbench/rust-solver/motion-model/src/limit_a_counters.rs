//! LIMIT STUDY A (research only, never committed): counters switched on by `enable()`: the nodes by kind, lift and
//! probes (count, time); the table pieces each node reads (per thread and per millisecond); the fixed-point maps; the
//! fast part's sector sizes.
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

pub static ENABLED: AtomicBool = AtomicBool::new(false);
/// LIMIT STUDY F: table nodes take each piece's terms J and deviation from its first node (no D8, most, kinds, D11).
pub static LEAN_NODE: AtomicBool = AtomicBool::new(false);
/// LIMIT STUDY F: on the lean path, D7 and D10 from single-precision contiguous tables of the kept elements.
pub static LEAN_F32: AtomicBool = AtomicBool::new(false);
/// LIMIT STUDY F: the lean path's D7 by the AVX kernel on an f64 copy of the kept elements (else the f32 loop).
pub static F64_KERNEL: AtomicBool = AtomicBool::new(true);
/// LIMIT STUDY F: the table node's stages (ns, summed; `tables::read::stage`'s numbers) when on.
pub static NODE_STAGES_ON: AtomicBool = AtomicBool::new(false);
/// LIMIT STUDY F: the lean path takes every term held (no truncation against the node as made now).
pub static LEAN_JMAX: AtomicBool = AtomicBool::new(false);
/// LIMIT STUDY F: the lean path takes each kind's own J (generator, jump) by the tail share.
pub static LEAN_JK: AtomicBool = AtomicBool::new(false);
/// LIMIT STUDY F: the jump kind at J = 1, and the Chebyshev degrees cut to LEAN_M (0: all).
pub static LEAN_JUMP1: AtomicBool = AtomicBool::new(false);
pub static LEAN_M: AtomicU64 = AtomicU64::new(0);
/// LIMIT STUDY F: the lean tables' bytes read (f32) and the lean nodes made; the pieces' J log.
pub static LEAN_BYTES: AtomicU64 = AtomicU64::new(0);
pub static LEAN_CALLS: AtomicU64 = AtomicU64::new(0);
/// LIMIT STUDY F: table nodes off the lean path: [lifted, the piece's first, other].
pub static LEAN_MISS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub static LEAN_LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
pub static NODE_STAGES: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// LIMIT F: the counted work (Work units) per stage, beside NODE_STAGES.
pub static NODE_WORK: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// LIMIT F round 24: the node write-out's rewritten paths, a bit each: 1 decay (two accumulators, FMA, unchecked), 2
/// direct (one pass, FMA pairs, straight to the node), 4 the direct and decay shapes printed once.
pub static NODE_FAST: AtomicU64 = AtomicU64::new(0);
/// LIMIT F round 24: finish_decay's parts (ns, summed when NODE_STAGES_ON): before the products, the products, after.
pub static DECAY_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// LIMIT F round 25: the lean D9's parts (ns, when NODE_STAGES_ON): [setup (lookup, terms), kernel, write-out].
pub static LEAN_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// LIMIT F round 25: the lean kernel's bench beside the real one (`LEAN_BENCH`): ns summed over the repeats of
/// [the kernel, a plain read of the same bytes, the kernel on term 0's bytes only (L1), the f32-arithmetic kernel],
/// the repeats, the f32 kernel's largest difference (relative to each sum row's largest, f64 bits), the bytes and the
/// vector FMAs of one pass.
pub static LEAN_BENCH: AtomicBool = AtomicBool::new(false);
pub static LEAN_BENCH_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub static LEAN_BENCH_REPS: AtomicU64 = AtomicU64::new(0);
pub static LEAN_BENCH_ERR: AtomicU64 = AtomicU64::new(0);
pub static LEAN_BENCH_BYTES: AtomicU64 = AtomicU64::new(0);
pub static LEAN_BENCH_FMA: AtomicU64 = AtomicU64::new(0);
/// LIMIT F round 25: the lean kernel computes in f32 (eight lanes) instead of widening each number to f64.
pub static LEAN_K8: AtomicBool = AtomicBool::new(false);
/// LIMIT F round 25: the lean kernel's interpolation in f32 (eight lanes), the five products in f64.
pub static LEAN_I8: AtomicBool = AtomicBool::new(false);
/// LIMIT F round 25: split_into_flat's parts (ns, when NODE_STAGES_ON): [S and ∇S, products, between, jump copy,
/// dressing].
pub static SPLIT_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// LIMIT F round 25: D6 by one flat program (outputs cheaper flat merged per place, the rest factored).
pub static DIRECT_FLAT: AtomicBool = AtomicBool::new(false);
pub fn enable(on: bool) {
    ENABLED.store(on, Relaxed);
}
pub fn on() -> bool {
    ENABLED.load(Relaxed)
}
/// [table 0 | point 1][lift][probes]: count and ns.
pub static NODES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub static NODE_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Table nodes by their terms J (index J, 0..7).
pub static TERMS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub static TERMS_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub static MAP_CALLS: AtomicU64 = AtomicU64::new(0);
pub static FIXED_RUNS: AtomicU64 = AtomicU64::new(0);
pub static SECTOR: Mutex<Option<(usize, usize, usize, usize)>> = Mutex::new(None);
pub static SECTORS: AtomicU64 = AtomicU64::new(0);

struct Pieces {
    threads: HashMap<std::thread::ThreadId, (HashSet<u32>, u64, u64, u32)>,
    buckets: HashMap<u64, HashSet<u32>>,
    per_piece: HashMap<u32, u64>,
}
static PIECES: Mutex<Option<Pieces>> = Mutex::new(None);
static START: OnceLock<std::time::Instant> = OnceLock::new();

pub fn node(kind: usize, lift: bool, probes: bool, ns: u64) {
    let i = kind * 4 + (lift as usize) * 2 + probes as usize;
    NODES[i].fetch_add(1, Relaxed);
    NODE_NS[i].fetch_add(ns, Relaxed);
}

pub fn piece(p: usize) {
    let t = START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 / 1000;
    let mut g = PIECES.lock().unwrap();
    let s = g.get_or_insert_with(|| Pieces { threads: HashMap::new(), buckets: HashMap::new(), per_piece: HashMap::new() });
    let e = s.threads.entry(std::thread::current().id()).or_insert_with(|| (HashSet::new(), 0, 0, u32::MAX));
    e.0.insert(p as u32);
    e.1 += 1;
    if e.3 != u32::MAX && e.3 != p as u32 {
        e.2 += 1;
    }
    e.3 = p as u32;
    s.buckets.entry(t).or_default().insert(p as u32);
    *s.per_piece.entry(p as u32).or_default() += 1;
}

pub fn sector(d: usize, s: usize, q: usize, r: usize) {
    *SECTOR.lock().unwrap() = Some((d, s, q, r));
    SECTORS.fetch_add(1, Relaxed);
}

pub fn reset() {
    for i in 0..8 {
        NODES[i].store(0, Relaxed);
        NODE_NS[i].store(0, Relaxed);
    }
    MAP_CALLS.store(0, Relaxed);
    for t in TERMS.iter() {
        t.store(0, Relaxed);
    }
    for t in TERMS_NS.iter() {
        t.store(0, Relaxed);
    }
    FIXED_RUNS.store(0, Relaxed);
    SECTORS.store(0, Relaxed);
    *PIECES.lock().unwrap() = None;
}

pub fn report() -> String {
    let mut out = String::new();
    for i in 0..8 {
        let n = NODES[i].load(Relaxed);
        if n > 0 {
            out += &format!("LIMAC node {} lift {} probes {}: {} nodes, {:.2} µs a node\n", if i / 4 == 0 { "table" } else { "point" }, (i / 2) % 2, i % 2, n, NODE_NS[i].load(Relaxed) as f64 / n as f64 * 1e-3);
        }
    }
    let terms: Vec<u64> = TERMS.iter().map(|t| t.load(Relaxed)).collect();
    if terms.iter().any(|&t| t > 0) {
        let ns: Vec<String> = TERMS.iter().zip(TERMS_NS.iter()).map(|(c, t)| { let c = c.load(Relaxed); if c > 0 { format!("{:.1}", t.load(Relaxed) as f64 / c as f64 * 1e-3) } else { "-".into() } }).collect();
        out += &format!("LIMAC table nodes by terms J (0..7): {terms:?}, node_into µs a node by J {ns:?} (counting on: includes the piece lock)
");
    }
    let sectors = SECTORS.load(Relaxed);
    if sectors > 0 {
        out += &format!("LIMAC sector (d, s, q, r) {:?}; {} sectors; fixed-point runs {}, map calls {} ({:.2} a run, {:.2} a sector)\n", SECTOR.lock().unwrap(), sectors, FIXED_RUNS.load(Relaxed), MAP_CALLS.load(Relaxed), MAP_CALLS.load(Relaxed) as f64 / FIXED_RUNS.load(Relaxed).max(1) as f64, MAP_CALLS.load(Relaxed) as f64 / sectors as f64);
    }
    if let Some(s) = PIECES.lock().unwrap().as_ref() {
        let nodes: u64 = s.threads.values().map(|t| t.1).sum();
        let switches: u64 = s.threads.values().map(|t| t.2).sum();
        let mut sizes: Vec<usize> = s.threads.values().map(|t| t.0.len()).collect();
        sizes.sort();
        let mut per: Vec<u64> = s.per_piece.values().copied().collect();
        per.sort_by(|a, b| b.cmp(a));
        let covering = |share: f64| {
            let mut acc = 0u64;
            per.iter().take_while(|&&c| {
                let before = acc;
                acc += c;
                (before as f64) < share * nodes as f64
            }).count()
        };
        let mut b: Vec<usize> = s.buckets.values().map(|v| v.len()).collect();
        b.sort();
        let mean = b.iter().sum::<usize>() as f64 / b.len().max(1) as f64;
        out += &format!("LIMAC pieces: {} table nodes on {} threads, {} pieces touched; switches a node {:.4}; pieces a thread {:?}; pieces covering 50/90/99 % of nodes {}/{}/{}; distinct pieces in a 1 ms bucket: mean {:.1}, median {}, max {} ({} buckets)\n",
            nodes, s.threads.len(), s.per_piece.len(), switches as f64 / nodes.max(1) as f64, sizes, covering(0.5), covering(0.9), covering(0.99), mean, b.get(b.len() / 2).copied().unwrap_or(0), b.last().copied().unwrap_or(0), b.len());
    }
    out
}
pub static LEAN_SORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT F round 27: the jump segments' kernel adds straight into one node-wide sum array by place (`JDIRECT`): no
/// per-segment write-out; one finishing pass weighs and lays every jump element once.
pub static JDIRECT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT F round 27: the jump segments' sum rows kept in segment order as the node's jump store, weighed by one
/// contiguous pass (`JSOA`; the old write-out still runs, timed apart, so the readers see the old store), and checked.
pub static JSOA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static JSOA_CHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// (largest relative difference, elements on shared places, elements, jump elements)
pub static JSOA_DIFF: std::sync::Mutex<(f64, u64, u64, u64)> = std::sync::Mutex::new((0.0, 0, 0, 0));

/// LIMIT_S: the prototype's node switches act only inside its step's own node (`SCOPE` set around it on this
/// thread): every other node of the process (the existing step's, the selection's, the scout's probes) as before.
thread_local! {
    pub static SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[inline]
pub fn scoped() -> bool {
    SCOPE.with(|c| c.get())
}
#[inline]
pub fn lean_node() -> bool {
    LEAN_NODE.load(std::sync::atomic::Ordering::Relaxed) && scoped() && !NO_LEAN.with(|c| c.get())
}

/// LIMIT_S part 2 (`LIMF_LEANP`, default on with the lean node `LIMF_LEAN`): the lean node by piece. Its terms per kind are the tables'
/// (`Tables::lean_j`, read once at the purchase on its points: no node, thread or order chooses them); every lean
/// node books its own deviation (its kinds' tails at their terms over its own largest values, the interpolation bound,
/// the rest as the full node, the Chebyshev degrees cut and the single-precision table); a node whose own tails are
/// beyond the share is read again in full (`LEAN_AGAIN`), as the full node takes a term more there.
pub static LEAN_PIECE: AtomicBool = AtomicBool::new(false);
thread_local! {
    /// LIMIT_S part 2 (this thread's): lean nodes laid, of them with terms laid on top (their own tails asked them),
    /// and read again in full (beyond the share with every lean term).
    pub static LEAN_LAID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub static LEAN_MORE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub static LEAN_AGAIN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
/// LIMIT_S part 2: the last purchase's lean terms [generator, jump] (the tests' print).
pub static LEAN_J_READ: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
thread_local! {
    /// LIMIT_S part 2: the full node for this read (a lean node's read again).
    pub static NO_LEAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// LIMIT_S part 2: the lean node's terms for this read (a lean node laid again at the terms its own tails ask).
    pub static LEAN_J_AT: std::cell::Cell<Option<[usize; 2]>> = const { std::cell::Cell::new(None) };
    /// LIMIT_S part 2: the purchase asks the full node for its kinds' own terms (`Made::kind_terms`).
    pub static KIND_TERMS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// LIMIT_S part 2: the purchase reads the kinds' terms for the lean node by piece (`ZLC_MSTEP=1` with `LIMF_LEAN` and
/// `LIMF_LEANP` on; read from the environment, as the step's switches are set only at its first step).
pub fn lean_piece_wanted() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        let f = |k: &str, d: f64| -> f64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) };
        std::env::var("ZLC_MSTEP").as_deref() == Ok("1") && f("LIMF_LEAN", 0.0) > 0.0 && f("LIMF_LEANP", 1.0) > 0.0
    }) || LEAN_PIECE.load(std::sync::atomic::Ordering::Relaxed)
}
#[inline]
pub fn node_fast() -> u64 {
    if scoped() { NODE_FAST.load(std::sync::atomic::Ordering::Relaxed) } else { 0 }
}
#[inline]
pub fn direct_flat() -> bool {
    DIRECT_FLAT.load(std::sync::atomic::Ordering::Relaxed) && scoped()
}
