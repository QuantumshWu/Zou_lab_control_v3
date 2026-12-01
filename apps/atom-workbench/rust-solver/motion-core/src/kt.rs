//! LIMIT-K round 5 research only (never committed): an exclusive clock by category, per thread, while ZLC_KT is set.
//! `let _g = kt::enter(kt::R_KERNEL);` charges the time until the guard drops to that category, a nested guard's time
//! to the nested one only (exclusive). Time outside every guard is not charged (on a pool thread: its idle and steal
//! loop). The test binary's allocator adds each call's cycles and count to the category on top of the calling
//! thread's stack (`alloc_note`), so a category's time includes its allocator time and that share is known. rdtsc,
//! calibrated against the wall clock at the report.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

pub const N: usize = 80;
/// LIMIT-K round 7 (item 7): motion-step's profiled sections, class STEP_SECTIONS + section id.
pub const STEP_SECTIONS: usize = 48;
pub const NONE: usize = 0;
pub const SELECT: usize = 1;
pub const R_OTHER: usize = 2;
pub const R_POINT: usize = 3;
pub const R_KERNEL: usize = 4;
pub const R_CELLS: usize = 5;
pub const R_ADV: usize = 6;
pub const R_READ: usize = 7;
pub const R_PSITE: usize = 8;
pub const R_ENTER: usize = 9;
/// The product's scan: base + OTHER, POINT, RATES, SITE, ADV, READ, WAIT; C a candidate's, P the reference's.
pub const C_BASE: usize = 10;
pub const P_BASE: usize = 17;
pub const OTHER: usize = 0;
pub const POINT: usize = 1;
pub const RATES: usize = 2;
pub const SITE: usize = 3;
pub const ADV: usize = 4;
pub const READ: usize = 5;
pub const WAIT: usize = 6;
pub const PRICE: usize = 24;
pub const MODEL: usize = 25;
pub const ERRORS: usize = 26;
pub const SWEEP: usize = 27;
pub const R_SEGWAIT: usize = 28;
pub const K_POINT: usize = 29;
pub const K_KERNEL: usize = 30;
pub const K_ADV: usize = 31;
pub const K_READ: usize = 32;
pub const K_SWEEP: usize = 33;
pub const K_OTHER: usize = 34;
pub const R_WALK: usize = 35;
pub const SCOUT: usize = 36;
pub const POINT_DECAY: usize = 37;
pub const R_READ_KFF: usize = 34;
pub const R_READ_REC: usize = 38;
pub const R_READ_SUF: usize = 39;
pub const R_READ_OPS: usize = 40;
pub const R_READ_CHECK: usize = 41;
pub const K_CELLS: usize = 42;
/// LIMIT-K round 7 (item 7): a step's model node, the rest of a step's attempt, the scout's pairing.
pub const STEP_NODE: usize = 44;
pub const STEP_ATTEMPT: usize = 45;
pub const SCOUT_PAIR: usize = 46;
pub const K_OTHER2: usize = 43;
/// LIMIT-M6 (measurement): the advance's parts -- a sub-step's Ω̃ made, the frozen form's Taylor steps, a sub-step's
/// decomposition made (the per-sub-step form), its step applied, the hand-off between the nodes, the frozen cell's
/// decomposition made.
pub const ADV_OMEGA: usize = 72;
pub const ADV_TAYLOR: usize = 73;
pub const ADV_SUBS: usize = 74;
pub const ADV_STEP: usize = 75;
pub const ADV_HAND: usize = 76;
pub const ADV_FROZEN: usize = 77;
/// LIMIT-M6: one Taylor segment on many columns (a map) and on one (a state).
pub const ADV_SEG_MAT: usize = 78;
pub const ADV_SEG_VEC: usize = 79;

pub static NAMES: [&str; N] = [
    "none", "select (main, rest)", "R scan rest", "R point node", "R kernel build", "R eig+cells", "R advance", "R read+record+check",
    "R product Site (landing, e_fibre)", "R enter", "C scan rest", "C point node", "C rates", "C Site::make", "C advance", "C arrive",
    "C wait (yield)", "P scan rest", "P point node", "P rates", "P Site::make", "P advance", "P arrive", "P wait (yield)", "price (sample_cost)",
    "model build", "errors", "J_lin sweep", "R segment wait", "K(cand) point node", "K(cand) kernel", "K(cand) advance", "K(cand) read",
    "K(cand) back sweep", "R read: K_f F products", "R walk loop", "scout", "point: decay+probes", "R read: record_of", "R read: sufficiency", "R read ops (per node)", "R read check (K6)", "K(cand) cells+ops", "K(cand) scan rest", "step: node (model.node)", "step: attempt (rest)", "scout: pairing", "-",
    "S step (total)", "S reference", "S node", "S hazard", "S picture: decompose + transform", "S quadrature: envelope", "S propagate: begin (routes)", "S propagate: state_at", "S quadrature: panels (states, sums, law)", "S quadrature: cut choose", "S quadrature: cut panels", "S jump: search", "S jump: photon", "S kick", "S diffusion", "S brownian", "S kf (total)", "S kf: decompose", "S kf: sector", "S kf: fold_slow", "S kf: fast_noise", "S kf: first order", "S channels", "S -",
    "adv: omega made", "adv: taylor steps", "adv: subs made (eig)", "adv: sub-step applied", "adv: hand-off", "adv: frozen made (eig)", "adv: taylor segment (map)", "adv: taylor segment (state)",
];

pub struct Block {
    t: [AtomicU64; N],
    at: [AtomicU64; N],
    an: [AtomicU64; N],
    cn: [AtomicU64; N],
}

static BLOCKS: Mutex<Vec<&'static Block>> = Mutex::new(Vec::new());
static ON: AtomicU8 = AtomicU8::new(255);
static T0: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
/// The least thread cycles between two `tcyc` calls (the sampled allocator time's own cost, taken off each sample).
pub static OVER: AtomicU64 = AtomicU64::new(0);
/// Thread cycles per rdtsc tick, measured on a busy loop at the start.
static CAL: Mutex<f64> = Mutex::new(1.0);
/// The allocator's sampling: one call in SAMPLE timed on the thread's own cycles (scaled by SAMPLE), every call counted.
pub const SAMPLE: u32 = 32;

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
    static STACK: [Cell<u8>; 32] = const { [const { Cell::new(0) }; 32] };
    static LAST: Cell<u64> = const { Cell::new(0) };
    static BLK: Cell<*const Block> = const { Cell::new(std::ptr::null()) };
}

#[inline]
pub fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[link(name = "kernel32")]
extern "system" {
    fn QueryThreadCycleTime(h: isize, c: *mut u64) -> i32;
    fn GetCurrentThread() -> isize;
}

/// This thread's own cycles (the time it ran, not the wall: threads sharing a core are not charged each other's).
#[inline]
pub fn tcyc() -> u64 {
    let mut c = 0u64;
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

#[inline]
pub fn on() -> bool {
    let m = ON.load(Ordering::Relaxed);
    if m != 255 {
        return m == 1;
    }
    let v = std::env::var("ZLC_KT").is_ok();
    ON.store(v as u8, Ordering::Relaxed);
    if v {
        let (c0, r0, i0) = (tcyc(), rdtsc(), std::time::Instant::now());
        while i0.elapsed().as_secs_f64() < 0.03 {}
        let (c1, r1) = (tcyc(), rdtsc());
        *CAL.lock().unwrap() = (c1 - c0) as f64 / (r1 - r0) as f64;
        let mut least = u64::MAX;
        for _ in 0..2000 {
            let a = tcyc();
            let b = tcyc();
            least = least.min(b - a);
        }
        OVER.store(least, Ordering::Relaxed);
        *T0.lock().unwrap() = Some((std::time::Instant::now(), rdtsc()));
    }
    v
}

fn block() -> &'static Block {
    let p = BLK.with(|b| b.get());
    if !p.is_null() {
        return unsafe { &*p };
    }
    let b: &'static Block = Box::leak(Box::new(Block { t: [const { AtomicU64::new(0) }; N], at: [const { AtomicU64::new(0) }; N], an: [const { AtomicU64::new(0) }; N], cn: [const { AtomicU64::new(0) }; N] }));
    BLOCKS.lock().unwrap().push(b);
    BLK.with(|c| c.set(b as *const Block));
    b
}

#[inline]
fn bump(a: &AtomicU64, v: u64) {
    a.store(a.load(Ordering::Relaxed) + v, Ordering::Relaxed);
}

pub struct G(bool);

impl G {
    /// A guard that charges nothing.
    pub fn off() -> G {
        G(false)
    }
}

#[inline]
pub fn enter(c: usize) -> G {
    if !on() {
        return G(false);
    }
    let b = block();
    let now = tcyc();
    let d = DEPTH.with(|d| d.get());
    if d > 0 {
        let top = STACK.with(|s| s[d - 1].get()) as usize;
        bump(&b.t[top], now.wrapping_sub(LAST.with(|l| l.get())));
    }
    if d >= 32 {
        return G(false);
    }
    bump(&b.cn[c], 1);
    STACK.with(|s| s[d].set(c as u8));
    DEPTH.with(|x| x.set(d + 1));
    LAST.with(|l| l.set(now));
    G(true)
}

impl Drop for G {
    #[inline]
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        let b = block();
        let now = tcyc();
        let d = DEPTH.with(|d| d.get());
        let top = STACK.with(|s| s[d - 1].get()) as usize;
        bump(&b.t[top], now.wrapping_sub(LAST.with(|l| l.get())));
        DEPTH.with(|x| x.set(d - 1));
        LAST.with(|l| l.set(now));
    }
}

thread_local! {
    static NTH: Cell<u32> = const { Cell::new(0) };
}

/// Whether the allocator times this call (one in SAMPLE, on a thread with a block).
#[inline]
pub fn alloc_sample() -> bool {
    let Ok(p) = BLK.try_with(|b| b.get()) else { return false };
    if p.is_null() {
        return false;
    }
    NTH.with(|n| {
        let k = n.get() + 1;
        n.set(if k == SAMPLE { 0 } else { k });
        k == SAMPLE
    })
}

/// The allocator's note: one call of `cycles` charged (as allocator time) to the category on top of this thread.
#[inline]
pub fn alloc_note(cycles: u64) {
    let Ok(p) = BLK.try_with(|b| b.get()) else { return };
    if p.is_null() {
        return;
    }
    let b = unsafe { &*p };
    let d = DEPTH.with(|d| d.get());
    let top = if d > 0 { STACK.with(|s| s[d - 1].get()) as usize } else { NONE };
    bump(&b.at[top], cycles);
    bump(&b.an[top], 1);
}

/// Seconds per tsc tick (wall clock since the first `on`).
fn sec_per_tick() -> f64 {
    let Some((t0, c0)) = *T0.lock().unwrap() else { return 0.0 };
    t0.elapsed().as_secs_f64() / (rdtsc() - c0) as f64
}

/// The sums over every thread by category (seconds, allocator seconds, allocator calls), and reset when `reset`.
pub fn sums(reset: bool) -> Vec<(usize, f64, f64, u64, u64)> {
    let k = sec_per_tick() / *CAL.lock().unwrap();
    let bl = BLOCKS.lock().unwrap();
    let mut out = Vec::new();
    for c in 0..N {
        let (mut t, mut at, mut an, mut cn) = (0u64, 0u64, 0u64, 0u64);
        for b in bl.iter() {
            t += b.t[c].load(Ordering::Relaxed);
            at += b.at[c].load(Ordering::Relaxed);
            an += b.an[c].load(Ordering::Relaxed);
            cn += b.cn[c].load(Ordering::Relaxed);
            if reset {
                b.t[c].store(0, Ordering::Relaxed);
                b.at[c].store(0, Ordering::Relaxed);
                b.an[c].store(0, Ordering::Relaxed);
                b.cn[c].store(0, Ordering::Relaxed);
            }
        }
        if t > 0 || an > 0 {
            out.push((c, t as f64 * k, at as f64 * k, an, cn));
        }
    }
    out
}

/// The report: one line per category.
pub fn report(tag: &str) -> String {
    if !on() {
        return String::new();
    }
    let s = sums(false);
    let tot: f64 = s.iter().map(|x| x.1).sum();
    let mut r = format!("KT {tag}: charged {tot:.3} s over {} threads; tcyc per tsc {:.4}, tcyc pair {} cycles\n", BLOCKS.lock().unwrap().len(), *CAL.lock().unwrap(), OVER.load(Ordering::Relaxed));
    for (c, t, at, an, cn) in s {
        r += &format!("KT {tag} {:2} {:<34} s {:>9.3}  entries {:>9}  alloc s {:>8.3}  alloc+free calls {:>11}\n", c, NAMES[c], t, cn, at, an);
    }
    r
}
