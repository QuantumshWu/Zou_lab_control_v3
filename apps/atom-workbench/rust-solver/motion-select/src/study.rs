//! LIMIT-B research only (never committed): per-part counted work and thread time, tallied while ZLC_TALLY is set.

use std::sync::Mutex;
use std::sync::OnceLock;

static TALLY: Mutex<Vec<(&'static str, f64, f64, u64)>> = Mutex::new(Vec::new());
static TALLY_REF: Mutex<Vec<(&'static str, f64, f64, u64)>> = Mutex::new(Vec::new());
thread_local! { static BIG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub(crate) fn set_big(b: bool) { BIG.with(|x| x.set(b)); }

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_TALLY").is_ok())
}

pub(crate) fn diag() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_DIAG").is_ok())
}

pub(crate) fn add(label: &'static str, work: f64, secs: f64) {
    if !on() {
        return;
    }
    let mut t = if BIG.with(|x| x.get()) { TALLY_REF.lock().unwrap() } else { TALLY.lock().unwrap() };
    if let Some(e) = t.iter_mut().find(|e| e.0 == label) {
        e.1 += work;
        e.2 += secs;
        e.3 += 1;
    } else {
        t.push((label, work, secs, 1));
    }
}

/// A timer: `let g = study::T::new(); ...; g.add("x", work)`.
pub(crate) struct T(std::time::Instant);
impl T {
    pub(crate) fn new() -> T {
        T(std::time::Instant::now())
    }
    pub(crate) fn add(&self, label: &'static str, work: f64) {
        add(label, work, self.0.elapsed().as_secs_f64());
    }
}

pub(crate) fn dump(tag: &str, nodes: usize) {
    if !on() {
        return;
    }
    eprintln!("{}", motion_model::riccati::limit_pieces());
    dump_one(&format!("{tag} reference"), nodes, &TALLY_REF);
    dump_one(&format!("{tag} candidate"), nodes, &TALLY);
    let names = ["N1-N2", "sandwich S^, G^_i", "Lambda = L V", "block tail", "N6 kernel", "N7 write + decay", "eig", "Delta G and set-up", "D and y", "S^y, G^_i y", "sum over members", "leg cgemm", "x build", "W [x, dx] cgemm", "sum_m |y_m|", "|Lambda| |y| (x_W)", "N8", "F copy", "per-z set-up", "s table read", "directs, -theta, sizes", "M = V [Y|dY]", "|V| sum|M| (x_W)", "-"];
    for (k, (t, w, c)) in motion_model::point_stages_take().iter().enumerate() {
        if *c > 0 {
            eprintln!("POINTSTAGE {tag} {k:2} {:<24} calls {c:>8} ms {:>9.2} work {:.4e}", names[k], 1e3 * t, w);
        }
    }
}

fn dump_one(tag: &str, nodes: usize, m: &Mutex<Vec<(&'static str, f64, f64, u64)>>) {
    let mut t = m.lock().unwrap();
    let n = nodes.max(1) as f64;
    let (tw, ts): (f64, f64) = t.iter().filter(|e| !e.0.starts_with('=')).fold((0.0, 0.0), |a, e| (a.0 + e.1, a.1 + e.2));
    eprintln!("TALLY {tag}: {nodes} nodes; sum of parts {:.4e} work/node {:.3} ms/node", tw / n, 1e3 * ts / n);
    for e in t.iter() {
        eprintln!("TALLY {tag} {:<28} calls/node {:>8.3}  work/node {:>11.4e}  ms/node {:>8.4}  ns/work {:>7.4}", e.0, e.3 as f64 / n, e.1 / n, 1e3 * e.2 / n, if e.1 > 0.0 { 1e9 * e.2 / e.1 } else { 0.0 });
    }
    t.clear();
}

/// A hook the test binary sets (its allocator's counters), printed with each walk.
pub static HOOK: OnceLock<fn() -> String> = OnceLock::new();

#[repr(C)]
#[derive(Default)]
struct Pmc { cb: u32, faults: u32, peak_ws: usize, ws: usize, a: usize, b: usize, c: usize, d: usize, pagefile: usize, peak_pagefile: usize }
#[link(name = "kernel32")]
extern "system" {
    fn K32GetProcessMemoryInfo(h: *mut std::ffi::c_void, p: *mut Pmc, cb: u32) -> i32;
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn GetProcessTimes(h: *mut std::ffi::c_void, a: *mut u64, b: *mut u64, k: *mut u64, u: *mut u64) -> i32;
}

/// (page faults, kernel s, user s, working set MB, wall instant)
fn snap() -> (u64, f64, f64, f64) {
    let mut m = Pmc { cb: std::mem::size_of::<Pmc>() as u32, ..Default::default() };
    let (mut a, mut b, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut m, m.cb);
        GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut k, &mut u);
    }
    (m.faults as u64, k as f64 * 1e-7, u as f64 * 1e-7, m.ws as f64 / 1048576.0)
}

static BEGIN: Mutex<Option<((u64, f64, f64, f64), std::time::Instant)>> = Mutex::new(None);

pub(crate) fn begin() {
    if !on() && !diag() {
        return;
    }
    if let Some(h) = HOOK.get() {
        let _ = h();
    }
    TALLY.lock().unwrap().clear();
    TALLY_REF.lock().unwrap().clear();
    *BEGIN.lock().unwrap() = Some((snap(), std::time::Instant::now()));
}

pub(crate) fn end(tag: &str) {
    if !on() && !diag() {
        return;
    }
    let Some((s0, t0)) = BEGIN.lock().unwrap().take() else { return };
    let s1 = snap();
    let wall = t0.elapsed().as_secs_f64();
    eprintln!("PROC {tag}: wall {wall:.2} s; page faults {}; kernel {:.2} s user {:.2} s (CPU/wall {:.2}); working set {:.0} -> {:.0} MB; threads {}", s1.0 - s0.0, s1.1 - s0.1, s1.2 - s0.2, (s1.1 - s0.1 + s1.2 - s0.2) / wall, s0.3, s1.3, rayon::current_num_threads());
    if let Some(h) = HOOK.get() {
        eprintln!("PROC {tag}: {}", h());
    }
}

/// LIMIT-M5 (ZLC_M5FLOW): the selection's flow as the one structure LIMIT_M5_select_flow.md §1 derives from U1-U3 -- the
/// decisions' switches of M3/M4 on as parts of it (the run's end from the reference, `M3LATE`; a pending look's paths
/// to decide it, `M3DECIDE`, on the saving's supposition, `M4NEAR`; the solve
/// errors booked where they enter, `M4SOLVEERR`; the order a way out, `M3ORDER`, `M4PORDER`; the probe on the
/// verdict's windows, `M4PROBEWIN`; Y7's `nodegap`), and its own: the probe reads the verdict's reading (every start
/// path, their mean), the three ways out priced on the work walked at the spacing, the halvings a deciding node error
/// needs taken at once where it is asymptotic. Off: bit for bit as before. `M4NEED` (W in the product's terms) stays its
/// own switch: with c unknown it makes a complete candidate's W infinite (LIMIT_M5 §3.1), a decision for the user.
pub(crate) fn m5flow() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M5FLOW", &C)
}
/// LIMIT-Y7 research (brought by LIMIT-M5): ZLC_Y7 options, comma-separated -- here `nodegap` alone: P grows only where a
/// larger cut separates the unseparated node, else that node alone takes the whole sector (`Site::make`, `settle`).
pub(crate) fn y7(o: &str) -> bool {
    static S: OnceLock<String> = OnceLock::new();
    let s = S.get_or_init(|| std::env::var("ZLC_Y7").unwrap_or_default());
    s.split(',').any(|x| x == o) || (o == "nodegap" && m5flow())
}

fn flag(name: &str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| std::env::var(name).is_ok())
}
/// The reference advanced on its whole sector directly (no fold): diag(mu) + B C by ETDRK4, frozen at each node.
pub(crate) fn direct() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_DIRECT_REF", &C)
}
/// X1, X1-dot, Z2 not solved (zero): the non-adiabatic chain off.
/// LIMIT-K: the variants' cells frozen at their node with the orders' generators (Λ̃₁ = Λ̃₂ = 0) and the lifts at the
/// node's (no δẊ, ½δ²Ẍ): the prototype's walk with X¹ in the product's scan.
pub(crate) fn kafrozen() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_KAFROZEN", &C) || FORCE_KAF.load(std::sync::atomic::Ordering::Relaxed)
}
/// LIMIT-K round 5 (item 6, ZLC_XSAME): X¹'s two-level estimate in one format -- the probe's walk with the orders
/// solved taken on the frozen cells (no δẊ, no Λ̃₁, Λ̃₂), so that it differs from the frozen walk by X¹ alone.
pub(crate) static FORCE_KAF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) fn xsame() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_XSAME", &C)
}
/// LIMIT-K: Λ̃₂ = 0 in the cells and no ½δ²Ẍ in the lifts (the prototype's walk with X¹, Ẋ and Λ̃₁).
pub(crate) fn kano2() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_KANO2", &C) && !ORD2_UP.load(std::sync::atomic::Ordering::Relaxed)
}
/// LIMIT-M3 (decision 2, ZLC_M3ORDER): the cell's order as a way out beside halving -- where a node error decides a
/// verdict on a first-order cell with the orders solved, the round again at the same h with the second order
/// (`ORD2_UP`) where its work (the round's walk plus the second order's would-be count) is less than halving's and less
/// than the most it saves (U3); default first order.
/// LIMIT-M3 (A, ZLC_M3DECIDE): the doubling's path estimate to decide a pending look either way (`paths_for_family`).
/// LIMIT-M4 (ZLC_M4NEAR): a pending look's doubling estimated on the supposition the saving is priced on -- the look at
/// its near end (`Read::least` at the W's quantile, the W low the saving takes): the paths that bring it within there.
pub(crate) fn m4near() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M4NEAR", &C) || m5flow()
}
/// LIMIT-M4 (ZLC_M4PROBEWIN): the probe reads the verdict's windows on its span (the start segment's grid) and books a
/// window its 2h variant holds no read of as the verdict does (whole, `Y4=edge`), not one window over the span.
pub(crate) fn m4probewin() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M4PROBEWIN", &C) || m5flow()
}
/// LIMIT-M4 (item 2, ZLC_M4PORDER): the probe sets the cell's order with the spacing -- where a level would halve on
/// a first-order cell, the second order at the same h where it costs less than halving and passes (`probe_spacing`).
pub(crate) fn m4porder() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M4PORDER", &C) || m5flow()
}
/// LIMIT-M4 (item 3, ZLC_M4NEED): the selection's W with the product's N -- the A it books with its e_path, the
/// quantile the product's interval reads (`work_of`, `need::Spreads::need_product`).
pub(crate) fn m4need() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M4NEED", &C)
}
/// LIMIT-M4 (item 4, ZLC_M4SOLVEERR): the product's site books a 𝒮 solve's error only where its solution enters the
/// reading (`paths::site::slow`).
pub(crate) fn m4solveerr() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M4SOLVEERR", &C) || m5flow()
}
pub(crate) fn m3decide() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M3DECIDE", &C) || m5flow()
}
pub(crate) fn m3order() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M3ORDER", &C) || m5flow()
}
/// LIMIT-M3 (decision 2): the selection took the second order (ZLC_M3ORDER): the prototype's cells to the second
/// order (`selk::scanp::ord2`), the product's with Λ̃₂ and ½δ²Ẍ (no KANO2).
pub(crate) static ORD2_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT-M2 (check only): V's second-order part Z² off (V's cell on Λ_lag, its lift without Z²): the product's V is
/// its A, as the prototype's -- so that the prototype with ZLC_M2ORD2 is checked against the product to rounding.
pub(crate) fn m2noz2() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M2NOZ2", &C)
}
/// LIMIT-M2 (item 6, ZLC_M2TOG): candidates walked together take their kept walks from the stash (a round again on a
/// longer L extends them), as one walked alone does: the readings no longer depend on how many walk together (the
/// pool's threads over the paths).
pub(crate) fn m2tog() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M2TOG", &C)
}
/// LIMIT-M2 (item 5, ZLC_M2KEEP): the nominees' models and their price draws kept from round to round of a selection.
pub(crate) fn m2keep() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_M2KEEP", &C)
}
pub(crate) fn nox1() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_NOX1", &C)
}
/// No Taylor-work check for the whole sector.
pub(crate) fn notaylor() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_NOTAYLOR", &C)
}
/// No J_lin (no record maps, no backward products): H = 2 D_loc only, as V3.
pub(crate) fn nojlin() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_NOJLIN", &C) || direct()
}
/// No landings.
pub(crate) fn noland() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_NOLAND", &C) || direct()
}

/// LIMIT-G: the slow block from the fold alone, no adiabatic orders (X-dot, X-ddot, X1, Z2 nought), Lambda frozen at the node.
pub(crate) fn noorders() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    (flag("ZLC_NOORDERS", &C) && !FORCE_ORDERS.load(std::sync::atomic::Ordering::Relaxed)) || FORCE_FROZEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// LIMIT-G round 5: the probe's first walk with the orders solved even on a frozen run (X¹'s two-level estimate).
pub(crate) static FORCE_ORDERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT-G round 5: the probe's second walk with no order solved (X¹'s two-level estimate on the rate and the force).
pub(crate) static FORCE_FROZEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT-G round 5: X¹'s two-level estimate on the rate and the force at the probe's taken level (relative).
pub(crate) static PROBE_XAD: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);

/// LIMIT-G: the direct reference with its generator linear between adjacent nodes (the change in the remainder, V3's way).
pub(crate) fn interp() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_DIRECT_INTERP", &C)
}

/// LIMIT-G: on the slow block, the stretch a -> b by fourth-order Magnus on the two nodes' Lambda (b's brought to a's
/// coordinates by the hand-overs), no adiabatic orders.
pub(crate) fn slow_interp() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    flag("ZLC_SLOW_INTERP", &C)
}

/// LIMIT-G round 4: the frozen node's variants A, N and V_F (identical to V where no order is solved) copied from V's
/// states, their cells made once.
pub(crate) fn lean() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    flag("ZLC_LEAN", &C) && noorders()
}

/// LIMIT-G round 4: the probe's taken level's relative node-and-step error of the rate and the force (e_nodes[1] +
/// e_steps[1]), which ZLC_TNODES books into the temperature's looks.
pub(crate) static PROBE_MOTION: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);

/// LIMIT-G round 7: the judged candidate's state count, for the sample dumps' names (`ZLC_TSAMP`).
pub static TAG: std::sync::Mutex<usize> = std::sync::Mutex::new(0);

/// LIMIT-G round 8 research: the process's CPU seconds so far (Windows: asked of PowerShell, ~1 s), printed where a
/// research run exits before the measurement's summary.
pub(crate) fn print_cpu(at: &str) {
    let pid = std::process::id();
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &format!("$p = Get-Process -Id {pid}; \"$($p.TotalProcessorTime.TotalSeconds) s KPEAK $([math]::Round($p.PeakWorkingSet64 / 1MB)) MB\"")])
        .output();
    if let Ok(o) = out {
        eprintln!("CPUAT {at}: {}", String::from_utf8_lossy(&o.stdout).trim());
    }
}

/// LIMIT-G round 8 research: the process's private bytes and working set now (PowerShell, ~1 s).
pub(crate) fn print_mem(at: &str) {
    let pid = std::process::id();
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &format!("$p = Get-Process -Id {pid}; '{{0:N2}} GB private, {{1:N2}} GB working set, {{2:N2}} GB peak' -f ($p.PrivateMemorySize64/1GB), ($p.WorkingSet64/1GB), ($p.PeakWorkingSet64/1GB)")])
        .output();
    if let Ok(o) = out {
        eprintln!("MEMAT {at}: {}", String::from_utf8_lossy(&o.stdout).trim());
    }
}

/// LIMIT-G round 9: an element-wise check of a rewrite against the code it replaces -- the largest |difference| and
/// the largest |element| over every call, printed at every 2^k-th call (research only).
pub(crate) fn check(label: &'static str, diff: f64, max: f64) {
    use std::sync::Mutex;
    static CHECKS: Mutex<Vec<(&'static str, f64, f64, u64)>> = Mutex::new(Vec::new());
    let mut c = CHECKS.lock().unwrap();
    let e = match c.iter_mut().position(|x| x.0 == label) {
        Some(i) => &mut c[i],
        None => {
            c.push((label, 0.0, 0.0, 0));
            c.last_mut().unwrap()
        }
    };
    e.1 = e.1.max(diff);
    e.2 = e.2.max(max);
    e.3 += 1;
    if e.3.is_power_of_two() && e.3 >= 64 {
        eprintln!("CHECK {label}: {} calls, max |diff| {:.3e}, max |element| {:.3e}", e.3, e.1, e.2);
    }
}

/// LIMIT-G round 9 (ZLC_FASTK): per model's P its frame wave vectors K_s (`Model::state_waves`), for K_f's Doppler.
pub(crate) static WAVES: std::sync::Mutex<Vec<(Vec<usize>, Vec<motion_core::Vec3>)>> = std::sync::Mutex::new(Vec::new());
pub(crate) fn register_waves(model: &motion_model::Model) {
    let mut w = WAVES.lock().unwrap();
    if !w.iter().any(|(p, _)| *p == model.retained().states) {
        w.push((model.retained().states.clone(), model.state_waves().to_vec()));
    }
}
pub(crate) fn waves_of(p: &[usize]) -> Option<Vec<motion_core::Vec3>> {
    WAVES.lock().unwrap().iter().find(|(q, _)| q.as_slice() == p).map(|x| x.1.clone())
}

/// LIMIT-Y research: one line "YT <at>: wall <s since the first call> cpu <process CPU s>", while ZLC_YT is set.
pub(crate) fn yt(at: &str) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("ZLC_YT").is_ok()) {
        return;
    }
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let t0 = *T0.get_or_init(std::time::Instant::now);
    eprintln!("YT {at}: wall {:.3} cpu {:.3}", t0.elapsed().as_secs_f64(), process_cpu());
}

/// LIMIT-Y research: the process's kernel + user seconds (GetProcessTimes).
pub(crate) fn process_cpu() -> f64 {
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Ft {
        lo: u32,
        hi: u32,
    }
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(h: isize, c: *mut Ft, e: *mut Ft, k: *mut Ft, u: *mut Ft) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (Ft::default(), Ft::default(), Ft::default(), Ft::default());
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    if ok == 0 {
        return f64::NAN;
    }
    let f = |x: Ft| (((x.hi as u64) << 32) | x.lo as u64) as f64 * 1e-7;
    f(k) + f(u)
}

/// LIMIT-Y2 research (ZLC_YSIZE): a Site's bytes by part, summed per (when, reference) and printed at every
/// 2^k-th Site from 256 on.
pub(crate) fn size_report(when: &'static str, reference: bool, site: &crate::paths::site::Site) {
    static SUMS: Mutex<Vec<(&'static str, bool, u64, Vec<(&'static str, f64)>)>> = Mutex::new(Vec::new());
    let parts = site.study_bytes();
    let mut s = SUMS.lock().unwrap();
    let e = match s.iter_mut().position(|x| x.0 == when && x.1 == reference) {
        Some(i) => &mut s[i],
        None => {
            s.push((when, reference, 0, Vec::new()));
            s.last_mut().unwrap()
        }
    };
    e.2 += 1;
    for (name, b) in parts {
        match e.3.iter_mut().find(|x| x.0 == name) {
            Some(x) => x.1 += b as f64,
            None => e.3.push((name, b as f64)),
        }
    }
    if e.2.is_power_of_two() && e.2 >= 256 {
        let n = e.2 as f64;
        let total: f64 = e.3.iter().map(|x| x.1).sum::<f64>() / n;
        let parts: Vec<String> = e.3.iter().map(|x| format!("{} {:.0}", x.0, x.1 / n / 1024.0)).collect();
        eprintln!("YSIZE {when} {} ({} Sites): {:.0} KiB a Site: {}", if reference { "reference" } else { "candidate" }, e.2, total / 1024.0, parts.join(", "));
    }
}

/// LIMIT-Y2 research (ZLC_YUSABLE): e_ad's booked value against the share, one rule in the cut's usability and the
/// account (`slow_set::usable`, `paths::combine`).
pub(crate) fn yusable() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_YUSABLE").is_ok())
}

/// LIMIT-Y4 research (ZLC_Y4): the unified selection rules, by option (a comma list; `all` every one).
/// LIMIT-Y5 research: ZLC_Y5 options (comma-separated; "all" = the adopted set).
pub(crate) fn y5(o: &str) -> bool {
    static S: OnceLock<String> = OnceLock::new();
    let s = S.get_or_init(|| std::env::var("ZLC_Y5").unwrap_or_default());
    s.split(',').any(|x| x == o || (x == "all" && Y5_ALL.contains(&o)))
}
/// LIMIT-Y6 research: ZLC_Y6 options (comma-separated): `loss` the loss look by the walks' occupation and the exact
/// difference (`convert::flux`), `nocoarse` no "too coarse" halving (a research shortcut for scenes too dear to halve).
pub(crate) fn y6(o: &str) -> bool {
    static S: OnceLock<String> = OnceLock::new();
    let s = S.get_or_init(|| std::env::var("ZLC_Y6").unwrap_or_default());
    s.split(',').any(|x| x == o)
}
/// The options ZLC_Y5=all turns on.
pub(crate) const Y5_ALL: &[&str] = &[];

/// LIMIT-Y5 research: this thread's kernel + user CPU seconds (GetThreadTimes).
pub(crate) fn thread_cpu() -> f64 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadTimes(h: isize, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    unsafe {
        GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u);
    }
    (k + u) as f64 * 1e-7
}

pub(crate) fn y4(o: &str) -> bool {
    static S: OnceLock<String> = OnceLock::new();
    let s = S.get_or_init(|| std::env::var("ZLC_Y4").unwrap_or_default());
    s.split(',').any(|x| x == o || (x == "all" && o != "order" && o != "xad"))
}

/// LIMIT-Y4 research (ZLC_Y4=order): a node error from the reads a, b, c at h, 2h, 4h, and whether it is asymptotic.
/// Off: the registered `order_check` with |a - b|/3 (ratio in [0, 8]) or |a - b| whole. On: the tail by the measured
/// ratio r = (c - b)/(b - a) -- |a - b|/(min(r, 4) - 1) where 1 < r <= 8 (r = 4 the scheme's order, /3; a ratio below
/// four, a lower order seen, books more), else |a - b| whole and not asymptotic (no contraction seen: r <= 1 or a sign
/// change).
pub(crate) fn node_error(a: f64, b: f64, c: f64) -> (f64, bool) {
    if !y4("order") {
        return match motion_stats::order_check(a, b, c) {
            motion_stats::Order::Asymptotic => (motion_stats::richardson(a - b, 2.0, 2.0).abs(), true),
            motion_stats::Order::NotAsymptotic => ((a - b).abs(), false),
        };
    }
    let (fine, coarse) = (b - a, c - b);
    if fine == 0.0 {
        return (0.0, coarse == 0.0);
    }
    let r = coarse / fine;
    if r > 1.0 && r <= 8.0 {
        (fine.abs() / (r.min(4.0) - 1.0), true)
    } else {
        (fine.abs(), false)
    }
}

/// LIMIT-Y4 research (ZLC_Y4=xad): X1's two-level estimate on the rows at the probe's taken level (absolute), booked
/// into the rows on a frozen walk.
pub(crate) static PROBE_XAD_ROWS: Mutex<f64> = Mutex::new(0.0);

/// LIMIT-Y4 research (ZLC_Y4=late): where the run's end is not walked, from T - L on, the rows' predicted change per
/// row (the read's change from the start segment's energies to the run's end's, booked).
pub(crate) static LATE_ROWS: Mutex<Option<(f64, Vec<f64>)>> = Mutex::new(None);

/// LIMIT-Y4 research: the last `errors` call's other booked parts per look (quantity, output, booked), for the looks' dump.
pub(crate) static Y4_EXTRA: Mutex<Vec<(motion_stats::Quantity, usize, f64)>> = Mutex::new(Vec::new());
