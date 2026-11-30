//! LIMIT-K round 8 research (ZLC_K8PIN): each pool thread kept on one core, and the calling thread on the first.
//!
//! Measured (PGC3D, one worker thread, `LIMIT_K §51`): the same single-threaded selection costs 18.7 CPU s pinned to
//! any one P-core and 27.8 CPU s free to move over six -- the scheduler moves a thread that blocks and wakes to a
//! cold core (its L2 holds the node's megabytes; the woken core starts below its clock). `hard`: the thread's
//! affinity is one core; `soft`: its ideal processor only (the scheduler may still move it). The cores are the
//! process's affinity (ZLC_K8MASK, hex, when given: the measuring script sets the process's after its start), in
//! ascending order; thread i takes core i mod n. The pool's threads: RAYON_NUM_THREADS, else one a core.

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn GetCurrentProcess() -> isize;
    fn GetProcessAffinityMask(p: isize, proc_mask: *mut usize, sys_mask: *mut usize) -> i32;
    fn SetThreadAffinityMask(t: isize, mask: usize) -> usize;
    fn SetThreadIdealProcessor(t: isize, ideal: u32) -> u32;
}

fn cores() -> Vec<u32> {
    let mask = match std::env::var("ZLC_K8MASK").ok().and_then(|v| usize::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
        Some(m) => m,
        None => {
            let (mut p, mut s) = (0usize, 0usize);
            unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut p, &mut s) };
            p
        }
    };
    (0..usize::BITS).filter(|b| mask >> b & 1 == 1).collect()
}

fn pin_to(core: u32, hard: bool) {
    unsafe {
        if hard {
            SetThreadAffinityMask(GetCurrentThread(), 1usize << core);
        } else {
            SetThreadIdealProcessor(GetCurrentThread(), core);
        }
    }
}

/// Builds the global pool with its threads pinned (ZLC_K8PIN=hard|soft) and pins the calling thread to the first
/// core; nothing without ZLC_K8PIN. Call before the pool's first use. Returns a line for the log.
pub fn install() -> Option<String> {
    let how = std::env::var("ZLC_K8PIN").ok()?;
    let hard = how != "soft";
    let cores = cores();
    if cores.is_empty() {
        return Some("K8PIN: no cores in the mask".into());
    }
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(cores.len());
    let list = cores.clone();
    let built = rayon::ThreadPoolBuilder::new().num_threads(threads).start_handler(move |i| pin_to(list[i % list.len()], hard)).build_global();
    pin_to(cores[0], hard);
    Some(format!("K8PIN {how}: {threads} pool threads over cores {cores:?}; main on {}; {}", cores[0], if built.is_ok() { "pool built" } else { "pool already built" }))
}

/// Pins the calling thread to the first core (ZLC_K8PIN; the pipeline's worker thread, which a spawn leaves free).
pub fn pin_here() {
    let Ok(how) = std::env::var("ZLC_K8PIN") else { return };
    if let Some(&c) = cores().first() {
        pin_to(c, how != "soft");
    }
}
