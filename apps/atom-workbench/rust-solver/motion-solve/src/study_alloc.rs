//! LIMIT-B research only (never committed): the test binary's allocator, the system's with two switches read once
//! from the environment without allocating -- ZLC_ALLOC=count: alloc/free calls and their cycles by size class;
//! ZLC_ALLOC=cache: blocks of 256 KiB or more kept on a per-thread shelf of 32 and handed again (no lock, no system
//! call, no new pages); ZLC_ALLOC=both.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

pub struct StudyAlloc;

static MODE: AtomicU8 = AtomicU8::new(255);
const BIG: usize = 256 * 1024;
const VBIG: usize = 512 * 1024;
// Size classes: < 4 KiB, < 64 KiB, < 256 KiB, < 512 KiB, ≥ 512 KiB.
pub static CALLS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub static CYCLES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub static HITS: AtomicU64 = AtomicU64::new(0);

#[link(name = "kernel32")]
extern "system" {
    fn GetEnvironmentVariableA(name: *const u8, buf: *mut u8, size: u32) -> u32;
}

fn mode() -> u8 {
    let m = MODE.load(Ordering::Relaxed);
    if m != 255 {
        return m;
    }
    let mut buf = [0u8; 16];
    let n = unsafe { GetEnvironmentVariableA(b"ZLC_ALLOC\0".as_ptr(), buf.as_mut_ptr(), 16) } as usize;
    let v = &buf[..n.min(16)];
    let m = match v {
        b"count" => 1,
        b"cache" => 2,
        b"both" => 3,
        b"small" => 2 | 4,
        b"smallc" => 1 | 2 | 4,
        b"kt" => 8,
        b"pool" => 16,
        b"poolkt" => 16 | 8,
        _ => 0,
    };
    MODE.store(m, Ordering::Relaxed);
    let mut cb = [0u8; 16];
    let k = unsafe { GetEnvironmentVariableA(b"ZLC_POOLCAP_MB\0".as_ptr(), cb.as_mut_ptr(), 16) } as usize;
    if let Some(mb) = std::str::from_utf8(&cb[..k.min(16)]).ok().and_then(|x| x.parse::<usize>().ok()) {
        POOLCAP.store(mb << 20, Ordering::Relaxed);
    }
    // LIMIT-K round 7: ZLC_POOLMIN / ZLC_POOLMAX (bytes): only sizes in [min, max) go to the pool (the size split of
    // the lock's cost); ZLC_KTMIN (bytes): in kt mode count only the calls of that size or more.
    for (name, cell) in [(&b"ZLC_POOLMIN\0"[..], &POOLMIN), (&b"ZLC_POOLMAX\0"[..], &POOLMAX), (&b"ZLC_KTMIN\0"[..], &KTMIN)] {
        let mut cb = [0u8; 24];
        let k = unsafe { GetEnvironmentVariableA(name.as_ptr(), cb.as_mut_ptr(), 24) } as usize;
        if let Some(x) = std::str::from_utf8(&cb[..k.min(24)]).ok().and_then(|x| x.parse::<usize>().ok()) {
            cell.store(x, Ordering::Relaxed);
        }
    }
    m
}
static POOLMIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static POOLMAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
static KTMIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[inline]
fn in_pool(size: usize) -> bool {
    size >= POOLMIN.load(Ordering::Relaxed) && size < POOLMAX.load(Ordering::Relaxed)
}
#[inline]
fn kt_counts(size: usize) -> bool {
    size >= KTMIN.load(Ordering::Relaxed)
}
/// The pool's bytes a class may hold on a thread (ZLC_POOLCAP_MB, default 64 MiB).
static POOLCAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(64 << 20);

#[inline]
fn floor(m: u8) -> usize {
    if m & 4 != 0 { 4096 } else { BIG }
}

fn class(size: usize) -> usize {
    match size {
        s if s < 4096 => 0,
        s if s < 65536 => 1,
        s if s < BIG => 2,
        s if s < VBIG => 3,
        _ => 4,
    }
}

thread_local! {
    static SHELF: [Cell<(usize, usize)>; 64] = const { [const { Cell::new((0, 0)) }; 64] };
}

#[inline]
fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

// LIMIT-K round 5 (ZLC_ALLOC=pool): a per-thread pool by size class (powers of two, 16 B to 4 MiB): a block freed
// goes on the freeing thread's list of its class (intrusive, no lock), an allocation takes from the calling thread's
// list, the system's only where it is empty; every block of a class is the class's size, so any list may hold it. A
// class's list holds at most 64 MiB a thread (beyond: to the system). The measure of what workspaces held per thread
// would take off the allocator (its calls and their locks), not of their cache footprint.
const PCLASSES: usize = 19;
thread_local! {
    static PFREE: [Cell<usize>; PCLASSES] = const { [const { Cell::new(0) }; PCLASSES] };
    static PN: [Cell<usize>; PCLASSES] = const { [const { Cell::new(0) }; PCLASSES] };
}
#[inline]
fn pclass(size: usize) -> Option<usize> {
    let s = size.max(16).next_power_of_two();
    let c = s.trailing_zeros() as usize - 4;
    (c < PCLASSES).then_some(c)
}
#[inline]
unsafe fn pool_alloc(layout: Layout) -> *mut u8 {
    let Some(c) = (if layout.align() <= 16 && in_pool(layout.size()) { pclass(layout.size()) } else { None }) else { return System.alloc(layout) };
    let got = PFREE.try_with(|f| {
        let p = f[c].get();
        if p != 0 {
            f[c].set(unsafe { *(p as *const usize) });
            PN.with(|n| n[c].set(n[c].get() - 1));
        }
        p
    });
    match got {
        Ok(p) if p != 0 => p as *mut u8,
        _ => System.alloc(Layout::from_size_align_unchecked(16usize << c, 16)),
    }
}
#[inline]
unsafe fn pool_dealloc(ptr: *mut u8, layout: Layout) {
    let Some(c) = (if layout.align() <= 16 && in_pool(layout.size()) { pclass(layout.size()) } else { None }) else { return System.dealloc(ptr, layout) };
    let size = 16usize << c;
    let kept = PFREE.try_with(|f| {
        PN.with(|n| {
            if n[c].get() * size >= POOLCAP.load(Ordering::Relaxed) {
                return false;
            }
            unsafe { *(ptr as *mut usize) = f[c].get() };
            f[c].set(ptr as usize);
            n[c].set(n[c].get() + 1);
            true
        })
    });
    if kept != Ok(true) {
        System.dealloc(ptr, Layout::from_size_align_unchecked(size, 16));
    }
}

unsafe impl GlobalAlloc for StudyAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let m = mode();
        if m & 16 != 0 {
            if m & 8 != 0 {
                if motion_core::kt::alloc_sample() {
                    let t0 = motion_core::kt::tcyc();
                    let p = pool_alloc(layout);
                    let t1 = motion_core::kt::tcyc();
                    motion_core::kt::alloc_note((t1 - t0).saturating_sub(motion_core::kt::OVER.load(Ordering::Relaxed)) * motion_core::kt::SAMPLE as u64);
                    return p;
                }
                motion_core::kt::alloc_note(0);
            }
            return pool_alloc(layout);
        }
        if m & 2 != 0 && layout.size() >= floor(m) && layout.align() <= 16 {
            let got = SHELF.try_with(|s| {
                for c in s.iter() {
                    let (p, sz) = c.get();
                    if p != 0 && sz >= layout.size() && sz <= 2 * layout.size() {
                        c.set((0, 0));
                        return p;
                    }
                }
                0
            });
            if let Ok(p) = got {
                if p != 0 {
                    HITS.fetch_add(1, Ordering::Relaxed);
                    return p as *mut u8;
                }
            }
        }
        if m & 8 != 0 && kt_counts(layout.size()) {
            if motion_core::kt::alloc_sample() {
                let t0 = motion_core::kt::tcyc();
                let p = System.alloc(layout);
                let t1 = motion_core::kt::tcyc();
                motion_core::kt::alloc_note((t1 - t0).saturating_sub(motion_core::kt::OVER.load(Ordering::Relaxed)) * motion_core::kt::SAMPLE as u64);
                return p;
            }
            let p = System.alloc(layout);
            motion_core::kt::alloc_note(0);
            return p;
        }
        if m & 1 != 0 {
            let t0 = rdtsc();
            let p = System.alloc(layout);
            let c = class(layout.size());
            CYCLES[c].fetch_add(rdtsc() - t0, Ordering::Relaxed);
            CALLS[c].fetch_add(1, Ordering::Relaxed);
            p
        } else {
            System.alloc(layout)
        }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let m = mode();
        if m & 16 != 0 {
            if m & 8 != 0 {
                motion_core::kt::alloc_note(0);
            }
            return pool_dealloc(ptr, layout);
        }
        if m & 2 != 0 && layout.size() >= floor(m) && layout.align() <= 16 {
            let kept = SHELF.try_with(|s| {
                for c in s.iter() {
                    if c.get().0 == 0 {
                        c.set((ptr as usize, layout.size()));
                        return true;
                    }
                }
                false
            });
            if kept == Ok(true) {
                return;
            }
        }
        if m & 8 != 0 && kt_counts(layout.size()) {
            if motion_core::kt::alloc_sample() {
                let t0 = motion_core::kt::tcyc();
                System.dealloc(ptr, layout);
                let t1 = motion_core::kt::tcyc();
                motion_core::kt::alloc_note((t1 - t0).saturating_sub(motion_core::kt::OVER.load(Ordering::Relaxed)) * motion_core::kt::SAMPLE as u64);
                return;
            }
            System.dealloc(ptr, layout);
            motion_core::kt::alloc_note(0);
            return;
        }
        if m & 1 != 0 {
            let t0 = rdtsc();
            System.dealloc(ptr, layout);
            let c = class(layout.size());
            CYCLES[c].fetch_add(rdtsc() - t0, Ordering::Relaxed);
        } else {
            System.dealloc(ptr, layout)
        }
    }
}

/// The counters as a line, and reset.
pub fn take() -> String {
    let names = ["<4K", "<64K", "<256K", "<512K", ">=512K"];
    let mut s = String::from("ALLOC");
    for i in 0..5 {
        let n = CALLS[i].swap(0, Ordering::Relaxed);
        let c = CYCLES[i].swap(0, Ordering::Relaxed);
        s += &format!(" {}: {} calls {:.3} Gcyc;", names[i], n, c as f64 * 1e-9);
    }
    s += &format!(" shelf hits {}", HITS.swap(0, Ordering::Relaxed));
    s
}
