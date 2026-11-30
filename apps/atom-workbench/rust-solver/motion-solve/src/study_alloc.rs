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
        _ => 0,
    };
    MODE.store(m, Ordering::Relaxed);
    m
}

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

unsafe impl GlobalAlloc for StudyAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let m = mode();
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
