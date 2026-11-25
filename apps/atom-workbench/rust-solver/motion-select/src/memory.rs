//! The live heap's measurement (the coordinator's ruling, round 17; `prof` builds of the tests only): a counting
//! allocator over the system's, its bytes live now and at their peak since the last reset, and the marks a Site's
//! making leaves at its steps (`site::mark`). Measurement only: compiled into the tests with the `prof` feature, never
//! into a released build (03_engineering.md §1).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is the system allocator's; the counters only add and subtract the sizes it was given.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = LIVE.fetch_add(new_size - layout.size(), Ordering::Relaxed) + new_size - layout.size();
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

thread_local! {
    static MARKS: RefCell<Option<Vec<(&'static str, usize, usize)>>> = const { RefCell::new(None) };
}

/// The bytes live now.
pub(crate) fn live() -> usize {
    LIVE.load(Ordering::Relaxed)
}

/// Starts a record of marks on this thread and resets the peak to the bytes live now.
pub(crate) fn start() {
    PEAK.store(live(), Ordering::Relaxed);
    MARKS.with(|m| *m.borrow_mut() = Some(Vec::new()));
}

/// A mark: its name, the bytes live, the peak since the last mark (then the peak reset to the live bytes).
pub(crate) fn mark(name: &'static str) {
    MARKS.with(|m| {
        if let Some(marks) = m.borrow_mut().as_mut() {
            let (now, peak) = (live(), PEAK.load(Ordering::Relaxed));
            marks.push((name, now, peak));
            PEAK.store(now, Ordering::Relaxed);
        }
    });
}

/// The marks recorded since `start`, the record stopped.
pub(crate) fn take() -> Vec<(&'static str, usize, usize)> {
    MARKS.with(|m| m.borrow_mut().take().unwrap_or_default())
}
