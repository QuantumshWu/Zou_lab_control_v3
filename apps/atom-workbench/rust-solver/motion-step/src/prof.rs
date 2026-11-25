//! Profiling sections, measurement only (the `prof` feature; `03_engineering.md` §1): off in every released build,
//! where `section` is a no-op. Each section adds its wall time and calls to a per-thread table; nested sections are
//! inclusive (a section inside another counts in both). Pinned single-thread timing is the caller's (a test).

#[cfg(feature = "prof")]
mod on {
    use std::cell::RefCell;
    use std::time::Instant;

    thread_local! {
        static TABLE: RefCell<Vec<(&'static str, f64, u64)>> = const { RefCell::new(Vec::new()) };
    }

    /// A running section; its time is added when it drops.
    pub struct Section(&'static str, Instant);

    impl Drop for Section {
        fn drop(&mut self) {
            let dt = self.1.elapsed().as_secs_f64();
            TABLE.with(|t| {
                let mut t = t.borrow_mut();
                match t.iter_mut().find(|e| e.0 == self.0) {
                    Some(e) => {
                        e.1 += dt;
                        e.2 += 1;
                    }
                    None => t.push((self.0, dt, 1)),
                }
            });
        }
    }

    pub fn section(name: &'static str) -> Section {
        Section(name, Instant::now())
    }

    /// The thread's table (name, seconds, calls), and cleared.
    pub fn take() -> Vec<(&'static str, f64, u64)> {
        TABLE.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }
}

#[cfg(feature = "prof")]
pub use on::{section, take};

/// No profiling: an empty section (not `Copy`, so a `drop` of it says what it means).
#[cfg(not(feature = "prof"))]
pub struct Section;

/// No profiling: nothing.
#[cfg(not(feature = "prof"))]
#[inline(always)]
pub fn section(_name: &'static str) -> Section {
    Section
}
