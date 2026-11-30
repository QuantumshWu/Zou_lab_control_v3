//! Profiling sections, measurement only (the `prof` feature; `03_engineering.md` §1): off in every released build,
//! where `section` is a no-op. Each section adds its time and calls to a per-thread table; nested sections are
//! inclusive (a section inside another counts in both). Pinned single-thread timing is the caller's (a test).
//!
//! A section is named by its `Id`, a compile-time index into the table: entering and leaving reads the time stamp
//! counter (x86-64; elsewhere `Instant`) and adds to one slot, with no search by name, so a run with the feature on
//! costs a few tens of nanoseconds a section more than one without. The counter's ticks are turned into seconds at
//! `take`, by the wall time since the previous `take` (or a short calibration where none came before).

/// The profiled sections (`NAMES` in the same order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Id {
    Step,
    Reference,
    Node,
    Hazard,
    Picture,
    Envelope,
    Begin,
    StateAt,
    Panels,
    CutChoose,
    CutPanels,
    JumpSearch,
    JumpPhoton,
    Kick,
    Diffusion,
    Brownian,
    KfTotal,
    KfDecompose,
    KfSector,
    KfFoldSlow,
    KfFastNoise,
    KfFirstOrder,
    Channels,
}

/// The sections' names, by `Id`.
#[cfg_attr(not(feature = "prof"), allow(dead_code))]
pub const NAMES: [&str; 23] = [
    "step (total)",
    "reference",
    "node",
    "hazard",
    "picture: decompose + transform",
    "quadrature: envelope",
    "propagate: begin (routes)",
    "propagate: state_at",
    "quadrature: panels (states, sums, law)",
    "quadrature: cut choose",
    "quadrature: cut panels",
    "jump: search",
    "jump: photon",
    "kick",
    "diffusion",
    "brownian",
    "kf (total)",
    "kf: decompose",
    "kf: sector",
    "kf: fold_slow",
    "kf: fast_noise",
    "kf: first order",
    "channels",
];

#[cfg(feature = "prof")]
mod on {
    use super::{Id, NAMES};
    use std::cell::{Cell, RefCell};
    use std::time::Instant;

    const N: usize = NAMES.len();

    thread_local! {
        static TABLE: RefCell<[(u64, u64); N]> = const { RefCell::new([(0, 0); N]) };
        static SINCE: Cell<Option<(Instant, u64)>> = const { Cell::new(None) };
    }

    #[inline(always)]
    fn ticks() -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: rdtsc has no preconditions on x86-64.
            unsafe { core::arch::x86_64::_rdtsc() }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            thread_local! { static ORIGIN: Instant = Instant::now(); }
            ORIGIN.with(|o| o.elapsed().as_nanos() as u64)
        }
    }

    /// A running section; its time is added when it drops.
    pub struct Section(Id, u64);

    impl Drop for Section {
        #[inline(always)]
        fn drop(&mut self) {
            let dt = ticks().wrapping_sub(self.1);
            TABLE.with(|t| {
                let e = &mut t.borrow_mut()[self.0 as usize];
                e.0 += dt;
                e.1 += 1;
            });
        }
    }

    #[inline(always)]
    pub fn section(id: Id) -> Section {
        Section(id, ticks())
    }

    /// Seconds a tick: by the wall time since the previous `take`, or a 5 ms calibration where none came before.
    fn seconds_a_tick() -> f64 {
        let (from, from_ticks) = match SINCE.get() {
            Some(s) => s,
            None => {
                let (i, t) = (Instant::now(), ticks());
                while i.elapsed().as_secs_f64() < 5e-3 {}
                (i, t)
            }
        };
        let dt = ticks().wrapping_sub(from_ticks).max(1);
        from.elapsed().as_secs_f64() / dt as f64
    }

    /// The thread's table (name, seconds, calls) of the sections entered, and cleared.
    pub fn take() -> Vec<(&'static str, f64, u64)> {
        let scale = seconds_a_tick();
        let out = TABLE.with(|t| {
            let mut t = t.borrow_mut();
            let out = t.iter().zip(NAMES).filter(|(e, _)| e.1 > 0).map(|(e, name)| (name, e.0 as f64 * scale, e.1)).collect();
            *t = [(0, 0); N];
            out
        });
        SINCE.set(Some((Instant::now(), ticks())));
        out
    }
}

#[cfg(feature = "prof")]
pub use on::{section, take};

/// No profiling: an empty section (not `Copy`, so a `drop` of it says what it means). LIMIT-K round 7 (item 7): the
/// section's time charged to its research class (`motion_core::kt`, ZLC_KT) instead.
#[cfg(not(feature = "prof"))]
pub struct Section(#[allow(dead_code)] motion_core::kt::G);

/// No profiling: the research class only.
#[cfg(not(feature = "prof"))]
#[inline(always)]
pub fn section(id: Id) -> Section {
    // Only with ZLC_KTSTEP: the hot sections (state_at, hazard) are entered ~3700 times a tilt0 attempt.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("ZLC_KTSTEP").is_some()) {
        Section(motion_core::kt::enter(motion_core::kt::STEP_SECTIONS + id as usize))
    } else {
        Section(motion_core::kt::G::off())
    }
}
