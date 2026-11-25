//! Counter-based random streams (spec `10_core.md` §6; owner of "随机数", `20_ownership.md` §1): Philox4x32-10
//! (Salmon et al., SC11; Random123). A stream is fixed by (seed, purpose, trajectory, event); what it draws depends on
//! these four alone, not on the run's order or its threads (`01_principles.md` §3.8).
//!
//! The purpose carries the event number: `Jump(j)` the j-th jump, `Brownian(node)` the Brownian tree's node,
//! `Bridge(t)` / `Place(t)` a time (its bits), `Landing(window)` the window. Common random numbers: one trajectory's
//! j-th jump draws from the same stream at every step size and in every model.

/// What a stream is drawn for (spec §6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Purpose {
    /// The initial state (`15_stats.md` §1).
    Initial,
    /// The j-th jump's draws (`14_step.md` §5–§6).
    Jump(u64),
    /// The Brownian tree's node, numbered breadth first from the lattice cell (`14_step.md` §7).
    Brownian(u64),
    /// The bridge at a step's cut (µs).
    Bridge(f64),
    /// A reading's place on the step's path (µs) (`14_step.md` §9).
    Place(f64),
    /// The selection's landing time in a window (`16_refold_paths.md` §12).
    Landing(u64),
    /// The paths' resampling.
    Resample,
}

/// One stream: Philox4x32-10 keyed by the seed and run on a counter that holds (purpose, trajectory, event, draw).
#[derive(Clone, Debug)]
pub struct Stream {
    key: [u32; 2],
    counter: [u32; 4],
    buffer: [u32; 4],
    used: usize,
}

impl Stream {
    /// The stream of (seed, purpose, trajectory). Guarantee: a pure function of the three; two different triples give
    /// independent streams (Philox's bijection on distinct counters). Work: none until drawn.
    pub fn new(seed: u64, purpose: Purpose, trajectory: u64) -> Stream {
        todo!()
    }
    /// The next 32 random bits. Work: one Philox block (10 rounds) per four draws.
    pub fn next_u32(&mut self) -> u32 {
        todo!()
    }
    /// A uniform draw in the open interval (0, 1), 53 bits. Work: two `next_u32`.
    pub fn uniform(&mut self) -> f64 {
        todo!()
    }
    /// A standard normal draw. Work: two `uniform` + `ELEMENTARY`s of the transform.
    pub fn normal(&mut self) -> f64 {
        todo!()
    }
}
