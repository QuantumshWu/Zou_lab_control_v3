//! Counter-based random streams (spec `10_core.md` §6; owner of "随机数", `20_ownership.md` §1): Philox4x32-10
//! (Salmon et al., SC11; Random123). A stream is fixed by (seed, purpose, trajectory, event); what it draws depends on
//! these four alone, not on the run's order or its threads (`01_principles.md` §3.8).
//!
//! The purpose carries the event number: `Jump(j)` the j-th jump, `Brownian(node)` the Brownian tree's node,
//! `Bridge(t)` / `Place(t)` a time (its bits), `Landing(window)` the window. Common random numbers: one trajectory's
//! j-th jump draws from the same stream at every step size and in every model.
//!
//! The layout: the key is (seed's low word ⊕ the trajectory's high word, seed's high word ⊕ the purpose's tag·W₀); the
//! counter is (draw block, the trajectory's low word, the event's low word, the event's high word). For one seed,
//! distinct (purpose, trajectory, event) give distinct (key, counter) pairs, and Philox is a bijection of the counter
//! under each key: no two streams share a block.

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

impl Purpose {
    /// The purpose's tag and its event number (a time by its bits).
    fn split(self) -> (u32, u64) {
        match self {
            Purpose::Initial => (1, 0),
            Purpose::Jump(j) => (2, j),
            Purpose::Brownian(node) => (3, node),
            Purpose::Bridge(t) => (4, t.to_bits()),
            Purpose::Place(t) => (5, t.to_bits()),
            Purpose::Landing(window) => (6, window),
            Purpose::Resample => (7, 0),
        }
    }
}

/// Philox4x32's round multipliers and the Weyl key increments (Random123 philox.h).
const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;
/// Philox4x32-10's rounds.
const ROUNDS: usize = 10;

/// Philox4x32-10 of a counter under a key: a bijection of the counter for each key.
fn philox(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (mut c, mut k) = (counter, key);
    for round in 0..ROUNDS {
        if round > 0 {
            k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
        }
        let (p0, p1) = (M0 as u64 * c[0] as u64, M1 as u64 * c[2] as u64);
        c = [(p1 >> 32) as u32 ^ c[1] ^ k[0], p1 as u32, (p0 >> 32) as u32 ^ c[3] ^ k[1], p0 as u32];
    }
    c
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
        let (tag, event) = purpose.split();
        let key = [(seed as u32) ^ (trajectory >> 32) as u32, ((seed >> 32) as u32) ^ tag.wrapping_mul(W0)];
        Stream { key, counter: [0, trajectory as u32, event as u32, (event >> 32) as u32], buffer: [0; 4], used: 4 }
    }
    /// The next 32 random bits. Work: one Philox block (10 rounds) per four draws.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.used == 4 {
            self.buffer = philox(self.counter, self.key);
            self.counter[0] = self.counter[0].wrapping_add(1);
            self.used = 0;
        }
        self.used += 1;
        self.buffer[self.used - 1]
    }
    /// A uniform draw in the open interval (0, 1), 53 bits: (m + ½)·2⁻⁵³ of the 53-bit m. Work: two `next_u32`.
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        let high = self.next_u32() as u64;
        let bits = ((high << 32) | self.next_u32() as u64) >> 11;
        (bits as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }
    /// A standard normal draw: Box–Muller's √(−2 ln u₁)·cos 2πu₂ (the sine's partner is not kept, so a draw depends on
    /// its own two uniforms alone). Work: two `uniform` + `ELEMENTARY`s of the transform.
    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests;
