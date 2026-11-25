//! The node: every local quantity of the model at one point (r, κ, t) (spec `13_node.md` §1, §4, §5). Owner
//! (`20_ownership.md` §1) of "节点的 Ĝ、∇H、L_c、∇L_c、提升", "衰减 Γ = ΣL†L", "光子类、波数、散布" (`Class`) and
//! "节点偏差 (x_pop, x_T)" (`Node::deviation`).
//!
//! **What a node gives** (§1), its elements stored flat and read through accessors:
//! - `generator(slot)`: the slow elements' Ĝ = H_eff − (i/2)Γ, one n × n complex matrix per beat slot, n P's states;
//! - `gradient(i, slot)`: ∇H_eff's component i, the Ehrenfest force (the decay's gradient is no conservative force);
//! - `channels()`: every photon class's channel values L_c = W(ω) ⊙ Λ_c and their gradients ∇L_c, W per element at
//!   its own photon frequency with the node's own momentum (`11_atom_scene.md` §2.2): for the coherent absorption's
//!   recoil mean and diffusion, the jumps and the photons;
//! - `fast_noise()`: on explicit models' nodes only, the fast part K_f of the force noise's three operators and their
//!   first order along the path (`14_step.md` §7); all-ground nodes give none;
//! - `lift()`: the readings' lift, the folded excited amplitude following the ground states, for the shown rows;
//! - `deviation()`: the strict relative deviation (x_pop, x_T) from the model's own value (§4), zero off the tables;
//! - `elements_of(slot)`, `waves_of(class)`: the flat layout's accessors.
//!
//! **Beats and frames** (the crate's convention): a slow element b ← a on component c lies on the beat
//! v = c − θ_b + θ_a (θ the states' frame vectors, `Scene::frame`); a slot's value at the node is the rest-frame
//! frequency(v), independent of κ (the Doppler shift enters the fold's denominators alone -- `12_structure_fold.md`
//! §5.2's δ, the tables' Doppler moments -- and the step's Doppler frame and spatial phase, never a beat's value); the
//! rest slot's diagonal holds −frequency(θ_s): the node gives the generator in the frame ψ_s = e^{−i f(θ_s) t}·x_s.
//! Slots are told apart by lab frequency: beams of one frequency share one slot.
//! A slot of value Ω_k varies in time as Ĝ_k·e^{−iΩ_k t} (the fold's H⁽ᶜ⁾e^{−if_c t} sign; ∂ₜ gives −iΩ_k), a
//! channel's component likewise. Every node is made by `Node::empty` (it counts the node,
//! `nodes_made`) and filled in place by the fold, the split and the tables.
//!
//! **The decay** Γ = Σ_c L_c†L_c, per beat slot (a channel's components carry beats, their products land on the
//! beats' differences), implemented here alone; the hazard and the photons use the same L. The
//! anti-Hermitian part cannot be taken as the decay: between beams it holds −(i/2)(δ_{m′} − δ_m)V′†R_{m′}†R_mV, a
//! velocity-first-order exchange.
//!
//! **Photon classes**: the elements of one jump source form a class; each element's photon frequency by energy
//! conservation, b ← a on bond K: ω = f(K) + (E_a + F_a) − (E_b + F_b) + F_e[a ground], the element's oscillation
//! frequency in the lab frame (folded channels: the absorbed carrier plus the ground difference; explicit decay:
//! k_eg). ω ≤ 0 has W = 0, a structural zero, so the tweezer's class holds its co-rotating side alone. Classes split
//! by equal wave number; `Class::wave_number` the class's middle, `Class::spread` its half width (run record);
//! `Class::absorbed` the bound of the absorbed momentum one jump carries.
//!
//! **The deviation in the ledger** (§4): a table node's strict relative deviation from the model's own value -- rates
//! x_pop, friction x_T -- the sum of the tail, interpolation, ΔG and segment bounds; per step the node's largest times
//! the step adds to the trajectory's ∫x dt; in the ledger the shown quantities move by X̄_pop(t)·|dO/dt|, T by
//! x̄_T·T, the push by (x̄_pop + x̄_T)·|ā|, the mean velocity by (X̄_pop + X̄_T)·|ā|, beside the model error A
//! (`15_stats.md` §5).
//!
//! **The point fold** (§5): off the tables and on the selection's paths the node is the fold at that point
//! (`Rs::point`), the same `Node` type.

use motion_core::{Herm, Mat, Vec3, Work, C64};
/// The node's flat layout, pool and buffers (spec 13 §1.1, §9); crate-internal until the switch-over.
pub(crate) mod flat;

pub use flat::{tensor_index, ClassLayout, ComponentLayout, DecayPair, Making, Node, NodeLayout, NodeRef, Probes, Probing};

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// Every node made in the process, table nodes and point folds alike (`Node::empty` counts it).
static NODES_MADE: AtomicU64 = AtomicU64::new(0);

/// The number of nodes made so far in the process, table nodes and point folds alike: the solve reads its change to
/// tell whether a stage without trajectories is advancing (`18_solve.md` §6). Guarantee: non-decreasing; every node
/// counted once (every node is made by `Node::empty`). Work: none counted.
pub fn nodes_made() -> u64 {
    NODES_MADE.load(Ordering::Relaxed)
}

/// A photon class (spec §1).
#[derive(Clone, Debug, PartialEq)]
pub struct Class {
    /// The class's middle wave number k_c (rad/µm): the recoil −ħk_c·n̂.
    pub wave_number: f64,
    /// The half width of its wave numbers (rad/µm; run record, reader: the result's notes).
    pub spread: f64,
    /// The bound of the absorbed wave number one jump carries (rad/µm).
    pub absorbed: f64,
}

impl Class {
    /// The class of a jump source's elements from their photon frequencies ω (rad/µs, by energy conservation, spec
    /// §1) and the bound of the absorbed wave number one jump carries (rad/µm). Owner: "光子类、波数、散布". The wave
    /// numbers k = ω/c (c in µm/µs); elements of ω ≤ 0 carry W = 0, a structural zero, and are not in the class.
    /// Guarantee: `wave_number` the middle and `spread` the half width of the elements' k; none for a class without
    /// an element of ω > 0. Work: 2 per element + `DIVISION`.
    pub(crate) fn of(frequencies: &[f64], absorbed: f64) -> Option<Class> {
        let c = motion_core::units::SPEED_OF_LIGHT; // m/s = µm/µs
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &w in frequencies.iter().filter(|&&w| w > 0.0) {
            lo = lo.min(w);
            hi = hi.max(w);
        }
        if !(lo <= hi) {
            return None;
        }
        let (k_lo, k_hi) = (lo / c, hi / c);
        Some(Class { wave_number: 0.5 * (k_lo + k_hi), spread: 0.5 * (k_hi - k_lo), absorbed })
    }
}

/// One channel at a node (spec §1): a jump operator L_c(t) = Σ_k L_c⁽ᵏ⁾·e^{−iΩ_k t}, its components on the node's
/// beat slots (a channel whose elements all oscillate at the rest beat has the one component on slot 0).
#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    /// The photon class (an index into `Model::classes`).
    pub class: usize,
    /// The emission axis a (0, 1, 2 for x, y, z).
    pub axis: usize,
    /// The components, one per beat slot it has elements on, slots ascending.
    pub components: Vec<ChannelPart>,
}

/// One beat component of a channel (spec §1).
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelPart {
    /// The beat slot k (an index into `Node::beats`).
    pub slot: usize,
    /// L_c⁽ᵏ⁾ (1/√µs, n × n row-major on P).
    pub value: Mat,
    /// ∂_i L_c⁽ᵏ⁾ (1/√µs/µm), i the lab axis.
    pub gradient: [Mat; 3],
}

/// The fast part K_f of the force noise and its first order along the path (spec `14_step.md` §7).
#[derive(Clone, Debug, PartialEq)]
pub struct FastNoise {
    /// K_a per lab axis (n × n Hermitian).
    pub k: [Herm; 3],
    /// K_f⁽¹⁾ per lab axis, its first order along the path.
    pub first_order: [Herm; 3],
}

/// The strict relative deviation of a table node from the model's own value (spec §4).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Deviation {
    /// x_pop, of the rates.
    pub x_pop: f64,
    /// x_T, of the friction.
    pub x_t: f64,
}

/// A node (spec §1): the model at (r, κ, t), stored flat.
#[derive(Clone, Debug)]
pub(crate) struct LegacyNode {
    /// The point (µm, 1/µm, µs).
    pub r: Vec3,
    pub kappa: Vec3,
    pub t: f64,
    /// n, P's states.
    pub(crate) dimension: usize,
    /// The beat slots' values (rad/µs), the rest beat first.
    pub(crate) beats: Vec<f64>,
    /// Ĝ per slot then ∇H_eff per axis and slot, n × n each, row-major, back to back.
    pub(crate) elements: Vec<C64>,
    /// Γ = Σ_c L_c†L_c per beat slot (n × n each, row-major), in the slots' order (`set_decay`).
    pub(crate) decay: Vec<Mat>,
    pub(crate) channels: Vec<Channel>,
    pub(crate) fast_noise: Option<FastNoise>,
    /// The lift (32 × n).
    pub(crate) lift: Mat,
    pub(crate) deviation: Deviation,
    pub(crate) work: Work,
}

impl LegacyNode {
    /// A node with every element zero (and counted in `nodes_made`): n states, the beat slots `beats` (the rest beat first), a lift of `lift_rows`
    /// × n, no channel, no fast noise, zero deviation and work (crate-internal; the fold, the split and the tables fill
    /// it in place, `13_node.md` §1, §5). Precondition: `beats` non-empty. Work: none counted (the filler counts its
    /// own).
    pub(crate) fn empty(r: Vec3, kappa: Vec3, t: f64, dimension: usize, beats: Vec<f64>, lift_rows: usize) -> LegacyNode {
        debug_assert!(!beats.is_empty(), "a node carries the rest beat at least");
        NODES_MADE.fetch_add(1, Ordering::Relaxed);
        let n2 = dimension * dimension;
        let slots = beats.len();
        LegacyNode {
            r,
            kappa,
            t,
            dimension,
            elements: vec![C64::ZERO; 4 * slots * n2],
            beats,
            decay: (0..slots).map(|_| Mat { rows: dimension, cols: dimension, data: vec![C64::ZERO; n2] }).collect(),
            channels: Vec::new(),
            fast_noise: None,
            lift: Mat { rows: lift_rows, cols: dimension, data: vec![C64::ZERO; lift_rows * dimension] },
            deviation: Deviation::default(),
            work: Work(0.0),
        }
    }

    /// The number of beat slots.
    pub(crate) fn slots(&self) -> usize {
        self.beats.len()
    }

    /// The flat range of axis `i`'s gradient elements on slot `slot` (crate-internal, the layout's other half).
    pub(crate) fn gradient_of(&self, i: usize, slot: usize) -> Range<usize> {
        debug_assert!(i < 3 && slot < self.slots());
        let n2 = self.dimension * self.dimension;
        let start = (self.slots() * (1 + i) + slot) * n2;
        start..start + n2
    }

    /// Γ = Σ_c L_c†L_c of `channels` per beat slot, the one implementation of the decay (spec §1; owner "衰减
    /// Γ = ΣL†L"); the hazard and the photons read the same L. With L_c = Σ_k L_c⁽ᵏ⁾e^{−iΩ_k t},
    /// L_c†L_c = Σ_{k′,k} L_c⁽ᵏ′⁾†L_c⁽ᵏ⁾·e^{−i(Ω_k − Ω_k′)t}: the product of components k′ and k lands on the slot
    /// `pair(k′, k)` whose beat is Ω_k − Ω_k′ (the structure's, which the filler knows); `None` is a product the
    /// structure makes zero or drops (its share booked by the drop tier, `12_structure_fold.md` §3). Precondition:
    /// every component n × n, its slot < `slots`; `pair(k, k) = Some(0)`. Guarantee: per slot within γ_n·Σ|L||L| of the
    /// exact sum; the rest slot Hermitian positive semidefinite to round-off. Work: per product n³ `COMPLEX` (the
    /// adjoint product) and n² `COMPLEX` (the sum).
    pub(crate) fn decay_of(
        channels: &[Channel],
        dimension: usize,
        slots: usize,
        pair: &dyn Fn(usize, usize) -> Option<usize>,
    ) -> (Vec<Mat>, Work) {
        let n2 = dimension * dimension;
        let mut gamma: Vec<Mat> = (0..slots).map(|_| Mat { rows: dimension, cols: dimension, data: vec![C64::ZERO; n2] }).collect();
        let mut work = Work(0.0);
        for c in channels {
            for left in &c.components {
                for right in &c.components {
                    debug_assert!(left.value.rows == dimension && right.value.cols == dimension);
                    let Some(slot) = pair(left.slot, right.slot) else { continue };
                    let (product, w) = Mat::adjoint_mul(&left.value, &right.value);
                    work += w;
                    work += gamma[slot].add_scaled(C64::ONE, &product);
                }
            }
        }
        (gamma, work)
    }

    /// Sets the node's decay from its own channels and every slot's generator to H_eff − (i/2)Γ (spec §1), the
    /// products placed by `pair` as in `decay_of`: the previous Γ's −(i/2)Γ is taken back first, so a filler that
    /// changes the channels (the split's dressing, `12_structure_fold.md` §6.2) calls this again. Precondition: the
    /// generator holds H_eff − (i/2)·`decay` (zero decay on an `empty` node). Guarantee: `decay(k)` equals slot k's
    /// Σ L†L of `channels()` to round-off. Work: `decay_of`'s plus 2n² `COMPLEX` per slot, added to the node's work and
    /// returned.
    pub(crate) fn set_decay(&mut self, pair: &dyn Fn(usize, usize) -> Option<usize>) -> Work {
        let n = self.dimension;
        let (gamma, mut work) = LegacyNode::decay_of(&self.channels, n, self.slots(), pair);
        let half_i = C64::new(0.0, 0.5);
        for (slot, g) in gamma.iter().enumerate() {
            let range = self.elements_of(slot);
            let old = &self.decay[slot];
            for (k, e) in self.elements[range].iter_mut().enumerate() {
                // Ĝ += (i/2)Γ_old − (i/2)Γ_new.
                *e = e.mul_add(half_i, old.data[k] - g.data[k]);
            }
        }
        work += Work(2.0 * (n * n * self.slots()) as f64 * motion_core::COMPLEX);
        self.decay = gamma;
        self.work += work;
        work
    }

    /// n, P's states.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    /// The beat slots' values (rad/µs), the rest beat first.
    pub fn beats(&self) -> &[f64] {
        &self.beats
    }
    /// Ĝ = H_eff − (i/2)Γ on slot `slot` (rad/µs, n × n row-major) (spec §1). Owner: "节点的 Ĝ". Precondition:
    /// slot < `beats().len()`. Guarantee: its anti-Hermitian decay part is −(i/2)·`decay(slot)`. Work: none counted.
    pub fn generator(&self, slot: usize) -> &[C64] {
        &self.elements[self.elements_of(slot)]
    }
    /// ∂_i H_eff on slot `slot` (rad/µs/µm, n × n row-major), the Ehrenfest force (spec §1). Owner: "∇H". The
    /// decay's gradient is not in it. Precondition: i < 3, slot < `beats().len()`. Work: none counted.
    pub fn gradient(&self, i: usize, slot: usize) -> &[C64] {
        &self.elements[self.gradient_of(i, slot)]
    }
    /// Every channel's L_c and ∇L_c, sorted by photon class (spec §1). Owner: "L_c、∇L_c".
    pub fn channels(&self) -> &[Channel] {
        &self.channels
    }
    /// Γ = Σ_c L_c†L_c on slot `slot` (1/µs, n × n row-major), the one implementation (spec §1). Owner: "衰减
    /// Γ = ΣL†L". Precondition: slot < `beats().len()`. Guarantee: equal to slot `slot`'s Σ L_c⁽ᵏ′⁾†L_c⁽ᵏ⁾ over
    /// `channels()` to round-off; on the rest slot Hermitian positive semidefinite.
    pub fn decay(&self, slot: usize) -> &Mat {
        &self.decay[slot]
    }
    /// K_f and its first order, on explicit models' nodes only (spec §1, `14_step.md` §7).
    pub fn fast_noise(&self) -> Option<&FastNoise> {
        self.fast_noise.as_ref()
    }
    /// The readings' lift (32 × n): the shown rows of a state x on P (spec §1). Owner: "提升".
    pub fn lift(&self) -> &Mat {
        &self.lift
    }
    /// The node's strict relative deviation (x_pop, x_T), zero off the tables (spec §4). Owner: "节点偏差".
    pub fn deviation(&self) -> Deviation {
        self.deviation
    }
    /// The flat range of slot `slot`'s generator elements: [slot·n², (slot + 1)·n²). Precondition: slot <
    /// `beats().len()`.
    pub fn elements_of(&self, slot: usize) -> Range<usize> {
        debug_assert!(slot < self.slots());
        let n2 = self.dimension * self.dimension;
        slot * n2..(slot + 1) * n2
    }
    /// The channels of photon class `class` (a range into `channels()`, empty when the class has none here).
    /// Precondition: the channels sorted by class. Work: none counted.
    pub fn waves_of(&self, class: usize) -> Range<usize> {
        let lo = self.channels.partition_point(|c| c.class < class);
        let hi = self.channels.partition_point(|c| c.class <= class);
        lo..hi
    }
    /// The node's counted work (`13_node.md` §7).
    pub fn work(&self) -> Work {
        self.work
    }
}

#[cfg(test)]
mod tests;
#[cfg(any(test, feature = "testing"))]
mod testing;
