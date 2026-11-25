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
//! **The decay** Γ = Σ_c L_c†L_c, implemented here alone; the hazard and the photons use the same L. The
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
use std::ops::Range;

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

/// One channel's value and gradient at a node (spec §1).
#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    /// The photon class (an index into `Model::classes`).
    pub class: usize,
    /// The emission axis a (0, 1, 2 for x, y, z).
    pub axis: usize,
    /// L_c (1/√µs, n × n row-major on P).
    pub value: Mat,
    /// ∂_i L_c (1/√µs/µm), i the lab axis.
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
pub struct Node {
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
    /// Γ = Σ_c L_c†L_c (n × n).
    pub(crate) decay: Mat,
    pub(crate) channels: Vec<Channel>,
    pub(crate) fast_noise: Option<FastNoise>,
    /// The lift (32 × n).
    pub(crate) lift: Mat,
    pub(crate) deviation: Deviation,
    pub(crate) work: Work,
}

impl Node {
    /// n, P's states.
    pub fn dimension(&self) -> usize {
        todo!()
    }
    /// The beat slots' values (rad/µs), the rest beat first.
    pub fn beats(&self) -> &[f64] {
        todo!()
    }
    /// Ĝ = H_eff − (i/2)Γ on slot `slot` (rad/µs, n × n row-major) (spec §1). Owner: "节点的 Ĝ".
    pub fn generator(&self, slot: usize) -> &[C64] {
        todo!()
    }
    /// ∂_i H_eff on slot `slot` (rad/µs/µm, n × n row-major), the Ehrenfest force (spec §1). Owner: "∇H".
    pub fn gradient(&self, i: usize, slot: usize) -> &[C64] {
        todo!()
    }
    /// Every channel's L_c and ∇L_c (spec §1). Owner: "L_c、∇L_c".
    pub fn channels(&self) -> &[Channel] {
        todo!()
    }
    /// Γ = Σ_c L_c†L_c (1/µs, n × n), the one implementation (spec §1). Owner: "衰减 Γ = ΣL†L". Guarantee: equal to
    /// Σ L†L of `channels()` to round-off.
    pub fn decay(&self) -> &Mat {
        todo!()
    }
    /// K_f and its first order, on explicit models' nodes only (spec §1, `14_step.md` §7).
    pub fn fast_noise(&self) -> Option<&FastNoise> {
        todo!()
    }
    /// The readings' lift (32 × n): the shown rows of a state x on P (spec §1). Owner: "提升".
    pub fn lift(&self) -> &Mat {
        todo!()
    }
    /// The node's strict relative deviation (x_pop, x_T), zero off the tables (spec §4). Owner: "节点偏差".
    pub fn deviation(&self) -> Deviation {
        todo!()
    }
    /// The flat range of slot `slot`'s generator elements.
    pub fn elements_of(&self, slot: usize) -> Range<usize> {
        todo!()
    }
    /// The channels of photon class `class` (a range into `channels()`).
    pub fn waves_of(&self, class: usize) -> Range<usize> {
        todo!()
    }
    /// The node's counted work (`13_node.md` §7).
    pub fn work(&self) -> Work {
        todo!()
    }
}
