//! The node's flat layout, its pool and its buffers (spec `13_node.md` §1.1, §7, §9; `12_structure_fold.md` §8): the
//! types the table node, the point fold, the split and the step meet on. Crate-internal until the switch-over replaces
//! the old `Node` (the fold's `FoldPlan` and `NodeLayout` builder first).
//!
//! - `NodeLayout` (built by the model, B10; read-only): the beat slots, the jump components (class → axis → component,
//!   each its structural elements (b, a) and their flat start), the decay pairs, the lift's shape, the cells a node
//!   clears. A node holds an `Arc` of it; nothing of the layout is copied per node.
//! - `Node`: elements `[values of slots 0..S][gradient x slots][y][z]`, n × n row-major each; `decay` `[S·n²]`,
//!   written once by Σ L†L; `jump`, `jump_grad` flat over the components' elements; `lift` `[n_Q·n·(1 + 3)]`, only
//!   on a reading step.
//! - The pool (`NodeRef`): per thread and model a `Vec<Box<Node>>`; a node is taken (or cloned from the template when
//!   the pool is empty) and given back when its `NodeRef` drops. In steady state making a node allocates nothing.

use crate::node::Class;
use crate::structure::Beat;
use motion_core::{Vec3, Work, C64, COMPLEX, MOVED};
use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut, Range};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// What a node is made with (spec §1): the lift only on a reading step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Making {
    pub lift: bool,
}

/// One component of a photon class (spec 12 §8 `classes`).
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentLayout {
    /// Its emission axis (spherical â).
    pub axis: u8,
    /// Its beat slot.
    pub slot: u32,
    /// The channel's reference beat (into `NodeLayout::beats`).
    pub reference: u32,
    /// Its range in the node's flat jump elements.
    pub start: u32,
    pub end: u32,
    /// Per element (b, a), indices into P, in the order they lie in `Node::jump`.
    pub entries: Vec<(u16, u16)>,
    /// Per element its plane wave's wave vector (1/µm).
    pub waves: Vec<Vec3>,
}

/// One photon class with its components (spec 12 §8 `classes`).
#[derive(Clone, Debug, PartialEq)]
pub struct ClassLayout {
    pub class: Class,
    pub components: Vec<ComponentLayout>,
}

/// One decay product ℓ_l†ℓ_r's pair of components of one channel and the slots it lands on (spec 12 §8): `forward` the
/// slot of beat_r − beat_l for ℓ_l†ℓ_r, `backward` that of its opposite for ℓ_r†ℓ_l (l ≠ r); None where that beat has
/// no slot (structurally zero or dropped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecayPair {
    /// (class, component) of ℓ_l and ℓ_r.
    pub left: (u32, u32),
    pub right: (u32, u32),
    pub forward: Option<u32>,
    pub backward: Option<u32>,
}

/// One lift group (spec 12 §8 `lift_groups`): its key and slow beat, Q × P flat.
#[derive(Clone, Debug, PartialEq)]
pub struct LiftGroup {
    pub key: Vec<i32>,
    pub beat: u32,
    /// Its Q rows (model states).
    pub rows: Vec<u32>,
}

/// The split's pre-laid targets (spec 12 §6.2).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitLayout {
    /// Per folded beat k: its slot and the flat positions P_k of its between-parts elements (b, a).
    pub folded: Vec<(u32, Vec<(u16, u16)>)>,
    /// Per product (k, k′): the slot κ(k, k′) it lands on.
    pub products: Vec<(u32, u32, u32)>,
    /// Per dressing (component slot m, k): the slot it lands on.
    pub dressings: Vec<(u32, u32, u32)>,
}

/// The node layout (spec 12 §8), made by the model (B10; the drop re-lays it, B11–B12); the one definition.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct NodeLayout {
    /// n = |P|.
    pub n: usize,
    /// The node's beats, the rest beat first: S slots.
    pub beats: Vec<Beat>,
    /// The photon classes, each its components (class → axis → component).
    pub classes: Vec<ClassLayout>,
    /// Σ jump elements over every component.
    pub jump_elements: u32,
    pub decay_pairs: Vec<DecayPair>,
    pub lift_groups: Vec<LiftGroup>,
    /// n_Q, the lift's rows.
    pub n_q: usize,
    pub split: Option<SplitLayout>,
    /// The flat indices into `elements` a node of this run writes (generator and gradient cells, θ and decay cells, the
    /// split's new cells), cleared before each node; the decay and the jump elements are cleared whole.
    pub clears: Vec<u32>,
    /// The lift's cells (cleared on read-out steps only).
    pub lift_clears: Vec<u32>,
}

/// A node (spec §1.1).
#[derive(Clone, Debug)]
pub struct Node {
    pub r: Vec3,
    pub kappa: Vec3,
    pub t: f64,
    pub(crate) layout: Arc<NodeLayout>,
    /// [values of slots 0..S][∂_x slots][∂_y][∂_z], n × n row-major each.
    pub(crate) elements: Vec<C64>,
    /// Γ per slot, n × n each: written once by Σ L†L.
    pub(crate) decay: Vec<C64>,
    pub(crate) jump: Vec<C64>,
    pub(crate) jump_grad: Vec<[C64; 3]>,
    /// The lift: [n_Q·n values][3 axes of n_Q·n gradients]; empty unless made with the lift.
    pub(crate) lift: Vec<C64>,
    /// (x_pop, x_T).
    pub(crate) deviation: [f64; 2],
    pub(crate) work: Work,
}

impl Node {
    /// The layout's template: every cell zero (spec 12 §8 `Node::template`). Work: none counted (once per pool node).
    pub fn template(layout: &Arc<NodeLayout>) -> Node {
        let (n, s) = (layout.n, layout.beats.len());
        Node {
            r: [0.0; 3],
            kappa: [0.0; 3],
            t: 0.0,
            layout: layout.clone(),
            elements: vec![C64::ZERO; 4 * s * n * n],
            decay: vec![C64::ZERO; s * n * n],
            jump: vec![C64::ZERO; layout.jump_elements as usize],
            jump_grad: vec![[C64::ZERO; 3]; layout.jump_elements as usize],
            lift: Vec::new(),
            deviation: [0.0; 2],
            work: Work(0.0),
        }
    }

    /// Ready for a new point: the run's cells cleared, the jumps cleared, the lift sized for `making` (zeroed) or
    /// emptied, the deviation and work zero. Work: `MOVED` per cleared cell.
    pub(crate) fn start(&mut self, r: Vec3, kappa: Vec3, t: f64, making: Making) -> Work {
        (self.r, self.kappa, self.t) = (r, kappa, t);
        for &c in &self.layout.clears {
            self.elements[c as usize] = C64::ZERO;
        }
        self.decay.iter_mut().for_each(|z| *z = C64::ZERO);
        self.jump.iter_mut().for_each(|z| *z = C64::ZERO);
        self.jump_grad.iter_mut().for_each(|g| *g = [C64::ZERO; 3]);
        let lift_len = if making.lift { 4 * self.layout.n_q * self.layout.n } else { 0 };
        self.lift.clear();
        self.lift.resize(lift_len, C64::ZERO);
        self.deviation = [0.0; 2];
        self.work = Work(0.0);
        Work(MOVED * (self.layout.clears.len() + self.decay.len() + 2 * self.jump.len() + lift_len) as f64)
    }

    /// n, P's states.
    pub fn dimension(&self) -> usize {
        self.layout.n
    }
    /// The beat slots (borrowed from the layout), the rest beat first.
    pub fn beats(&self) -> &[Beat] {
        &self.layout.beats
    }
    /// S, the slots.
    pub fn slots(&self) -> usize {
        self.layout.beats.len()
    }
    /// The flat range of slot `slot`'s values: [slot·n², (slot + 1)·n²).
    pub fn elements_of(&self, slot: usize) -> Range<usize> {
        let n2 = self.layout.n * self.layout.n;
        slot * n2..(slot + 1) * n2
    }
    /// Ĝ = H_eff − (i/2)Γ on slot `slot` (rad/µs, n × n row-major).
    pub fn generator(&self, slot: usize) -> &[C64] {
        &self.elements[self.elements_of(slot)]
    }
    /// ∂_i H_eff on slot `slot` (rad/µs/µm, n × n row-major); its decay's gradient is no conservative force.
    pub fn gradient(&self, i: usize, slot: usize) -> &[C64] {
        let n2 = self.layout.n * self.layout.n;
        let at = ((1 + i) * self.slots() + slot) * n2;
        &self.elements[at..at + n2]
    }
    /// Γ on slot `slot` (1/µs, n × n row-major), Σ L†L of the components.
    pub fn decay(&self, slot: usize) -> &[C64] {
        &self.decay[self.elements_of(slot)]
    }
    /// The photon classes with their components (the layout's).
    pub fn classes(&self) -> &[ClassLayout] {
        &self.layout.classes
    }
    /// Component `k` of class `class`: its layout and its elements' values and gradients, in its `entries` order.
    pub fn component(&self, class: usize, k: usize) -> (&ComponentLayout, &[C64], &[[C64; 3]]) {
        let c = &self.layout.classes[class].components[k];
        let range = c.start as usize..c.end as usize;
        (c, &self.jump[range.clone()], &self.jump_grad[range])
    }
    /// The lift (n_Q × n row-major) and its three gradients, none unless the node was made with the lift.
    pub fn lift(&self) -> Option<(&[C64], [&[C64]; 3])> {
        if self.lift.is_empty() {
            return None;
        }
        let q = self.layout.n_q * self.layout.n;
        Some((&self.lift[..q], [&self.lift[q..2 * q], &self.lift[2 * q..3 * q], &self.lift[3 * q..4 * q]]))
    }
    /// (x_pop, x_T), the node's strict relative deviation (spec §4).
    pub fn deviation(&self) -> [f64; 2] {
        self.deviation
    }
    /// The node's counted work.
    pub fn work(&self) -> Work {
        self.work
    }

    /// Γ = Σ_c L_c†L_c into `decay` per the layout's decay pairs (ℓ_l†ℓ_r on `forward`, ℓ_r†ℓ_l on `backward`), and
    /// every slot's generator less (i/2)Γ (spec §1: the one implementation, once per node). Precondition: `decay`
    /// cleared since the node started (`start`). Work: one `COMPLEX` per element pair sharing a row, plus n² `COMPLEX` per
    /// slot.
    pub(crate) fn finish_decay(&mut self) -> Work {
        let n = self.layout.n;
        let layout = self.layout.clone();
        let mut count = 0usize;
        for pair in &layout.decay_pairs {
            let l = &layout.classes[pair.left.0 as usize].components[pair.left.1 as usize];
            let r = &layout.classes[pair.right.0 as usize].components[pair.right.1 as usize];
            let same = pair.left == pair.right;
            for (il, &(bl, al)) in l.entries.iter().enumerate() {
                let x = self.jump[l.start as usize + il];
                for (ir, &(br, ar)) in r.entries.iter().enumerate() {
                    if br != bl {
                        continue;
                    }
                    let y = self.jump[r.start as usize + ir];
                    if let Some(slot) = pair.forward {
                        self.decay[slot as usize * n * n + al as usize * n + ar as usize] += x.conj() * y;
                        count += 1;
                    }
                    if !same {
                        if let Some(slot) = pair.backward {
                            self.decay[slot as usize * n * n + ar as usize * n + al as usize] += y.conj() * x;
                            count += 1;
                        }
                    }
                }
            }
        }
        let half_i = C64::new(0.0, 0.5);
        let slots = self.slots();
        for slot in 0..slots {
            let range = self.elements_of(slot);
            for (k, e) in range.enumerate() {
                self.elements[e] -= half_i * self.decay[slot * n * n + k];
            }
        }
        let w = Work(COMPLEX * (count + slots * n * n) as f64);
        self.work += w;
        w
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The pool and the buffers (spec §9).

/// A model's number for the per-thread buffers (`NodeBuffers`).
static MODELS: AtomicU64 = AtomicU64::new(1);

/// A fresh model number (the model takes one when it is built).
pub(crate) fn next_model() -> u64 {
    MODELS.fetch_add(1, Ordering::Relaxed)
}

/// Per thread and model (spec §9): the node pool and the scratch of the table node and of the point fold. Sized by the
/// model's structure the first time, never shrunk.
#[derive(Default)]
pub struct NodeBuffers {
    pool: Vec<Box<Node>>,
    /// The table node's scratch (`tables`), made on first use.
    pub(crate) table: Option<Box<dyn Any>>,
    /// The point fold's `FoldScratch` (`fold`), made on first use.
    pub(crate) fold: Option<Box<dyn Any>>,
}

thread_local! {
    static BUFFERS: RefCell<HashMap<u64, NodeBuffers>> = RefCell::new(HashMap::new());
}

/// Runs `f` on this thread's buffers of model `model`. Precondition: `f` makes no nested call for the same thread.
pub(crate) fn with_buffers<R>(model: u64, f: impl FnOnce(&mut NodeBuffers) -> R) -> R {
    BUFFERS.with(|b| f(b.borrow_mut().entry(model).or_default()))
}

/// Clears this thread's buffers of model `model` (the model's drop).
pub(crate) fn forget_buffers(model: u64) {
    let _ = BUFFERS.try_with(|b| b.borrow_mut().remove(&model));
}

/// A node from this thread's pool of `model` (or the template cloned where the pool is empty).
pub(crate) fn take_node(model: u64, layout: &Arc<NodeLayout>) -> NodeRef {
    let node = with_buffers(model, |b| b.pool.pop()).unwrap_or_else(|| Box::new(Node::template(layout)));
    NodeRef { model, node: Some(node) }
}

/// A pool node's handle (spec §7): dereferences to the node, gives it back to the dropping thread's pool.
pub struct NodeRef {
    model: u64,
    node: Option<Box<Node>>,
}

impl Deref for NodeRef {
    type Target = Node;
    fn deref(&self) -> &Node {
        self.node.as_ref().expect("a live node")
    }
}

impl DerefMut for NodeRef {
    fn deref_mut(&mut self) -> &mut Node {
        self.node.as_mut().expect("a live node")
    }
}

impl Drop for NodeRef {
    fn drop(&mut self) {
        if let Some(node) = self.node.take() {
            let model = self.model;
            let _ = BUFFERS.try_with(|b| b.borrow_mut().entry(model).or_default().pool.push(node));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Arc<NodeLayout> {
        let rest = Beat { coordinates: vec![0], value: 0.0 };
        let up = Beat { coordinates: vec![1], value: 2.0 };
        let comp = |slot: u32, start: u32, entries: Vec<(u16, u16)>| ComponentLayout { axis: 0, slot, reference: 0, start, end: start + entries.len() as u32, waves: vec![[0.0; 3]; entries.len()], entries };
        let class = Class { wave_number: 1.0, spread: 0.0, absorbed: 0.0 };
        let classes = vec![ClassLayout { class, components: vec![comp(0, 0, vec![(0, 0), (0, 1)]), comp(1, 2, vec![(0, 1)])] }];
        let pairs = vec![
            DecayPair { left: (0, 0), right: (0, 0), forward: Some(0), backward: Some(0) },
            DecayPair { left: (0, 1), right: (0, 1), forward: Some(0), backward: Some(0) },
            DecayPair { left: (0, 0), right: (0, 1), forward: Some(1), backward: None },
        ];
        Arc::new(NodeLayout { n: 2, beats: vec![rest, up], classes, jump_elements: 3, decay_pairs: pairs, lift_groups: Vec::new(), n_q: 1, split: None, clears: (0..32).collect(), lift_clears: Vec::new() })
    }

    /// The flat layout's accessors read their ranges; the lift only with `Making { lift: true }`.
    #[test]
    fn flat_node_layout_accessors() {
        let l = layout();
        let mut node = Node::template(&l);
        assert_eq!(node.elements.len(), 4 * 2 * 4);
        for (k, e) in node.elements.iter_mut().enumerate() {
            *e = C64::new(k as f64, 0.0);
        }
        assert_eq!(node.generator(1)[0], C64::new(4.0, 0.0));
        assert_eq!(node.gradient(0, 0)[0], C64::new(8.0, 0.0));
        assert_eq!(node.gradient(2, 1)[3], C64::new(31.0, 0.0));
        assert_eq!(node.classes()[0].components.len(), 2);
        assert_eq!(node.component(0, 1).1.len(), 1);
        node.start([1.0; 3], [0.0; 3], 0.5, Making { lift: true });
        assert!(node.elements.iter().all(|z| *z == C64::ZERO));
        assert_eq!(node.lift().unwrap().0.len(), 2);
        node.start([1.0; 3], [0.0; 3], 0.5, Making::default());
        assert!(node.lift().is_none());
    }

    /// Γ is Σ L†L over the decay pairs on their slots, the generator less (i/2)Γ.
    #[test]
    fn flat_node_decay_from_components() {
        let l = layout();
        let mut node = Node::template(&l);
        node.start([0.0; 3], [0.0; 3], 0.0, Making::default());
        node.jump = vec![C64::new(1.0, 0.5), C64::new(-0.5, 2.0), C64::new(0.3, -0.1)];
        node.finish_decay();
        let (a, b, c) = (node.jump[0], node.jump[1], node.jump[2]);
        // Rest slot: component 0 ⊗ 0 at (a, a') over row b = 0, plus component 1 ⊗ 1.
        let rest = node.decay(0);
        assert_eq!(rest[0], a.conj() * a);
        assert_eq!(rest[1], a.conj() * b);
        assert_eq!(rest[2], b.conj() * a);
        assert_eq!(rest[3], b.conj() * b + c.conj() * c);
        // Slot 1: ℓ_0†ℓ_1 (forward); its opposite has no slot.
        assert_eq!(node.decay(1)[1], a.conj() * c);
        assert_eq!(node.decay(1)[3], b.conj() * c);
        assert_eq!(node.generator(0)[3], C64::new(0.0, -0.5) * rest[3]);
    }

    /// A node taken from the pool goes back when its handle drops, and the next take reuses it.
    #[test]
    fn flat_node_pool_reuses() {
        let l = layout();
        let model = next_model();
        let first = take_node(model, &l);
        let at = &*first as *const Node;
        drop(first);
        let again = take_node(model, &l);
        assert_eq!(&*again as *const Node, at);
        drop(again);
        forget_buffers(model);
    }
}
