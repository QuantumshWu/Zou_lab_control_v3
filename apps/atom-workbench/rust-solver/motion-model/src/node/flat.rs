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

/// What a node is made with (spec §1): the lift only on a reading step; the probes (`Probes`) only where a reader
/// wants them, part by part (`Probing`: the step's explicit nodes the force, the selection's reading nodes the force
/// and the diffusion).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Making {
    pub lift: bool,
    pub probes: Probing,
}

/// Which parts of the probes a node makes (【判定 第十二轮】): each part only where asked, the decay pass's sums cut
/// to them; a part not made is empty in `Probes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Probing {
    /// `Probes::force`, F_tot per axis.
    pub force: bool,
    /// `Probes::gradient`, the absorbed recoil's D.
    pub gradient: bool,
    /// `Probes::emission`, the emitted recoil's D.
    pub emission: bool,
}

impl Probing {
    /// None of the probes.
    pub const NONE: Probing = Probing { force: false, gradient: false, emission: false };
    /// Every part (D_loc = emission + gradient, `Probes::diffusion`, with the force).
    pub const ALL: Probing = Probing { force: true, gradient: true, emission: true };
    /// The force alone (the step's explicit nodes, K_f).
    pub const FORCE: Probing = Probing { force: true, gradient: false, emission: false };
    /// Whether any part is made.
    pub fn any(self) -> bool {
        self.force || self.gradient || self.emission
    }
}

/// The node's probes per lab axis a and beat slot (spec `17_select.md` §2.3), n × n row-major each, slots one after
/// another ([S·n²] per axis), made once per node where `Making::probes`:
/// - `force[a]` = F_tot,a = −∂_aH_eff − (i/2)Σ_c (L_c†∂_aL_c − ∂_aL_c†L_c), the force probe with the channels' gradients
///   (the Lindbladian's adjoint on p = −i∂: F = −∂H the force, the channels' part the absorbed momentum; 17 §2.3);
/// - `emission[ab]` = ½Σ_c k_c²·⟨n_a n_b⟩_c·L_c†L_c (1/µm²/µs): the emitted recoil by the class's wave number and its
///   axis's dipole pattern (`NodeLayout::patterns`);
/// - `gradient[ab]` = ½Σ_c sym(∂_aL_c†∂_bL_c) = ¼Σ_c (∂_aL_c†∂_bL_c + ∂_bL_c†∂_aL_c): the absorbed recoil, from the
///   channels' gradients (∂L_c holds the absorbed light's wave vector).
///
/// Both are diffusion coefficients D, half the momentum's second-moment rate (that rate is 2D): one photon emitted at
/// rate Γ adds Γk² to the second moment, Γk²/2 to emission's trace. Both are symmetric 3 × 3 tensors on the lab axes,
/// six parts each in the order xx, yy, zz, xy, xz, yz (`tensor_index`). D_loc,ab = emission[ab] + gradient[ab]
/// (`diffusion`); the step reads `gradient` alone (its jumps carry the emitted
/// recoil), the selection the diagonal of the sum. The explicit model's K_f is the step's. Each product of two
/// components lands on the slot of their decay pair.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Probes {
    pub force: [Vec<C64>; 3],
    pub emission: [Vec<C64>; 6],
    pub gradient: [Vec<C64>; 6],
}

/// The part of the lab-axis pair (a, b) in a symmetric tensor's six: xx, yy, zz, xy, xz, yz.
thread_local! {
    /// LIMIT-K round 6 (item 3): the selection reads D_loc,aa alone; on this thread the decay pass then sums the three
    /// diagonal parts of the emission and the gradient only (the off-diagonal ones are left as they were).
    static DIAG_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// LIMIT-K round 7 (item 5): the states whose probe sums the selection reads (its sector's block); empty: all.
    static PROBE_ON: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// LIMIT-K round 7 (item 5): `f` with the decay pass summing the probes (force, emission, gradient) only on the places
/// (a, b) with both states in `on` (the decay Γ itself on every place: the generator holds it).
pub fn with_probe_states<R>(on: &[bool], f: impl FnOnce() -> R) -> R {
    PROBE_ON.with(|c| {
        let mut v = c.borrow_mut();
        v.clear();
        v.extend_from_slice(on);
    });
    let r = f();
    PROBE_ON.with(|c| c.borrow_mut().clear());
    r
}

/// LIMIT-K round 6 (item 3): `f` with the decay pass summing D_loc's diagonal parts alone on this thread.
pub fn with_diag_probes<R>(f: impl FnOnce() -> R) -> R {
    let before = DIAG_ONLY.with(|c| c.replace(true));
    let r = f();
    DIAG_ONLY.with(|c| c.set(before));
    r
}

pub fn tensor_index(a: usize, b: usize) -> usize {
    match (a.min(b), a.max(b)) {
        (0, 0) => 0,
        (1, 1) => 1,
        (2, 2) => 2,
        (0, 1) => 3,
        (0, 2) => 4,
        _ => 5,
    }
}

/// The lab-axis pairs of the six parts.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

impl Probes {
    /// D_loc,ab = emission[ab] + gradient[ab] on slot `slot` (n × n row-major), into `out`. Work: n² `MOVED`.
    pub fn diffusion(&self, a: usize, b: usize, slot: usize, n: usize, out: &mut Vec<C64>) {
        let k = tensor_index(a, b);
        let range = slot * n * n..(slot + 1) * n * n;
        out.clear();
        out.extend(self.emission[k][range.clone()].iter().zip(&self.gradient[k][range]).map(|(e, g)| *e + *g));
    }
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
}

/// One photon class with its components (spec 12 §8 `classes`).
#[derive(Clone, Debug, PartialEq)]
pub struct ClassLayout {
    pub class: Class,
    pub components: Vec<ComponentLayout>,
}

/// One decay product ℓ_l†ℓ_r of two components of one channel, as an ordered pair (spec 12 §8): the slot of
/// beat_r − beat_l it falls on, none where that beat has no slot (structurally zero or dropped). Both orders of two
/// components are two pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecayPair {
    /// (class, component) of ℓ_l and ℓ_r.
    pub left: (u32, u32),
    pub right: (u32, u32),
    pub slot: Option<u32>,
}

/// The node layout (spec 12 §8), made by the model (B10; the drop re-lays it, B11–B12); the one definition. The split's
/// pre-laid targets are the split's own (`split.rs`); the lift's targets lie per element in the fold plan's tables.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct NodeLayout {
    /// n = |P|.
    pub n: usize,
    /// The node's beats, the rest beat first: S slots.
    pub beats: Vec<Beat>,
    /// The photon classes, each its components (class → axis → component).
    pub classes: Vec<ClassLayout>,
    /// Σ jump elements over every component.
    pub jump_len: usize,
    pub decay_pairs: Vec<DecayPair>,
    /// n_Q, the lift's rows.
    pub n_q: usize,
    /// Per emission axis (`ComponentLayout::axis`) the second moments ⟨n_a n_b⟩ of its dipole pattern on the lab axes
    /// (B10): the emitted recoil's share along each axis (`Probes`). Empty: the probes cannot be made.
    pub patterns: Vec<[[f64; 3]; 3]>,
    /// The flat indices into `elements` a node of this run writes (generator and gradient cells, θ and decay cells, the
    /// split's new cells), cleared before each node; the decay, the jump elements and the lift are cleared whole.
    pub clears: Vec<u32>,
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
    /// The lift's tail at its own terms: a bound on each lift element's truncation (absolute), zero without the lift
    /// or off the tables (`lift_tail`).
    pub(crate) lift_tail: f64,
    pub(crate) work: Work,
    /// The probes: allocated once, `probes_made` where this node made them.
    pub(crate) probes: Probes,
    pub(crate) probes_made: Probing,
    /// The decay's row lists (`finish_decay`): per row its first entry of the right component, per entry the next.
    rows: Vec<u32>,
    /// The probes' sums per cell while the decay pass runs, the fifteen parts side by side ([force 3 | emission 6 |
    /// gradient 6]): one cell's parts in four cache lines, laid out into `probes` at the pass's end.
    probe_sums: Vec<[C64; 15]>,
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
            jump: vec![C64::ZERO; layout.jump_len],
            jump_grad: vec![[C64::ZERO; 3]; layout.jump_len],
            lift: Vec::new(),
            deviation: [0.0; 2],
            lift_tail: 0.0,
            work: Work(0.0),
            probes: Probes::default(),
            probes_made: Probing::NONE,
            rows: Vec::new(),
            probe_sums: Vec::new(),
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
        self.lift_tail = 0.0;
        self.work = Work(0.0);
        self.probes_made = making.probes;
        let cells = self.decay.len();
        let len = |made: bool| if made { cells } else { 0 };
        let (lf, lg, le) = (len(making.probes.force), len(making.probes.gradient), len(making.probes.emission));
        // LIMIT-M8 (item 3, ZLC_M8PROBE): where the probe sums are taken on a block (`with_probe_states`), the decay
        // pass writes the block's places alone and nothing reads the others: the arrays kept at their length, not
        // cleared (module text of `finish_decay`'s block branch).
        let blockwise = m8probe() && PROBE_ON.with(|c| c.borrow().len() == self.layout.n);
        for (vs, l) in [(&mut self.probes.force[..], lf), (&mut self.probes.gradient[..], lg), (&mut self.probes.emission[..], le)] {
            for v in vs.iter_mut() {
                if blockwise && v.len() == l {
                    continue;
                }
                v.clear();
                v.resize(l, C64::ZERO);
            }
        }
        Work(MOVED * (self.layout.clears.len() + self.decay.len() + 2 * self.jump.len() + lift_len + 3 * lf + 6 * (lg + le)) as f64)
    }

    /// n, P's states.
    pub fn dimension(&self) -> usize {
        self.layout.n
    }
    /// The beat slots (borrowed from the layout), the rest beat first.
    pub fn beats(&self) -> &[Beat] {
        &self.layout.beats
    }
    /// LIMIT-K round 5 research: the layout (the decay pairs, the patterns) for the selection's composition at t.
    pub fn layout_of(&self) -> &NodeLayout {
        &self.layout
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
    /// LIMIT F round 24: all jump elements and their gradients, flat.
    pub fn jumps(&self) -> (&[C64], &[[C64; 3]]) {
        (&self.jump, &self.jump_grad)
    }
    /// Component `k` of class `class`: its layout and its elements' values and gradients, in its `entries` order.
    pub fn component(&self, class: usize, k: usize) -> (&ComponentLayout, &[C64], &[[C64; 3]]) {
        let c = &self.layout.classes[class].components[k];
        let range = c.start as usize..c.end as usize;
        (c, &self.jump[range.clone()], &self.jump_grad[range])
    }
    /// The channels' absorbed-recoil second moment on a state, Re⟨x|Σ_k e_k·gradient[ab]_k|x⟩/‖x‖² (`Probes::gradient`
    /// composed at the slots' phases `phases` and read on x), without the probes: per component its ∂_aℓ·x (n per
    /// axis), then per decay pair with a slot ¼Σ_b (conj(∂_aℓ_l x)_b (∂_bℓ_r x)_b + conj(∂_bℓ_l x)_b (∂_aℓ_r x)_b) at
    /// its slot's phase -- the probes' sum in another order (equal to rounding). The node need not be made with the
    /// probes. Work: per entry 3 `COMPLEX`, per pair 18n `COMPLEX`.
    pub fn gradient_moment(&self, phases: &[C64], x: &[C64]) -> ([[f64; 3]; 3], Work) {
        let n = self.layout.n;
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        // Per component (in the classes' order) its ∂_aℓ·x, [component][axis][row] in one buffer.
        let comps: usize = self.layout.classes.iter().map(|c| c.components.len()).sum();
        let mut u = vec![C64::ZERO; comps * 3 * n];
        let mut first = Vec::with_capacity(self.layout.classes.len());
        let (mut at, mut entries) = (0usize, 0usize);
        for class in &self.layout.classes {
            first.push(at);
            for c in &class.components {
                let v = &mut u[at * 3 * n..(at + 1) * 3 * n];
                for (e, &(b, a)) in c.entries.iter().enumerate() {
                    let (g, xa) = (self.jump_grad[c.start as usize + e], x[a as usize]);
                    for i in 0..3 {
                        v[i * n + b as usize] += g[i] * xa;
                    }
                }
                entries += c.entries.len();
                at += 1;
            }
        }
        let mut m = [[C64::ZERO; 3]; 3];
        let mut pairs = 0usize;
        for pair in &self.layout.decay_pairs {
            let Some(slot) = pair.slot else { continue };
            let (li, ri) = (first[pair.left.0 as usize] + pair.left.1 as usize, first[pair.right.0 as usize] + pair.right.1 as usize);
            let (l, r) = (&u[li * 3 * n..(li + 1) * 3 * n], &u[ri * 3 * n..(ri + 1) * 3 * n]);
            let ph = phases[slot as usize];
            for a in 0..3 {
                for b in a..3 {
                    let (la, lb, ra, rb) = (&l[a * n..(a + 1) * n], &l[b * n..(b + 1) * n], &r[a * n..(a + 1) * n], &r[b * n..(b + 1) * n]);
                    let mut sum = C64::ZERO;
                    for row in 0..n {
                        sum += la[row].conj() * rb[row] + lb[row].conj() * ra[row];
                    }
                    m[a][b] += ph * sum * 0.25;
                }
            }
            pairs += 1;
        }
        let mut out = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in a..3 {
                out[a][b] = m[a][b].re / norm;
                out[b][a] = out[a][b];
            }
        }
        (out, Work(COMPLEX * (3 * entries + 18 * n * pairs) as f64))
    }
    /// The force on a state, Re⟨x|F_tot,a|x⟩/‖x‖² per lab axis (`Probes::force` composed at the slots' phases `phases`
    /// and read on x, the same sign), without the probes: −Σ_k e_k⟨x|∂_aH_k|x⟩, and per decay pair with a slot
    /// −(i/2)·e_slot·Σ_b (conj(ℓ_l x)_b (∂_aℓ_r x)_b − conj(∂_aℓ_l x)_b (ℓ_r x)_b) -- the probes' sum in another order
    /// (equal to rounding). The node need not be made with the probes. Work: 3S·n² + 4 per entry, 6n per pair, `COMPLEX`.
    pub fn force_moment(&self, phases: &[C64], x: &[C64]) -> ([f64; 3], Work) {
        let n = self.layout.n;
        let slots = self.slots();
        let sn2 = slots * n * n;
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let mut f = [C64::ZERO; 3];
        // The conservative part: −Σ_k e_k⟨x|∂_aH_k|x⟩.
        for a in 0..3 {
            for (k, ph) in phases.iter().enumerate().take(slots) {
                let g = &self.elements[(1 + a) * sn2 + k * n * n..(1 + a) * sn2 + (k + 1) * n * n];
                let mut sum = C64::ZERO;
                for i in 0..n {
                    let mut row = C64::ZERO;
                    for j in 0..n {
                        row += g[i * n + j] * x[j];
                    }
                    sum += x[i].conj() * row;
                }
                f[a] -= *ph * sum;
            }
        }
        // Per component (in the classes' order) its ℓ·x and ∂_aℓ·x, [component][value | axis 0..3][row].
        let comps: usize = self.layout.classes.iter().map(|c| c.components.len()).sum();
        let mut u = vec![C64::ZERO; comps * 4 * n];
        let mut first = Vec::with_capacity(self.layout.classes.len());
        let (mut at, mut entries) = (0usize, 0usize);
        for class in &self.layout.classes {
            first.push(at);
            for c in &class.components {
                let v = &mut u[at * 4 * n..(at + 1) * 4 * n];
                for (e, &(b, a)) in c.entries.iter().enumerate() {
                    let (l, g, xa) = (self.jump[c.start as usize + e], self.jump_grad[c.start as usize + e], x[a as usize]);
                    v[b as usize] += l * xa;
                    for i in 0..3 {
                        v[(1 + i) * n + b as usize] += g[i] * xa;
                    }
                }
                entries += c.entries.len();
                at += 1;
            }
        }
        let half_i = C64::new(0.0, 0.5);
        let mut pairs = 0usize;
        for pair in &self.layout.decay_pairs {
            let Some(slot) = pair.slot else { continue };
            let (li, ri) = (first[pair.left.0 as usize] + pair.left.1 as usize, first[pair.right.0 as usize] + pair.right.1 as usize);
            let (l, r) = (&u[li * 4 * n..(li + 1) * 4 * n], &u[ri * 4 * n..(ri + 1) * 4 * n]);
            let ph = phases[slot as usize];
            for a in 0..3 {
                let (la, ra) = (&l[(1 + a) * n..(2 + a) * n], &r[(1 + a) * n..(2 + a) * n]);
                let mut sum = C64::ZERO;
                for row in 0..n {
                    sum += l[row].conj() * ra[row] - la[row].conj() * r[row];
                }
                f[a] -= half_i * ph * sum;
            }
            pairs += 1;
        }
        (f.map(|z| z.re / norm), Work(COMPLEX * (3 * sn2 + 4 * entries + 6 * n * pairs) as f64))
    }
    /// The lift (n_Q × n row-major) and its three gradients, none unless the node was made with the lift.
    pub fn lift(&self) -> Option<(&[C64], [&[C64]; 3])> {
        if self.lift.is_empty() {
            return None;
        }
        let q = self.layout.n_q * self.layout.n;
        Some((&self.lift[..q], [&self.lift[q..2 * q], &self.lift[2 * q..3 * q], &self.lift[3 * q..4 * q]]))
    }
    /// The channels as dense matrices (a view made on call): per (class, emission axis) one `Channel`, its components
    /// by slot with their values and gradients n × n. For readers that need whole matrices (the exact fold's sector);
    /// the step reads the sparse components (`component`). Work: none counted (a copy).
    pub fn channels(&self) -> Vec<crate::node::Channel> {
        use crate::node::{Channel, ChannelPart};
        use motion_core::Mat;
        let n = self.layout.n;
        let zero = || Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
        let mut out: Vec<Channel> = Vec::new();
        for (ci, class) in self.layout.classes.iter().enumerate() {
            for c in &class.components {
                let at = match out.iter().position(|ch| ch.class == ci && ch.axis == c.axis as usize) {
                    Some(i) => i,
                    None => {
                        out.push(Channel { class: ci, axis: c.axis as usize, components: Vec::new() });
                        out.len() - 1
                    }
                };
                let mut part = ChannelPart { slot: c.slot as usize, value: zero(), gradient: [zero(), zero(), zero()] };
                for (e, &(b, a)) in c.entries.iter().enumerate() {
                    let k = b as usize * n + a as usize;
                    part.value.data[k] = self.jump[c.start as usize + e];
                    for i in 0..3 {
                        part.gradient[i].data[k] = self.jump_grad[c.start as usize + e][i];
                    }
                }
                out[at].components.push(part);
            }
        }
        out
    }
    /// The probes (F_tot, D_loc per axis and slot), where the node was made with any of them (`Making::probes`); the
    /// parts not asked are empty (`probing`).
    pub fn probes(&self) -> Option<&Probes> {
        self.probes_made.any().then_some(&self.probes)
    }
    /// Which parts of the probes the node made.
    pub fn probing(&self) -> Probing {
        self.probes_made
    }
    /// (x_pop, x_T), the node's strict relative deviation (spec §4).
    pub fn deviation(&self) -> [f64; 2] {
        self.deviation
    }
    /// The lift's tail at its own terms (`13_node.md` §3.2): a bound on each lift element's truncation, absolute --
    /// the shown rows' account at a reading takes it (`Ctx::rows`); not in `deviation`, the lift moves no trajectory.
    /// Zero without the lift and off the tables.
    pub fn lift_tail(&self) -> f64 {
        self.lift_tail
    }
    /// The node's counted work.
    pub fn work(&self) -> Work {
        self.work
    }

    /// CHECK8 research (the order pair's dense prototype, `motion-step/src/check8.rs`; never called unless its switch
    /// is on): the rest slot's Hermitian part H and its three gradients replaced (n × n row-major), the rest-slot
    /// jump components replaced by `channels(class, axis)` (n × n value and three gradients, only each component's
    /// own entries written; the largest modulus of what falls outside them returned), the lift replaced where the node
    /// has one, and the decay made anew (Γ = ΣL†L, every slot's generator H − (i/2)Γ, `finish_decay`). Other slots'
    /// Hermitian parts kept. Precondition: no probes, an unsplit model.
    pub fn check8_rewrite(&mut self, h: &[C64], dh: [&[C64]; 3], channels: &dyn Fn(usize, usize) -> Option<(Vec<C64>, [Vec<C64>; 3])>, lift: Option<&[C64]>) -> f64 {
        let (n, slots) = (self.layout.n, self.layout.beats.len());
        let n2 = n * n;
        let half_i = C64::new(0.0, 0.5);
        // The Hermitian part of every slot: Ĝ + (i/2)Γ.
        for slot in 0..slots {
            for k in 0..n2 {
                let g = self.decay[slot * n2 + k];
                self.elements[slot * n2 + k] += half_i * g;
            }
        }
        self.elements[..n2].copy_from_slice(h);
        for i in 0..3 {
            let at = (1 + i) * slots * n2;
            self.elements[at..at + n2].copy_from_slice(dh[i]);
        }
        let layout = self.layout.clone();
        let mut outside = 0.0f64;
        for (ci, class) in layout.classes.iter().enumerate() {
            let mut axes_done = [false; 3];
            for c in &class.components {
                if c.slot != 0 {
                    continue;
                }
                let ax = c.axis as usize;
                let Some((v, g)) = channels(ci, ax) else { continue };
                let mut inside = vec![false; n2];
                for (e, &(b, a)) in c.entries.iter().enumerate() {
                    let k = b as usize * n + a as usize;
                    inside[k] = true;
                    self.jump[c.start as usize + e] = v[k];
                    self.jump_grad[c.start as usize + e] = [g[0][k], g[1][k], g[2][k]];
                }
                if !axes_done[ax] {
                    axes_done[ax] = true;
                    for k in 0..n2 {
                        if !inside[k] {
                            outside = outside.max(v[k].norm_sqr().sqrt());
                        }
                    }
                }
            }
        }
        if let Some(l) = lift {
            if !self.lift.is_empty() {
                let q = l.len().min(self.lift.len());
                self.lift[..q].copy_from_slice(&l[..q]);
            }
        }
        for x in self.decay.iter_mut() {
            *x = C64::ZERO;
        }
        let w = self.finish_decay();
        self.work += w;
        outside
    }

    /// Γ = Σ_c L_c†L_c into `decay` per the layout's ordered decay pairs, and every slot's generator less (i/2)Γ (spec
    /// §1: the one implementation, once per node). Precondition: `decay` cleared since the node started (`start`).
    /// Work: one `COMPLEX` per element pair sharing a row, plus n² `COMPLEX` per slot.
    pub(crate) fn finish_decay(&mut self) -> Work {
        let timed = crate::limit_a_counters::NODE_STAGES_ON.load(std::sync::atomic::Ordering::Relaxed);
        let mut tclock = timed.then(std::time::Instant::now);
        let mut tmark = |i: usize| {
            if let Some(t) = tclock.as_mut() {
                let now = std::time::Instant::now();
                crate::limit_a_counters::DECAY_NS[i].fetch_add((now - *t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                *t = now;
            }
        };
        let n = self.layout.n;
        let layout = self.layout.clone();
        let parts = if layout.patterns.is_empty() { Probing::NONE } else { self.probes_made };
        let probes = parts.any();
        let diag = DIAG_ONLY.with(|c| c.get());
        let nd = if diag { 3 } else { 6 };
        let mut count = 0usize;
        const END: u32 = u32::MAX;
        let mut rows = std::mem::take(&mut self.rows);
        let mut sums = std::mem::take(&mut self.probe_sums);
        let on = PROBE_ON.with(|c| std::mem::take(&mut *c.borrow_mut()));
        let masked = on.len() == n;
        // LIMIT-M8 (item 3, ZLC_M8PROBE): on a block (masked) the probe sums accumulate straight into the probe arrays
        // on the block's places (zeroed first; the same terms in the same order as `sums`' cells, the same final
        // combination), no slots·n²·15 sum array, and the places off the block are not touched.
        let block = probes && masked && m8probe();
        let slots_n = self.slots();
        let sn2_all = slots_n * n * n;
        let on_list: Vec<usize> = if block { (0..n).filter(|&a| on[a]).collect() } else { Vec::new() };
        if block {
            for slot in 0..slots_n {
                for &a in &on_list {
                    for &b in &on_list {
                        let at = slot * n * n + a * n + b;
                        if parts.force {
                            for x in 0..3 {
                                self.probes.force[x][at] = C64::ZERO;
                            }
                        }
                        if parts.emission {
                            for k in 0..nd {
                                self.probes.emission[k][at] = C64::ZERO;
                            }
                        }
                        if parts.gradient {
                            for k in 0..nd {
                                self.probes.gradient[k][at] = C64::ZERO;
                            }
                        }
                    }
                }
            }
        } else if probes {
            sums.clear();
            sums.resize(self.decay.len(), [C64::ZERO; 15]);
        }
        // LIMIT STUDY F: without probes, the products grouped by their target cell (one table a layout), summed in a
        // register and written once (LIMIT_A's prototype).
        let grouped = !probes && crate::limit_a_counters::lean_node();
        tmark(0);
        let mut fused = false;
        if grouped {
            GROUPED.with(|g| {
                let mut g = g.borrow_mut();
                let key = Arc::as_ptr(&layout) as usize;
                if g.0 != key {
                    let mut products: Vec<(u32, u32, u32)> = Vec::new();
                    for pair in &layout.decay_pairs {
                        let Some(slot) = pair.slot else { continue };
                        let l = &layout.classes[pair.left.0 as usize].components[pair.left.1 as usize];
                        let rr = &layout.classes[pair.right.0 as usize].components[pair.right.1 as usize];
                        for (il, &(bl, al)) in l.entries.iter().enumerate() {
                            for (ir, &(br, ar)) in rr.entries.iter().enumerate() {
                                if bl == br {
                                    products.push((l.start + il as u32, rr.start + ir as u32, slot * (n * n) as u32 + al as u32 * n as u32 + ar as u32));
                                }
                            }
                        }
                    }
                    products.sort_by_key(|p| (p.2, p.0, p.1));
                    let mut runs: Vec<(u32, u32)> = Vec::new();
                    for (i, p) in products.iter().enumerate() {
                        if runs.last().map_or(true, |r| r.0 != p.2) {
                            runs.push((p.2, i as u32));
                        }
                    }
                    runs.push((u32::MAX, products.len() as u32));
                    *g = (key, runs, products.iter().map(|p| (p.0, p.1)).collect());
                }
                let (_, runs, pairs) = &*g;
                let fast = crate::limit_a_counters::node_fast();
                if fast & 4 != 0 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        let mut h = [0usize; 10];
                        for k in 0..runs.len() - 1 {
                            h[((runs[k + 1].1 - runs[k].1) as usize).min(9)] += 1;
                        }
                        eprintln!("LIMF   decay shape: {} products into {} cells, jump elements {}, cells by products (1..9+): {:?}", pairs.len(), runs.len() - 1, self.jump.len(), &h[1..]);
                    });
                }
                if fast & 1 != 0 {
                    // the conj-products as 128-bit vectors [re, im]: per product two loads, one swap, two FMAs (lanes
                    // x.re·y.re, x.im·y.im and x.re·y.im, x.im·y.re), four products in flight (eight accumulators) so
                    // the 4-cycle FMA latency is hidden; the cell's sum joined once at the end
                    // SAFETY: the products' indices are jump elements of this layout (built from it above), the
                    // runs' cells decay cells of it; SSE2/AVX in the build.
                    unsafe { decay_runs(runs, pairs, &self.jump, &mut self.decay, &mut self.elements) };
                    fused = true;
                    count += pairs.len();
                    return;
                }
                for k in 0..runs.len() - 1 {
                    let mut acc = C64::ZERO;
                    for &(a, b) in &pairs[runs[k].1 as usize..runs[k + 1].1 as usize] {
                        acc += self.jump[a as usize].conj() * self.jump[b as usize];
                    }
                    self.decay[runs[k].0 as usize] += acc;
                }
                count += pairs.len();
            });
        }
        tmark(1);
        let skip_empty = grouped && crate::limit_a_counters::node_fast() & 16 != 0;
        for pair in layout.decay_pairs.iter().filter(|_| !grouped && !skip_empty) {
            let Some(slot) = pair.slot else { continue };
            let class = &layout.classes[pair.left.0 as usize];
            let l = &class.components[pair.left.1 as usize];
            let r = &layout.classes[pair.right.0 as usize].components[pair.right.1 as usize];
            let base = slot as usize * n * n;
            let k2 = class.class.wave_number * class.class.wave_number;
            // The emission's six coefficients ½k²⟨n_a n_b⟩ of the pair's axis, once a pair.
            let emitted: [f64; 6] = if probes {
                let pattern = &layout.patterns[l.axis as usize];
                std::array::from_fn(|k| 0.5 * k2 * pattern[PAIRS[k].0][PAIRS[k].1])
            } else {
                [0.0; 6]
            };
            // The right component's entries by row, each row's in their own order: [head per row | next per entry].
            rows.clear();
            rows.resize(n + r.entries.len(), END);
            for (ir, &(br, _)) in r.entries.iter().enumerate().rev() {
                rows[n + ir] = rows[br as usize];
                rows[br as usize] = ir as u32;
            }
            for (il, &(bl, al)) in l.entries.iter().enumerate() {
                let (x, gx) = (self.jump[l.start as usize + il], self.jump_grad[l.start as usize + il]);
                let mut next = rows[bl as usize];
                while next != END {
                    let ir = next as usize;
                    next = rows[n + ir];
                    let ar = r.entries[ir].1;
                    let (y, gy) = (self.jump[r.start as usize + ir], self.jump_grad[r.start as usize + ir]);
                    let at = base + al as usize * n + ar as usize;
                    let xy = x.conj() * y;
                    self.decay[at] += xy;
                    count += 1;
                    if block && on[al as usize] && on[ar as usize] {
                        let gxc = [gx[0].conj(), gx[1].conj(), gx[2].conj()];
                        let pr = &mut self.probes;
                        if parts.force {
                            let xc = x.conj();
                            for a in 0..3 {
                                pr.force[a][at] += xc * gy[a] - gxc[a] * y;
                            }
                            count += 6;
                        }
                        if parts.emission {
                            for k in 0..nd {
                                pr.emission[k][at] += xy * emitted[k];
                            }
                            count += nd;
                        }
                        if parts.gradient && diag {
                            for a in 0..3 {
                                let p = gxc[a] * gy[a];
                                pr.gradient[a][at] += (p + p) * 0.25;
                            }
                            count += 6;
                        } else if parts.gradient {
                            let p: [[C64; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| gxc[a] * gy[b]));
                            for (k, &(a, b)) in PAIRS.iter().enumerate() {
                                pr.gradient[k][at] += (p[a][b] + p[b][a]) * 0.25;
                            }
                            count += 12;
                        }
                    } else if probes && !block && (!masked || (on[al as usize] && on[ar as usize])) {
                        let gxc = [gx[0].conj(), gx[1].conj(), gx[2].conj()];
                        let cell = &mut sums[at];
                        if parts.force {
                            let xc = x.conj();
                            for a in 0..3 {
                                // L†∂L − ∂L†L; the force's −(i/2)(…) after the loop.
                                cell[a] += xc * gy[a] - gxc[a] * y;
                            }
                            count += 6;
                        }
                        if parts.emission {
                            for k in 0..nd {
                                cell[3 + k] += xy * emitted[k];
                            }
                            count += nd;
                        }
                        if parts.gradient && diag {
                            // The diagonal alone: (p_aa + p_aa)·¼, bit for bit the full branch's.
                            for a in 0..3 {
                                let p = gxc[a] * gy[a];
                                cell[9 + a] += (p + p) * 0.25;
                            }
                            count += 6;
                        } else if parts.gradient {
                            // ∂_aL†∂_bL once for each (a, b).
                            let p: [[C64; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| gxc[a] * gy[b]));
                            for (k, &(a, b)) in PAIRS.iter().enumerate() {
                                cell[9 + k] += (p[a][b] + p[b][a]) * 0.25;
                            }
                            count += 12;
                        }
                    }
                }
            }
        }
        self.rows = rows;
        if block && parts.force {
            let half_i = C64::new(0.0, 0.5);
            for slot in 0..slots_n {
                for &a in &on_list {
                    for &b in &on_list {
                        let at = slot * n * n + a * n + b;
                        for x in 0..3 {
                            self.probes.force[x][at] = -self.elements[(1 + x) * sn2_all + at] - half_i * self.probes.force[x][at];
                        }
                    }
                }
            }
            count += 3 * sn2_all;
        }
        PROBE_ON.with(|c| *c.borrow_mut() = on);
        if probes && !block {
            let slots = self.slots();
            let half_i = C64::new(0.0, 0.5);
            let sn2 = slots * n * n;
            for (at, cell) in sums.iter().enumerate() {
                if parts.force {
                    for a in 0..3 {
                        self.probes.force[a][at] = -self.elements[(1 + a) * sn2 + at] - half_i * cell[a];
                    }
                }
                if parts.emission {
                    for k in 0..nd {
                        self.probes.emission[k][at] = cell[3 + k];
                    }
                }
                if parts.gradient {
                    for k in 0..nd {
                        self.probes.gradient[k][at] = cell[9 + k];
                    }
                }
            }
            if parts.force {
                count += 3 * sn2;
            }
        }
        self.probe_sums = sums;
        let half_i = C64::new(0.0, 0.5);
        let slots = self.slots();
        let mut with_decay = [true; 64];
        if grouped && slots <= 64 && !(skip_empty && fused) {
            with_decay = [false; 64];
            for pair in &layout.decay_pairs {
                if let Some(sl) = pair.slot {
                    with_decay[sl as usize] = true;
                }
            }
        }
        for slot in (0..slots).filter(|&sl| !fused && (sl >= 64 || with_decay[sl])) {
            let range = self.elements_of(slot);
            for (k, e) in range.enumerate() {
                self.elements[e] -= half_i * self.decay[slot * n * n + k];
            }
        }
        let w = Work(COMPLEX * (count + slots * n * n) as f64);
        self.work += w;
        tmark(2);
        w
    }
}

/// LIMIT F round 24: decay[cell] += Σ conj(jump[a])·jump[b] over each run's products (see `finish_decay`). Safety:
/// every index within `jump`, every cell within `decay`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn decay_runs(runs: &[(u32, u32)], pairs: &[(u32, u32)], jump: &[C64], decay: &mut [C64], elements: &mut [C64]) {
    use std::arch::x86_64::*;
    let jp = jump.as_ptr() as *const f64;
    for k in 0..runs.len() - 1 {
        let (s0, e0) = (runs[k].1 as usize, runs[k + 1].1 as usize);
        let z = _mm_setzero_pd();
        let (mut p0, mut p1, mut p2, mut p3) = (z, z, z, z);
        let (mut q0, mut q1, mut q2, mut q3) = (z, z, z, z);
        let mut q = s0;
        macro_rules! one {
            ($p:ident, $q:ident, $at:expr) => {{
                let (a, b) = *pairs.get_unchecked($at);
                let x = _mm_loadu_pd(jp.add(2 * a as usize));
                let y = _mm_loadu_pd(jp.add(2 * b as usize));
                $p = _mm_fmadd_pd(x, y, $p);
                $q = _mm_fmadd_pd(x, _mm_permute_pd(y, 0b01), $q);
            }};
        }
        while q + 4 <= e0 {
            one!(p0, q0, q);
            one!(p1, q1, q + 1);
            one!(p2, q2, q + 2);
            one!(p3, q3, q + 3);
            q += 4;
        }
        while q < e0 {
            one!(p0, q0, q);
            q += 1;
        }
        let p = _mm_add_pd(_mm_add_pd(p0, p1), _mm_add_pd(p2, p3));
        let qq = _mm_add_pd(_mm_add_pd(q0, q1), _mm_add_pd(q2, q3));
        let mut pv = [0.0f64; 2];
        let mut qv = [0.0f64; 2];
        _mm_storeu_pd(pv.as_mut_ptr(), p);
        _mm_storeu_pd(qv.as_mut_ptr(), qq);
        // conj(x)·y = (x.re y.re + x.im y.im) + i(x.re y.im − x.im y.re)
        // and Ĝ's −(i/2)Γ on this cell only (decay cell slot·n² + k is element slot·n² + k, `elements_of`)
        let at = runs[k].0 as usize;
        assert!(at < decay.len() && at < elements.len());
        let cell = decay.get_unchecked_mut(at);
        cell.re += pv[0] + pv[1];
        cell.im += qv[0] - qv[1];
        let d = *cell;
        let el = elements.get_unchecked_mut(at);
        el.re += 0.5 * d.im;
        el.im -= 0.5 * d.re;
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

/// A model's number and its node pool (spec §9), one for every thread: a node is taken from it and given back to it
/// wherever its handle drops, so the pool holds at most the nodes in use at once at their peak (each thread's own
/// pool kept the nodes handed back on it, which the threads that took them never took again: PGC3D's selection, the
/// points made on the Site tasks' threads and dropped on the paths' jobs', left 2.59 GB in 160 000 nodes). One lock
/// a take and one a give-back. The model's last clone's drop forgets the dropping thread's buffers of it.
#[derive(Debug)]
pub(crate) struct ModelId {
    pub(crate) id: u64,
    pool: std::sync::Mutex<Vec<Box<Node>>>,
}

impl ModelId {
    /// A fresh model's number and an empty pool.
    pub(crate) fn new() -> ModelId {
        ModelId { id: next_model(), pool: std::sync::Mutex::new(Vec::new()) }
    }
}

impl Drop for ModelId {
    fn drop(&mut self) {
        forget_buffers(self.id);
    }
}

/// Per thread and model (spec §9): the scratch of the table node and of the point fold. Sized by the model's structure
/// the first time, never shrunk.
#[derive(Default)]
pub struct NodeBuffers {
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

/// A node from the pool of `model` (or the template cloned where the pool is empty).
pub(crate) fn take_node(model: &Arc<ModelId>, layout: &Arc<NodeLayout>) -> NodeRef {
    let node = model.pool.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_else(|| Box::new(Node::template(layout)));
    NodeRef { model: model.clone(), node: Some(node) }
}

/// A pool node's handle (spec §7): dereferences to the node, gives it back to its model's pool.
pub struct NodeRef {
    model: Arc<ModelId>,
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
            self.model.pool.lock().unwrap_or_else(|e| e.into_inner()).push(node);
        }
    }
}

/// A hand-made legacy node as a flat node (tests only: the tests that build their nodes by hand or compare the two
/// paths): its own layout with every channel component dense (n² entries), the decay copied per slot, the lift's
/// values with zero gradients; classes by the legacy channels' class index, each `class` given.
#[cfg(test)]
impl Node {
    pub(crate) fn from_legacy(old: &crate::node::LegacyNode, class: Class) -> Node {
        let n = old.dimension;
        let beats: Vec<Beat> = old.beats.iter().map(|&value| Beat { coordinates: Vec::new(), value }).collect();
        let mut classes: Vec<ClassLayout> = Vec::new();
        let mut jump = Vec::new();
        let mut jump_grad = Vec::new();
        for ch in &old.channels {
            while classes.len() <= ch.class {
                classes.push(ClassLayout { class: class.clone(), components: Vec::new() });
            }
            for part in &ch.components {
                let start = jump.len() as u32;
                let mut entries = Vec::with_capacity(n * n);
                for b in 0..n {
                    for a in 0..n {
                        entries.push((b as u16, a as u16));
                        jump.push(part.value.data[b * n + a]);
                        jump_grad.push(std::array::from_fn(|i| if part.gradient[i].rows == n { part.gradient[i].data[b * n + a] } else { C64::ZERO }));
                    }
                }
                classes[ch.class].components.push(ComponentLayout { axis: ch.axis as u8, slot: part.slot as u32, reference: 0, start, end: jump.len() as u32, entries });
            }
        }
        let n_q = if old.lift.data.is_empty() { 0 } else { old.lift.rows };
        let layout = Arc::new(NodeLayout { n, beats, classes, jump_len: jump.len(), decay_pairs: Vec::new(), n_q, patterns: Vec::new(), clears: Vec::new() });
        let mut node = Node::template(&layout);
        (node.r, node.kappa, node.t) = (old.r, old.kappa, old.t);
        node.elements.copy_from_slice(&old.elements);
        for (k, d) in old.decay.iter().enumerate() {
            node.decay[k * n * n..(k + 1) * n * n].copy_from_slice(&d.data);
        }
        node.jump = jump;
        node.jump_grad = jump_grad;
        if n_q > 0 {
            node.lift = old.lift.data.clone();
            node.lift.resize(4 * n_q * n, C64::ZERO);
        }
        node.deviation = [old.deviation.x_pop, old.deviation.x_t];
        node.work = old.work;
        node
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Arc<NodeLayout> {
        let rest = Beat { coordinates: vec![0], value: 0.0 };
        let up = Beat { coordinates: vec![1], value: 2.0 };
        let comp = |slot: u32, start: u32, entries: Vec<(u16, u16)>| ComponentLayout { axis: 0, slot, reference: 0, start, end: start + entries.len() as u32, entries };
        let class = Class { wave_number: 1.0, spread: 0.0, absorbed: 0.0 };
        let classes = vec![ClassLayout { class, components: vec![comp(0, 0, vec![(0, 0), (0, 1)]), comp(1, 2, vec![(0, 1)])] }];
        let pairs = vec![
            DecayPair { left: (0, 0), right: (0, 0), slot: Some(0) },
            DecayPair { left: (0, 1), right: (0, 1), slot: Some(0) },
            DecayPair { left: (0, 0), right: (0, 1), slot: Some(1) },
            DecayPair { left: (0, 1), right: (0, 0), slot: None },
        ];
        Arc::new(NodeLayout { n: 2, beats: vec![rest, up], classes, jump_len: 3, decay_pairs: pairs, n_q: 1, patterns: vec![[[0.4, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.2]]], clears: (0..32).collect() })
    }

    /// The flat layout's accessors read their ranges; the lift only with `Making { lift: true, probes: crate::node::Probing::NONE }`.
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
        node.start([1.0; 3], [0.0; 3], 0.5, Making { lift: true, probes: crate::node::Probing::NONE });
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
        // Slot 1: ℓ_0†ℓ_1; the opposite pair has no slot.
        assert_eq!(node.decay(1)[1], a.conj() * c);
        assert_eq!(node.decay(1)[3], b.conj() * c);
        assert_eq!(node.generator(0)[3], C64::new(0.0, -0.5) * rest[3]);
    }

    /// A node taken from the pool goes back when its handle drops, and the next take reuses it.
    #[test]
    fn flat_node_pool_reuses() {
        let l = layout();
        let model = Arc::new(ModelId::new());
        let first = take_node(&model, &l);
        let at = &*first as *const Node;
        drop(first);
        let again = take_node(&model, &l);
        assert_eq!(&*again as *const Node, at);
    }

    /// A node given back on another thread is the next one taken on this one: the pool is the model's, not a
    /// thread's (PGC3D's points, made on one thread and dropped on another, piled up in the dropping threads' pools).
    #[test]
    fn a_node_given_back_on_another_thread_is_taken_again() {
        let l = layout();
        let model = Arc::new(ModelId::new());
        let first = take_node(&model, &l);
        let at = &*first as *const Node;
        std::thread::spawn(move || drop(first)).join().unwrap();
        let again = take_node(&model, &l);
        assert_eq!(&*again as *const Node, at);
    }
}

#[cfg(test)]
mod probe_tests {
    use super::*;

    /// The probes equal their definitions summed component pair by component pair: F_tot = −∂H − (i/2)Σ(L†∂L − ∂L†L),
    /// D_loc = ½Σ k²⟨n_a n_b⟩L†L + ½Σ sym(∂L†∂L) on the pairs' slots; none without `Making::probes`.
    #[test]
    fn flat_node_probes_by_definition() {
        let rest = Beat { coordinates: vec![0], value: 0.0 };
        let comp = |start: u32, entries: Vec<(u16, u16)>| ComponentLayout { axis: 0, slot: 0, reference: 0, start, end: start + entries.len() as u32, entries };
        let class = Class { wave_number: 8.0, spread: 0.0, absorbed: 0.0 };
        let classes = vec![ClassLayout { class, components: vec![comp(0, vec![(0, 0), (0, 1), (1, 1)])] }];
        let pattern = [[0.4, 0.05, 0.0], [0.05, 0.4, -0.02], [0.0, -0.02, 0.2]];
        let layout = Arc::new(NodeLayout {
            n: 2,
            beats: vec![rest],
            classes,
            jump_len: 3,
            decay_pairs: vec![DecayPair { left: (0, 0), right: (0, 0), slot: Some(0) }],
            n_q: 0,
            patterns: vec![pattern],
            clears: (0..16).collect(),
        });
        let mut node = Node::template(&layout);
        node.start([0.0; 3], [0.0; 3], 0.0, Making { lift: false, probes: crate::node::Probing::ALL });
        let l = [C64::new(1.0, 0.5), C64::new(-0.5, 2.0), C64::new(0.3, -0.1)];
        let g = [[C64::new(0.1, 0.2), C64::new(0.0, 1.0), C64::new(2.0, 0.0)], [C64::new(-1.0, 0.3), C64::new(0.5, 0.5), C64::ZERO], [C64::new(0.2, 0.0), C64::new(0.0, -0.4), C64::new(1.0, 1.0)]];
        node.jump = l.to_vec();
        node.jump_grad = g.to_vec();
        for (k, e) in node.elements.iter_mut().enumerate() {
            *e = C64::new(0.01 * k as f64, -0.02 * k as f64);
        }
        let grad0: Vec<C64> = (0..3).map(|a| node.gradient(a, 0).to_vec()).flatten().collect();
        node.finish_decay();
        let probes = node.probes().expect("made with probes").clone();
        // Dense L and ∂_aL (2 × 2) from the entries.
        let entries = [(0usize, 0usize), (0, 1), (1, 1)];
        let dense = |v: &dyn Fn(usize) -> C64| {
            let mut m = [[C64::ZERO; 2]; 2];
            for (e, &(b, a)) in entries.iter().enumerate() {
                m[b][a] = v(e);
            }
            m
        };
        let lm = dense(&|e| l[e]);
        let dms: Vec<[[C64; 2]; 2]> = (0..3).map(|a| dense(&|e| g[e][a])).collect();
        let prod = |p: &[[C64; 2]; 2], q: &[[C64; 2]; 2], i: usize, j: usize| (0..2).fold(C64::ZERO, |acc, b| acc + p[b][i].conj() * q[b][j]);
        for i in 0..2 {
            for j in 0..2 {
                for a in 0..3 {
                    let f = -grad0[a * 4 + i * 2 + j] - C64::new(0.0, 0.5) * (prod(&lm, &dms[a], i, j) - prod(&dms[a], &lm, i, j));
                    assert!((probes.force[a][i * 2 + j] - f).abs() <= 1e-14, "F axis {a} ({i},{j})");
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let k = tensor_index(a, b);
                        let em = prod(&lm, &lm, i, j) * (32.0 * pattern[a][b]);
                        let gr = (prod(&dms[a], &dms[b], i, j) + prod(&dms[b], &dms[a], i, j)) * 0.25;
                        assert!((probes.emission[k][i * 2 + j] - em).abs() <= 1e-12, "emission ({a},{b}) ({i},{j})");
                        assert!((probes.gradient[k][i * 2 + j] - gr).abs() <= 1e-14, "gradient ({a},{b}) ({i},{j})");
                        let mut d = Vec::new();
                        probes.diffusion(a, b, 0, 2, &mut d);
                        assert!((d[i * 2 + j] - (em + gr)).abs() <= 1e-12, "D ({a},{b}) ({i},{j})");
                    }
                }
            }
        }
        node.start([0.0; 3], [0.0; 3], 0.0, Making::default());
        assert!(node.probes().is_none());
    }

    /// One cycling transition e → g at rate Γ, its σ dipole pattern (⟨n n⟩ = diag(3/10, 3/10, 2/5), trace one): on ρ = |e⟩⟨e|
    /// emission's diagonal sums to Γk²/2, the diffusion coefficient of one emitted photon's recoil (its variance ħ²k² a
    /// photon, the second-moment rate Γk² = 2D).
    #[test]
    fn flat_node_emission_is_half_the_recoil_rate() {
        let (gamma, k) = (2.0 * std::f64::consts::PI * 6.07, 8.05);
        let rest = Beat { coordinates: vec![0], value: 0.0 };
        let component = ComponentLayout { axis: 0, slot: 0, reference: 0, start: 0, end: 1, entries: vec![(0, 1)] };
        let classes = vec![ClassLayout { class: Class { wave_number: k, spread: 0.0, absorbed: 0.0 }, components: vec![component] }];
        let layout = Arc::new(NodeLayout {
            n: 2,
            beats: vec![rest],
            classes,
            jump_len: 1,
            decay_pairs: vec![DecayPair { left: (0, 0), right: (0, 0), slot: Some(0) }],
            n_q: 0,
            patterns: vec![[[0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.4]]],
            clears: (0..16).collect(),
        });
        let mut node = Node::template(&layout);
        node.start([0.0; 3], [0.0; 3], 0.0, Making { lift: false, probes: crate::node::Probing::ALL });
        node.jump[0] = C64::real(gamma.sqrt());
        node.finish_decay();
        let probes = node.probes().expect("made with probes");
        // ρ = |e⟩⟨e|: Tr(ρX) = X_ee, e the state 1.
        let trace: f64 = (0..3).map(|a| probes.emission[tensor_index(a, a)][3].re).sum();
        let want = gamma * k * k / 2.0;
        assert!((trace - want).abs() <= 1e-13 * want, "{trace} against Γk²/2 = {want}");
        assert!((node.decay(0)[3].re - gamma).abs() <= 1e-13 * gamma, "Γ itself");
    }
}

/// LIMIT-M8 (item 3, research): the decay pass's probe sums on the masked block alone (`finish_decay`).
fn m8probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M8PROBE").is_ok())
}

thread_local! {
    /// LIMIT STUDY F: the grouped decay table of the last layout (its address, the runs (target, start), the pairs).
    static GROUPED: std::cell::RefCell<(usize, Vec<(u32, u32)>, Vec<(u32, u32)>)> = std::cell::RefCell::new((0, Vec::new(), Vec::new()));
}
