//! The one contraction kernel (`Tabled::contract`; `13_node.md` §1, §2.1, §5): a node from the point's coefficients
//! and the fixed matrices, exact at the point's s (`Rs::point`) or the tables' interpolants (`Plan::node`).
//!
//! - **The generator** per slot: the direct terms [H⁽ᶜ⁾_KK]_slow (coefficient × element), the frame's −value(θ_s) on
//!   the rest slot's diagonal, and the pairs ½(A + A†): A = Σ ℓ-coefficient·Σ_J r-coefficient⁽ᴶ⁾·F_J, its adjoint
//!   on the opposite slot (`12_structure_fold.md` §5.1). The decay is not added here: `Node::set_decay` does it.
//! - **The gradients**: the coefficients' gradients times the fixed matrices, and ∇s times the s-derivative segments
//!   (the generator's own gradient, ∂M = R(∂H + (∂G₀ − ∂E_a)M) and its Doppler powers).
//! - **The channels**: every element L = W(ω) ⊙ (direct Λ⁽ᶜ⁾ + folded Λ⁽ᶜ′⁾·M_c), into the channel of its fast index
//!   (its photon class) and emission axis, by beat slot; ω the element's photon frequency with the node's own momentum
//!   (`11_atom_scene.md` §2.2), per family member (each beam's own Doppler shift).
//! - **The lift**: P's rows the identity, the folded rows Σ_J coefficient⁽ᴶ⁾·R^{J+1}·r at their phases at the node's
//!   time.
//!
//! The rate side (values, lift) sums `terms.rate` terms, the friction side (gradients) `terms.friction`.

use super::legs::{Coef, Point};
use super::plan::Output;
use super::Rs;
use crate::node::{Channel, ChannelPart, Node};
use crate::tables::{ClassScale, ElementClass, Fixed, FixedSource, Terms};
use motion_atom::{photon_weight, STATES};
use motion_core::{Mat, Work, C64, COMPLEX, ELEMENTARY};
use std::collections::BTreeMap;

/// One coefficient term: its value, gradient and the Doppler shift its photon carries (a family member's, else 0).
type Term = (C64, [C64; 3], f64);

impl Point {
    /// A coefficient's terms of order J, per family member for a beam family (each with its own Doppler shift), else
    /// one term. Work: counted by the caller (4·`COMPLEX` per term).
    pub(crate) fn terms_of(&self, coef: Coef, j: usize) -> Vec<Term> {
        match coef {
            Coef::Field { family, q } | Coef::FieldConj { family, q } => {
                let conj = matches!(coef, Coef::FieldConj { .. });
                self.members[family]
                    .iter()
                    .map(|(ae, dae, w)| {
                        let shift = if conj { -w } else { *w };
                        let power = shift.powi(j as i32);
                        let (x, dx) = if conj { (ae[q].conj(), dae.map(|g| g[q].conj())) } else { (ae[q], dae.map(|g| g[q])) };
                        // The photon's Doppler shift: the absorbed beam's w (its key's sign).
                        (x * power, dx.map(|d| d * power), shift)
                    })
                    .collect()
            }
            _ => {
                let (v, d) = self.coef(coef, j);
                vec![(v, d, 0.0)]
            }
        }
    }
}

impl Rs {
    /// The photon frequency of the element b ← a (states of the 32) on a bond of rest frequency f and Doppler w
    /// (`13_node.md` §1): ω = f − w + (E_a + F_a) − (E_b + F_b) + F_e[a ground].
    pub(crate) fn photon(&self, b: usize, a: usize, f: f64, w: f64) -> f64 {
        super::photon_frequency(&self.energies, self.carrier, b, a, f, w)
    }

    /// The node at the point from the fixed matrices (module documentation; `Tabled::contract`).
    pub(crate) fn contract_node(&self, point: &Point, fixed: &dyn FixedSource, terms: Terms) -> Result<Node, String> {
        self.contract_with(point, fixed, terms, None)
    }

    /// The contraction with, for the point fold, the folded blocks' own position dependence beyond s: per axis the
    /// derivative runs' ℓ·Σ_k R^{k+1}(∂_iΔG − ∂_iΔE_a)R^{J+1−k}·r (`Plan::fixed_inner`), added to the gradients beside
    /// ∇s times the s-derivative (the product rule's whole ∂M = R(∂H + (∂G₀ − ∂E_a)M) and its Doppler powers).
    pub(crate) fn contract_with(&self, point: &Point, fixed: &dyn FixedSource, terms: Terms, inner: Option<&[Fixed; 3]>) -> Result<Node, String> {
        self.contract_core(point, fixed, terms, inner, true)
    }

    /// The one kernel. `decay` false leaves out the decay products (`Node::set_decay`): the node's elements as the
    /// table terms, the direct terms and the frame's −value(θ_s) write them (`class_scales`' largest moduli,
    /// `13_node.md` §3).
    fn contract_core(&self, point: &Point, fixed: &dyn FixedSource, terms: Terms, inner: Option<&[Fixed; 3]>, decay: bool) -> Result<Node, String> {
        let plan = &self.plan;
        let n = plan.kept.len();
        let n2 = n * n;
        let slots = self.node_beats.len();
        let mut node = Node::empty(point.r, point.kappa, point.t, n, self.node_beats.clone(), STATES);
        let mut work = Work::default();
        // The direct generator terms and the frame.
        for d in plan.direct.iter().filter(|d| !d.channel) {
            let Some(k) = d.slot.and_then(|k| self.node_slot[k]) else { continue };
            let leg = &self.legs.hamiltonian[d.leg];
            let x = leg.matrix[(plan.kept[d.row], plan.kept[d.column])];
            let (c, dc) = point.coef(leg.coef, 0);
            node.elements[k * n2 + d.row * n + d.column] += c * x;
            for i in 0..3 {
                let g = node.gradient_of(i, k).start;
                node.elements[g + d.row * n + d.column] += dc[i] * x;
            }
            work += Work(4.0 * COMPLEX);
        }
        for (b, &s) in plan.kept.iter().enumerate() {
            node.elements[b * n + b] += C64::real(plan.frame_diagonal[s]);
        }
        // The pairs' A per slot, value and gradient.
        let mut a_val: Vec<Option<Mat>> = vec![None; slots];
        let mut a_grad: Vec<Option<[Mat; 3]>> = vec![None; slots];
        // The channels: (class, axis) → slot → (value, gradient).
        let mut channels: BTreeMap<(usize, usize), BTreeMap<usize, (Mat, [Mat; 3])>> = BTreeMap::new();
        let zero = || Mat { rows: n, cols: n, data: vec![C64::ZERO; n2] };
        // The direct channel terms.
        for d in plan.direct.iter().filter(|d| d.channel) {
            let Some(k) = d.slot.and_then(|k| self.node_slot[k]) else { continue };
            let Some(class) = self.class_of(d.fast) else { continue };
            let leg = &self.legs.channels[d.leg];
            let (sb, sa) = (plan.kept[d.row], plan.kept[d.column]);
            let x = leg.matrix[(sb, sa)];
            let (c, dc) = point.coef(leg.coef, 0);
            let w_leg = if leg.coef == Coef::Tweezer { point.w_tw } else { 0.0 };
            let weight = photon_weight(self.photon(sb, sa, leg.frequency, w_leg));
            if weight == 0.0 {
                continue;
            }
            let entry = channels.entry((class, leg.axis)).or_default().entry(k).or_insert_with(|| (zero(), [zero(), zero(), zero()]));
            entry.0[(d.row, d.column)] += c * x * weight;
            for i in 0..3 {
                entry.1[i][(d.row, d.column)] += dc[i] * x * weight;
            }
            work += Work(ELEMENTARY + 8.0 * COMPLEX);
        }
        // The folded runs.
        for (si, run) in plan.runs.iter().enumerate() {
            let r = &self.legs.hamiltonian[run.right];
            let cols = run.columns.len();
            let (rate_terms, friction_terms) = (terms.rate.min(fixed.terms()), terms.friction.min(fixed.terms()));
            match run.output {
                Output::Lift => {
                    for j in 0..rate_terms {
                        let f = fixed.matrix(si, j);
                        let (c, _) = point.coef(r.coef, j);
                        if c == C64::ZERO {
                            continue;
                        }
                        let blk = &plan.blocks[run.block];
                        for (x, &state) in blk.states.iter().enumerate() {
                            for (ci, &a) in run.columns.iter().enumerate() {
                                if run.slots[x * cols + ci].is_none() {
                                    continue;
                                }
                                let phase = C64::cis(-run.phases[x * cols + ci] * point.t);
                                node.lift[(state, a)] += c * f[x * cols + ci] * phase;
                            }
                        }
                        work += Work((COMPLEX * 2.0 + ELEMENTARY) * (blk.states.len() * cols) as f64);
                    }
                }
                Output::Pair(li) => {
                    let l = &self.legs.hamiltonian[li];
                    let (cl, dcl) = point.coef(l.coef, 0);
                    let upto = if run.derivative { friction_terms } else { rate_terms.max(friction_terms) };
                    for j in 0..upto {
                        let f = fixed.matrix(si, j);
                        let (cr, dcr) = point.coef(r.coef, j);
                        if cr == C64::ZERO && dcr.iter().all(|z| *z == C64::ZERO) {
                            continue;
                        }
                        for (ri, &b) in run.rows.iter().enumerate() {
                            for (ci, &a) in run.columns.iter().enumerate() {
                                let o = ri * cols + ci;
                                let Some(k) = run.slots[o].and_then(|k| self.node_slot[k]) else { continue };
                                let x = f[o];
                                if run.derivative {
                                    let g = a_grad[k].get_or_insert_with(|| [zero(), zero(), zero()]);
                                    for i in 0..3 {
                                        let own = inner.map_or(C64::ZERO, |f| f[i].matrices[si][j][o]);
                                        g[i][(b, a)] += cl * cr * (x * point.ds[i] + own);
                                    }
                                } else {
                                    if j < rate_terms {
                                        a_val[k].get_or_insert_with(zero)[(b, a)] += cl * cr * x;
                                    }
                                    if j < friction_terms {
                                        let g = a_grad[k].get_or_insert_with(|| [zero(), zero(), zero()]);
                                        for i in 0..3 {
                                            g[i][(b, a)] += (dcl[i] * cr + cl * dcr[i]) * x;
                                        }
                                    }
                                }
                                work += Work(8.0 * COMPLEX);
                            }
                        }
                    }
                }
                Output::Jump(li) => {
                    let l = &self.legs.channels[li];
                    let (cl, dcl) = point.coef(l.coef, 0);
                    let w_leg = if l.coef == Coef::Tweezer { point.w_tw } else { 0.0 };
                    let f_total = l.frequency + r.frequency;
                    let upto = if run.derivative { friction_terms } else { rate_terms.max(friction_terms) };
                    for j in 0..upto {
                        let f = fixed.matrix(si, j);
                        for (cr, dcr, w_r) in point.terms_of(r.coef, j) {
                            for (ri, &b) in run.rows.iter().enumerate() {
                                for (ci, &a) in run.columns.iter().enumerate() {
                                    let o = ri * cols + ci;
                                    let Some(k) = run.slots[o].and_then(|k| self.node_slot[k]) else { continue };
                                    let Some(class) = self.class_of(run.fast[o]) else { continue };
                                    let (sb, sa) = (plan.kept[b], plan.kept[a]);
                                    let weight = photon_weight(self.photon(sb, sa, f_total, w_leg + w_r));
                                    if weight == 0.0 {
                                        continue;
                                    }
                                    let x = f[o] * weight;
                                    let entry = channels.entry((class, l.axis)).or_default().entry(k).or_insert_with(|| (zero(), [zero(), zero(), zero()]));
                                    if run.derivative {
                                        for i in 0..3 {
                                            let own = inner.map_or(C64::ZERO, |f| f[i].matrices[si][j][o]) * weight;
                                            entry.1[i][(b, a)] += cl * cr * (x * point.ds[i] + own);
                                        }
                                    } else {
                                        if j < rate_terms {
                                            entry.0[(b, a)] += cl * cr * x;
                                        }
                                        if j < friction_terms {
                                            for i in 0..3 {
                                                entry.1[i][(b, a)] += (dcl[i] * cr + cl * dcr[i]) * x;
                                            }
                                        }
                                    }
                                    work += Work(ELEMENTARY + 10.0 * COMPLEX);
                                }
                            }
                        }
                    }
                }
            }
        }
        // ½(A + A†): A_k on slot k, its adjoint on the opposite slot.
        for k in 0..slots {
            let opposite = self.node_opposite[k];
            if let Some(a) = &a_val[k] {
                let ah = a.adjoint();
                add_half(&mut node.elements[k * n2..(k + 1) * n2], a);
                if let Some(o) = opposite {
                    add_half(&mut node.elements[o * n2..(o + 1) * n2], &ah);
                }
                work += Work(2.0 * COMPLEX * n2 as f64);
            }
            if let Some(g) = &a_grad[k] {
                for i in 0..3 {
                    let r = node.gradient_of(i, k);
                    add_half(&mut node.elements[r], &g[i]);
                    if let Some(o) = opposite {
                        let r = node.gradient_of(i, o);
                        add_half(&mut node.elements[r], &g[i].adjoint());
                    }
                }
                work += Work(6.0 * COMPLEX * n2 as f64);
            }
        }
        // The channels, sorted by class then axis, components by slot.
        node.channels = channels
            .into_iter()
            .map(|((class, axis), parts)| Channel { class, axis, components: parts.into_iter().map(|(slot, (value, gradient))| ChannelPart { slot, value, gradient }).collect() })
            .collect();
        // The lift: P's rows the identity.
        for (b, &s) in plan.kept.iter().enumerate() {
            node.lift[(s, b)] += C64::ONE;
        }
        node.work += work;
        if !decay {
            return Ok(node);
        }
        let pair = |left: usize, right: usize| -> Option<usize> {
            if left == right {
                return Some(0);
            }
            self.plan.slots.difference(self.registry_of[left], self.registry_of[right]).and_then(|k| self.node_slot[k])
        };
        node.set_decay(&pair);
        Ok(node)
    }

    /// Each element class's scales at the point (`Tabled::scales`, `13_node.md` §3): the numerators from the
    /// segments' left-leg row norms times the right legs' column norms at the point (bounds landing on one position
    /// summed); the largest moduli of the node's elements of each class as the J = 0 table terms, the direct terms and
    /// the frame's θ write them, before the decay products -- the one contraction (`contract_core`), so the direct
    /// terms (the explicit states' H0, the explicit couplings, the outside forms, the tweezer's part) and θ are the
    /// ones the node carries. θ is taken in: it is a constant diagonal shift that moves no population and carries no
    /// table error, so the generator's scale is its elements in the frame (the jumps and the lift do not see θ). Work: per segment its rows × columns, and the contraction's, counted.
    pub(crate) fn class_scales(&self, point: &Point, fixed: &dyn FixedSource) -> (Vec<ClassScale>, Work) {
        let plan = &self.plan;
        let mut work = Work::default();
        // Per class and output position (row state, column, slot): the numerator's sum and the value at J = 0.
        let mut sums: BTreeMap<(ElementClass, usize, usize, usize), (f64, C64)> = BTreeMap::new();
        for (si, (run, seg)) in plan.runs.iter().zip(&plan.segments).enumerate() {
            let r = &self.legs.hamiltonian[run.right];
            let blk = &plan.blocks[run.block];
            let (cr, _) = point.coef(r.coef, 0);
            let (cl, _) = match run.output {
                Output::Pair(li) => point.coef(self.legs.hamiltonian[li].coef, 0),
                Output::Jump(li) => point.coef(self.legs.channels[li].coef, 0),
                Output::Lift => (C64::ONE, [C64::ZERO; 3]),
            };
            let scale = if run.derivative { point.ds.iter().map(|x| x * x).sum::<f64>().sqrt() } else { 1.0 };
            let f = fixed.matrix(si, 0);
            let cols = run.columns.len();
            for (ci, &a) in run.columns.iter().enumerate() {
                let col = plan.kept[a];
                let column_norm: f64 = blk.states.iter().map(|&x| r.matrix[(x, col)].norm_sqr()).sum::<f64>().sqrt() * cr.abs();
                for (ri, &row) in run.rows.iter().enumerate() {
                    let o = ri * cols + ci;
                    if run.slots[o].is_none() {
                        continue;
                    }
                    let e = sums.entry((seg.class, row, a, run.slots[o].unwrap_or(0))).or_insert((0.0, C64::ZERO));
                    e.0 += seg.leg_row_norms[ri] * cl.abs() * column_norm * scale;
                    e.1 += cl * cr * f[o] * scale;
                }
            }
            work += Work(4.0 * COMPLEX * (run.rows.len() * cols) as f64);
        }
        let mut out: BTreeMap<ElementClass, ClassScale> = BTreeMap::new();
        for ((class, ..), (num, val)) in sums {
            let e = out.entry(class).or_insert(ClassScale { class, numerator: 0.0, largest: 0.0 });
            e.numerator = e.numerator.max(num);
            e.largest = e.largest.max(val.abs());
        }
        // The largest moduli with the direct terms: the node at J = 0, θ in, before the decay.
        if let Ok(node) = self.contract_core(point, fixed, Terms { rate: 1, friction: 1 }, None, false) {
            work += node.work;
            let largest = |xs: &mut dyn Iterator<Item = C64>| xs.map(|z| z.abs()).fold(0.0, f64::max);
            let n2 = node.dimension * node.dimension;
            let slots = node.beats.len();
            let generator = largest(&mut node.elements[..slots * n2].iter().copied());
            let gradient = largest(&mut node.elements[slots * n2..].iter().copied());
            let jump = largest(&mut node.channels.iter().flat_map(|c| c.components.iter().flat_map(|p| p.value.data.iter().copied())));
            let jump_gradient = largest(&mut node.channels.iter().flat_map(|c| c.components.iter().flat_map(|p| p.gradient.iter().flat_map(|g| g.data.iter().copied()))));
            let lift = largest(&mut node.lift.data.iter().copied());
            for e in out.values_mut() {
                let with = match e.class {
                    ElementClass::Generator => generator,
                    ElementClass::GeneratorGradient => gradient,
                    ElementClass::Jump => jump,
                    ElementClass::JumpGradient => jump_gradient,
                    ElementClass::Lift => lift,
                    ElementClass::LiftGradient => e.largest,
                };
                e.largest = e.largest.max(with);
            }
        }
        (out.into_values().collect(), work)
    }
}

/// out += ½·m elementwise.
fn add_half(out: &mut [C64], m: &Mat) {
    for (o, x) in out.iter_mut().zip(&m.data) {
        *o += *x * 0.5;
    }
}
