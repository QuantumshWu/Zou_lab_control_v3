//! The one contraction kernel (`Tabled::contract`; `13_node.md` §1, §2.1, §5): a node from the point's coefficients
//! and the fixed matrices, exact at the point's s (`Rs::point`) or the tables' interpolants (`Plan::node`).
//!
//! - **The generator** per slot: the direct terms [H⁽ᶜ⁾_KK]_slow (coefficient × element, `direct_generator`), the
//!   frame's −value(θ_s) on the rest slot's diagonal, and the pairs ½(A + A†): A = Σ φ·Σ_J ψ⁽ᴶ⁾·F_J, its adjoint on the
//!   opposite slot (`12_structure_fold.md` §5.1). The decay is not added here: `Node::set_decay` does it.
//! - **The gradients**: (∇φ ψ + φ ∇ψ)·F + φ ψ·F′·∇s, F′ the source's slope in s (the prototype's P′), and for the
//!   point fold the folded blocks' own ∇ΔG − ∇ΔE inside the resolvent (`Plan::fixed_general`'s inner terms).
//! - **The channels**: every element L = W(ω) ⊙ (direct Λ⁽ᶜ⁾ + folded Λ⁽ᶜ′⁾·M_c), into the channel of its fast index
//!   (its photon class) and emission axis, by beat slot; ω the element's photon frequency with the node's own momentum
//!   (`11_atom_scene.md` §2.2), per family member (each beam's own Doppler shift), W once a node per output.
//! - **The lift**: P's rows the identity, the folded rows Σ_J ψ⁽ᴶ⁾·R^{J+1}·r at their phases at the node's time.
//!
//! The rate side (values, lift) sums `terms.rate` terms, the friction side (gradients) `terms.friction`. The
//! coefficients of a run at a node (`coefficients`) are made once and read by the contraction, `class_scales` and
//! `class_interpolations` alike.

use super::legs::{Coef, Point};
use super::plan::{Output, Run};
use super::Rs;
use crate::node::{Channel, ChannelPart, LegacyNode as Node};
use crate::tables::{ClassInterpolation, ClassScale, ElementClass, FixedSource, Terms};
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

/// A run's coefficients at a node: the left leg's φ and ∇φ; per order J the amplitude's ψ⁽ᴶ⁾ and ∇ψ⁽ᴶ⁾ -- for a jump
/// per output, W(ω) of each family member put in --, and their moduli Σ_m |·| (the bounds').
struct Coefficients {
    phi: C64,
    dphi: [C64; 3],
    /// `psi[j * per + o]`, per = outputs for a jump, 1 otherwise.
    psi: Vec<C64>,
    dpsi: Vec<[C64; 3]>,
    psi_abs: Vec<f64>,
    dpsi_abs: Vec<f64>,
    per: usize,
    /// Per output, where it is in the model, its node slot (and its class, for a jump).
    targets: Vec<Option<(usize, usize)>>,
}

impl Coefficients {
    fn at(&self, j: usize, o: usize) -> usize {
        j * self.per + if self.per == 1 { 0 } else { o }
    }
}

/// |∇x| for a complex gradient, the Euclidean norm over the axes.
fn norm3(g: &[C64; 3]) -> f64 {
    g.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

impl Rs {
    /// The photon frequency of the element b ← a (states of the 32) on a bond of rest frequency f and Doppler w
    /// (`13_node.md` §1): ω = f − w + (E_a + F_a) − (E_b + F_b) + F_e[a ground].
    pub(crate) fn photon(&self, b: usize, a: usize, f: f64, w: f64) -> f64 {
        super::photon_frequency(&self.energies, self.carrier, b, a, f, w)
    }

    /// A run's coefficients at the point for J = 0..terms (`Coefficients`), the one place they are made. Work:
    /// counted (per member and order 4·`COMPLEX`, a jump's W per output and member).
    fn coefficients(&self, point: &Point, run: &Run, terms: usize, members_as_terms: bool, work: &mut Work) -> Coefficients {
        let plan = &self.plan;
        let r = &self.legs.hamiltonian[run.right];
        let members = point.terms_of(r.coef, 0);
        let static_leg = !matches!(r.coef, Coef::Field { .. } | Coef::FieldConj { .. });
        let cols = run.columns.len();
        let outputs = run.rows.len() * cols;
        let (phi, dphi, jump) = match run.output {
            Output::Pair(li) => {
                let (c, d) = point.coef(self.legs.hamiltonian[li].coef, 0);
                (c, d, None)
            }
            Output::Jump(li) => {
                let l = &self.legs.channels[li];
                let (c, d) = point.coef(l.coef, 0);
                (c, d, Some(l))
            }
            Output::Lift => (C64::ONE, [C64::ZERO; 3], None),
        };
        let mut targets = Vec::with_capacity(outputs);
        for o in 0..outputs {
            let k = run.slots[o].and_then(|k| self.node_slot[k]);
            let target = match run.output {
                Output::Jump(_) => k.zip(self.class_of(run.fast[o])),
                _ => k.map(|k| (k, 0)),
            };
            targets.push(target);
        }
        let per = if jump.is_some() { outputs } else { 1 };
        let mut weights = vec![1.0; per * members.len()];
        if let Some(l) = jump {
            let w_leg = if l.coef == Coef::Tweezer { point.w_tw } else { 0.0 };
            let f_total = l.frequency + r.frequency;
            for o in 0..outputs {
                if targets[o].is_none() {
                    continue;
                }
                let (sb, sa) = (plan.kept[run.rows[o / cols]], plan.kept[run.columns[o % cols]]);
                for (mi, m) in members.iter().enumerate() {
                    weights[o * members.len() + mi] = photon_weight(self.photon(sb, sa, f_total, w_leg + m.2));
                }
            }
            *work += Work(ELEMENTARY * (outputs * members.len()) as f64);
        }
        let n = terms * per;
        let (mut psi, mut dpsi) = (vec![C64::ZERO; n], vec![[C64::ZERO; 3]; n]);
        let (mut psi_abs, mut dpsi_abs) = (vec![0.0; n], vec![0.0; n]);
        for j in 0..terms {
            if static_leg && j > 0 {
                break;
            }
            for (mi, m) in members.iter().enumerate() {
                // Term j: the series' order j (every member at its shift^j), or member j alone at its own resolvent.
                if members_as_terms && mi != j {
                    continue;
                }
                let power = if members_as_terms { 1.0 } else { m.2.powi(j as i32) };
                let (c, d) = (m.0 * power, m.1.map(|x| x * power));
                for o in 0..per {
                    let w = weights[o * members.len() + mi];
                    let k = j * per + o;
                    psi[k] += c * w;
                    psi_abs[k] += c.abs() * w;
                    for i in 0..3 {
                        dpsi[k][i] += d[i] * w;
                    }
                    dpsi_abs[k] += norm3(&d) * w;
                }
            }
        }
        *work += Work(4.0 * COMPLEX * (terms * per * members.len()) as f64);
        Coefficients { phi, dphi, psi, dpsi, psi_abs, dpsi_abs, per, targets }
    }

    /// The node at the point from the fixed matrices (module documentation; `Tabled::contract`).
    pub(crate) fn contract_node(&self, point: &Point, fixed: &dyn FixedSource, terms: Terms) -> Result<Node, String> {
        self.contract_core(point, fixed, terms, None, true, false)
    }

    /// The contraction with, for the point fold, the folded blocks' own position dependence beyond s
    /// (`inner[axis][segment][J]`, `Plan::fixed_general`), added to the gradients beside φψF′∇s: the product rule's
    /// whole ∂M = R(∂H + (∂G₀ − ∂E_a)M) and its Doppler powers.
    /// `members_as_terms`: the source's term t is family member t's own resolvent (the point fold's), not the series'
    /// order t.
    pub(crate) fn contract_with(&self, point: &Point, fixed: &dyn FixedSource, terms: Terms, inner: Option<&[Vec<Vec<Vec<C64>>>; 3]>, members_as_terms: bool) -> Result<Node, String> {
        self.contract_core(point, fixed, terms, inner, true, members_as_terms)
    }

    /// The one kernel; `decay` false leaves out the decay products (`Node::set_decay`).
    fn contract_core(&self, point: &Point, fixed: &dyn FixedSource, terms: Terms, inner: Option<&[Vec<Vec<Vec<C64>>>; 3]>, decay: bool, members_as_terms: bool) -> Result<Node, String> {
        let plan = &self.plan;
        let n = plan.kept.len();
        let n2 = n * n;
        let slots = self.node_beats.len();
        let mut node = Node::empty(point.r, point.kappa, point.t, n, self.node_beats.clone(), STATES);
        let mut work = Work::default();
        // The direct generator terms and the frame.
        work += self.direct_generator(point, &mut |row, column, k, value, gradient| {
            node.elements[k * n2 + row * n + column] += value;
            for i in 0..3 {
                node.elements[(slots * (1 + i) + k) * n2 + row * n + column] += gradient[i];
            }
        });
        for (b, &s) in plan.kept.iter().enumerate() {
            node.elements[b * n + b] += C64::real(plan.frame_diagonal[s]);
        }
        // The pairs' A per slot (value, gradients); the channels by (class, axis) and slot.
        let mut a_val: Vec<Option<Mat>> = vec![None; slots];
        let mut a_grad: Vec<Option<[Mat; 3]>> = vec![None; slots];
        let mut channels: BTreeMap<(usize, usize), BTreeMap<usize, (Mat, [Mat; 3])>> = BTreeMap::new();
        let zero = || Mat { rows: n, cols: n, data: vec![C64::ZERO; n2] };
        work += self.direct_channels(point, &mut |class, axis, row, column, k, value, gradient| {
            let entry = channels.entry((class, axis)).or_default().entry(k).or_insert_with(|| (zero(), [zero(), zero(), zero()]));
            entry.0[(row, column)] += value;
            for i in 0..3 {
                entry.1[i][(row, column)] += gradient[i];
            }
        });
        let (rate_terms, friction_terms) = (terms.rate.min(fixed.terms()), terms.friction.min(fixed.terms()));
        let upto = rate_terms.max(friction_terms);
        for run in &plan.runs {
            let c = self.coefficients(point, run, upto, members_as_terms, &mut work);
            let si = run.segment;
            let cols = run.columns.len();
            let outputs = run.rows.len() * cols;
            match run.output {
                Output::Lift => {
                    let blk = &plan.blocks[run.block];
                    for j in 0..rate_terms {
                        let f = fixed.matrix(si, j);
                        let psi = c.psi[c.at(j, 0)];
                        if psi == C64::ZERO {
                            continue;
                        }
                        for (x, &state) in blk.states.iter().enumerate() {
                            for (ci, &a) in run.columns.iter().enumerate() {
                                let o = x * cols + ci;
                                if c.targets[o].is_none() {
                                    continue;
                                }
                                node.lift[(state, a)] += psi * f[o] * C64::cis(-run.phases[o] * point.t);
                            }
                        }
                        work += Work((COMPLEX * 2.0 + ELEMENTARY) * outputs as f64);
                    }
                }
                Output::Pair(_) | Output::Jump(_) => {
                    let axis = match run.output {
                        Output::Jump(li) => self.legs.channels[li].axis,
                        _ => 0,
                    };
                    let mut value = vec![C64::ZERO; outputs];
                    let mut gradient = vec![[C64::ZERO; 3]; outputs];
                    for j in 0..upto {
                        let f = fixed.matrix(si, j);
                        let fs = if j < friction_terms { Some(fixed.slope(si, j)) } else { None };
                        for o in 0..outputs {
                            if c.targets[o].is_none() {
                                continue;
                            }
                            let k = c.at(j, o);
                            let (psi, dpsi) = (c.psi[k], c.dpsi[k]);
                            if j < rate_terms {
                                value[o] += c.phi * psi * f[o];
                            }
                            if let Some(fs) = fs {
                                let pp = c.phi * psi;
                                for i in 0..3 {
                                    let own = inner.and_then(|m| m[i].get(si)).and_then(|m| m.get(j)).map_or(C64::ZERO, |m| m[o]);
                                    gradient[o][i] += (c.dphi[i] * psi + c.phi * dpsi[i]) * f[o] + pp * (fs[o] * point.ds[i] + own);
                                }
                            }
                        }
                        work += Work(10.0 * COMPLEX * outputs as f64);
                    }
                    for o in 0..outputs {
                        let Some((k, class)) = c.targets[o] else { continue };
                        let (b, a) = (run.rows[o / cols], run.columns[o % cols]);
                        match run.output {
                            Output::Pair(_) => {
                                a_val[k].get_or_insert_with(zero)[(b, a)] += value[o];
                                let g = a_grad[k].get_or_insert_with(|| [zero(), zero(), zero()]);
                                for i in 0..3 {
                                    g[i][(b, a)] += gradient[o][i];
                                }
                            }
                            _ => {
                                if value[o] == C64::ZERO && gradient[o].iter().all(|z| *z == C64::ZERO) {
                                    continue;
                                }
                                let entry = channels.entry((class, axis)).or_default().entry(k).or_insert_with(|| (zero(), [zero(), zero(), zero()]));
                                entry.0[(b, a)] += value[o];
                                for i in 0..3 {
                                    entry.1[i][(b, a)] += gradient[o][i];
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
        node.channels = channels
            .into_iter()
            .map(|((class, axis), parts)| Channel { class, axis, components: parts.into_iter().map(|(slot, (value, gradient))| ChannelPart { slot, value, gradient }).collect() })
            .collect();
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

    /// The direct generator terms at the point, the one writer (`contract_core`, `class_scales`): every leg's slow
    /// element within K at its coefficient, f(row, column, node slot, value, gradient). Work: 4·`COMPLEX` each.
    fn direct_generator(&self, point: &Point, f: &mut dyn FnMut(usize, usize, usize, C64, [C64; 3])) -> Work {
        let plan = &self.plan;
        let mut count = 0usize;
        for d in plan.direct.iter().filter(|d| !d.channel) {
            let Some(k) = d.slot.and_then(|k| self.node_slot[k]) else { continue };
            let leg = &self.legs.hamiltonian[d.leg];
            let x = leg.matrix[(plan.kept[d.row], plan.kept[d.column])];
            let (c, dc) = point.coef(leg.coef, 0);
            f(d.row, d.column, k, c * x, dc.map(|g| g * x));
            count += 1;
        }
        Work(4.0 * COMPLEX * count as f64)
    }

    /// The direct channel terms at the point, the one writer: every channel leg's element within K, W(ω) at its photon
    /// frequency, f(class, axis, row, column, node slot, value, gradient). Work: `ELEMENTARY` + 8·`COMPLEX` each.
    #[allow(clippy::type_complexity)]
    fn direct_channels(&self, point: &Point, f: &mut dyn FnMut(usize, usize, usize, usize, usize, C64, [C64; 3])) -> Work {
        let plan = &self.plan;
        let mut count = 0usize;
        for d in plan.direct.iter().filter(|d| d.channel) {
            let Some(k) = d.slot.and_then(|k| self.node_slot[k]) else { continue };
            let Some(class) = self.class_of(d.fast) else { continue };
            let leg = &self.legs.channels[d.leg];
            let (sb, sa) = (plan.kept[d.row], plan.kept[d.column]);
            let x = leg.matrix[(sb, sa)];
            let (c, dc) = point.coef(leg.coef, 0);
            let w_leg = if leg.coef == Coef::Tweezer { point.w_tw } else { 0.0 };
            let weight = photon_weight(self.photon(sb, sa, leg.frequency, w_leg));
            count += 1;
            if weight == 0.0 {
                continue;
            }
            f(class, leg.axis, d.row, d.column, k, c * x * weight, dc.map(|g| g * x * weight));
        }
        Work((ELEMENTARY + 8.0 * COMPLEX) * count as f64)
    }

    /// The value and gradient class of a run's outputs.
    fn classes_of(run: &Run) -> (ElementClass, ElementClass) {
        match run.output {
            Output::Pair(_) => (ElementClass::Generator, ElementClass::GeneratorGradient),
            Output::Jump(_) => (ElementClass::Jump, ElementClass::JumpGradient),
            Output::Lift => (ElementClass::Lift, ElementClass::LiftGradient),
        }
    }

    /// A run's output position (row state, column, node slot): a lift's row is its block's state, the others' a
    /// place in K.
    fn position(&self, run: &Run, o: usize, slot: usize) -> (usize, usize, usize) {
        let cols = run.columns.len();
        let row = run.rows[o / cols];
        let row = if run.output == Output::Lift { self.plan.blocks[run.block].states[row] } else { row };
        (row, run.columns[o % cols], slot)
    }

    /// Each element class's scales at the point (`Tabled::scales`, `13_node.md` §3): per position the numerator --
    /// the segments' left-leg row norms times the right legs' column norms times the coefficients' moduli (the value
    /// class |φ||ψ|, the gradient class |∇φ||ψ| + |φ||∇ψ| + |φ||ψ||∇s|), summed over the segments landing there -- and
    /// the element as the direct terms and the J = 0 table terms write it, at the positions the tables write (the
    /// prototype's `h_places`, impl-n `selected.rs` l.575–590; the value, the gradient's largest axis with the source's
    /// slope), before θ and the decay products; per class the largest numerator and the largest element modulus. The coefficients are the contraction's (`coefficients`), the direct terms its writers'. Work:
    /// counted.
    pub(crate) fn class_scales(&self, point: &Point, fixed: &dyn FixedSource) -> (Vec<ClassScale>, Work) {
        let plan = &self.plan;
        let mut work = Work::default();
        let ds = point.ds.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut sums: BTreeMap<(ElementClass, usize, usize, usize), (f64, C64)> = BTreeMap::new();
        for run in &plan.runs {
            let c = self.coefficients(point, run, 1, false, &mut work);
            let seg = &plan.segments[run.segment];
            let (value_class, gradient_class) = Rs::classes_of(run);
            let f = fixed.matrix(run.segment, 0);
            let fs = if run.output == Output::Lift { None } else { Some(fixed.slope(run.segment, 0)) };
            let cols = run.columns.len();
            let src = &plan.sources[run.segment];
            let column_norms: Vec<f64> = (0..cols).map(|ci| (0..src.right_columns.rows).map(|i| src.right_columns[(i, ci)].norm_sqr()).sum::<f64>().sqrt()).collect();
            for o in 0..run.rows.len() * cols {
                let Some((k, _)) = c.targets[o] else { continue };
                let key = self.position(run, o, k);
                let kk = c.at(0, o);
                let bound = seg.leg_row_norms[o / cols] * column_norms[o % cols];
                let e = sums.entry((value_class, key.0, key.1, key.2)).or_insert((0.0, C64::ZERO));
                e.0 += bound * c.phi.abs() * c.psi_abs[kk];
                e.1 += c.phi * c.psi[kk] * f[o];
                if let Some(fs) = fs {
                    let g: [C64; 3] = std::array::from_fn(|i| (c.dphi[i] * c.psi[kk] + c.phi * c.dpsi[kk][i]) * f[o] + c.phi * c.psi[kk] * fs[o] * point.ds[i]);
                    let largest = g.iter().copied().fold(C64::ZERO, |m, z| if z.abs() > m.abs() { z } else { m });
                    let e = sums.entry((gradient_class, key.0, key.1, key.2)).or_insert((0.0, C64::ZERO));
                    e.0 += bound * (norm3(&c.dphi) * c.psi_abs[kk] + c.phi.abs() * c.dpsi_abs[kk] + c.phi.abs() * c.psi_abs[kk] * ds);
                    e.1 += largest;
                }
            }
            work += Work(4.0 * COMPLEX * (run.rows.len() * cols) as f64);
        }
        // The direct terms where the tables write (the prototype's `h_places`, impl-n `selected.rs` l.575–590: the
        // largest over the positions the tables write, of the node's value there -- the direct entries first, then the
        // tables'); a position the tables do not write is not in the class's largest.
        let mut add = |key: (ElementClass, usize, usize, usize), value: C64| {
            if let Some(e) = sums.get_mut(&key) {
                e.1 += value;
            }
        };
        let axis_largest = |g: [C64; 3]| g.iter().copied().fold(C64::ZERO, |m, z| if z.abs() > m.abs() { z } else { m });
        work += self.direct_generator(point, &mut |row, column, k, value, gradient| {
            add((ElementClass::Generator, row, column, k), value);
            add((ElementClass::GeneratorGradient, row, column, k), axis_largest(gradient));
        });
        work += self.direct_channels(point, &mut |_, _, row, column, k, value, gradient| {
            add((ElementClass::Jump, row, column, k), value);
            add((ElementClass::JumpGradient, row, column, k), axis_largest(gradient));
        });
        let mut out: BTreeMap<ElementClass, ClassScale> = BTreeMap::new();
        for ((class, ..), (num, val)) in sums {
            let e = out.entry(class).or_insert(ClassScale { class, numerator: 0.0, largest: 0.0 });
            e.numerator = e.numerator.max(num);
            e.largest = e.largest.max(val.abs());
        }
        if let Some(e) = out.get_mut(&ElementClass::Lift) {
            e.largest = e.largest.max(1.0);
        }
        (out.into_values().collect(), work)
    }

    /// The node's interpolation bound per value class (`Tabled::interpolated`; the prototype's `Interpolated`): per
    /// position the sums over the segments landing there of |φ||ψ⁽ᴶ⁾|E_J (J < rate), (|∇φ||ψ⁽ᴶ⁾| + |φ||∇ψ⁽ᴶ⁾|)E_J and
    /// |φ||ψ⁽ᴶ⁾|E′_J|∇s| (J < friction), E and E′ the segment's entry bounds; per class the largest of each. The
    /// coefficients are the contraction's (`coefficients`). Work: counted.
    pub(crate) fn class_interpolations(&self, point: &Point, bounds: &[Vec<[f64; 2]>], terms: Terms) -> (Vec<ClassInterpolation>, Work) {
        let plan = &self.plan;
        let mut work = Work::default();
        let ds = point.ds.iter().map(|x| x * x).sum::<f64>().sqrt();
        let upto = terms.rate.max(terms.friction);
        let mut sums: BTreeMap<(ElementClass, usize, usize, usize), [f64; 3]> = BTreeMap::new();
        for run in &plan.runs {
            let held = bounds[run.segment].len().min(upto);
            let c = self.coefficients(point, run, held, false, &mut work);
            let (class, _) = Rs::classes_of(run);
            for o in 0..run.rows.len() * run.columns.len() {
                let Some((k, _)) = c.targets[o] else { continue };
                let key = self.position(run, o, k);
                let e = sums.entry((class, key.0, key.1, key.2)).or_insert([0.0; 3]);
                for j in 0..held {
                    let [ev, es] = bounds[run.segment][j];
                    let kk = c.at(j, o);
                    if j < terms.rate {
                        e[0] += c.phi.abs() * c.psi_abs[kk] * ev;
                    }
                    if j < terms.friction {
                        e[1] += (norm3(&c.dphi) * c.psi_abs[kk] + c.phi.abs() * c.dpsi_abs[kk]) * ev;
                        e[2] += c.phi.abs() * c.psi_abs[kk] * es * ds;
                    }
                }
            }
            work += Work((4 * held * run.rows.len() * run.columns.len()) as f64);
        }
        let mut out: BTreeMap<ElementClass, ClassInterpolation> = BTreeMap::new();
        for ((class, ..), [v, t, s]) in sums {
            let e = out.entry(class).or_insert(ClassInterpolation { class, values: 0.0, through_values: 0.0, slopes: 0.0 });
            e.values = e.values.max(v);
            e.through_values = e.through_values.max(t);
            e.slopes = e.slopes.max(s);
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
