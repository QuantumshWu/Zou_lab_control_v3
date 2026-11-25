//! The model fold's structure, made once (spec `12_structure_fold.md` §5.1, §5.4): K = P and Q, the folded blocks,
//! the segments and their outputs' slots, and the exact fixed matrices at an s (`fixed_at`).
//!
//! - **Fast parts**: a state's own n_s = `Floquet::fast(θ_s)`; an element b ← a of a component of key c has the fast
//!   index n = fast(c) − n_b + n_a, slow where it is zero (spec §4).
//! - **Folded blocks**: Q's connected components under G₀'s support, and K's states by their fast part (K's
//!   sidebands). A right leg's element into a Q block is always folded; into a K part of fast part m it is folded where
//!   fast(c) + n_a ≠ m (the element is fast), and kept as a direct term otherwise.
//! - **G₀(s) = B + s·S** per block, by construction (`13_node.md` §2.2): B the bare part with the other forms at the
//!   focus and the physical decay, S the tweezer's intensity part (its outside form at the focus and the unit fold's
//!   pair) with the tweezer channels' decay. Column a's energy E_a(s) = Re B_aa + s·e_a, e_a = Re S_aa; a block is
//!   kept once per distinct e of its columns with S − e in its affine form, so that a column's z = E_a(0) + f_c is
//!   constant in s and exact; one segment per column (no column offset but the other forms' ΔE). The other light's
//!   position-dependent parts are ΔG and ΔE (`bounds.rs`); the point fold takes them exactly (`Rs::point`).
//! - **Channel beats**: a channel's components carry their beats relative to its channel's reference beat (the
//!   first element of its fast index met): a jump operator's overall phase is free (L → e^{iφ(t)}L leaves the Lindblad
//!   form), the components' relative beats are kept as they are, so `Node::set_decay`'s products land on the true
//!   differences Ω_k − Ω_k′ and the node carries the slow beats alone.
//! - **Segments**: per block B, right leg r and left leg ℓ (a Hamiltonian leg: the generator's pairs; a channel leg:
//!   the jumps; none: the lift), the columns a ∈ K that r folds into B: the fixed matrix F_J[b, a] =
//!   ℓ[b, B]·R(z_a(s), s)^{J+1}·r[B, a], and its derivative in s (the gradient classes), d/ds R^{J+1} =
//!   Σ_{k=0}^{J} R^{k+1}(S − e_a)R^{J+1−k}, e_a = dE_a/ds (the block's own S − e). Each output (b, a) of a segment has its slot (the beat of
//!   its total key ℓ.key + r.key − θ_b + θ_a, the lab-frequency slot, `slots.rs`) or none: a fast pair (fourth order,
//!   not in the model), a structural zero, a dropped beat.

use super::dense::{from_fn, times, zeros, Spectrum};
use super::legs::{Leg, Legs};
use super::slots::Slots;
use crate::tables::{Affine, ElementClass, Fixed, Segment};
use motion_atom::{Floquet, STATES};
use motion_core::{Mat, Work, C64, COMPLEX};

/// A folded block: its states (indices into the 32) and, for a K part, its fast part.
#[derive(Clone, Debug)]
pub(crate) struct Block {
    pub states: Vec<usize>,
    /// None for a Q block; Some(m) for K's part of fast part m.
    pub part: Option<[i64; 2]>,
    /// e, the intensity slope of its columns' energy (rad/µs): the block's affine generator is taken with it,
    /// G₀(s) − s·e = B + s·(S − e), so that its columns' z = E_a(0) + f_c is constant in s (one block per distinct e).
    pub slope: f64,
}

/// What a segment's outputs are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Output {
    /// The generator's pair with a Hamiltonian leg on the left (an index into `Legs::hamiltonian`).
    Pair(usize),
    /// A channel's folded element with a channel leg on the left (an index into `Legs::channels`).
    Jump(usize),
    /// The lift: the folded amplitude itself.
    Lift,
}

/// One segment's fold-side data beside the tables' `Segment`.
#[derive(Clone, Debug)]
pub(crate) struct Run {
    pub block: usize,
    /// The right leg (an index into `Legs::hamiltonian`).
    pub right: usize,
    pub output: Output,
    /// Whether this segment is the s-derivative of the previous one (the gradient classes).
    pub derivative: bool,
    /// The columns (indices into K).
    pub columns: Vec<usize>,
    /// The rows: indices into K (a pair or a jump) or into the block's states (the lift).
    pub rows: Vec<usize>,
    /// Per output (row, column), row-major: its slot, or None where it is not in the model.
    pub slots: Vec<Option<usize>>,
    /// Per output its fast index, for a jump (its channel); [0, 0] otherwise.
    pub fast: Vec<[i64; 2]>,
    /// Per output of a lift its phase frequency, the value of r.key − θ_B + θ_a (rad/µs); empty otherwise.
    pub phases: Vec<f64>,
}

/// A direct term: an element b ← a of a leg within K, kept (slow, for the generator) or into its channel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Direct {
    /// The leg: a Hamiltonian leg (`channel` false) or a channel leg.
    pub leg: usize,
    pub channel: bool,
    /// b, a (indices into K).
    pub row: usize,
    pub column: usize,
    /// Its slot; None where it is not in the model (masked).
    pub slot: Option<usize>,
    /// Its fast index (a channel's).
    pub fast: [i64; 2],
}

/// The model fold's plan (module documentation).
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    /// K = P (indices into the 32, ascending) and per state its place in K.
    pub kept: Vec<usize>,
    pub place: Vec<Option<usize>>,
    /// Per state its fast part n_s.
    pub fast: Vec<[i64; 2]>,
    pub blocks: Vec<Block>,
    pub affine: Vec<Affine>,
    /// Per state E(0) = Re bare_ss and e = Re S_ss (rad/µs).
    pub energy: Vec<f64>,
    pub slope: Vec<f64>,
    pub segments: Vec<Segment>,
    pub runs: Vec<Run>,
    pub direct: Vec<Direct>,
    pub slots: Slots,
    /// Per state −value(θ_s), the rest slot's diagonal frame term (rad/µs).
    pub frame_diagonal: Vec<f64>,
    /// Per channel fast index the reference beat its components are counted from (a vector over the frame's
    /// coordinates): a jump operator's overall phase is free (L → e^{iφ(t)}L leaves the Lindblad form), so a
    /// channel's components carry their beats relative to it -- the slow beats alone, not the photon's optical one.
    pub channel_refs: std::collections::BTreeMap<[i64; 2], Vec<i64>>,
}

/// A fast part's sum.
fn add(a: [i64; 2], b: [i64; 2]) -> [i64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

/// The key sum of two legs.
pub(crate) fn key_sum(a: &[i32], b: &[i32]) -> Vec<i32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// The 32-state matrices of the affine generator: B = bare + Σ_{ω≠tw} O_ω(E_ω(0)) − (i/2)Γ_phys,
/// S = (O_tw(0) + T) − (i/2)Γ_tw.
pub(crate) fn generators(legs: &Legs, decay: &Mat, tweezer_decay: &Mat) -> (Mat, Mat) {
    let mut bare = legs.hamiltonian.iter().find(|l| l.coef == super::legs::Coef::One).map(|l| l.matrix.clone()).unwrap_or_else(|| zeros(STATES, STATES));
    // The other forms at the focus: bare + Σ x_i(0)·O_i, so that at the focus B + S is the static generator itself.
    for l in &legs.hamiltonian {
        if let super::legs::Coef::Outside { form, i } = l.coef {
            bare.add_scaled(C64::real(legs.focus[form][i]), &l.matrix);
        }
    }
    let s = legs.hamiltonian.iter().find(|l| l.coef == super::legs::Coef::Intensity).map(|l| l.matrix.clone()).unwrap_or_else(|| zeros(STATES, STATES));
    let half = C64::new(0.0, -0.5);
    (
        from_fn(STATES, STATES, |i, j| bare[(i, j)] + half * decay[(i, j)]),
        from_fn(STATES, STATES, |i, j| s[(i, j)] + half * tweezer_decay[(i, j)]),
    )
}

/// The connected components of `states` under the support of the matrices (off the diagonal, either direction).
pub(crate) fn components(states: &[usize], linked: &dyn Fn(usize, usize) -> bool) -> Vec<Vec<usize>> {
    let mut seen = vec![false; states.len()];
    let mut out = Vec::new();
    for start in 0..states.len() {
        if seen[start] {
            continue;
        }
        let mut block = vec![start];
        seen[start] = true;
        let mut k = 0;
        while k < block.len() {
            let i = block[k];
            for j in 0..states.len() {
                if !seen[j] && (linked(states[i], states[j]) || linked(states[j], states[i])) {
                    seen[j] = true;
                    block.push(j);
                }
            }
            k += 1;
        }
        let mut b: Vec<usize> = block.into_iter().map(|i| states[i]).collect();
        b.sort_unstable();
        out.push(b);
    }
    out
}

impl Plan {
    /// The plan of the fold of P (module documentation): every segment whose fixed matrix is not zero by the
    /// selection rules, its outputs' slots by the frame (`Slots::of` decides the beats; the structure's zero and drop
    /// tiers mask outputs afterwards, `mask`). Work: none counted (integer and support bookkeeping).
    pub(crate) fn draft(legs: &Legs, frame: &Floquet, p: &[usize], b: &Mat, s: &Mat, slots: Slots) -> Plan {
        let slots = slots;
        let kept: Vec<usize> = p.to_vec();
        let mut place = vec![None; STATES];
        for (i, &k) in kept.iter().enumerate() {
            place[k] = Some(i);
        }
        let fast: Vec<[i64; 2]> = frame.state_fast.clone();
        let q: Vec<usize> = (0..STATES).filter(|x| place[*x].is_none()).collect();
        let mut blocks: Vec<Block> = components(&q, &|i, j| b[(i, j)] != C64::ZERO || s[(i, j)] != C64::ZERO).into_iter().map(|states| Block { states, part: None, slope: 0.0 }).collect();
        let mut parts: Vec<[i64; 2]> = kept.iter().map(|&x| fast[x]).collect();
        parts.sort_unstable();
        parts.dedup();
        for m in parts {
            blocks.push(Block { states: kept.iter().copied().filter(|&x| fast[x] == m).collect(), part: Some(m), slope: 0.0 });
        }
        let base = blocks;
        let energy: Vec<f64> = (0..STATES).map(|x| b[(x, x)].re).collect();
        let slope: Vec<f64> = (0..STATES).map(|x| s[(x, x)].re).collect();
        let frame_diagonal: Vec<f64> = (0..STATES).map(|x| -slots.value_of(&frame.states[x])).collect();
        let mut plan = Plan { kept, place, fast, blocks: Vec::new(), affine: Vec::new(), energy, slope, segments: Vec::new(), runs: Vec::new(), direct: Vec::new(), slots, frame_diagonal, channel_refs: Default::default() };
        plan.push_direct(legs, frame);
        // Per base block and right leg its folded columns, each one segment (its z exact, no column offset), in the
        // block of its column's slope.
        for blk in &base {
            for (ri, r) in legs.hamiltonian.iter().enumerate() {
                for a in plan.folded_columns(blk, r) {
                    let e = plan.slope[plan.kept[a]];
                    let bi = match plan.blocks.iter().position(|x| x.states == blk.states && x.part == blk.part && x.slope.to_bits() == e.to_bits()) {
                        Some(i) => i,
                        None => {
                            let d = blk.states.len();
                            let mut sp = sub(s, &blk.states);
                            for i in 0..d {
                                sp[(i, i)] -= C64::real(e);
                            }
                            plan.blocks.push(Block { states: blk.states.clone(), part: blk.part, slope: e });
                            plan.affine.push(Affine { b: sub(b, &blk.states), s: sp });
                            plan.blocks.len() - 1
                        }
                    };
                    for (li, l) in legs.hamiltonian.iter().enumerate() {
                        plan.push(legs, frame, bi, ri, Output::Pair(li), l, &[a]);
                    }
                    for (li, l) in legs.channels.iter().enumerate() {
                        plan.push(legs, frame, bi, ri, Output::Jump(li), l, &[a]);
                    }
                    plan.push_lift(legs, frame, bi, ri, &[a]);
                }
            }
        }
        plan
    }

    /// The columns of K that the right leg r folds into block bi: a nonzero element into the block that is fast (a
    /// Q block: always).
    fn folded_columns(&self, blk: &Block, r: &Leg) -> Vec<usize> {
        (0..self.kept.len())
            .filter(|&a| {
                let col = self.kept[a];
                let into = blk.states.iter().any(|&x| r.matrix[(x, col)] != C64::ZERO);
                into && match blk.part {
                    None => true,
                    Some(m) => add(r.fast, self.fast[col]) != m,
                }
            })
            .collect()
    }

    /// Pushes the segment (block, right leg, left leg) and its derivative where some output is in the model.
    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, legs: &Legs, frame: &Floquet, bi: usize, ri: usize, output: Output, l: &Leg, columns: &[usize]) {
        let blk = self.blocks[bi].clone();
        let r = &legs.hamiltonian[ri];
        let rows: Vec<usize> = (0..self.kept.len()).filter(|&b| blk.states.iter().any(|&x| l.matrix[(self.kept[b], x)] != C64::ZERO)).collect();
        if rows.is_empty() {
            return;
        }
        let total = key_sum(&l.key, &r.key);
        let kt = frame.fast(&total);
        let mut slots = Vec::with_capacity(rows.len() * columns.len());
        let mut fasts = Vec::with_capacity(rows.len() * columns.len());
        for &b in &rows {
            for &a in columns {
                let (sb, sa) = (self.kept[b], self.kept[a]);
                let n = [kt[0] - self.fast[sb][0] + self.fast[sa][0], kt[1] - self.fast[sb][1] + self.fast[sa][1]];
                let slow = n == [0, 0];
                let slot = match output {
                    Output::Pair(_) if !slow => None,
                    Output::Pair(_) => {
                        // The adjoint a ← b lies on the opposite beat: register it beside.
                        let minus: Vec<i32> = total.iter().map(|x| -x).collect();
                        self.slots.slot(&minus, &frame.states[sa], &frame.states[sb]);
                        Some(self.slots.slot(&total, &frame.states[sb], &frame.states[sa]))
                    }
                    _ => Some(self.channel_slot(n, &total, &frame.states[sb], &frame.states[sa])),
                };
                slots.push(slot);
                fasts.push(n);
            }
        }
        if slots.iter().all(|s| s.is_none()) {
            return;
        }
        let (class, gradient) = match output {
            Output::Pair(_) => (ElementClass::Generator, ElementClass::GeneratorGradient),
            Output::Jump(_) => (ElementClass::Jump, ElementClass::JumpGradient),
            Output::Lift => unreachable!(),
        };
        let row_norms: Vec<f64> = rows.iter().map(|&b| blk.states.iter().map(|&x| l.matrix[(self.kept[b], x)].norm_sqr()).sum::<f64>().sqrt()).collect();
        let (z0, offset) = self.column_energies(legs, r, columns);
        for (derivative, c) in [(false, class), (true, gradient)] {
            self.segments.push(Segment { block: bi, z0, column_offset: offset, rows: rows.len(), cols: columns.len(), hermitian_half: false, class: c, leg_row_norms: row_norms.clone() });
            self.runs.push(Run { block: bi, right: ri, output, derivative, columns: columns.to_vec(), rows: rows.clone(), slots: slots.clone(), fast: fasts.clone(), phases: Vec::new() });
        }
    }

    /// Pushes the lift segment of (block, right leg): rows the block's states, each output on the beat of
    /// r.key − θ_B + θ_a (its phase at the node's time).
    fn push_lift(&mut self, legs: &Legs, frame: &Floquet, bi: usize, ri: usize, columns: &[usize]) {
        let blk = &self.blocks[bi];
        let r = &legs.hamiltonian[ri];
        let rows: Vec<usize> = (0..blk.states.len()).collect();
        let mut phases = Vec::new();
        for &x in &blk.states {
            for &a in columns {
                phases.push(self.slots.value_of(&Slots::beat(&r.key, &frame.states[x], &frame.states[self.kept[a]])));
            }
        }
        let slots = vec![Some(0); phases.len()];
        let (z0, offset) = self.column_energies(legs, r, columns);
        self.segments.push(Segment { block: bi, z0, column_offset: offset, rows: rows.len(), cols: columns.len(), hermitian_half: false, class: ElementClass::Lift, leg_row_norms: vec![1.0; rows.len()] });
        self.runs.push(Run { block: bi, right: ri, output: Output::Lift, derivative: false, columns: columns.to_vec(), rows, slots, fast: Vec::new(), phases });
    }

    /// The direct terms: every leg's elements within K, a Hamiltonian leg's where slow, a channel leg's each into the
    /// channel of its fast index.
    fn push_direct(&mut self, legs: &Legs, frame: &Floquet) {
        let n = self.kept.len();
        for (channel, list) in [(false, &legs.hamiltonian), (true, &legs.channels)] {
            for (li, l) in list.iter().enumerate() {
                for b in 0..n {
                    for a in 0..n {
                        let (sb, sa) = (self.kept[b], self.kept[a]);
                        if l.matrix[(sb, sa)] == C64::ZERO {
                            continue;
                        }
                        let nf = [l.fast[0] - self.fast[sb][0] + self.fast[sa][0], l.fast[1] - self.fast[sb][1] + self.fast[sa][1]];
                        if !channel && nf != [0, 0] {
                            continue;
                        }
                        let slot = if channel { self.channel_slot(nf, &l.key, &frame.states[sb], &frame.states[sa]) } else { self.slots.slot(&l.key, &frame.states[sb], &frame.states[sa]) };
                        self.direct.push(Direct { leg: li, channel, row: b, column: a, slot: Some(slot), fast: nf });
                    }
                }
            }
        }
    }

    /// A channel element's slot: its beat v = key − θ_b + θ_a less its channel's reference beat (the first element of
    /// that fast index met sets it).
    fn channel_slot(&mut self, n: [i64; 2], key: &[i32], theta_b: &[i64], theta_a: &[i64]) -> usize {
        let v = Slots::beat(key, theta_b, theta_a);
        let reference = self.channel_refs.entry(n).or_insert_with(|| v.clone());
        let relative: Vec<i64> = v.iter().zip(reference.iter()).map(|(x, r)| x - r).collect();
        self.slots.slot_of_vector(&relative)
    }

    /// z₀ = E_a(0) + f_c of the segment's column (its slope is in its block's affine generator) and |ΔE|, the bound
    /// of its energy's change by the other forms over the reach, Σ 2·x̄_i·|O_i,aa| (`fold/bounds.rs`).
    fn column_energies(&self, legs: &Legs, r: &Leg, columns: &[usize]) -> (f64, f64) {
        let a = columns[0];
        let x = self.kept[a];
        let mut offset = 0.0;
        for l in &legs.hamiltonian {
            if let super::legs::Coef::Outside { form, i } = l.coef {
                offset += 2.0 * legs.bounds[form][i] * l.matrix[(x, x)].abs();
            }
        }
        (self.z(a, r, 0.0), offset)
    }

    /// Column a's z: E_a(0) + f_c, constant in s (the block's affine generator carries the column's slope).
    pub(crate) fn z(&self, a: usize, r: &Leg, _s: f64) -> f64 {
        let x = self.kept[a];
        self.energy[x] + r.frequency
    }

    /// The exact fixed matrices at s for J = 0..terms (`Tabled::fixed_at`). Work: per block one spectrum, per
    /// segment and column the products, counted.
    pub(crate) fn fixed_at(&self, legs: &Legs, s: f64, terms: usize) -> Result<(Fixed, Work), String> {
        let (spectra, mut work) = self.spectra_at(s)?;
        let (fixed, w) = self.fixed_from(legs, &spectra, s, None, terms);
        work += w;
        Ok((fixed, work))
    }

    /// Every block's spectrum at s and its Ŝ = W·S·V (the intensity part in the eigenbasis). Work: counted.
    pub(crate) fn spectra_at(&self, s: f64) -> Result<(Vec<(Spectrum, Mat)>, Work), String> {
        self.spectra_with(s, None)
    }

    /// The spectra at s with ΔG (32 × 32) added to every block's generator: the point fold's exact generator.
    pub(crate) fn spectra_with(&self, s: f64, delta: Option<&Mat>) -> Result<(Vec<(Spectrum, Mat)>, Work), String> {
        let mut work = Work::default();
        let mut out = Vec::with_capacity(self.blocks.len());
        for (a, blk) in self.affine.iter().zip(&self.blocks) {
            let g = from_fn(a.b.rows, a.b.cols, |i, j| {
                let extra = delta.map_or(C64::ZERO, |d| d[(blk.states[i], blk.states[j])]);
                a.b[(i, j)] + a.s[(i, j)] * s + extra
            });
            let (sp, w) = Spectrum::of(&g).map_err(|e| format!("a folded block's spectrum did not converge ({e:?})"))?;
            work += w;
            let (ws, w1) = Mat::mul(&sp.eig.left, &a.s);
            let (hat, w2) = Mat::mul(&ws, &sp.eig.right);
            work += w1 + w2;
            out.push((sp, hat));
        }
        Ok((out, work))
    }

    /// The Doppler series' ratio bound at s: max over the runs' columns of κ₂(V)·max_i |ρ_i(z_a)|, the bound of
    /// ‖R(z_a)‖₂ (times |δ| it is the series' ρ, `13_node.md` §3). Work: per column its ρ.
    pub(crate) fn resolvent_bound(&self, legs: &Legs, spectra: &[(Spectrum, Mat)], s: f64, shift: Option<&[f64]>) -> (f64, Work) {
        let mut most = 0.0_f64;
        let mut work = Work::default();
        for run in self.runs.iter().filter(|r| r.output == Output::Lift) {
            let (sp, _) = &spectra[run.block];
            let r = &legs.hamiltonian[run.right];
            let blk = &self.blocks[run.block];
            for &a in &run.columns {
                let dz = shift.map_or(0.0, |d| d[self.kept[a]]);
                let (rho, w) = sp.rho(C64::real(self.z(a, r, s) + dz));
                work += w;
                // Over the components the column's leg reaches alone (`dense::times`).
                let v: Vec<C64> = blk.states.iter().map(|&x| r.matrix[(x, self.kept[a])]).collect();
                let (wd, w) = sp.eig.left.apply(&v);
                work += w;
                let largest = rho.iter().zip(&wd).filter(|(_, x)| **x != C64::ZERO).map(|(z, _)| z.abs()).fold(0.0, f64::max);
                most = most.max(sp.eig.kappa2 * largest);
            }
        }
        (most, work)
    }

    /// The fixed matrices from the spectra at s (`fixed_at`'s second half). Work: counted.
    pub(crate) fn fixed_from(&self, legs: &Legs, spectra: &[(Spectrum, Mat)], s: f64, shift: Option<&[f64]>, terms: usize) -> (Fixed, Work) {
        self.fixed_general(legs, spectra, s, shift, None, terms)
    }

    /// The derivative runs' matrices with another inner matrix than the block's intensity part: per block its
    /// eigenbasis form Ŵ·A·V of A = ∂_iΔG_BB, per state the offset ∂_iΔE_a -- the folded blocks' own position
    /// dependence beyond s, ℓ·Σ_k R^{k+1}(∂_iΔG − ∂_iΔE_a)R^{J+1−k}·r (the point fold's, `Rs::point`); the other
    /// runs' entries empty. Work: counted.
    pub(crate) fn fixed_inner(&self, legs: &Legs, spectra: &[(Spectrum, Mat)], s: f64, shift: &[f64], inner: &[Mat], offset: &[f64], terms: usize) -> (Fixed, Work) {
        self.fixed_general(legs, spectra, s, Some(shift), Some((inner, offset)), terms)
    }

    /// `fixed_from` and `fixed_inner` (one loop).
    #[allow(clippy::too_many_arguments)]
    fn fixed_general(&self, legs: &Legs, spectra: &[(Spectrum, Mat)], s: f64, shift: Option<&[f64]>, inner: Option<(&[Mat], &[f64])>, terms: usize) -> (Fixed, Work) {
        let mut work = Work::default();
        let mut matrices = Vec::with_capacity(self.runs.len());
        for run in &self.runs {
            if inner.is_some() && !run.derivative {
                matrices.push(Vec::new());
                continue;
            }
            let blk = &self.blocks[run.block];
            let (sp, hat) = &spectra[run.block];
            let d = blk.states.len();
            let r = &legs.hamiltonian[run.right];
            // ℓV (rows × d), or V itself for the lift.
            let lv = match run.output {
                Output::Lift => sp.eig.right.clone(),
                Output::Pair(li) | Output::Jump(li) => {
                    let l = match run.output {
                        Output::Pair(_) => &legs.hamiltonian[li],
                        _ => &legs.channels[li],
                    };
                    let lb = from_fn(run.rows.len(), d, |i, j| l.matrix[(self.kept[run.rows[i]], blk.states[j])]);
                    let (m, w) = Mat::mul(&lb, &sp.eig.right);
                    work += w;
                    m
                }
            };
            let mut per_j: Vec<Vec<C64>> = vec![vec![C64::ZERO; run.rows.len() * run.columns.len()]; terms];
            for (ci, &a) in run.columns.iter().enumerate() {
                let col = self.kept[a];
                let v: Vec<C64> = blk.states.iter().map(|&x| r.matrix[(x, col)]).collect();
                let (wd, w) = sp.eig.left.apply(&v);
                work += w;
                let dz = shift.map_or(0.0, |d| d[col]);
                let (rho, w) = sp.rho(C64::real(self.z(a, r, s) + dz));
                work += w;
                for (j, out) in per_j.iter_mut().enumerate() {
                    let u: Vec<C64> = if !run.derivative {
                        wd.iter().zip(&rho).map(|(&x, &p)| times(x, pow(p, j + 1))).collect()
                    } else {
                        // Σ_k diag(ρ^{k+1})·(Ŝ − c)·diag(ρ^{J+1−k})·Wd: Ŝ = W·(S − e)·V the block's intensity part
                        // (c = 0), or the inner matrix given with its column offset c.
                        let (inner_hat, c) = match inner {
                            Some((m, o)) => (&m[run.block], o[col]),
                            None => (hat, 0.0),
                        };
                        let mut acc = vec![C64::ZERO; d];
                        for k in 0..=j {
                            let y: Vec<C64> = wd.iter().zip(&rho).map(|(&x, &p)| times(x, pow(p, j + 1 - k))).collect();
                            let (mut sy, w) = inner_hat.apply(&y);
                            work += w;
                            for (i, z) in sy.iter_mut().enumerate() {
                                *z = times(*z - y[i] * c, pow(rho[i], k + 1));
                                acc[i] += *z;
                            }
                        }
                        acc
                    };
                    let (col_out, w) = lv.apply(&u);
                    work += w + Work(COMPLEX * d as f64 * (j + 2) as f64);
                    for (ri, x) in col_out.iter().enumerate() {
                        out[ri * run.columns.len() + ci] = *x;
                    }
                }
            }
            matrices.push(per_j);
        }
        (Fixed { terms, matrices }, work)
    }
}

/// zᵏ by repeated products (k small).
fn pow(z: C64, k: usize) -> C64 {
    let mut out = C64::ONE;
    for _ in 0..k {
        out *= z;
    }
    out
}

/// The submatrix on `states` (rows and columns).
fn sub(m: &Mat, states: &[usize]) -> Mat {
    from_fn(states.len(), states.len(), |i, j| m[(states[i], states[j])])
}

