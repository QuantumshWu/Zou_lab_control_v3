//! The model fold's structure, made once (spec `12_structure_fold.md` §5.1, §5.4; `13_node.md` §2.2): K = P and Q,
//! the folded blocks, the segments and the outputs that read them, and the exact fixed matrices at an s.
//!
//! - **Fast parts**: a state's own n_s (`Floquet::state_fast`); an element b ← a of a component of key c has the fast
//!   index n = fast(c) − n_b + n_a, slow where it is zero (spec §4).
//! - **Folded blocks**: Q's connected components under G₀'s support, and K's states by their fast part (K's
//!   sidebands), each once. A right leg's element into a Q block is always folded; into a K part of fast part m it is
//!   folded where fast(c) + n_a ≠ m (the element is fast), and kept as a direct term otherwise.
//! - **G₀(s) = B + s·S** per block, by construction: B the bare part with the other forms at the focus and the physical
//!   decay, S the tweezer's intensity part (its outside form at the focus and the unit fold's pair) with the tweezer
//!   channels' decay. A column's z is exact on the table's side, z_a(s) = E_a(0) + f₀ + s·e_a (E_a(0) = Re B_aa,
//!   e_a = Re S_aa; `Segment::columns`), as the prototype's z₀ = E_a(s) + f₀; the other light's position-dependent
//!   parts are ΔG and ΔE (`bounds.rs`), the point fold's exactly (`Rs::point`).
//! - **Segments** (the prototype's families, PLAN_FINAL l.270): one per block, amplitude leg (a carrier's dipole
//!   component -- the field's rank: its beams span it --, a static form's) and left matrix (a carrier's D_q† is one
//!   matrix for every family; a channel's emission axis; none for the lift), over every column the amplitude folds
//!   into the block: F_J[b, a] = ℓ[b, B]·R(z_a(s), s)^{J+1}·r[B, a]. The outputs that read a segment (`Run`) -- one
//!   per left leg with that matrix -- carry their coefficients and slots. A segment has no derivative twin: its slope
//!   in s, Σ_{k=0}^{J} R^{k+1}(S − e_a)R^{J+1−k}, is the source's (`FixedSource::slope`; the tables' interpolants'
//!   own slope, as the prototype's P′).
//! - **Channel beats**: a channel's components carry their beats relative to its channel's reference beat (a jump
//!   operator's overall phase is free), so `Node::set_decay`'s products land on the true differences Ω_k − Ω_k′.

use super::dense::{from_fn, times, zeros, Spectrum};
use super::legs::{Coef, Leg, Legs};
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
}

/// What a run's outputs are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Output {
    /// The generator's pair with a Hamiltonian leg on the left (an index into `Legs::hamiltonian`).
    Pair(usize),
    /// A channel's folded element with a channel leg on the left (an index into `Legs::channels`).
    Jump(usize),
    /// The lift: the folded amplitude itself.
    Lift,
}

/// One segment's fold-side data (beside the tables' `Segment`): what its fixed matrix is made of.
#[derive(Clone, Debug)]
pub(crate) struct Source {
    pub block: usize,
    /// The amplitude (right) leg (an index into `Legs::hamiltonian`).
    pub right: usize,
    /// The columns (indices into K) and the rows: indices into K (a pair or a jump) or the block's states (the lift).
    pub columns: Vec<usize>,
    pub rows: Vec<usize>,
    /// L (rows × d): the left matrix on the block's states, the identity's rows for the lift; U (d × cols): the right
    /// leg's columns on the block (`Tabled::legs`).
    pub left: Mat,
    pub right_columns: Mat,
    pub lift: bool,
}

/// One run: the outputs of one left leg reading one segment.
#[derive(Clone, Debug)]
pub(crate) struct Run {
    /// The segment it reads (an index into `Plan::segments`).
    pub segment: usize,
    pub block: usize,
    /// The right leg (an index into `Legs::hamiltonian`).
    pub right: usize,
    pub output: Output,
    /// Kept for the readers that filter on it: no run is a derivative twin any more (the slope is the source's).
    pub derivative: bool,
    /// The columns (indices into K) and the rows (as `Source`).
    pub columns: Vec<usize>,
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
    /// Per state E(0) = Re B_ss and e = Re S_ss (rad/µs).
    pub energy: Vec<f64>,
    pub slope: Vec<f64>,
    pub segments: Vec<Segment>,
    pub sources: Vec<Source>,
    pub runs: Vec<Run>,
    pub direct: Vec<Direct>,
    pub slots: Slots,
    /// Per state −value(θ_s), the rest slot's diagonal frame term (rad/µs).
    pub frame_diagonal: Vec<f64>,
    /// Per channel fast index the reference beat its components are counted from.
    pub channel_refs: std::collections::BTreeMap<[i64; 2], Vec<i64>>,
}

/// The exact fixed matrices of every segment at one s, their slopes in s, and for the point fold the folded blocks'
/// own position dependence beyond s per axis (`Plan::fixed_general`).
#[derive(Clone, Debug)]
pub(crate) struct Exact {
    pub fixed: Fixed,
    /// `inner[axis][segment][J]`: ℓ·Σ_k R^{k+1}(∂_iΔG − ∂_iΔE_a)R^{J+1−k}·r; empty where not asked.
    pub inner: [Vec<Vec<Vec<C64>>>; 3],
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
    let mut bare = legs.hamiltonian.iter().find(|l| l.coef == Coef::One).map(|l| l.matrix.clone()).unwrap_or_else(|| zeros(STATES, STATES));
    // The other forms at the focus: bare + Σ x_i(0)·O_i, so that at the focus B + S is the static generator itself.
    for l in &legs.hamiltonian {
        if let Coef::Outside { form, i } = l.coef {
            bare.add_scaled(C64::real(legs.focus[form][i]), &l.matrix);
        }
    }
    let s = legs.hamiltonian.iter().find(|l| l.coef == Coef::Intensity).map(|l| l.matrix.clone()).unwrap_or_else(|| zeros(STATES, STATES));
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
    /// selection rules, its outputs' slots by the frame (the structure's zero and drop tiers mask outputs afterwards).
    /// Work: none counted (integer and support bookkeeping).
    pub(crate) fn draft(legs: &Legs, frame: &Floquet, p: &[usize], b: &Mat, s: &Mat, slots: Slots) -> Plan {
        let kept: Vec<usize> = p.to_vec();
        let mut place = vec![None; STATES];
        for (i, &k) in kept.iter().enumerate() {
            place[k] = Some(i);
        }
        let fast: Vec<[i64; 2]> = frame.state_fast.clone();
        let q: Vec<usize> = (0..STATES).filter(|x| place[*x].is_none()).collect();
        let mut blocks: Vec<Block> = components(&q, &|i, j| b[(i, j)] != C64::ZERO || s[(i, j)] != C64::ZERO).into_iter().map(|states| Block { states, part: None }).collect();
        let mut parts: Vec<[i64; 2]> = kept.iter().map(|&x| fast[x]).collect();
        parts.sort_unstable();
        parts.dedup();
        for m in parts {
            blocks.push(Block { states: kept.iter().copied().filter(|&x| fast[x] == m).collect(), part: Some(m) });
        }
        let affine: Vec<Affine> = blocks.iter().map(|blk| Affine { b: sub(b, &blk.states), s: sub(s, &blk.states) }).collect();
        let energy: Vec<f64> = (0..STATES).map(|x| b[(x, x)].re).collect();
        let slope: Vec<f64> = (0..STATES).map(|x| s[(x, x)].re).collect();
        let frame_diagonal: Vec<f64> = (0..STATES).map(|x| -slots.value_of(&frame.states[x])).collect();
        let mut plan = Plan {
            kept,
            place,
            fast,
            blocks,
            affine,
            energy,
            slope,
            segments: Vec::new(),
            sources: Vec::new(),
            runs: Vec::new(),
            direct: Vec::new(),
            slots,
            frame_diagonal,
            channel_refs: Default::default(),
        };
        plan.push_direct(legs, frame);
        for bi in 0..plan.blocks.len() {
            let blk = plan.blocks[bi].clone();
            for (ri, r) in legs.hamiltonian.iter().enumerate() {
                let columns = plan.folded_columns(&blk, r);
                if columns.is_empty() {
                    continue;
                }
                for (li, l) in legs.hamiltonian.iter().enumerate() {
                    plan.push(legs, frame, bi, ri, Output::Pair(li), l, &columns);
                }
                for (li, l) in legs.channels.iter().enumerate() {
                    plan.push(legs, frame, bi, ri, Output::Jump(li), l, &columns);
                }
                plan.push_lift(legs, frame, bi, ri, &columns);
            }
        }
        plan
    }

    /// The columns of K that the right leg r folds into a block: a nonzero element into the block that is fast (a Q
    /// block: always).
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

    /// The segment of (block, right leg, left matrix, rows): an existing one with the same left matrix (a carrier's
    /// D_q† read by every family's left leg), or a new one.
    #[allow(clippy::too_many_arguments)]
    fn segment_of(&mut self, legs: &Legs, bi: usize, ri: usize, rows: &[usize], columns: &[usize], left: Mat, lift: bool, class: ElementClass) -> usize {
        if let Some(k) = self.sources.iter().position(|x| x.block == bi && x.right == ri && x.lift == lift && x.rows == rows && x.columns == columns && x.left == left) {
            return k;
        }
        let blk = &self.blocks[bi];
        let r = &legs.hamiltonian[ri];
        let d = blk.states.len();
        let right_columns = from_fn(d, columns.len(), |i, j| r.matrix[(blk.states[i], self.kept[columns[j]])]);
        let leg_row_norms: Vec<f64> = (0..rows.len()).map(|i| (0..d).map(|x| left[(i, x)].norm_sqr()).sum::<f64>().sqrt()).collect();
        let column_energies: Vec<(f64, f64)> = columns.iter().map(|&a| (self.energy[self.kept[a]] + r.frequency, self.slope[self.kept[a]])).collect();
        let offset = self.column_offset(legs, columns);
        self.segments.push(Segment { block: bi, columns: column_energies, column_offset: offset, rows: rows.len(), cols: columns.len(), hermitian_half: false, class, leg_row_norms });
        self.sources.push(Source { block: bi, right: ri, columns: columns.to_vec(), rows: rows.to_vec(), left, right_columns, lift });
        self.segments.len() - 1
    }

    /// Pushes the run (block, right leg, left leg) where some output is in the model, on its segment.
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
        let class = match output {
            Output::Pair(_) => ElementClass::Generator,
            Output::Jump(_) => ElementClass::Jump,
            Output::Lift => unreachable!(),
        };
        let left = from_fn(rows.len(), blk.states.len(), |i, j| l.matrix[(self.kept[rows[i]], blk.states[j])]);
        let segment = self.segment_of(legs, bi, ri, &rows, columns, left, false, class);
        self.runs.push(Run { segment, block: bi, right: ri, output, derivative: false, columns: columns.to_vec(), rows, slots, fast: fasts, phases: Vec::new() });
    }

    /// Pushes the lift run of (block, right leg): rows the block's states, each output on the beat of
    /// r.key − θ_B + θ_a (its phase at the node's time).
    fn push_lift(&mut self, legs: &Legs, frame: &Floquet, bi: usize, ri: usize, columns: &[usize]) {
        let blk = self.blocks[bi].clone();
        let r = &legs.hamiltonian[ri];
        let d = blk.states.len();
        let rows: Vec<usize> = (0..d).collect();
        let mut phases = Vec::new();
        for &x in &blk.states {
            for &a in columns {
                phases.push(self.slots.value_of(&Slots::beat(&r.key, &frame.states[x], &frame.states[self.kept[a]])));
            }
        }
        let slots = vec![Some(0); phases.len()];
        let identity = from_fn(d, d, |i, j| if i == j { C64::ONE } else { C64::ZERO });
        let segment = self.segment_of(legs, bi, ri, &rows, columns, identity, true, ElementClass::Lift);
        self.runs.push(Run { segment, block: bi, right: ri, output: Output::Lift, derivative: false, columns: columns.to_vec(), rows, slots, fast: Vec::new(), phases });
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

    /// |ΔE| of a segment: the bound of its columns' energies at a point less the table's, the other forms' change
    /// over the reach, Σ 2·x̄_i·|O_i,aa| (`fold/bounds.rs`), the largest over the columns.
    fn column_offset(&self, legs: &Legs, columns: &[usize]) -> f64 {
        let mut most = 0.0_f64;
        for &a in columns {
            let x = self.kept[a];
            let mut delta = 0.0;
            for l in &legs.hamiltonian {
                if let Coef::Outside { .. } = l.coef {
                    delta += 2.0 * legs.largest(l.coef) * l.matrix[(x, x)].abs();
                }
            }
            most = most.max(delta);
        }
        most
    }

    /// Leaves the blocks `gone` out of the fold (the drop tier's K sideband parts, spec 12 §3): their runs removed,
    /// the segments and sources no run reads pruned, the blocks themselves removed, every index remapped.
    pub(crate) fn drop_blocks(&mut self, gone: &[usize]) {
        self.runs.retain(|r| !gone.contains(&r.block));
        let used: Vec<bool> = (0..self.sources.len()).map(|k| self.runs.iter().any(|r| r.segment == k)).collect();
        let mut segment_map = vec![usize::MAX; self.sources.len()];
        let (mut sources, mut segments) = (Vec::new(), Vec::new());
        for k in 0..self.sources.len() {
            if used[k] {
                segment_map[k] = sources.len();
                sources.push(self.sources[k].clone());
                segments.push(self.segments[k].clone());
            }
        }
        let mut block_map = vec![usize::MAX; self.blocks.len()];
        let (mut blocks, mut affine) = (Vec::new(), Vec::new());
        for b in 0..self.blocks.len() {
            if !gone.contains(&b) {
                block_map[b] = blocks.len();
                blocks.push(self.blocks[b].clone());
                affine.push(self.affine[b].clone());
            }
        }
        for r in self.runs.iter_mut() {
            r.segment = segment_map[r.segment];
            r.block = block_map[r.block];
        }
        for (src, seg) in sources.iter_mut().zip(segments.iter_mut()) {
            src.block = block_map[src.block];
            seg.block = block_map[seg.block];
        }
        self.sources = sources;
        self.segments = segments;
        self.blocks = blocks;
        self.affine = affine;
    }

    /// Column a's z at s: E_a(0) + f_c + s·e_a, exact.
    pub(crate) fn z(&self, a: usize, r: &Leg, s: f64) -> f64 {
        let x = self.kept[a];
        self.energy[x] + r.frequency + s * self.slope[x]
    }

    /// The exact fixed matrices and slopes at s for J = 0..terms (`Tabled::fixed_at`). Work: per block one
    /// spectrum, per segment and column the products, counted.
    pub(crate) fn fixed_at(&self, legs: &Legs, s: f64, terms: usize) -> Result<(Fixed, Work), String> {
        let (spectra, mut work) = self.spectra_at(s)?;
        let (exact, w) = self.fixed_general(legs, &spectra, s, None, None, terms, None);
        work += w;
        Ok((exact.fixed, work))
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

    /// The Doppler series' ratio bound at s: max over the segments' columns of κ₂(V)·max_i |ρ_i(z_a)| over the
    /// components the column's leg reaches, the bound of ‖R(z_a)‖₂ (times |δ| the series' ρ, `13_node.md` §3). Work:
    /// per column its ρ.
    pub(crate) fn resolvent_bound(&self, legs: &Legs, spectra: &[(Spectrum, Mat)], s: f64, shift: Option<&[f64]>) -> (f64, Work) {
        let mut most = 0.0_f64;
        let mut work = Work::default();
        for src in self.sources.iter().filter(|x| x.lift) {
            let (sp, _) = &spectra[src.block];
            let r = &legs.hamiltonian[src.right];
            for (ci, &a) in src.columns.iter().enumerate() {
                let dz = shift.map_or(0.0, |d| d[self.kept[a]]);
                let (rho, w) = sp.rho(C64::real(self.z(a, r, s) + dz));
                work += w;
                let v: Vec<C64> = (0..src.right_columns.rows).map(|i| src.right_columns[(i, ci)]).collect();
                let (wd, w) = sp.eig.left.apply(&v);
                work += w;
                let largest = rho.iter().zip(&wd).filter(|(_, x)| **x != C64::ZERO).map(|(z, _)| z.abs()).fold(0.0, f64::max);
                most = most.max(sp.eig.kappa2 * largest);
            }
        }
        (most, work)
    }

    /// Every segment's fixed matrices and slopes from the spectra at s (`shift` the point's ΔE per state) and, where
    /// `inner` is given (per axis, per block the eigenbasis form W·∂_iΔG_BB·V and per state ∂_iΔE), the point fold's
    /// inner terms -- one pass over the columns (module documentation). Term J is the Doppler series' R^{J+1}, or with
    /// `members` (per right leg its family members' z offsets, the point fold's) term t is member t's own resolvent
    /// R(z_a + offset_t) at its own frequency, no series (the prototype's point fold, impl-n `model/rs.rs` # The
    /// frequencies); a leg with fewer members leaves its later terms zero. Work: counted.
    pub(crate) fn fixed_general(&self, legs: &Legs, spectra: &[(Spectrum, Mat)], s: f64, shift: Option<&[f64]>, inner: Option<&[(Vec<Mat>, Vec<f64>); 3]>, terms: usize, members: Option<&[Vec<f64>]>) -> (Exact, Work) {
        let mut work = Work::default();
        let mut matrices = Vec::with_capacity(self.sources.len());
        let mut slopes = Vec::with_capacity(self.sources.len());
        let mut inners: [Vec<Vec<Vec<C64>>>; 3] = std::array::from_fn(|_| Vec::new());
        for src in &self.sources {
            let (sp, hat) = &spectra[src.block];
            let d = src.left.cols;
            let rows = src.rows.len();
            let cols = src.columns.len();
            let r = &legs.hamiltonian[src.right];
            // LV (rows × d).
            let (lv, w) = Mat::mul(&src.left, &sp.eig.right);
            work += w;
            let mut values: Vec<Vec<C64>> = vec![vec![C64::ZERO; rows * cols]; terms];
            let mut slope: Vec<Vec<C64>> = if src.lift { Vec::new() } else { vec![vec![C64::ZERO; rows * cols]; terms] };
            let mut own: [Vec<Vec<C64>>; 3] = std::array::from_fn(|_| if inner.is_some() && !src.lift { vec![vec![C64::ZERO; rows * cols]; terms] } else { Vec::new() });
            for (ci, &a) in src.columns.iter().enumerate() {
                let col = self.kept[a];
                let v: Vec<C64> = (0..d).map(|i| src.right_columns[(i, ci)]).collect();
                let (wd, w) = sp.eig.left.apply(&v);
                work += w;
                let dz = shift.map_or(0.0, |x| x[col]);
                // The terms: (its resolvent's ρ, the order J of R^{J+1}, the term's index), the series' or the members'.
                let mut plan_terms: Vec<(Vec<C64>, usize, usize)> = Vec::with_capacity(terms);
                match members {
                    None => {
                        let (rho, w) = sp.rho(C64::real(self.z(a, r, s) + dz));
                        work += w;
                        for j in 0..terms {
                            plan_terms.push((rho.clone(), j, j));
                        }
                    }
                    Some(offsets) => {
                        for (t, off) in offsets[src.right].iter().enumerate().take(terms) {
                            let (rho, w) = sp.rho(C64::real(self.z(a, r, s) + dz + off));
                            work += w;
                            plan_terms.push((rho, 0, t));
                        }
                    }
                }
                for (rho, j, index) in plan_terms {
                // ρ^k ⊙ Wd for k = 1..J + 2.
                let powers: Vec<Vec<C64>> = (0..=j + 1).map(|k| wd.iter().zip(&rho).map(|(&x, &p)| times(x, pow(p, k))).collect()).collect();
                // Σ_k diag(ρ^{k+1})·(M − c)·diag(ρ^{J+1−k})·Wd for an inner matrix M with its column offset c.
                let through = |m: &Mat, c: f64, j: usize, work: &mut Work| -> Vec<C64> {
                    let mut acc = vec![C64::ZERO; d];
                    for k in 0..=j {
                        let y = &powers[j + 1 - k];
                        let (sy, w) = m.apply(y);
                        *work += w;
                        for i in 0..d {
                            acc[i] += times(sy[i] - y[i] * c, pow(rho[i], k + 1));
                        }
                    }
                    acc
                };
                {
                    let (out, w) = lv.apply(&powers[j + 1]);
                    work += w;
                    for (ri, x) in out.iter().enumerate() {
                        values[index][ri * cols + ci] = *x;
                    }
                    if src.lift {
                        continue;
                    }
                    // The slope in s: R's z_a(s) moves by e_a, G₀ by S.
                    let u = through(hat, self.slope[col], j, &mut work);
                    let (out, w) = lv.apply(&u);
                    work += w;
                    for (ri, x) in out.iter().enumerate() {
                        slope[index][ri * cols + ci] = *x;
                    }
                    if let Some(axes) = inner {
                        for (i, (hats, offsets)) in axes.iter().enumerate() {
                            if hats.is_empty() {
                                continue;
                            }
                            let u = through(&hats[src.block], offsets[col], j, &mut work);
                            let (out, w) = lv.apply(&u);
                            work += w;
                            for (ri, x) in out.iter().enumerate() {
                                own[i][index][ri * cols + ci] = *x;
                            }
                        }
                    }
                }
                }
                work += Work(COMPLEX * (d * (terms + 2)) as f64);
            }
            matrices.push(values);
            slopes.push(slope);
            for i in 0..3 {
                inners[i].push(std::mem::take(&mut own[i]));
            }
        }
        (Exact { fixed: Fixed { terms, matrices, slopes }, inner: inners }, work)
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
