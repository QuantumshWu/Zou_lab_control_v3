//! The F=1/F=2 split (spec `12_structure_fold.md` §6). Owner (`20_ownership.md` §1–§2) of "μ_eff" (`parts_gap`),
//! "拆块的范围认证、κ_split" (`certify`), "拆块的二阶项与缀饰" (`split_into_flat`), of the split's error bound
//! (`SplitBound`) and of the judgements "拆不拆（整次运行）" (`certify`, `choose`) and "二阶项折不折" (`choose`).
//!
//! **One set of elements between parts, one path.** Everything below reads the fold's plan after the drop (B11, B12)
//! and the structure made from it (`Structure::of_plan`): the parts are the structure's exact blocks cut by the
//! states' fast parts (`Floquet::state_fast`: the ground F = 1 and F = 2 differ by one φ), numbered once over every
//! block's parts in block order (`Split::part`); the generator elements between parts are the plan's generator places
//! whose row and column lie in different parts (`between_cells`); the decay's between parts are the channel
//! components' products with columns in different parts. A part is a fast part over all of P (the photons' frequency
//! class: the jumps are cut by it, `structure::layout_of_plan`), and the step's blocks are the exact blocks cut by
//! the parts (`Split::blocks`): no other numbering. The certificate, the choice of the folded beats, the node's
//! targets (`lay_split`), the layout's cut by part and the step's blocks all read these. The bounds on the reach are
//! the drop's (`structure::CellBounds` on the plan's own boxes, `Reach::boxes`), the one reach bound.
//!
//! **When** (§6.1) 【R4 §4】: once at model build, fixed for the run, for all-ground models only (one node per step).
//! On every box [s_lo, s_hi] of the reach and every generator element (k, a, b) between parts:
//! g = min_{s∈box} |d⁰_a − d⁰_b + s·(t_a − t_b) − Ω_k| − ρ̄_a − ρ̄_b, with d⁰ + s·t the rest slot's diagonal from the
//! terms known exactly on the reach (the factor 1 and the tweezer's share s without a Doppler power, `exact`) and
//! ρ̄_a the bound of everything else in row a within a's part, every slot (the generator's cells, the rest diagonal's
//! far part, the decay's products within the part off its own diagonal): the Gershgorin discs of the parts. Doppler:
//! an element's spatial frequency is at most 2k_max (a product of two beams' amplitudes; k_max the scene's largest
//! wave number), so at κ its denominator moves by at most δ_v = (ħ/m)·2k_max·κ; κ_split(box) = min g·m/(2ħk_max), and
//! the run splits only where κ_split(box) ≥ κ_max(s_hi) on every box (the step's domain calls a node beyond κ_split
//! unresolved, `14_step.md` §8). The decay's terms between parts (the channels' products ℓ_l†ℓ_r with columns in two
//! parts, and the jumps' coherence transfer L_pρL_p′†, which a split drops by drawing the jumps by part) need their
//! own denominators positive where they reach the parts' blocks: (c_a − c_b − Ω) for a decay product (rows x = y) and
//! (c_a − c_b − Ω) − (c_x − c_y) for a transfer into rows x, y of one part, columns a, b. A transfer into rows of two
//! parts moves a coherence between parts alone; it reaches the blocks only through the off-block terms, in their
//! envelope J below.
//! A bound that is not a number never passes.
//!
//! **The error bound** (`SplitBound`, derivation in `research/FIX_split_unify.md` §3), in trace distance (½‖·‖₁, the
//! drop's): an off-block term of norm r whose frequencies stay ≥ μ from the parts' spectra moves the state by at most
//! 2r/μ + 2r(r + J)t/μ (averaging: the boundary terms at both ends, and the term acting on itself and the jumps' whole
//! recycling rate J = Σ_c (Σ_components ‖ℓ‖)² not commuting with the averaging; the parts' evolution contractive); a
//! block-diagonal term of norm b by b·t; a term of norm y on a dropped beat by ½(e^{2yt} − 1) (the drop's form). Per
//! box, with ε_k = ‖V_k‖ and s_k = ‖V_k/den‖ (elementwise) of beat k's elements between parts, μ_k their least margin at
//! κ_max, ω the within-part off-diagonal norm, δ_v the Doppler: the beats not folded (U) cost 2ε_k/μ_k +
//! 2ε_k(ε_k + J)t/μ_k each, the decay between parts 2r/μ + 2r(r + J)t/μ; the folded ones (F; S = Σ_F S_k, s = Σ_F s_k,
//! x = 2s): the frame change 2s (S anti-Hermitian, s at each end), the off-block residual
//! r₁ = sinh(x)(ω + δ_v) + ε_F Σ_{n even ≥ 2} xⁿn/(n+1)! (the dressing of the within-part terms and the Doppler, and the
//! series' even orders) at μ_F = min_F μ_k as an off-block term, and the block-diagonal residual
//! b = (cosh x − 1)(ω + δ_v) + ε_F Σ_{n odd ≥ 3} xⁿn/(n+1)! + (ε_U + r_Γ)(eˣ − 1) as b·t; the products and dressings
//! that would land on a beat the drop took out are not written and their norms y go as ½(e^{2yt} − 1). A trajectory
//! moves between the boxes, so each coefficient is taken at its largest over the boxes: D(t) = max a + (max b)·t +
//! ½(e^{2(max y)t} − 1). It enters the run's account twice: the W factor of the drop, the split and
//! the tables (`Account::distance`, at the run's end), and every look's strict part (motion-solve `looks::Strict`).
//!
//! **The choice** (§6.4): the candidates are the beat pairs ±Ω with generator elements between parts, ordered by their
//! cost not folded (max over the boxes); per prefix left unfolded the bound D(T) and the work (the structure point's
//! node plus the folded beats' products, dressings and decay), by the W rule on the account (`structure::factor`); the
//! least measure taken, the prefix with the most folded on a tie. Where no prefix is within the targets the run does
//! not split (the unsplit model carries no split error).
//!
//! **Per node** (§6.2, `split_into_flat`): S_k,ab = V_k,ab/(d_a − d_b − Ω_k) per folded beat, d the node's rest
//! diagonal; ½(S_k V_k′ − V_k′ S_k) on Ω_k + Ω_k′ with the product rule's gradient; the elements between parts zeroed;
//! the channels dressed L′ = L(1 − S), given per (class, part); the decay Γ′ = Σ_c Σ_b (L′_c P_b)†(L′_c P_b) made once.
//! The node's deviation is carried through S (a table's or the point fold's error on V and d reaches S over the
//! denominator): x′ = x + the largest error the products and dressings carry, over the node's largest generator value
//! and jump element.

use crate::fold::FoldPlan;
use crate::structure::{exact, factor, norm_bound, Account, CellBounds, Structure};
use crate::tables::{Kinematics, Reach};
use motion_core::units::{ORDER, POPULATION_TARGET};
use motion_core::{larger, smaller, Work, COMPLEX};
use std::collections::BTreeMap;

/// One structural element between parts as `parts_gap` takes it (spec §6.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GapElement {
    /// The states a and b (indices into P).
    pub a: usize,
    pub b: usize,
    /// The denominator's least modulus on the box (rad/µs).
    pub denominator: f64,
}

/// μ_eff, the one implementation (spec §6.3; owner "μ_eff"): min over the elements of (denominator − r_a − r_b).
/// Precondition: `radii` per state of P, within its part. Guarantee: the parts' spectra apart when > 0; +∞ without an
/// element; NaN where a number is not one. Work: 3 per element.
pub fn parts_gap(elements: &[GapElement], radii: &[f64]) -> f64 {
    elements.iter().map(|e| e.denominator - radii[e.a] - radii[e.b]).fold(f64::INFINITY, smaller)
}

/// One box of the certificate: its intensities and κ_split (1/µm), which the step's domain reads (`14_step.md` §8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedBox {
    pub s_lo: f64,
    pub s_hi: f64,
    pub kappa_split: f64,
}

/// The split's bound on the trace distance (module documentation): per box (a, b, c); D(t) = max a + (max b)·t +
/// ½(e^{2(max c)t} − 1), each coefficient at its largest over the boxes (a trajectory moves between them).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitBound {
    boxes: Vec<[f64; 3]>,
}

impl SplitBound {
    /// D(t) (dimensionless; 0 where the run does not split). Work: per box `ELEMENTARY` + 4.
    pub fn distance(&self, t: f64) -> f64 {
        let most = |i: usize| self.boxes.iter().map(|x| x[i]).fold(0.0, larger);
        most(0) + most(1) * t + 0.5 * (2.0 * most(2) * t).exp_m1()
    }
}

/// The split's run record (spec §6.1, §6.4; reader: the result's notes, motion-solve `result::notes`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitRecord {
    /// Why the run does not split (None where it splits).
    pub refused: Option<String>,
    /// The least κ_split/κ_max over the boxes (where certified).
    pub least_ratio: f64,
    /// The beat pairs folded and the candidates.
    pub folded: [usize; 2],
    /// The bound D at the run's end.
    pub distance: f64,
}

/// The split of a model, fixed for the run (spec §6.1).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Split {
    /// Whether the run splits.
    pub split: bool,
    /// Per exact block of the structure its parts (indices into P), when split.
    pub parts: Vec<Vec<Vec<usize>>>,
    /// Per state of P its part, numbered over every exact block's parts in block order (empty when not split): the one
    /// numbering (the layout's cut, the photons' parts, the step's blocks).
    pub part: Vec<u32>,
    /// The certificate per box of the plan's reach.
    pub certificate: Vec<CertifiedBox>,
    /// The error bound.
    pub bound: SplitBound,
    pub record: SplitRecord,
    /// The new path's pre-laid targets (spec §6.2; B13), laid by `lay_split`; empty where the run does not split.
    pub layout: SplitLayout,
}

impl Split {
    /// The part of P's state `state`; None when the run does not split (spec §6.1: the node carries no partition, the
    /// model does). Work: none counted.
    pub fn part_of(&self, state: usize) -> Option<u32> {
        if self.split { self.part.get(state).copied() } else { None }
    }

    /// The number of parts over every exact block (0 when the run does not split).
    pub fn part_count(&self) -> usize {
        if self.split { self.parts.iter().map(Vec::len).sum() } else { 0 }
    }

    /// The step's blocks: the parts when split, else the structure's exact blocks (one structure either way).
    pub fn blocks(&self, structure: &Structure) -> Vec<Vec<usize>> {
        if self.split { self.parts.iter().flatten().cloned().collect() } else { structure.blocks.clone() }
    }

    /// D(t), the split's bound at time t (µs); 0 where the run does not split.
    pub fn distance(&self, t: f64) -> f64 {
        if self.split { self.bound.distance(t) } else { 0.0 }
    }

    fn refused(why: String) -> Split {
        Split { record: SplitRecord { refused: Some(why), ..SplitRecord::default() }, ..Split::default() }
    }
}

/// The generator elements between parts, the one list (module documentation): per slot its cells (row, column) in P
/// whose parts differ, from the plan's generator places, ascending. Work: none counted (once per model).
pub(crate) fn between_cells(plan: &FoldPlan, part: &[u32]) -> BTreeMap<usize, Vec<(u16, u16)>> {
    let n = plan.k.len();
    let n2 = n * n;
    let mut every = plan.generator_places();
    every.sort_unstable();
    every.dedup();
    let mut out: BTreeMap<usize, Vec<(u16, u16)>> = BTreeMap::new();
    for p in every {
        let (slot, cell) = (p as usize / n2, p as usize % n2);
        let (r, c) = (cell / n, cell % n);
        if part[r] != part[c] {
            out.entry(slot).or_default().push((r as u16, c as u16));
        }
    }
    out
}

/// The least of |α + s·β| over s ∈ [lo, hi]: at the ends, or 0 where the line crosses inside.
fn least_modulus(alpha: f64, beta: f64, lo: f64, hi: f64) -> f64 {
    let at = |s: f64| (alpha + s * beta).abs();
    if beta != 0.0 {
        let s0 = -alpha / beta;
        if s0 > lo && s0 < hi {
            return 0.0;
        }
    }
    smaller(at(lo), at(hi))
}

/// Σ over n ≥ `from` in steps of 2 of xⁿ·n/(n+1)!, until a term no longer changes the sum.
fn series(x: f64, from: u32) -> f64 {
    let mut term = 1.0;
    for n in 1..=from {
        term *= x / f64::from(n + 1);
    }
    // term = xⁿ/(n+1)! at n = from.
    let (mut n, mut sum) = (from, 0.0_f64);
    loop {
        let add = term * f64::from(n);
        let next = sum + add;
        if next == sum || !next.is_finite() {
            return next;
        }
        sum = next;
        term *= x * x / (f64::from(n + 2) * f64::from(n + 3));
        n += 2;
    }
}

/// What the choice reads of one box (module documentation): per candidate slot ε_k, s_k, μ_k; ω; δ_v; the decay
/// between parts as (Σ 2r/μ, Σ 2r(r + J)/μ, Σ r); the envelope rate J; per channel (fast index, axis) its components' (lab vector, norm).
struct BoxTerms {
    eps: Vec<f64>,
    s: Vec<f64>,
    mu: Vec<f64>,
    omega: f64,
    doppler: f64,
    decay: [f64; 3],
    envelope: f64,
    components: Vec<Vec<(Vec<i32>, f64)>>,
}

/// What `certify` hands the choice.
pub(crate) struct Certified {
    /// The candidate slots (generator elements between parts) and per slot its cells.
    slots: Vec<usize>,
    cells: Vec<Vec<(u16, u16)>>,
    boxes: Vec<BoxTerms>,
}

/// The reach certificate and κ_split (spec §6.1; owner "拆块的范围认证、κ_split"; judgement "拆不拆（整次运行）"), on the
/// plan after the drop and its structure (module documentation). `state_fast` per model state its fast part;
/// `reach` the boxes on the plan's own columns; `largest_wave` k_max (rad/µm); `gone` the dropped beats. Guarantee:
/// `split` only for an all-ground model whose every box holds κ_split ≥ κ_max(s_hi) with every margin a positive
/// number; the reason otherwise. Work: per box the cells' bounds and the elements' margins, counted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify(plan: &FoldPlan, structure: &Structure, state_fast: &[[i64; 2]], kinematics: &Kinematics, reach: &Reach, hbar_over_mass: f64, largest_wave: f64, gone: &[Vec<i32>]) -> (Split, Option<Certified>, Work) {
    let n = plan.k.len();
    let n2 = n * n;
    if plan.k.iter().any(|&s| s >= motion_atom::GROUND) {
        return (Split::refused("模型含激发态".into()), None, Work::default());
    }
    // The parts: the states by fast part (one number per fast part, ascending), and each exact block cut by them.
    let fast: std::collections::BTreeSet<[i64; 2]> = plan.k.iter().map(|&s| state_fast[s]).collect();
    let fast: Vec<[i64; 2]> = fast.into_iter().collect();
    let number = fast.len() as u32;
    let part: Vec<u32> = plan.k.iter().map(|&s| fast.iter().position(|f| *f == state_fast[s]).unwrap_or(0) as u32).collect();
    let parts: Vec<Vec<Vec<usize>>> = structure
        .blocks
        .iter()
        .map(|block| {
            let mut by: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
            for &i in block {
                by.entry(part[i]).or_default().push(i);
            }
            by.into_values().collect()
        })
        .collect();
    if parts.iter().all(|p| p.len() < 2) {
        return (Split::refused("每个块里只有一种 F".into()), None, Work::default());
    }
    let between = between_cells(plan, &part);
    let slots: Vec<usize> = between.keys().copied().collect();
    let cells: Vec<Vec<(u16, u16)>> = between.values().cloned().collect();
    // The rest slot's exact diagonal d⁰ + s·t (P's order).
    let (mut d0, mut slope) = (plan.frame_diagonal.clone(), vec![0.0; n]);
    for dct in plan.directs.iter().filter(|d| d.target == crate::fold::TableTarget::Generator) {
        for &p in &dct.places {
            let p = p as usize;
            if p >= n2 || p / n != p % n {
                continue;
            }
            let a = p / n;
            for &x in dct.atoms.iter().filter(|&&x| exact(plan, x as usize)) {
                let t = &plan.atoms.atoms[x as usize];
                let v = t.matrix.iter().find(|e| e.0 as usize == plan.k[a] && e.1 as usize == plan.k[a]).map_or(0.0, |e| (t.scale * e.2).re);
                match plan.atoms.factor_kinds[t.factor as usize] {
                    crate::fold::Factor::Intensity => slope[a] += v,
                    _ => d0[a] += v,
                }
            }
        }
    }
    let mut place = vec![usize::MAX; 64];
    for (i, &x) in plan.k.iter().enumerate() {
        place[x] = i;
    }
    let place = &place[..];
    let lab_of = |slot: u32| -> &[i32] { &plan.beats[slot as usize].coordinates };
    let difference = |r: u32, l: u32| -> Vec<i32> { lab_of(r).iter().zip(lab_of(l)).map(|(x, y)| x - y).collect() };
    // The channel components: (fast index, axis) → slot → its elements.
    let mut channels: BTreeMap<([i64; 2], u8), BTreeMap<u32, Vec<usize>>> = BTreeMap::new();
    for (e, je) in plan.jump_elements.iter().enumerate() {
        channels.entry((je.channel, je.axis)).or_default().entry(je.slot).or_default().push(e);
    }
    let (bounds, mut work) = CellBounds::of(plan, kinematics);
    let wave = 2.0 * largest_wave;
    let mut certificate = Vec::with_capacity(reach.boxes.len());
    let mut boxes = Vec::with_capacity(reach.boxes.len());
    let mut least_ratio = f64::INFINITY;
    for bx in &reach.boxes {
        let (b, w) = bounds.on_box(bx);
        work += w;
        let (lo, hi) = (bx.s_lo, bx.s_hi);
        let doppler = hbar_over_mass * wave * bx.kappa_max;
        // ρ̄ (Gershgorin radii within parts) and ω (the within-part off-diagonal norm, the rest diagonal's far part out).
        let mut radius = vec![0.0_f64; n];
        let mut off = vec![0.0_f64; n];
        for (k, h) in b.h.iter().enumerate() {
            for a in 0..n {
                for c in 0..n {
                    if part[a] != part[c] {
                        continue;
                    }
                    let x = if k == 0 && a == c { b.far_diagonal[a] } else { h[a * n + c] };
                    radius[a] += x;
                    if !(k == 0 && a == c) {
                        off[a] += x;
                    }
                }
            }
        }
        work += Work((b.h.len() * n2) as f64);
        // The decay's products ½|ℓ_l||ℓ_r| within parts into the radii; between parts, per component pair and part pair,
        // r = 2·N_l,p·N_r,p′ with its denominators.
        let mut cross: Vec<(f64, Vec<(usize, usize, usize, usize)>, f64)> = Vec::new();
        let mut components: Vec<Vec<(Vec<i32>, f64)>> = Vec::with_capacity(channels.len());
        for comps in channels.values() {
            let norm_of = |elements: &[usize], only: Option<u32>| -> f64 {
                let mut m = vec![0.0; n2];
                for &e in elements {
                    let je = &plan.jump_elements[e];
                    let (row, col) = (place[je.b as usize], place[je.a as usize]);
                    if only.is_none_or(|p| part[col] == p) {
                        m[row * n + col] += b.jump[e];
                    }
                }
                norm_bound(&m, n)
            };
            components.push(comps.iter().map(|(&slot, el)| (lab_of(slot).to_vec(), norm_of(el, None))).collect());
            for (&l, el) in comps {
                for (&r, er) in comps {
                    let lab = difference(r, l);
                    let rest = lab.iter().all(|&x| x == 0);
                    for &e1 in el {
                        for &e2 in er {
                            let (j1, j2) = (&plan.jump_elements[e1], &plan.jump_elements[e2]);
                            let (a1, a2) = (place[j1.a as usize], place[j2.a as usize]);
                            if j1.b == j2.b && part[a1] == part[a2] && !(rest && a1 == a2) && !gone.contains(&lab) {
                                let x = 0.5 * b.jump[e1] * b.jump[e2];
                                radius[a1] += x;
                                off[a1] += x;
                            }
                        }
                    }
                    for p in 0..number {
                        for q in (0..number).filter(|&q| q != p) {
                            let r_pair = 2.0 * norm_of(el, Some(p)) * norm_of(er, Some(q));
                            if r_pair == 0.0 {
                                continue;
                            }
                            let tuples: Vec<(usize, usize, usize, usize)> = el
                                .iter()
                                .map(|&e| &plan.jump_elements[e])
                                .filter(|j| part[place[j.a as usize]] == p)
                                .flat_map(|j1| er.iter().map(|&e| &plan.jump_elements[e]).filter(|j| part[place[j.a as usize]] == q).map(move |j2| (place[j1.a as usize], place[j2.a as usize], place[j1.b as usize], place[j2.b as usize])))
                                .collect();
                            cross.push((r_pair, tuples, plan.beats[r as usize].value - plan.beats[l as usize].value));
                        }
                    }
                }
            }
            work += Work(comps.values().map(Vec::len).sum::<usize>().pow(2) as f64 * COMPLEX);
        }
        let omega = off.iter().copied().fold(0.0, larger);
        // The jumps' whole recycling rate Σ_c (Σ_components N)² (‖Σ L ρ L†‖₁ ≤ it): what moves the coherences between
        // parts besides their frequencies (the jumps that land in two parts, kept or not), the off-block terms'
        // envelope.
        let envelope: f64 = components.iter().map(|c| c.iter().map(|x| x.1).sum::<f64>().powi(2)).sum();
        // The generator elements between parts: margins, κ_split, ε_k, s_k, μ_k.
        let mut ks = f64::INFINITY;
        let (mut eps, mut ss, mut mus) = (Vec::with_capacity(slots.len()), Vec::with_capacity(slots.len()), Vec::with_capacity(slots.len()));
        for (&k, list) in slots.iter().zip(&cells) {
            let omega_k = plan.beats[k].value;
            let mut v = vec![0.0; n2];
            let mut s = vec![0.0; n2];
            let mut mu = f64::INFINITY;
            for &(r, c) in list {
                let (a, c) = (r as usize, c as usize);
                let denominator = least_modulus(d0[a] - d0[c] - omega_k, slope[a] - slope[c], lo, hi);
                let g = parts_gap(&[GapElement { a, b: c, denominator }], &radius);
                ks = smaller(ks, g / (hbar_over_mass * wave));
                let margin = g - doppler;
                mu = smaller(mu, margin);
                v[a * n + c] = b.h[k][a * n + c];
                s[a * n + c] = b.h[k][a * n + c] / margin;
            }
            eps.push(norm_bound(&v, n));
            ss.push(norm_bound(&s, n));
            mus.push(mu);
            work += Work((list.len() * 12) as f64);
        }
        // The decay between parts: (Σ 2r/μ, Σ 2r(r + J)/μ, Σ r).
        let mut decay = [0.0; 3];
        for &(r_pair, ref tuples, omega_lab) in &cross {
            // Per element pair (columns a, c in two parts, rows x, y): the coherence transfer into rows of one part
            // (into the parts' blocks) at its carried frequency, the decay product (x = y) at its own; into rows of two
            // parts it moves a coherence between parts alone, which reaches the blocks only through the terms here
            // (in their envelope).
            let mut mu = f64::INFINITY;
            for &(a, c, x, y) in tuples {
                if part[x] != part[y] {
                    continue;
                }
                let carried = least_modulus(d0[a] - d0[c] - omega_lab - (d0[x] - d0[y]), slope[a] - slope[c] - (slope[x] - slope[y]), lo, hi) - radius[a] - radius[c] - radius[x] - radius[y];
                let least = if x == y { smaller(carried, least_modulus(d0[a] - d0[c] - omega_lab, slope[a] - slope[c], lo, hi) - radius[a] - radius[c]) } else { carried };
                mu = smaller(mu, least - doppler);
            }
            if mu == f64::INFINITY {
                continue;
            }
            if !(mu > 0.0) {
                return (Split::refused(format!("强度盒 [{lo:.3}, {hi:.3}] 上跨块的衰减项分不开（余量 {mu:.3e} rad/µs）")), None, work);
            }
            decay[0] += 2.0 * r_pair / mu;
            decay[1] += 2.0 * r_pair * (r_pair + envelope) / mu;
            decay[2] += r_pair;
        }
        let ratio = ks / bx.kappa_max;
        least_ratio = smaller(least_ratio, ratio);
        if !(ks >= bx.kappa_max) || mus.iter().any(|m| !(*m > 0.0)) {
            return (Split::refused(format!("强度盒 [{lo:.3}, {hi:.3}] 上认证不过：κ_split/κ_max = {ratio:.3}")), None, work);
        }
        certificate.push(CertifiedBox { s_lo: lo, s_hi: hi, kappa_split: ks });
        boxes.push(BoxTerms { eps, s: ss, mu: mus, omega, doppler, decay, envelope, components });
    }
    let split = Split { split: true, parts, part, certificate, record: SplitRecord { least_ratio, ..SplitRecord::default() }, ..Split::default() };
    (split, Some(Certified { slots, cells, boxes }), work)
}

/// One box's bound coefficients (a, b, c) for the folded slots `folded` (indices into the candidates; module
/// documentation).
fn box_bound(t: &BoxTerms, folded: &[bool], labs: &[Vec<i32>], gone: &[Vec<i32>]) -> [f64; 3] {
    let (mut a, mut b) = (t.decay[0], t.decay[1]);
    let (mut s, mut eps_f, mut eps_u, mut mu_f) = (0.0, 0.0, 0.0, f64::INFINITY);
    for k in 0..folded.len() {
        if folded[k] {
            s += t.s[k];
            eps_f += t.eps[k];
            mu_f = smaller(mu_f, t.mu[k]);
        } else {
            eps_u += t.eps[k];
            if t.eps[k] > 0.0 {
                a += 2.0 * t.eps[k] / t.mu[k];
                b += 2.0 * t.eps[k] * (t.eps[k] + t.envelope) / t.mu[k];
            }
        }
    }
    let mut y = 0.0;
    if folded.iter().any(|&f| f) {
        let x = 2.0 * s;
        let w = t.omega + t.doppler;
        let r1 = x.sinh() * w + eps_f * series(x, 2);
        let block = (x.cosh() - 1.0) * w + eps_f * series(x, 3) + (eps_u + t.decay[2]) * x.exp_m1();
        a += 2.0 * s + 2.0 * r1 / mu_f;
        b += 2.0 * r1 * (r1 + t.envelope) / mu_f + block;
        // The products and dressings on a dropped beat, not written (`lay_split`), and the dressing's share of the decay
        // products the layout leaves out on one.
        let sum = |x: &[i32], y: &[i32]| -> Vec<i32> { x.iter().zip(y).map(|(p, q)| p + q).collect() };
        for k in (0..folded.len()).filter(|&k| folded[k]) {
            for k2 in (0..folded.len()).filter(|&k| folded[k]) {
                if gone.contains(&sum(&labs[k], &labs[k2])) {
                    y += t.s[k] * t.eps[k2];
                }
            }
        }
        for comps in &t.components {
            let total: f64 = comps.iter().map(|c| c.1).sum();
            let mut grown: BTreeMap<Vec<i32>, (f64, f64)> = comps.iter().map(|(lab, x)| (lab.clone(), (*x, 0.0))).collect();
            let mut lost = 0.0;
            for (lab, x) in comps {
                for k in (0..folded.len()).filter(|&k| folded[k]) {
                    let to = sum(lab, &labs[k]);
                    if gone.contains(&to) {
                        lost += x * t.s[k];
                    } else {
                        grown.entry(to).or_insert((0.0, 0.0)).1 += x * t.s[k];
                    }
                }
            }
            y += 4.0 * total * lost + 2.0 * lost * lost;
            for (l, &(nl, dl)) in &grown {
                for (r, &(nr, dr)) in &grown {
                    let lab: Vec<i32> = r.iter().zip(l).map(|(p, q)| p - q).collect();
                    if gone.contains(&lab) {
                        y += 0.5 * ((nl + dl) * (nr + dr) - nl * nr);
                    }
                }
            }
        }
    }
    [a, b, y]
}

/// The choice of the folded beats (spec §6.4; judgement "二阶项折不折") on the certified terms, by the W rule on
/// the account (module documentation). `base` the structure point's node work on the unsplit layout, `channels` its
/// channel components, `account` and `y` the drop's, `duration` T. Guarantee: the folded slots returned and the
/// bound and record written; where no prefix is within the targets, `split` turned off with its reason (nothing
/// returned). Work: per prefix and box its bound, counted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn choose(split: &mut Split, certified: &Certified, plan: &FoldPlan, base: f64, channels: usize, account: &Account, y: f64, duration: f64, gone: &[Vec<i32>]) -> (Option<Vec<usize>>, Work) {
    let n = plan.k.len() as f64;
    let slots = &certified.slots;
    let labs: Vec<Vec<i32>> = slots.iter().map(|&k| plan.beats[k].coordinates.clone()).collect();
    // The candidates: the pairs ±Ω among the slots with elements between parts.
    let mut pairs: Vec<Vec<usize>> = Vec::new();
    let mut taken = vec![false; slots.len()];
    for i in 0..slots.len() {
        if taken[i] {
            continue;
        }
        taken[i] = true;
        let minus: Vec<i32> = labs[i].iter().map(|x| -x).collect();
        let mut pair = vec![i];
        if let Some(j) = labs.iter().position(|l| *l == minus) {
            if !taken[j] {
                taken[j] = true;
                pair.push(j);
            }
        }
        pairs.push(pair);
    }
    let unfolded_cost = |p: &[usize]| -> f64 { certified.boxes.iter().map(|t| p.iter().map(|&k| if t.eps[k] > 0.0 { 2.0 * t.eps[k] / t.mu[k] + 2.0 * t.eps[k] * (t.eps[k] + t.envelope) * duration / t.mu[k] } else { 0.0 }).sum::<f64>()).fold(0.0, larger) };
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let costs: Vec<f64> = pairs.iter().map(|p| unfolded_cost(p)).collect();
    order.sort_by(|&x, &z| costs[x].total_cmp(&costs[z]).then(x.cmp(&z)));
    let per_slot = |k: usize| (certified.cells[k].len() as f64) * n * (2.0 * plan.beats.len() as f64 + channels as f64 + 1.0) * COMPLEX;
    let mut work = Work::default();
    let mut best: Option<(f64, usize, SplitBound)> = None;
    for q in 0..=pairs.len() {
        let mut folded = vec![true; slots.len()];
        for &p in &order[..q] {
            for &k in &pairs[p] {
                folded[k] = false;
            }
        }
        let bound = SplitBound { boxes: certified.boxes.iter().map(|t| box_bound(t, &folded, &labs, gone)).collect() };
        work += Work((certified.boxes.len() * slots.len() * slots.len()) as f64);
        let d = bound.distance(duration);
        let w = base + (0..slots.len()).filter(|&k| folded[k]).map(per_slot).sum::<f64>();
        let measure = w * factor(&Account { distance: d, ..*account }, y, duration, 1.0);
        if measure.is_finite() && best.as_ref().is_none_or(|b| measure < b.0) {
            best = Some((measure, q, bound));
        }
    }
    let Some((_, q, bound)) = best else {
        let all = SplitBound { boxes: certified.boxes.iter().map(|t| box_bound(t, &vec![true; slots.len()], &labs, gone)).collect() };
        *split = Split::refused(format!("拆块误差界 D = {:.2e} 超出目标 {POPULATION_TARGET:.0e} 的余量（W 因子，阶 {ORDER}）", all.distance(duration)));
        return (None, work);
    };
    let mut folded: Vec<usize> = order[q..].iter().flat_map(|&p| pairs[p].iter().map(|&k| slots[k])).collect();
    folded.sort_unstable();
    split.record.folded = [pairs.len() - q, pairs.len()];
    split.record.distance = bound.distance(duration);
    split.bound = bound;
    (Some(folded), work)
}

/// The split's pre-laid targets (spec `12_structure_fold.md` §6.2), laid at model build by integer beats (`lay_split`);
/// owned by `Split`, not by the node layout. Every index is the new path's: slots into the node layout's beats, value
/// cells slot·n² + row·n + column, jump elements into the node's flat jumps.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitLayout {
    /// The identity the per-thread caches key on (`crate::uid`).
    pub uid: crate::uid::Uid,
    /// Per folded beat k: its slot and P_k, the between-parts cells (row, column) on it, in S's order (S_k's entries lie
    /// one after another, the folded beats in turn).
    pub folded: Vec<(u32, Vec<(u16, u16)>)>,
    /// Per product (k, k′) of folded beats (indices into `folded`) not on a dropped beat: the slot κ(k, k′) of Ω_k + Ω_k′.
    pub products: Vec<(u32, u32, u32)>,
    /// Per dressing (component slot m, folded beat k into `folded`) not on a dropped beat: the slot of Ω_m + Ω_k.
    pub dressings: Vec<(u32, u32, u32)>,
    /// The products' terms, ½(S_k V_k′ − V_k′ S_k) element by element: (target value cell, S entry, V value cell, ±½).
    pub product_terms: Vec<(u32, u32, u32, f64)>,
    /// Per product term its target's place among the products' targets (the deviation's per-target sums), and their
    /// number.
    pub product_targets: Vec<u32>,
    pub targets: usize,
    /// The dressings' terms, L′ = L − L·S element by element (`Dressing`).
    pub dressing: Dressing,
    /// Every between-parts generator value cell on every slot, zeroed (values and gradients) after the products.
    pub between: Vec<u32>,
}

/// The dressings' terms, L′ = L − L·S element by element: (target jump element, source jump element, S entry) in the
/// order applied, laid once (`Dressing::new`) as the per-node work (`flat::dress`) reads them -- per run of consecutive
/// terms on one source, the source and the run's (target, S entry); the sources a term also writes, which the work
/// reads from a copy made before the dressing; the bounds of the indices, checked here once.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Dressing {
    /// Per run of consecutive terms on one source: (source jump element, its place in `copied` or `u32::MAX` when no
    /// term writes it, the run's end in `terms_of_runs`).
    runs: Vec<(u32, u32, u32)>,
    /// Every term's (target jump element, S entry), run after run.
    terms_of_runs: Vec<(u32, u32)>,
    /// The sources that are some term's target, ascending.
    copied: Vec<u32>,
    /// One past the largest jump element (target or source) and S entry a term names.
    jumps: usize,
    entries: usize,
}

impl Dressing {
    /// The terms (target jump element, source jump element, S entry) in the order applied, laid for the work.
    pub fn new(terms: Vec<(u32, u32, u32)>) -> Self {
        let targets: std::collections::BTreeSet<u32> = terms.iter().map(|t| t.0).collect();
        let copied: Vec<u32> = terms.iter().map(|t| t.1).filter(|s| targets.contains(s)).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let mut runs: Vec<(u32, u32, u32)> = Vec::new();
        for (k, &(_, src, _)) in terms.iter().enumerate() {
            match runs.last_mut() {
                Some(r) if r.0 == src => r.2 = k as u32 + 1,
                _ => runs.push((src, copied.binary_search(&src).map_or(u32::MAX, |c| c as u32), k as u32 + 1)),
            }
        }
        let jumps = terms.iter().map(|t| t.0.max(t.1) as usize + 1).max().unwrap_or(0);
        let entries = terms.iter().map(|t| t.2 as usize + 1).max().unwrap_or(0);
        Dressing { runs, terms_of_runs: terms.iter().map(|t| (t.0, t.2)).collect(), copied, jumps, entries }
    }

    /// The number of terms.
    pub fn len(&self) -> usize {
        self.terms_of_runs.len()
    }

    /// Whether there are no terms.
    pub fn is_empty(&self) -> bool {
        self.terms_of_runs.is_empty()
    }
}

mod flat;
pub use flat::{lay_split, split_into_flat};

#[cfg(test)]
mod tests;
