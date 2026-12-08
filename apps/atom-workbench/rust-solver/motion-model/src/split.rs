//! The split of the ground states into parts (spec `12_structure_fold.md` §6). Owner (`20_ownership.md` §1–§2) of "μ_eff" (`parts_gap`),
//! "拆块的范围认证、κ_split" (`certify`), "拆块的二阶项与缀饰" (`split_into_flat`) and of the judgement "拆不拆（整次运行）"
//! (`certify`).
//!
//! **The parts are grown from the matrix** (the rule of 2026-12-07: the rule sees matrix elements, never the name of
//! a level). Every state of P starts as its own part. A pair of states is asked on every generator cell that joins
//! them (its slot's Ω_k) and at rest (Ω = 0: a pair no element joins still carries a coherence the jumps feed); where
//! its gap on some box of the reach, less the Doppler at the box's κ_max, is not a positive number, its two parts
//! join. The radii grow with the parts, so the pairs are asked again until none joins; joining only brings more
//! joining, so the result is the finest grouping closed under it. The number of parts is what comes out (the ground
//! F = 1 and F = 2 on most scenes; a Zeeman-shifted state alone where its shift clears its couplings).
//!
//! **One set of elements between parts, one path.** Everything below reads the fold's plan after the drop (B11, B12)
//! and the structure made from it (`Structure::of_plan`): the parts are numbered once in the exact blocks' order
//! (`Split::part`); the generator elements between parts are the plan's generator places whose row and column lie in
//! different parts (`between_cells`); the decay's between parts are the channel components' products with columns
//! in different parts. A part lies over all of P (the jumps are cut by it, `structure::layout_of_plan`), and the
//! step's blocks are the exact blocks cut by the parts (`Split::blocks`): no other numbering. The certificate, the
//! node's targets (`lay_split`), the layout's cut by part and the step's blocks all read these. The bounds on the
//! reach are the drop's (`structure::CellBounds` on the plan's own boxes, `Reach::boxes`), the one reach bound.
//!
//! **What the split is, and where its error lives** (derivation in `research/FIX_split_unify.md` §9). The split is a
//! model reduction: the parts' generator to second order in the elements between parts (the frame change S, its
//! products and dressings), the rest between parts left out. Its error has one home, the run's model-error reading
//! (motion-solve `model_error.rs`): this model's node, split as here, against the 32-state model's elimination, not
//! split, on the run's own trajectory points. No prior bound is booked beside it. What the split guarantees itself is
//! that the reduction is defined wherever a trajectory can go: the parts' spectra apart on the whole reach, at every
//! momentum the reach allows (the block diagonalisation exists where sep(G_aa, G_bb + Ω) > 0, `rewrite/BLOCKSPLIT.md`
//! theorem 1). Every beat with elements between parts is folded (no choice: the reduction is the whole second order,
//! and what it leaves is read).
//!
//! **When** (§6.1) 【R4 §4】: once at model build, fixed for the run, for all-ground models only (one node per step).
//! On every box [s_lo, s_hi] of the reach and every generator element (k, a, b) between parts:
//! g = min_{s∈box} |d⁰_a − d⁰_b + s·(t_a − t_b) − Ω_k| − ρ̄_a − ρ̄_b, with d⁰ + s·t the rest slot's diagonal from the
//! terms known exactly on the reach (the factor 1 and the tweezer's share s without a Doppler power, `exact`) and ρ̄_a
//! the bound of everything else of H in row a within a's part, on every slot (the rest diagonal's far part and the
//! generator's other cells, the drop's cell bounds): the Gershgorin discs of the parts' H at every time, so g > 0
//! holds the parts' spectra apart by g. The decay is not in ρ̄: a part's generator is G = H − (i/2)Γ with Γ ⪰ 0, so
//! Re x†Gx = x†Hx, and for any Z, Re tr Z†(G_aa Z − Z(G_bb + Ω)) ≥ g‖Z‖² -- sep ≥ g whatever Γ is. Doppler: in the
//! step's frame (motion-step `step.rs`: K_s·v on state s's diagonal, slot k turning at Ω_k − K_k·v) the element's
//! denominator is d_a − d_b − Ω_k + q·v with q = K_a − K_b + K_k, so at κ it moves by at most (ħ/m)|q|κ;
//! κ_split(box) = min over the elements g/((ħ/m)|q|), and the run splits only where κ_split(box) ≥ κ_max(s_hi) with
//! every margin g − (ħ/m)|q|κ_max positive, on every box (the step's domain calls a node beyond κ_split unresolved,
//! `14_step.md` §8). A bound that is not a number never passes. How far the second order is from the model it reduces
//! is the reading's.
//!
//! **On the model's own beats.** The split writes onto the slots the plan already carries and adds none: a product
//! S_k V_k′ is written where Ω_k + Ω_k′ is a slot that is not a dropped beat (no generator term is on a dropped beat),
//! a dressing L_m S_k where Ω_m + Ω_k is a slot (a channel's component may lie on any beat), the dressed decay on the
//! differences the layout's decay pairs carry. What would land elsewhere is part of the reduction, as is the rest
//! of the third order: its error is the reading's, like the rest of the split's -- the one home, no bound beside it.
//! So the step's slots are the model's whether it splits or not.
//!
//! **Per node** (§6.2, `split_into_flat`): S_k,ab = V_k,ab/den + i(v·∇S⁰_k,ab)/den, den = d_a − d_b − Ω_k + q·v,
//! v = (ħ/m)κ the node's velocity, d the node's rest diagonal, ∇S⁰ by the quotient rule (the iṠ term: S moves along
//! the path as the envelope does, at first order in v·∇/den); ½(S_k V_k′ − V_k′ S_k) on Ω_k + Ω_k′ with the product
//! rule's gradient; the elements between parts zeroed; the channels dressed L′ = L(1 − S), given per (class, part);
//! the decay Γ′ = Σ_c Σ_b (L′_c P_b)†(L′_c P_b) made once. ∇S is ∇S⁰ (the iṠ term's own gradient is a second
//! derivative of the envelope over den, the next order). The node's deviation is carried through S (a table's or the
//! point fold's error on V and d reaches S over the denominator): x′ = x + the largest error the products and
//! dressings carry, over the sizes its maker read x against (`most`: the table node's before the frame's exact
//! diagonal).

use crate::fold::FoldPlan;
use crate::structure::{exact, CellBounds, Structure};
use crate::tables::{Kinematics, Reach};
use motion_core::{smaller, Vec3, Work};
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
/// Precondition: `radii` per state of P, the bound of everything else of H in its row within its part. Guarantee: the
/// parts' spectra apart when > 0; +∞ without an element; NaN where a number is not one. Work: 3 per element.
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

/// The split's run record (spec §6.1, §6.4; reader: the result's notes, motion-solve `result::notes`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitRecord {
    /// Why the run does not split (None where it splits).
    pub refused: Option<String>,
    /// The least κ_split/κ_max over the boxes (where certified).
    pub least_ratio: f64,
    /// The beats folded (every beat with elements between parts).
    pub folded: usize,
    /// The parts grown from the matrix, over all of P (reader: the result's notes).
    pub groups: usize,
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

    pub(crate) fn refused(why: String) -> Split {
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

/// The parts, the reach certificate and κ_split (spec §6.1; owner "拆块的范围认证、κ_split"; judgement "拆不拆（整次运行）"),
/// on the plan after the drop and its structure (module documentation). `state_waves` per state of P its wave vector
/// K_a (rad/µm, `fold::frame_wave`, the step's); `reach` the boxes on the plan's own columns. Guarantee: the parts
/// are the finest grouping of P's states whose every pair of states in two parts is apart on every box (module
/// documentation: grown from the matrix, no name of a level read); `split` only for an all-ground model some exact
/// block of which holds two parts; the reason otherwise; where it splits, the slots with elements between parts (all
/// folded). Work: per box the cells' bounds, per sweep the pairs' margins, counted.
pub(crate) fn certify(plan: &FoldPlan, structure: &Structure, state_waves: &[Vec3], kinematics: &Kinematics, reach: &Reach, hbar_over_mass: f64) -> (Split, Vec<usize>, Work) {
    let n = plan.k.len();
    let n2 = n * n;
    if plan.k.iter().any(|&s| s >= motion_atom::GROUND) {
        return (Split::refused("模型含激发态".into()), Vec::new(), Work::default());
    }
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
    let (bounds, mut work) = CellBounds::of(plan, kinematics);
    let on: Vec<crate::structure::BoxBounds> = reach
        .boxes
        .iter()
        .map(|bx| {
            let (b, w) = bounds.on_box(bx);
            work += w;
            b
        })
        .collect();
    // The radii ρ̄_a of a grouping on a box: everything else of H in row a within a's part, on every slot -- the rest
    // diagonal's far part and the generator's other cells (the decay is not in it: module documentation).
    let radii_of = |b: &crate::structure::BoxBounds, part: &[u32]| -> Vec<f64> {
        let mut radius = b.far_diagonal.clone();
        for (k, h) in b.h.iter().enumerate() {
            for a in 0..n {
                radius[a] += (0..n).filter(|&c| part[c] == part[a] && !(k == 0 && c == a)).map(|c| h[a * n + c]).sum::<f64>();
            }
        }
        radius
    };
    // An element's wave |q| = |K_a − K_c + K_k| (the step's frame) and its gap on a box: the least of its denominator
    // less the two radii.
    let wave = |k: usize, a: usize, c: usize| -> f64 { (0..3).map(|i| (state_waves[a][i] - state_waves[c][i] + plan.beats[k].wave[i]).powi(2)).sum::<f64>().sqrt() };
    let gap = |bi: usize, k: usize, a: usize, c: usize, radius: &[f64]| -> f64 {
        let bx = &reach.boxes[bi];
        let denominator = least_modulus(d0[a] - d0[c] - plan.beats[k].value, slope[a] - slope[c], bx.s_lo, bx.s_hi);
        parts_gap(&[GapElement { a, b: c, denominator }], radius)
    };
    // The pairs asked: every generator cell off the diagonal on its slot, and every pair of states at rest (a pair no
    // element joins still carries a coherence the jumps feed: it is one part unless its energies are apart).
    let mut asked: Vec<(usize, usize, usize)> = plan.generator_places().into_iter().map(|p| (p as usize / n2, (p as usize % n2) / n, p as usize % n)).filter(|&(_, a, c)| a != c).collect();
    asked.extend((0..n).flat_map(|a| (a + 1..n).map(move |c| (0, a, c))));
    asked.sort_unstable();
    asked.dedup();
    // The parts, grown from the matrix: every state its own part; a pair not apart on some box -- its gap less the
    // Doppler at the box's κ_max not a positive number -- joins its two parts; the radii grow with the parts, so the
    // pairs are asked again until none joins. Joining only brings more joining: the result is the finest grouping
    // closed under it, whatever the order.
    let mut part: Vec<u32> = (0..n as u32).collect();
    loop {
        let radii: Vec<Vec<f64>> = on.iter().map(|b| radii_of(b, &part)).collect();
        work += Work((on.len() * plan.beats.len() * n2) as f64);
        let mut joined = false;
        for &(k, a, c) in &asked {
            if part[a] == part[c] {
                continue;
            }
            let doppler = hbar_over_mass * wave(k, a, c);
            let apart = (0..on.len()).all(|bi| gap(bi, k, a, c, &radii[bi]) - doppler * reach.boxes[bi].kappa_max > 0.0);
            work += Work((on.len() * 12) as f64);
            if !apart {
                let (keep, gone) = (part[a].min(part[c]), part[a].max(part[c]));
                part.iter_mut().filter(|p| **p == gone).for_each(|p| *p = keep);
                joined = true;
            }
        }
        if !joined {
            break;
        }
    }
    // Numbered once in the exact blocks' order (a part may lie over several exact blocks: no element joins them, their
    // energies do); each exact block cut by them.
    let mut number: BTreeMap<u32, u32> = BTreeMap::new();
    for &i in structure.blocks.iter().flatten() {
        let next = number.len() as u32;
        number.entry(part[i]).or_insert(next);
    }
    let part: Vec<u32> = part.iter().map(|p| number.get(p).copied().unwrap_or(0)).collect();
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
        return (Split::refused("每个精确块里的态都分不开，只有一组".into()), Vec::new(), work);
    }
    let between = between_cells(plan, &part);
    let slots: Vec<usize> = between.keys().copied().collect();
    let cells: Vec<Vec<(u16, u16)>> = between.values().cloned().collect();
    let mut certificate = Vec::with_capacity(reach.boxes.len());
    let mut least_ratio = f64::INFINITY;
    for (bi, bx) in reach.boxes.iter().enumerate() {
        let (lo, hi) = (bx.s_lo, bx.s_hi);
        let radius = radii_of(&on[bi], &part);
        // The generator elements between parts: κ_split, the momentum their gaps hold to.
        let mut ks = f64::INFINITY;
        let mut positive = true;
        for (&k, list) in slots.iter().zip(&cells) {
            for &(r, c) in list {
                let (a, c) = (r as usize, c as usize);
                let g = gap(bi, k, a, c, &radius);
                let doppler = hbar_over_mass * wave(k, a, c);
                ks = smaller(ks, g / doppler);
                positive &= g - doppler * bx.kappa_max > 0.0;
            }
            work += Work((list.len() * 12) as f64);
        }
        let ratio = ks / bx.kappa_max;
        least_ratio = smaller(least_ratio, ratio);
        if !(ks >= bx.kappa_max) || !positive {
            return (Split::refused(format!("强度盒 [{lo:.3}, {hi:.3}] 上认证不过：κ_split/κ_max = {ratio:.3}")), Vec::new(), work);
        }
        certificate.push(CertifiedBox { s_lo: lo, s_hi: hi, kappa_split: ks });
    }
    let record = SplitRecord { least_ratio, folded: slots.len(), groups: 1 + part.iter().copied().max().unwrap_or(0) as usize, ..SplitRecord::default() };
    (Split { split: true, parts, part, certificate, record, ..Split::default() }, slots, work)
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
    /// Per S entry, in S's order, its wave q = K_a − K_b + K_k (rad/µm): the denominator turns by q·v in the step's
    /// frame (module documentation).
    pub waves: Vec<Vec3>,
    /// ħ/m (µm²/µs): the node's velocity v = (ħ/m)κ.
    pub hbar_over_mass: f64,
    /// Per product (k, k′) of folded beats (indices into `folded`) whose Ω_k + Ω_k′ is a slot of the plan and not a
    /// dropped beat: that slot κ(k, k′).
    pub products: Vec<(u32, u32, u32)>,
    /// Per dressing (component slot m, folded beat k into `folded`) whose Ω_m + Ω_k is a slot of the plan: that slot.
    pub dressings: Vec<(u32, u32, u32)>,
    /// The products' terms, ½(S_k V_k′ − V_k′ S_k) element by element: (target value cell, S entry, V value cell, ±½).
    pub product_terms: Vec<(u32, u32, u32, f64)>,
    /// The most terms on one product target and on one dressing target (the deviation's carry bounds a target's sum
    /// by them).
    pub crowd: [u32; 2],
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
