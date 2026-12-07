//! The F=1/F=2 split (spec `12_structure_fold.md` §6). Owner (`20_ownership.md` §1–§2) of "μ_eff" (`parts_gap`),
//! "拆块的范围认证、κ_split" (`certify`), "拆块的二阶项与缀饰" (`split_into_flat`) and of the judgement "拆不拆（整次运行）"
//! (`certify`).
//!
//! **One set of elements between parts, one path.** Everything below reads the fold's plan after the drop (B11, B12)
//! and the structure made from it (`Structure::of_plan`): the parts are the structure's exact blocks cut by the
//! states' fast parts (`Floquet::state_fast`: the ground F = 1 and F = 2 differ by one φ), numbered once over every
//! block's parts in block order (`Split::part`); the generator elements between parts are the plan's generator places
//! whose row and column lie in different parts (`between_cells`); the decay's between parts are the channel
//! components' products with columns in different parts. A part is a fast part over all of P (the photons' frequency
//! class: the jumps are cut by it, `structure::layout_of_plan`), and the step's blocks are the exact blocks cut by
//! the parts (`Split::blocks`): no other numbering. The certificate, the node's targets (`lay_split`), the layout's
//! cut by part and the step's blocks all read these. The bounds on the reach are the drop's (`structure::CellBounds`
//! on the plan's own boxes, `Reach::boxes`), the one reach bound.
//!
//! **What the split is, and where its error lives** (derivation in `research/FIX_split_unify.md` §9). The split is a
//! model reduction: the parts' generator to second order in the elements between parts (the frame change S, its
//! products and dressings), the rest between parts left out. Its error has one home, the run's model-error reading
//! (motion-solve `model_error.rs`): this model's node, split as here, against the 32-state model's elimination, not
//! split, on the run's own trajectory points. No prior bound is booked beside it. What the split guarantees itself is
//! that the reduction is defined wherever a trajectory can go: every denominator of S apart from zero on the whole
//! reach, at every momentum the reach allows. Every beat with elements between parts is folded (no choice: the
//! reduction is the whole second order, and what it leaves is read).
//!
//! **When** (§6.1) 【R4 §4】: once at model build, fixed for the run, for all-ground models only (one node per step).
//! On every box [s_lo, s_hi] of the reach and every generator element (k, a, b) between parts:
//! g = min_{s∈box} |d⁰_a − d⁰_b + s·(t_a − t_b) − Ω_k| − ρ̄_a − ρ̄_b, with d⁰ + s·t the rest slot's diagonal from the
//! terms known exactly on the reach (the factor 1 and the tweezer's share s without a Doppler power, `exact`) and ρ̄_a
//! the bound of the rest diagonal's far part (the drop's cell bounds): the least of S's denominator over the box, the
//! node's own diagonal being what `split_into_flat` divides by. Doppler: in the step's frame (motion-step `step.rs`:
//! K_s·v on state s's diagonal, slot k turning at Ω_k − K_k·v) the element's denominator is d_a − d_b − Ω_k + q·v with
//! q = K_a − K_b + K_k, so at κ it moves by at most (ħ/m)|q|κ; κ_split(box) = min over the elements g/((ħ/m)|q|), and
//! the run splits only where κ_split(box) ≥ κ_max(s_hi) with every margin g − (ħ/m)|q|κ_max positive, on every box
//! (the step's domain calls a node beyond κ_split unresolved, `14_step.md` §8). A bound that is not a number never
//! passes. Nothing else is asked of the parts here: how far the reduction is from the model it reduces -- the parts'
//! spectra and the couplings within them, the decay between parts it leaves out -- is the reading's.
//!
//! **On a dropped beat** the drop takes out the generator's terms and the decay products, not the channels'
//! components (a component may lie on any beat). So the dressings are written wherever they land; the products that
//! land on a dropped beat are not, nor are the dressed components' decay products whose beat difference is one
//! (`lay_split`, the layout's decay pairs). The norm y of both (`gone_norm`: per box at the margins, row by row for
//! the decay; the largest over the boxes, a trajectory moves between them) is the drop's, added to its Y
//! (`DropBound::y`), where the drop's own terms on that beat are.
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
/// Precondition: `radii` per state of P, the bound of what its diagonal may hold beyond the exact part. Guarantee:
/// every element's denominator apart from zero when > 0; +∞ without an element; NaN where a number is not one. Work: 3
/// per element.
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
    /// The norm y of the products and dressings on dropped beats, added to the drop's Y (0 where none lands on one).
    pub gone: f64,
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

/// What the gone beats' norm reads of one box (module documentation): per slot between parts ε_k and s_k; per
/// channel (fast index, axis) its components' (lab vector, per row of P the row's norm).
struct BoxTerms {
    eps: Vec<f64>,
    s: Vec<f64>,
    components: Vec<Vec<(Vec<i32>, Vec<f64>)>>,
}

/// The reach certificate and κ_split (spec §6.1; owner "拆块的范围认证、κ_split"; judgement "拆不拆（整次运行）"), on the
/// plan after the drop and its structure (module documentation). `state_fast` per model state its fast part;
/// `state_waves` per state of P its wave vector K_a (rad/µm, `fold::frame_wave`, the step's); `reach` the boxes on the
/// plan's own columns; `gone` the dropped beats. Guarantee: `split` only for an all-ground model whose every box holds
/// κ_split ≥ κ_max(s_hi) with every margin a positive number; the reason otherwise; where it splits, the slots with
/// elements between parts (all folded) and the gone beats' norm y in the record. Work: per box the cells' bounds and
/// the elements' margins, counted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify(plan: &FoldPlan, structure: &Structure, state_fast: &[[i64; 2]], state_waves: &[Vec3], kinematics: &Kinematics, reach: &Reach, hbar_over_mass: f64, gone: &[Vec<i32>]) -> (Split, Vec<usize>, Work) {
    let n = plan.k.len();
    let n2 = n * n;
    if plan.k.iter().any(|&s| s >= motion_atom::GROUND) {
        return (Split::refused("模型含激发态".into()), Vec::new(), Work::default());
    }
    // The parts: the states by fast part (one number per fast part, ascending), and each exact block cut by them.
    let fast: std::collections::BTreeSet<[i64; 2]> = plan.k.iter().map(|&s| state_fast[s]).collect();
    let fast: Vec<[i64; 2]> = fast.into_iter().collect();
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
        return (Split::refused("每个块里只有一种 F".into()), Vec::new(), Work::default());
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
    // The channel components: (fast index, axis) → slot → its elements.
    let mut channels: BTreeMap<([i64; 2], u8), BTreeMap<u32, Vec<usize>>> = BTreeMap::new();
    for (e, je) in plan.jump_elements.iter().enumerate() {
        channels.entry((je.channel, je.axis)).or_default().entry(je.slot).or_default().push(e);
    }
    // Per element between parts its wave |q| = |K_a − K_b + K_k| (the step's frame).
    let waves: Vec<Vec<f64>> = slots
        .iter()
        .zip(&cells)
        .map(|(&k, list)| list.iter().map(|&(a, c)| (0..3).map(|i| (state_waves[a as usize][i] - state_waves[c as usize][i] + plan.beats[k].wave[i]).powi(2)).sum::<f64>().sqrt()).collect())
        .collect();
    let (bounds, mut work) = CellBounds::of(plan, kinematics);
    let mut certificate = Vec::with_capacity(reach.boxes.len());
    let mut boxes = Vec::with_capacity(reach.boxes.len());
    let mut least_ratio = f64::INFINITY;
    for bx in &reach.boxes {
        let (b, w) = bounds.on_box(bx);
        work += w;
        let (lo, hi) = (bx.s_lo, bx.s_hi);
        // Per channel its components' row norms (the gone beats' norm reads them): row b's 2-norm from its elements'
        // bounds.
        let mut components: Vec<Vec<(Vec<i32>, Vec<f64>)>> = Vec::with_capacity(channels.len());
        for comps in channels.values() {
            let rows_of = |elements: &[usize]| -> Vec<f64> {
                let mut rows = vec![0.0; n];
                for &e in elements {
                    rows[place[plan.jump_elements[e].b as usize]] += b.jump[e] * b.jump[e];
                }
                rows.iter().map(|x| x.sqrt()).collect()
            };
            components.push(comps.iter().map(|(&slot, el)| (lab_of(slot).to_vec(), rows_of(el))).collect());
            work += Work(comps.values().map(Vec::len).sum::<usize>() as f64 * COMPLEX);
        }
        // The generator elements between parts: margins, κ_split, ε_k, s_k.
        let mut ks = f64::INFINITY;
        let (mut eps, mut ss) = (Vec::with_capacity(slots.len()), Vec::with_capacity(slots.len()));
        let mut positive = true;
        for ((&k, list), q) in slots.iter().zip(&cells).zip(&waves) {
            let omega_k = plan.beats[k].value;
            let mut v = vec![0.0; n2];
            let mut s = vec![0.0; n2];
            for (&(r, c), &q) in list.iter().zip(q) {
                let (a, c) = (r as usize, c as usize);
                let denominator = least_modulus(d0[a] - d0[c] - omega_k, slope[a] - slope[c], lo, hi);
                let g = parts_gap(&[GapElement { a, b: c, denominator }], &b.far_diagonal);
                let doppler = hbar_over_mass * q;
                ks = smaller(ks, g / doppler);
                let margin = g - doppler * bx.kappa_max;
                positive &= margin > 0.0;
                v[a * n + c] = b.h[k][a * n + c];
                s[a * n + c] = b.h[k][a * n + c] / margin;
            }
            eps.push(norm_bound(&v, n));
            ss.push(norm_bound(&s, n));
            work += Work((list.len() * 12) as f64);
        }
        let ratio = ks / bx.kappa_max;
        least_ratio = smaller(least_ratio, ratio);
        if !(ks >= bx.kappa_max) || !positive {
            return (Split::refused(format!("强度盒 [{lo:.3}, {hi:.3}] 上认证不过：κ_split/κ_max = {ratio:.3}")), Vec::new(), work);
        }
        certificate.push(CertifiedBox { s_lo: lo, s_hi: hi, kappa_split: ks });
        boxes.push(BoxTerms { eps, s: ss, components });
    }
    let labs: Vec<Vec<i32>> = slots.iter().map(|&k| plan.beats[k].coordinates.clone()).collect();
    let gone_norm = boxes.iter().map(|t| gone_norm(t, &labs, gone)).fold(0.0, larger);
    work += Work((boxes.len() * slots.len() * slots.len()) as f64);
    let record = SplitRecord { least_ratio, folded: slots.len(), gone: gone_norm, ..SplitRecord::default() };
    (Split { split: true, parts, part, certificate, record, ..Split::default() }, slots, work)
}

/// The norm y of what the split would put on a dropped beat and the layout does not make, on one box (module
/// documentation): the products onto one, Σ s_k ε_k′; and per channel the decay products ℓ′_l†ℓ′_r of the dressed
/// components whose beat difference is one, beyond the undressed ones (the drop's own) -- per row b of P,
/// ½((n_lb + d_lb)(n_rb + d_rb) − n_lb·n_rb), n the row's norm, d its dressing's (Σ_k n_{l−k,b}·s_k): a product of two
/// components is a sum over the rows they share, so components on rows apart give none.
fn gone_norm(t: &BoxTerms, labs: &[Vec<i32>], gone: &[Vec<i32>]) -> f64 {
    let sum = |x: &[i32], y: &[i32]| -> Vec<i32> { x.iter().zip(y).map(|(p, q)| p + q).collect() };
    let mut y = 0.0;
    for k in 0..labs.len() {
        for k2 in 0..labs.len() {
            if gone.contains(&sum(&labs[k], &labs[k2])) {
                y += t.s[k] * t.eps[k2];
            }
        }
    }
    for comps in &t.components {
        let Some(n) = comps.first().map(|c| c.1.len()) else { continue };
        let mut grown: BTreeMap<Vec<i32>, (Vec<f64>, Vec<f64>)> = comps.iter().map(|(lab, rows)| (lab.clone(), (rows.clone(), vec![0.0; n]))).collect();
        for (lab, rows) in comps {
            for k in 0..labs.len() {
                let d = &mut grown.entry(sum(lab, &labs[k])).or_insert_with(|| (vec![0.0; n], vec![0.0; n])).1;
                for (x, r) in d.iter_mut().zip(rows) {
                    *x += r * t.s[k];
                }
            }
        }
        for (l, (nl, dl)) in &grown {
            for (r, (nr, dr)) in &grown {
                let lab: Vec<i32> = r.iter().zip(l).map(|(p, q)| p - q).collect();
                if gone.contains(&lab) {
                    y += (0..n).map(|b| 0.5 * ((nl[b] + dl[b]) * (nr[b] + dr[b]) - nl[b] * nr[b])).sum::<f64>();
                }
            }
        }
    }
    y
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
