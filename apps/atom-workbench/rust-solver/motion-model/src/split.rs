//! The F=1/F=2 split (spec `12_structure_fold.md` §6). Owner (`20_ownership.md` §1–§2) of "μ_eff"
//! (`parts_gap`), "拆块的范围认证、κ_split" (`certify`), "拆块的二阶项与缀饰" (`split_into`), and of the
//! judgements "拆不拆（整次运行）" (`certify`) and "二阶项折不折" (`second_order`).
//!
//! **When** (§6.1) 【R4 §4】: once at model build, fixed for the run, for all-ground models only (one node per step).
//! Every exact block is cut into parts by its fast parts (the ground F=1, F=2). The reach certificate: per block and
//! per structural element (k, a, b) between parts, on the reach's intensity boxes [s_lo, s_hi] (`Plan::reach`),
//! g_box(k, a, b) = min_{s∈[s_lo, s_hi]} |d⁰_a − d⁰_b + s·(t_a − t_b) − Ω⁰_k| − ρ̄_a − ρ̄_b (the first term an affine
//! function's modulus, exact at the ends or its zero; t_a the tweezer shift's slope in s; ρ̄_a the far light's
//! elementwise bounds in row a within a's part over all slots, by `Out::bounds` on the reach's amplitude bounds, the
//! same set the drop tier uses). Doppler: μ_box(κ) = g_box − (ħ/m)·|K_ab,k|·κ, so κ_split(box) =
//! min_{(k,a,b), K≠0} g_box·m/(ħ·|K_ab,k|), and K = 0 elements need g_box > 0. A block splits when κ_split(box) ≥
//! κ_max(s_hi) on every box; otherwise the whole run does not split. Why: Gershgorin discs hold each part's spectrum;
//! with μ_box > 0 the parts' spectra stay apart after the shift Ω, so S's elementwise denominators are nonzero, and
//! within the reach κ ≤ κ_max(s), so every node's μ_eff ≥ μ_box(κ) > 0. A node beyond κ_split(s) can only belong
//! to an atom already above the escape energy: the step's domain calls it unresolved (`14_step.md` §8). Run record:
//! split or not, every block's min g_box, the least κ_split/κ_max.
//!
//! **Per node** (§6.2, `split_into`): S_k,ab = V_k,ab/(d_a − d_b − Ω_k) per beat, d the frame's rest-slot diagonal;
//! each part's generator gains ½[S, V], per beat pair ½(S_k V_k′ − V_k′ S_k) on Ω_k + Ω_k′, the gradient by the product
//! rule, ∇S_k = (∇V_k − S_k·∇(d_a − d_b))/(d_a − d_b − Ω_k); the elements between parts zeroed; the channels dressed
//! at the source, L′ = L(1 − S), ∇L′ = ∇L(1 − S) − L∇S; the decay within parts, Γ′_b = Σ_c (L′_c P_b)†(L′_c P_b)
//! (Lindblad; the hazard the parts' channels' jump rates summed). Jumps by (class, part); a split model takes one node
//! per step (`photon` asserts it).
//!
//! **μ_eff** (§6.3, `parts_gap`): min over the structural elements between parts of (|d_a − d_b − Ω_k| − r_a − r_b),
//! r a state's Gershgorin radius within its part (the part's beats included); for §6.1 the denominators at their box
//! minimum and the radii ρ̄, for §6.4 the structure point node's values.
//!
//! **Second order by beats** (§6.4, `second_order`): candidates the rest beat's S term and each beat's S(k) with the
//! beat it lands on; not folding one costs 2ε_k/μ_k + (ε_k²/μ_k)·min(T, τ_mem), ε_k = ‖V_k‖₂ and μ_k = `parts_gap`
//! of this term alone at the structure point, τ_mem from the selection's `memory` (`16_refold_paths.md` §6) at the
//! structure point; the third-order remainder after folding η = ‖V‖²/(μ_eff·ω_in); the work counted in full; the
//! prefix by §3's W rule. The choice and each term's estimate go into the run record; the split's actual error rides
//! on the selection's A (its paths walk the split model). 【REVIEW_LOG 1852 on】

//!
//! **Parts and channels**: a state's part is its fast part n_s (the frame's, `fold/plan.rs`): the ground F = 1 and
//! F = 2 differ by one φ. The dressed channels are given per part, each channel's columns restricted to one part
//! (L′_c P_b), so that the decay `Node::set_decay` makes is Γ′ = Σ_c Σ_b (L′_c P_b)†(L′_c P_b) and the jumps are
//! drawn by (class, part) as the channels come.

use crate::fold::Draft;
use crate::node::{Channel, ChannelPart, LegacyNode as Node};
use crate::structure::{least_work_measure, Structure};
use crate::tables::Reach;
use motion_core::units::{rounding, ORDER, POPULATION_TARGET};
use motion_core::{Mat, Work, C64, COMPLEX, DIVISION};
use std::collections::BTreeMap;

/// One structural element between parts as `parts_gap` takes it (spec §6.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GapElement {
    /// The states a and b (indices into P).
    pub a: usize,
    pub b: usize,
    /// |d_a − d_b − Ω_k| (rad/µs): at the box minimum for §6.1, at the structure point for §6.4.
    pub denominator: f64,
}

/// The split's run record (spec §6.1, §6.4; readers: the result's notes, `20_ownership.md` §3).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitRecord {
    /// Every block's least g_box (rad/µs).
    pub least_gap: Vec<f64>,
    /// The least κ_split/κ_max over the blocks and boxes.
    pub least_ratio: f64,
    /// Per second-order candidate: whether folded, and its error estimate.
    pub terms: Vec<(bool, f64)>,
    /// η = ‖V‖²/(μ_eff·ω_in), the third-order remainder after folding, at the structure point (dimensionless).
    pub remainder: f64,
}

/// The split of a model, fixed for the run (spec §6.1).
#[derive(Clone, Debug, PartialEq)]
pub struct Split {
    /// Whether the run splits.
    pub split: bool,
    /// Per exact block its parts (indices into P), when split.
    pub parts: Vec<Vec<Vec<usize>>>,
    /// κ_split(box) per box (1/µm), the step's domain reads it (`14_step.md` §8).
    pub kappa_split: Vec<f64>,
    /// The second-order terms folded (indices into the candidates): the old path's node slots.
    pub folded: Vec<usize>,
    pub record: SplitRecord,
    /// The new path's pre-laid targets (spec §6.2; B13), laid by `lay_split`; empty where the run does not split.
    pub layout: SplitLayout,
}

impl Split {
    /// The part (numbered over every exact block's parts, in block order) of P's state `state`; None when the run does
    /// not split (spec §6.1: the node carries no partition, the model does). Work: none counted.
    pub fn part_of(&self, state: usize) -> Option<u32> {
        if !self.split {
            return None;
        }
        self.parts.iter().flatten().position(|p| p.contains(&state)).map(|k| k as u32)
    }

    /// The number of parts over every exact block (0 when the run does not split).
    pub fn part_count(&self) -> usize {
        if self.split { self.parts.iter().map(Vec::len).sum() } else { 0 }
    }
}

/// μ_eff, the one implementation (spec §6.3; owner "μ_eff"): min over the elements of (denominator − r_a − r_b).
/// Precondition: `radii` per state of P, within its part. Guarantee: the parts' spectra apart when > 0; +∞ without an
/// element. Work: 3 per element.
pub fn parts_gap(elements: &[GapElement], radii: &[f64]) -> f64 {
    elements.iter().map(|e| e.denominator - radii[e.a] - radii[e.b]).fold(f64::INFINITY, f64::min)
}

/// A structural element between parts on a slot: (slot, a, b) with |K| the bound of its bond's wave vector (rad/µm).
struct Between {
    slot: usize,
    a: usize,
    b: usize,
    wave: f64,
}

/// The structural generator elements of P between parts (direct terms and pairs that the structure keeps), and per
/// state its far-light row bound on a box (`far`).
fn between_parts(draft: &Draft, part: &[[i64; 2]]) -> Vec<Between> {
    let plan = &draft.plan;
    let legs = &draft.legs;
    let beams_k = |c: crate::fold::Coef| -> f64 { legs.wave_bound(c) };
    let mut out: BTreeMap<(usize, usize, usize), f64> = BTreeMap::new();
    for d in plan.direct.iter().filter(|d| !d.channel) {
        if let Some(k) = d.slot {
            if part[d.row] != part[d.column] {
                let w = beams_k(legs.hamiltonian[d.leg].coef);
                let e = out.entry((k, d.row, d.column)).or_insert(0.0);
                *e = e.max(w);
            }
        }
    }
    for run in plan.runs.iter().filter(|r| !r.derivative) {
        let crate::fold::Output::Pair(li) = run.output else { continue };
        let w = beams_k(legs.hamiltonian[li].coef) + beams_k(legs.hamiltonian[run.right].coef);
        let cols = run.columns.len();
        for (o, slot) in run.slots.iter().enumerate() {
            let (b, a) = (run.rows[o / cols], run.columns[o % cols]);
            if let Some(k) = slot {
                if part[a] != part[b] {
                    let e = out.entry((*k, b, a)).or_insert(0.0);
                    *e = e.max(w);
                }
            }
        }
    }
    out.into_iter().map(|((slot, b, a), wave)| Between { slot, a, b, wave }).collect()
}

/// ρ̄_a on one box: the far light's elementwise bounds in row a within a's part, over every slot (spec §6.1): the
/// beams' direct terms and the other forms' at their largest coefficients, the pairs by the box's amplitude bounds
/// (`IntensityBox::amplitude_bounds`, the fold's amplitude order, `Rs::reach_columns`). Work: per output 2.
fn far(draft: &Draft, part: &[[i64; 2]], bounds: &[f64]) -> (Vec<f64>, Work) {
    let plan = &draft.plan;
    let legs = &draft.legs;
    let n = plan.kept.len();
    let mut rho = vec![0.0; n];
    let mut work = 0.0;
    for d in plan.direct.iter().filter(|d| !d.channel && d.slot.is_some()) {
        let l = &legs.hamiltonian[d.leg];
        if matches!(l.coef, crate::fold::Coef::One | crate::fold::Coef::Intensity) || part[d.row] != part[d.column] {
            continue;
        }
        rho[d.row] += legs.largest(l.coef) * l.matrix[(plan.kept[d.row], plan.kept[d.column])].abs();
        work += 2.0;
    }
    // The amplitude bounds per (block, right leg, column), in the lift runs' order.
    let mut offsets: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
    let mut offset = 0;
    for run in plan.runs.iter().filter(|r| r.output == crate::fold::Output::Lift) {
        for &a in &run.columns {
            offsets.insert((run.block, run.right, a), offset);
            offset += plan.blocks[run.block].states.len();
        }
    }
    for run in plan.runs.iter().filter(|r| !r.derivative) {
        let crate::fold::Output::Pair(li) = run.output else { continue };
        let l = &legs.hamiltonian[li];
        let blk = &plan.blocks[run.block];
        let cl = legs.largest(l.coef);
        let cols = run.columns.len();
        for (o, slot) in run.slots.iter().enumerate() {
            let (b, a) = (run.rows[o / cols], run.columns[o % cols]);
            if slot.is_none() || part[a] != part[b] {
                continue;
            }
            let Some(&off) = offsets.get(&(run.block, run.right, a)) else { continue };
            let sum: f64 = blk.states.iter().enumerate().map(|(x, &sx)| l.matrix[(plan.kept[b], sx)].abs() * bounds.get(off + x).copied().unwrap_or(f64::INFINITY)).sum();
            rho[b] += cl * sum;
            work += 2.0 * blk.states.len() as f64;
        }
    }
    (rho, Work(work))
}

/// The reach certificate and κ_split (spec §6.1; owner "拆块的范围认证、κ_split"; judgement "拆不拆（整次运行）").
/// Precondition: `reach` the model's `Plan::reach`. Guarantee: `split` only for an all-ground model whose every
/// block holds κ_split(box) ≥ κ_max(s_hi) on every box (and g_box > 0 for its elements without a wave vector);
/// otherwise the whole run does not split. Work: per box and element 6 + one `parts_gap`.
pub fn certify(structure: &Structure, reach: &Reach) -> (Split, Work) {
    let draft = structure.draft();
    let plan = &draft.plan;
    let n = plan.kept.len();
    let none = || Split { split: false, parts: Vec::new(), kappa_split: Vec::new(), folded: Vec::new(), record: SplitRecord::default(), layout: SplitLayout::default() };
    if n != motion_atom::GROUND {
        return (none(), Work::default());
    }
    // CHECK8 research (`ZLC_K8NOSPLIT`, default off): G unsplit, for the order pair's dense prototype.
    if std::env::var("ZLC_K8NOSPLIT").is_ok() {
        return (none(), Work::default());
    }
    let part: Vec<[i64; 2]> = plan.kept.iter().map(|&s| plan.fast[s]).collect();
    let parts: Vec<Vec<Vec<usize>>> = structure
        .blocks
        .iter()
        .map(|block| {
            let mut by: BTreeMap<[i64; 2], Vec<usize>> = BTreeMap::new();
            for &i in block {
                by.entry(part[i]).or_default().push(i);
            }
            by.into_values().collect()
        })
        .collect();
    if parts.iter().all(|p| p.len() < 2) {
        return (none(), Work::default());
    }
    let elements = between_parts(draft, &part);
    let mut work = Work::default();
    let hm = structure.hbar_over_mass;
    let mut least_gap = vec![f64::INFINITY; structure.blocks.len()];
    let block_of: Vec<usize> = (0..n).map(|i| structure.blocks.iter().position(|b| b.contains(&i)).unwrap_or(0)).collect();
    let mut kappa_split = Vec::with_capacity(reach.boxes.len());
    let mut least_ratio = f64::INFINITY;
    let mut ok = true;
    for bx in &reach.boxes {
        let (rho, w) = far(draft, &part, &bx.amplitude_bounds);
        work += w;
        let mut ks = f64::INFINITY;
        for e in &elements {
            let (sa, sb) = (plan.kept[e.a], plan.kept[e.b]);
            let d0 = (plan.energy[sa] + plan.frame_diagonal[sa]) - (plan.energy[sb] + plan.frame_diagonal[sb]) - plan.slots.values_of[e.slot];
            let t = plan.slope[sa] - plan.slope[sb];
            // min over s ∈ [s_lo, s_hi] of |d0 + s·t|: at the ends, or zero where the line crosses inside.
            let at = |s: f64| (d0 + s * t).abs();
            let mut lowest = at(bx.s_lo).min(at(bx.s_hi));
            if t != 0.0 {
                let s0 = -d0 / t;
                if s0 > bx.s_lo && s0 < bx.s_hi {
                    lowest = 0.0;
                }
            }
            let g = lowest - rho[e.a] - rho[e.b];
            work += Work(6.0);
            least_gap[block_of[e.a]] = least_gap[block_of[e.a]].min(g);
            if e.wave == 0.0 {
                if !(g > 0.0) {
                    ok = false;
                }
            } else {
                ks = ks.min(g / (hm * e.wave));
            }
        }
        if !(ks >= bx.kappa_max) {
            ok = false;
        }
        least_ratio = least_ratio.min(ks / bx.kappa_max);
        kappa_split.push(ks);
    }
    let record = SplitRecord { least_gap, least_ratio, terms: Vec::new(), remainder: 0.0 };
    if !ok {
        return (Split { split: false, parts: Vec::new(), kappa_split: Vec::new(), folded: Vec::new(), record, layout: SplitLayout::default() }, work);
    }
    (Split { split: true, parts, kappa_split, folded: Vec::new(), record, layout: SplitLayout::default() }, work)
}

/// Which second-order terms to fold (spec §6.4; judgement "二阶项折不折"). Precondition: `structure_point` the node
/// at the structure point (trap centre, atom at rest); `memory` τ_mem there; `t` the run's length (µs). Guarantee: the
/// prefix of least W by §3's rule (sorted by estimate, the smallest left unfolded; target the population target, the
/// work the node's plus what the folded terms bring); every term's estimate 2ε_k/μ_k + (ε_k²/μ_k)·min(T, τ_mem) in the
/// record, and η = ‖V‖²/(μ_eff·ω_in), ω_in the largest within-part off-diagonal modulus. Work: per candidate one
/// ‖V_k‖₂ and one `parts_gap`.
pub fn second_order(split: &mut Split, structure_point: &Node, memory: f64, t: f64) -> Work {
    let node = structure_point;
    let n = node.dimension;
    let slots = node.beats.len();
    let h: Vec<Vec<C64>> = (0..slots).map(|k| hamiltonian(node, k)).collect();
    let channels: usize = node.channels.iter().map(|c| c.components.len()).sum();
    let (folded, work) = choose_terms(split, &h, &node.beats, n, channels, node.work.0, memory, t);
    split.folded = folded;
    work
}

/// §6.4's choice on the slots' H_k = Ĝ_k + (i/2)Γ_k at the structure point (`second_order`, `second_order_flat`):
/// the record's terms and remainder written, the folded slots returned. `channels` the node's channel components,
/// `base` its work.
#[allow(clippy::too_many_arguments)]
pub(crate) fn choose_terms(split: &mut Split, h: &[Vec<C64>], beats: &[f64], n: usize, channels: usize, base: f64, memory: f64, t: f64) -> (Vec<usize>, Work) {
    let slots = beats.len();
    let part = part_of(split, n);
    let mut work = Work::default();
    // The radii r_a within a's part over every slot, and ω_in, the largest within-part off-diagonal modulus.
    let mut radii = vec![0.0; n];
    let mut omega_in = 0.0_f64;
    for hk in h {
        for a in 0..n {
            for b in 0..n {
                if b != a && part[a] == part[b] {
                    let m = hk[a * n + b].abs();
                    radii[a] += m;
                    omega_in = omega_in.max(m);
                }
            }
        }
    }
    work += Work((slots * n * n) as f64 * (DIVISION + 4.0));
    let d = rest_diagonal(&h[0], n);
    let horizon = t.min(memory);
    let mut estimates = Vec::with_capacity(slots);
    let mut costs = Vec::with_capacity(slots);
    let mut all = Vec::new();
    let mut v_total = Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
    for (k, hk) in h.iter().enumerate() {
        let (v, nonzero) = between(hk, n, &part);
        for (x, y) in v_total.data.iter_mut().zip(&v.data) {
            *x += *y;
        }
        let (epsilon, w) = match v.norm2() {
            Ok(x) => x,
            Err(_) => v.norm2_bound(),
        };
        work += w;
        let elements: Vec<GapElement> = (0..n)
            .flat_map(|a| (0..n).map(move |b| (a, b)))
            .filter(|&(a, b)| part[a] != part[b] && v[(a, b)] != C64::ZERO)
            .map(|(a, b)| GapElement { a, b, denominator: (d[a] - d[b] - beats[k]).abs() })
            .collect();
        all.extend(elements.iter().copied());
        let mu = parts_gap(&elements, &radii);
        work += Work(3.0 * elements.len() as f64);
        let estimate = if nonzero == 0 {
            0.0
        } else if mu > 0.0 {
            2.0 * epsilon / mu + epsilon * epsilon / mu * horizon
        } else {
            f64::INFINITY
        };
        estimates.push(estimate);
        costs.push((nonzero as f64) * (n as f64) * (2.0 * slots as f64 + channels as f64 + 1.0) * COMPLEX);
    }
    let mut order: Vec<usize> = (0..slots).collect();
    order.sort_by(|&x, &y| estimates[x].total_cmp(&estimates[y]).then(x.cmp(&y)));
    let mut best: Option<(f64, usize)> = None;
    for k in 0..=slots {
        let error: f64 = order[..k].iter().map(|&i| estimates[i]).sum();
        let w = base + order[k..].iter().map(|&i| costs[i]).sum::<f64>();
        let measure = least_work_measure(w, &[POPULATION_TARGET], &[error], ORDER);
        if measure.is_finite() && best.is_none_or(|(b, _)| measure < b) {
            best = Some((measure, k));
        }
    }
    // Nothing feasible: fold every term (the least error the split can have).
    let unfolded = best.map_or(0, |(_, k)| k);
    let mut folded: Vec<usize> = order[unfolded..].to_vec();
    folded.sort_unstable();
    split.record.terms = (0..slots).map(|i| (folded.binary_search(&i).is_ok(), estimates[i])).collect();
    let mu_eff = parts_gap(&all, &radii);
    let (v_norm, w) = v_total.norm2().unwrap_or_else(|_| v_total.norm2_bound());
    work += w;
    split.record.remainder = if v_norm == 0.0 { 0.0 } else { v_norm * v_norm / (mu_eff * omega_in) };
    (folded, work + Work(4.0 * (slots * (slots + 1)) as f64))
}

/// The split applied to a node in place (spec §6.2; owner "拆块的二阶项与缀饰"). Precondition: `split.split`; the
/// node one of this model's. Guarantee: no element left between parts; the folded terms' ½[S_k, V_k′] on the slot of
/// Ω_k + Ω_k′; the channels dressed L′ = L(1 − S) and given per part; the decay Lindblad within parts by
/// `Node::set_decay`; the hazard the parts' channels' jump rates summed. Work: per beat pair the ½[S, V] products,
/// the dressing and the decay products, counted.
pub fn split_into(node: &mut Node, split: &Split) -> Work {
    assert!(split.split, "split_into on a model that does not split");
    let n = node.dimension;
    let n2 = n * n;
    let slots = node.beats.len();
    let part = part_of(split, n);
    let mut work = Work::default();
    // H_k = Ĝ_k + (i/2)Γ_k: the decay is made again from the dressed channels.
    let mut h: Vec<Vec<C64>> = (0..slots).map(|k| hamiltonian(node, k)).collect();
    let d = rest_diagonal(&h[0], n);
    let dd: [Vec<f64>; 3] = std::array::from_fn(|i| {
        let g = node.gradient_of(i, 0).start;
        (0..n).map(|a| node.elements[g + a * n + a].re).collect()
    });
    let mut v_k: Vec<(Mat, [Mat; 3])> = Vec::with_capacity(slots);
    let mut s_k: Vec<Option<(Mat, [Mat; 3])>> = vec![None; slots];
    for k in 0..slots {
        let (v, _) = between(&h[k], n, &part);
        let dv: [Mat; 3] = std::array::from_fn(|i| {
            let g = node.gradient_of(i, k).start;
            let full: Vec<C64> = node.elements[g..g + n2].to_vec();
            between(&full, n, &part).0
        });
        if split.folded.binary_search(&k).is_ok() {
            let mut s = zeros(n);
            let mut ds: [Mat; 3] = std::array::from_fn(|_| zeros(n));
            for a in 0..n {
                for b in 0..n {
                    if part[a] == part[b] || (v[(a, b)] == C64::ZERO && (0..3).all(|i| dv[i][(a, b)] == C64::ZERO)) {
                        continue;
                    }
                    let den = d[a] - d[b] - node.beats[k];
                    let sab = v[(a, b)] * (1.0 / den);
                    s[(a, b)] = sab;
                    for i in 0..3 {
                        ds[i][(a, b)] = (dv[i][(a, b)] - sab * (dd[i][a] - dd[i][b])) * (1.0 / den);
                    }
                    work += Work(DIVISION + 7.0 * COMPLEX);
                }
            }
            s_k[k] = Some((s, ds));
        }
        v_k.push((v, dv));
    }
    // Zero between parts, in every slot's H and gradient.
    for k in 0..slots {
        for a in 0..n {
            for b in 0..n {
                if part[a] != part[b] {
                    h[k][a * n + b] = C64::ZERO;
                    for i in 0..3 {
                        let g = node.gradient_of(i, k).start;
                        node.elements[g + a * n + b] = C64::ZERO;
                    }
                }
            }
        }
    }
    // ½[S_k, V_k′] onto the slot of Ω_k + Ω_k′, its gradient by the product rule.
    for k in 0..slots {
        let Some((s, ds)) = &s_k[k] else { continue };
        for (k2, (v, dv)) in v_k.iter().enumerate() {
            if split.folded.binary_search(&k2).is_err() {
                continue;
            }
            let Some(target) = slot_of(&node.beats, node.beats[k] + node.beats[k2]) else { continue };
            let (sv, w1) = Mat::mul(s, v);
            let (vs, w2) = Mat::mul(v, s);
            work += w1 + w2;
            for (x, (a, b)) in h[target].iter_mut().zip(sv.data.iter().zip(&vs.data)) {
                *x += (*a - *b) * 0.5;
            }
            for i in 0..3 {
                let (a1, w1) = Mat::mul(&ds[i], v);
                let (a2, w2) = Mat::mul(v, &ds[i]);
                let (b1, w3) = Mat::mul(s, &dv[i]);
                let (b2, w4) = Mat::mul(&dv[i], s);
                work += w1 + w2 + w3 + w4;
                let g = node.gradient_of(i, target).start;
                for (o, x) in node.elements[g..g + n2].iter_mut().enumerate() {
                    *x += (a1.data[o] - a2.data[o] + b1.data[o] - b2.data[o]) * 0.5;
                }
            }
        }
    }
    // The generator without decay (set_decay below adds the new one's −(i/2)Γ′).
    for k in 0..slots {
        node.elements[k * n2..(k + 1) * n2].copy_from_slice(&h[k]);
        node.decay[k] = zeros(n);
    }
    // The channels dressed at the source: component j of L times (1 − S) with S = Σ_k S_k e^{−iΩ_k t} lands
    // L_j·S_k on the slot of Ω_j + Ω_k; then each channel given per part (its columns restricted).
    let mut dressed: Vec<Channel> = Vec::new();
    for c in &node.channels {
        let mut comps: BTreeMap<usize, (Mat, [Mat; 3])> = BTreeMap::new();
        for p in &c.components {
            let e = comps.entry(p.slot).or_insert_with(|| (zeros(n), std::array::from_fn(|_| zeros(n))));
            work += e.0.add_scaled(C64::ONE, &p.value);
            for i in 0..3 {
                work += e.1[i].add_scaled(C64::ONE, &p.gradient[i]);
            }
            for (k, sk) in s_k.iter().enumerate() {
                let Some((s, ds)) = sk else { continue };
                let Some(target) = slot_of(&node.beats, node.beats[p.slot] + node.beats[k]) else { continue };
                let e = comps.entry(target).or_insert_with(|| (zeros(n), std::array::from_fn(|_| zeros(n))));
                work += Mat::mul_add(&mut e.0, C64::real(-1.0), &p.value, s);
                for i in 0..3 {
                    work += Mat::mul_add(&mut e.1[i], C64::real(-1.0), &p.gradient[i], s);
                    work += Mat::mul_add(&mut e.1[i], C64::real(-1.0), &p.value, &ds[i]);
                }
            }
        }
        for b in distinct(&part) {
            let restrict = |m: &Mat| -> Mat {
                let mut out = m.clone();
                for row in 0..n {
                    for col in 0..n {
                        if part[col] != b {
                            out[(row, col)] = C64::ZERO;
                        }
                    }
                }
                out
            };
            let components: Vec<ChannelPart> = comps
                .iter()
                .map(|(&slot, (v, g))| ChannelPart { slot, value: restrict(v), gradient: std::array::from_fn(|i| restrict(&g[i])) })
                .filter(|p| p.value.data.iter().chain(p.gradient.iter().flat_map(|g| g.data.iter())).any(|z| *z != C64::ZERO))
                .collect();
            if !components.is_empty() {
                dressed.push(Channel { class: c.class, axis: c.axis, components });
            }
        }
    }
    dressed.sort_by_key(|c| c.class);
    node.channels = dressed;
    node.work += work;
    let beats = node.beats.clone();
    let pair = move |left: usize, right: usize| -> Option<usize> {
        if left == right {
            return Some(0);
        }
        slot_of(&beats, beats[right] - beats[left])
    };
    work + node.set_decay(&pair)
}

/// Every state's part (a global part number), from the split's blocks and parts; a state in no listed part is one of
/// its own.
pub(crate) fn part_of(split: &Split, n: usize) -> Vec<usize> {
    let mut part = vec![usize::MAX; n];
    let mut number = 0;
    for block in &split.parts {
        for p in block {
            for &s in p {
                part[s] = number;
            }
            number += 1;
        }
    }
    for x in part.iter_mut() {
        if *x == usize::MAX {
            *x = number;
            number += 1;
        }
    }
    part
}

/// The distinct parts, ascending.
fn distinct(part: &[usize]) -> Vec<usize> {
    let mut p = part.to_vec();
    p.sort_unstable();
    p.dedup();
    p
}

/// H on slot k: Ĝ_k + (i/2)Γ_k.
fn hamiltonian(node: &Node, k: usize) -> Vec<C64> {
    let g = node.generator(k);
    let gamma = node.decay(k);
    g.iter().zip(&gamma.data).map(|(x, y)| *x + C64::new(0.0, 0.5) * *y).collect()
}

/// d, the rest slot's real diagonal (rad/µs).
fn rest_diagonal(h0: &[C64], n: usize) -> Vec<f64> {
    (0..n).map(|a| h0[a * n + a].re).collect()
}

/// A slot's elements between parts as a matrix (zero within parts) and how many are nonzero.
pub(crate) fn between(h: &[C64], n: usize, part: &[usize]) -> (Mat, usize) {
    let mut v = zeros(n);
    let mut nonzero = 0;
    for a in 0..n {
        for b in 0..n {
            if part[a] != part[b] && h[a * n + b] != C64::ZERO {
                v[(a, b)] = h[a * n + b];
                nonzero += 1;
            }
        }
    }
    (v, nonzero)
}

/// The n × n zero matrix.
fn zeros(n: usize) -> Mat {
    Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] }
}

/// The slot whose beat equals `omega` to the rounding of the values' evaluation (beats are exact integer vectors,
/// their values one evaluation each: equal beats agree to γ₄ of their moduli).
fn slot_of(beats: &[f64], omega: f64) -> Option<usize> {
    beats.iter().position(|&b| (b - omega).abs() <= rounding(4) * (b.abs() + omega.abs()))
}

/// The split's pre-laid targets (spec `12_structure_fold.md` §6.2), laid at model build by integer beats (`lay_split`);
/// owned by `Split`, not by the node layout. Every index is the new path's: slots into the node layout's beats, value
/// cells slot·n² + row·n + column, jump elements into the node's flat jumps.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitLayout {
    /// Per folded beat k: its slot and P_k, the between-parts cells (row, column) on it, in S's order (S_k's entries lie
    /// one after another, the folded beats in turn).
    pub folded: Vec<(u32, Vec<(u16, u16)>)>,
    /// Per product (k, k′) of folded beats (indices into `folded`): the slot κ(k, k′) of Ω_k + Ω_k′.
    pub products: Vec<(u32, u32, u32)>,
    /// Per dressing (component slot m, folded beat k into `folded`): the slot of Ω_m + Ω_k.
    pub dressings: Vec<(u32, u32, u32)>,
    /// The products' terms, ½(S_k V_k′ − V_k′ S_k) element by element: (target value cell, S entry, V value cell, ±½).
    pub product_terms: Vec<(u32, u32, u32, f64)>,
    /// The dressings' terms, L′ = L − L·S element by element: (target jump element, source jump element, S entry).
    pub dressing_terms: Vec<(u32, u32, u32)>,
    /// Every between-parts generator value cell on every slot, zeroed (values and gradients) after the products.
    pub between: Vec<u32>,
    /// Per state of P its part (numbered over every exact block's parts).
    pub parts: Vec<u32>,
}

mod flat;
pub use flat::{lay_split, second_order_flat, split_into_flat};

#[cfg(test)]
mod tests;
