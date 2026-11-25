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

use crate::node::Node;
use crate::structure::Structure;
use crate::tables::Reach;
use motion_core::Work;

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
    /// The second-order terms folded (indices into the candidates).
    pub folded: Vec<usize>,
    pub record: SplitRecord,
}

/// μ_eff, the one implementation (spec §6.3; owner "μ_eff"): min over the elements of (denominator − r_a − r_b).
/// Precondition: `radii` per state of P, within its part. Guarantee: the parts' spectra apart when > 0. Work: 3 per
/// element.
pub fn parts_gap(elements: &[GapElement], radii: &[f64]) -> f64 {
    todo!()
}

/// The reach certificate and κ_split (spec §6.1; owner "拆块的范围认证、κ_split"; judgement "拆不拆（整次运行）").
/// Precondition: an all-ground model; `reach` its `Plan::reach`. Guarantee: `split` only when every block holds
/// κ_split(box) ≥ κ_max(s_hi) on every box. Work: per box and element 6 + one `parts_gap`.
pub fn certify(structure: &Structure, reach: &Reach) -> (Split, Work) {
    todo!()
}

/// Which second-order terms to fold (spec §6.4; judgement "二阶项折不折"). Precondition: `structure_point` the node
/// at the structure point (trap centre, atom at rest); `memory` τ_mem there; `t` the run's length. Guarantee: the
/// prefix of least W by §3's rule; every term's estimate in the record. Work: per candidate one ‖V_k‖₂ and one
/// `parts_gap`.
pub fn second_order(split: &mut Split, structure_point: &Node, memory: f64, t: f64) -> Work {
    todo!()
}

/// The split applied to a node in place (spec §6.2; owner "拆块的二阶项与缀饰"). Precondition: `split.split`; the
/// node one of this model's. Guarantee: no element left between parts; the decay Lindblad within parts; the hazard
/// the parts' channels' jump rates summed. Work: per beat pair the ½[S, V] products, the dressing L(1 − S) and the
/// decay products, counted.
pub fn split_into(node: &mut Node, split: &Split) -> Work {
    todo!()
}
