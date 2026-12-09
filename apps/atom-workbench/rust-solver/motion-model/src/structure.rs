//! The structure: every term's four tiers, the blocks, the beats, the candidate tones (spec `12_structure_fold.md`
//! §1–§4; owner of "四档、块、拍、候选音" and of the judgement "结构零", `20_ownership.md` §1–§2). Made once per
//! model, read-only afterwards. The drop tier's bound and choice are in `structure/drop.rs`.
//!
//! **The four tiers** (§1): zero (the computation cannot tell it from zero, §2); dropped (a whole beat pair ±Ω taken
//! out of the model -- its H_eff part with its share of the decay --, its effect on every reading strictly bounded and
//! booked, §3); folded (carried to second order by the fold, §5; for G, the 8-state model, its error is the rows'
//! model error A, read against the 32-state model, motion-solve `model_error.rs`); kept (the rest). Three things
//! follow from the tiers and are judged nowhere else:
//! - the beats a node carries: the rest beat and every beat neither zero nor dropped;
//! - the exact blocks: the connected components of P under the kept beats' nonzero elements (values and gradients
//!   along each lab axis, off the diagonal);
//! - the candidate tones: the kept beats other than the rest beat, with their opposites.
//!
//! **Zero, by construction** (§2): on the input side a coupling element's first-order amplitude
//! a = |M_ij|/|E_i − E_j − f + i(Γ_i + Γ_j)/2|, judged on the irreducible operators (the carriers' D_q, the emission
//! axes, the outside polarizability's 9 components) at the largest field (each beam at its focus, amplitude 1); a
//! jump's share of its state's decay amplitude likewise. On the output side, every cell a node gives (generator,
//! channel, lift and their gradients) is Σ (the fields' coefficient products) × (fixed matrices)
//! [d_{c′}† R^{J+1} d_c](s); a cell is a structural zero iff every coefficient matrix of every "beam pair × carrier
//! pair × order J" is zero in it, the terms under one item summed first; an element of a fixed matrix is zero when
//! |x| ≤ γ_K·S, S the cell's sum of the terms' moduli, K the terms. An element that cancels at some positions only is
//! not a structural zero. This is the one zero judgement (`zero`). 【REVIEW_LOG 2018; PLAN §0.1】
//!
//! **Beats and frames** (§4): frequencies exactly as integer vectors; the frame from the floquet frame, every state's
//! frame frequency vector. An element b ← a on component c has the fast index n = n_c − n_b + n_a (n_c = Σ_l c_l·n_l
//! by the bond's generators; n_a the state's own: n_φ the frame's, n_tw the tweezer photon number). Slow elements are
//! those whose fold coordinates are all zero.

mod drop;
mod drop_plan;
mod judge;
mod layout;
mod of_plan;

pub use drop::{factor, Account, DropBound, DropCandidate, TemperatureScale};
pub use drop_plan::sup_norms_plan;
pub(crate) use drop_plan::{exact, BoxBounds, CellBounds};
#[allow(unused_imports)]
pub(crate) use layout::{layout_of, layout_of_plan, LayoutSplit};

use crate::fold::{Draft, FoldPlan};
use std::sync::Arc;
use motion_core::units::rounding;
use motion_core::{Vec3, C64};

/// P as a model: the explicit states kept (every ground state and the explicit excited clusters' states), indices into
/// the model basis, ascending (the spec writes "某个 P").
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Retained {
    pub states: Vec<usize>,
}

/// A term's tier (spec §1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Zero,
    Dropped,
    Folded,
    Kept,
}

/// A beat: an exact integer frequency vector and its value (spec §4).
#[derive(Clone, Debug, PartialEq)]
pub struct Beat {
    /// Its lab vector (`fold::slots`): one component per frequency axis of the request, the beams of one frequency
    /// on one vector. Two beats are one exactly when these are equal.
    pub coordinates: Vec<i32>,
    /// Its rest-frame value (rad/µs); exactly 0 for the zero vector.
    pub value: f64,
    /// Its wave vector K (rad/µm): Σ_g v_g·k_g of the frame vector v that registered the slot (`fold::frame_wave`,
    /// the same sum as a state's K_s), so that in the step's Doppler frame its elements turn at K·v along the path.
    /// A slot's other vectors differ from v by beams of one frequency only: their K − K(v) is the same-frequency
    /// lattice, which the node takes at the step's middle like the rest slot's (the step error the pilot reads).
    pub wave: Vec3,
}

/// The frames: per model state its frame frequency vector (spec §4).
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// `states[s]`, one component per generator.
    pub states: Vec<Vec<i32>>,
}

/// One term of H as the tiers see it: an element b ← a on a beat.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    /// Row b and column a in the model basis.
    pub row: usize,
    pub column: usize,
    /// The beat it lies on (an index into `Structure::beats` or the dropped beats).
    pub beat: usize,
}

/// The structure of one model (spec §1).
#[derive(Clone, Debug)]
pub struct Structure {
    /// Every term with its tier.
    pub tiers: Vec<(Term, Tier)>,
    /// The exact blocks: P's connected components, each its states (indices into P).
    pub blocks: Vec<Vec<usize>>,
    /// The beats a node carries: the rest beat first, then every beat neither zero nor dropped.
    pub beats: Vec<Beat>,
    /// The candidate tones: the kept beats but the rest beat, with their opposites.
    pub tones: Vec<Beat>,
    /// The drop tier's choice and its bound.
    pub dropped_bound: DropBound,
    pub frame: Frame,
    /// The old path's fold draft with the output side's zeros masked (crate-internal; `Rs::of` reads it); None on
    /// the new path's structure (`of_plan`).
    pub(crate) draft: Option<Arc<Draft>>,
    /// The fold's plan the structure was judged on (B8/B12; spec §1 `plan`); None on the old path's structure.
    pub plan: Option<Arc<FoldPlan>>,
    /// ħ/m (µm²/µs), the scene's.
    pub(crate) hbar_over_mass: f64,
}

impl Structure {
    /// The old path's draft. Precondition: a structure of `Structure::of`.
    pub(crate) fn draft(&self) -> &Draft {
        self.draft.as_deref().expect("the old path's draft")
    }
}

/// The one structural-zero judgement on a fixed matrix's element (spec §2; judgement "结构零"): zero iff
/// |x| ≤ γ_K·S, S the cell's sum of its terms' moduli, K the terms. Precondition: S ≥ |x|. Guarantee: an element
/// that cancels at some positions only is never zero here (it is judged on the fixed matrices, independent of
/// position). Work: 4.
pub fn zero(x: C64, scale: f64, terms: usize) -> bool {
    // |x| by hypot: no overflow of the squares, and exact zero stays zero.
    x.re.hypot(x.im) <= rounding(terms) * scale
}

#[cfg(test)]
mod tests;
