//! The slow set P (spec `16_refold_paths.md` §4; owner of "慢集 P" and of the judgement "割可不可用、加大 P",
//! `20_ownership.md` §1–§2).
//!
//! 1. P holds the zero mode and every mode not fast against the path's change.
//! 2. P is fixed along a path.
//! 3. **The cut**: per block the n_g dressed states of largest ground weight are ground-like; the ground-like pairs
//!    sorted by |μ| ascending; the floor all ground-like populations; among the cuts at or above the floor, an inner
//!    cut's ratio "the next ground-like pair's |μ| ÷ P's largest |μ|", the cut taking every ground-like pair "the
//!    optical gap ÷ P's largest |μ|"; the cut of largest ratio. It parts the ground-like pairs of one frequency
//!    cluster from the coherences across clusters; where those are near resonance (GMD1C) there is no gap and all go
//!    into P.
//! 4. A path's P: the cut every 4 nodes, the majority.
//! 5. Whether the cut is usable by three measured accounts: the per-node check (`riccati::separated`), e_fold's q̂,
//!    e_ad's q̂ < 1 within its share. Not usable: P grows along the ground-like pairs' order, else this stretch takes the
//!    whole sector. e_fibre beyond its share likewise. 【REVIEW_LOG 160–180, 877–883】

use motion_core::C64;

/// A slow set: the pairs of the sector in P (spec §4).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct SlowSet {
    /// Indices into the sector's pairs, the zero mode first.
    pub pairs: Vec<usize>,
    /// Whether this stretch fell back to the whole sector.
    pub whole: bool,
}

/// What the three accounts say of a cut (spec §4.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Usable {
    Use,
    /// Grow P by the next ground-like pair.
    Grow,
    /// The whole sector for this stretch.
    Whole,
}

/// The cut at one node from the ground-like pairs' μ (sorted ascending by |μ|), the floor's index and the optical gap
/// (spec §4.3). Owner: "慢集 P". Guarantee: the cut of largest ratio at or above the floor. Work: 3 per pair.
pub(crate) fn cut(ground_like: &[C64], floor: usize, optical_gap: f64) -> usize {
    todo!()
}

/// A path's P: the cut every 4 nodes, the majority (spec §4.4). Work: none counted.
pub(crate) fn majority(cuts: &[usize]) -> usize {
    todo!()
}

/// Whether a cut is usable (spec §4.5; judgement "割可不可用、加大 P"). Inputs: the per-node checks, e_fold's and
/// e_ad's q̂ and e_ad and e_fibre against their shares. Work: 4.
pub(crate) fn usable(separated: bool, q_fold: f64, q_ad: f64, e_ad_within: bool, e_fibre_within: bool, can_grow: bool) -> Usable {
    todo!()
}
