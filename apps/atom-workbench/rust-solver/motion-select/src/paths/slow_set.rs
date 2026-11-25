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

/// What the three accounts say of a cut (spec §4.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Usable {
    Use,
    /// Grow P by the next ground-like pair.
    Grow,
    /// The whole sector for this stretch.
    Whole,
}

/// The cut at one node (spec §4.3). Owner: "慢集 P". Inputs: `moduli` the ground-like pairs' |μ| sorted ascending
/// (1/µs; the zero mode first), `floor` the number of ground-like populations (the least cut), `optical_gap` the
/// least |μ| of the pairs that are not ground-like (1/µs). Returns the number of ground-like pairs in P, in
/// `floor..=moduli.len()`. Guarantee: the cut of largest ratio at or above the floor; among equal ratios the
/// smallest cut; P's largest |μ| exactly zero gives an infinite ratio. Work: 3 per pair.
pub(crate) fn cut(moduli: &[f64], floor: usize, optical_gap: f64) -> usize {
    let n = moduli.len();
    if n == 0 {
        return 0;
    }
    let floor = floor.clamp(1, n);
    let mut best = n;
    let mut best_ratio = f64::NEG_INFINITY;
    for k in floor..=n {
        let largest = moduli[k - 1];
        let next = if k < n { moduli[k] } else { optical_gap };
        let ratio = if largest > 0.0 { next / largest } else { f64::INFINITY };
        if ratio > best_ratio {
            best_ratio = ratio;
            best = k;
        }
    }
    best
}

/// A path's P: the cut read every 4 nodes, the majority (spec §4.4). Guarantee: the most frequent cut; a tie goes to
/// the larger cut (the larger P keeps more of the slow modes, the safe side of rule 1). Precondition: `cuts` not
/// empty. Work: none counted.
pub(crate) fn majority(cuts: &[usize]) -> usize {
    let mut sorted = cuts.to_vec();
    sorted.sort_unstable();
    let (mut best, mut best_count) = (sorted[0], 0usize);
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j < sorted.len() && sorted[j] == sorted[i] {
            j += 1;
        }
        if j - i >= best_count {
            best = sorted[i];
            best_count = j - i;
        }
        i = j;
    }
    best
}

/// Whether a cut is usable (spec §4.5; judgement "割可不可用、加大 P"). Inputs: the per-node check (every node of the
/// stretch separated), e_fold's and e_ad's q̂, whether e_ad and e_fibre are within their shares, whether P can still
/// grow along the ground-like pairs' order. Guarantee: `Use` exactly when the node check holds, both q̂ < 1 and both
/// accounts are within their shares; otherwise `Grow` while P can grow, else `Whole`. Work: 4.
pub(crate) fn usable(separated: bool, q_fold: f64, q_ad: f64, e_ad_within: bool, e_fibre_within: bool, can_grow: bool) -> Usable {
    if separated && q_fold < 1.0 && q_ad < 1.0 && e_ad_within && e_fibre_within {
        Usable::Use
    } else if can_grow {
        Usable::Grow
    } else {
        Usable::Whole
    }
}

#[cfg(test)]
mod tests;
