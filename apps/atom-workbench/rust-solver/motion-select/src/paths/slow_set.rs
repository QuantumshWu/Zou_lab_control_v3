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
//! 4. A path's P: the cut every `CUT_EVERY` nodes, the majority; P grown by the same rule above it (`cut_above`).
//! 5. Whether the cut is usable by three measured accounts: the per-node check (an unseparated node takes the whole
//!    sector itself, `riccati::separated`), e_fold's last ratio, e_ad's q̂ < 1 with its booked value within its share
//!    (§7.4–§7.5), window by window. Not usable: from that window's entry P grows along the ground-like pairs' order,
//!    else the whole sector (§9.10). e_fibre beyond its share likewise. 【REVIEW_LOG 160–180, 877–883】

/// The cut at one node (spec §4.3), above a slow set of `above` pairs (§9.10 `cut_above`; 0 for P0's cut). Owner:
/// "慢集 P". Inputs: `moduli` the ground-like pairs' |μ| sorted ascending (1/µs; the zero mode first), `floor` the
/// largest |μ| of the ground-like populations (1/µs: every cut holds them all, P's largest |μ| no less than it),
/// `optical_gap` the least |μ| of the pairs that are not ground-like (1/µs). Returns the number of ground-like pairs
/// in P: of the cuts at or above the floor holding more than `above` pairs, the one of largest ratio (Q's least |μ|,
/// the next pair's or past the last the optical gap, over P's largest); among equal ratios the smallest; P's largest
/// |μ| exactly zero an infinite ratio. None where no such cut is (`above` holds every pair). Work: 3 per pair.
pub(crate) fn cut(moduli: &[f64], floor: f64, optical_gap: f64, above: usize) -> Option<usize> {
    let n = moduli.len();
    let mut best: Option<usize> = None;
    let mut best_ratio = f64::NEG_INFINITY;
    for k in (above + 1).max(1)..=n {
        let largest = moduli[k - 1];
        if largest < floor {
            continue;
        }
        let next = if k < n { moduli[k] } else { optical_gap };
        let ratio = if largest > 0.0 { next / largest } else { f64::INFINITY };
        if ratio > best_ratio {
            best_ratio = ratio;
            best = Some(k);
        }
    }
    best
}

/// A path's P: the cut read every `CUT_EVERY` nodes, the majority (spec §4.4). Guarantee: the most frequent cut; a tie goes to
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

/// Whether the path's cut is usable (spec §4.5, §7.4, §7.5). Owner of the judgements "割可不可用、加大 P" and
/// "从哪个入口重扫" (`20_ownership.md`). Returns the earliest window whose node check (§5), e_ad's q̂ (≥ 1), e_ad's
/// booked value e_ad·max(1, q̂/(1 − q̂)) (past the share) or a map's last ratio (1 or more) fails; `Some(None)` for
/// the whole path again (e_fibre past the share, or a node check failing before the first window); none where
/// usable. Work: none counted.
pub(crate) fn usable(paths: &Paths, path: &Path, s: &Scanned) -> Option<Option<usize>> {
    if s.e_fibre > share() {
        return Some(None);
    }
    // The node check (§5): an unseparated node from the start on makes its window's cut unusable; before the first
    // window, the path's.
    let failed: Vec<f64> = s.checked.iter().filter(|(&i, &ok)| !ok && i >= s.start).map(|(&i, _)| path.nodes[i].0).collect();
    if let Some(&t) = failed.first() {
        if t - path.start < paths.windows.first().map_or(f64::INFINITY, |w| w.0) {
            return Some(None);
        }
    }
    for (wi, &win) in paths.windows.iter().enumerate() {
        if failed.iter().any(|&t| inside(t, path.start, win)) {
            return Some(Some(wi));
        }
        let rows: Option<Vec<Vec<f64>>> = [N, A, V].iter().map(|&v| window_rows(&s.reads[v], path.start, win)).collect();
        if let Some(z) = rows {
            let a1 = row_gap(&z[1], &z[0]);
            let e_ad = row_gap(&z[2], &z[1]);
            let round = window_round(&[&s.reads[N], &s.reads[A], &s.reads[V]], path.start, win);
            let floor = round * z[2].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            if a1 > floor || e_ad > floor {
                let q = if a1 > 0.0 { e_ad / a1 } else { f64::INFINITY };
                if q >= 1.0 || e_ad * (q / (1.0 - q)).max(1.0) > share() {
                    return Some(Some(wi));
                }
            }
        }
        let t_of = |c: &Check| path.nodes[c.node].0;
        if s.checks.iter().any(|c| inside(t_of(c), path.start, win) && !(c.ratio < 1.0)) {
            return Some(Some(wi));
        }
    }
    None
}

/// What the discretization's two accounts ask of a path (spec 16 §9.5, §11, the coordinator's rulings of 2026-11-25:
/// each account is reduced by its own parameter, both before the structure's accounts are judged).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Coarse {
    /// e_steps (V against V_F, second order in the sub-steps by `richardson`) past the share in some window: the
    /// sub-steps doubled, h kept.
    pub steps: bool,
    /// e_nodes (V, V₂, V₄ by `order_check`, |ΔA|/3 where asymptotic, |ΔA| otherwise) past the share in some window, or
    /// a variant's rows no longer a density's (a row outside [0, 1] by more than the share and the window's lattice
    /// rounding): h halved.
    pub nodes: bool,
}

/// The discretization's accounts of this model's own rows on a path (`Coarse`). Work: none counted.
pub(crate) fn coarse(paths: &Paths, path: &Path, s: &Scanned) -> Coarse {
    let mut out = Coarse::default();
    for &win in &paths.windows {
        let round = window_round(&[&s.reads[N], &s.reads[A], &s.reads[V]], path.start, win);
        for v in 0..VARIANTS {
            if let Some(z) = window_rows(&s.reads[v], path.start, win) {
                if z.iter().any(|&x| x < -(share() + round) || x > 1.0 + share() + round) {
                    out.nodes = true;
                }
            }
        }
        let Some(v1) = window_rows(&s.reads[V], path.start, win) else { continue };
        let floor = round * v1.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        if let Some(f) = window_rows(&s.reads[VF], path.start, win) {
            let e_steps = v1.iter().zip(&f).map(|(a, b)| richardson(a - b, 2.0, 2.0).abs()).fold(0.0, f64::max);
            out.steps |= e_steps > share() + floor;
        }
        if let Some(v2) = window_rows(&s.reads[V2], path.start, win) {
            let e_nodes = match window_rows(&s.reads[V4], path.start, win) {
                Some(v4) => v1.iter().zip(&v2).zip(&v4).map(|((a, b), c)| match order_check(*a, *b, *c) {
                    Order::Asymptotic => richardson(a - b, 2.0, 2.0).abs(),
                    Order::NotAsymptotic => (a - b).abs(),
                }).fold(0.0, f64::max),
                None => row_gap(&v1, &v2),
            };
            out.nodes |= e_nodes > share() + floor;
        }
    }
    out
}

use super::scan::{Check, Scanned};
use super::site::{A, N, V, V2, V4, VARIANTS, VF};
use super::{inside, row_gap, share, window_round, window_rows, Path, Paths};
use motion_stats::{order_check, richardson, Order};

#[cfg(test)]
mod tests;
