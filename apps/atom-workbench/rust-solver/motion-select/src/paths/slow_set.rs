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
    let why = std::env::var("ZLC_RP_WHY").is_ok();
    if s.e_fibre > share() {
        if why { eprintln!("WHY walk {} e_fibre {:.3e} > share {:.3e}", path.walk, s.e_fibre, share()); }
        return Some(None);
    }
    // The node check (§5): an unseparated node from the start on makes its window's cut unusable; before the first
    // window, the path's.
    let failed: Vec<f64> = s.checked.iter().filter(|(&i, &ok)| !ok && i >= s.start).map(|(&i, _)| path.nodes[i].0).collect();
    if let Some(&t) = failed.first() {
        if t < paths.windows.first().map_or(f64::INFINITY, |w| w.0) {
            return Some(None);
        }
    }
    for (wi, &win) in paths.windows.iter().enumerate() {
        if failed.iter().any(|&t| inside(t, win)) {
            if why { eprintln!("WHY walk {} window {wi} node check failed at {:?}", path.walk, failed.iter().filter(|&&t| inside(t, win)).take(3).collect::<Vec<_>>()); }
            return Some(Some(wi));
        }
        let rows: Option<Vec<Vec<f64>>> = [N, A, V].iter().map(|&v| window_rows(&s.reads[v], win)).collect();
        if let Some(z) = rows {
            let a1 = row_gap(&z[1], &z[0]);
            let e_ad = row_gap(&z[2], &z[1]);
            let round = window_round(&[&s.reads[N], &s.reads[A], &s.reads[V]], win);
            let floor = round * z[2].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            if a1 > floor || e_ad > floor {
                let q = if a1 > 0.0 { e_ad / a1 } else { f64::INFINITY };
                // LIMIT-Y2 (ZLC_YUSABLE): the booked absolute error against the share, the account's own rule -- the
                // geometric tail e_ad·max(1, q̂/(1 − q̂)) where the series is seen converging (q̂ < 1), else the whole
                // correction a₁ + e_ad (as the order check books |A_h − A_2h| whole where not asymptotic) -- not the
                // ratio of two terms that can both stand at their rounding.
                let fails = if crate::study::yusable() {
                    let booked = if q < 1.0 { e_ad * (q / (1.0 - q)).max(1.0) } else { a1 + e_ad };
                    booked > share()
                } else {
                    q >= 1.0 || e_ad * (q / (1.0 - q)).max(1.0) > share()
                };
                if fails {
                    if why { eprintln!("WHY walk {} window {wi} {:?}: a1 {a1:.3e} e_ad {e_ad:.3e} q {q:.3e} floor {floor:.3e} share {:.3e}", path.walk, win, share()); }
                    return Some(Some(wi));
                }
            }
        }
        let t_of = |c: &Check| path.nodes[c.node].0;
        if s.checks.iter().any(|c| inside(t_of(c), win) && !(c.ratio < 1.0)) {
            if why { eprintln!("WHY walk {} window {wi} map ratio {:?}", path.walk, s.checks.iter().filter(|c| inside(t_of(c), win) && !(c.ratio < 1.0)).take(3).map(|c| (t_of(c), c.ratio)).collect::<Vec<_>>()); }
            return Some(Some(wi));
        }
    }
    None
}

/// What left the densities (`left`): the node spacing, or the slow set at a window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Left {
    H,
    P(usize),
}

/// Where the rows of a variant on the h lattice (`stride` 1: V, A, N, V_F) left the densities on the path -- a window
/// row outside [0, 1] by more than the share and the window's lattice rounding -- and what left them (spec 16 §11, the coordinator's ruling of 2026-11-25, round
/// 15): h where the excursion is within the window's h side, the model's own V against V₂ by V₄'s order check (e_nodes'
/// quantity: |ΔV|/3 asymptotic, |ΔV| otherwise; nought where V₂ reads nothing there), the caller halving h; else the
/// slow set at that window, P grown from its entry (§9.10). The first window that left; none where every row is a
/// density. Work: none counted.
pub(crate) fn left(paths: &Paths, s: &Scanned) -> Option<Left> {
    for (wi, &win) in paths.windows.iter().enumerate() {
        let round = window_round(&[&s.reads[N], &s.reads[A], &s.reads[V]], win);
        // V₂'s and V₄'s rows stand on 2h and 4h to read the h side: their own excursion is that lattice's
        // discretization, which no larger P lowers.
        let out = (0..VARIANTS).filter(|&v| stride(v) == 1).filter_map(|v| window_rows(&s.reads[v], win)).flatten().map(|x| (-x).max(x - 1.0)).fold(0.0, f64::max);
        if !(out > share() + round) {
            continue;
        }
        let h_side = match (window_rows(&s.reads[V], win), window_rows(&s.reads[V2], win), window_rows(&s.reads[V4], win)) {
            (Some(a), Some(b), Some(c)) => a.iter().zip(&b).zip(&c).map(|((x, y), z)| match order_check(*x, *y, *z) {
                Order::Asymptotic => richardson(x - y, 2.0, 2.0).abs(),
                Order::NotAsymptotic => (x - y).abs(),
            }).fold(0.0, f64::max),
            (Some(a), Some(b), None) => row_gap(&a, &b),
            _ => 0.0,
        };
        if std::env::var("ZLC_RP_WHY").is_ok() { eprintln!("WHY left window {wi} {:?}: rows out by {out:.3e} (share {:.3e}, round {round:.3e}), h side {h_side:.3e}", win, share()); }
        return Some(if out <= h_side { Left::H } else { Left::P(wi) });
    }
    None
}

use super::scan::{Check, Scanned};
use super::site::{stride, A, N, V, V2, V4, VARIANTS};
use motion_stats::{order_check, richardson, Order};
use super::{inside, row_gap, share, window_round, window_rows, Path, Paths};

#[cfg(test)]
mod tests;
