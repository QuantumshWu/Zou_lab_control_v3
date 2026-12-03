//! τ_mem at one node: the split's second-order prior (spec `12_structure_fold.md` §6.4, `16_refold_paths.md` §4.3 and
//! §6). The construction is the exact fold's at the node: the node's Ĝ(t) block decomposition with each block's ground
//! refinement, the Liouville sector, the slow set by the cut, the fold of the slow invariant subspace, the node check
//! (`riccati::separated`) and `riccati::memory` on eig(Λ).

use motion_core::{larger, smaller};
use crate::blocks::{decompose, refine_ground};
use crate::node::Node;
use crate::riccati::{self, generator_at, Sector};
use motion_atom::GROUND;

/// τ_mem (µs) at a node at hand: the slowest decay of the slow generator Λ, its trace mode taken out
/// (`riccati::memory`). Precondition: the node's states ground first; `blocks` the structure's blocks of the node's
/// states. Guarantee: infinite where the decomposition, the sector or the fold cannot be made, or the node does not
/// separate. Work: not returned (the model's build counts the node).
pub fn memory_at(node: &Node, blocks: &[Vec<usize>]) -> f64 {
    let g0 = generator_at(node, node.t).0;
    let Ok((mut eig, _)) = decompose(&g0, blocks) else { return f64::INFINITY };
    let ground: Vec<usize> = blocks.iter().map(|b| b.iter().filter(|&&i| i < GROUND).count()).collect();
    if refine_ground(&mut eig, &g0, &ground).is_err() {
        return f64::INFINITY;
    }
    let Ok((sector, _)) = Sector::of(node, &eig, node.t) else { return f64::INFINITY };
    let Some(k) = cut(&sector) else { return f64::INFINITY };
    let Ok((fold, _)) = riccati::fold_slow(&sector, &slow_set(&sector, k)) else { return f64::INFINITY };
    match riccati::separated(&fold, &[]) {
        (true, Some(e), _) => riccati::memory(&e.values),
        _ => f64::INFINITY,
    }
}

/// The sector's ground-like places sorted by |μ| ascending, with their |μ|.
fn ground_order(sector: &Sector) -> (Vec<usize>, Vec<f64>) {
    let abs: Vec<f64> = sector.mu.iter().map(|m| m.abs()).collect();
    let mut order: Vec<usize> = (0..abs.len()).filter(|&i| sector.ground_like[i]).collect();
    order.sort_by(|&a, &b| abs[a].total_cmp(&abs[b]).then(a.cmp(&b)));
    let moduli = order.iter().map(|&i| abs[i]).collect();
    (order, moduli)
}

/// The cut (spec `16_refold_paths.md` §4.3): the number of ground-like pairs in the slow set. Every cut holds the
/// ground-like populations (the floor: their largest |μ|); among the cuts at or above the floor, the one of largest
/// ratio of the next ground-like pair's |μ| -- past the last, the optical gap (the least |μ| of the places not
/// ground-like) -- over the slow set's largest |μ|; among equal ratios the smallest; a largest |μ| exactly zero an
/// infinite ratio. None where the sector has no ground-like place.
fn cut(sector: &Sector) -> Option<usize> {
    let (order, moduli) = ground_order(sector);
    let pairs = sector.pairs();
    let mu = &sector.mu;
    let floor = order.iter().filter(|&&i| pairs[i].0 == pairs[i].1).map(|&i| mu[i].abs()).fold(0.0, larger);
    let gap = (0..mu.len()).filter(|&i| !sector.ground_like[i]).map(|i| mu[i].abs()).fold(f64::INFINITY, smaller);
    let n = moduli.len();
    let mut best: Option<usize> = None;
    let mut best_ratio = f64::NEG_INFINITY;
    for k in 1..=n {
        let largest = moduli[k - 1];
        if largest < floor {
            continue;
        }
        let next = if k < n { moduli[k] } else { gap };
        let ratio = if largest > 0.0 { next / largest } else { f64::INFINITY };
        if ratio > best_ratio {
            best_ratio = ratio;
            best = Some(k);
        }
    }
    best
}

/// The first k ground-like places by |μ| ascending, ascending by place.
fn slow_set(sector: &Sector, k: usize) -> Vec<usize> {
    let (order, _) = ground_order(sector);
    let mut p: Vec<usize> = order[..k.min(order.len())].to_vec();
    p.sort_unstable();
    p
}
