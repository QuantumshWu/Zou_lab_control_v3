//! The purchase on the fold's plan (spec `13_node.md` §2.3–§2.4: C1–C12, `bounded_least`, `lay`, the budget with the
//! W lower bound, `measured`, `target_of`, `terms_for`, the reread share). Crate-internal until the switch-over (the
//! model's `buy` then calls `buy`).

use super::fit::{bounded, fill, ranks, Bounded, Residuals, Run, Samples};
use super::read::{node_into, tails_at, Made, NodeInputs, SegmentTable, TablePiece, TableScratch, Tables, TermsRule, KINDS};
use crate::fold::{FoldPlan, FoldPoint as Point};
use crate::node::flat::{Making, Node, NodeLayout};
use motion_core::units::rounding;
use motion_core::{Vec3, Work};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

/// What the purchase reads beside the fold's plan (crate-internal).
pub(crate) struct Purchase<'a> {
    pub fold: &'a FoldPlan,
    pub residuals: &'a Residuals,
    pub layout: &'a Arc<NodeLayout>,
    /// The four points' momenta (`Walked::points`), the low end (`Walked::least_s`), κ_esc and the beams' directions.
    pub points: [Vec3; 4],
    pub low: f64,
    pub kappa_escape: f64,
    pub directions: Vec<Vec3>,
    /// The point's coefficients at (r, κ) (the fold's N1).
    pub point: &'a dyn Fn(Vec3, Vec3) -> Point,
    /// A node's extra inputs at a point: the tweezer truncation, the members' spread.
    pub inputs: &'a dyn Fn(&Point) -> ([f64; 2], f64),
    /// The account's factor with the tables' whole deviation [populations, temperature] added (the drop's `factor`).
    pub factor: &'a dyn Fn([f64; 2]) -> f64,
    /// The model's spectral tables: the samples' decomposition by clusters (`Samples`).
    pub spectra: Option<&'a crate::fold::SpectralTables>,
}

/// No tables: the top piece is not held or no pair has a finite W.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NoTables;

/// The tables of a set of laid pieces at O terms (C4, C8, C12): the pieces filled, the segments assembled. Work: the
/// fills'.
fn assemble(fold: &FoldPlan, cache: &mut Samples, pieces: &[Bounded], orders: usize, low: f64) -> Result<(Tables, Work), String> {
    let mut work = Work(0.0);
    let mut segs: Vec<SegmentTable> = fold
        .segments
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let (rank_w, rank_z) = ranks(fold, k);
            SegmentTable { rank_w, rank_z, padded: s.padded as usize, offset: vec![0], coef: Vec::new() }
        })
        .collect();
    let mut out = Vec::with_capacity(pieces.len());
    for p in pieces {
        let void = !p.moved[0].is_finite();
        if !void {
            let (coef, w) = fill(fold, cache, p, orders)?;
            work += w;
            for (seg, c) in segs.iter_mut().zip(coef) {
                seg.coef.extend_from_slice(&c);
            }
        }
        for seg in segs.iter_mut() {
            seg.offset.push(seg.coef.len());
        }
        out.push(TablePiece { range: p.range, void, m: p.m, samples: p.samples.clone(), sample_norms: p.sample_norms.clone(), drift: p.drift.clone(), moved: p.moved, worst: p.worst, bounds: p.bounds.clone() });
    }
    let tables = Tables { held: orders, low, pieces: out, segments: segs, dropped: fold.dropped, share: [0.0; 2], pair: [0; 2], refused: AtomicU64::new(0), beyond: AtomicU64::new(0), lean_j: [0; 2] };
    Ok((tables, work))
}

/// The points of every piece: the prototype's five Chebyshev points of the first kind (impl-n selected.rs l.338
/// `TABLE_DEGREE = 4`); a piece not within its target is halved (`lay`), not given more points.
const POINTS: usize = 5;

/// A piece's bounds at its `POINTS` (spec §2.4 `bounded`; the prototype's `bounded(a, b, orders)`).
fn bounded_piece(run: &Run, cache: &mut Samples, a: f64, b: f64, orders: usize) -> Result<(Bounded, Work), String> {
    bounded(run, cache, a, b, orders, POINTS)
}

/// `lay` (spec §2.4): pieces kept within the target with their resolvent bounded or where they cannot be halved; else
/// halved where halving helps; with `top` the left halves set aside.
fn lay(run: &Run, cache: &mut Samples, mut todo: Vec<Bounded>, target: [f64; 2], top: bool, orders: usize) -> Result<(Vec<Bounded>, Vec<Bounded>, Work), String> {
    let (mut pieces, mut left_off, mut work) = (Vec::new(), Vec::new(), Work(0.0));
    while let Some(p) = todo.pop() {
        let [a, b] = p.range;
        let c = 0.5 * (a + b);
        let held = p.moved[0].is_finite();
        if (p.worst[0] <= target[0] && p.worst[1] <= target[1] && held) || !(c > a && c < b) {
            pieces.push(p);
            continue;
        }
        let (l, w1) = bounded_piece(run, cache, a, c, orders)?;
        let (r, w2) = bounded_piece(run, cache, c, b, orders)?;
        work += w1 + w2;
        let resolvent_ok = held
            || (l.moved[0].is_finite() && r.moved[0].is_finite())
            || if p.ratio >= 1.0 { l.ratio.max(r.ratio) < p.ratio } else { l.measure.max(r.measure) <= 0.5 * p.measure };
        let falls = resolvent_ok && (0..2).all(|k| p.worst[k] <= target[k] || l.worst[k].max(r.worst[k]) <= 0.5 * p.worst[k]);
        if !falls {
            pieces.push(p);
        } else {
            todo.push(r);
            if top {
                left_off.push(l);
            } else {
                todo.push(l);
            }
        }
    }
    pieces.sort_by(|x, y| x.range[0].total_cmp(&y.range[0]));
    Ok((pieces, left_off, work))
}

/// A node at (r, κ) off `tables` (the purchase's reads).
fn node_at(pur: &Purchase, tables: &Tables, r: Vec3, kappa: Vec3, making: Making, rule: TermsRule, sc: &mut TableScratch) -> Option<(Made, Node, Point)> {
    let point = (pur.point)(r, kappa);
    let (truncation, spread) = (pur.inputs)(&point);
    let inputs = NodeInputs { truncation, member_spread: spread };
    let mut node = Node::template(pur.layout);
    node.start(r, kappa, 0.0, making);
    let made = node_into(pur.fold, tables, &point, making, rule, &inputs, None, sc, &mut node).ok()?;
    Some((made, node, point))
}

/// The axes and the beams' directions, either way, at |κ| = κ_esc (C5's terms kept, C1's ρ_reach).
fn reach_momenta(pur: &Purchase) -> Vec<Vec3> {
    let axes: Vec<Vec3> = (0..3).map(|a| std::array::from_fn(|i| if i == a { 1.0 } else { 0.0 })).collect();
    let mut out = Vec::new();
    for d in axes.iter().chain(&pur.directions) {
        for sign in [1.0, -1.0] {
            out.push(std::array::from_fn(|i| sign * pur.kappa_escape * d[i]));
        }
    }
    out
}

/// C1 (spec §3.6): ρ_reach = max over the reach's momenta at s = 1 of max|shift|·‖R‖, ‖R‖ the exact one at s = 1.
fn rho_reach(pur: &Purchase, cache: &mut Samples) -> Result<f64, String> {
    let sample = cache.at(1.0)?;
    let mut most = 0.0f64;
    for kappa in reach_momenta(pur) {
        let point = (pur.point)([0.0; 3], kappa);
        for (z, sum) in pur.fold.amplitudes.iter().enumerate() {
            let f = sum.family as usize;
            let fam = &pur.fold.families[f];
            let delta = (0..fam.atoms.len())
                .map(|i| (fam.shifts[i] - point.members.get(f).and_then(|v| v.get(fam.member[i] as usize)).copied().unwrap_or(0.0)).abs())
                .fold(0.0, f64::max);
            most = most.max(delta * sample.rn[z]);
        }
    }
    Ok(most)
}

/// `measured` (spec §2.4): the node's measure over its piece's [q, a, b] at the purchase's reading points.
fn measured(pur: &Purchase, tables: &Tables, j: usize) -> [f64; 3] {
    let along = |a: usize, x: f64| -> Vec3 { std::array::from_fn(|i| if i == a { x } else { 0.0 }) };
    let s_at = |r: Vec3| (pur.point)(r, [0.0; 3]).s;
    let mut at: Vec<(Vec3, Vec3)> = pur.points.iter().map(|&k| ([0.0; 3], k)).chain((0..3).map(|a| ([0.0; 3], along(a, pur.kappa_escape)))).collect();
    at.push(([0.0; 3], [0.0; 3]));
    for a in 0..3 {
        for sign in [1.0, -1.0] {
            let (mut near, mut far) = (0.0, rounding(1).sqrt());
            while s_at(along(a, sign * far)) > pur.low && far < f64::MAX / 4.0 {
                (near, far) = (far, 2.0 * far);
            }
            while far - near > rounding(4) * far {
                let mid = 0.5 * (near + far);
                if s_at(along(a, sign * mid)) > pur.low {
                    near = mid;
                } else {
                    far = mid;
                }
            }
            for d in [0.5 * near, near] {
                at.extend(pur.points.iter().map(|&k| (along(a, sign * d), k)));
            }
        }
    }
    let mut ratios = [1.0f64, 0.0, 1.0];
    let mut sc = TableScratch::default();
    for &(r, k) in &at {
        for making in [Making { lift: false, probes: crate::node::Probing::NONE }, Making { lift: true, probes: crate::node::Probing::NONE }] {
            let Some((made, _, _)) = node_at(pur, tables, r, k, making, TermsRule::Exactly(j), &mut sc) else { continue };
            let worst = tables.pieces[made.piece].worst;
            let i = made.interpolation;
            if worst[0] > 0.0 {
                ratios[0] = ratios[0].max(i[0] / worst[0]);
                ratios[1] = ratios[1].max(i[2] / worst[0]);
            }
            if worst[1] > 0.0 {
                ratios[2] = ratios[2].max(i[3] / worst[1]);
            }
        }
    }
    ratios
}

/// `target_of` (spec §2.4).
pub(crate) fn target_of(share: [f64; 2], [q, a, b]: [f64; 3]) -> [f64; 2] {
    let values = if a > 0.0 { (share[0] / q).min(share[1] / a) } else { share[0] / q };
    [values, (share[1] - a * values).max(0.0) / b]
}

/// `terms_for(κ, share)` (spec §2.4): at the centre with momentum κ, the first J (past the table's terms too) whose
/// tails are both within the share.
fn terms_for(pur: &Purchase, tables: &Tables, kappa: Vec3, share: [f64; 2]) -> Option<usize> {
    let mut sc = TableScratch::default();
    let (made, _, point) = node_at(pur, tables, [0.0; 3], kappa, Making::default(), TermsRule::Exactly(1), &mut sc)?;
    if !(share[0] > 0.0 && share[1] > 0.0) {
        return None;
    }
    let mut j = 1usize;
    loop {
        let x = tails_at(pur.fold, &point, &sc, j, &made.most, Making::default());
        if x[0] <= share[0] && x[1] <= share[1] {
            return Some(j);
        }
        if !(x[0].is_finite() && x[1].is_finite()) || (x[0] == 0.0 && x[1] == 0.0) {
            return None;
        }
        j += 1;
    }
}

/// The reach's target at O terms: [ρ^O/(1 − ρ), ρ^{O−1}/(1 − ρ)], zero where ρ ≥ 1.
fn reach_target(rho: f64, o: usize) -> [f64; 2] {
    if rho < 1.0 {
        [rho.powi(o as i32) / (1.0 - rho), rho.powi(o as i32 - 1) / (1.0 - rho)]
    } else {
        [0.0; 2]
    }
}

/// A piece [a, b]'s worst bounds at `orders` terms and its halves' (tests).
#[cfg(test)]
pub(crate) fn halved(pur: &Purchase, a: f64, b: f64, orders: usize) -> Result<[[f64; 2]; 3], String> {
    let (drift, _) = super::fit::block_drifts(pur.fold)?;
    let mut cache = Samples::new(pur.fold, pur.spectra);
    let rho = rho_reach(pur, &mut cache)?;
    let run = Run { plan: pur.fold, residuals: pur.residuals, drift, reach_rho: rho };
    let c = 0.5 * (a + b);
    let whole = bounded_piece(&run, &mut cache, a, b, orders)?.0.worst;
    let left = bounded_piece(&run, &mut cache, a, c, orders)?.0.worst;
    let right = bounded_piece(&run, &mut cache, c, b, orders)?.0.worst;
    Ok([whole, left, right])
}

/// C1–C12 (spec §2.4): the tables, or `NoTables`. Err where the fold fails. Work: all of it.
pub(crate) fn buy(pur: &Purchase) -> Result<(Result<Tables, NoTables>, Work), String> {
    let fold = pur.fold;
    let mut work = Work(0.0);
    let (drift, w) = super::fit::block_drifts(fold)?;
    work += w;
    let mut cache = Samples::new(fold, pur.spectra);
    // C1.
    let rho = rho_reach(pur, &mut cache)?;
    let run = Run { plan: fold, residuals: pur.residuals, drift, reach_rho: rho };
    // C3, C4: the top piece at O_top = 1.
    let mut o_top = 1usize;
    let (first, w) = bounded_piece(&run, &mut cache, pur.low, 1.0, o_top)?;
    work += w;
    let (top, left_off, w) = lay(&run, &mut cache, vec![first], reach_target(rho, o_top), true, o_top)?;
    work += w;
    let Some(top_piece) = top.iter().find(|p| p.range[1] == 1.0).cloned() else { return Ok((Err(NoTables), work)) };
    if !top_piece.moved[0].is_finite() {
        return Ok((Err(NoTables), work));
    }
    // C5: the budget, the terms filled on the top piece as the enumeration reaches them.
    let pts = pur.points;
    let mut tails: Vec<[[f64; 2]; 4]> = vec![[[0.0; 2]; 4]];
    let mut counted: Vec<[f64; 4]> = vec![[0.0; 4]];
    let mut floor = 0.0f64;
    let mut best: Option<(f64, [f64; 2], [usize; 2], usize)> = None;
    let factor0 = (pur.factor)([0.0; 2]);
    let mut j_max = 0usize;
    loop {
        j_max += 1;
        if j_max > o_top {
            o_top = j_max;
        }
        let (again, w) = bounded(&run, &mut cache, top_piece.range[0], top_piece.range[1], o_top, top_piece.m)?;
        work += w;
        let (t_top, w) = assemble(fold, &mut cache, std::slice::from_ref(&again), o_top, top_piece.range[0])?;
        work += w;
        let mut row_t = [[0.0; 2]; 4];
        let mut row_w = [0.0; 4];
        let mut sc = TableScratch::default();
        for (a, &k) in pts.iter().enumerate() {
            let Some((made, node, _)) = node_at(pur, &t_top, [0.0; 3], k, Making::default(), TermsRule::Exactly(j_max), &mut sc) else { return Ok((Err(NoTables), work)) };
            row_t[a] = made.tail;
            row_w[a] = node.work().0;
            floor = floor.max(made.shifted);
            work += node.work();
        }
        tails.push(row_t);
        counted.push(row_w);
        let min_at = |j: usize| counted[j].iter().copied().fold(f64::INFINITY, f64::min);
        let lower = factor0 * (min_at(j_max) + 3.0 * min_at(1)) / 4.0;
        if best.map_or(false, |b| lower >= b.0) {
            break;
        }
        let rounded = row_t.iter().all(|t| t[0] <= rounding(1) && t[1] <= rounding(1));
        for jr in 1..=j_max {
            for jf in 1..=j_max {
                if jr.max(jf) != j_max {
                    continue;
                }
                let share = [(0..4).map(|a| tails[jr][a][0]).fold(0.0, f64::max), (0..4).map(|a| tails[jf][a][1]).fold(0.0, f64::max)];
                let taken: Vec<usize> = (0..4).map(|a| (1..=j_max).find(|&j| tails[j][a][0] <= share[0] && tails[j][a][1] <= share[1]).unwrap_or(j_max)).collect();
                let mean = (0..4).map(|a| counted[taken[a]][a]).sum::<f64>() / 4.0;
                let whole = [2.0 * share[0] + floor + fold.dropped, 2.0 * share[1] + floor + fold.dropped];
                let w = mean * (pur.factor)(whole);
                if w.is_finite() && best.map_or(true, |b| w < b.0) {
                    best = Some((w, share, [jr, jf], taken.iter().copied().max().unwrap_or(1)));
                }
            }
        }
        if rounded {
            break;
        }
    }
    let Some((_, share, pair, j_pts)) = best else { return Ok((Err(NoTables), work)) };
    // The terms kept: the reach's fastest atom at the share.
    let (t_top, w) = assemble(fold, &mut cache, std::slice::from_ref(&top_piece), 1, top_piece.range[0])?;
    work += w;
    let mut kept = j_pts.max(pair[0]).max(pair[1]);
    for kappa in reach_momenta(pur) {
        if let Some(n) = terms_for(pur, &t_top, kappa, share) {
            kept = kept.max(n);
        }
    }
    // C6, C7: the measure on the top piece at the kept terms.
    let (top_again, w) = bounded(&run, &mut cache, top_piece.range[0], top_piece.range[1], kept, top_piece.m)?;
    work += w;
    let (t_top, w) = assemble(fold, &mut cache, std::slice::from_ref(&top_again), kept, top_piece.range[0])?;
    work += w;
    let mut ratios = measured(pur, &t_top, j_pts);
    // C8: every piece at O = kept to the target, filled; C9: laid again where a ratio grew.
    let mut todo = Vec::new();
    for p in left_off.into_iter().chain(top) {
        let (q, w) = bounded(&run, &mut cache, p.range[0], p.range[1], kept, p.m)?;
        work += w;
        todo.push(q);
    }
    let (mut pieces, _, w) = lay(&run, &mut cache, todo, target_of(share, ratios), false, kept)?;
    work += w;
    let (mut tables, w) = assemble(fold, &mut cache, &pieces, kept, pur.low)?;
    work += w;
    loop {
        let found = measured(pur, &tables, j_pts);
        if found.iter().zip(&ratios).all(|(f, r)| f <= r) {
            break;
        }
        ratios = std::array::from_fn(|k| ratios[k].max(found[k]));
        let target = target_of(share, ratios);
        let (first, w) = bounded_piece(&run, &mut cache, pur.low, 1.0, kept)?;
        work += w;
        let (top, left_off, w) = lay(&run, &mut cache, vec![first], reach_target(rho, kept), true, kept)?;
        work += w;
        let (p2, _, w) = lay(&run, &mut cache, left_off.into_iter().chain(top).collect(), target, false, kept)?;
        work += w;
        pieces = p2;
        let (t2, w) = assemble(fold, &mut cache, &pieces, kept, pur.low)?;
        work += w;
        tables = t2;
    }
    work += cache.work;
    // C11: the share read again on the tables bought.
    let mut reread = [0.0f64; 2];
    let mut sc = TableScratch::default();
    for &k in &pts {
        for side in 0..2 {
            if let Some((made, node, _)) = node_at(pur, &tables, [0.0; 3], k, Making::default(), TermsRule::Exactly(pair[side]), &mut sc) {
                reread[side] = reread[side].max(made.tail[side]);
                work += node.work();
            }
        }
    }
    let _ = KINDS;
    tables.share = reread;
    tables.pair = pair;
    // LIMIT_S part 2: the lean node's terms per kind, once, on the same points at the share (the most any asks)
    if crate::limit_a_counters::lean_piece_wanted() {
        let mut lj = [1usize; 2];
        crate::limit_a_counters::KIND_TERMS.with(|c| c.set(true));
        for &k in &pts {
            if let Some((made, node, _)) = node_at(pur, &tables, [0.0; 3], k, Making::default(), TermsRule::Share(reread), &mut sc) {
                lj = [lj[0].max(made.kind_terms[0]), lj[1].max(made.kind_terms[1])];
                work += node.work();
            }
        }
        crate::limit_a_counters::KIND_TERMS.with(|c| c.set(false));
        tables.lean_j = lj;
        for (a, &j) in crate::limit_a_counters::LEAN_J_READ.iter().zip(&lj) {
            a.store(j as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
    Ok((Ok(tables), work))
}

#[cfg(test)]
mod tests {
    use super::super::fit::testing::{exact, plan};
    use super::*;
    use crate::fold::{AtomKind, AtomTerm, Atoms};
    use crate::structure::Beat;
    use motion_core::units::{ORDER, POPULATION_TARGET, TEMPERATURE_TARGET};
    use motion_core::C64;

    fn toy() -> FoldPlan {
        let mut p = plan();
        let atom = |kind| AtomTerm { kind, key: vec![0], factor: 0, coefficient: 0, scale: C64::ONE, matrix: Vec::new(), fast: [0, 0] };
        p.atoms = Arc::new(Atoms { atoms: vec![atom(AtomKind::Coupling { beam: 0 }), atom(AtomKind::Adjoint { beam: 0 })], ..Atoms::empty() });
        p.families[1].atoms = vec![1];
        p
    }

    /// The purchase on the hand-made plan: tables over [low, 1], a pair chosen, the share read on them; a node at the
    /// share holds the exact value within its deviation.
    #[test]
    fn purchase_buys_and_reads() {
        let fold = toy();
        let residuals = Residuals { delta_g: vec![[1e-9, 0.0]], gradient: vec![0.0], delta_e: vec![[0.0, 0.0]] };
        let layout = Arc::new(NodeLayout { n: 1, beats: vec![Beat { coordinates: vec![0], value: 0.0 }], clears: (0..4).collect(), ..Default::default() });
        let x = C64::new(0.7, 0.2);
        // δ_m = −0.02·κ_z: the Doppler offset of the one member.
        let point = |r: Vec3, k: Vec3| Point {
            r,
            kappa: k,
            t: 0.0,
            s: (-(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) / 4.0).exp(),
            grad_s: [0.0; 3],
            factors: vec![(x, [C64::ZERO; 3])],
            coefficients: vec![1.0],
            members: vec![vec![-0.02 * k[2]], vec![0.0]],
            tweezer_delta: 0.0,
            tweezer_terms: 0,
        };
        let inputs = |_: &Point| ([0.0, 0.0], 0.0);
        let power = -(1.0 + 1.0 / (2.0 * ORDER as f64));
        let factor = |a: [f64; 2]| {
            let room = |e: f64, a: f64| if e * e > a * a { (e * e - a * a).powf(power) } else { f64::INFINITY };
            room(POPULATION_TARGET, a[0]).max(room(TEMPERATURE_TARGET, a[1]))
        };
        let pur = Purchase {
            fold: &fold,
            residuals: &residuals,
            layout: &layout,
            points: [[1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]],
            low: 0.4,
            kappa_escape: 5.0,
            directions: Vec::new(),
            point: &point,
            inputs: &inputs,
            factor: &factor,
            spectra: None,
        };
        let (tables, work) = buy(&pur).unwrap();
        let tables = tables.expect("tables bought");
        assert!(work.0 > 0.0);
        assert_eq!(tables.pieces[0].range[0], 0.4);
        assert_eq!(tables.pieces.last().unwrap().range[1], 1.0);
        assert!(tables.pair[0] >= 1 && tables.pair[1] >= 1 && tables.held >= tables.pair[0].max(tables.pair[1]));
        let mut sc = TableScratch::default();
        for (r, kz) in [([0.0, 0.0, 0.0], 1.0), ([0.8, 0.0, 0.0], -2.0), ([1.5, 0.0, 0.0], 3.0)] {
            let Some((made, node, pt)) = node_at(&pur, &tables, r, [0.0, 0.0, kz], Making::default(), TermsRule::Share(tables.share), &mut sc) else { panic!("read at {r:?}") };
            let shift: f64 = 0.02 * kz;
            let mut sum = C64::ZERO;
            for j in 0..60 {
                sum += exact(&fold, pt.s, j) * shift.powi(j as i32);
            }
            let truth = (x * x * sum).re;
            let err = (node.elements[0].re - truth).abs();
            assert!(err <= node.deviation()[0] * node.elements[0].abs() * (1.0 + 1e-12) + 1e-15, "r {r:?}: {err:e} vs {:?} (J {})", node.deviation(), made.terms);
        }
    }
}
