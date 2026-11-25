//! The purchase and the node of the tables (spec `13_node.md` §2.3, §3–§4), as the prototype does them (impl-n
//! 578222eb and 702a76fa: `selected.rs` `Selected::table`, `budget`, `measured`, `target_of`; `fold_tabled.rs`
//! `Tables::node`, `deviation`, `terms_for`, `book`).
//!
//! **A node off the tables** (`read`): its piece (none below `low` or on a void piece: refused); its own bound of
//! ‖R(s)‖₂ (`at_s`: the least over the piece's samples of ‖R_i‖₂/(1 − |s − s_i|‖R_i‖₂‖S‖₂)), ρ = max|δ|·‖R‖₂ (ρ ≥ 1:
//! refused); the interpolants at s; the class scales; its terms -- exactly J, or the fewest J whose tails hold the share
//! (rates at J, friction at J − 1, both; at most the table's, beyond counted); the contraction; its deviation per side
//! the largest tail over the value classes (base·ρ^J, base·ρ^{J−1}; base = ‖R‖₂·s₂′/(1 − ρ)), plus the interpolation's
//! part, plus ΔG's base·ε_p and the spans' dropped share. The interpolation's part: the node's own bound over its
//! classes' largest elements (`Tabled::interpolated`; where `measure` asks for it) or what the piece books.
//!
//! **The purchase** (`buy_with`):
//! 1. the top piece alone, laid to the reach's tail at 4 terms and at 3 (`lay.rs`), filled;
//! 2. the budget on it (`budget`): at the four samples (r = 0, t = 0) per J = 1…4 the node's tails and counted work;
//!    per pair (J_r, J_f) its share [the largest rate tail at J_r, friction tail at J_f], the terms the node rule takes
//!    at each sample and their mean work, its whole deviation [2·share_r + ΔG + dropped, 2·share_f + ΔG + dropped],
//!    W = work·max_l (E_l² − A_l²)^{−(1+1/2p)}; the least W; the terms kept the most the reach's fastest atom needs at
//!    that share (`terms_for`: r = 0, the reach's momentum κ_esc along each lab axis and each beam, either way);
//! 3. the node's measure over the pieces' (`measure`): [q, a, b], the largest ratios of the node's own interpolation
//!    bound to its piece's worst (q on the values, a on the gradients through the values' bounds, b through the
//!    slopes'), q and b at least one, at the samples' momenta and the reach's along each axis at the centre, at rest,
//!    and along each axis either way where s is `low` and half way there with the samples' momenta;
//! 4. every piece laid to the target (`target_of`: the values' the least of share_r/q and share_f/a, the slopes' what
//!    the values leave of share_f over b) at the terms kept, filled, measured on all of them; where a ratio grew, laid
//!    again by the larger, until none grows;
//! 5. booked (`book`): each piece's [q·worst₀, a·worst₀ + b·worst₁];
//! 6. the shares read again on the tables bought: at the four samples the node's tails at exactly J_r* and J_f*.
//!
//! None (no tables) where no pair has a finite W or the fold gives no legs.

use super::lay::{self, bounded_least, lay, Bounded, Ctx, Unbounded};
use super::{base, most, s2, tail, weight, ClassInterpolation, ClassScale, ElementClass, Fixed, Piece, Plan, Reach, TableRecord, Tabled, Terms, CANDIDATE_TERMS};
use crate::node::{Deviation, Node};
use motion_core::units::rounding;
use motion_core::{Vec3, Work, C64};
use std::sync::atomic::{AtomicU64, Ordering};

/// The pieces as laid and filled, before they are a `Plan` (crate-internal).
struct Laid {
    pieces: Vec<Piece>,
    held: usize,
    low: f64,
    dropped: f64,
}

impl Laid {
    fn view(&self) -> View<'_> {
        View { pieces: &self.pieces, held: self.held, low: self.low, dropped: self.dropped }
    }
}

/// The pieces as a node reads them: a `Laid`'s or a `Plan`'s.
#[derive(Clone, Copy)]
struct View<'a> {
    pieces: &'a [Piece],
    held: usize,
    low: f64,
    dropped: f64,
}

impl<'a> View<'a> {
    fn piece_at(&self, s: f64) -> Option<&'a Piece> {
        if !(s >= self.low) || self.pieces.is_empty() {
            return None;
        }
        let i = self.pieces.partition_point(|p| p.s_hi < s);
        Some(&self.pieces[i.min(self.pieces.len() - 1)])
    }
}

/// How a node takes its terms.
#[derive(Clone, Copy)]
enum Rule {
    Exactly(usize),
    Share([f64; 2]),
}

/// A node made off the tables, with its parts (crate-internal).
struct Made {
    node: Node,
    work: Work,
    /// [rates at J, friction at J − 1].
    tail: [f64; 2],
    /// ΔG's part.
    shifted: f64,
    /// The node's own interpolation bound [values, through the values, through the slopes] relative to its classes'
    /// largest, where asked for.
    own: Option<[f64; 3]>,
    deviation: [f64; 2],
    beyond: bool,
}

/// ‖R(s)‖₂'s bound at the node's own s from its piece's samples (module documentation). Work: 6 per sample.
fn at_s(samples: &[f64], norms: &[f64], drift: f64, s: f64) -> f64 {
    samples
        .iter()
        .zip(norms)
        .map(|(&si, &r)| {
            let q = (s - si).abs() * r * drift;
            if q < 1.0 {
                r / (1.0 - q)
            } else {
                f64::INFINITY
            }
        })
        .fold(f64::INFINITY, f64::min)
}

/// The piece's interpolants and their slopes at s (the prototype's `chebyshev` basis then one sum per entry): the basis
/// T_k(u) and its slope T_k′(u)·2/(b − a) made once for the piece -- every interpolant of a piece has the piece's
/// points --, each entry's value and slope Σ_k c_k T_k, Σ_k c_k T_k′. Work: the basis 6 per point, then per entry and
/// part 2·m multiply-adds.
fn evaluate(fit: &super::PieceFit, held: usize, piece: &Piece, s: f64) -> (Fixed, Work) {
    let m = fit.samples.len();
    let (a, b) = (piece.s_lo, piece.s_hi);
    let u = if b > a { (2.0 * s - a - b) / (b - a) } else { 0.0 };
    let scale = if b > a { 2.0 / (b - a) } else { 0.0 };
    // T_k and U_{k−1} by their recurrences; T_k′ = k·U_{k−1}.
    let (mut t, mut dt) = (vec![0.0f64; m], vec![0.0f64; m]);
    let (mut t0, mut t1, mut u0, mut u1) = (1.0f64, u, 0.0f64, 1.0f64);
    for k in 0..m {
        t[k] = t0;
        dt[k] = k as f64 * u0 * scale;
        let (tn, un) = (2.0 * u * t1 - t0, 2.0 * u * u1 - u0);
        (t0, t1) = (t1, tn);
        (u0, u1) = (u1, un);
    }
    let dot = |c: &[f64], w: &[f64]| c.iter().zip(w).map(|(x, y)| x * y).sum::<f64>();
    let mut fixed = Fixed { terms: held, matrices: Vec::with_capacity(fit.interpolants.len()), slopes: Vec::with_capacity(fit.interpolants.len()) };
    let mut count = 0usize;
    for orders in &fit.interpolants {
        let (mut by_j, mut slopes_j) = (Vec::with_capacity(orders.len()), Vec::with_capacity(orders.len()));
        for elements in orders {
            let (mut values, mut slopes) = (Vec::with_capacity(elements.len()), Vec::with_capacity(elements.len()));
            for (re, im) in elements {
                values.push(C64::new(dot(&re.coefficients, &t), dot(&im.coefficients, &t)));
                slopes.push(C64::new(dot(&re.coefficients, &dt), dot(&im.coefficients, &dt)));
                count += 1;
            }
            by_j.push(values);
            slopes_j.push(slopes);
        }
        fixed.matrices.push(by_j);
        fixed.slopes.push(slopes_j);
    }
    (fixed, Work((6 * m) as f64 + (8 * m * count) as f64))
}

/// The largest tail base·ρⁿ over the value classes.
fn side_tail(scales: &[ClassScale], norm: f64, rho: f64, n: usize) -> f64 {
    scales.iter().filter(|c| c.class.is_rate()).map(|c| tail(norm, s2(c), rho, n)).fold(0.0, most)
}

/// The gradient class of a value class.
fn gradient_of(class: ElementClass) -> ElementClass {
    match class {
        ElementClass::Generator => ElementClass::GeneratorGradient,
        ElementClass::Jump => ElementClass::JumpGradient,
        _ => ElementClass::LiftGradient,
    }
}

/// The node's own interpolation bound relative to each class's largest (the prototype's `Interpolated::relative`,
/// `through_values`, `slopes`).
fn relative(scales: &[ClassScale], own: &[ClassInterpolation]) -> [f64; 3] {
    let largest = |class: ElementClass| scales.iter().filter(|c| c.class == class).map(|c| c.largest).fold(0.0, f64::max);
    let mut out = [0.0f64; 3];
    for c in own {
        let (v, g) = (largest(c.class), largest(gradient_of(c.class)));
        if v > 0.0 {
            out[0] = most(out[0], c.values / v);
        }
        if g > 0.0 {
            out[1] = most(out[1], c.through_values / g);
            out[2] = most(out[2], c.slopes / g);
        }
    }
    out
}

/// A node off the tables (module documentation). None where the tables do not read the point. Work: all of it, in
/// `Made::work` and the node's.
fn read<T: Tabled>(t: &T, laid: View, r: &Vec3, kappa: &Vec3, time: f64, rule: Rule, own: bool) -> Option<Made> {
    let (point, mut work) = t.point(r, kappa, time).ok()?;
    let s = t.intensity(&point);
    let fit = laid.piece_at(s)?.fit.as_ref()?;
    let norm = at_s(&fit.samples, &fit.sample_norms, fit.drift, s);
    let rho = t.largest_offset(&point) * norm;
    if !(rho < 1.0) || !norm.is_finite() {
        return None;
    }
    work += Work(6.0 * fit.samples.len() as f64);
    let (fixed, w) = evaluate(fit, laid.held, laid.piece_at(s)?, s);
    work += w;
    let (scales, w) = t.scales(&point, &fixed);
    work += w;
    let tails = |j: usize| [side_tail(&scales, norm, rho, j), side_tail(&scales, norm, rho, j.saturating_sub(1))];
    let (j, beyond) = match rule {
        Rule::Exactly(j) => (j.min(laid.held), j > laid.held),
        Rule::Share(share) => match (1..=laid.held).find(|&j| {
            let x = tails(j);
            x[0] <= share[0] && x[1] <= share[1]
        }) {
            Some(j) => (j, false),
            None => (laid.held, true),
        },
    };
    work += Work(16.0 * (scales.len() * j) as f64);
    let mut node = t.contract(&point, &fixed, Terms { rate: j, friction: j }).ok()?;
    let tail = tails(j);
    let shifted = scales.iter().filter(|c| c.class.is_rate()).map(|c| base(c, norm, rho) * fit.epsilon).fold(0.0, most);
    let own = if own {
        let (classes, w) = t.interpolated(&point, &fit.bounds, Terms { rate: j, friction: j })?;
        work += w;
        Some(relative(&scales, &classes))
    } else {
        None
    };
    let interpolation = match own {
        Some(o) => [o[0], o[1] + o[2]],
        None => fit.booked,
    };
    let whole = shifted + laid.dropped;
    let deviation = [tail[0] + interpolation[0] + whole, tail[1] + interpolation[1] + whole];
    node.deviation = Deviation { x_pop: deviation[0], x_t: deviation[1] };
    node.work += work;
    let total = node.work;
    Some(Made { node, work: total, tail, shifted, own, deviation, beyond })
}

/// The fewest terms the node at the point needs at `share` (the prototype's `terms_for`): its tails are analytic in J
/// (base·ρ^J), so J is found past the table's terms as well. None where the tables do not read the point. Work: the
/// point, the interpolants and the scales, counted.
fn terms_for<T: Tabled>(t: &T, laid: View, kappa: &Vec3, share: [f64; 2], work: &mut Work) -> Option<usize> {
    let (point, w) = t.point(&[0.0; 3], kappa, 0.0).ok()?;
    *work += w;
    let s = t.intensity(&point);
    let fit = laid.piece_at(s)?.fit.as_ref()?;
    let norm = at_s(&fit.samples, &fit.sample_norms, fit.drift, s);
    let rho = t.largest_offset(&point) * norm;
    if !(rho < 1.0) || !(share[0] > 0.0 && share[1] > 0.0) {
        return None;
    }
    let (fixed, w) = evaluate(fit, laid.held, laid.piece_at(s)?, s);
    *work += w;
    let (scales, w) = t.scales(&point, &fixed);
    *work += w;
    // The tails fall as ρ^J: the first J at both sides within the share.
    let mut j = 1usize;
    loop {
        let x = [side_tail(&scales, norm, rho, j), side_tail(&scales, norm, rho, j - 1)];
        if x[0] <= share[0] && x[1] <= share[1] {
            return Some(j);
        }
        if !(x[0].is_finite() && x[1].is_finite()) || x[0] == 0.0 && x[1] == 0.0 {
            return None;
        }
        j += 1;
    }
}

/// The share, the pair, the most terms the samples take and the terms kept (module documentation, step 2). None where
/// no pair has a finite W.
fn budget<T: Tabled>(t: &T, laid: View, points: &[Vec3; 4], directions: &[Vec3], kappa_escape: f64, work: &mut Work) -> Option<([f64; 2], [usize; 2], usize, usize)> {
    let orders = laid.held;
    let mut tails = vec![[[0.0f64; 2]; 4]; orders + 1];
    let mut counted = vec![[0.0f64; 4]; orders + 1];
    let mut floor = 0.0f64;
    for j in 1..=orders {
        for (a, kappa) in points.iter().enumerate() {
            let made = read(t, laid, &[0.0; 3], kappa, 0.0, Rule::Exactly(j), false)?;
            *work += made.work;
            tails[j][a] = made.tail;
            counted[j][a] = made.work.0;
            floor = most(floor, made.shifted);
        }
    }
    let largest = |j: usize, k: usize| (0..4).map(|a| tails[j][a][k]).fold(0.0, most);
    let mut best: Option<(f64, [f64; 2], [usize; 2], usize)> = None;
    for jr in 1..=orders {
        for jf in 1..=orders {
            let share = [largest(jr, 0), largest(jf, 1)];
            let taken: Vec<usize> = (0..4).map(|a| (1..=orders).find(|&j| tails[j][a][0] <= share[0] && tails[j][a][1] <= share[1]).unwrap_or(orders)).collect();
            let mean = (0..4).map(|a| counted[taken[a]][a]).sum::<f64>() / 4.0;
            let whole = [2.0 * share[0] + floor + laid.dropped, 2.0 * share[1] + floor + laid.dropped];
            let w = weight(mean, whole[0], whole[1]);
            *work += Work(40.0);
            if best.map_or(true, |b| w < b.0) {
                best = Some((w, share, [jr, jf], taken.iter().copied().max().unwrap_or(1)));
            }
        }
    }
    let (_, share, pair, j) = best.filter(|b| b.0.is_finite())?;
    let mut kept = j;
    let axes: Vec<Vec3> = (0..3).map(|a| std::array::from_fn(|i| if i == a { 1.0 } else { 0.0 })).collect();
    for d in axes.iter().chain(directions) {
        for sign in [1.0, -1.0] {
            let kappa: Vec3 = std::array::from_fn(|i| sign * kappa_escape * d[i]);
            if let Some(needed) = terms_for(t, laid, &kappa, share, work) {
                kept = kept.max(needed);
            }
        }
    }
    Some((share, pair, j, kept))
}

/// The node's measure over the pieces' [q, a, b] (module documentation, step 3). Work: every point's.
fn measured<T: Tabled>(t: &T, laid: View, points: &[Vec3; 4], kappa_escape: f64, j: usize, work: &mut Work) -> [f64; 3] {
    let along = |a: usize, x: f64| -> Vec3 { std::array::from_fn(|i| if i == a { x } else { 0.0 }) };
    let s_at = |r: Vec3, work: &mut Work| -> f64 {
        match t.point(&r, &[0.0; 3], 0.0) {
            Ok((p, w)) => {
                *work += w;
                t.intensity(&p)
            }
            Err(_) => 0.0,
        }
    };
    let mut at: Vec<(Vec3, Vec3)> = points.iter().map(|&k| ([0.0; 3], k)).chain((0..3).map(|a| ([0.0; 3], along(a, kappa_escape)))).collect();
    at.push(([0.0; 3], [0.0; 3]));
    for a in 0..3 {
        for sign in [1.0, -1.0] {
            // The displacement where s falls to `low`: doubled out to it, then halved in to its rounding.
            let (mut near, mut far) = (0.0, rounding(1).sqrt());
            while s_at(along(a, sign * far), work) > laid.low && far < f64::MAX / 4.0 {
                (near, far) = (far, 2.0 * far);
            }
            while far - near > rounding(4) * far {
                let mid = 0.5 * (near + far);
                if s_at(along(a, sign * mid), work) > laid.low {
                    near = mid;
                } else {
                    far = mid;
                }
            }
            for d in [0.5 * near, near] {
                at.extend(points.iter().map(|&k| (along(a, sign * d), k)));
            }
        }
    }
    let mut ratios = [1.0f64, 0.0, 1.0];
    for (r, k) in &at {
        let Some(made) = read(t, laid, r, k, 0.0, Rule::Exactly(j), true) else { continue };
        *work += made.work;
        let Ok((point, _)) = t.point(r, k, 0.0) else { continue };
        let Some(fit) = laid.piece_at(t.intensity(&point)).and_then(|p| p.fit.as_ref()) else { continue };
        let own = made.own.unwrap_or([0.0; 3]);
        if fit.worst[0] > 0.0 {
            ratios[0] = most(ratios[0], own[0] / fit.worst[0]);
            ratios[1] = most(ratios[1], own[1] / fit.worst[0]);
        }
        if fit.worst[1] > 0.0 {
            ratios[2] = most(ratios[2], own[2] / fit.worst[1]);
        }
    }
    ratios
}

/// The pieces' target in their own measure (module documentation, step 4).
pub(crate) fn target_of(share: [f64; 2], [q, a, b]: [f64; 3]) -> [f64; 2] {
    let values = if a > 0.0 { (share[0] / q).min(share[1] / a) } else { share[0] / q };
    [values, (share[1] - a * values).max(0.0) / b]
}

/// Fills laid pieces into a `Laid`.
fn filled<T: Tabled>(t: &T, pieces: Vec<Bounded>, held: usize, low: f64, work: &mut Work) -> Laid {
    let mut out = Vec::with_capacity(pieces.len());
    for p in pieces {
        let (piece, w) = lay::fill(p, t.segments(), held);
        *work += w;
        out.push(piece);
    }
    out.sort_by(|p, q| p.s_lo.total_cmp(&q.s_lo));
    Laid { pieces: out, held, low, dropped: t.dropped() }
}

/// The layout at `orders` with a fixed target (step 4's laying again): the top piece to the reach's tail first, the
/// rest at the target. Work: counted.
fn layout_at<T: Tabled>(ctx: &Ctx<T>, low: f64, orders: usize, reach_target: [f64; 2], target: [f64; 2], work: &mut Work) -> Result<Laid, Unbounded> {
    let (first, w) = bounded_least(ctx, low, 1.0, orders, reach_target)?;
    *work += w;
    let (top, left_off, w) = lay(ctx, vec![first], reach_target, true, orders)?;
    *work += w;
    let (pieces, _, w) = lay(ctx, left_off.into_iter().chain(top).collect(), target, false, orders)?;
    *work += w;
    Ok(filled(ctx.t, pieces, orders, low, work))
}

/// `Plan::buy` on the fold's side `t` (module documentation). Err only where the fold fails.
pub(crate) fn buy_with<T: Tabled>(t: &T, reach: Reach, samples: &[Vec3; 4], low: f64) -> Result<(Option<Plan>, Work), String> {
    let mut work = Work(0.0);
    if !(low < 1.0) || t.segments().is_empty() {
        return Ok((None, work));
    }
    let (drift, w) = lay::drifts(t.blocks())?;
    work += w;
    let offset = t.segments().iter().map(|s| s.column_offset).fold(0.0, f64::max);
    let largest_block = t.blocks().iter().map(|b| b.b.rows).max().unwrap_or(0);
    // ρ at the reach's fastest atom: r = 0, κ_esc along each lab axis and each beam, either way.
    let directions = t.directions();
    let kappa_escape = reach.kappa_escape;
    let axes: Vec<Vec3> = (0..3).map(|a| std::array::from_fn(|i| if i == a { 1.0 } else { 0.0 })).collect();
    let mut reach_rho = 0.0f64;
    for d in axes.iter().chain(&directions) {
        for sign in [1.0, -1.0] {
            let kappa: Vec3 = std::array::from_fn(|i| sign * kappa_escape * d[i]);
            let (point, w) = t.point(&[0.0; 3], &kappa, 0.0)?;
            work += w;
            let (norm, w) = super::largest_resolvent(t.blocks(), t.segments(), t.intensity(&point))?;
            work += w;
            reach_rho = most(reach_rho, t.largest_offset(&point) * norm);
        }
    }
    let ctx = Ctx { t, drift, offset, largest_block, reach_rho };
    let geometric = |o: usize| if reach_rho < 1.0 { reach_rho.powi(o as i32) / (1.0 - reach_rho) } else { 0.0 };
    let orders = CANDIDATE_TERMS;
    let reach_target = [geometric(orders), geometric(orders - 1)];
    let failed = |e: Unbounded| match e {
        Unbounded::NoLegs => Ok(None),
        Unbounded::Failed(e) => Err(e),
    };
    // 1. The top piece alone, filled.
    let first = match bounded_least(&ctx, low, 1.0, orders, reach_target) {
        Ok((p, w)) => {
            work += w;
            p
        }
        Err(e) => return failed(e).map(|x| (x, work)),
    };
    let (top, left_off) = match lay(&ctx, vec![first], reach_target, true, orders) {
        Ok((top, left, w)) => {
            work += w;
            (top, left)
        }
        Err(e) => return failed(e).map(|x| (x, work)),
    };
    let alone = filled(t, top.clone(), orders, low, &mut work);
    // 2. The budget on it.
    let Some((share, pair, j, kept)) = budget(t, alone.view(), samples, &directions, kappa_escape, &mut work) else { return Ok((None, work)) };
    // 3. The node's measure on the top piece.
    let mut ratios = measured(t, alone.view(), samples, kappa_escape, j, &mut work);
    // 4. Every piece to the target at the terms kept, measured on all, laid again where a ratio grew.
    let mut todo = Vec::new();
    for piece in left_off.into_iter().chain(top) {
        if kept == orders {
            todo.push(piece);
        } else {
            match lay::bounded(&ctx, piece.range[0], piece.range[1], kept, piece.samples.len()) {
                Ok((p, w)) => {
                    work += w;
                    todo.push(p);
                }
                Err(e) => return failed(e).map(|x| (x, work)),
            }
        }
    }
    let target = target_of(share, ratios);
    let mut laid = match lay(&ctx, todo, target, false, kept) {
        Ok((pieces, _, w)) => {
            work += w;
            filled(t, pieces, kept, low, &mut work)
        }
        Err(e) => return failed(e).map(|x| (x, work)),
    };
    let reach_kept = [geometric(kept), geometric(kept - 1)];
    loop {
        let found = measured(t, laid.view(), samples, kappa_escape, j, &mut work);
        if found.iter().zip(&ratios).all(|(f, r)| f <= r) {
            break;
        }
        ratios = std::array::from_fn(|k| ratios[k].max(found[k]));
        laid = match layout_at(&ctx, low, kept, reach_kept, target_of(share, ratios), &mut work) {
            Ok(l) => l,
            Err(e) => return failed(e).map(|x| (x, work)),
        };
    }
    // 5. Booked.
    let [q, a, b] = ratios;
    for p in laid.pieces.iter_mut() {
        if let Some(f) = p.fit.as_mut() {
            f.booked = [q * f.worst[0], a * f.worst[0] + b * f.worst[1]];
        }
    }
    // 6. The shares read again on the tables bought.
    let mut reread = [0.0f64; 2];
    for kappa in samples {
        for side in 0..2 {
            if let Some(made) = read(t, laid.view(), &[0.0; 3], kappa, 0.0, Rule::Exactly(pair[side]), false) {
                work += made.work;
                reread[side] = most(reread[side], made.tail[side]);
            }
        }
    }
    let record = TableRecord { shares: (reread[0], reread[1]), terms: (pair[0], pair[1]), refused: 0, beyond: 0 };
    let Laid { pieces, held, low, dropped } = laid;
    Ok((Some(Plan { reach, record, pieces, held, low, dropped, refused: AtomicU64::new(0), beyond: AtomicU64::new(0) }), work))
}

/// `Plan::node` on the fold's side `t`: the node at the run's share, the piece's interpolation booked (module
/// documentation). None where the tables do not read the point -- a refusal, counted -- or the fold fails there.
pub(crate) fn node_with<T: Tabled>(plan: &Plan, t: &T, r: &Vec3, kappa: &Vec3, time: f64) -> Option<(Node, Work)> {
    let view = View { pieces: &plan.pieces, held: plan.held, low: plan.low, dropped: plan.dropped };
    let share = [plan.record.shares.0, plan.record.shares.1];
    match read(t, view, r, kappa, time, Rule::Share(share), false) {
        Some(made) => {
            if made.beyond {
                plan.beyond.fetch_add(1, Ordering::Relaxed);
            }
            Some((made.node, made.work))
        }
        None => {
            plan.refused.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}
