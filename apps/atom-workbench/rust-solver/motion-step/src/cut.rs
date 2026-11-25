//! The cut: the quadrature by groups of eigencomponents (spec `14_step.md` §3 "选切"; PLAN_FINAL l.286; the old
//! engine's `Groups`, T §11.5). Owner, with `quadrature::lay`, of "选切".
//!
//! The quotients' bandwidth is set by the farthest frequencies the state holds at once: a cluster of ground states in
//! two hyperfine levels far apart in its frame lays hundreds of points a step where each level's own frequencies ask
//! tens. The cut groups the eigencomponents at gaps of Re λ, each group g its centre ω_g, x = Σ_g e^{−iω_gτ(s − a)}x̂_g
//! with every x̂_g slow, so ρ = Σ_{g,q} e^{−i(ω_g − ω_q)τ(s − a)}x̂_g x̂_q†: each pair's envelope is interpolated at a
//! panel's S Gauss–Legendre nodes and integrated against its phase (and each beat slot's) exactly,
//! ∫ L_k(t) e^{iκt} dt = w_k Σ_{l<S} (2l + 1) P_l(t_k) i^l j_l(κ) (`phase_weights`). The rule S is the envelopes' own
//! (the groups' widths), the interpolated one (`quadrature::fewest_interpolated`).
//!
//! **Where the cut is exact**: the denominator ‖x‖² = Σ_g ‖x̂_g‖² holds no ringing between groups -- the metric V†V's
//! cross-group pairs below the round-off of the norm on the components' amplitude bounds -- and D feeds no group from
//! another above the round-off (the first-order feed |d|·a·min(h, 2/|β|), `Picture::envelope`'s bound). Otherwise the
//! flat rule. **The choice** (one cost comparison, no branch by cluster type): G groups at the G − 1 widest gaps of the
//! reaching components, each costing its points times (the fixed work a point + G² pairs' outer products and forms);
//! the search is made only where the flat rule exceeds the least any cut can cost (a point a panel at the fixed work)
//! by more than the search's counted price.

use crate::picture::{Picture, Skip};
use crate::quadrature::{fewest, fewest_interpolated};
use motion_core::units::UNIT_ROUNDOFF;
use crate::quadrature::rule;
use motion_core::{Mat, Work, C64, COMPLEX, ELEMENTARY};

/// A cut: the groups of eigencomponents, their centres (rad/µs) and the envelopes' bandwidth bound (rad/µs).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Cut {
    pub groups: Vec<Vec<usize>>,
    pub centres: Vec<f64>,
    pub envelope: f64,
    /// Equal panels over the stretch and each one's interpolated rule.
    pub panels: usize,
    pub points: usize,
}

/// The index past `from` where the three-term recurrence's growing solution has grown by the round-off's inverse
/// (Gautschi 1967): Miller's recurrence started there has j_from to the round-off.
fn grown(x: f64, from: usize) -> usize {
    let (mut p0, mut p1, mut l) = (0.0f64, 1.0f64, from.max(1));
    while p1.abs() < 1.0 / UNIT_ROUNDOFF {
        let p2 = (2 * l + 1) as f64 / x * p1 - p0;
        (p0, p1, l) = (p1, p2, l + 1);
    }
    l
}

/// The spherical Bessel functions j_l(κ), l < count: upward from j₀, j₁ below every l's turning point, else Miller's
/// backward recurrence normalized by Σ(2l + 1)j_l² = 1 and signed by the larger of j₀, j₁. Work: about 4 per term.
pub(crate) fn bessels(kappa: f64, count: usize) -> Vec<f64> {
    let mut out = vec![0.0; count];
    let x = kappa.abs();
    if count == 0 {
        return out;
    }
    if x == 0.0 {
        out[0] = 1.0;
        return out;
    }
    let odd = |l: usize, v: f64| if kappa < 0.0 && l % 2 == 1 { -v } else { v };
    if ((count.saturating_sub(1) * count) as f64) <= x * x {
        let (sin, cos) = x.sin_cos();
        let (mut before, mut last) = (sin / x, sin / (x * x) - cos / x);
        for (l, o) in out.iter_mut().enumerate() {
            let value = match l {
                0 => before,
                1 => last,
                _ => {
                    let next = (2 * l - 1) as f64 / x * last - before;
                    (before, last) = (last, next);
                    next
                }
            };
            *o = odd(l, value);
        }
        return out;
    }
    let top = grown(x, grown(x, x.ceil() as usize + 1).max(count + 2));
    let mut f = vec![0.0; top + 2];
    f[top] = 1.0;
    for l in (1..=top).rev() {
        f[l - 1] = (2 * l + 1) as f64 / x * f[l] - f[l + 1];
        if f[l - 1].abs() > 1e100 {
            f[l - 1..].iter_mut().for_each(|v| *v *= 1e-100);
        }
    }
    let norm = f.iter().enumerate().map(|(l, v)| (2 * l + 1) as f64 * v * v).sum::<f64>().sqrt();
    let (j0, j1) = (x.sin() / x, x.sin() / (x * x) - x.cos() / x);
    let sign = if j0.abs() > j1.abs() { (j0 * f[0]).signum() } else { (j1 * f[1]).signum() };
    for (l, o) in out.iter_mut().enumerate() {
        *o = odd(l, sign * f[l] / norm);
    }
    out
}

/// The weights of the S-point Gauss–Legendre interpolant against e^{iκt} on [−1, 1]: ∫ L_k(t) e^{iκt} dt =
/// w_k Σ_{l<S} (2l + 1) P_l(t_k) i^l j_l(κ). Exact for an envelope of degree < S. Work: S² (the Legendre values) + S
/// Bessel terms.
pub(crate) fn phase_weights(points: usize, kappa: f64) -> (Vec<C64>, Work) {
    let rule = rule(points);
    let j = bessels(kappa, points);
    let il = [C64::ONE, C64::I, -C64::ONE, -C64::I];
    let mut out = Vec::with_capacity(points);
    for k in 0..points {
        let t = rule.nodes[k];
        let (mut p0, mut p1) = (1.0, t);
        let mut sum = C64::ZERO;
        for l in 0..points {
            let p = if l == 0 { p0 } else { p1 };
            sum += il[l % 4].scale((2 * l + 1) as f64 * p * j[l]);
            if l >= 1 {
                let p2 = ((2 * l + 1) as f64 * t * p1 - l as f64 * p0) / (l + 1) as f64;
                (p0, p1) = (p1, p2);
            }
        }
        out.push(sum.scale(rule.weights[k]));
    }
    (out, Work((4 * points * points + 8 * points) as f64))
}

/// The cut as last weighed, carried to the next stretch (`14_step.md` §3 "选切"; T.report l.186: the ground
/// cluster's cut is set by its eigencomponents' structure, kept from the step before and weighed again where the cost
/// moves): the flat rule's count and the reaching components' count it was weighed at, and the groups chosen (0: the
/// flat rule). Reader: the next stretch's `choose`, through `State::cut`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weighed {
    pub flat: usize,
    pub reach: usize,
    pub groups: usize,
}

/// The search's counted price before it is made: the metric V†V (n³ `COMPLEX`), the reaching components (3n²) and per
/// group count tried, at most n − 1, the others' assignment (n²), the exactness check (n²(2 + 4T), T the terms) and
/// the envelopes' rule on one panel and the next (2 × 8(2 `ELEMENTARY` + 12)) -- the counts `choose` adds as it goes.
fn search_price(n: usize, terms: usize) -> f64 {
    let n2 = (n * n) as f64;
    COMPLEX * n2 * n as f64 + 3.0 * n2 + n.saturating_sub(1) as f64 * (n2 * (3 + 4 * terms) as f64 + 16.0 * (2.0 * ELEMENTARY + 12.0))
}

/// The cut of a skip over [a, b] by cost (module documentation). Inputs: the step's picture and skip, the
/// components' amplitude bounds and the forms' bound (`Picture::envelope`, `form_bound`), the flat rule's count and
/// bandwidth, the fixed work a point costs (`point_work`) and the extra work a point and pair of groups costs
/// (`pair_work`), the polynomial degree of the envelopes, and the cut weighed last (`carried`). The search is made only
/// where the flat rule exceeds the least any cut can cost -- `fewest_interpolated`'s floor of degree + 2 points, each
/// with at least two groups' four pairs -- by more than the search's price (`search_price`). Where the carried weighing
/// was made at the same flat count and reaching count, its choice stands: the flat rule at once, or its group count
/// alone built and checked (exact and cheaper than the flat rule), else the whole search. Returns the cheapest exact
/// cut that beats the flat rule, else none, and the weighing to carry (none where nothing was weighed). Work: the
/// search's, counted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn choose(
    picture: &Picture,
    skip: &Skip,
    b: f64,
    amplitudes: &[f64],
    bound: &[f64],
    flat: (usize, f64),
    point_work: f64,
    pair_work: f64,
    degree: usize,
    carried: Option<Weighed>,
) -> (Option<Cut>, Option<Weighed>, Work) {
    let (n, tau) = (picture.n, picture.tau);
    let width = (b - skip.a) * tau;
    let mut work = 0.0;
    let flat_cost = flat.0 as f64 * point_work;
    let active = picture.terms.iter().filter(|t| t.coefficients.iter().any(|c| c.is_some())).count();
    let least_cut = (degree + 2) as f64 * (point_work + 4.0 * pair_work);
    if flat_cost - least_cut <= search_price(n, active) {
        return (None, None, Work(8.0));
    }
    let largest = amplitudes.iter().copied().fold(0.0, f64::max);
    if largest == 0.0 {
        return (None, None, Work(8.0));
    }
    // The reaching components, by Re λ.
    let size: f64 = (0..n).map(|p| (0..n).map(|q| bound[p * n + q] * amplitudes[p] * amplitudes[q]).sum::<f64>()).sum();
    let mut reach: Vec<usize> = (0..n).filter(|&p| (0..n).any(|q| bound[p * n + q] * amplitudes[p] * amplitudes[q] > UNIT_ROUNDOFF * size)).collect();
    reach.sort_by(|&p, &q| picture.lambda[p].re.total_cmp(&picture.lambda[q].re));
    work += (n * n * 3) as f64;
    if reach.len() < 2 {
        return (None, None, Work(work));
    }
    let carried = carried.filter(|c| c.flat == flat.0 && c.reach == reach.len());
    if carried.is_some_and(|c| c.groups == 0) {
        return (None, carried, Work(work));
    }
    let (metric, w) = Mat::adjoint_mul(&picture.right, &picture.right);
    work += w.0;
    let norm: f64 = (0..n).map(|p| metric[(p, p)].abs() * amplitudes[p] * amplitudes[p]).sum();
    let h = width;
    // Gaps between neighbours, widest first.
    let mut gaps: Vec<(f64, usize)> = (1..reach.len()).map(|i| (picture.lambda[reach[i]].re - picture.lambda[reach[i - 1]].re, i)).collect();
    gaps.sort_by(|x, y| y.0.total_cmp(&x.0));
    // The cut of g groups at the g − 1 widest gaps, where it is exact: its cost and itself.
    let candidate = |g: usize, work: &mut f64| -> Option<(f64, Cut)> {
        let mut at: Vec<usize> = gaps[..g - 1].iter().map(|x| x.1).collect();
        at.sort_unstable();
        let mut groups: Vec<Vec<usize>> = Vec::with_capacity(g);
        let mut from = 0;
        for &i in at.iter().chain(std::iter::once(&reach.len())) {
            groups.push(reach[from..i].to_vec());
            from = i;
        }
        // The others join the group of the nearest reaching component.
        for p in (0..n).filter(|p| !reach.contains(p)) {
            let near = (0..groups.len())
                .min_by(|&x, &y| {
                    let d = |k: usize| groups[k].iter().map(|&q| (picture.lambda[q].re - picture.lambda[p].re).abs()).fold(f64::INFINITY, f64::min);
                    d(x).total_cmp(&d(y))
                })
                .expect("a group");
            groups[near].push(p);
        }
        *work += (n * n) as f64;
        let group_of = {
            let mut v = vec![0usize; n];
            for (k, gr) in groups.iter().enumerate() {
                for &p in gr {
                    v[p] = k;
                }
            }
            v
        };
        let centres: Vec<f64> = groups
            .iter()
            .map(|gr| {
                let r: Vec<f64> = gr.iter().filter(|p| reach.contains(p)).map(|&p| picture.lambda[p].re).collect();
                let (lo, hi) = r.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
                if lo.is_finite() { 0.5 * (lo + hi) } else { 0.0 }
            })
            .collect();
        // Exactness: the norm's cross-group ringing and D's cross-group feed below the round-off.
        let mut exact = true;
        'pairs: for p in 0..n {
            for q in 0..n {
                if group_of[p] == group_of[q] {
                    continue;
                }
                if metric[(p, q)].abs() * amplitudes[p] * amplitudes[q] > UNIT_ROUNDOFF * norm {
                    exact = false;
                    break 'pairs;
                }
                for term in &picture.terms {
                    let c = |j: usize| term.coefficients[j].as_ref().map_or(0.0, |m| m[(p, q)].abs());
                    let d = c(0) + 0.5 * c(1) + 0.25 * c(2);
                    if d > 0.0 {
                        let beta = (picture.lambda[p] - picture.lambda[q] - C64::real(term.nu)).abs();
                        let fed = d * amplitudes[q] * if beta > 0.0 { h.min(2.0 / beta) } else { h };
                        if fed > UNIT_ROUNDOFF * largest {
                            exact = false;
                            break 'pairs;
                        }
                    }
                }
            }
        }
        *work += (n * n * (2 + 4 * picture.terms.len())) as f64;
        if !exact {
            return None;
        }
        // The envelopes' bandwidth: a pair's is its two groups' spreads (with the decays), every pair's at most twice
        // the widest.
        let spread = groups
            .iter()
            .zip(&centres)
            .map(|(gr, &c)| gr.iter().filter(|p| reach.contains(p)).map(|&p| (picture.lambda[p] - C64::real(c)).abs()).fold(0.0, f64::max))
            .fold(0.0, f64::max);
        let envelope = 2.0 * spread;
        let per_point = point_work + (g * g) as f64 * pair_work;
        let m = |panels: usize| fewest_interpolated(envelope, width / panels as f64, degree);
        let (mut panels, mut points) = (1usize, m(1));
        loop {
            let next = (panels + 1) * m(panels + 1);
            if next >= panels * points {
                break;
            }
            panels += 1;
            points = m(panels);
        }
        *work += 8.0 * (2.0 * ELEMENTARY + 12.0) * (panels + 1) as f64;
        let cost = (panels * points) as f64 * per_point;
        Some((cost, Cut { groups, centres, envelope, panels, points }))
    };
    if let Some(c) = carried {
        if c.groups <= reach.len() {
            if let Some((cost, cut)) = candidate(c.groups, &mut work) {
                if cost < flat_cost {
                    return (Some(cut), Some(c), Work(work));
                }
            }
        }
    }
    let mut best: Option<(f64, usize, Cut)> = None;
    for g in 2..=reach.len() {
        if let Some((cost, cut)) = candidate(g, &mut work) {
            if best.as_ref().is_none_or(|(c, _, _)| cost < *c) {
                best = Some((cost, g, cut));
            }
        }
    }
    let weighed = |groups: usize| Some(Weighed { flat: flat.0, reach: reach.len(), groups });
    match best {
        Some((cost, g, cut)) if cost + search_price(n, active) < flat_cost => (Some(cut), weighed(g), Work(work)),
        _ => (None, weighed(0), Work(work)),
    }
}

/// The flat rule's count over the stretch (for `choose`'s comparison): `quadrature::lay`'s panels × points.
pub(crate) fn flat_points(bandwidth: f64, width: f64, degree: usize) -> usize {
    let m = |n: usize| fewest(bandwidth, width / n as f64, 1, degree);
    let (mut n, mut best) = (1usize, m(1));
    loop {
        let next = (n + 1) * m(n + 1);
        if next >= n * best {
            return n * best;
        }
        n += 1;
        best = m(n);
    }
}

/// One group's slow part at a point: x̂_g = V[:, g]·(z_g e^{iω_gτ(s − a)}). Work: n·|g| `COMPLEX` + |g| `ELEMENTARY`.
pub(crate) fn demodulated(picture: &Picture, z: &[C64], group: &[usize], centre: f64, elapsed: f64) -> (Vec<C64>, Work) {
    let n = picture.n;
    let turn = C64::cis(centre * picture.tau * elapsed);
    let mut out = vec![C64::ZERO; n];
    for &p in group {
        let c = z[p] * turn;
        for (i, o) in out.iter_mut().enumerate() {
            *o = o.mul_add(picture.right[(i, p)], c);
        }
    }
    (out, Work((COMPLEX * (n * group.len()) as f64) + ELEMENTARY * group.len() as f64))
}

#[cfg(test)]
mod tests;
