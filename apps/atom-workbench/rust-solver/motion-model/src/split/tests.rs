//! Tests of the split (spec `12_structure_fold.md` §6), on hand-made nodes.

use super::*;
use motion_core::C64;


fn split_of_two() -> Split {
    Split { split: true, parts: vec![vec![vec![0], vec![1]]], part: vec![0, 1], ..Split::default() }
}

/// `parts_gap`'s guarantee: min over the elements of (denominator − r_a − r_b); +∞ without one.
#[test]
fn split_parts_gap_is_the_least_margin() {
    let radii = [0.5, 1.0, 0.25];
    let e = [GapElement { a: 0, b: 1, denominator: 10.0 }, GapElement { a: 1, b: 2, denominator: 2.0 }];
    assert_eq!(parts_gap(&e, &radii), 2.0 - 1.0 - 0.25);
    assert_eq!(parts_gap(&[], &radii), f64::INFINITY);
}



/// The two-level node of `two_level` on the new path's flat node: state 0 in part 0, state 1 in part 1, the channel
/// 1 → 0 laid with the dressing's element (0, 0) beside it, one component per column's part; the split's targets laid
/// by hand as `lay_split` lays them.
fn flat_two_level(g: f64, delta: f64, gamma: f64) -> (crate::node::flat::Node, std::sync::Arc<crate::node::flat::NodeLayout>, Split) {
    use crate::node::flat::{ClassLayout, ComponentLayout, DecayPair, Node as Flat, NodeLayout};
    use crate::structure::Beat;
    let class = crate::node::Class::of(&[1.0], 8.0).unwrap();
    let comp = |start: u32, entry: (u16, u16)| ComponentLayout { axis: 2, slot: 0, reference: 0, start, end: start + 1, entries: vec![entry] };
    let layout = std::sync::Arc::new(NodeLayout {
        uid: Default::default(),
        n: 2,
        beats: vec![Beat { coordinates: vec![0], value: 0.0, wave: [0.0; 3] }],
        classes: vec![ClassLayout { class, components: vec![comp(0, (0, 0)), comp(1, (0, 1))] }],
        jump_len: 2,
        decay_pairs: vec![DecayPair { left: (0, 0), right: (0, 0), slot: Some(0) }, DecayPair { left: (0, 1), right: (0, 1), slot: Some(0) }],
        n_q: 0,
        patterns: Vec::new(),
        clears: (0..16).collect(),
    });
    let mut node = Flat::template(&layout);
    node.start([0.0; 3], [0.0; 3], 0.0, crate::node::flat::Making::default());
    node.elements[3] = C64::real(delta);
    node.elements[1] = C64::real(g);
    node.elements[2] = C64::real(g);
    let sn2 = 4;
    node.elements[sn2 + 1] = C64::real(0.1 * g);
    node.elements[sn2 + 2] = C64::real(0.1 * g);
    node.elements[sn2 + 3] = C64::real(0.2);
    node.jump[1] = C64::real(gamma.sqrt());
    let mut split = split_of_two();
    split.layout = SplitLayout {
        uid: Default::default(),
        folded: vec![(0, vec![(0, 1), (1, 0)])],
        products: vec![(0, 0, 0)],
        dressings: vec![(0, 0, 0)],
        // S V: (0,1)(1,0) → (0,0), (1,0)(0,1) → (1,1); −V S: (0,1)(1,0) → (0,0), (1,0)(0,1) → (1,1).
        product_terms: vec![(0, 0, 2, 0.5), (3, 1, 1, 0.5), (0, 1, 1, -0.5), (3, 0, 2, -0.5)],
        dressing: super::Dressing::new(vec![(0, 1, 1)]),
        product_targets: vec![0, 1, 0, 1],
        targets: 2,
        between: vec![1, 2],
    };
    (node, layout, split)
}

/// `split_into_flat`'s guarantees, the same as `split_into_folds_between_parts` on the flat node: nothing left between
/// parts; ∓g²/Δ on the two states and the product rule's gradient; the channel dressed L(1 − S), one component per
/// part; the decay within parts made once after the dressing, Ĝ's anti-Hermitian part −(i/2)Γ′.
#[test]
fn split_into_flat_folds_between_parts() {
    let (g, delta, gamma) = (0.01, 2.0, 0.3);
    let (mut node, layout, split) = flat_two_level(g, delta, gamma);
    split_into_flat(&split, &layout, &mut node);
    let gen = node.generator(0).to_vec();
    assert_eq!(gen[1], C64::ZERO);
    assert_eq!(gen[2], C64::ZERO);
    let shift = g * g / delta;
    assert!((gen[0].re + shift).abs() < 1e-15, "{:?}", gen[0]);
    assert!((gen[3].re - (delta + shift)).abs() < 1e-15, "{:?}", gen[3]);
    let expected = -2.0 * g * (0.1 * g) / delta + g * g * 0.2 / (delta * delta);
    assert!((node.gradient(0, 0)[0].re - expected).abs() < 1e-15, "{} vs {expected}", node.gradient(0, 0)[0].re);
    assert_eq!(node.gradient(0, 0)[1], C64::ZERO);
    let (_, l0, _) = node.component(0, 0);
    let (_, l1, _) = node.component(0, 1);
    assert!((l1[0].re - gamma.sqrt()).abs() < 1e-15);
    assert!((l0[0].re + gamma.sqrt() * g / delta).abs() < 1e-15);
    let d = node.decay(0);
    assert_eq!(d[1], C64::ZERO);
    assert!((d[0].re - gamma * g * g / (delta * delta)).abs() < 1e-17);
    assert!((d[3].re - gamma).abs() < 1e-15);
    assert!((gen[3].im + 0.5 * gamma).abs() < 1e-15);
    assert!((gen[0].im + 0.5 * gamma * g * g / (delta * delta)).abs() < 1e-17);
}

/// `split_into_flat` carries the node's deviation x through S (`carry_deviation`): on the two-level node, with
/// δ_H = x·Δ (most_H = Δ), δ_L = x·√γ and |δS| = (δ_H + 2(g/Δ)δ_H)/(Δ − 2δ_H), the dressing's move over √γ is the larger,
/// x′ = x + x·g/Δ + |δS|(1 + x); a node without deviation keeps none.
#[test]
fn split_into_flat_carries_the_deviation_through_s() {
    let (g, delta, gamma, x) = (0.01, 2.0, 0.3, 1e-3);
    let (mut node, layout, split) = flat_two_level(g, delta, gamma);
    node.deviation = [x, x];
    split_into_flat(&split, &layout, &mut node);
    let dh = x * delta;
    let ds = (dh + 2.0 * (g / delta) * dh) / (delta - 2.0 * dh);
    let expected = x + x * g / delta + ds * (1.0 + x);
    assert!((node.deviation[0] - expected).abs() < 1e-15 * expected, "{:?} vs {expected}", node.deviation);
    assert_eq!(node.deviation[0], node.deviation[1]);
    let (mut none, layout, split) = flat_two_level(g, delta, gamma);
    split_into_flat(&split, &layout, &mut none);
    assert_eq!(none.deviation, [0.0; 2]);
}

/// `series`' guarantee: Σ over n ≥ `from`, steps of 2, of xⁿ·n/(n+1)! -- the odd orders sinh x − (cosh x − 1)/x, the
/// even ones from 2 (cosh x − 1) − (sinh x − x)/x.
#[test]
fn split_series_are_the_closed_forms() {
    for x in [0.1_f64, 1.0, 3.0] {
        let odd = x.sinh() - (x.cosh() - 1.0) / x;
        let even = (x.cosh() - 1.0) - (x.sinh() - x) / x;
        assert!((series(x, 1) - odd).abs() <= 1e-12 * odd, "{x}: {} vs {odd}", series(x, 1));
        assert!((series(x, 2) - even).abs() <= 1e-12 * even, "{x}: {} vs {even}", series(x, 2));
        assert!((series(x, 3) - (odd - x / 2.0)).abs() <= 1e-12 * odd, "{x}");
    }
}

/// `SplitBound::distance` takes each coefficient at its largest over the boxes (a trajectory moves between them):
/// one box's boundary term and another's rate add.
#[test]
fn split_bound_takes_each_coefficient_at_its_largest() {
    let bound = SplitBound { boxes: vec![[1e-3, 0.0, 0.0], [0.0, 1e-5, 0.0], [0.0, 0.0, 1e-6]] };
    let t = 100.0_f64;
    let expected = 1e-3 + 1e-5 * t + 0.5 * (2e-6_f64 * t).exp_m1();
    assert!((bound.distance(t) - expected).abs() <= 1e-15 * expected, "{} vs {expected}", bound.distance(t));
}
