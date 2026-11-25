//! Tests of the split (spec `12_structure_fold.md` §6), on hand-made nodes.

use super::*;

/// A two-state node: state 0 in part 0 at d₀ = 0, state 1 in part 1 at d₁ = Δ, a static coupling g between them (its
/// gradient 0.1·g, d₁′ = 0.2), one channel 1 → 0 of amplitude √γ with its decay set; the rest beat alone.
fn two_level(g: f64, delta: f64, gamma: f64) -> Node {
    let mut node = Node::empty([0.0; 3], [0.0; 3], 0.0, 2, vec![0.0], 2);
    node.elements[3] = C64::real(delta);
    node.elements[1] = C64::real(g);
    node.elements[2] = C64::real(g);
    let gr = node.gradient_of(0, 0).start;
    node.elements[gr + 1] = C64::real(0.1 * g);
    node.elements[gr + 2] = C64::real(0.1 * g);
    node.elements[gr + 3] = C64::real(0.2);
    let mut l = zeros(2);
    l[(0, 1)] = C64::real(gamma.sqrt());
    node.channels = vec![Channel { class: 0, axis: 2, components: vec![ChannelPart { slot: 0, value: l, gradient: std::array::from_fn(|_| zeros(2)) }] }];
    node.set_decay(&|a, b| if a == b { Some(0) } else { None });
    node
}

fn split_of_two() -> Split {
    Split { split: true, parts: vec![vec![vec![0], vec![1]]], kappa_split: vec![f64::INFINITY], folded: vec![0], record: SplitRecord::default(), layout: SplitLayout::default() }
}

/// `parts_gap`'s guarantee: min over the elements of (denominator − r_a − r_b); +∞ without one.
#[test]
fn split_parts_gap_is_the_least_margin() {
    let radii = [0.5, 1.0, 0.25];
    let e = [GapElement { a: 0, b: 1, denominator: 10.0 }, GapElement { a: 1, b: 2, denominator: 2.0 }];
    assert_eq!(parts_gap(&e, &radii), 2.0 - 1.0 - 0.25);
    assert_eq!(parts_gap(&[], &radii), f64::INFINITY);
}

/// `split_into`'s guarantees on the two-level node: nothing left between parts; the second order −g²/Δ on state 0
/// and +g²/Δ on state 1; its gradient by the product rule (the analytic −2gg′/Δ + g²Δ′/Δ²); the channel dressed
/// L(1 − S) and given per part; the decay within parts, Ĝ's anti-Hermitian part −(i/2)Γ′.
#[test]
fn split_into_folds_between_parts() {
    let (g, delta, gamma) = (0.01, 2.0, 0.3);
    let mut node = two_level(g, delta, gamma);
    split_into(&mut node, &split_of_two());
    let gen = node.generator(0).to_vec();
    assert_eq!(gen[1], C64::ZERO);
    assert_eq!(gen[2], C64::ZERO);
    let shift = g * g / delta;
    assert!((gen[0].re + shift).abs() < 1e-15, "{:?}", gen[0]);
    assert!((gen[3].re - (delta + shift)).abs() < 1e-15, "{:?}", gen[3]);
    let gr = node.gradient_of(0, 0).start;
    let expected = -2.0 * g * (0.1 * g) / delta + g * g * 0.2 / (delta * delta);
    assert!((node.elements[gr].re - expected).abs() < 1e-15, "{} vs {expected}", node.elements[gr].re);
    assert_eq!(node.elements[gr + 1], C64::ZERO);
    assert_eq!(node.channels.len(), 2, "one channel per part");
    let mut total = zeros(2);
    for c in &node.channels {
        for p in &c.components {
            total.add_scaled(C64::ONE, &p.value);
        }
    }
    assert!((total[(0, 1)].re - gamma.sqrt()).abs() < 1e-15);
    assert!((total[(0, 0)].re + gamma.sqrt() * g / delta).abs() < 1e-15);
    let d = node.decay(0);
    assert_eq!(d[(0, 1)], C64::ZERO);
    assert!((d[(0, 0)].re - gamma * g * g / (delta * delta)).abs() < 1e-17);
    assert!((d[(1, 1)].re - gamma).abs() < 1e-15);
    assert!((gen[3].im + 0.5 * gamma).abs() < 1e-15);
    assert!((gen[0].im + 0.5 * gamma * g * g / (delta * delta)).abs() < 1e-17);
}

/// `second_order`'s guarantees: each term's estimate 2ε/μ + (ε²/μ)·min(T, τ_mem) in the record; a term within the
/// target that costs work left unfolded, one beyond it folded.
#[test]
fn split_second_order_estimates_and_chooses() {
    let (g, delta) = (0.01, 2.0);
    let node = two_level(g, delta, 0.0);
    let mut split = split_of_two();
    split.folded.clear();
    let (memory, t) = (50.0, 1e4);
    second_order(&mut split, &node, memory, t);
    let estimate = 2.0 * g / delta + g * g / delta * memory;
    assert_eq!(split.record.terms.len(), 1);
    assert!((split.record.terms[0].1 - estimate).abs() < 1e-15);
    assert!(!split.record.terms[0].0);
    assert!(split.folded.is_empty());
    let node = two_level(10.0 * g, delta, 0.0);
    second_order(&mut split, &node, memory, t);
    assert!(split.record.terms[0].0);
    assert_eq!(split.folded, vec![0]);
    // A shorter run bounds the memory term: min(T, τ_mem).
    second_order(&mut split, &node, memory, 1.0);
    let short = 2.0 * 0.1 / delta + 0.01 / delta * 1.0;
    assert!((split.record.terms[0].1 - short).abs() < 1e-15);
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
        n: 2,
        beats: vec![Beat { coordinates: vec![0], value: 0.0 }],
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
        folded: vec![(0, vec![(0, 1), (1, 0)])],
        products: vec![(0, 0, 0)],
        dressings: vec![(0, 0, 0)],
        // S V: (0,1)(1,0) → (0,0), (1,0)(0,1) → (1,1); −V S: (0,1)(1,0) → (0,0), (1,0)(0,1) → (1,1).
        product_terms: vec![(0, 0, 2, 0.5), (3, 1, 1, 0.5), (0, 1, 1, -0.5), (3, 0, 2, -0.5)],
        dressing_terms: vec![(0, 1, 1)],
        between: vec![1, 2],
        parts: vec![0, 1],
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

/// `second_order_flat` reads the flat node as `second_order` reads the old one: the same estimate and choice.
#[test]
fn split_second_order_flat_matches() {
    let (g, delta) = (0.1, 2.0);
    let (mut node, _, _) = flat_two_level(g, delta, 0.0);
    node.finish_decay();
    let mut split = split_of_two();
    let (memory, t) = (50.0, 1e4);
    let (folded, _) = second_order_flat(&mut split, &node, memory, t);
    let estimate = 2.0 * g / delta + g * g / delta * memory;
    assert!((split.record.terms[0].1 - estimate).abs() < 1e-15);
    assert_eq!(folded, vec![0]);
}
