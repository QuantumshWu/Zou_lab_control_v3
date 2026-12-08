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
/// 1 → 0 laid with an empty element (0, 0) beside it, one component per column's part; the split's targets laid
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
        waves: vec![[0.0; 3]; 2],
        mirror: Vec::new(),
        hbar_over_mass: 0.0,
        products: vec![(0, 0, 0)],
        // S V: (0,1)(1,0) → (0,0), (1,0)(0,1) → (1,1); −V S: (0,1)(1,0) → (0,0), (1,0)(0,1) → (1,1).
        product_terms: vec![(0, 0, 2, 0.5), (1, 1, 1, 0.5), (0, 1, 1, -0.5), (1, 0, 2, -0.5)],
        product_adds: vec![(0, 0, false), (3, 1, false)],
        crowd: [2, 1],
        turned: 0,
        plain_diffusion: false,
        between: vec![1, 2],
        // G = L†L on (1, 1) alone; N(1, 1) = G(1, 1), N(1, 0) = −G(1, 1)·S(1, 0); Γ′(1, 1) = N(1, 1),
        // Γ′(0, 0) = −conj(S(1, 0))·N(1, 0).
        matrix: super::MatrixDecay { g_len: 1, n_len: 2, g_runs: vec![(0, 0), (u32::MAX, 1)], g_pairs: vec![(1, 1)], g_mirrors: vec![], n_copies: vec![(0, 0)], n_terms: vec![(1, 0, 1)], f_copies: vec![(3, 0)], f_terms: vec![(0, 1, 1)], targets: vec![0, 3], mirrors: vec![] },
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
    split_into_flat(&split, &layout, &mut node, [[delta, 0.2], [gamma.sqrt(), 0.0]]);
    let gen = node.generator(0).to_vec();
    assert_eq!(gen[1], C64::ZERO);
    assert_eq!(gen[2], C64::ZERO);
    let shift = g * g / delta;
    assert!((gen[0].re + shift).abs() < 1e-15, "{:?}", gen[0]);
    assert!((gen[3].re - (delta + shift)).abs() < 1e-15, "{:?}", gen[3]);
    let expected = -2.0 * g * (0.1 * g) / delta + g * g * 0.2 / (delta * delta);
    assert!((node.gradient(0, 0)[0].re - expected).abs() < 1e-15, "{} vs {expected}", node.gradient(0, 0)[0].re);
    assert_eq!(node.gradient(0, 0)[1], C64::ZERO);
    // The channel stays L; the node carries S for its readers (L′ = L(1 − S) on the state).
    let (_, l0, _) = node.component(0, 0);
    let (_, l1, _) = node.component(0, 1);
    assert!((l1[0].re - gamma.sqrt()).abs() < 1e-15 && l0[0] == C64::ZERO);
    let (s, _) = node.split_s().expect("a split node carries S");
    assert!((s[1].re - g / delta).abs() < 1e-15);
    let dressed = node.dressed_components(&split.layout.folded);
    assert!(dressed.iter().flatten().any(|&(b, a, v)| (b, a) == (0, 0) && (v.re + gamma.sqrt() * g / delta).abs() < 1e-15));
    let d = node.decay(0);
    assert_eq!(d[1], C64::ZERO);
    assert!((d[0].re - gamma * g * g / (delta * delta)).abs() < 1e-17);
    assert!((d[3].re - gamma).abs() < 1e-15);
    assert!((gen[3].im + 0.5 * gamma).abs() < 1e-15);
    assert!((gen[0].im + 0.5 * gamma * g * g / (delta * delta)).abs() < 1e-17);
}

/// `split_into_flat` carries the node's deviation through S (`carry_deviation`): on the two-level node, with
/// δ_H = x·Δ (most_H = Δ, the maker's), δ_L = x·√γ and |δS| = (δ_H + 2(g/Δ)δ_H)/(Δ − 2δ_H), the dressing's value move
/// over √γ is the larger, x_pop′ = x + x·g/Δ + |δS|(1 + x); x_T′ adds the products' gradient move over most_G = 0.2
/// where larger (∇S = 0 here: ∇V = 0.1g and ∇d₁ = 0.2 cancel at Δ = 2; |∇V| = 0.1g; the jumps have no gradient,
/// most_∇L = 0); a node without deviation keeps none.
#[test]
fn split_into_flat_carries_the_deviation_through_s() {
    let (g, delta, gamma, x) = (0.01, 2.0, 0.3, 1e-3);
    let (mut node, layout, split) = flat_two_level(g, delta, gamma);
    node.deviation = [x, x];
    split_into_flat(&split, &layout, &mut node, [[delta, 0.2], [gamma.sqrt(), 0.0]]);
    let dh = x * delta;
    let ds = (dh + 2.0 * (g / delta) * dh) / (delta - 2.0 * dh);
    let expected = x + x * g / delta + ds * (1.0 + x);
    assert!((node.deviation[0] - expected).abs() < 1e-15 * expected, "{:?} vs {expected}", node.deviation);
    let (s, dg, most_g) = (g / delta, x * 0.2, 0.2);
    let dgs = (dg + 2.0 * (s + ds) * dg + 2.0 * ds * most_g) / (delta - 2.0 * dh);
    let gradient = (dgs * g + dgs * dh + ds * 0.1 * g + (s + ds) * dg) / most_g;
    let expected_t = x + (expected - x).max(gradient);
    assert!((node.deviation[1] - expected_t).abs() < 1e-14 * expected_t, "{:?} vs {expected_t}", node.deviation);
    let (mut none, layout, split) = flat_two_level(g, delta, gamma);
    split_into_flat(&split, &layout, &mut none, [[delta, 0.2], [gamma.sqrt(), 0.0]]);
    assert_eq!(none.deviation, [0.0; 2]);
}

/// `split_into_flat` reads the deviation against the maker's `most`, not the node's largest element (a table node
/// reads it before the frame's exact diagonal): with x = 0.5 on most_H = 0.1 the move is finite, δ_H = 0.05 < Δ/2,
/// where the node's own largest (Δ) would close the denominator (δ_H = Δ/2).
#[test]
fn split_into_flat_carries_on_the_makers_most() {
    let (g, delta, gamma, x, most_h) = (0.01, 2.0, 0.3, 0.5, 0.1);
    let (mut node, layout, split) = flat_two_level(g, delta, gamma);
    node.deviation = [x, x];
    split_into_flat(&split, &layout, &mut node, [[most_h, 0.2], [gamma.sqrt(), 0.0]]);
    let dh = x * most_h;
    let ds = (dh + 2.0 * (g / delta) * dh) / (delta - 2.0 * dh);
    let products = (ds * g + (g / delta) * dh + ds * dh) / most_h;
    let dressing = x * g / delta + ds * (1.0 + x);
    let expected = x + products.max(dressing);
    assert!(node.deviation[0].is_finite());
    assert!((node.deviation[0] - expected).abs() < 1e-14 * expected, "{:?} vs {expected}", node.deviation);
}

/// `split_into_flat` divides in the step's frame and carries the motion (module `split` documentation): with the node
/// at velocity v = (ħ/m)κ along x and the entry (1, 0)'s wave q, its denominator Δ + q·v; S = S⁰ + i(v·∇S⁰)/den with
/// ∇S⁰ by the quotient rule (∇V = 0.1g, ∇d₁ = 0.2 along x); the node's S reads it.
#[test]
fn split_into_flat_takes_the_step_frame_and_the_motion() {
    let (g, delta, gamma) = (0.01, 2.0, 0.3);
    let (hm, kappa, q) = (0.01, 30.0, 4.0);
    let (mut node, layout, mut split) = flat_two_level(g, delta, gamma);
    split.layout.hbar_over_mass = hm;
    split.layout.waves = vec![[-q, 0.0, 0.0], [q, 0.0, 0.0]];
    node.kappa = [kappa, 0.0, 0.0];
    split_into_flat(&split, &layout, &mut node, [[delta, 0.2], [gamma.sqrt(), 0.0]]);
    let v = hm * kappa;
    let den = delta + q * v;
    let s0 = g / den;
    let along = v * (0.1 * g - s0 * 0.2) / den;
    let s = C64::new(s0, along / den);
    let got = node.split_s().expect("a split node carries S").0[1];
    assert!((got - s).abs() < 1e-17, "{got:?} vs {s:?}");
    assert!(along / den != 0.0);
}

/// `Lattice`: the integer span of the vectors added, whatever their order -- a multiple or a sum is in, a half or a
/// vector off the span is not; two vectors with a common divisor give the gcd's lattice.
#[test]
fn split_lattice_is_the_integer_span() {
    let mut l = Lattice::default();
    assert!(!l.contains(&[1, 0]) && l.contains(&[0, 0]));
    l.add(&[4, 2]);
    l.add(&[6, 0]);
    for v in [[4, 2], [6, 0], [2, -2], [10, 2], [-8, -4], [12, 0], [0, 6]] {
        assert!(l.contains(&v), "{v:?}");
    }
    for v in [[2, 1], [3, 0], [1, 0], [0, 2], [0, 3]] {
        assert!(!l.contains(&v), "{v:?}");
    }
    let mut other = Lattice::default();
    other.add(&[6, 0]);
    other.add(&[4, 2]);
    for v in [[2, -2], [0, 6], [2, 1], [0, 2]] {
        assert_eq!(l.contains(&v), other.contains(&v), "{v:?}");
    }
}

/// `Groups`: a ladder joined by one beat puts its states at offsets a whole number of beats apart, so the element two
/// rungs apart on twice the beat is inside and the same pair on the beat itself is not; a chain closed with a net beat
/// puts that beat in the group's lattice; joining in another order gives the same answers.
#[test]
fn split_groups_carry_the_beat_offsets() {
    let b = [1_i64, 0];
    let two = [2_i64, 0];
    let other = [0_i64, 1];
    let mut g = Groups::single(4, 2);
    g.join(1, 0, &b);
    g.join(2, 1, &b);
    assert!(g.inside(2, 0, &two) && !g.inside(2, 0, &b) && !g.inside(2, 0, &[0, 0]) && !g.inside(0, 2, &two));
    assert!(g.inside(0, 2, &[-2, 0]) && !g.inside(3, 0, &b));
    let mut h = Groups::single(4, 2);
    h.join(2, 1, &b);
    h.join(1, 0, &b);
    for (a, c, v) in [(2, 0, two), (2, 0, b), (1, 0, b), (0, 1, b), (2, 1, other)] {
        assert_eq!(g.inside(a, c, &v), h.inside(a, c, &v), "({a}, {c}) on {v:?}");
    }
    // The chain 0 → 1 → 2 → 0 closed on `other`: its net beat 2·b + other joins the lattice.
    g.join(0, 2, &other);
    assert!(g.inside(0, 2, &other) && g.inside(0, 0, &[2, 1]) && g.inside(1, 1, &[-4, -2]) && !g.inside(0, 0, &b));
    // Two groups with lattices joined keep both.
    let mut k = Groups::single(3, 2);
    k.join(0, 0, &two);
    k.join(1, 1, &other);
    k.join(1, 0, &b);
    assert!(k.inside(0, 0, &[2, 1]) && k.inside(1, 0, &[3, 0]) && !k.inside(1, 0, &[2, 0]));
}

/// A turning element of one group's states folded (the rule's element on a beat that is apart): two states of one
/// part at one energy, H = g|0⟩⟨1|e^{−iΩt} + h.c. on the beats ±Ω. In the frame that turns state 1 this is a static
/// coupling g with state 1 at Ω, so the second order is −g²/Ω on state 0 and +g²/Ω on state 1, on the rest slot;
/// nothing is left on the turning slots.
#[test]
fn split_into_flat_folds_a_turning_element_within_a_part() {
    use crate::node::flat::{Node as Flat, NodeLayout};
    use crate::structure::Beat;
    let (g, omega) = (0.02, 5.0);
    let beat = |c: i32| Beat { coordinates: vec![c], value: c as f64 * omega, wave: [0.0; 3] };
    let layout = std::sync::Arc::new(NodeLayout {
        uid: Default::default(),
        n: 2,
        beats: vec![beat(0), beat(1), beat(-1)],
        classes: Vec::new(),
        jump_len: 0,
        decay_pairs: Vec::new(),
        n_q: 0,
        patterns: Vec::new(),
        clears: (0..48).collect(),
    });
    let mut node = Flat::template(&layout);
    node.start([0.0; 3], [0.0; 3], 0.0, crate::node::flat::Making::default());
    node.elements[4 + 1] = C64::real(g);
    node.elements[8 + 2] = C64::real(g);
    let mut split = Split { split: true, parts: vec![vec![vec![0, 1]]], part: vec![0, 0], ..Split::default() };
    split.layout = SplitLayout {
        uid: Default::default(),
        folded: vec![(1, vec![(0, 1)]), (2, vec![(1, 0)])],
        waves: vec![[0.0; 3]; 2],
        mirror: Vec::new(),
        hbar_over_mass: 0.0,
        products: vec![(0, 1, 0), (1, 0, 0)],
        product_terms: vec![(0, 0, 10, 0.5), (1, 0, 10, -0.5), (1, 1, 5, 0.5), (0, 1, 5, -0.5)],
        product_adds: vec![(0, 0, false), (3, 1, false)],
        crowd: [2, 0],
        turned: 0,
        plain_diffusion: false,
        between: vec![5, 10],
        matrix: Default::default(),
    };
    split_into_flat(&split, &layout, &mut node, [[1.0, 0.0], [0.0, 0.0]]);
    let rest = node.generator(0).to_vec();
    let shift = g * g / omega;
    assert!((rest[0].re + shift).abs() < 1e-18 && (rest[3].re - shift).abs() < 1e-18, "{:?} {:?}", rest[0], rest[3]);
    assert!(rest[1] == C64::ZERO && rest[2] == C64::ZERO);
    assert!(node.generator(1).iter().chain(node.generator(2)).all(|z| *z == C64::ZERO));
}

/// The small elements' candidates and their taking (the rule's first step): an element with its Hermitian partner on
/// the opposite beat, its Y their sizes' sum, by Y ascending; taken, they leave the folded list for the zeroed one and
/// a slot left without folded elements is no folded slot.
#[test]
fn split_small_candidates_pair_the_hermitian_partner() {
    use crate::structure::Beat;
    let beat = |c: i32| Beat { coordinates: vec![c], value: c as f64, wave: [0.0; 3] };
    let beats = [beat(0), beat(1), beat(-1)];
    let mut split = Split { split: true, part: vec![0, 1, 1], ..Split::default() };
    split.cells = [(0, vec![(0, 1), (1, 0)]), (1, vec![(0, 2), (1, 2)]), (2, vec![(2, 0)])].into_iter().collect();
    split.sizes = [(0, vec![0.5, 0.5]), (1, vec![0.25e-9, 1e-9]), (2, vec![0.5e-9])].into_iter().collect();
    let c = split.small_candidates(&beats);
    assert_eq!(c.len(), 3);
    assert!(c[0].0 == vec![(1, 0, 2), (2, 2, 0)] && (c[0].1 - 0.75e-9).abs() < 1e-20);
    assert_eq!(c[1], (vec![(1, 1, 2)], 1e-9));
    assert_eq!(c[2], (vec![(0, 0, 1), (0, 1, 0)], 1.0));
    split.take_small(&c[0].0);
    assert_eq!(split.cells.keys().copied().collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!((split.cells[&1].clone(), split.sizes[&1].clone()), (vec![(1, 2)], vec![1e-9]));
    assert_eq!(split.small, [(1, vec![(0, 2)]), (2, vec![(2, 0)])].into_iter().collect());
    assert_eq!((split.record.folded, split.record.within), (2, 1));
}

/// The diffusion read on L alone books L·S as a deviation of the jump elements: per element at most `crowd` terms of
/// (|L| + δ_L)(|S| + |δS|), gradients by the product rule, each over the size its kind is read against, the larger.
#[test]
fn split_plain_diffusion_books_l_times_s() {
    let m = super::flat::largest_of(1e-3, 2e-3, 4e-3, 6e-3);
    // exact node (x = 0): values 3·1e-3 (ds counted in s_ds), gradients 3·(1e-3·… ) below
    let x = super::flat::plain_diffusion_deviation(3, &m, [[9.0, 9.0], [2.0, 0.5]], [0.0, 0.0]);
    let (value, gradient) = (3.0 * 2.0 * 4e-3 / 2.0, 3.0 * (0.5 * 4e-3 + 2.0 * 6e-3) / 0.5);
    assert!((x - gradient).abs() < 1e-15 && gradient > value, "{x} {value} {gradient}");
    // a table node's own deviation widens |L| and |∇L|
    let y = super::flat::plain_diffusion_deviation(3, &m, [[9.0, 9.0], [2.0, 0.5]], [0.1, 0.2]);
    assert!((y - 3.0 * (0.5 * 1.2 * 4e-3 + 2.0 * 1.1 * 6e-3) / 0.5).abs() < 1e-15, "{y}");
    // nothing folded: nothing booked; a move with nothing to be read against is no number of any size
    assert_eq!(super::flat::plain_diffusion_deviation(3, &super::flat::largest_of(0.0, 0.0, 0.0, 0.0), [[9.0, 9.0], [2.0, 0.5]], [0.0, 0.0]), 0.0);
    assert!(super::flat::plain_diffusion_deviation(3, &m, [[9.0, 9.0], [2.0, 0.0]], [0.0, 0.0]).is_infinite());
}
