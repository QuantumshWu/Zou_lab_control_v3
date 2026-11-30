use super::*;
use crate::testkit::{outcome, trajectory};
use motion_atom::Trap;
use motion_step::Fate;

#[test]
fn ground_block_keeps_the_coherences_and_normalizes() {
    // ψ = (a, b·i, 0, ..., c) on 10 states: the ground block a·a*, a·(bi)*, ... over |a|² + |b|².
    let mut psi = vec![C64::ZERO; 10];
    psi[0] = C64::real(0.6);
    psi[1] = C64::new(0.0, 0.3);
    psi[9] = C64::real(0.742_6);
    let g = ground_block(&psi).unwrap();
    assert_eq!(g.len(), GROUND * GROUND);
    let trace: f64 = (0..GROUND).map(|i| g[i * GROUND + i].re).sum();
    assert!((trace - 1.0).abs() < 1e-15);
    let w = 0.36 + 0.09;
    assert!((g[0].re - 0.36 / w).abs() < 1e-15);
    assert!(g[1].re.abs() < 1e-15 && (g[1].im + 0.18 / w).abs() < 1e-15, "a·(0.3i)* = −0.18i");
    assert_eq!(g[GROUND], g[1].conj());
    assert!(ground_block(&vec![C64::ZERO; 4]).is_err());
    assert!(ground_block(&vec![C64::ZERO; 10]).is_err());
}

#[test]
fn floors_from_the_photons_and_the_shortest_window() {
    let trap = Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [2.0, 1.0, 0.5] };
    let s = Schedule::new(&[0.0, 10.0], &trap, 1e-3);
    let runs = vec![(trajectory(0, s.end), outcome(Fate::Held, vec![], 0.0, 4, 100.0))];
    let f = floors(&runs, &s, 1e-3);
    assert_eq!(f.half_width, std::f64::consts::PI / 2.0);
    assert_eq!(f.t_sc, Scales::of(Some(25.0), [2.0, 1.0, 0.5], 1e-3).t_sc);
    let none = floors(&[(trajectory(0, s.end), outcome(Fate::Held, vec![], 0.0, 0, 0.0))], &s, 1e-3);
    assert_eq!(none.t_sc, 0.0);
}

/// The first rung's price on a hand-made scene (`two-level-rest`, 2 µs): G's own walks priced on G and on the chain's
/// next model -- finite, positive, every walked state stepping (the atom held: no share), the same price twice.
#[test]
fn first_rung_price_on_a_small_scene() {
    use crate::runs::Runner;
    use crate::setup::Setup;
    use motion_core::units::SEED;
    use motion_model::{Model, Node, Retained};
    use motion_select::Chain;
    let mut request = motion_atom::testing::scene("two-level-rest");
    request.times_us = vec![0.0, 1.0, 2.0];
    let (setup, _) = Setup::of(&request).unwrap();
    let memory = |node: &Node, blocks: &[Vec<usize>]| crate::memory(node, blocks, setup.hbar_over_mass);
    let build = |p: &Retained| Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), p.clone(), None, 2.0, &memory).unwrap().0;
    let chain = Chain::of(&setup.atom);
    let g = build(&chain.models[0]);
    let (reported, _) = setup.reported(&g).unwrap();
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = crate::scout::ladder_of(&setup, &schedule).unwrap();
    let runner = Runner::new(&setup, &schedule, SEED, 2.0 * ladder.rungs[ladder.first]);
    let (runs, _) = runner.run(&g, &[0, 8], ladder.rungs[ladder.first], crate::runs::Ask { points: &[], states: true });
    let walked = motion_model::Walked::reduce(runs.iter().map(|(_, o)| &o.walked));
    let walks = Replays { runner: &runner, model: &g, before: None, ladder: &ladder, runs: &runs, walked: &walked, cache: Default::default() };
    let below = |p: Price| match p {
        Price::Below { per_us, share, work } => (per_us, share, work),
        Price::Above { .. } => panic!("an uncapped price is below"),
    };
    let (price, share, work) = below(walks.price(&g, f64::INFINITY).unwrap());
    assert!(price.is_finite() && price > 0.0 && work.0 > 0.0, "{price} {work:?}");
    assert_eq!(share, 0.0);
    assert_eq!(below(walks.price(&g, f64::INFINITY).unwrap()).0, price, "bit-for-bit the same");
    // Capped: a cap above the price prices to the end alike; a cap below it stops, past the cap.
    assert_eq!(below(walks.price(&g, 2.0 * price).unwrap()).0, price);
    match walks.price(&g, 0.5 * price).unwrap() {
        Price::Above { work: spent } => assert!(spent.0 > 0.0 && spent.0 <= work.0),
        Price::Below { .. } => panic!("a cap below the price is passed"),
    }
    if chain.models.len() > 1 {
        let next = build(&chain.models[1]);
        let (p, s, _) = below(walks.price(&next, f64::INFINITY).unwrap());
        assert!(p.is_finite() && p > 0.0 && (0.0..=1.0).contains(&s), "{p} {s}");
    }
}
