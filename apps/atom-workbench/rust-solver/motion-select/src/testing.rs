//! The tests' models and nodes (compiled with the tests only): a hand-made Λ-type node (`hand_node`), built by
//! `motion_model::Node::for_tests`, and a named minimal scene built into its reference and G (`models`), the one place
//! the tests make them.

use motion_atom::{Atom, Request, Scene, GROUND, STATES};
use motion_core::{Mat, C64};
use motion_model::{Channel, ChannelPart, Class, Model, Node, Retained, Tweezer};
use std::sync::Arc;

/// The hand node's states: 8 ground, 2 excited.
pub(crate) const N: usize = 10;

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

/// A channel from `from` to `to` of amplitude a on emission axis `axis`.
fn channel(from: usize, to: usize, a: f64, axis: usize) -> Channel {
    let mut value = Mat::zeros(N, N);
    value[(to, from)] = c(a, 0.0);
    Channel { class: 0, axis, components: vec![ChannelPart { slot: 0, value, gradient: [Mat::zeros(N, N), Mat::zeros(N, N), Mat::zeros(N, N)] }] }
}

/// A Λ-type node at rest at time t: ground 0..8 at energies 0.01·g, excited 8, 9 at −3 and −4 (rad/µs), driven
/// 0 ↔ 8 and 1 ↔ 9 at 0.5, 0.4; decays 8 → 0, 8 → 1, 9 → 1, 9 → 2 (1/√µs). The H blocks {0, 8}, {1, 9}, {2} … {7}.
/// The force: ∂_xH a small symmetric coupling of the first drive, so F_x is read; no folded state (the lift empty).
pub(crate) fn hand_node(t: f64) -> Node {
    let mut h = Mat::zeros(N, N);
    for g in 0..GROUND {
        h[(g, g)] = c(0.01 * g as f64, 0.0);
    }
    h[(8, 8)] = c(-3.0, 0.0);
    h[(9, 9)] = c(-4.0, 0.0);
    for &(a, b, w) in &[(0usize, 8usize, 0.5), (1, 9, 0.4)] {
        h[(a, b)] = c(w, 0.0);
        h[(b, a)] = c(w, 0.0);
    }
    let mut gx = Mat::zeros(N, N);
    gx[(0, 8)] = c(0.2, 0.0);
    gx[(8, 0)] = c(0.2, 0.0);
    let zero = Mat::zeros(N, N);
    let channels = vec![channel(8, 0, 1.0, 0), channel(8, 1, 0.6, 1), channel(9, 1, 0.9, 2), channel(9, 2, 0.5, 0)];
    // No folded state: the lift has no rows (its shown rows are P's own).
    let lift = Mat::zeros(0, N);
    Node::for_tests([0.0; 3], [0.0; 3], t, vec![0.0], vec![h], [vec![gx], vec![zero.clone()], vec![zero]], channels, hand_classes(), lift, motion_model::Making { lift: true, probes: motion_model::Probing::ALL })
}

/// The hand node's blocks and its reference ground counts per block.
pub(crate) fn hand_blocks() -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut blocks = vec![vec![0, 8], vec![1, 9]];
    for g in 2..GROUND {
        blocks.push(vec![g]);
    }
    let counts = blocks.iter().map(|b| b.iter().filter(|&&i| i < GROUND).count()).collect();
    (blocks, counts)
}

/// The hand node's one photon class.
pub(crate) fn hand_classes() -> Vec<Class> {
    vec![Class { wave_number: 8.0, spread: 0.0, absorbed: 0.0 }]
}

/// A builder of the named scene's models for a run of `duration` µs: any P, as the selection's `build` takes it.
pub(crate) fn builder(name: &str, duration: f64) -> impl Fn(&Retained) -> Result<Model, String> {
    let request: Request = motion_atom::testing::scene(name);
    request.validate().expect("a valid test scene");
    let (atom, _) = Atom::of(&request).expect("the atom");
    let atom = Arc::new(atom);
    let (scene, _) = Scene::of(&request, &atom).expect("the scene");
    let scene = Arc::new(scene);
    let (tweezer, _) = Tweezer::of(scene.clone(), atom.clone()).expect("the tweezer fold");
    let tweezer = Arc::new(tweezer);
    move |p: &Retained| {
        // τ_mem by the selection's own node frame (`paths::memory_at`), as the solve passes it.
        let memory = |node: &Node, blocks: &[Vec<usize>]| {
            crate::paths::memory_at(node, blocks, scene.hbar_over_mass())
        };
        Model::build(scene.clone(), atom.clone(), tweezer.clone(), p.clone(), None, duration, &memory).map(|(m, _)| m)
    }
}

/// The reference (all states) and G (the ground states) of the named scene, for a run of `duration` µs.
pub(crate) fn models(name: &str, duration: f64) -> (Model, Model) {
    let build = builder(name, duration);
    let all = Retained { states: (0..STATES).collect() };
    let ground = Retained { states: (0..GROUND).collect() };
    (build(&all).expect("the reference"), build(&ground).expect("G"))
}
