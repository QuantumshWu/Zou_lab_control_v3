use super::*;
use motion_atom::{testing, Atom, Scene};
use motion_model::{Retained, Tweezer};
use std::sync::Arc;

/// The all-ground model of a named test scene (G: every ground state), with no selection yet.
fn model(name: &str) -> Model {
    let request = testing::scene(name);
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let p = Retained { states: (0..GROUND).collect() };
    let samples = [[0.1, 0.1, 0.1], [-0.1, 0.1, 0.1], [0.1, -0.1, 0.1], [0.1, 0.1, -0.1]];
    Model::build(scene, atom, tweezer, p, &samples, None, &|_| 0.0).unwrap().0
}

fn trajectory() -> Trajectory {
    Trajectory {
        start: Start { trajectory: 3, state: 4, r: [0.05, -0.02, 0.1], kappa: [1.0, -2.0, 0.5] },
        seed: 17,
        lattice: 0.4,
        end: 2.0,
        spacing: 0.5,
    }
}

fn windows() -> Reads {
    Reads { windows: vec![Window { at: 1.0, axis: 0, lower: 0.5, upper: 1.5, origin: 1.0, degree: 3 }] }
}

#[test]
#[ignore = "waits for motion-model::Model::build"]
fn two_runs_are_bit_for_bit_the_same() {
    let model = model("tweezer-beam");
    let (a, b) = (trajectory().run(&model, 0.1, &[0.35, 1.0, 2.0], &windows()), trajectory().run(&model, 0.1, &[0.35, 1.0, 2.0], &windows()));
    assert_eq!(a, b);
    assert_eq!(a.readings.len(), 3);
}

#[test]
#[ignore = "waits for motion-model::Model::build"]
fn readings_are_bystanders_and_replays_are_bit_equal() {
    let model = model("tweezer-beam");
    let reads = windows();
    let with = trajectory().run(&model, 0.1, &[0.35, 1.0, 2.0], &reads);
    let without = trajectory().run(&model, 0.1, &[2.0], &reads);
    assert_eq!(with.readings.last().unwrap(), without.readings.last().unwrap());
    let at = with.readings.iter().find(|r| r.t == 1.0).unwrap();
    let checkpoint = with.checkpoints.iter().filter(|c| c.t() < 1.0).last().unwrap();
    let (replayed, _) = trajectory().replay(&model, 0.1, checkpoint, 1.0, &reads);
    assert_eq!((replayed.rows.clone(), replayed.r, replayed.kappa), (at.rows.clone(), at.r, at.kappa));
}
