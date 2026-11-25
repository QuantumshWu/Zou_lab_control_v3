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

#[test]
#[ignore = "waits for motion-model::Model::build"]
fn a_replay_on_an_appended_table_keeps_the_old_windows_and_sums_the_new() {
    let model = model("tweezer-beam");
    let (tau, stops) = (0.1, [0.35, 1.0, 2.0]);
    let reads = windows();
    let original = trajectory().run(&model, tau, &stops, &reads);
    // Appended after the run's table: a window of the reading at 1.0 on axis 1, starting after the checkpoint used.
    let checkpoint = original.checkpoints.iter().filter(|c| c.t() < 0.6).last().unwrap();
    let mut appended = reads.clone();
    appended.windows.push(Window { at: 1.0, axis: 1, lower: 0.6 + 1e-9, upper: 1.4, origin: 1.0, degree: 2 });
    let (replayed, _) = trajectory().replay(&model, tau, checkpoint, 1.0, &appended);
    let at = original.readings.iter().find(|r| r.t == 1.0).unwrap();
    assert_eq!(replayed.windows[0], at.windows[0], "the original window bit for bit");
    assert_eq!((replayed.rows.clone(), replayed.r, replayed.kappa), (at.rows.clone(), at.r, at.kappa));
    let direct = trajectory().run(&model, tau, &stops, &appended);
    let direct_at = direct.readings.iter().find(|r| r.t == 1.0).unwrap();
    assert!(replayed.windows[1].is_some());
    assert_eq!(replayed.windows[1], direct_at.windows[1], "the appended window as a direct run sums it");
}

#[test]
#[ignore = "waits for motion-model::Model::build"]
fn state_at_is_the_direct_run_s_state_bit_for_bit() {
    let model = model("tweezer-beam");
    let tau = 0.1;
    // A coarse lattice replays to 0.7; a run checkpointing every step holds the state there as it ran.
    let coarse = trajectory().run(&model, tau, &[2.0], &Reads::default());
    let fine = Trajectory { spacing: tau, ..trajectory() }.run(&model, tau, &[2.0], &Reads::default());
    let direct = fine.checkpoints.iter().find(|c| (c.t() - 0.7).abs() < 1e-9).expect("a checkpoint at 0.7");
    let (state, _) = trajectory().state_at(&model, &coarse, direct.t()).unwrap();
    assert_eq!(&state, &direct.state);
    // Inside a step: the bystander's state, the same from any checkpoint before it.
    let (a, _) = trajectory().state_at(&model, &coarse, 0.75).unwrap();
    let (b, _) = Trajectory { spacing: tau, ..trajectory() }.state_at(&model, &fine, 0.75).unwrap();
    assert_eq!(a, b);
    let s: f64 = a.unnormalized().iter().map(|c| c.norm_sqr()).sum();
    assert!((s.ln() - a.log_norm).abs() < 1e-12);
}
