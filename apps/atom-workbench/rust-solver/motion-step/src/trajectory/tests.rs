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
    Model::build(scene, atom, tweezer, p, None, 2.0, &|_, _| 0.0).unwrap().0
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
    Reads { windows: vec![Window { at: 1.0, axis: 0, lower: 0.5, upper: 1.5, degree: 3 }] }
}

#[test]
fn two_runs_are_bit_for_bit_the_same() {
    let model = model("tweezer-beam");
    let (a, b) = (trajectory().run(&model, 0.1, &[0.35, 1.0, 2.0], &windows()), trajectory().run(&model, 0.1, &[0.35, 1.0, 2.0], &windows()));
    assert_eq!(a, b);
    assert_eq!(a.readings.len(), 3);
}

/// A reading is a bystander (`14_step.md` §9; AUDIT2_flow_measured §9.2): the same trajectory read at more times, with
/// more windows, is the same trajectory bit for bit -- its states, jumps, deviation, walked nodes, fate, and its readings
/// and windows at the times both read (the windows are the running sums' differences, the same whatever else the table
/// holds) -- on point folds and on tables.
#[test]
fn the_readings_change_no_trajectory() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, 30.0, &|_, _| 0.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 40.0 * tau;
    let trajectory = Trajectory { start: Start { trajectory: 3, state: 4, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end, spacing: 4.0 * tau };
    let few = [5.0, 10.0, end];
    let mut many: Vec<f64> = (1..80).map(|m| m as f64 * 0.25).filter(|&t| t < end).chain(few).collect();
    many.sort_by(f64::total_cmp);
    many.dedup();
    let table = |at: &[f64]| Reads { windows: at.iter().flat_map(|&t| (0..3).map(move |axis| Window { at: t, axis, lower: (t - 2.0).max(0.0), upper: (t + 2.0).min(end), degree: 5 })).collect() };
    for tabled in [false, true] {
        if tabled {
            let first = trajectory.run(&model, tau, &[end], &Reads::default());
            model.buy(&first.walked).unwrap();
        }
        let a = trajectory.run(&model, tau, &few, &table(&few));
        let b = trajectory.run(&model, tau, &many, &table(&many));
        assert!(a.jumps > 0, "jumps to read through");
        let states = |o: &Outcome| o.checkpoints.iter().map(|c| c.state.clone()).collect::<Vec<_>>();
        assert_eq!(states(&a), states(&b), "tabled {tabled}: the states on the lattice");
        assert_eq!((a.jumps, a.photon_k2, a.deviation, a.fast_account, &a.walked, &a.fate, a.steps), (b.jumps, b.photon_k2, b.deviation, b.fast_account, &b.walked, &b.fate, b.steps));
        for r in &a.readings {
            let other = b.readings.iter().find(|x| x.t == r.t).expect("read at both");
            assert_eq!(r, other, "tabled {tabled}: the reading at {}", r.t);
        }
    }
}

#[test]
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


#[test]
fn a_run_with_jumps_replays_bit_for_bit() {
    // 14 §5, §9; judgement round 12: the jump search integrates the law piece by piece from its known points and the
    // sums take the chain's points; a replay from a coarse lattice's checkpoint after several jumps is the fine run's
    // state bit for bit (PGC 3D's all-ground model on point folds, 60 steps of 0.474 µs).
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let (model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, 30.0, &|_, _| 0.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 60.0 * tau;
    let coarse = Trajectory { start: Start { trajectory: 3, state: 4, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end, spacing: 16.0 * tau };
    let fine = Trajectory { spacing: tau, ..coarse.clone() };
    let (a, b) = (coarse.run(&model, tau, &[end], &Reads::default()), fine.run(&model, tau, &[end], &Reads::default()));
    assert!(a.jumps >= 3, "{} jumps", a.jumps);
    assert_eq!((a.jumps, &a.readings), (b.jumps, &b.readings));
    let direct = b.checkpoints.iter().rev().find(|c| c.t() < end - 1e-9).expect("a checkpoint");
    let (state, _) = coarse.state_at(&model, &a, direct.t()).unwrap();
    assert!(state.jumps >= 3);
    assert_eq!(&state, &direct.state);
}

/// A native request of the old engine's reference folder (`motion/refs/requests`), read as the old stepcost reads it.
fn native(file: &str) -> motion_atom::Request {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests").join(file);
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    line["options"]["device"] = serde_json::json!("cpu");
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    motion_atom::Request::from_native(&line).unwrap()
}

/// One trajectory's run on `model` with every section's time.
#[cfg(feature = "prof")]
fn profile_run(model: &Model, start: Start, tau: f64, end: f64) {
    crate::prof::take();
    let trajectory = Trajectory { start, seed: 1, lattice: 2.0 * tau, end, spacing: 0.5 };
    let t = std::time::Instant::now();
    let outcome = trajectory.run(model, tau, &[end], &Reads::default());
    let total = t.elapsed().as_secs_f64();
    eprintln!("run {total:.3} s, {} steps ({:.1} µs a step), {} jumps, fate {:?}, work {:.3e} ({:.3e} a step)", outcome.steps, total / outcome.steps as f64 * 1e6, outcome.jumps, outcome.fate, outcome.work.0, outcome.work.0 / outcome.steps as f64);
    let mut table = crate::prof::take();
    table.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, s, calls) in table {
        eprintln!("{name:42} {:9.2} ms  {:6.1} %  {calls:8} calls  {:8.1} µs/call", s * 1e3, 100.0 * s / total, s / calls as f64 * 1e6);
    }
}

/// PGC 3D's request on its all-ground model, 3 µs at the old table's τ = 0.474 µs.
#[cfg(feature = "prof")]
#[test]
#[ignore = "profile: run by name with --features prof"]
fn profile_pgc3d() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let t = std::time::Instant::now();
    let (model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, 3.0, &|_, _| 0.0).unwrap();
    eprintln!("model {:.3} s, explicit {}", t.elapsed().as_secs_f64(), model.is_explicit());
    profile_run(&model, Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, 0.4741346189956611, 3.0);
}

/// The explicit model of two-level-rest (P: every ground state and the cluster of F′ = 3, the seven states), one
/// trajectory over 10 µs at τ = 0.078 µs, every section's time (`prof`). Run alone, pinned, single-threaded.
#[cfg(feature = "prof")]
#[test]
#[ignore = "profile: run by name with --features prof"]
fn profile_an_explicit_step() {
    let request = testing::scene("two-level-rest");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    // The excited state and ground state the probe (the co-rotating coupling of beam 1) joins most strongly.
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let probe = scene.couplings().iter().find(|c| c.beam != request.trap_beam && !c.counter).unwrap();
    let e = (GROUND..32).max_by(|&a, &b| probe.matrix[(a, g)].abs().total_cmp(&probe.matrix[(b, g)].abs())).unwrap();
    eprintln!("probe beam {}: excited {e}, ground {g}", probe.beam);
    let cluster = atom.clusters.iter().find(|c| c.states.contains(&e)).unwrap();
    let mut states: Vec<usize> = (0..GROUND).collect();
    states.extend(&cluster.states);
    states.sort();
    let t = std::time::Instant::now();
    let (model, _) = Model::build(scene, atom, tweezer, Retained { states }, None, 10.0, &|_, _| 0.0).unwrap();
    eprintln!("model {:.3} s, explicit {}", t.elapsed().as_secs_f64(), model.is_explicit());
    let node = model.node([0.01, 0.0, 0.0], [0.1, 0.0, 0.0], 0.0, motion_model::Making::default()).unwrap();
    let n = node.dimension();
    eprintln!("n {n}, beats {:?}", node.beats());
    eprintln!("diag {:?}", (0..n).map(|p| node.generator(0)[p * n + p]).map(|c| (c.re, c.im)).collect::<Vec<_>>());
    crate::prof::take();
    let trajectory = Trajectory { start: Start { trajectory: 0, state: g, r: [0.01, 0.0, 0.0], kappa: [0.1, 0.0, 0.0] }, seed: 1, lattice: 0.156, end: 10.0, spacing: 0.5 };
    let t = std::time::Instant::now();
    let outcome = trajectory.run(&model, 0.078, &[10.0], &Reads::default());
    let total = t.elapsed().as_secs_f64();
    eprintln!("run {total:.3} s, {} steps, {} jumps, fate {:?}, work {:.3e}", outcome.steps, outcome.jumps, outcome.fate, outcome.work.0);
    let mut table = crate::prof::take();
    table.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, s, calls) in table {
        eprintln!("{name:42} {:9.2} ms  {:6.1} %  {calls:8} calls  {:8.1} µs/call", s * 1e3, 100.0 * s / total, s / calls as f64 * 1e6);
    }
}

/// R1_TWEEZER (the tweezer alone) on its all-ground model: one trajectory at the scout's first rung τ = 520.96 µs
/// over the run's 20 µs, and at τ = 0.5 µs.
#[cfg(feature = "prof")]
#[test]
#[ignore = "profile: run by name with --features prof"]
fn profile_r1_tweezer() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/scenes/R1_TWEEZER.json");
    let line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let request = motion_atom::Request::from_native(&line).unwrap();
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let (model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, 20.0, &|_, _| 0.0).unwrap();
    let start = Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] };
    profile_run(&model, start, 0.5, 20.0);
    profile_run(&model, start, 520.9571372219456, 20.0);
    profile_run(&model, start, 0.0390625, 20.0);
}

#[test]
fn every_stop_on_a_step_end_has_its_reading() {
    // τ = 1/24 µs (no binary fraction): the stops m·2τ computed apart from the steps' accumulated time.
    let model = model("tweezer-beam");
    let tau = 1.0 / 24.0;
    let stops: Vec<f64> = (1..=24).map(|m| (2 * m) as f64 / 24.0).collect();
    let outcome = trajectory().run(&model, tau, &stops, &Reads::default());
    assert_eq!(outcome.fate, Fate::Held);
    let times: Vec<f64> = outcome.readings.iter().map(|r| r.t).collect();
    assert_eq!(times, stops);
}

#[test]
fn the_least_intensity_is_the_walked_nodes_least() {
    let model = model("tweezer-beam");
    let start = trajectory().start;
    let outcome = trajectory().run(&model, 0.1, &[2.0], &Reads::default());
    let (at_start, _) = model.scene().light().intensity_share(&start.r);
    let least = outcome.walked.least_s;
    assert!(least > 0.0 && least <= 1.0, "{least}");
    // The first node is a half step from the start: the least is near the start's share or below it.
    assert!(least <= at_start + 0.05, "{least} {at_start}");
}

#[test]
fn a_probe_step_is_the_run_s_first_step() {
    let model = model("tweezer-beam");
    let t = trajectory();
    let p = model.retained().states.iter().position(|&s| s == t.start.state).unwrap();
    let mut psi = vec![motion_core::C64::ZERO; model.retained().states.len()];
    psi[p] = motion_core::C64::ONE;
    let state = State { t: 0.0, r: t.start.r, kappa: t.start.kappa, psi, jumps: 0, log_norm: 0.0, cut: None, pending: [[0.0; 3]; 3] };
    let Probe::Priced { length, work, jump_power: power } = probe_step(&model, &state, 0.1, t.seed, t.start.trajectory, t.lattice, f64::INFINITY).unwrap() else { panic!("priced") };
    assert_eq!(length, 0.1);
    assert!(work.0 > 0.0 && power >= 0.0 && power.is_finite());
    // Bit for bit the run's first step: a one-step run from the same state (no stop, no window, as the probe).
    let one = Trajectory { end: 0.1, ..t.clone() }.run(&model, 0.1, &[], &Reads::default());
    assert_eq!(one.steps, 1);
    assert_eq!(one.work, work);
    // The same inputs, the same price.
    let priced = Probe::Priced { length, work, jump_power: power };
    assert_eq!(probe_step(&model, &state, 0.1, t.seed, t.start.trajectory, t.lattice, f64::INFINITY).unwrap(), priced);
    // A budget the step stays within: the same, bit for bit.
    assert_eq!(probe_step(&model, &state, 0.1, t.seed, t.start.trajectory, t.lattice, 2.0 * work.0).unwrap(), priced);
    // A small one: stopped at it -- before the points where the laid panels would pass it, else at the point that
    // passes it -- with far less than the whole step spent.
    let Probe::OverBudget { spent } = probe_step(&model, &state, 0.1, t.seed, t.start.trajectory, t.lattice, 0.1 * work.0).unwrap() else { panic!("over") };
    assert!(spent.0 > 0.0 && spent.0 < 0.2 * work.0, "{} of {}", spent.0, work.0);
    // The wrong P is refused.
    let short = State { psi: vec![motion_core::C64::ONE], ..state };
    assert!(probe_step(&model, &short, 0.1, t.seed, t.start.trajectory, t.lattice, f64::INFINITY).is_err());
}

#[test]
fn the_walked_range_sums_every_node_s_momentum() {
    let model = model("tweezer-beam");
    let outcome = trajectory().run(&model, 0.1, &[2.0], &Reads::default());
    // An all-ground model: one node a step.
    assert_eq!(outcome.walked.nodes, outcome.steps);
    let k2 = outcome.walked.sum_k2;
    assert!(k2.iter().all(|k| k.is_finite() && *k >= 0.0) && k2.iter().sum::<f64>() > 0.0);
}

/// A trajectory none reads the states of (its spacing past its end) stores its start alone; one whose states are read
/// stores the lattice, and its states are the same either way (`Trajectory::spacing`; AUDIT2_FINAL E11).
#[test]
fn a_trajectory_without_readers_stores_its_start_alone() {
    let model = model("tweezer-beam");
    let kept = trajectory().run(&model, 0.1, &[1.0, 2.0], &windows());
    let bare = Trajectory { spacing: f64::INFINITY, ..trajectory() }.run(&model, 0.1, &[1.0, 2.0], &windows());
    assert_eq!(bare.checkpoints.len(), 1);
    assert!(kept.checkpoints.len() > 1);
    assert_eq!((&bare.readings, bare.deviation, bare.jumps), (&kept.readings, kept.deviation, kept.jumps));
}

#[test]
fn state_at_takes_every_grid_point_bit_for_bit() {
    // τ = 0.05: 0.4 = 8τ, whose sum of steps is 0.39999999999999997; every k·τ is found, the step end's state, the same
    // as a run checkpointing every step holds there.
    let model = model("tweezer-beam");
    let tau = 0.05;
    let coarse = trajectory().run(&model, tau, &[2.0], &Reads::default());
    let fine = Trajectory { spacing: tau, ..trajectory() }.run(&model, tau, &[2.0], &Reads::default());
    for k in [1u64, 3, 8, 13, 21, 40] {
        let t = k as f64 * tau;
        let (state, _) = trajectory().state_at(&model, &coarse, t).unwrap_or_else(|e| panic!("k = {k}: {e}"));
        let direct = fine.checkpoints.iter().find(|c| c.steps == k).expect("a checkpoint every step");
        assert_eq!(state, direct.state, "k = {k}");
        assert_eq!(state.t, t);
    }
}

/// PGC3D's all-ground model (no tables bought: every node a point fold): one trajectory over 210 µs at τ = 0.474 µs
/// with checkpoints every 1 µs at most, and 210 `state_at` at the middles of a path's nodes 0.948 µs apart.
#[cfg(feature = "prof")]
#[test]
#[ignore = "profile: run by name with --features prof"]
fn profile_state_at_on_pgc3d() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let (model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, 210.0, &|_, _| 0.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 446.0 * tau;
    let trajectory = Trajectory { start: Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end, spacing: 1.0 };
    let t = std::time::Instant::now();
    let outcome = trajectory.run(&model, tau, &[end], &Reads::default());
    let run = t.elapsed().as_secs_f64();
    eprintln!("run {:.3} s, {} steps ({:.1} µs a step), {} checkpoints, fate {:?}", run, outcome.steps, run / outcome.steps as f64 * 1e6, outcome.checkpoints.len(), outcome.fate);
    let h = 2.0 * tau;
    let t = std::time::Instant::now();
    let mut done = 0;
    for k in 0..210 {
        let at = (k as f64 + 0.5) * h;
        if at >= end {
            break;
        }
        trajectory.state_at(&model, &outcome, at).unwrap();
        done += 1;
    }
    let total = t.elapsed().as_secs_f64();
    eprintln!("state_at: {done} calls, {:.3} s, {:.2} ms a call", total, total / done as f64 * 1e3);
}

/// PGC3D's all-ground model per step: a 446-step trajectory at τ = 0.474 µs on point folds, the tables bought on its
/// walked range, the same trajectory again on the tables (the plan's 45–60 µs a step).
#[cfg(feature = "prof")]
#[test]
#[ignore = "profile: run by name with --features prof"]
fn profile_pgc3d_step() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, 210.0, &|_, _| 0.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 446.0 * tau;
    let trajectory = Trajectory { start: Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end, spacing: 1.0 };
    let timed = |model: &Model, what: &str| {
        crate::prof::take();
        let t = std::time::Instant::now();
        let outcome = trajectory.run(model, tau, &[end], &Reads::default());
        let s = t.elapsed().as_secs_f64();
        eprintln!("{what}: {} steps, {:.1} µs a step, fate {:?}", outcome.steps, s / outcome.steps as f64 * 1e6, outcome.fate);
        let mut table = crate::prof::take();
        table.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (name, secs, calls) in table.iter().take(20) {
            eprintln!("  {name:40} {:8.1} µs a step  {calls} calls", secs / outcome.steps as f64 * 1e6);
        }
        outcome
    };
    let first = timed(&model, "point folds");
    model.buy(&first.walked).unwrap();
    timed(&model, "tables");
}

/// PGC3D's all-ground model per step on the tables, with or without the `prof` feature: the same 446-step trajectory
/// as `profile_pgc3d_step`, run fifteen times, the least time a step (the two builds' difference is the sections' cost).
#[test]
#[ignore = "timing: run by name, with and without --features prof"]
fn time_pgc3d_step() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, 210.0, &|_, _| 0.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 446.0 * tau;
    let trajectory = Trajectory { start: Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end, spacing: 1.0 };
    let first = trajectory.run(&model, tau, &[end], &Reads::default());
    model.buy(&first.walked).unwrap();
    let mut least = f64::INFINITY;
    for _ in 0..15 {
        let t = std::time::Instant::now();
        let outcome = trajectory.run(&model, tau, &[end], &Reads::default());
        least = least.min(t.elapsed().as_secs_f64() / outcome.steps as f64);
    }
    eprintln!("tables, prof {}: least {:.1} µs a step over fifteen runs", cfg!(feature = "prof"), least * 1e6);
}

#[test]
fn the_second_moment_on_the_state_is_the_probes_one() {
    // 14 §7, judgement round 11: the middle reads ½Σ sym(∂L†∂L) on its state (`Node::gradient_moment`), not from the
    // probes; against the probes composed at the same phases, the largest relative difference within 1e-12.
    use motion_core::C64;
    let model = model("tweezer-beam");
    for (r, kappa, t) in [([0.05, -0.02, 0.1], [1.0, -2.0, 0.5], 0.3), ([0.3, 0.1, -0.2], [0.0, 4.0, -1.0], 1.7)] {
        let node = model.node(r, kappa, t, motion_model::Making { lift: false, probes: motion_model::Probing::ALL }).unwrap();
        let n = node.dimension();
        let phases: Vec<C64> = node.beats().iter().map(|b| C64::cis(-b.value * t)).collect();
        let x: Vec<C64> = (0..n).map(|p| C64::new(0.3 + 0.1 * p as f64, 0.05 * (p as f64 - 2.0))).collect();
        let (got, _) = node.gradient_moment(&phases, &x);
        let probes = node.probes().unwrap();
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let mut largest = 0.0_f64;
        let scale = (0..3).map(|a| got[a][a].abs()).fold(0.0, f64::max);
        for a in 0..3 {
            for b in 0..3 {
                let (m, _) = crate::noise::composed(&probes.gradient[motion_model::tensor_index(a, b)], &phases, n);
                let (mx, _) = m.apply(&x);
                let want = crate::photon::inner(&x, &mx).re / norm;
                largest = largest.max((got[a][b] - want).abs() / scale);
            }
        }
        eprintln!("second moment: largest relative difference {largest:.2e} (scale {scale:.3e})");
        assert!(largest <= 1e-12, "{largest}");
    }
}

/// A window's values are the running sums' differences (`windows.rs`): the same window read on a table whose grid is
/// coarser (a longer window on the axis beside it, so another origin and scale) gives the same integrals -- ∫1, ∫κ, ∫κ²
/// to the bit (no grid in them), and its moments, taken to the window's own centre and half width, to the round-off.
#[test]
fn a_window_is_the_same_whatever_grid_its_sums_are_kept_on() {
    let model = model("tweezer-beam");
    let w = Window { at: 1.0, axis: 0, lower: 0.5, upper: 1.5, degree: 6 };
    let alone = trajectory().run(&model, 0.1, &[1.0, 2.0], &Reads { windows: vec![w.clone()] });
    let wide = Window { at: 2.0, axis: 0, lower: 0.2, upper: 2.0, degree: 6 };
    let beside = trajectory().run(&model, 0.1, &[1.0, 2.0], &Reads { windows: vec![w.clone(), wide] });
    let (a, b) = (alone.readings[0].windows[0].clone().unwrap(), beside.readings[0].windows[0].clone().unwrap());
    assert_eq!((a.one, a.kappa, a.kappa2), (b.one, b.kappa, b.kappa2));
    assert!(a.scale != b.scale, "two grids");
    // ∫κ·((t − c)/h)^j dt from ∫κ·((t − o)/s)^k dt: (t − c)/h = (s/h)·y + (o − c)/h.
    let centred = |x: &motion_stats::AxisWindow| -> Vec<f64> {
        let (c, h) = (0.5 * (w.lower + w.upper), 0.5 * (w.upper - w.lower));
        let (alpha, beta) = (x.scale / h, (x.origin - c) / h);
        (0..x.moments.len())
            .map(|j| {
                let mut binomial = 1.0;
                let mut sum = 0.0;
                for k in 0..=j {
                    sum += binomial * alpha.powi(k as i32) * beta.powi((j - k) as i32) * x.moments[k];
                    binomial *= (j - k) as f64 / (k + 1) as f64;
                }
                sum
            })
            .collect()
    };
    let (ca, cb) = (centred(&a), centred(&b));
    let scale = ca.iter().map(|x| x.abs()).fold(0.0, f64::max);
    for (x, y) in ca.iter().zip(&cb) {
        assert!((x - y).abs() <= 1e-12 * scale, "{ca:?} against {cb:?}");
    }
}

/// PGC3D's all-ground model on the tables, one thread: the same 446-step trajectory as `time_pgc3d_step` with no
/// reading, and read at every step end (each step's middle node then made with the lift), the least of five runs a
/// step -- the lift's cost on a reading step (a measurement, ignored; run by name pinned to one core).
#[test]
#[ignore = "timing: run by name"]
fn time_reading_steps() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, 210.0, &|_, _| 0.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 446.0 * tau;
    let trajectory = Trajectory { start: Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end, spacing: f64::INFINITY };
    let first = trajectory.run(&model, tau, &[end], &Reads::default());
    model.buy(&first.walked).unwrap();
    let every: Vec<f64> = (1..=446).map(|k| k as f64 * tau).collect();
    for (what, stops) in [("no reading", vec![end]), ("a reading every step", every)] {
        let mut least = f64::INFINITY;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let outcome = trajectory.run(&model, tau, &stops, &Reads::default());
            least = least.min(t.elapsed().as_secs_f64() / outcome.steps as f64);
        }
        eprintln!("tables, {what}: least {:.2} µs a step over five runs", least * 1e6);
    }
}
