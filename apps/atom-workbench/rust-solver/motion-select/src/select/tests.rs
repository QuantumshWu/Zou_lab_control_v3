use super::*;

fn errors_at(t: f64, a: f64, e: f64) -> ModelErrors {
    ModelErrors { t, entries: vec![(Quantity::Loss, a, e), (Quantity::Temperature, 2.0 * a, 0.0)] }
}

#[test]
fn choice_interpolates_between_its_outputs() {
    let choice = Choice { p: Retained { states: vec![0] }, accounts: vec![errors_at(0.0, 0.0, 0.0), errors_at(10.0, 1.0, 0.5)], record: Vec::new(), context: None };
    let at = choice.at(2.5);
    assert_eq!(at.entries[0], (Quantity::Loss, 0.25, 0.125));
    assert_eq!(at.entries[1].1, 0.5);
    assert_eq!(choice.at(50.0).entries[0].1, 1.0);
    assert_eq!(choice.at(-1.0).entries[0].1, 0.0);
}

#[test]
fn judge_reads_the_family_by_its_evidence() {
    let e = vec![errors_at(1.0, 0.0, 0.0)];
    let read = |x: f64, se: f64| Read { x, se, nu: 10.0 };
    assert_eq!(judge(&e, &[read(0.001, 0.001), read(0.002, 0.001)], &[0.05, 0.05]), Judgement::Complete);
    assert_eq!(judge(&e, &[read(0.2, 0.001), read(0.002, 0.001)], &[0.05, 0.05]), Judgement::Incomplete);
    assert_eq!(judge(&e, &[read(0.04, 0.01), read(0.002, 0.001)], &[0.05, 0.05]), Judgement::Undecided);
}

#[test]
fn paths_double_only_where_deciding_pays() {
    // room = 0.05 − 0.01 − 0.01 = 0.03; n_pass = 4·(2·0.03/0.03)² = 16 ≥ 2n: 8 paths.
    let cheap = |_: f64| 1.0;
    assert_eq!(paths_needed(4, 0.01, 0.01, 0.03, 2.0, 0.05, &cheap, 10.0), Some(8));
    // n_pass = 4·(2·0.02/0.03)² ≈ 7.1 < 8: 8 rounded up from 7.1.
    assert_eq!(paths_needed(4, 0.01, 0.01, 0.02, 2.0, 0.05, &cheap, 10.0), Some(8));
    // n_pass = 4·(2·0.012/0.03)² = 2.56: at least n + 1.
    assert_eq!(paths_needed(4, 0.01, 0.01, 0.012, 2.0, 0.05, &cheap, 10.0), Some(5));
    // Failing outright, or not paying.
    assert_eq!(paths_needed(4, 0.045, 0.01, 0.01, 2.0, 0.05, &cheap, 10.0), None);
    assert_eq!(paths_needed(4, 0.01, 0.01, 0.03, 2.0, 0.05, &|_| 20.0, 10.0), None);
}

#[test]
fn the_work_of_a_candidate_grows_as_its_room_shrinks() {
    let look = |x: f64| Look { quantity: Quantity::Loss, output: 0, read: Read { x, se: 0.0, nu: 10.0 }, target: 0.05, nodes: 0.0, asymptotic: true };
    let near = work_of(&[look(0.04)], 1.0, false);
    let far = work_of(&[look(0.01)], 1.0, false);
    assert!(near > far && far >= 1.0);
    assert!(work_of(&[look(0.06)], 1.0, false).is_infinite());
}

#[test]
fn the_velocity_and_push_references_read_the_walks_and_the_reference() {
    use crate::paths::{Path, PathSet, Paths, WalkWindow};
    let path = |weight: f64, v: f64, lost_at: Option<f64>| Path {
        walk: 0,
        group: 0,
        lost: lost_at.is_some(),
        weight,
        start: 0.0,
        nodes: Vec::new(),
        ground: Vec::new(),
        history: vec![(0.0, 0.0, [v, 0.0, 0.0]), (1.0, 0.0, [v, 0.0, 0.0])],
        lost_at,
    };
    let paths = Paths { set: PathSet { paths: vec![path(1.0, 2.0, None), path(3.0, 6.0, Some(0.5))] }, spacing: 1.0, length: 1.0, windows: vec![(0.0, 1.0)], run: 1.0 };
    let w = |path: usize, f: f64| WalkWindow { path, model: 0, force: [f, 0.0, 0.0], ..WalkWindow::default() };
    let accounts = Accounts { walks: vec![w(0, 1.0), w(1, 3.0)], paths: Some(paths), hbar_over_mass: 0.5, ..Accounts::default() };
    let v = errors::walked_velocity(&accounts, &[0.0, 1.0]);
    // At 0 both walks: (2 + 3·6)/4 = 5; at 1 the lost one is out: 2.
    assert!((v[0][0] - 5.0).abs() < 1e-12 && (v[1][0] - 2.0).abs() < 1e-12, "{v:?}");
    let a = errors::reference_push(&accounts);
    assert!((a[0] - 0.5 * (1.0 + 9.0) / 4.0).abs() < 1e-12);
}

#[test]
fn e_nodes_decides_only_where_taking_it_out_changes_the_verdict() {
    let e = vec![errors_at(1.0, 0.0, 0.0)];
    let look = |x: f64, nodes: f64, asymptotic: bool| Look { quantity: Quantity::Loss, output: 0, read: Read { x, se: 0.001, nu: 10.0 }, target: 0.05, nodes, asymptotic };
    let check = |l: Look| {
        let reads = [l.read];
        let v = judge(&e, &reads, &[0.05]);
        decided_by_nodes(&e, &[l], &reads, &[0.05], v)
    };
    assert!(check(look(0.06, 0.03, false)), "beyond with it, within without");
    assert!(!check(look(0.06, 0.03, true)), "asymptotic: booked as read");
    assert!(!check(look(0.02, 0.01, false)), "within either way");
}

// ---------------------------------------------------------------------------------------------------------------------
// The whole selection on a test scene: synthetic scout walks (the atom held at rest at the focus, in its ground state
// F = 2, m = 2) on the scene's reference and G, through `paths::run`, `select` and `recheck`.

mod on_a_scene {
    use super::*;
    use crate::nominate::Chain;
    use crate::recheck;
    use crate::testing::models;
    use motion_atom::{GROUND, STATES};
    use motion_step::{Fate, Reading};

    const SCENE: &str = "two-level-rest";
    const RUN: f64 = 2.0;
    /// The ground state of the scene's initial ground-2-2 (the last of the 8, m = 2 of F = 2).
    const STATE: usize = GROUND - 1;

    fn reading(t: f64) -> Reading {
        let mut rows = vec![0.0; STATES];
        rows[STATE] = 1.0;
        Reading { t, held: true, rows, r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] }
    }

    fn run(i: u64) -> (Trajectory, Outcome) {
        let start = motion_stats::Start { trajectory: i * motion_core::units::GROUP as u64, state: STATE, r: [0.0; 3], kappa: [0.0; 3] };
        let traj = Trajectory { start, seed: 0, lattice: 0.5, end: RUN, spacing: 0.5 };
        let readings = (0..=8).map(|k| reading(0.25 * k as f64)).collect();
        let outcome = Outcome {
            readings,
            deviation: (0.0, 0.0),
            work: Work(1.0),
            fate: Fate::Held,
            checkpoints: Vec::new(),
            steps: 8,
            jumps: 0,
            photon_k2: 0.0,
            fast_account: (0.0, 0.0),
        };
        (traj, outcome)
    }

    /// The walks' states from their own readings (the atom at rest: its state the reading's).
    struct Readings;
    impl Walks for Readings {
        fn state_at(&self, run: &(Trajectory, Outcome), t: f64) -> Result<WalkState, String> {
            let r = run.1.readings.iter().rev().find(|r| r.t <= t).ok_or("before the run")?;
            let mut ground = vec![C64::ZERO; GROUND * GROUND];
            ground[STATE * GROUND + STATE] = C64::ONE;
            Ok(WalkState { t, held: r.held, r: r.r, kappa: r.kappa, ground })
        }
        fn scout_cost(&mut self, _: &Model) -> Result<(f64, Work), String> {
            Ok((2.0, Work::default()))
        }
    }
    struct NoTopUp;
    impl TopUp for NoTopUp {
        fn top_up(&mut self, _: &mut Scouted, _: usize) -> Result<Work, String> {
            Err("the test has its walks".into())
        }
    }

    fn scouted(g: &Model) -> Scouted {
        Scouted {
            p: g.retained().clone(),
            runs: (0..WALKS as u64).map(run).collect(),
            companions: Vec::new(),
            tau: 0.25,
            step_reads: Vec::new(),
            tau_star: 0.25,
            work_per_us: (1.0, 0.5),
            loss_times: vec![None; WALKS],
        }
    }

    #[test]
    fn the_paths_run_on_the_scene() {
        let (reference, g) = models(SCENE, RUN);
        let runs: Vec<(Trajectory, Outcome)> = (0..WALKS as u64).map(run).collect();
        let paths = crate::select::draw(&runs, &g, &Readings, WALKS, RUN, RUN, 0.0).unwrap();
        assert_eq!(paths.set.paths.len(), WALKS);
        let (accounts, work) = paths::run(&paths, &[&reference, &g]).unwrap();
        assert!(work.0 > 0.0);
        assert_eq!(accounts.models.len(), 2);
        for (m, acc) in accounts.models.iter().enumerate() {
            assert_eq!(acc.a.len(), paths.windows.len());
            assert!(acc.a.iter().all(|a| a.is_finite() && *a >= 0.0), "model {m}: {:?}", acc.a);
            assert!(acc.e_fold.iter().chain(&acc.e_steps).chain(&acc.e_nodes).all(|e| e.is_finite() && *e >= 0.0), "model {m}: {acc:?}");
        }
        // The reference against itself reads no model error.
        assert!(accounts.models[0].a.iter().all(|&a| a == 0.0));
        // The rows are populations within [0, 1]: the reference's sum to one; G's are over tr ρ_P, its lifted
        // excited rows on top (the folded excitation, small off resonance).
        for w in &accounts.walks {
            let sum: f64 = w.rows.iter().sum();
            let excited: f64 = w.rows[GROUND..].iter().sum();
            if w.model == 0 {
                assert!((sum - 1.0).abs() < 1e-8, "{sum}");
            } else {
                assert!((sum - 1.0 - excited).abs() < 1e-8 && excited < 1e-3, "{sum} {excited}");
            }
            assert!(w.rows.iter().all(|&r| r > -1e-9 && r < 1.0 + 1e-9));
        }
        // Every model's walks agree bit for bit when run again.
        let (again, _) = paths::run(&paths, &[&reference, &g]).unwrap();
        assert_eq!(again.walks, accounts.walks);
    }

    #[test]
    fn the_selection_and_its_recheck_run_on_the_scene() {
        let (reference, g) = models(SCENE, RUN);
        let mut s = scouted(&g);
        let chain = Chain { models: vec![g.retained().clone(), reference.retained().clone()] };
        let build = crate::testing::builder(SCENE, RUN);
        let floors = Floors { t_sc: 0.0, half_width: 0.5 };
        let (choice, work) = select(&mut s, &chain, &[], &build, &mut NoTopUp, &mut Readings, &floors).unwrap();
        assert!(work.0 > 0.0);
        assert!(chain.models.contains(&choice.p), "{:?}", choice.p);
        assert!(!choice.record.is_empty());
        assert!(choice.accounts.iter().all(|e| e.entries.iter().all(|(_, a, p)| a.is_finite() && p.is_finite())));
        let (rechecked, _) = recheck(&choice, &s.runs, &Readings).unwrap();
        assert!(rechecked.done || rechecked.after.is_empty());
    }
}
