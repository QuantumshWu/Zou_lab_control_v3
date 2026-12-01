use super::*;

fn errors_at(t: f64, a: f64, e: f64) -> ModelErrors {
    ModelErrors { t, entries: vec![(Quantity::Loss, a, e), (Quantity::Temperature, 2.0 * a, 0.0)] }
}

#[test]
fn choice_interpolates_between_its_outputs() {
    let choice = Choice { p: Retained { states: vec![0] }, accounts: vec![errors_at(0.0, 0.0, 0.0), errors_at(10.0, 1.0, 0.5)], record: Vec::new(), failures: Vec::new(), context: None };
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
fn the_velocity_and_push_references_read_the_walks_and_the_reference() {
    use crate::paths::{Path, PathSet, Paths, WalkWindow};
    let path = |weight: f64, v: f64, lost_at: Option<f64>| Path {
        walk: 0,
        group: 0,
        lost: lost_at.is_some(),
        late: false,
        weight,
        start: 0.0,
        nodes: Vec::new(),
        ground: Vec::new(),
        history: vec![(0.0, 0.0, [v, 0.0, 0.0]), (1.0, 0.0, [v, 0.0, 0.0])],
        lost_at,
    };
    let paths = Paths { set: PathSet { paths: vec![path(1.0, 2.0, None), path(3.0, 6.0, Some(0.5))] }, spacing: 1.0, length: 1.0, windows: vec![(0.0, 1.0)], window_ids: vec![0], run: 1.0, late: None, substeps: 1, step: 0.05, memory: 0.0 };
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
    let look = |x: f64, nodes: f64, asymptotic: bool| Look { quantity: Quantity::Loss, output: 0, read: Read { x, se: 0.001, nu: 10.0 }, target: 0.05, nodes, asymptotic, fold: 0.0 };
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
// The whole selection on a test scene: real scout walks on G (motion-step's runs), their real replays, through
// `paths::run`, `select` and `recheck`.

mod on_a_scene {
    use super::*;
    use crate::nominate::Chain;
    use crate::recheck;
    use crate::testing::{builder, models};
    use motion_atom::GROUND;
    use motion_step::Reads;

    const SCENE: &str = "two-level-rest";
    const RUN: f64 = 2.0;
    const TAU: f64 = 0.05;
    /// The scene's initial ground-2-2 (the last of the 8, m = 2 of F = 2).
    const STATE: usize = GROUND - 1;

    /// The reading times: every 0.25 µs to the run's end.
    fn stops() -> Vec<f64> {
        (1..=8).map(|k| 0.25 * k as f64).collect()
    }

    /// A real scout trajectory on G: number i (the first of its group), from rest near the focus.
    fn trajectory(i: u64) -> Trajectory {
        let kappa = [0.3 * i as f64, -0.2 * i as f64, 0.1];
        let start = motion_stats::Start { trajectory: i * motion_core::units::GROUP as u64, state: STATE, r: [0.0; 3], kappa };
        Trajectory { start, seed: 0, lattice: 2.0 * TAU, end: RUN, spacing: 0.25 }
    }

    /// The scout's walks run on G at τ.
    fn runs(g: &Model) -> Vec<(Trajectory, Outcome)> {
        (0..WALKS as u64)
            .map(|i| {
                let t = trajectory(i);
                let o = t.run(g, TAU, &stops(), &Reads { windows: Vec::new() });
                (t, o)
            })
            .collect()
    }

    /// The walks' replays on the model they ran on, and a short scout's cost: one trajectory on the candidate at τ.
    struct Replays<'a> {
        model: &'a Model,
    }
    impl Walks for Replays<'_> {
        fn state_at(&self, run: &(Trajectory, Outcome), t: f64) -> Result<WalkState, String> {
            let (state, _) = run.0.state_at(self.model, &run.1, t)?;
            let psi = &state.psi;
            let mut ground = Vec::with_capacity(GROUND * GROUND);
            for i in 0..GROUND {
                for j in 0..GROUND {
                    ground.push(psi[i] * psi[j].conj());
                }
            }
            let tr: f64 = (0..GROUND).map(|i| ground[i * GROUND + i].re).sum();
            Ok(WalkState { t: state.t, held: true, r: state.r, kappa: state.kappa, ground: ground.into_iter().map(|x| x.scale(1.0 / tr)).collect() })
        }
        fn scout_cost(&mut self, candidate: &Model) -> Result<(f64, Work), String> {
            let o = trajectory(0).run(candidate, TAU, &stops(), &Reads { windows: Vec::new() });
            Ok((o.work.0 / RUN, o.work))
        }
        fn first_rung_cost(&mut self, candidate: &Model, cap: f64) -> Result<Price, String> {
            let (per_us, work) = self.scout_cost(candidate)?;
            Ok(if per_us < cap { Price::Below { per_us, share: 0.0, work } } else { Price::Above { work } })
        }
    }
    /// The replays with a first-rung price of nothing (the tests' way to have every nominee's least W stand below).
    struct Free<'a>(Replays<'a>);
    impl Walks for Free<'_> {
        fn state_at(&self, run: &(Trajectory, Outcome), t: f64) -> Result<WalkState, String> {
            self.0.state_at(run, t)
        }
        fn scout_cost(&mut self, candidate: &Model) -> Result<(f64, Work), String> {
            self.0.scout_cost(candidate)
        }
        fn first_rung_cost(&mut self, _: &Model, _: f64) -> Result<Price, String> {
            Ok(Price::Below { per_us: 0.0, share: 0.0, work: Work::default() })
        }
    }
    /// The replays with every model taking no step from half its states (the share booked whole).
    struct HalfStuck<'a>(Replays<'a>);
    impl Walks for HalfStuck<'_> {
        fn state_at(&self, run: &(Trajectory, Outcome), t: f64) -> Result<WalkState, String> {
            self.0.state_at(run, t)
        }
        fn scout_cost(&mut self, candidate: &Model) -> Result<(f64, Work), String> {
            self.0.scout_cost(candidate)
        }
        fn first_rung_cost(&mut self, _: &Model, cap: f64) -> Result<Price, String> {
            Ok(if 1.0 < cap { Price::Below { per_us: 1.0, share: 0.5, work: Work::default() } } else { Price::Above { work: Work::default() } })
        }
    }
    #[test]
    fn a_model_that_takes_no_step_from_half_its_states_is_not_complete() {
        // The share 0.5 booked whole on every shown row: past the population target, so G is incomplete and so is every
        // nominee; none complete, the chain's top.
        let (reference, g) = models(SCENE, RUN);
        let chain = Chain { models: vec![g.retained().clone(), reference.retained().clone()] };
        let build = builder(SCENE, RUN);
        let floors = Floors { t_sc: 0.0, half_width: 0.5 };
        let mut s = scouted(&g, runs(&g));
        let (choice, _) = select(&mut s, &chain, &[], &build, &mut NoTopUp, &mut HalfStuck(Replays { model: &g }), &floors).unwrap();
        let g_verdict = choice.record.iter().find(|r| r.0.p == *g.retained()).map(|r| r.1);
        assert_eq!(g_verdict, Some(Judgement::Incomplete));
        assert!(choice.record.iter().all(|r| r.1 != Judgement::Complete));
        assert_eq!(choice.p, *reference.retained());
    }

    /// The replays with G's first-rung price nothing and every nominee's past any W, the caps asked counted: a nominee
    /// as dear to price as R1_TWEEZER's first (an explicit excited state 25 THz off, 2026-11-25) priced once, to its cap.
    struct Rising<'a> {
        replays: Replays<'a>,
        caps: Vec<f64>,
    }
    impl Walks for Rising<'_> {
        fn state_at(&self, run: &(Trajectory, Outcome), t: f64) -> Result<WalkState, String> {
            self.replays.state_at(run, t)
        }
        fn scout_cost(&mut self, candidate: &Model) -> Result<(f64, Work), String> {
            self.replays.scout_cost(candidate)
        }
        fn first_rung_cost(&mut self, candidate: &Model, cap: f64) -> Result<Price, String> {
            self.caps.push(cap);
            let per_us = if candidate.retained() == self.replays.model.retained() { 0.0 } else { f64::MAX };
            Ok(if per_us < cap { Price::Below { per_us, share: 0.0, work: Work::default() } } else { Price::Above { work: Work::default() } })
        }
    }
    #[test]
    fn the_scan_above_the_first_complete_stops_at_the_first_nominee_not_below_the_least_w() {
        // G complete with a least W of nothing: the scan above it opens; its first nominee's least W stands past G's W, so
        // by the premise none above is priced (else every one of the chain's nominees would be, each at a probe step).
        let (reference, g) = models(SCENE, RUN);
        let chain = Chain { models: vec![g.retained().clone(), reference.retained().clone()] };
        let build = builder(SCENE, RUN);
        let floors = Floors { t_sc: 0.0, half_width: 0.5 };
        let mut s = scouted(&g, runs(&g));
        let mut walks = Rising { replays: Replays { model: &g }, caps: Vec::new() };
        let (choice, _) = select(&mut s, &chain, &[], &build, &mut NoTopUp, &mut walks, &floors).unwrap();
        assert_eq!(choice.p, *g.retained(), "G complete and chosen");
        assert_eq!(walks.caps.len(), 2, "G and the first nominee above it, no more");
        // G read to the first complete with no cap; the nominee against the price at which its least W stands at G's W.
        assert_eq!(walks.caps[0], f64::INFINITY);
        assert!(walks.caps[1].is_finite() && walks.caps[1] > 0.0, "{}", walks.caps[1]);
    }

    struct NoTopUp;
    impl TopUp for NoTopUp {
        fn top_up(&mut self, _: &mut Scouted, _: usize) -> Result<Work, String> {
            Err("the test has its walks".into())
        }
    }

    fn scouted(g: &Model, runs: Vec<(Trajectory, Outcome)>) -> Scouted {
        let work: f64 = runs.iter().map(|(_, o)| o.work.0).sum::<f64>() / (runs.len() as f64 * RUN);
        let loss_times = runs.iter().map(|(_, o)| if let motion_step::Fate::Lost { t } = o.fate { Some(t) } else { None }).collect();
        Scouted {
            p: g.retained().clone(),
            runs,
            companions: Vec::new(),
            tau: TAU,
            step_reads: Vec::new(),
            tau_star: TAU,
            work_per_us: (work, 0.5 * work),
            loss_times,
            walked: motion_model::Walked::default(),
        }
    }

    #[test]
    fn the_paths_run_on_the_scenes_real_walks() {
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        assert!(runs.iter().all(|(_, o)| o.readings.len() == stops().len()), "the walks read at every stop");
        let replays = Replays { model: &g };
        let paths = crate::select::draw(&runs, &g, &replays, WALKS, RUN, RUN, 0.5, 0.0, TAU).unwrap();
        assert_eq!(paths.set.paths.len(), WALKS);
        let (accounts, work) = paths::run(&paths, &[&reference, &g]).unwrap();
        assert!(work.0 > 0.0);
        for (m, acc) in accounts.models.iter().enumerate() {
            assert_eq!(acc.a.len(), paths.windows.len());
            assert!(acc.a.iter().all(|a| a.is_finite() && *a >= 0.0), "model {m}: {:?}", acc.a);
            assert!(acc.e_fold.iter().chain(&acc.e_steps).chain(&acc.e_nodes).all(|e| e.is_finite() && *e >= 0.0), "model {m}: {acc:?}");
        }
        assert!(accounts.models[0].a.iter().all(|&a| a == 0.0), "the reference against itself");
        // The rows: the reference's sum to one; G's over tr ρ_P with its lifted excitation on top.
        for w in &accounts.walks {
            let sum: f64 = w.rows.iter().sum();
            let excited: f64 = w.rows[GROUND..].iter().sum();
            if w.model == 0 {
                assert!((sum - 1.0).abs() < 1e-8, "{sum}");
            } else {
                assert!((sum - 1.0 - excited).abs() < 1e-8 && excited < 1e-3, "{sum} {excited}");
            }
        }
        let (again, _) = paths::run(&paths, &[&reference, &g]).unwrap();
        assert_eq!(again.walks, accounts.walks, "bit for bit");
    }

    #[test]
    fn each_path_windows_record_carries_its_own_window() {
        // The conversions pair the reference's and a candidate's records by (path, window): every record of a path
        // and model carries the place of its window in `Paths::windows`, one record a window.
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let replays = Replays { model: &g };
        let paths = crate::select::draw(&runs, &g, &replays, WALKS, RUN, RUN, 0.5, 0.0, TAU).unwrap();
        assert!(paths.windows.len() >= 2, "more than one window to tell them apart");
        let (accounts, _) = paths::run(&paths, &[&reference, &g]).unwrap();
        for p in 0..paths.set.paths.len() {
            for m in 0..2 {
                let held: Vec<usize> = accounts.walks.iter().filter(|w| w.path == p && w.model == m).map(|w| w.window).collect();
                assert!(held.windows(2).all(|x| x[0] < x[1]) && held.iter().all(|&w| w < paths.windows.len()), "path {p} model {m}: {held:?}");
            }
        }
        assert!(accounts.walks.iter().any(|w| w.window > 0), "the later windows are their own");
    }

    #[test]
    fn a_candidate_walks_on_the_references_slow_set() {
        // Every model judged on a path takes the reference's cut there (the prototype's shared slow set).
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let replays = Replays { model: &g };
        let paths = crate::select::draw(&runs, &g, &replays, WALKS, RUN, RUN, 0.5, 0.0, TAU).unwrap();
        let (_, kr, _) = paths::walk_kept(&paths, &reference, true, &reference, None).unwrap();
        let (_, kg, _) = paths::walk_kept(&paths, &g, false, &reference, None).unwrap();
        assert_eq!(kg.cuts(), kr.cuts());
    }

    #[test]
    fn the_windows_do_not_move_with_the_output_spacing() {
        // The same trajectories run with readings every 0.25 µs and every 0.5 µs: τ₀ (the walks' starts), L and the
        // windows stand (the prototype's grid reads τ₀ and the trajectories' step alone).
        let (reference, g) = models(SCENE, RUN);
        let dense = runs(&g);
        let half: Vec<f64> = (1..=4).map(|k| 0.5 * k as f64).collect();
        let sparse: Vec<(Trajectory, Outcome)> = (0..WALKS as u64)
            .map(|i| {
                let t = trajectory(i);
                let o = t.run(&g, TAU, &half, &Reads { windows: Vec::new() });
                (t, o)
            })
            .collect();
        let (m1, _) = crate::select::starts_memory(&reference, &dense);
        let (m2, _) = crate::select::starts_memory(&reference, &sparse);
        assert_eq!(m1.to_bits(), m2.to_bits(), "τ₀");
        let anchor = if m1.is_finite() { m1 } else { 0.5 };
        let replays = Replays { model: &g };
        let a = crate::select::draw(&dense, &g, &replays, WALKS, RUN, RUN, anchor, 0.0, TAU).unwrap();
        let b = crate::select::draw(&sparse, &g, &replays, WALKS, RUN, RUN, anchor, 0.0, TAU).unwrap();
        assert_eq!(a.windows, b.windows);
        assert_eq!(a.window_ids, b.window_ids);
        assert_eq!(a.length.to_bits(), b.length.to_bits());
    }

    #[test]
    fn the_nodes_do_not_move_with_the_output_spacing() {
        // The same trajectories read every 0.25 µs and every 0.5 µs (the first reading at 0.25 µs alike, the start
        // segments' start), the paths at a node spacing neither divides: each path's nodes and its last node (at L, or
        // the run's end T) stand bit for bit.
        let (reference, g) = models(SCENE, RUN);
        let dense = runs(&g);
        let coarse: Vec<f64> = vec![0.25, 0.75, 1.25, 1.75, RUN];
        let sparse: Vec<(Trajectory, Outcome)> = (0..WALKS as u64)
            .map(|i| {
                let t = trajectory(i);
                let o = t.run(&g, TAU, &coarse, &Reads { windows: Vec::new() });
                (t, o)
            })
            .collect();
        let (m, _) = crate::select::starts_memory(&reference, &dense);
        let anchor = if m.is_finite() { m } else { 0.5 };
        let replays = Replays { model: &g };
        let length = 0.6 * RUN;
        let h = 3.0 * TAU;
        let a = crate::select::draw(&dense, &g, &replays, WALKS, length, RUN, anchor, 0.0, TAU).unwrap();
        let b = crate::select::draw(&sparse, &g, &replays, WALKS, length, RUN, anchor, 0.0, TAU).unwrap();
        let a = strata::at_spacing(&a, &dense, &replays, h, 1).unwrap();
        let b = strata::at_spacing(&b, &sparse, &replays, h, 1).unwrap();
        assert_eq!(a.set.paths.len(), b.set.paths.len());
        for (x, y) in a.set.paths.iter().zip(&b.set.paths) {
            assert_eq!((x.walk, x.late, x.start.to_bits()), (y.walk, y.late, y.start.to_bits()));
            let times = |p: &crate::paths::Path| p.nodes.iter().map(|n| n.0.to_bits()).collect::<Vec<u64>>();
            assert_eq!(times(x), times(y), "walk {} late {}", x.walk, x.late);
            let end = if x.late { RUN } else { length };
            // The walk's state there: its time on the step lattice, within the round-off of the time asked.
            let last = x.nodes.last().unwrap().0;
            assert!((last - end).abs() <= motion_core::units::rounding(4) * end, "the last node at the time the path reaches: {last} against {end}");
        }
    }

    #[test]
    fn the_selection_and_its_recheck_run_on_the_scenes_real_walks() {
        let (reference, g) = models(SCENE, RUN);
        let mut s = scouted(&g, runs(&g));
        let chain = Chain { models: vec![g.retained().clone(), reference.retained().clone()] };
        let build = builder(SCENE, RUN);
        let floors = Floors { t_sc: 0.0, half_width: 0.5 };
        let mut replays = Replays { model: &g };
        let (choice, work) = select(&mut s, &chain, &[], &build, &mut NoTopUp, &mut replays, &floors).unwrap();
        assert!(work.0 > 0.0);
        // Stopped at the first complete nomination: no verdict after a complete one but those the W rule admits.
        let first_complete = choice.record.iter().position(|r| r.1 == Judgement::Complete);
        assert!(first_complete.is_some(), "{:?}", choice.record.iter().map(|r| r.1).collect::<Vec<_>>());
        assert!(choice.record.len() < 24, "the scan stops: {} judged", choice.record.len());
        assert!(choice.accounts.iter().all(|e| e.entries.iter().all(|(_, a, p)| a.is_finite() && p.is_finite())));
        let (rechecked, _) = recheck(&choice, &s.runs, &Replays { model: &g }).unwrap();
        assert!(rechecked.done || rechecked.after.is_empty());
        eprintln!(
            "selection on {SCENE}: P {} states, judged {:?}, recheck done {}",
            choice.p.states.len(),
            choice.record.iter().map(|(c, j, w)| (c.p.states.len(), *j, w.0)).collect::<Vec<_>>(),
            rechecked.done
        );
    }

    #[test]
    fn an_extended_start_segment_is_the_long_walk_bit_for_bit() {
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let replays = Replays { model: &g };
        let short = crate::select::draw(&runs, &g, &replays, WALKS, 1.0, RUN, 0.5, 0.0, TAU).unwrap();
        let long = crate::select::draw(&runs, &g, &replays, WALKS, RUN, RUN, 0.5, 0.0, TAU).unwrap();
        // The short paths' nodes are the long ones' first (the same walks, the same readings).
        for (s, l) in short.set.paths.iter().zip(&long.set.paths) {
            assert!(s.nodes.len() < l.nodes.len() && l.nodes[..s.nodes.len()] == s.nodes[..]);
        }
        for (model, reference_like) in [(&reference, true), (&g, false)] {
            let (_, kept, _) = paths::walk_kept(&short, model, reference_like, &reference, None).unwrap();
            let (extended, kept_ext, w_ext) = paths::walk_kept(&long, model, reference_like, &reference, Some(kept)).unwrap();
            let (direct, kept_direct, w_direct) = paths::walk_kept(&long, model, reference_like, &reference, None).unwrap();
            assert_eq!(kept_ext.cuts(), kept_direct.cuts(), "the majority stands as the path grows");
            assert!(w_ext.0 < w_direct.0, "the extension walks less: {} against {}", w_ext.0, w_direct.0);
            let (a, _) = paths::combine(&long, &[model], vec![extended]).unwrap();
            let (b, _) = paths::combine(&long, &[model], vec![direct]).unwrap();
            assert_eq!(a.walks, b.walks, "bit for bit");
            assert_eq!(a.models, b.models, "bit for bit");
        }
    }

    #[test]
    fn rows_a_p_below_the_majority_leaves_the_densities_on_grow_p_not_halve_h() {
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let replays = Replays { model: &g };
        let paths = crate::select::draw(&runs, &g, &replays, WALKS, 1.0, RUN, 0.5, 0.0, TAU).unwrap();
        let (_, kept, _) = paths::walk_kept(&paths, &reference, true, &reference, None).unwrap();
        let k = kept.cuts().into_iter().min().unwrap();
        // One pair below the majority (8 on this scene): a path's rows left the densities there (the k − 1 case of
        // 2026-11-25); V against V₂ does not hold the excursion, so P grows (§9.10) and h stands.
        let below = paths::Kept::walked_at(&paths, &reference, true, &reference, k - 1).unwrap();
        assert!(!below.coarse(), "not h");
        assert!(below.cuts().iter().all(|&c| c >= k), "P grown: {:?}", below.cuts());
        assert!(below.usable(&paths));
    }

    #[test]
    fn the_probes_sub_steps_hold_e_steps_within_the_shares() {
        let (reference, g) = models(SCENE, RUN);
        let s = scouted(&g, runs(&g));
        let replays = Replays { model: &g };
        // τ_mem half the run: the probe [0, min(reach, max(τ_mem, τ))] holds the walk's readings.
        let drawn = crate::select::draw(&s.runs, &g, &replays, WALKS, RUN, RUN, 0.5, 0.5 * RUN, TAU).unwrap();
        let (h, sub, _) = probe_spacing(&s, &reference, &g, &replays, &drawn).unwrap();
        // At the spacing found, with its sub-steps (from one at its level, doubled while e_steps was past), on the slow set fixed
        // at the coarsest level, e_steps is within both shares on the probe.
        let reach = |p: &crate::paths::Path| p.nodes.last().map_or(0.0, |n| n.0);
        let longest = drawn.set.paths.iter().filter(|p| !p.late).fold(None::<&crate::paths::Path>, |b, p| match b {
            Some(b) if reach(b) >= reach(p) => Some(b),
            _ => Some(p),
        }).unwrap();
        let span = reach(longest).min(drawn.memory.max(TAU));
        let one = strata::stretch(&s.runs, &g, &replays, longest.walk, 0.0, span).unwrap().unwrap();
        let probe = crate::paths::Paths { set: crate::paths::PathSet { paths: vec![one] }, spacing: drawn.spacing, length: span, windows: vec![(0.0, span)], window_ids: vec![0], run: RUN, late: None, substeps: 1, step: 0.05, memory: 0.0 };
        let mut coarsest = TAU;
        while 2.0 * coarsest * 8.0 <= span {
            coarsest *= 2.0;
        }
        let first = strata::at_spacing(&probe, &s.runs, &replays, coarsest, 1).unwrap();
        let (k, _) = paths::probe_cut(&first.set.paths[0], &reference).unwrap();
        let at = strata::at_spacing(&probe, &s.runs, &replays, h, sub).unwrap();
        let (e, _) = paths::probe(&at, &reference, &g, k).unwrap();
        assert!(e.steps[0] <= paths::share() && e.steps[1] <= paths::motion_share(), "h {h} sub {sub}: {e:?}");
        // The least that holds them: each level from one sub-step, none carried from a coarser level.
        if sub > 1 {
            let fewer = strata::at_spacing(&probe, &s.runs, &replays, h, sub / 2).unwrap();
            let (e, _) = paths::probe(&fewer, &reference, &g, k).unwrap();
            assert!(e.steps[0] > paths::share() || e.steps[1] > paths::motion_share(), "h {h} at {} sub-steps holds: {e:?}", sub / 2);
        }
    }

    #[test]
    fn the_sites_made_ahead_in_a_pipeline_are_the_ones_made_one_by_one_bit_for_bit() {
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let replays = Replays { model: &g };
        let paths = crate::select::draw(&runs, &g, &replays, WALKS, RUN, RUN, 0.5, 0.0, TAU).unwrap();
        for (model, reference_like) in [(&reference, true), (&g, false)] {
            // The pipeline at one Site ahead (beside the look-ahead) and at three and eight: the Sites taken in node
            // order whenever each is made.
            let one = paths::Kept::walked_with_width(&paths, model, reference_like, &reference, 1).unwrap();
            let (a, _) = paths::combine(&paths, &[model], vec![one]).unwrap();
            for width in [3, 8] {
                let more = paths::Kept::walked_with_width(&paths, model, reference_like, &reference, width).unwrap();
                let (b, _) = paths::combine(&paths, &[model], vec![more]).unwrap();
                assert_eq!(a.walks, b.walks, "width {width}: bit for bit");
                assert_eq!(a.models, b.models, "width {width}: bit for bit");
            }
        }
    }

    #[test]
    fn a_kept_walk_on_more_paths_walks_only_the_new_ones() {
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let replays = Replays { model: &g };
        let few = crate::select::draw(&runs, &g, &replays, 2, RUN, RUN, 0.5, 0.0, TAU).unwrap();
        let more = crate::select::draw(&runs, &g, &replays, WALKS, RUN, RUN, 0.5, 0.0, TAU).unwrap();
        let (_, kept, w_few) = paths::walk_kept(&few, &reference, true, &reference, None).unwrap();
        let (again, _, w_again) = paths::walk_kept(&more, &reference, true, &reference, Some(kept)).unwrap();
        let (direct, _, w_direct) = paths::walk_kept(&more, &reference, true, &reference, None).unwrap();
        assert!(w_again.0 < w_direct.0 && w_few.0 > 0.0, "{} {} {}", w_few.0, w_again.0, w_direct.0);
        let (a, _) = paths::combine(&more, &[&reference], vec![again]).unwrap();
        let (b, _) = paths::combine(&more, &[&reference], vec![direct]).unwrap();
        assert_eq!(a.walks, b.walks, "bit for bit");
    }

    #[test]
    fn the_run_end_is_walked_again_from_its_new_start_when_l_grows() {
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let replays = Replays { model: &g };
        let at = |length: f64| crate::select::with_late(&crate::select::draw(&runs, &g, &replays, WALKS, length, RUN, 0.5, 0.0, TAU).unwrap(), &runs, &g, &replays, 0.5, 0.0, None).unwrap();
        let (before, after) = (at(0.5), at(0.75));
        assert_eq!(after.late, Some(RUN - 0.75));
        assert!(after.set.paths.iter().filter(|p| p.late).all(|p| p.start == RUN - 0.75) && after.set.paths.iter().any(|p| p.late));
        let (_, kept, _) = paths::walk_kept(&before, &g, false, &reference, None).unwrap();
        let (again, _, _) = paths::walk_kept(&after, &g, false, &reference, Some(kept)).unwrap();
        let (direct, _, _) = paths::walk_kept(&after, &g, false, &reference, None).unwrap();
        let (a, _) = paths::combine(&after, &[&g], vec![again]).unwrap();
        let (b, _) = paths::combine(&after, &[&g], vec![direct]).unwrap();
        assert_eq!(a.walks, b.walks, "the run's end from T − L again, as a walk from there");
        assert_eq!(a.models, b.models);
    }

    #[test]
    fn a_path_extended_on_a_p_other_than_its_new_majority_passes_p2_in_every_window() {
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let replays = Replays { model: &g };
        let short = crate::select::draw(&runs, &g, &replays, WALKS, 1.0, RUN, 0.5, 0.0, TAU).unwrap();
        let long = crate::select::draw(&runs, &g, &replays, WALKS, RUN, RUN, 0.5, 0.0, TAU).unwrap();
        let (_, kept, _) = paths::walk_kept(&short, &reference, true, &reference, None).unwrap();
        // As if the short paths' majority were one pair above the long ones' (on this scene it stands, 8 at every L):
        // the short paths walked from that P and extended on it (k_P not taken again), P2 judges every window.
        let k = kept.cuts().into_iter().max().unwrap();
        let kept = paths::Kept::walked_at(&short, &reference, true, &reference, k + 1).unwrap();
        let (_, kept, _) = paths::walk_kept(&long, &reference, true, &reference, Some(kept)).unwrap();
        assert!(kept.cuts().iter().all(|&c| c >= k + 1), "P kept: {:?}", kept.cuts());
        assert!(kept.usable(&long), "every window passes P2 after the extension");
    }

    #[test]
    fn a_candidate_that_cannot_be_built_is_incomplete_and_the_selection_goes_on() {
        let (reference, g) = models(SCENE, RUN);
        let runs = runs(&g);
        let chain = Chain { models: vec![g.retained().clone(), reference.retained().clone()] };
        let real = builder(SCENE, RUN);
        let (g_p, top) = (g.retained().clone(), reference.retained().clone());
        // Every candidate but G and the reference fails to build.
        let failing = |p: &Retained| if *p == g_p || *p == top { real(p) } else { Err("no model for this P (test)".to_string()) };
        let floors = Floors { t_sc: 0.0, half_width: 0.5 };
        let mut s = scouted(&g, runs.clone());
        // A first-rung price of nothing: every nominee's least W stands below the least found, so each is built.
        let (choice, _) = select(&mut s, &chain, &[], &failing, &mut NoTopUp, &mut Free(Replays { model: &g }), &floors).unwrap();
        assert_eq!(choice.p, g_p, "G still chosen");
        assert!(!choice.failures.is_empty(), "the failed builds are recorded");
        for (p, reason) in &choice.failures {
            assert!(reason.contains("no model"));
            let r = choice.record.iter().find(|r| &r.0.p == p).expect("in the record");
            assert_eq!(r.1, Judgement::Incomplete);
        }
        // G itself cannot be built: no candidate at all, the selection fails.
        let none = |p: &Retained| if *p == top { real(p) } else { Err("no model (test)".to_string()) };
        let mut s = scouted(&g, runs);
        assert!(select(&mut s, &chain, &[], &none, &mut NoTopUp, &mut Replays { model: &g }, &floors).is_err());
    }
}

#[test]
fn a_share_no_step_leaves_is_booked_whole_on_what_is_shown() {
    let path = [Some(0.1), Some(0.2), Some(0.3)];
    assert_eq!(unstepped(Quantity::Row(3), 0.2, 50.0, path), 0.2);
    assert_eq!(unstepped(Quantity::Loss, 0.2, 50.0, path), 0.2);
    assert_eq!(unstepped(Quantity::Push(0), 0.2, 50.0, path), 0.0);
    // On T the axes' mean of the share-move bound at each axis's path.
    let t = unstepped(Quantity::Temperature, 0.2, 50.0, path);
    let want = [0.1, 0.2, 0.3].iter().map(|&m| motion_stats::Estimate::moved(0.2, 50.0, m)).sum::<f64>() / 3.0;
    assert!(t > 0.0 && (t - want).abs() < 1e-15 * want);
    assert_eq!(unstepped(Quantity::Temperature, 0.0, 50.0, path), 0.0);
    // No held atom on an axis: unbounded, as the prototype's.
    assert!(unstepped(Quantity::Temperature, 0.2, 50.0, [Some(0.1), None, Some(0.3)]).is_infinite());
}

#[test]
fn the_least_w_is_the_no_error_need_at_the_first_rung_with_the_overhead() {
    // need₀ = 100 trajectories at price 2 over 10 µs, and 1.5 × (11 × 8) + 1.5 × 11 runs at that price.
    let w = least_w(100.0, 2.0, 10.0, 11);
    assert!((w - (100.0 * 20.0 + 1.5 * 88.0 * 20.0 + 1.5 * 11.0 * 20.0)).abs() < 1e-9, "{w}");
    // A dearer price a µs never lowers it (the premise's monotone order).
    assert!(least_w(100.0, 3.0, 10.0, 11) > w);
}

#[test]
fn an_output_time_reads_its_segments_windows() {
    use crate::paths::{PathSet, Paths};
    // Start windows [0.25, 1.25], [1.25, 2.25]; L = 2.25, T = 6, the run's end from 3.75 with its window [4, 5].
    let paths = Paths {
        set: PathSet::default(),
        spacing: 0.25,
        length: 2.25,
        windows: vec![(0.25, 1.25), (1.25, 2.25), (4.0, 5.0)],
        window_ids: vec![0, 1, 1 << 32],
        run: 6.0,
        late: Some(3.75),
        substeps: 1,
        step: 0.25,
        memory: 0.0,
    };
    assert_eq!(errors::windows_of(&paths, 0.1), vec![0], "before the first window, the first");
    assert_eq!(errors::windows_of(&paths, 1.0), vec![0]);
    assert_eq!(errors::windows_of(&paths, 2.0), vec![1]);
    assert_eq!(errors::windows_of(&paths, 3.0), vec![1, 2], "between: both segments' last windows, the larger read");
    assert_eq!(errors::windows_of(&paths, 3.8), vec![2], "past T − L the run's end alone");
    assert_eq!(errors::windows_of(&paths, 5.5), vec![2]);
    let one = Paths { late: None, windows: vec![(0.25, 1.25), (1.25, 2.25)], window_ids: vec![0, 1], ..paths };
    assert_eq!(errors::windows_of(&one, 3.0), vec![1], "one segment: the last before");
}

#[test]
fn l_is_five_memory_times_at_most_the_run() {
    // The prototype's L = min(T, 5τ_mem): PGC3D's τ_mem 84.4 µs, T 1000 µs.
    let t = 1000.0;
    assert_eq!(length_of(84.4, t), 5.0 * 84.4);
    assert_eq!(length_of(300.0, t), t, "at most T");
    assert_eq!(length_of(f64::INFINITY, t), t);
}

#[test]
fn the_windows_are_the_prototypes_octaves_of_tau_0() {
    // τ₀ 41.36 µs, the step 0.9486 µs (PGC3D): e₁ = τ₀/16 = 2.585 ≤ 4·0.9486, doubling to L = 240, the last cut at L.
    let g = strata::grid(0.0, 41.36, 240.0, 0.9486, 0);
    let ends: Vec<f64> = g.iter().map(|x| x.0 .1).collect();
    let e1 = 41.36 / 16.0;
    assert_eq!(ends, vec![e1, 2.0 * e1, 4.0 * e1, 8.0 * e1, 16.0 * e1, 32.0 * e1, 64.0 * e1, 240.0]);
    assert_eq!(g[0].0 .0, 0.0);
    assert!(g.iter().enumerate().all(|(j, x)| x.1 == j as u64));
}

#[test]
fn a_probe_level_with_e_nodes_past_its_shares_halves_h_without_more_sub_steps() {
    let shares = (2e-3, 4e-3);
    let e = |nodes: [f64; 2], steps: [f64; 2]| paths::ProbeErrors { nodes, steps };
    // PGC3D's h 7.59 µs at one sub-step: e_nodes and e_steps both past; h halved, no sub-step doubled.
    assert_eq!(probe_next(e([3.1e-2, 5.0e-1], [1.5e-2, 6.2e-2]), 1, false, false, None, shares), ProbeNext::Halve("h halved: e_nodes past its shares"));
    // e_nodes within, e_steps past: the sub-steps doubled.
    assert_eq!(probe_next(e([1e-3, 1e-3], [1e-2, 1e-2]), 1, false, false, None, shares), ProbeNext::Double);
    // Both within and half the coarser level's: taken.
    assert_eq!(probe_next(e([1.9e-4, 1.3e-3], [1e-6, 5e-6]), 1, false, false, Some(e([2.9e-3, 1.8e-2], [8e-6, 1e-4])), shares), ProbeNext::Take("taken"));
    // At the finest level whatever stands is taken.
    assert_eq!(probe_next(e([3.1e-2, 5.0e-1], [1e-6, 1e-6]), 1, true, false, None, shares), ProbeNext::Take("taken at the finest level"));
}
