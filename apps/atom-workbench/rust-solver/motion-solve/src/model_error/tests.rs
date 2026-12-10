use super::*;
use motion_atom::testing;

/// Σ_i Λ[(i,i), ·] = 0: the Liouvillian of Ĝ = H − (i/2)Σ L†L and the jumps L keeps the trace.
#[test]
fn the_liouvillian_keeps_the_trace() {
    let n = 3;
    let at = |i: usize, j: usize, s: f64| C64::new((1.3 * (i * n + j) as f64 + s).sin(), (0.7 * (i + 2 * j) as f64 + s).cos());
    let mut h = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            h.data[i * n + j] = (at(i, j, 0.0) + at(j, i, 0.0).conj()).scale(0.5);
        }
    }
    let jumps: Vec<Vec<(usize, usize, C64)>> = vec![vec![(0, 1, at(0, 1, 1.0)), (0, 2, at(0, 2, 1.0))], vec![(1, 2, at(1, 2, 2.0)), (2, 2, at(2, 2, 2.0))]];
    let mut g = h.clone();
    for c in &jumps {
        // −(i/2) L†L
        for &(b, a, x) in c {
            for &(b2, a2, y) in c {
                if b == b2 {
                    g.data[a * n + a2] = g.data[a * n + a2] - C64::I.scale(0.5) * x.conj() * y;
                }
            }
        }
    }
    let (l, _) = liouvillian(&g, &jumps);
    let nn = n * n;
    for column in 0..nn {
        let trace = (0..n).fold(C64::ZERO, |acc, i| acc + l.data[(i * n + i) * nn + column]);
        assert!(trace.abs() <= 1e-14, "column {column}: tr Λ = {trace:?}");
    }
}

/// The 8-state G and the 32-state F of the standing wave at rest.
fn models() -> (Setup, Model, Model) {
    let request = testing::scene("standing-1d");
    let (setup, _) = Setup::of(&request).unwrap();
    let duration = *request.times_us.last().unwrap();
    let ground = Retained { states: (0..motion_atom::GROUND).collect() };
    let (g_model, _) = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), ground, duration).unwrap();
    let f_model = build_f(&setup, duration).unwrap();
    (setup, g_model, f_model)
}

/// The parts of one point on the standing wave at rest: g is Λ_G's steady state of trace one; each p_m is S_m's
/// within GMRES's tolerance and of trace one; the next order changes the frozen reading by less than the reading
/// (the series converges there), and the reading is N_m(p_m) − N_G(g).
#[test]
fn a_point_reads_the_steady_states() {
    let (setup, g_model, f_model) = models();
    let hm = setup.hbar_over_mass;
    let at = (0.0, [0.0, 0.0, 0.05], [0.0, 0.0, 1.0]);
    let (p, _) = point(&g_model, &f_model, None, hm, at).unwrap();
    let n = (p.g.len() as f64).sqrt() as usize;
    let trace = |x: &[C64]| (0..n).fold(C64::ZERO, |acc, i| acc + x[i * n + i]);
    assert!((trace(&p.g) - C64::ONE).abs() <= 1e-12, "tr g = {:?}", trace(&p.g));
    let node = g_model.point_node(at.1, at.2, at.0, Making { lift: true, ..Making::default() }).unwrap();
    let (lambda, _) = liouvillian(&rest(&node, &g_model, at.2, hm), &components(&node, &g_model));
    let (lg, _) = lambda.apply(&p.g);
    let scale = lambda.data.iter().map(|z| z.abs()).fold(0.0, f64::max);
    assert!(lg.iter().all(|z| z.abs() <= 1e-12 * scale), "Λ_G g = 0 to rounding");
    for (k, &m) in ORDERS.iter().enumerate() {
        assert!(trace(&p.d[k]).abs() <= 1e-12, "tr d_{m} = {:?}", trace(&p.d[k]));
        let pm: Vec<C64> = p.g.iter().zip(&p.d[k]).map(|(a, b)| *a + *b).collect();
        let (s, _) = p.series.apply(&Mat { rows: n, cols: n, data: pm }, m);
        let (sg, _) = p.series.apply(&Mat { rows: n, cols: n, data: p.g.clone() }, m);
        // The first element is the trace's row of the solve (the series need not keep the trace at its order).
        let norm = |x: &[C64]| x[1..].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        assert!(norm(&s.data) <= 1e-6 * norm(&sg.data), "S_{m} p_{m}: {:e} against S_{m} g {:e}", norm(&s.data), norm(&sg.data));
    }
    let (z, _) = p.frozen();
    let most = |x: &[f64]| x.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let (d4, d6) = (difference(&z, 0), difference(&z, 1));
    let change: Vec<f64> = (0..STATES).map(|s| d6[s] - d4[s]).collect();
    assert!(most(&d4) > 0.0 && most(&change) < most(&d4), "Z4 − G {:e}, Z6 − Z4 {:e}", most(&d4), most(&change));
    let p4: Vec<C64> = p.g.iter().zip(&p.d[0]).map(|(a, b)| *a + *b).collect();
    let (n4, _) = p.series.populations(&Mat { rows: n, cols: n, data: p4 }, ORDERS[0]);
    assert!(z[0] == n4 && z[2] == p.ground, "the reading N_4(p_4) and N_G(g)");
    // each over its retained trace (tr p_4 = tr g = 1): the weights at least 1
    assert!(z.iter().all(|x| x.iter().sum::<f64>() >= 1.0 - 1e-12), "weights {:?}", z.map(|x| x.iter().sum::<f64>()));
}

/// The populations of the series' steady state at order m on `g_model`'s Λ (as `point` makes p_m, at any m), each over
/// the weight, and G's own N_G(g) likewise.
fn at_order(g_model: &Model, f_model: &Model, hm: f64, (t, r, kappa): (f64, Vec3, Vec3), m: usize) -> ([f64; STATES], [f64; STATES]) {
    let node = g_model.point_node(r, kappa, t, Making { lift: true, ..Making::default() }).unwrap();
    let n = node.dimension();
    let (lambda, _) = liouvillian(&rest(&node, g_model, kappa, hm), &components(&node, g_model));
    let (lu, g, _) = steady(lambda, n, "G").unwrap();
    let (ground, _) = ground_populations(&node, g_model, &g);
    let f_node = f_model.point_node(r, kappa, t, Making::default()).unwrap();
    let (series, _) = Series::new(&f_node, f_model, kappa, hm, n).unwrap();
    let solve = |x: Vec<C64>| -> (Vec<C64>, Work) {
        let mut b = Mat { rows: n * n, cols: 1, data: x };
        b.data[0] = C64::ZERO;
        let (y, w) = lu.solve(&b);
        (y.data, w)
    };
    let as_mat = |x: &[C64]| Mat { rows: n, cols: n, data: x.to_vec() };
    let (sg, _) = series.apply(&as_mat(&g), m);
    let (b, _) = solve(sg.data.iter().map(|z| -*z).collect());
    let mut step = |x: &Vec<C64>| {
        let (s, w1) = series.apply(&as_mat(x), m);
        let (y, w2) = solve(s.data);
        Ok((x.clone(), y, w1 + w2))
    };
    let (solved, _) = gmres(&mut step, &b, Stop { tolerance: tolerance(), dimension: b.len(), stall: b.len() }).unwrap();
    assert!(solved.residual <= tolerance(), "order {m}: GMRES residual {:e}", solved.residual);
    let p: Vec<C64> = g.iter().zip(&solved.x).map(|(a, b)| *a + *b).collect();
    let (np, _) = series.populations(&as_mat(&p), m);
    let over = |x: [f64; STATES]| {
        let w: f64 = x.iter().sum();
        x.map(|v| v / w)
    };
    (over(np), over(ground))
}

/// The standing wave with its two beams `split_mhz` apart in frequency (the "minus" beam on a frequency axis of its
/// own): the 8-state G and the 32-state F.
fn split_standing_wave(split_mhz: f64) -> (Setup, Model, Model) {
    let mut request = testing::scene("standing-1d");
    let plus = request.beams.iter().find(|b| b.id == "plus").unwrap().frequency_index.clone();
    // A new axis before the carrier (the last axis is the carrier's).
    let axis = request.frequencies_mhz.len() - 1;
    request.frequencies_mhz.insert(axis, split_mhz);
    for b in &mut request.beams {
        b.frequency_index.insert(axis, if b.id == "minus" { 1 } else { 0 });
    }
    let mut form = request.outside_forms.iter().find(|o| o.frequency_index == plus).unwrap().clone();
    for o in &mut request.outside_forms {
        o.frequency_index.insert(axis, 0);
    }
    form.frequency_index.insert(axis, 1);
    request.outside_forms.push(form);
    let (setup, _) = Setup::of(&request).unwrap();
    let duration = *request.times_us.last().unwrap();
    let ground = Retained { states: (0..motion_atom::GROUND).collect() };
    let (g_model, _) = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), ground, duration).unwrap();
    let f_model = build_f(&setup, duration).unwrap();
    (setup, g_model, f_model)
}

/// One fold rule: with light on a turning slot of F (two beams 2.1 MHz apart), the series' second order is G's rest
/// slot -- the ground block's zero tone of the same light, each tone at its own frequency --, to the fold's own error
/// (its convention within the order: G − O2 of CHECK8 §1.3): N_2(p_2) − N_G(g) as small as with both beams on one
/// frequency, and far below the populations' change the second beam makes there.
#[test]
fn the_series_second_order_is_the_rest_slot_with_light_on_a_turning_slot() {
    let at = (0.0, [0.0, 0.0, 0.05], [0.0, 0.0, 1.0]);
    let worst = |a: &[f64; STATES], b: &[f64; STATES]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let (setup, g_model, f_model) = split_standing_wave(2.1);
    let f_node = f_model.point_node(at.1, at.2, at.0, Making::default()).unwrap();
    let driven = |s: usize| {
        let (n, a) = (f_node.dimension(), f_node.generator(s));
        (0..n).any(|i| (0..n).any(|j| (i < motion_atom::GROUND) != (j < motion_atom::GROUND) && a[i * n + j] != C64::ZERO))
    };
    assert!((1..f_node.slots()).any(driven), "F has light on a turning slot");
    let (z2, ng) = at_order(&g_model, &f_model, setup.hbar_over_mass, at, 2);
    let (z4, _) = at_order(&g_model, &f_model, setup.hbar_over_mass, at, 4);
    let (one_setup, one_g, one_f) = models();
    let (one_z2, one_ng) = at_order(&one_g, &one_f, one_setup.hbar_over_mass, at, 2);
    eprintln!("split: |Z2 − G| {:e}, |Z4 − G| {:e}; one frequency: |Z2 − G| {:e}; the split's change of G {:e}", worst(&z2, &ng), worst(&z4, &ng), worst(&one_z2, &one_ng), worst(&ng, &one_ng));
    assert!(worst(&z2, &ng) <= 2.0 * worst(&one_z2, &one_ng).max(1e-3 * worst(&ng, &one_ng)), "the second order is G's rest slot to the fold's own error");
}

/// A path held at the outputs 1, 2, … to `held`, lost where given.
fn path(number: u64, held: usize, lost: Option<f64>) -> Path {
    Path { number, points: (1..=held).map(|k| (k as f64, [0.0, 0.0, 0.01 * (number as f64 + k as f64)], [0.0, 0.0, 0.5 + 0.1 * k as f64])).collect(), lost }
}

/// Paths of unequal length read at once: each is read at every output it is held at, each reading that of its point
/// made alone, bit for bit; every point made once, its work summed in the paths' order.
#[test]
fn every_path_is_read_at_each_output_it_is_held_at() {
    let (setup, g_model, f_model) = models();
    let hm = setup.hbar_over_mass;
    let paths = vec![path(0, 4, None), path(1, 2, Some(2.5)), path(2, 3, None)];
    let made = read_paths(&g_model, &f_model, None, hm, &paths, 0);
    assert_eq!(made.points, 4 + 2 + 3, "every point made once");
    let mut work = Work::default();
    for (path, read) in paths.iter().zip(&made.read) {
        let read = read.as_ref().unwrap();
        assert_eq!(read.len(), path.points.len());
        for (j, (&at, got)) in path.points.iter().zip(read).enumerate() {
            let (p, w) = point(&g_model, &f_model, None, hm, at).unwrap();
            let (want, w2) = p.frozen();
            work += w + w2;
            assert_eq!(got, &(j, want), "at {at:?}");
        }
    }
    assert_eq!(made.point_work.0.to_bits(), work.0.to_bits(), "the work in the paths' order");
    // Rung 1: every other output from the first, and the last; the same readings as rung 0's there, bit for bit.
    let coarse = read_paths(&g_model, &f_model, None, hm, &paths, 1);
    assert_eq!(coarse.points, 3 + 2 + 2, "outputs 1, 3, 4; 1, 2; 1, 3");
    for (fine, coarse) in made.read.iter().zip(&coarse.read) {
        let (fine, coarse) = (fine.as_ref().unwrap(), coarse.as_ref().unwrap());
        assert!(coarse.iter().all(|c| fine[c.0] == *c), "a coarser rung's points are the finer one's");
    }
}

/// A path's points on rung k: every 2^k-th output it is held at from the first, and its last; none where it is held
/// at none.
#[test]
fn a_rung_reads_every_two_to_the_k_th_output_and_the_last() {
    assert_eq!(path(0, 10, None).on_rung(0), (0..10).collect::<Vec<_>>());
    assert_eq!(path(0, 10, None).on_rung(2), vec![0, 4, 8, 9]);
    assert_eq!(path(0, 9, None).on_rung(2), vec![0, 4, 8]);
    assert_eq!(path(0, 3, None).on_rung(3), vec![0, 2]);
    assert_eq!(path(0, 1, None).on_rung(1), vec![0]);
    assert!(path(0, 0, None).on_rung(1).is_empty());
}

/// The rungs kept: rung 0 and every k ≥ 1 whose next rung still holds a point between the first output and the last
/// (2^(k+1) < outputs − 1), and that next one, which only compares.
#[test]
fn the_rungs_reach_while_the_next_holds_a_point_between_the_ends() {
    assert_eq!(rungs_of(1000), 10, "booked 0..=8, rung 9 = outputs 0, 512, 999 compares");
    assert_eq!(coarsest(rungs_of(1000)), 8);
    assert_eq!(rungs_of(100), 7, "booked 0..=5, rung 6 = 0, 64, 99");
    assert_eq!(rungs_of(6), 3, "rung 2 = 0, 4, 5");
    assert_eq!((rungs_of(3), coarsest(rungs_of(3))), (1, 0), "rung 0 alone");
    assert_eq!((rungs_of(0), coarsest(rungs_of(0))), (1, 0));
}

/// The outputs between two read ones are the line between them in t, per order and state; the read ones are kept bit
/// for bit; a path read at one output is that output alone.
#[test]
fn the_outputs_between_are_the_line_between_the_read_ones() {
    let v = |x: f64| -> Value { [std::array::from_fn(|s| x * (s + 1) as f64), std::array::from_fn(|s| -x * s as f64), std::array::from_fn(|s| x + s as f64), std::array::from_fn(|s| 2.0 * x - s as f64)] };
    let times = [1.0, 2.0, 4.0, 5.0, 8.0];
    let (out, _) = interpolate(&[(0, v(1.0)), (2, v(4.0)), (4, v(8.0))], &times);
    assert_eq!(out.len(), 5);
    assert_eq!((out[0], out[2], out[4]), (v(1.0), v(4.0), v(8.0)));
    for (j, want) in [(1, 2.0), (3, 5.0)] {
        for o in 0..4 {
            for s in 0..STATES {
                assert!((out[j][o][s] - v(want)[o][s]).abs() <= 1e-13, "output {j}");
            }
        }
    }
    assert_eq!(interpolate(&[(0, v(3.0))], &times).0, vec![v(3.0)]);
    assert!(interpolate(&[], &times).0.is_empty());
}

/// The sums: those lost count zero, those ended without a loss not at all; the reading the mean, its half
/// width Student t at ν = n − 1 times the standard error; the next order's change |mean₆ − mean₄|; on rung 0 no
/// thinning's error, on a coarser rung |its mean − the next rung's|; A booked at ε/√2,
/// the true A reported, and no words for the cap (the chase's own booking; only the whole account against the target
/// is said, by the ledger's flag). Carried m trajectories on, the standard error as N^{−1/2} and ν = n + m − 1.
#[test]
fn the_account_counts_the_lost_as_zero_and_caps_at_the_target_over_root_two() {
    let row = one;
    let outputs = [1.0, 2.0];
    let mut sums = Sums::new(2);
    sums.add_path(&outputs, &[row(0.02, 0.021), row(0.02, 0.02)], None);
    sums.add_path(&outputs, &[row(0.04, 0.04)], Some(1.5));
    sums.add_path(&outputs, &[row(0.0, 0.0)], None);
    let summary = summarize(&sums, None, &outputs, 0);
    let (t1, rows1) = &summary[0];
    let r1 = rows1.as_ref().unwrap()[0];
    assert_eq!(*t1, 1.0);
    assert!((r1.0 - 0.02).abs() < 1e-15 && (r1.2 - 0.001 / 3.0).abs() < 1e-15 && r1.3 == 0.0);
    let se = ((0.0f64 + 0.0004 + 0.0004) / 2.0 / 3.0).sqrt();
    assert!((r1.1 - quantile(2.0, 1) * se).abs() < 1e-15, "half width {} against t(2)·{se}", r1.1);
    // t = 2: the first held, the second lost (zero), the third ended without a reading (not counted).
    let r2 = summary[1].1.as_ref().unwrap()[0];
    assert!((r2.0 - 0.01).abs() < 1e-15);
    let account = account_of(&summary);
    let a1 = r1.0 + r1.1 + r1.2;
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    assert!(a1 > cap);
    assert_eq!(account.error(1.0, Quantity::Row(0)), Some(cap));
    assert_eq!(account.reported(1.0, Quantity::Row(0)), Some(a1), "the true A reported");
    assert_eq!(account.error(1.0, Quantity::Row(2)), Some(0.0));
    assert!(account.flags.is_empty(), "A past the cap is a number in the ledger, not words: {:?}", account.flags);
    let more = summarize(&sums, None, &outputs, GROUP);
    assert!((more[0].1.as_ref().unwrap()[0].1 - quantile((2 + GROUP) as f64, 1) * se * (3.0f64 / 11.0).sqrt()).abs() < 1e-15);
    // Against a next rung reading 0.025 at t = 1 (the same trajectories): the thinning's error 0.005, in A.
    let mut coarser = Sums::new(2);
    for x in [0.025, 0.025, 0.025] {
        coarser.add_path(&outputs, &[row(x, x)], None);
    }
    let thinned = summarize(&sums, Some(&coarser), &outputs, 0);
    let r = thinned[0].1.as_ref().unwrap()[0];
    assert!((r.3 - 0.005).abs() < 1e-15 && (error_of(r) - (a1 + 0.005)).abs() < 1e-15);
}

/// The two lines: the structure's is F against U, capped at ε/√2 in the account; the fold's is U against G, booked
/// whole beside it; the true A reported is their sum.
#[test]
fn the_folds_error_is_booked_whole_beside_the_structures_cap() {
    let at = |x: f64| -> [f64; STATES] { std::array::from_fn(|s| if s == 0 { x } else if s == 1 { 1.0 - x } else { 0.0 }) };
    let outputs = [1.0];
    let mut sums = Sums::new(1);
    for _ in 0..3 {
        sums.add_path(&outputs, &[[at(0.06), at(0.06), at(0.0), at(0.01)]], None);
    }
    let summary = summarize(&sums, None, &outputs, 0);
    let r = summary[0].1.as_ref().unwrap()[0];
    assert!((r.0 - 0.05).abs() < 1e-12 && (r.4 - 0.01).abs() < 1e-12, "structure {} fold {}", r.0, r.4);
    assert!(r.1 < 1e-6 && r.5 < 1e-6 && r.2 == 0.0, "no spread, no next order: {r:?}");
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    assert!(structure_of(r) > cap);
    let account = account_of(&summary);
    assert!((account.error(1.0, Quantity::Row(0)).unwrap() - (cap + fold_of(r))).abs() < 1e-15, "the cap is the structure's alone");
    assert!((account.reported(1.0, Quantity::Row(0)).unwrap() - (structure_of(r) + fold_of(r))).abs() < 1e-15);
}

/// The early signal: a start whose next order changes the frozen reading by more than the reading flags the model;
/// no change at all does not.
#[test]
fn the_early_signal_flags_a_start_whose_next_order_outgrows_the_reading() {
    let start = |z4: f64, z6: f64| {
        let mut z = [[0.0; STATES]; 4];
        (z[0][0], z[0][3]) = (1.0 - z4, z4);
        (z[1][0], z[1][3]) = (1.0 - z6, z6);
        z[2][0] = 1.0;
        z[3][0] = 1.0;
        z
    };
    assert_eq!(early_signal(&[start(0.01, 0.0105), start(0.0, 0.0)]), None);
    let flag = early_signal(&[start(0.01, 0.0105), start(0.01, 0.025)]).unwrap();
    assert!(flag.starts_with(MODEL_INVALID) && flag.contains("2 个起点里 1 个"), "{flag}");
}

/// A reading of `read` trajectories with the given sums per rung, its paths `total` held at `held` outputs each, a
/// point costing `point_work`.
fn reading_of(sums: Vec<Sums>, outputs: Vec<f64>, read: usize, total: usize, held: usize, point_work: f64) -> Reading {
    Reading {
        f_model: None,
        whole: None,
        hbar_over_mass: 1.0,
        tau: 1.0,
        paths: (0..total as u64).map(|k| path(k, held, None)).collect(),
        outputs,
        rungs: sums.len(),
        sums,
        kept: Vec::new(),
        read,
        finest: 0,
        booked: 0,
        groups: read.div_ceil(GROUP),
        failed: 0,
        first_failure: None,
        flags: Vec::new(),
        points: 1,
        point_work: Work(point_work),
        build_s: 0.0,
        priced_s: 0.0,
    }
}

/// A point whose own difference is x at m = 4 and x6 at m = 6 in state 0 (−x, −x6 in state 1): F's populations x in
/// state 0 and 1 − x in state 1, G's all in state 1, each over its trace (weight 1) -- so the reading in state 0 is
/// the counted trajectories' mean of x, the lost as zeros, as an equal-weight mean.
fn one(x4: f64, x6: f64) -> Value {
    let at = |x: f64| std::array::from_fn(|s| if s == 0 { x } else if s == 1 { 1.0 - x } else { 0.0 });
    [at(x4), at(x6), at(0.0), at(0.0)]
}

/// One group of eight readings at t = 1, ±x about `mean`, no next-order change.
fn group_sums(mean: f64, x: f64) -> Sums {
    let mut sums = Sums::new(1);
    for k in 0..GROUP {
        let r = mean + if k % 2 == 0 { x } else { -x };
        sums.add_path(&[1.0], &[one(r, r)], None);
    }
    sums
}

/// One group read of eight ±x about `mean`, `left` groups left, a group costing `group_work` (its paths held at one
/// output each): A(n) = |mean| + t(n − 1)·x·√(8/7/n).
fn one_group(mean: f64, x: f64, left: usize, group_work: f64) -> Reading {
    reading_of(vec![group_sums(mean, x)], vec![1.0], GROUP, (1 + left) * GROUP, 1, group_work / GROUP as f64)
}

/// The reading goes on by one formula above the cap and below it (`Reading::plan`): per m groups more, the price on
/// A(n) with its half width carried to n, plus the groups' work, against stopping now. Priced here at 100 trajectories
/// where no A is past the cap, 1000 where one is.
#[test]
fn the_reading_goes_on_where_reading_on_brings_the_error_under_the_cap() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let price = |account: &ModelAccount| Some(if account.reported(1.0, Quantity::Row(0)).is_some_and(|a| a > cap) { 1000 } else { 100 });
    // A(n) = t(n − 1)·x·√(8/7/n): at x = cap·√7/t(7)·0.9, A now about 1.1·cap; under the cap from one group more on.
    let x = cap * 7.0f64.sqrt() / quantile(7.0, 1) * 1.1;
    let a = |groups: usize| {
        let n = groups * GROUP;
        quantile((n - 1) as f64, 1) * x * (8.0 / 7.0 / n as f64).sqrt()
    };
    assert!(a(1) > cap && a(2) < cap, "{} {}", a(1) / cap, a(2) / cap);
    assert_eq!(one_group(0.0, x, 4, 10.0).plan(&price, 1.0), (0, 1, false), "the excess is the statistics': the one group that brings it under is the least");
    assert_eq!(go(one_group(0.0, x, 4, 1000.0).plan(&price, 1.0)), (0, false), "a group costs more than it saves");
    assert_eq!(go(one_group(1.1 * cap, 1e-6, 4, 10.0).plan(&price, 1.0)), (0, false), "the reading itself past the cap: reading on books nothing less");
    assert_eq!(go(one_group(0.0, x, 0, 10.0).plan(&price, 1.0)), (0, false), "no group left");
}

/// A ledger with no count at any reading (no room at its level: tilt0's first level) prices every candidate alike: the
/// reading reads no more, however far the statistics put A past the cap and however many groups are left.
#[test]
fn a_ledger_with_no_count_reads_no_more() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let none = |_: &ModelAccount| None;
    assert_eq!(go(one_group(0.0, cap * 7.0f64.sqrt(), 10, 1e-9).plan(&none, 1.0)), (0, false));
    assert_eq!(go(one_group(0.0, 0.1 * cap, 10, 1e-9).plan(&none, 1.0)), (0, false));
}

/// Below the cap, with the saving diminishing group by group (here the count proportional to A), the least total work
/// over every count ahead reads on exactly where one more group's saving times the work per trajectory is beyond a
/// group's work.
#[test]
fn below_the_cap_the_reading_goes_on_as_by_one_group() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let price = |account: &ModelAccount| account.reported(1.0, Quantity::Row(0)).map(|a| (1e6 * a / cap).round() as usize);
    let x = 0.1 * cap;
    let a = |m: usize| {
        let n = GROUP * (1 + m);
        quantile((n - 1) as f64, 1) * x * (8.0 / 7.0 / n as f64).sqrt()
    };
    assert!(a(0) < cap);
    let saving = (1e6 * a(0) / cap).round() - (1e6 * a(1) / cap).round();
    for group_work in [0.1, 0.5, 0.9, 1.1, 2.0, 10.0].map(|f| f * saving) {
        let one_group_rule = saving > group_work;
        assert_eq!(one_group(0.0, x, 6, group_work).plan(&price, 1.0).1 > 0, one_group_rule, "a group's work {group_work:.1} against a saving {saving:.1}");
    }
}

/// Groups are read ahead of the price while one not yet read counts at an output whose A is unread (fewer than two
/// readings count there, a lost one counting as a zero): at t = 2 one reading counts so far; a next group holding an
/// atom there, or one lost before it, is read; one that ended before it without a loss is not, nor any where two
/// readings count at every output.
#[test]
fn a_group_counting_where_the_error_is_unread_is_read() {
    let zero = one(0.0, 0.0);
    let first = |second_lost: Option<f64>| {
        let mut s = Sums::new(2);
        s.add_path(&[1.0, 2.0], &[zero, zero], None);
        s.add_path(&[1.0, 2.0], &[zero], second_lost);
        s
    };
    let with_next = |sums: Sums, held: usize, lost: Option<f64>| {
        let mut r = reading_of(vec![sums], vec![1.0, 2.0], GROUP, 2 * GROUP, 0, 1.0);
        r.paths[GROUP] = path(GROUP as u64, held, lost);
        r
    };
    assert!(with_next(first(None), 2, None).fills_unread());
    assert!(with_next(first(None), 1, Some(1.5)).fills_unread(), "one lost before t = 2 counts there, a zero");
    assert!(!with_next(first(None), 1, None).fills_unread(), "no group left counts at t = 2");
    assert!(!with_next(first(Some(1.5)), 2, None).fills_unread(), "every A read");
}

/// The sums kept are of trajectories of the level given (`Reading::on`): one group read at τ = 1 is kept on the same
/// level holding it (more groups, or exactly that one), let go on another level or one without that group.
#[test]
fn the_readings_kept_are_of_the_trajectories_given() {
    let r = one_group(0.0, 0.01, 2, 1.0);
    let paths = |n: u64| (0..n).map(|k| path(k, 1, None)).collect::<Vec<_>>();
    assert!(r.keeps(1.0, &paths(3 * GROUP as u64)), "the same level, its groups read among them");
    assert!(r.keeps(1.0, &paths(GROUP as u64)), "the same level cut to the group read");
    assert!(!r.keeps(0.5, &paths(3 * GROUP as u64)), "another level: its readings let go");
    assert!(!r.keeps(1.0, &paths(GROUP as u64 - 1)), "a trajectory read not among them");
}

/// A plan as whether it reads on: its rung and whether any group more is read (none made finer).
fn go(plan: (usize, usize, bool)) -> (usize, bool) {
    assert!(!plan.2, "no refinement asked");
    (plan.0, plan.1 > 0)
}

/// The rung is priced with the groups: on rungs that read alike (no thinning's error), reading on is cheaper on the
/// coarser (fewer points), and taken there; where the coarser rung's reading differs from the next one's, its
/// thinning's error makes stopping on the finer the least. Four rungs kept on 17 outputs: rung 0 reads 17 points a
/// path, rung 1 nine, rung 2 five; rung 3 only compares.
#[test]
fn the_rung_and_the_groups_are_the_least_total_work() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let outputs: Vec<f64> = (1..=17).map(|k| k as f64).collect();
    let sums_at = |mean: f64, x: f64| {
        let mut sums = Sums::new(17);
        for k in 0..GROUP {
            let r = mean + if k % 2 == 0 { x } else { -x };
            sums.add_path(&outputs, &vec![one(r, r); 17], None);
        }
        sums
    };
    let price = |account: &ModelAccount| account.reported(1.0, Quantity::Row(0)).map(|a| (1e6 * a / cap).round() as usize);
    let x = 0.1 * cap;
    assert_eq!(rungs_of(17), 4);
    let saving = (1e6 * quantile(7.0, 1) * x * (8.0 / 7.0 / 8.0f64).sqrt() / cap).round() - (1e6 * quantile(15.0, 1) * x * (8.0 / 7.0 / 16.0f64).sqrt() / cap).round();
    // A point's work such that a group on rung 1 (72 points) costs more than it saves and one on rung 2 (40) less.
    let point = saving / 56.0;
    let alike = reading_of(vec![sums_at(0.0, x), sums_at(0.0, x), sums_at(0.0, x), sums_at(0.0, x)], outputs.clone(), GROUP, 4 * GROUP, 17, point);
    assert_eq!(go(alike.plan(&price, 1.0)), (2, true), "read on, on the coarsest rung booked");
    let thinned = reading_of(vec![sums_at(0.0, x), sums_at(0.0, x), sums_at(0.0, x), sums_at(0.5 * cap, x)], outputs.clone(), GROUP, 4 * GROUP, 17, 1e6);
    assert_eq!(go(thinned.plan(&price, 1.0)), (0, false), "rung 2 differs from rung 3: stop, on a finer rung");
}

/// The trajectories read are made finer (`Reading::plan`'s third part) where the least lies on the finest rung read
/// and it is the coarsest booked, or costs strictly less than the next coarser rung; not where the next coarser costs
/// the same (no count anywhere: every candidate alike) nor where the least lies on a coarser rung. Four rungs on 17
/// outputs: rung 2 the coarsest booked.
#[test]
fn the_trajectories_read_are_made_finer_while_the_work_falls_towards_the_finer() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let outputs: Vec<f64> = (1..=17).map(|k| k as f64).collect();
    let sums_at = |mean: f64| {
        let mut sums = Sums::new(17);
        for k in 0..GROUP {
            let r = mean + if k % 2 == 0 { 0.01 * cap } else { -0.01 * cap };
            sums.add_path(&outputs, &vec![one(r, r); 17], None);
        }
        sums
    };
    let price = |account: &ModelAccount| account.reported(1.0, Quantity::Row(0)).map(|a| (1e6 * a / cap).round() as usize);
    let none = |_: &ModelAccount| None;
    let reading = |means: [f64; 4], finest: usize| {
        let mut r = reading_of(means.map(sums_at).to_vec(), outputs.clone(), GROUP, 2 * GROUP, 17, 1e9);
        r.finest = finest;
        r
    };
    assert!(reading([0.0; 4], 2).plan(&price, 1.0).2, "read on the coarsest booked alone: finer first");
    assert!(reading([0.0, 0.0, 0.0, 0.0], 2).plan(&none, 1.0).2, "the coarsest alone, even with no count");
    // Rung 1 against rung 2: rung 2's thinning's error |0.2 cap| makes rung 1 cost less -- finer still.
    assert!(reading([0.0, 0.0, 0.0, 0.2 * cap], 1).plan(&price, 1.0).2);
    assert!(!reading([0.0; 4], 1).plan(&none, 1.0).2, "every candidate alike: no finer");
    assert!(!reading([0.0, 0.0, 0.0, 0.0], 1).plan(&price, 1.0).2, "rungs 1 and 2 alike: no finer");
    // The least on rung 2 (A 0.05 cap against rung 1's 0.1 + 0.15 cap): no finer.
    let coarser_least = reading([0.0, -0.1 * cap, 0.05 * cap, 0.05 * cap], 1).plan(&price, 1.0);
    assert_eq!((coarser_least.0, coarser_least.2), (2, false));
    assert!(!reading([0.0; 4], 0).plan(&price, 1.0).2, "rung 0: nothing finer");
}

/// Made finer: a reading first read on the coarsest rung booked, then made finer rung by rung to rung 0, sums on
/// every rung what a reading made on rung 0 at once sums, bit for bit, at the same points in all (none made twice):
/// eight paths, one lost and one ended early.
#[test]
fn a_reading_made_finer_is_the_reading_made_fine_at_once() {
    let (setup, g_model, f_model) = models();
    let times: Vec<f64> = (0..=9).map(|k| k as f64).collect();
    let mut paths: Vec<Path> = (0..GROUP as u64).map(|k| path(k, 9, None)).collect();
    paths[3] = path(3, 5, Some(5.5));
    paths[6] = path(6, 7, None);
    let start = |paths: &[Path]| {
        let (mut r, _) = Reading::start(&setup, build_compared(&setup, 9.0, g_model.split().split), &g_model, &[([0.0, 0.0, 0.05], [0.0, 0.0, 1.0])], &times);
        r.on(&g_model, 1.0, paths, &mut || {});
        r
    };
    let _ = &f_model;
    let mut coarse = start(&paths);
    assert_eq!((coarse.rungs, coarse.finest), (3, 1), "9 outputs: rungs 0, 1 booked, 2 compares; read first on 1");
    let points_coarse = coarse.points;
    coarse.refine(&g_model, 0);
    assert_eq!(coarse.finest, 0);
    let mut fine = start(&[]);
    fine.paths = paths.clone();
    fine.group(&g_model, 0, GROUP);
    for l in 0..3 {
        for (a, b) in coarse.sums[l].at.iter().zip(&fine.sums[l].at) {
            assert_eq!((a.counted, a.held), (b.counted, b.held), "rung {l}: the counts");
            let bits = |at: &At| -> Vec<u64> {
                let mut all: Vec<f64> = at.structure.0.iter().chain(&at.fold.0).copied().collect();
                all.push(at.sixth);
                for (structure, fold, sixth) in &at.states {
                    all.extend(structure.0.iter().chain(&fold.0));
                    all.push(*sixth);
                }
                all.into_iter().map(f64::to_bits).collect()
            };
            assert_eq!(bits(a), bits(b), "rung {l}");
        }
    }
    assert!(coarse.points > points_coarse);
    assert_eq!(coarse.points, fine.points, "every point made once");
}
