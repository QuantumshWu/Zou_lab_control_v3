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

/// The parts of one point on the standing wave at rest: g is Λ_G's steady state of trace one; each p_m is S_m's
/// within GMRES's tolerance and of trace one; the next order changes the frozen reading by less than the reading
/// (the series converges there); a carry over no time is the identity and over a long time reaches d.
#[test]
fn a_point_reads_the_steady_states_and_carries_to_d() {
    let request = testing::scene("standing-1d");
    let (setup, _) = Setup::of(&request).unwrap();
    let duration = *request.times_us.last().unwrap();
    let memory = |node: &Node, blocks: &[Vec<usize>]| memory_at(node, blocks);
    let ground = Retained { states: (0..motion_atom::GROUND).collect() };
    let (g_model, _) = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), ground, duration, &memory).unwrap();
    let f_model = build_f(&setup, duration).unwrap();
    let hm = setup.hbar_over_mass;
    let at = (0.0, [0.0, 0.0, 0.05], [0.0, 0.0, 1.0]);
    let (p, frozen, _) = point(&g_model, &f_model, hm, at, true).unwrap();
    let n = (p.g.len() as f64).sqrt() as usize;
    let trace = |x: &[C64]| (0..n).fold(C64::ZERO, |acc, i| acc + x[i * n + i]);
    assert!((trace(&p.g) - C64::ONE).abs() <= 1e-12, "tr g = {:?}", trace(&p.g));
    let node = g_model.point_node(at.1, at.2, at.0, Making { lift: true, ..Making::default() }).unwrap();
    let (lambda, _) = liouvillian(&rest(&node, &g_model, at.2, hm), &components(&node));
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
    let z = frozen.unwrap();
    let most = |x: &[f64]| x.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let change: Vec<f64> = (0..STATES).map(|s| z[1][s] - z[0][s]).collect();
    assert!(most(&z[0]) > 0.0 && most(&change) < most(&z[0]), "Z4 − G {:e}, Z6 − Z4 {:e}", most(&z[0]), most(&change));
    let mut traceless: Vec<C64> = (0..n * n).map(|i| C64::new(1e-3 * (i as f64).sin(), 0.0)).collect();
    let t = trace(&traceless);
    for i in 0..n {
        traceless[i * n + i] = traceless[i * n + i] - t.scale(1.0 / n as f64);
    }
    let (same, _) = p.carry(&traceless, 0, 0.0);
    assert!(same.iter().zip(&traceless).all(|(a, b)| (*a - *b).abs() <= 1e-12), "a carry over no time");
    // The slowest relaxation: the largest real part after the steady state's zero.
    let mut re: Vec<f64> = p.eig.values.iter().map(|l| l.re).collect();
    re.sort_by(|a, b| b.total_cmp(a));
    assert!(re[0].abs() <= 1e-6 * re[1].abs() && re[1] < 0.0, "one steady state: {:?}", &re[..2]);
    let (far, _) = p.carry(&traceless, 0, 50.0 / -re[1]);
    // To the decomposition's rounding: n²·u·‖Λ‖/|λ_slowest| of δ − d (the slow modes' conditioning; measured 1e-9
    // here against a bound of 4e-7).
    let x = traceless.iter().zip(&p.d[0]).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max);
    let bound = (n * n) as f64 * motion_core::units::UNIT_ROUNDOFF * scale / -re[1] * x;
    let off = far.iter().zip(&p.d[0]).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max);
    assert!(off <= bound, "a carry over many relaxation times reaches d: {off:e} against {bound:e}");
}

/// The points made a stretch at a time and carried as they come give the readings and the work of every point made
/// first and carried after (the stretch past the longest path), bit for bit: paths of unequal length, one lost.
#[test]
fn the_reading_in_stretches_is_the_reading_made_whole() {
    let request = testing::scene("standing-1d");
    let (setup, _) = Setup::of(&request).unwrap();
    let duration = *request.times_us.last().unwrap();
    let memory = |node: &Node, blocks: &[Vec<usize>]| memory_at(node, blocks);
    let ground = Retained { states: (0..motion_atom::GROUND).collect() };
    let (g_model, _) = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), ground, duration, &memory).unwrap();
    let f_model = build_f(&setup, duration).unwrap();
    let path = |number: u64, points: usize, lost: Option<f64>| Path {
        number,
        points: (0..points).map(|k| (k as f64, [0.0, 0.0, 0.01 * (number as f64 + k as f64)], [0.0, 0.0, 0.5 + 0.1 * k as f64])).collect(),
        lost,
    };
    let paths = vec![path(0, 7, None), path(1, 3, Some(2.5)), path(2, 5, None)];
    let (whole, w_whole) = read_in_stretches(&g_model, &f_model, setup.hbar_over_mass, &paths, 7);
    for stretch in [1, 2, 3] {
        let (streamed, w) = read_in_stretches(&g_model, &f_model, setup.hbar_over_mass, &paths, stretch);
        assert_eq!(w.0.to_bits(), w_whole.0.to_bits(), "the work, stretch {stretch}");
        for (a, b) in streamed.iter().zip(&whole) {
            let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap());
            assert_eq!((&a.at, a.frozen, a.lost), (&b.at, b.frozen, b.lost), "stretch {stretch}");
        }
    }
    assert_eq!(whole[1].as_ref().unwrap().at.len(), 2, "a reading at every point after the start");
}

fn readings(at: Vec<(f64, f64, f64)>, lost: Option<f64>) -> Readings {
    let row = |x: f64| std::array::from_fn(|s| if s == 0 { x } else { 0.0 });
    Readings { at: at.into_iter().map(|(t, r4, r6)| (t, [row(r4), row(r6)])).collect(), frozen: [[0.0; STATES]; 2], lost }
}

/// The account: those lost count zero, those failed not at all; A = |mean| + z·se + |next − mean|; booked at ε/√2,
/// the true A reported, and no words for the cap (the chase's own booking; only the whole account against the target
/// is said, by the ledger's flag).
#[test]
fn the_account_counts_the_lost_as_zero_and_caps_at_the_target_over_root_two() {
    let read = vec![readings(vec![(1.0, 0.02, 0.021), (2.0, 0.02, 0.02)], None), readings(vec![(1.0, 0.04, 0.04)], Some(1.5)), readings(vec![(1.0, 0.0, 0.0)], None)];
    let summary = summarize(&read, &[0.0, 1.0, 2.0], 0);
    let (t1, rows1) = &summary[0];
    let r1 = rows1.as_ref().unwrap()[0];
    assert_eq!(*t1, 1.0);
    assert!((r1.0 - 0.02).abs() < 1e-15 && (r1.2 - 0.001 / 3.0).abs() < 1e-15);
    let se = ((0.0f64 + 0.0004 + 0.0004) / 2.0 / 3.0).sqrt();
    assert!((r1.1 - se).abs() < 1e-15, "se {} against {se}", r1.1);
    // t = 2: the first held, the second lost (zero), the third ended without a reading (not counted).
    let r2 = summary[1].1.as_ref().unwrap()[0];
    assert!((r2.0 - 0.01).abs() < 1e-15);
    let account = account_of(&summary);
    let a1 = r1.0 + CONFIDENCE * r1.1 + r1.2;
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    assert!(a1 > cap);
    assert_eq!(account.error(1.0, Quantity::Row(0)), Some(cap));
    assert_eq!(account.reported(1.0, Quantity::Row(0)), Some(a1), "the true A reported");
    assert_eq!(account.error(1.0, Quantity::Row(1)), Some(0.0));
    assert!(account.flags.is_empty(), "A past the cap is a number in the ledger, not words: {:?}", account.flags);
    // One more group carries the standard errors as N^{−1/2}.
    let more = summarize(&read, &[0.0, 1.0, 2.0], GROUP);
    assert!((more[0].1.as_ref().unwrap()[0].1 - se * (3.0f64 / 11.0).sqrt()).abs() < 1e-15);
}

/// The early signal: a start whose next order changes the frozen reading by more than the reading flags the model;
/// no change at all does not.
#[test]
fn the_early_signal_flags_a_start_whose_next_order_outgrows_the_reading() {
    let start = |z4: f64, z6: f64| {
        let mut r = readings(Vec::new(), None);
        r.frozen[0][3] = z4;
        r.frozen[1][3] = z6;
        r
    };
    assert_eq!(early_signal(&[start(0.01, 0.0105), start(0.0, 0.0)]), None);
    let flag = early_signal(&[start(0.01, 0.0105), start(0.01, 0.025)]).unwrap();
    assert!(flag.starts_with(MODEL_INVALID) && flag.contains("2 个起点里 1 个"), "{flag}");
}

/// Groups are read ahead of the price while one not yet read counts at an output whose A is unread (fewer than two
/// readings count there, a lost one counting as a zero): at t = 2 one reading counts so far (the other ended without
/// one); a next group holding an atom there, or one lost before it, is read; one that ended before it without a loss is
/// not, nor any where two readings count (one held, one lost) at every output.
#[test]
fn a_group_counting_where_the_error_is_unread_is_read() {
    let zero = Vec3::default();
    let path = |number: u64, times: &[f64], lost: Option<f64>| Path { number, points: times.iter().map(|&t| (t, zero, zero)).collect(), lost };
    let reading = |read: Vec<Readings>, paths: Vec<Path>| Reading {
        f_model: None,
        hbar_over_mass: 1.0,
        tau: 1.0,
        paths,
        times: vec![0.0, 1.0, 2.0],
        read,
        groups: 1,
        failed: 0,
        first_failure: None,
        flags: Vec::new(),
        last: Work::default(),
        points: 0,
        build_s: 0.0,
    };
    let first = || vec![readings(vec![(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], None), readings(vec![(1.0, 0.0, 0.0)], None)];
    let paths = |next: &[f64], lost: Option<f64>| {
        (0..GROUP as u64).map(|k| path(k, &[0.0, 1.0, 2.0], None)).chain((0..GROUP as u64).map(|k| if k == 0 { path(GROUP as u64, next, lost) } else { path(GROUP as u64 + k, &[0.0], None) })).collect::<Vec<_>>()
    };
    assert!(reading(first(), paths(&[0.0, 1.0, 2.0], None)).fills_unread());
    assert!(reading(first(), paths(&[0.0, 1.0], Some(1.5))).fills_unread(), "one lost before t = 2 counts there, a zero");
    assert!(!reading(first(), paths(&[0.0, 1.0], None)).fills_unread(), "no group left counts at t = 2");
    let both = vec![readings(vec![(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], None), readings(vec![(1.0, 0.0, 0.0)], Some(1.5))];
    assert!(!reading(both, paths(&[0.0, 1.0, 2.0], None)).fills_unread(), "every A read");
}

/// The reading goes on by one formula above the cap and below it (`Reading::reads_on`): per m groups more, the price
/// on A(n) with its standard error carried to n, plus the groups' work, against stopping now. One group of eight
/// readings, ±x about `mean`, no next-order change: A(n) = |mean| + 2·x·√(8/7/n). Priced here at 100 trajectories where
/// no A is past the cap, 1000 where one is.
#[test]
fn the_reading_goes_on_where_reading_on_brings_the_error_under_the_cap() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let reading = one_group;
    let price = |account: &ModelAccount| Some(if account.reported(1.0, Quantity::Row(0)).is_some_and(|a| a > cap) { 1000 } else { 100 });
    // x = cap·√7: A now 2·cap, under the cap from four groups more on (A = 2·cap/√5); one group more alone saves nothing.
    let x = cap * 7.0f64.sqrt();
    assert!(reading(0.0, x, 4, 10.0).reads_on(&price, 1.0), "the excess is the statistics': reading on brings it under");
    assert!(!reading(0.0, x, 2, 10.0).reads_on(&price, 1.0), "two groups left cannot bring it under: stop, the excess reported");
    assert!(!reading(0.0, x, 4, 1000.0).reads_on(&price, 1.0), "four groups cost more than they save");
    assert!(!reading(1.1 * cap, 1e-6, 4, 10.0).reads_on(&price, 1.0), "the reading itself past the cap: reading on books nothing less");
}

/// A reading of one group of eight readings at t = 1, ±x about `mean`, no next-order change, `left` groups left, a group
/// costing `group_work`: A(n) = |mean| + 2·x·√(8/7/n).
fn one_group(mean: f64, x: f64, left: usize, group_work: f64) -> Reading {
    let zero = Vec3::default();
    Reading {
        f_model: None,
        hbar_over_mass: 1.0,
        tau: 1.0,
        paths: (0..((1 + left) * GROUP) as u64).map(|k| Path { number: k, points: vec![(0.0, zero, zero)], lost: None }).collect(),
        times: vec![0.0, 1.0],
        read: (0..GROUP).map(|k| { let r = mean + if k % 2 == 0 { x } else { -x }; readings(vec![(1.0, r, r)], None) }).collect(),
        groups: 1,
        failed: 0,
        first_failure: None,
        flags: Vec::new(),
        last: Work(group_work),
        points: 0,
        build_s: 0.0,
    }
}

/// A ledger with no count at any reading (no room at its level: tilt0's first level) prices no group: the reading reads
/// no more, however far the statistics put A past the cap and however many groups are left.
#[test]
fn a_ledger_with_no_count_reads_no_more() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let none = |_: &ModelAccount| None;
    assert!(!one_group(0.0, cap * 7.0f64.sqrt(), 10, 1e-9).reads_on(&none, 1.0));
    assert!(!one_group(0.0, 0.1 * cap, 10, 1e-9).reads_on(&none, 1.0));
}

/// Below the cap, with the saving diminishing group by group (here the count proportional to A, A ∝ n^{−1/2}), the least
/// total work over every count ahead reads on exactly where the one-group rule did: one more group's saving times the
/// work per trajectory beyond a group's work.
#[test]
fn below_the_cap_the_reading_goes_on_as_by_one_group() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let price = |account: &ModelAccount| account.reported(1.0, Quantity::Row(0)).map(|a| (1e6 * a / cap).round() as usize);
    let x = 0.3 * cap;
    let a = |m: f64| 2.0 * x * (8.0 / 7.0 / (8.0 * (1.0 + m))).sqrt();
    assert!(a(0.0) < cap);
    // The one group's saving, 1e6·(A(0) − A(1))/cap trajectories at one unit each: the group's work below it and above.
    let saving = 1e6 * (a(0.0) - a(1.0)) / cap;
    for group_work in [0.1, 0.5, 0.9, 1.1, 2.0, 10.0].map(|f| f * saving) {
        let one_group_rule = saving > group_work;
        assert_eq!(one_group(0.0, x, 6, group_work).reads_on(&price, 1.0), one_group_rule, "a group's work {group_work:.1} against a saving {saving:.1}");
    }
}

/// The readings booked are of trajectories of the level given (`Reading::on`): one group read at τ = 1 is kept on the
/// same level holding it (more groups, or exactly that one), let go on another level or one without that group.
#[test]
fn the_readings_kept_are_of_the_trajectories_given() {
    let r = one_group(0.0, 0.01, 2, 1.0);
    let zero = Vec3::default();
    let paths = |n: u64| (0..n).map(|k| Path { number: k, points: vec![(0.0, zero, zero)], lost: None }).collect::<Vec<_>>();
    assert!(r.keeps(1.0, &paths(3 * GROUP as u64)), "the same level, its groups read among them");
    assert!(r.keeps(1.0, &paths(GROUP as u64)), "the same level cut to the group read");
    assert!(!r.keeps(0.5, &paths(3 * GROUP as u64)), "another level: its readings let go");
    assert!(!r.keeps(1.0, &paths(GROUP as u64 - 1)), "a trajectory read not among them");
}
