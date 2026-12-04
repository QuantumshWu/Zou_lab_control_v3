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
    let memory = |node: &Node, blocks: &[Vec<usize>]| memory_at(node, blocks);
    let ground = Retained { states: (0..motion_atom::GROUND).collect() };
    let (g_model, _) = Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), ground, duration, &memory).unwrap();
    let f_model = build_f(&setup, duration).unwrap();
    (setup, g_model, f_model)
}

/// The parts of one point on the standing wave at rest: g is Λ_G's steady state of trace one; each p_m is S_m's
/// within GMRES's tolerance and of trace one; the next order changes the frozen reading by less than the reading
/// (the series converges there); a carry over no time is the identity and over a long time reaches d; the slowest
/// relaxation is the one next to the steady state's zero.
#[test]
fn a_point_reads_the_steady_states_and_carries_to_d() {
    let (setup, g_model, f_model) = models();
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
    assert_eq!(p.slowest_relaxation(), 1.0 / -re[1]);
    let (far, _) = p.carry(&traceless, 0, 50.0 / -re[1]);
    // To the decomposition's rounding: n²·u·‖Λ‖/|λ_slowest| of δ − d (the slow modes' conditioning; measured 1e-9
    // here against a bound of 4e-7).
    let x = traceless.iter().zip(&p.d[0]).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max);
    let bound = (n * n) as f64 * motion_core::units::UNIT_ROUNDOFF * scale / -re[1] * x;
    let off = far.iter().zip(&p.d[0]).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max);
    assert!(off <= bound, "a carry over many relaxation times reaches d: {off:e} against {bound:e}");
}

/// An output's reading from the point's modes and the populations' rows taken back through the series
/// (`Series::population_rows`, `Point::reading`) is the carry then the series' populations (`carry`, `read`), to
/// rounding, at no time, a fraction of the slowest relaxation and several of it, both orders.
#[test]
fn a_reading_from_the_modes_is_the_carry_then_the_series() {
    let (setup, g_model, f_model) = models();
    let at = (0.0, [0.0, 0.0, 0.05], [0.0, 0.0, 1.0]);
    let (p, _, _) = point(&g_model, &f_model, setup.hbar_over_mass, at, false).unwrap();
    let n = (p.g.len() as f64).sqrt() as usize;
    let mut delta: Vec<C64> = (0..n * n).map(|i| C64::new(1e-3 * (i as f64).sin(), 1e-3 * (0.7 * i as f64).cos())).collect();
    for i in 0..n {
        for j in 0..i {
            delta[i * n + j] = delta[j * n + i].conj();
        }
        delta[i * n + i] = C64::real(delta[i * n + i].re);
    }
    let t = (0..n).fold(C64::ZERO, |acc, i| acc + delta[i * n + i]);
    for i in 0..n {
        delta[i * n + i] = delta[i * n + i] - t.scale(1.0 / n as f64);
    }
    let slow = p.slowest_relaxation();
    let mut most: f64 = 0.0;
    for k in 0..ORDERS.len() {
        let (y, _) = p.modes(&delta, k);
        for s in [0.0, 0.3 * slow, 3.0 * slow] {
            let (carried, _) = p.carry(&delta, k, s);
            let (want, _) = p.read(&carried, k);
            let (got, _) = p.reading(&y, k, s);
            for (a, b) in got.iter().zip(&want) {
                most = most.max((a - b).abs());
            }
        }
    }
    assert!(most <= 1e-10, "the modes' reading against the carry and the series: {most:e}");
}

/// A path of `places` places on a grid of 1 µs after its start, held to `reached`, lost where given.
fn path(number: u64, places: usize, reached: f64, lost: Option<f64>) -> Path {
    Path {
        number,
        points: (0..=places).map(|k| (k as f64, [0.0, 0.0, 0.01 * (number as f64 + k as f64)], [0.0, 0.0, 0.5 + 0.1 * k as f64])).collect(),
        reached,
        lost,
    }
}

/// The points made a stretch at a time and carried as they come give the readings and the work of every point made
/// first and carried after (the stretch past the longest path), bit for bit, on every rung: paths of unequal length,
/// one lost. A coarser rung is the finer one's every other point: read on rung 1 alone, its readings are those rung 1
/// has when rung 0 is read, bit for bit, at half the points. Each path is read at the outputs it is held at, from the
/// rung's last point at or before each.
#[test]
fn the_reading_in_stretches_is_the_reading_made_whole_on_every_rung() {
    let (setup, g_model, f_model) = models();
    let hm = setup.hbar_over_mass;
    let outputs = [0.5, 1.0, 2.5, 3.0, 4.0, 5.5, 6.0];
    let paths = vec![path(0, 6, 6.0, None), path(1, 2, 2.5, Some(2.7)), path(2, 4, 4.0, None)];
    let whole = read_in_stretches(&g_model, &f_model, hm, &paths, &outputs, 0, 3, 7);
    for stretch in [1, 2, 3] {
        let streamed = read_in_stretches(&g_model, &f_model, hm, &paths, &outputs, 0, 3, stretch);
        assert_eq!((streamed.point_work.0.to_bits(), streamed.read_work.0.to_bits()), (whole.point_work.0.to_bits(), whole.read_work.0.to_bits()), "the work, stretch {stretch}");
        for (a, b) in streamed.read.iter().zip(&whole.read) {
            assert_eq!(a.as_ref().unwrap(), b.as_ref().unwrap(), "stretch {stretch}");
        }
    }
    assert_eq!(whole.points, 7 + 3 + 5, "every point of rung 0 made once");
    let held = whole.read[1].as_ref().unwrap();
    assert_eq!(held.len(), 3, "rungs 0, 1, 2");
    assert!(held.iter().all(|r| r.len() == 3), "read at the outputs to 2.5, where it was last read");
    let coarse = read_in_stretches(&g_model, &f_model, hm, &paths, &outputs, 1, 3, 2);
    assert_eq!(coarse.points, 4 + 2 + 3, "every other point");
    for (fine, coarse) in whole.read.iter().zip(&coarse.read) {
        assert_eq!(&fine.as_ref().unwrap()[1..], &coarse.as_ref().unwrap()[..], "rung 1 and up the same, bit for bit");
    }
    // Rung 0 and rung 2 differ where an output lies past a point rung 2 leaves out (t = 1.0 .. 3.0 on path 0).
    let p0 = whole.read[0].as_ref().unwrap();
    assert_eq!(p0[0][0], p0[2][0], "at 0.5 both read from the start");
    assert_ne!(p0[0][2], p0[2][2], "at 2.5 rung 0 reads from t = 2, rung 2 from the start");
}

/// The sums of one rung: those lost count zero, those ended without a loss not at all; the reading the mean, its half
/// width Student t at ν = n − 1 times the standard error; the next order's change |mean₆ − mean₄|; A booked at ε/√2,
/// the true A reported, and no words for the cap (the chase's own booking; only the whole account against the target
/// is said, by the ledger's flag). Carried m trajectories on, the standard error as N^{−1/2} and ν = n + m − 1.
#[test]
fn the_account_counts_the_lost_as_zero_and_caps_at_the_target_over_root_two() {
    let row = |x4: f64, x6: f64| -> Value { [std::array::from_fn(|s| if s == 0 { x4 } else { 0.0 }), std::array::from_fn(|s| if s == 0 { x6 } else { 0.0 })] };
    let outputs = [1.0, 2.0];
    let mut sums = Sums::new(2);
    sums.add_path(&outputs, &[row(0.02, 0.021), row(0.02, 0.02)], None);
    sums.add_path(&outputs, &[row(0.04, 0.04)], Some(1.5));
    sums.add_path(&outputs, &[row(0.0, 0.0)], None);
    let summary = summarize(&sums, &outputs, 0);
    let (t1, rows1) = &summary[0];
    let r1 = rows1.as_ref().unwrap()[0];
    assert_eq!(*t1, 1.0);
    assert!((r1.0 - 0.02).abs() < 1e-15 && (r1.2 - 0.001 / 3.0).abs() < 1e-15);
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
    assert_eq!(account.error(1.0, Quantity::Row(1)), Some(0.0));
    assert!(account.flags.is_empty(), "A past the cap is a number in the ledger, not words: {:?}", account.flags);
    let more = summarize(&sums, &outputs, GROUP);
    assert!((more[0].1.as_ref().unwrap()[0].1 - quantile((2 + GROUP) as f64, 1) * se * (3.0f64 / 11.0).sqrt()).abs() < 1e-15);
}

/// The early signal: a start whose next order changes the frozen reading by more than the reading flags the model;
/// no change at all does not.
#[test]
fn the_early_signal_flags_a_start_whose_next_order_outgrows_the_reading() {
    let start = |z4: f64, z6: f64| {
        let mut z = [[0.0; STATES]; 2];
        z[0][3] = z4;
        z[1][3] = z6;
        z
    };
    assert_eq!(early_signal(&[start(0.01, 0.0105), start(0.0, 0.0)]), None);
    let flag = early_signal(&[start(0.01, 0.0105), start(0.01, 0.025)]).unwrap();
    assert!(flag.starts_with(MODEL_INVALID) && flag.contains("2 个起点里 1 个"), "{flag}");
}

/// The rungs of a grid: every 2^L-th place while 2^L·Δ is within the run, rung 0 alone where Δ is not.
#[test]
fn the_rungs_reach_as_far_as_the_run() {
    assert_eq!(rungs_of(10.0, 1000.0), 7, "10, 20, 40, …, 640 µs");
    assert_eq!(rungs_of(10.0, 640.0), 7);
    assert_eq!(rungs_of(10.0, 639.0), 6);
    assert_eq!(rungs_of(2000.0, 1000.0), 1, "the start alone");
}

/// A reading of `read` trajectories on `rungs` rungs with the given sums, its paths `total` of `places` places each
/// (none held at an output: a trajectory's reading costs its points alone), a point costing `point_work`.
fn reading_of(sums: Vec<Sums>, outputs: Vec<f64>, read: usize, total: usize, places: usize, point_work: f64) -> Reading {
    let zero = Vec3::default();
    Reading {
        f_model: None,
        hbar_over_mass: 1.0,
        grid: 1.0,
        places: Vec::new(),
        rungs: sums.len(),
        tau: 1.0,
        paths: (0..total as u64).map(|k| Path { number: k, points: vec![(0.0, zero, zero); places + 1], reached: 0.0, lost: None }).collect(),
        outputs,
        sums,
        read,
        finest: 0,
        booked: 0,
        groups: read.div_ceil(GROUP),
        failed: 0,
        first_failure: None,
        flags: Vec::new(),
        points: 1,
        point_work: Work(point_work),
        reads: 0,
        read_work: Work::default(),
        build_s: 0.0,
        priced_s: 0.0,
    }
}

/// One group of eight readings at t = 1, ±x about `mean`, no next-order change.
fn group_sums(mean: f64, x: f64) -> Sums {
    let mut sums = Sums::new(1);
    for k in 0..GROUP {
        let r = mean + if k % 2 == 0 { x } else { -x };
        sums.add_path(&[1.0], &[[std::array::from_fn(|s| if s == 0 { r } else { 0.0 }); 2]], None);
    }
    sums
}

/// One rung, one group read of eight ±x about `mean`, `left` groups left, a group costing `group_work` (its paths of
/// one point each): A(n) = |mean| + t(n − 1)·x·√(8/7/n).
fn one_group(mean: f64, x: f64, left: usize, group_work: f64) -> Reading {
    reading_of(vec![group_sums(mean, x)], vec![1.0], GROUP, (1 + left) * GROUP, 0, group_work / GROUP as f64)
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
    assert_eq!(one_group(0.0, x, 4, 10.0).plan(&price, 1.0), (0, 1), "the excess is the statistics': the one group that brings it under is the least");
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

/// The rung is priced with the groups: on two rungs that read alike, reading on is cheaper on the coarser (half the
/// points), and taken there; where the coarser reads a larger A, stopping on the finer is the least.
#[test]
fn the_rung_and_the_groups_are_the_least_total_work() {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let price = |account: &ModelAccount| account.reported(1.0, Quantity::Row(0)).map(|a| (1e6 * a / cap).round() as usize);
    let x = 0.1 * cap;
    // Four places a path: rung 0 makes 5 points, rung 1 three.
    let alike = reading_of(vec![group_sums(0.0, x), group_sums(0.0, x)], vec![1.0], GROUP, 4 * GROUP, 4, 1.0);
    let saving = (1e6 * quantile(7.0, 1) * x * (8.0 / 7.0 / 8.0f64).sqrt() / cap).round() - (1e6 * quantile(15.0, 1) * x * (8.0 / 7.0 / 16.0f64).sqrt() / cap).round();
    // A point's work such that a group on rung 0 (40 points) costs more than it saves and one on rung 1 (24) less.
    let point = saving / 32.0;
    let mut r = alike;
    r.point_work = Work(point);
    assert_eq!(go(r.plan(&price, 1.0)), (1, true), "read on, on the coarser rung");
    let biased = reading_of(vec![group_sums(0.0, x), group_sums(0.5 * cap, x)], vec![1.0], GROUP, 4 * GROUP, 4, 1e6);
    assert_eq!(go(biased.plan(&price, 1.0)), (0, false), "stop, on the finer rung of the smaller A");
}

/// Groups are read ahead of the price while one not yet read counts at an output whose A is unread (fewer than two
/// readings count there, a lost one counting as a zero): at t = 2 one reading counts so far; a next group holding an
/// atom there, or one lost before it, is read; one that ended before it without a loss is not, nor any where two
/// readings count at every output.
#[test]
fn a_group_counting_where_the_error_is_unread_is_read() {
    let zero = [[0.0; STATES]; 2];
    let first = |second_lost: Option<f64>| {
        let mut s = Sums::new(2);
        s.add_path(&[1.0, 2.0], &[zero, zero], None);
        s.add_path(&[1.0, 2.0], &[zero], second_lost);
        s
    };
    let with_next = |sums: Sums, reached: f64, lost: Option<f64>| {
        let mut r = reading_of(vec![sums], vec![1.0, 2.0], GROUP, 2 * GROUP, 0, 1.0);
        r.paths[GROUP].reached = reached;
        r.paths[GROUP].lost = lost;
        r
    };
    assert!(with_next(first(None), 2.0, None).fills_unread());
    assert!(with_next(first(None), 1.0, Some(1.5)).fills_unread(), "one lost before t = 2 counts there, a zero");
    assert!(!with_next(first(None), 1.0, None).fills_unread(), "no group left counts at t = 2");
    assert!(!with_next(first(Some(1.5)), 2.0, None).fills_unread(), "every A read");
}

/// The sums kept are of trajectories of the level given (`Reading::on`): one group read at τ = 1 is kept on the same
/// level holding it (more groups, or exactly that one), let go on another level or one without that group.
#[test]
fn the_readings_kept_are_of_the_trajectories_given() {
    let r = one_group(0.0, 0.01, 2, 1.0);
    let zero = Vec3::default();
    let paths = |n: u64| (0..n).map(|k| Path { number: k, points: vec![(0.0, zero, zero)], reached: 0.0, lost: None }).collect::<Vec<_>>();
    assert!(r.keeps(1.0, &paths(3 * GROUP as u64)), "the same level, its groups read among them");
    assert!(r.keeps(1.0, &paths(GROUP as u64)), "the same level cut to the group read");
    assert!(!r.keeps(0.5, &paths(3 * GROUP as u64)), "another level: its readings let go");
    assert!(!r.keeps(1.0, &paths(GROUP as u64 - 1)), "a trajectory read not among them");
}

/// A plan as whether it reads on: its rung and whether any group more is read.
fn go(plan: (usize, usize)) -> (usize, bool) {
    (plan.0, plan.1 > 0)
}
