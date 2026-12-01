use super::*;
use crate::testkit::{outcome, reading, trajectory};
use motion_atom::Trap;
use motion_step::Fate;

fn schedule() -> Schedule {
    let trap = Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0, 1.0, 1.0] };
    Schedule::new(&[0.0, 1.0], &trap, 1e-3)
}

/// Four groups of two trajectories, held and read at t = 0.5 and 1 (the outputs' 1 and the candidate 0.5) with row 0
/// at `row0` and κ by the group.
fn runs(row0: f64, end: f64) -> Vec<(Trajectory, Outcome)> {
    (0..8u64)
        .map(|n| {
            let mut rows = vec![0.0; 32];
            rows[0] = row0;
            rows[1] = 1.0 - row0;
            let kappa = [0.1 * (n / 2) as f64, 0.2, 0.3];
            let readings = [0.5, 1.0].iter().map(|&t| reading(t, true, rows.clone(), kappa)).collect();
            (trajectory(4 * n, end), outcome(Fate::Held, readings, 10.0, 0, 0.0))
        })
        .collect()
}

/// The pair's read on a window (AUDIT2_FINAL D7, the old engine's `between`): equal levels read zero, every look
/// within; a shift δ in row 0 at every time and in every group reads its mean square (δ/3)²/ε² over STEP_SHARE² with
/// no spread, within or clearly beyond by its size; the ledger's c is the window's far end at the output.
#[test]
fn pair_reads_the_mean_square_of_the_level_error_on_its_windows() {
    let s = schedule();
    let candidates = [0.5, 1.0];
    let (same, observed) = pair(1e-3, &s, &candidates, &runs(0.5, s.end), &runs(0.5, s.end), None);
    assert_eq!(same.times, vec![0.5, 1.0]);
    assert_eq!(observed.len(), 2);
    assert!(!same.reads.is_empty());
    for (l, r) in same.looks.iter().zip(&same.reads) {
        assert_eq!(l.window, [0.5, 1.0]);
        assert!(r.x == 0.0 && r.se == 0.0, "{:?} {r:?}", l.quantity);
    }
    assert_eq!(same.verdict(), Verdict::Within);
    for (delta, verdict) in [(0.03, Verdict::Within), (0.3, Verdict::Beyond)] {
        let (read, _) = pair(1e-3, &s, &candidates, &runs(0.5 + delta, s.end), &runs(0.5, s.end), None);
        let i = read.looks.iter().position(|l| l.quantity == Quantity::Row(0)).unwrap();
        let expected = (delta / 3.0 / POPULATION_TARGET).powi(2) / (STEP_SHARE * STEP_SHARE);
        assert!((read.reads[i].x - expected).abs() < 1e-9 * expected, "{} vs {expected}", read.reads[i].x);
        assert_eq!(read.verdict(), verdict);
        assert!((read.share_at(1.0, Quantity::Row(0)).unwrap() * POPULATION_TARGET - delta / 3.0).abs() < 1e-9);
        assert_eq!(read.share_at(0.2, Quantity::Row(0)), read.share_at(0.5, Quantity::Row(0)), "before the first time: the first window");
    }
}

/// The third level counts only where the order is refuted statistically on a look it bears on (the old engine's
/// `ordered` and `bears`): changes all within the step's share are no reason to read on, whatever their signs (the
/// three levels here change sign, which a per-time order check reads not asymptotic); a change beyond the share with
/// the two estimates clearly apart is.
#[test]
fn the_third_level_refutes_only_where_the_order_bears() {
    let s = schedule();
    let candidates = [0.5, 1.0];
    let (fine, coarse) = (runs(0.501, s.end), runs(0.5, s.end));
    let (small, _) = pair(1e-3, &s, &candidates, &fine, &coarse, Some(&runs(0.501, s.end)));
    assert!(small.not_asymptotic.iter().all(|&b| !b));
    assert_eq!(small.verdict(), Verdict::Within);
    let (fine, third) = (runs(0.53, s.end), runs(0.7, s.end));
    let (large, _) = pair(1e-3, &s, &candidates, &fine, &coarse, Some(&third));
    let i = large.looks.iter().position(|l| l.quantity == Quantity::Row(0)).unwrap();
    assert!(large.not_asymptotic[i]);
    assert_eq!(large.verdict(), Verdict::Unclear);
}

/// The verdict (the old engine's `screen` and `within`): within by every estimate, however wide its spread; beyond by
/// one near end above its bound at the family's tail; else unclear; nothing read is unclear.
#[test]
fn the_step_verdict_is_within_by_the_estimates_and_beyond_by_the_family() {
    let r = |x: f64, se: f64| Read { x, se, nu: 10.0 };
    assert_eq!(step_verdict(&[r(0.9, 5.0), r(0.1, 0.1)]), Verdict::Within);
    assert_eq!(step_verdict(&[r(1.2, 5.0), r(0.1, 0.1)]), Verdict::Unclear);
    assert_eq!(step_verdict(&[r(30.0, 1.0), r(0.1, 0.1)]), Verdict::Beyond);
    assert_eq!(step_verdict(&[]), Verdict::Unclear);
}

/// The first rung (AUDIT2_FINAL D8): predicted where the scout reads clearly, the ladder's first where it does not.
#[test]
fn the_first_rung_is_predicted_only_from_a_clear_read() {
    let ladder = Ladder { length: 8.0, rungs: vec![1.0, 0.5, 0.25, 0.125], stable: vec![true; 4], first: 0 };
    let r = |x: f64, se: f64| Read { x, se, nu: 10.0 };
    assert_eq!(first_rung(&ladder, 1.0, &[r(16.0, 0.1)]), 1, "beyond: τ* = 0.5");
    assert_eq!(first_rung(&ladder, 1.0, &[r(0.5, 0.1)]), 0, "within: the first");
    assert_eq!(first_rung(&ladder, 1.0, &[r(256.0, 1000.0)]), 0, "unclear: the first, not the prediction 0.25");
}

#[test]
fn predicted_step_scales_as_the_inverse_fourth_root() {
    let r = Read { x: 16.0, se: 0.0, nu: 10.0 };
    assert!((predicted(1.0, &[r]) - 0.5).abs() < 1e-15);
    assert_eq!(predicted(1.0, &[Read { x: -1.0, se: 0.0, nu: 10.0 }]), f64::INFINITY);
}

#[test]
fn unseen_count_is_the_least_n_within_the_target() {
    let n = unseen_count();
    assert!(unseen(0, n as u64, CONFIDENCE) <= POPULATION_TARGET);
    assert!(unseen(0, n as u64 - 1, CONFIDENCE) > POPULATION_TARGET);
}

#[test]
fn an_analysis_time_reads_the_loss_the_rows_and_each_axis_t() {
    let e = |value| Estimate { value, se: Some(0.01), groups: 4 };
    let o = Outputs {
        t: 1.0,
        loss: e(0.1),
        rows: vec![e(0.5), e(0.4)],
        temperature: [Some(e(10.0)), None, Some(e(12.0))],
        temperature_total: None,
        velocity: [None; 3],
        push: [None; 3],
        occupation: [None; 3],
        path: [None; 3],
        uncounted: 0.0,
    };
    let a = analysed(&o);
    assert_eq!(a.len(), 1 + 2 + 3);
    assert_eq!(a[0].unwrap().value, 0.1);
    assert_eq!(a[3].unwrap().value, 10.0);
    assert!(a[4].is_none());
}

/// An unclear level some look of which lies above its bound by its own interval -- its near end at one look past the
/// bound -- while the family's Šidák tail does not put it beyond is left for the next level, not doubled (the old
/// engine's `Unseeing` remedy, solve.rs l.1568–1594): no pairs bring that look within. Without such a look, the
/// doubling as before.
#[test]
fn an_unclear_level_with_a_look_beyond_at_one_look_goes_down_without_doubling() {
    // The PGC3D 0.948 µs level's worst look at 88 pairs: x 7.239, se 2.607, ν 10, among 1800.
    let worst = Read { x: 7.239, se: 2.607, nu: 10.0 };
    let mut reads = vec![Read { x: 0.2, se: 0.1, nu: 10.0 }; 1799];
    reads.push(worst);
    assert_eq!(step_verdict(&reads), Verdict::Unclear, "not beyond at the family's tail");
    assert!(unseeing(&reads), "beyond at one look: near end {}", worst.x - quantile(10.0, 1) * worst.se);
    assert_eq!(unclear_course(&reads, true, 1.0, 2.0, true), Course::Below, "cheaper pairs, still the next level");
    assert_eq!(unclear_course(&reads, true, 1.0, 2.0, false), Course::Double, "the ladder's foot: pairs");
    // A look above its bound whose near end is not: the doubling by the work.
    let unclear = vec![Read { x: 1.5, se: 1.0, nu: 10.0 }, Read { x: 0.2, se: 0.1, nu: 10.0 }];
    assert!(!unseeing(&unclear));
    assert_eq!(unclear_course(&unclear, true, 1.0, 2.0, true), Course::Double);
    assert_eq!(unclear_course(&unclear, true, 3.0, 2.0, true), Course::Below);
    assert_eq!(unclear_course(&unclear, false, 1.0, 2.0, false), Course::End);
}

/// LIMIT-P (`decide`, spec 4.3 (a)): a read's own variance, Var(x) = 4μv/g + 2v²/(g(g − 1)) for the mean of the g
/// group means' products two by two, against a Monte Carlo of synthetic group means; and v back from se.
#[test]
fn limit_p_the_read_variance_is_the_u_statistic_one() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut normal = move || (-2.0 * uniform().ln()).sqrt() * (2.0 * PI * uniform()).cos();
    for (g, m, v) in [(11usize, 0.0_f64, 1.0_f64), (11, 0.6, 1.0), (22, 2.0, 0.5), (4, 1.0, 1.0)] {
        let reps = 200_000;
        let (mut s1, mut s2) = (0.0, 0.0);
        for _ in 0..reps {
            let (mut sum, mut squares) = (0.0, 0.0);
            for _ in 0..g {
                let y = m + v.sqrt() * normal();
                sum += y;
                squares += y * y;
            }
            let x = (sum * sum - squares) / (g * (g - 1)) as f64;
            s1 += x;
            s2 += x * x;
        }
        let mean = s1 / reps as f64;
        let var = s2 / reps as f64 - mean * mean;
        let gf = g as f64;
        let said = decide::spread(m * m, v, gf).powi(2);
        assert!((mean - m * m).abs() < 5.0 * (said / reps as f64).sqrt() + 1e-12, "unbiased: {mean} against {}", m * m);
        assert!((var / said - 1.0).abs() < 0.03, "g {g} m {m} v {v}: Monte Carlo {var}, the formula {said}");
        let back = decide::noise(m * m, said.sqrt(), gf);
        assert!((back / v - 1.0).abs() < 1e-9, "v back {back} against {v}");
    }
}

/// LIMIT-P (spec 4.3 (b)): the prices on three made-up reads pick each way -- standable and cheapest: stand; a far end
/// near the pole on noise: double; a signal far above the room: the next level. w = [1, 0.56, 1.8] as PGC3D's.
#[test]
fn limit_p_the_prices_pick_stand_double_and_finer() {
    // The product's count made up: the least start·2^k with F/5 + s²·n/N ≤ 1, s² = 1/2 on the n pairs read.
    let count = |far: &[f64], start: usize| -> Option<usize> {
        let f = far.iter().copied().fold(0.0_f64, f64::max);
        let mut n = start;
        while n <= 16384 {
            if f / 5.0 + 0.5 * 88.0 / n as f64 <= 1.0 {
                return Some(n);
            }
            n *= 2;
        }
        None
    };
    let stand = |far: &[f64], start: usize| count(far, start).map(|c| c as f64);
    let level = |x: f64, se: f64| PairRead {
        looks: vec![PairLook { window: [0.0, 1.0], quantity: Quantity::Loss }],
        reads: vec![Read { x, se, nu: 10.0 }],
        not_asymptotic: vec![false],
        booking: Some(Booking::Family),
        ..PairRead::default()
    };
    let way = |x: f64, se: f64| {
        let read = level(x, se);
        let ahead = decide::ahead(&read, &[None]);
        decide::price(&ahead, 88, [1.0, 0.56, 1.8], f64::INFINITY, true, true, true, &count, &stand)
    };
    let s = way(0.2, 0.1);
    assert_eq!(s.way, Some(decide::Way::Stand), "{:?}", s.prices);
    let d = way(1.0, 1.5);
    assert_eq!(d.way, Some(decide::Way::Double), "{:?} {:?}", d.prices, d.counts);
    assert!(d.prices[0].is_finite() && d.prices[0] > d.prices[1], "standable, but at the pole: {:?}", d.prices);
    let f = way(30.0, 2.0);
    assert_eq!(f.way, Some(decide::Way::Finer), "{:?} {:?}", f.prices, f.counts);
    assert!(f.prices[0].is_infinite() && f.prices[1].is_infinite(), "no room here, nor on more pairs: {:?}", f.prices);
    // Nothing priced and no way below: more pairs where room is left; else the end.
    let read = level(1e4, 1.0);
    let ahead = decide::ahead(&read, &[None]);
    assert_eq!(decide::price(&ahead, 88, [1.0, 0.56, 1.8], f64::INFINITY, true, true, false, &count, &stand).way, Some(decide::Way::Double));
    assert_eq!(decide::price(&ahead, 88, [1.0, 0.56, 1.8], f64::INFINITY, true, false, false, &count, &stand).way, None);
    // The level above, in the signal: μ̂ follows it, so a noisy high read is priced on the signal.
    let up = Read { x: 16.0, se: 0.5, nu: 10.0 };
    assert!((decide::signal(&Read { x: 3.0, se: 2.0, nu: 10.0 }, Some(&up)) - 1.0).abs() < 0.01);
}

/// LIMIT-P (spec 4.3 (c)): a look with model room (A < ε) and none left with the step (A² + c² ≥ ε²) makes the level
/// not standable -- the count none --, not dropped from the count as `need_of` drops it; a look with A ≥ ε is not
/// chased at any τ and leaves the count alone.
#[test]
fn limit_p_no_room_is_not_standable() {
    use motion_stats::{Account, Look};
    let look = |model: f64, step: f64| Look {
        output: 1,
        quantity: Quantity::Loss,
        account: Account { model, step, statistics: 0.02, target: 1.0 },
        read: Read { x: model.hypot(step), se: 0.01, nu: 10.0 },
    };
    assert!(need_of(88, &Estimate { value: 0.0, se: Some(0.01), groups: 11 }, 1.0 - 0.25 - 0.81).is_none(), "need_of drops it");
    assert_eq!(crate::product::stop_count(&[look(0.5, 0.9), look(0.1, 0.1)], 88, 88), None, "no room: not standable");
    assert_eq!(crate::product::stop_count(&[look(0.5, 0.5), look(0.1, 0.1)], 88, 88), Some(88));
    assert_eq!(crate::product::stop_count(&[look(1.2, 0.5), look(0.1, 0.1)], 88, 88), Some(88), "A ≥ ε: not chased");
}

/// LIMIT-P part 3 (§11): standing's count in expectation over the reads' own distribution. A total T whose target
/// follows its estimate: far from the pole (c well under the floor T_sc) the expectation stays near the count on the
/// read; near it (c/ε = 0.95, c above T_sc) it is many times that count -- the target falls with T̂ on part of the
/// draws --, and bounded by the cap; a look with no room on the read is not standable.
#[test]
fn limit_p_standing_counts_in_expectation() {
    use crate::product::{expected_count, stop_count, Aim, Drift};
    use motion_stats::{Account, Look};
    let (t, t_sc, se) = (100.0, 10.86, 5.0);
    let eps = crate::looks::temperature_target(t, t_sc);
    let look = |step: f64| Look {
        output: 1,
        quantity: Quantity::Temperature,
        account: Account { model: 0.0, step, statistics: 2.2 * se, target: eps },
        read: Read { x: step, se, nu: 10.0 },
    };
    let drift = [Drift { value: t, aim: Aim::Temperature(t_sc) }];
    let far = look(0.3 * eps);
    let (e, p) = expected_count(&[far], &drift, 88, 88).expect("standable");
    assert_eq!(Some(p), stop_count(&[far], 88, 88));
    assert!(e >= 0.8 * p as f64 && e <= 2.0 * p as f64, "far from the pole: {e} against {p}");
    let near = look(0.95 * eps);
    let (e, p) = expected_count(&[near], &drift, 88, 88).expect("standable on the read");
    assert!(e > 2.0 * p as f64 && e <= motion_core::units::MOST_TRAJECTORIES as f64, "near the pole: {e} against {p}");
    assert!(expected_count(&[look(1.01 * eps)], &drift, 88, 88).is_none(), "no room on the read");
}

/// LIMIT-P part 3 (§12): with the level above's read, the part of the group means' variance that moves as τ^{2p} is
/// split off: made-up reads from v = v₀ + v₁ at τ and v₀ + 2^{2p}v₁ at 2τ give the next level's far end on
/// v₀ + v₁/2^{2p}; without the level above, all of v stays.
#[test]
fn limit_p_the_split_moves_with_tau() {
    let (g, mu, v0, v1) = (11.0, 0.5, 1.0, 3.0);
    let carry = 2_f64.powi(2 * motion_core::units::ORDER);
    let own = Read { x: mu, se: decide::spread(mu, v0 + v1, g), nu: g - 1.0 };
    let up = Read { x: mu * carry, se: decide::spread(mu * carry, v0 + carry * v1, g), nu: g - 1.0 };
    let tail = Booking::One.tail(g - 1.0, 1);
    let want = |v: f64| mu / carry + tail * decide::spread(mu / carry, v, g);
    let split = decide::far_after(&own, Some(&up), g, 1.0 / carry, Booking::One, 1);
    assert!((split / want(v0 + v1 / carry) - 1.0).abs() < 1e-9, "split: {split} against {}", want(v0 + v1 / carry));
    let whole = decide::far_after(&own, None, g, 1.0 / carry, Booking::One, 1);
    assert!((whole / want(v0 + v1) - 1.0).abs() < 1e-9, "no level above: {whole}");
    let doubled = decide::far_after(&own, Some(&up), 2.0 * g, 1.0, Booking::One, 1);
    assert!((doubled / (mu + Booking::One.tail(2.0 * g - 1.0, 1) * decide::spread(mu, v0 + v1, 2.0 * g)) - 1.0).abs() < 1e-9, "doubling keeps v");
}
