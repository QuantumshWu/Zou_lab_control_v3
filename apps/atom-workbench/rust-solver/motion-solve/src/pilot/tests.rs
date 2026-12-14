use motion_core::larger;
use super::*;
use crate::looks::{need_on, own_interval};
use motion_stats::Estimate;
use crate::testkit::{outcome, reading, tally, trajectory};
use motion_atom::Trap;
use motion_step::Fate;

fn schedule() -> Schedule {
    let trap = Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0, 1.0, 1.0] };
    Schedule::new(&[0.0, 0.5, 1.0], &trap, 1e-3, 0.0)
}

/// Four groups of two trajectories, held and read at the outputs t = 0.5 and 1 with row 0
/// at `row0` and κ by the group.
fn runs(row0: f64, end: f64) -> Vec<(Trajectory, Outcome)> {
    (0..8u64)
        .map(|n| {
            let mut rows = vec![0.0; 32];
            rows[0] = row0;
            rows[1] = 1.0 - row0;
            let kappa = [0.1 * (n / 2) as f64, 0.2, 0.3];
            let readings = [0.5, 1.0].iter().map(|&t| reading(t, rows.clone(), kappa)).collect();
            (trajectory(4 * n, end), outcome(Fate::Held, readings, 10.0, 0))
        })
        .collect()
}

/// The pair's read at each output (FINAL §2.6; the old engine's `between` at one time): equal levels read zero, every
/// look within; a shift δ in row 0 at every time and in every group reads (δ/3)²/ε² over STEP_SHARE² at each output
/// with no spread, within or clearly beyond by its size; the ledger's c is the output's own far end, and an output the
/// pair has no look at has none.
#[test]
fn pair_reads_the_square_of_the_level_error_at_each_output() {
    let s = schedule();
    let candidates = [0.5, 1.0];
    let level = |row0: f64| tally(runs(row0, s.end), &candidates);
    let same = pair(&s, &level(0.5), &level(0.5), None);
    assert!(!same.reads.is_empty());
    for (l, r) in same.looks.iter().zip(&same.reads) {
        assert!(l.at == 0.5 || l.at == 1.0);
        assert!(r.x == 0.0 && r.se == 0.0, "{:?} {r:?}", l.quantity);
    }
    assert_eq!(same.verdict(), Verdict::Within);
    // The loss is reported, no look of the step's choice: read beside at every output, booked by `step_errors_at`.
    assert!(same.looks.iter().all(|l| l.quantity != Quantity::Loss));
    assert_eq!(same.reported.iter().map(|(l, _)| (l.at, l.quantity)).collect::<Vec<_>>(), [(0.5, Quantity::Loss), (1.0, Quantity::Loss)]);
    let e = Estimate { value: 0.0, se: Some(0.0), groups: 4 };
    let at = |t: f64| Outputs { t, loss: e, rows: vec![e; 32], temperature: [None; 3], temperature_total: None, occupation: [None; 3], path: [None; 3], uncounted: 0.0 };
    let c = step_errors_at(&same, &[at(0.0), at(0.5), at(1.0)], &s.scales);
    assert!(c[0].is_empty() && c[1].contains(&(Quantity::Loss, 0.0)) && c[2].contains(&(Quantity::Loss, 0.0)), "{c:?}");
    for (delta, verdict) in [(0.03, Verdict::Within), (0.3, Verdict::Beyond)] {
        let read = pair(&s, &level(0.5 + delta), &level(0.5), None);
        let expected = (delta / 3.0 / POPULATION_TARGET).powi(2) / (STEP_SHARE * STEP_SHARE);
        for t in candidates {
            let i = read.looks.iter().position(|l| l.quantity == Quantity::Row(0) && l.at == t).unwrap();
            assert!((read.reads[i].x - expected).abs() < 1e-9 * expected, "{} vs {expected}", read.reads[i].x);
            assert!((read.share_at(t, Quantity::Row(0)).unwrap() * POPULATION_TARGET - delta / 3.0).abs() < 1e-9);
        }
        assert_eq!(read.verdict(), verdict);
        assert_eq!(read.share_at(0.2, Quantity::Row(0)), None, "no output there: no look");
    }
}

/// Only two output times (B5): the one after t = 0 reads its own step error, not zero.
#[test]
fn two_output_times_read_the_step_error() {
    let trap = Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0, 1.0, 1.0] };
    let s = Schedule::new(&[0.0, 1.0], &trap, 1e-3, 0.0);
    let level = |row0: f64| tally(runs(row0, s.end).into_iter().map(|(t, mut o)| { o.readings.retain(|r| r.t == 1.0); (t, o) }).collect(), &[1.0]);
    let read = pair(&s, &level(0.6), &level(0.5), None);
    let c = read.share_at(1.0, Quantity::Row(0)).expect("the last output is read");
    assert!((c * POPULATION_TARGET - 0.1 / 3.0).abs() < 1e-9, "{c}");
}

/// A read of no number (a value the pair cannot read) has no far end and books no c: never zero.
#[test]
fn an_unread_look_books_no_number() {
    let read = PairRead {
        looks: vec![PairLook { at: 1.0, quantity: Quantity::Row(0) }],
        reads: vec![Read { x: f64::NAN, se: f64::NAN, nu: 10.0 }],
        upper: vec![None],
        ..PairRead::default()
    };
    assert!(read.far(0).is_nan() && read.step_share(0).is_nan());
    assert!(read.share_at(1.0, Quantity::Row(0)).unwrap().is_nan());
    let ahead = decide::ahead(&read, &[None]);
    assert!(ahead.now[0].is_nan() && ahead.double[0].is_nan() && ahead.finer[0].is_nan());
}

/// A look the companion lacks (`companion_lacks`): T the level reads on all its groups and without each, the
/// companion none, having lost the level's atoms beyond the noise -- counted at each output, the read no size. Not
/// where the level itself cannot read T without a group, nor where the companion is short of atoms by chance (its
/// loss the level's within the noise), nor where the companion reads T.
#[test]
fn a_look_the_companion_lacks_makes_the_read_no_size() {
    let s = schedule();
    let at = |t: f64, loss: f64, temperature: bool| {
        let e = |value: f64| Estimate { value, se: Some(0.01), groups: 4 };
        Outputs { t, loss: e(loss), rows: vec![e(0.5); 2], temperature: [None; 3], temperature_total: temperature.then(|| e(50.0)), occupation: [None; 3], path: [None; 3], uncounted: 0.0 }
    };
    // Four groups of equal size by their loss shares: the whole and each leave-one-out set the mean of its groups'.
    let leaves = |losses: [f64; 4], whole: bool, without: [bool; 4]| {
        move |t: f64| {
            let mean = |skip: Option<usize>| {
                let kept: Vec<f64> = (0..4).filter(|&i| Some(i) != skip).map(|i| losses[i]).collect();
                kept.iter().sum::<f64>() / kept.len() as f64
            };
            (at(t, mean(None), whole), (0..4).map(|i| at(t, mean(Some(i)), without[i])).collect::<Vec<_>>(), Work::default())
        }
    };
    let held = leaves([0.6, 0.7, 0.65, 0.7], true, [true; 4]);
    let emptied = leaves([1.0; 4], false, [false; 4]);
    let read = pair_core(&s, 4, &s.scales, &held, &emptied, None);
    assert_eq!(read.lacking, 2, "T at both outputs");
    let thin = leaves([0.6, 0.7, 0.65, 0.7], true, [true, true, false, true]);
    assert_eq!(pair_core(&s, 4, &s.scales, &thin, &emptied, None).lacking, 0, "the level cannot read T without a group");
    let nearly = leaves([0.95, 1.0, 0.9, 1.0], true, [true; 4]);
    assert_eq!(pair_core(&s, 4, &s.scales, &nearly, &emptied, None).lacking, 0, "short by chance: the gap within the noise");
    assert_eq!(pair_core(&s, 4, &s.scales, &held, &held, None).lacking, 0, "the companion reads T");
    // Nearly every atom lost (3.75 % held) at T 50 µK: the companion's lack without a ceiling; under a ceiling of
    // 100 µK the range settles T (R = 50 µK within δT/h ≈ 168 µK, `looks::settled`) -- read as a reported look, for
    // its account alone, never a lack.
    let few = leaves([0.95, 0.97, 0.96, 0.97], true, [true; 4]);
    assert_eq!(pair_core(&s, 4, &s.scales, &few, &emptied, None).lacking, 2);
    let capped = Scales { ceiling: 100.0, ..s.scales };
    let read = pair_core(&s, 4, &capped, &few, &emptied, None);
    assert_eq!(read.lacking, 0);
    assert!(read.looks.iter().all(|l| l.quantity != Quantity::Temperature), "in no verdict, price or count");
    assert_eq!(read.reported.iter().filter(|(l, _)| l.quantity == Quantity::Temperature).map(|(l, _)| l.at).collect::<Vec<_>>(), [0.5, 1.0]);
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
    assert_eq!(first_rung(&ladder, 1.0, &[r(16.0, 0.1)], true), 1, "beyond: τ* = 0.5");
    assert_eq!(first_rung(&ladder, 1.0, &[r(0.5, 0.1)], true), 0, "within: the first");
    assert_eq!(first_rung(&ladder, 1.0, &[r(256.0, 1000.0)], true), 0, "unclear: the first, not the prediction 0.25");
    // the scout's pairs outside the range: the rung below the scout's, whatever the reads say
    assert_eq!(first_rung(&ladder, 1.0, &[r(0.5, 0.1)], false), 1);
    assert_eq!(first_rung(&ladder, 1.0, &[r(4096.0, 0.1)], false), 1, "a read that is no size predicts no step");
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

/// The decision (`decide`, spec 4.3 (a)): a read's own variance, Var(x) = 4μv/g + 2v²/(g(g − 1)) for the mean of the g
/// group means' products two by two, against a Monte Carlo of synthetic group means; and v back from se.
#[test]
fn the_read_variance_is_the_u_statistic_one() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut normal = move || (-2.0 * uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform()).cos();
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

/// The decision (spec 4.3 (b)): the prices on three made-up reads pick each way -- standable and cheapest: stand; a far end
/// near the pole on noise: double; a signal far above the room: the next level. w = [1, 0.56, 1.8] as PGC3D's.
#[test]
fn the_prices_pick_stand_double_and_finer() {
    // The product's count made up: the least start·2^k with F/5 + s²·n/N ≤ 1, s² = 1/2 on the n pairs read.
    let count = |far: &[f64], start: usize| -> Option<usize> {
        let f = far.iter().copied().fold(0.0_f64, larger);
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
        looks: vec![PairLook { at: 1.0, quantity: Quantity::Row(0) }],
        reads: vec![Read { x, se, nu: 10.0 }],
        upper: vec![None],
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
    // Nothing priced, the read held by noise (S2 5 ms rung 2's loss: the level above reads no signal): doubling lowers
    // the far end, the next level does not -- double.
    let read = level(7.418, 5.36);
    let above = Read { x: -0.442, se: 1.884, nu: 10.0 };
    let ahead = decide::ahead(&read, &[Some(above)]);
    let p = decide::price(&ahead, 88, [1.0, 0.56, 1.8], f64::INFINITY, true, true, true, &count, &stand);
    assert!(p.prices.iter().all(|x| x.is_infinite()), "{:?}", p.prices);
    assert!(ahead.double[0] < ahead.finer[0], "{:?}", ahead);
    assert_eq!(p.way, Some(decide::Way::Double));
    // Nothing priced and no way below: more pairs where room is left; else the end.
    let read = level(1e4, 1.0);
    let ahead = decide::ahead(&read, &[None]);
    assert_eq!(decide::price(&ahead, 88, [1.0, 0.56, 1.8], f64::INFINITY, true, true, false, &count, &stand).way, Some(decide::Way::Double));
    assert_eq!(decide::price(&ahead, 88, [1.0, 0.56, 1.8], f64::INFINITY, true, false, false, &count, &stand).way, None);
    // A read that is no size (the pair outside the range): whatever it says, no standing and no doubling -- the next
    // level, or the end where there is none.
    for (x, se) in [(0.2, 0.1), (1.0, 1.5), (30.0, 2.0)] {
        let ahead = decide::ahead(&level(x, se), &[None]);
        let p = decide::price(&ahead, 88, [1.0, 0.56, 1.8], f64::INFINITY, false, true, true, &count, &stand);
        assert_eq!((p.way, p.counts[0], p.counts[1]), (Some(decide::Way::Finer), None, None), "x {x}");
        assert_eq!(decide::price(&ahead, 88, [1.0, 0.56, 1.8], f64::INFINITY, false, true, false, &count, &stand).way, None, "x {x}");
    }
    // The signal is the read's own near end, whatever the level above read: a noise excursion is no signal (APP_pgc3d
    // rung 0's worst look; pgc1d −26.2 MHz rung 1's Row(7), where the level above carried down said 1.68 ± 0.21 and
    // 704 pairs read 0.11), a clear one is its near end (PGC3D 1 ms rung 0).
    assert_eq!(decide::signal(&Read { x: 3.115, se: 2.576, nu: 10.0 }), 0.0);
    assert_eq!(decide::signal(&Read { x: 1.393, se: 0.855, nu: 10.0 }), 0.0);
    let clear = Read { x: 11.346, se: 4.086, nu: 10.0 };
    assert!((decide::signal(&clear) - (11.346 - quantile(10.0, 1) * 4.086)).abs() < 1e-12 && decide::signal(&clear) > 1.0);
    // pgc1d −26.2 MHz rung 1: with the level above's read (26.911 ± 3.328) held, the next level is still said to
    // gain nothing on the noise and doubling to lower the far end.
    let held = level(1.393, 0.855);
    let ahead = decide::ahead(&held, &[Some(Read { x: 26.911, se: 3.328, nu: 10.0 })]);
    assert!(ahead.double[0] < ahead.finer[0] && ahead.finer[0] <= ahead.now[0] * (1.0 + 1e-9), "{ahead:?}");
    // So at rung 0 on noise the next level is said to gain nothing and doubling to lower the far end.
    let noisy = level(3.115, 2.576);
    let ahead = decide::ahead(&noisy, &[None]);
    assert!(ahead.double[0] < ahead.now[0] && (ahead.finer[0] - ahead.now[0]).abs() < 1e-9 * ahead.now[0], "{ahead:?}");
}

/// The decision (spec 4.3 (c)): a look with model room (A < ε) and none left with the step (A² + c² ≥ ε²) makes the level
/// not standable -- the count none --, not dropped from the count as `need_on` drops it; a look with A ≥ ε is not
/// chased at any τ and leaves the count alone.
#[test]
fn no_room_is_not_standable() {
    use motion_stats::{Account, Look};
    let look = |model: f64, step: f64| Look {
        output: 1,
        quantity: Quantity::Row(0),
        account: Account { model, step, statistics: 0.02, target: 1.0, range: f64::INFINITY },
        read: Read { x: model.hypot(step), se: 0.01, nu: 10.0 },
    };
    assert!(need_on(88, own_interval(&Estimate { value: 0.0, se: Some(0.01), groups: 11 }), 1.0 - 0.25 - 0.81).is_none(), "need_on drops it");
    assert_eq!(crate::product::stop_count(&[look(0.5, 0.9), look(0.1, 0.1)], 88, 88), None, "no room: not standable");
    assert_eq!(crate::product::stop_count(&[look(0.5, 0.5), look(0.1, 0.1)], 88, 88), Some(88));
    assert_eq!(crate::product::stop_count(&[look(1.2, 0.5), look(0.1, 0.1)], 88, 88), Some(88), "A ≥ ε: not chased");
}

/// The decision (§11): standing's count in expectation over the reads' own distribution. A total T whose target
/// follows its estimate: far from the pole (c well under the floor T_sc) the expectation stays near the count on the
/// read; near it (c/ε = 0.95, c above T_sc) it is well above that count -- the target falls with T̂ on part of the
/// draws -- and above the far look's own ratio, and bounded by the cap; a look with no room on the read is not
/// standable. (The stop takes S itself within the room, FINAL §2.8: the count on the read near the pole is already
/// the larger, so the expectation's excess over it is the smaller share of it.)
#[test]
fn standing_counts_in_expectation() {
    use crate::product::{expected_count, stop_count, Aim, Drift};
    use motion_stats::{Account, Look};
    let (t, t_sc, se) = (100.0, 10.86, 5.0);
    let eps = crate::looks::temperature_target(t, t_sc);
    let look = |step: f64| Look {
        output: 1,
        quantity: Quantity::Temperature,
        account: Account { model: 0.0, step, statistics: 2.2 * se, target: eps, range: f64::INFINITY },
        read: Read { x: step, se, nu: 10.0 },
    };
    let drift = [Drift { value: t, aim: Aim::Temperature(t_sc), held: 1.0 }];
    let far = look(0.3 * eps);
    let (e, p) = expected_count(&[far], &drift, 88, 88).expect("standable");
    assert_eq!(Some(p), stop_count(&[far], 88, 88));
    assert!(e >= 0.8 * p as f64 && e <= 2.0 * p as f64, "far from the pole: {e} against {p}");
    let far_ratio = e / p as f64;
    let near = look(0.95 * eps);
    let (e, p) = expected_count(&[near], &drift, 88, 88).expect("standable on the read");
    assert!(e > 1.5 * p as f64 && e / p as f64 > far_ratio + 0.5 && e <= motion_core::units::MOST_TRAJECTORIES as f64, "near the pole: {e} against {p}, far ratio {far_ratio}");
    assert!(expected_count(&[look(1.01 * eps)], &drift, 88, 88).is_none(), "no room on the read");
}

/// The decision (§12): with the level above's read, the part of the group means' variance that moves as τ^{2p} is
/// split off: made-up reads from v = v₀ + v₁ at τ and v₀ + 2^{2p}v₁ at 2τ give the next level's far end on
/// v₀ + v₁/2^{2p}; without the level above, all of v stays. On no signal (μ = 0, where μ̂ -- the near end -- is μ
/// exactly), so that the split alone is what is checked.
#[test]
fn the_split_moves_with_tau() {
    let (g, mu, v0, v1) = (11.0, 0.0, 1.0, 3.0);
    let carry = 2_f64.powi(2 * motion_core::units::ORDER);
    let own = Read { x: mu, se: decide::spread(mu, v0 + v1, g), nu: g - 1.0 };
    let up = Read { x: mu * carry, se: decide::spread(mu * carry, v0 + carry * v1, g), nu: g - 1.0 };
    let tail = quantile(g - 1.0, 1);
    let want = |v: f64| mu / carry + tail * decide::spread(mu / carry, v, g);
    let split = decide::far_after(&own, Some(&up), g, 1.0 / carry);
    assert!((split / want(v0 + v1 / carry) - 1.0).abs() < 1e-9, "split: {split} against {}", want(v0 + v1 / carry));
    let whole = decide::far_after(&own, None, g, 1.0 / carry);
    assert!((whole / want(v0 + v1) - 1.0).abs() < 1e-9, "no level above: {whole}");
    let doubled = decide::far_after(&own, Some(&up), 2.0 * g, 1.0);
    assert!((doubled / (mu + quantile(2.0 * g - 1.0, 1) * decide::spread(mu, v0 + v1, 2.0 * g)) - 1.0).abs() < 1e-9, "doubling keeps v");
}

/// A look is found by its output time and quantity where a search over every look finds it -- the first of two alike
/// --, and none where the pair has no such look.
#[test]
fn a_look_is_found_where_a_search_finds_it() {
    let q = [Quantity::Row(5), Quantity::Row(0), Quantity::Row(3), Quantity::Temperature];
    let mut looks: Vec<PairLook> = (1..=50).flat_map(|k| q.iter().map(move |&quantity| PairLook { at: 0.5 * k as f64, quantity })).collect();
    looks.push(PairLook { at: 3.0, quantity: Quantity::Row(5) });
    let read = PairRead { reads: vec![Read { x: 0.0, se: 0.0, nu: 1.0 }; looks.len()], upper: vec![None; looks.len()], looks, ..PairRead::default() };
    for t in [0.25, 0.5, 3.0, 17.5, 25.0, 25.5] {
        for quantity in [Quantity::Row(5), Quantity::Row(0), Quantity::Row(1), Quantity::Row(3), Quantity::Temperature] {
            let search = read.looks.iter().position(|l| l.quantity == quantity && l.at == t);
            assert_eq!(read.position(t, quantity), search, "{quantity:?} at {t}");
        }
    }
}

/// A pair is outside the asymptotic range where its own extrapolate of the loss is below zero beyond the pairs' noise
/// (`outside`), and only there.
#[test]
fn a_pair_is_outside_the_range_where_its_loss_extrapolates_below_zero() {
    // (number, the level lost it, the companion lost it); the scout's runs: the first of each group
    let scout = |companion_lost: usize| -> Vec<(u64, bool, bool)> { (0..11).map(|g| (g as u64 * 8, false, g < companion_lost)).collect() };
    // pgc1d's scan: the level holds all 11, the companion at 4.96 µs loses 3 to 9 of them. From 4 on the extrapolate
    // −k/33 is below zero by more than t(10) of its error; 3 of 11 may still be noise.
    assert!(!outside(&scout(0)) && !outside(&scout(3)));
    assert!((4..=11).all(|k| outside(&scout(k))));
    // A level's 88 pairs, 11 groups of 8: `level` and `companion` the numbers lost.
    let pairs = |level: &[u64], companion: &[u64]| -> Vec<(u64, bool, bool)> { (0..88).map(|n| (n, level.contains(&n), companion.contains(&n))).collect() };
    // the same scene on 88 pairs: none lost at 2.48 µs, 38 at 4.96 µs
    let many: Vec<u64> = (0..88).filter(|n| n % 7 < 3).collect();
    assert!(outside(&pairs(&[], &many)));
    // A scene that truly loses atoms, more at the larger step (the app's probe example: 6 of 88 against 11): the
    // extrapolate 6/88 − 5/264 is a loss, the read a size -- and stays one on any number of pairs.
    let level = [3, 17, 30, 44, 58, 71];
    let companion = [3, 9, 17, 25, 30, 44, 52, 58, 66, 71, 80];
    assert!(!outside(&pairs(&level, &companion)));
    let more = |v: &[u64], k: u64| -> Vec<u64> { (0..k).flat_map(|i| v.iter().map(move |n| n + 88 * i)).collect() };
    let fates: Vec<(u64, bool, bool)> = (0..88 * 64).map(|n| (n, more(&level, 64).contains(&n), more(&companion, 64).contains(&n))).collect();
    assert!(!outside(&fates));
    // the same losses both ways, nothing lost, one group alone: nothing shown
    assert!(!outside(&pairs(&level, &level)) && !outside(&pairs(&[], &[])) && !outside(&[(0, false, true)]));
    // the fates are matched by number, a run only one level has left out
    let (a, b) = (outcome(Fate::Held, Vec::new(), 0.0, 0), outcome(Fate::Lost { t: 1.0 }, Vec::new(), 0.0, 0));
    assert_eq!(fates_of([(0, &a), (8, &a), (16, &b)].into_iter(), [(8, &b), (0, &a)].into_iter()), vec![(0, false, false), (8, false, true)]);
}

#[test]
fn a_larger_sample_overrules_a_formerly_standable_pair() {
    // Four coarse-only losses in separate groups. The previous, smaller
    // comparison had none. Its low price cannot keep the invalid level.
    let fates: Vec<_> = (0..320).map(|n| (n, false, [163, 243, 299, 313].contains(&n))).collect();
    assert!(!outside(&fates[..160]));
    assert!(outside(&fates));
    let step = Settled { tau: 0.25, rung: 2, groups: 20, tally: Tally::default(), step_errors: vec![vec![]], short: false };
    let mut kept = vec![Candidate { step, expected: Some(616.0), on_read: Some(616), per_run: 1.0, worst: 0.86 }];
    let previous = available(&mut kept, !outside(&fates), &HashMap::new());
    assert!(kept.is_empty() && previous.is_infinite());
    let ahead = decide::Ahead { now: vec![0.1], double: vec![0.1], finer: vec![0.1] };
    let p = decide::price(&ahead, 320, [1.0, 0.5, 2.0], previous, false, true, true, &|_, n| Some(n), &|_, n| Some(n as f64));
    assert_eq!(p.way, Some(decide::Way::Finer));
    assert_eq!(p.counts[0], None);
}

#[test]
fn paths_already_run_as_companions_count_towards_the_product() {
    let level = |groups| tally((0..(groups * motion_core::units::GROUP) as u64)
        .map(|n| (trajectory(n, 1.0), outcome(Fate::Held, vec![], 1.0, 0))).collect(), &[]);
    let step = Settled { tau: 0.5, rung: 1, groups: 2, tally: Tally::default(), step_errors: vec![vec![]], short: false };
    let key = step.tau.to_bits();
    let mut candidates = vec![Candidate { step, expected: Some(40.0), on_read: Some(40), per_run: 2.0, worst: 0.4 }];
    let mut levels = HashMap::from([(key, level(2))]);
    assert_eq!(available(&mut candidates, true, &levels), 48.0);
    levels.insert(key, level(4));
    assert_eq!(available(&mut candidates, true, &levels), 16.0);
    assert_eq!(numbers_of_groups(levels[&key].groups(), 5), (32..40).collect::<Vec<u64>>());
    levels.insert(key, level(6));
    assert_eq!(available(&mut candidates, true, &levels), 0.0);
}

#[test]
fn forecasting_changes_only_the_step_column_and_the_corresponding_norm() {
    let r = |q, target, model| motion_stats::Look {
        output: 1, quantity: q,
        account: motion_stats::Account { target, model, step: 0.0, statistics: 0.01, range: f64::INFINITY },
        read: Read { x: model, se: 0.006, nu: 19.0 },
    };
    let initial = vec![r(Quantity::Row(0), 0.05, 0.004), r(Quantity::Temperature, 10.0, 0.1), r(Quantity::Row(1), 0.05, 0.002)];
    let mut projected = initial.clone();
    let slots = [Some(1), Some(0), None];
    for far in [[9.0, 0.25], [0.0, 1.0]] {
        project_steps(&mut projected, &slots, &far);
        for j in 0..2 {
            let mut expected = initial[j];
            expected.account.step = far[1-j].sqrt() * STEP_SHARE * expected.account.target;
            expected.read.x = expected.account.model.hypot(expected.account.step);
            assert_eq!(projected[j], expected);
        }
        assert!(projected[2].account.step.is_nan() && projected[2].read.x.is_nan());
        assert_eq!(projected[2].read.se, initial[2].read.se);
    }
}
