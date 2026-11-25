use super::*;
use crate::testkit::{outcome, trajectory};
use motion_core::units::GROUP;
use motion_step::Fate;

#[test]
fn ladder_takes_the_largest_even_divisor_within_the_prior_and_the_edge_then_halves() {
    // ω = 0.1: the first turn ends at τ = 10π ≈ 31.4; the prior 5.
    let inside = |tau: f64| 0.1 * tau < std::f64::consts::PI;
    let l = ladder_by(64.0, 5.0, &inside, 0.1).unwrap();
    assert_eq!(l.rungs[l.first], 64.0 / 14.0, "L/(2n) with n = ⌈64/10⌉ = 7: the largest even divisor within the prior");
    for w in l.rungs.windows(2) {
        assert_eq!(w[1], w[0] / 2.0);
    }
    assert!(64.0 / l.rungs.last().unwrap() <= MOST_STEPS as f64);
    assert_eq!(l.onto(100.0), Some(l.first), "never above the first level");
    assert_eq!(l.rungs[l.onto(2.0).unwrap()], 64.0 / 56.0);
    assert_eq!(l.below(l.first), Some(1));
}

#[test]
fn ladder_refuses_when_unstable_to_the_bottom() {
    assert!(ladder_by(1.0, f64::INFINITY, &|_| false, 1.0).is_err());
}

#[test]
fn the_first_rung_is_never_past_the_edge_nor_above_half_the_run() {
    // R1 at its own length: L = 1041.9 µs, no pattern (an infinite prior). The periodic test alone passes at L/2; the
    // first turn, ωτ < π for the rung's double, keeps the rung inside the edge.
    let stability = Stability { omega: 0.6, kick_curvature: 0.0 };
    let l = ladder(1041.9, f64::INFINITY, &stability).unwrap();
    let tau = l.rungs[l.first];
    assert!(stable(1041.9 / 2.0, &stability), "the periodic test passes past the edge");
    assert!(tau <= 1041.9 / 2.0 && 2.0 * tau * 0.6 < std::f64::consts::PI, "{tau}");
    assert!(inside(tau, &stability) && inside(2.0 * tau, &stability));
    let n = (1041.9 / (2.0 * tau)).round();
    assert_eq!(1041.9 / (2.0 * n), tau, "an even divisor of the run");
    assert!(!inside(2.0 * 1041.9 / (2.0 * (n - 1.0)), &stability), "the next larger even divisor is outside");
}

#[test]
fn scout_and_top_up_numbers_complete_the_scout_groups_first() {
    let scout = scout_numbers();
    assert_eq!(scout.len(), SCOUT_GROUPS);
    assert!(scout.iter().all(|n| n % GROUP as u64 == 0));
    let all = top_up_numbers(0, SCOUT_GROUPS * (GROUP - 1) + 10);
    assert_eq!(&all[..GROUP - 1], &(1..GROUP as u64).collect::<Vec<_>>()[..]);
    let mut every: Vec<u64> = scout.iter().chain(&all).copied().collect();
    every.sort_unstable();
    let expected: Vec<u64> = (0..(SCOUT_GROUPS * GROUP + 10) as u64).collect();
    assert_eq!(every, expected);
    let mut split = top_up_numbers(0, 5);
    split.extend(top_up_numbers(5, all.len() - 5));
    assert_eq!(split, all);
}

#[test]
fn work_per_us_runaway_and_loss_times() {
    let runs = vec![
        (trajectory(0, 10.0), outcome(Fate::Held, vec![], 100.0, 0, 0.0)),
        (trajectory(8, 10.0), outcome(Fate::Lost { t: 5.0 }, vec![], 50.0, 0, 0.0)),
    ];
    assert_eq!(work_per_us(&runs), 150.0 / 15.0);
    assert_eq!(loss_time(&runs[1].1), Some(5.0));
    assert_eq!(loss_time(&runs[0].1), None);
    assert!(!ran_away(&runs));
    let away = vec![(trajectory(0, 10.0), outcome(Fate::Unresolved { t: 0.1 }, vec![], 1.0, 0, 0.0))];
    assert!(ran_away(&away));
}
