use super::*;
use crate::testkit::{outcome, trajectory};
use motion_core::units::GROUP;
use motion_step::Fate;

#[test]
fn ladder_halves_from_half_the_run_and_takes_the_largest_stable_rung_within_the_prior() {
    let l = ladder_by(64.0, 5.0, &|tau| tau < 9.0).unwrap();
    assert_eq!(&l.rungs[..4], &[32.0, 16.0, 8.0, 4.0]);
    for w in l.rungs.windows(2) {
        assert_eq!(w[1], w[0] / 2.0);
    }
    assert!(64.0 / l.rungs.last().unwrap() <= MOST_STEPS as f64);
    // 8 is stable but its double 16 is not; 4 lies within the prior 5 and its double 8 is stable.
    assert_eq!(l.rungs[l.first], 4.0);
    assert_eq!(l.onto(100.0), Some(l.first), "never above the first level");
    assert_eq!(l.rungs[l.onto(3.0).unwrap()], 2.0);
    assert_eq!(l.rungs[l.below(l.first).unwrap()], 2.0);
}

#[test]
fn ladder_refuses_when_unstable_to_the_bottom() {
    assert!(ladder_by(1.0, f64::INFINITY, &|_| false).is_err());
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
