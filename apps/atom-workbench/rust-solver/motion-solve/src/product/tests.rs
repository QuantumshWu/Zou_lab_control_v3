use super::*;
use motion_core::units::GROUP;

#[test]
fn batch_size_at_most_doubles_in_whole_groups() {
    assert_eq!(batch_size(88, &[1000.0]), 88, "at most doubling");
    assert_eq!(batch_size(88, &[100.0]), 16, "12 more, rounded up to whole groups");
    assert_eq!(batch_size(88, &[10.0]), GROUP, "needs met, the stop not yet reached: one group");
    let near = MOST_TRAJECTORIES as usize - 8;
    assert_eq!(batch_size(near, &[1e9]), 8, "within the cap");
    assert_eq!(batch_size(MOST_TRAJECTORIES as usize, &[1e9]), 0);
    for (n, need) in [(88, 97.0), (96, 1e5), (800, 803.0)] {
        let b = batch_size(n, &[need]);
        assert_eq!(b % GROUP, 0);
        assert!(b <= n);
    }
}

#[test]
fn items_take_each_part_at_its_largest_share() {
    let read = motion_stats::Read { x: 0.0, se: 0.0, nu: 1.0 };
    let look = |model: f64, step: f64, statistics: f64, target: f64| Look {
        output: 1,
        quantity: Quantity::Row(0),
        account: Account { model, step, statistics, target },
        read,
    };
    let items = items(&[look(0.01, 0.0, 0.02, 0.05), look(0.0, 0.03, 0.0, 0.1)]);
    assert_eq!(items.len(), 3);
    let share = |i: usize| items[i].estimate.expect("every part read");
    assert!((share(0) - 0.2).abs() < 1e-15);
    assert!((share(1) - 0.3).abs() < 1e-15);
    assert!((share(2) - 0.4).abs() < 1e-15);
    // What has no number is none, never zero (the rule of 2026-12-09): a part unread at a look that has an estimate
    // makes its item none -- the step's share before the pilot has settled was 0 here, and the app's table read it as
    // a true zero. A look with nothing to estimate (no target: fewer than two atoms held) is no part of any item. The
    // app reads a none as unread (solver-types.ts readMotionResult), no longer as a refusal of the whole result.
    let read = super::items(&[look(0.01, 0.0, 0.02, 0.05), look(f64::NAN, f64::NAN, f64::INFINITY, f64::NAN), look(0.0, f64::NAN, f64::INFINITY, 0.05)]);
    assert_eq!(read.iter().map(|i| i.estimate.is_some()).collect::<Vec<_>>(), [true, false, false], "{read:?}");
    assert!((read[0].estimate.unwrap() - 0.2).abs() < 1e-15);
    let none = super::items(&[look(0.01, 0.0, 0.02, 0.05), look(f64::NAN, f64::NAN, f64::INFINITY, f64::NAN)]);
    assert!(none.iter().all(|i| i.estimate.is_some()), "a look with nothing to estimate leaves the items read: {none:?}");
}

/// The lift's tail is a strict part of the shown rows' A, and of nothing else (the loss and T read no
/// lift); its value at a time is the tally's (`tally::tests`).
#[test]
fn the_lifts_tail_is_in_the_readings_account() {
    let s = Strict { uncounted: 0.0, dropped: 0.0, deviation: 0.0, rate: 0.0, lifted: 0.003, kinetic: 0.0 };
    assert_eq!(s.bound(Quantity::Row(3), 0.4, 0.0, [0.0; 3]), 0.003);
    assert_eq!(s.bound(Quantity::Loss, 0.1, 0.0, [0.0; 3]), 0.0);
    assert_eq!(s.bound(Quantity::Temperature, 10.0, 0.0, [0.0; 3]), 0.0);
}

/// A ledger's booked looks on another model account (`Rebook::with`): a row look's A is the account's booked A plus
/// its strict bound, its read the whole of A and c; a row the account does not read is no number; the other looks as
/// built.
#[test]
fn a_rebooked_ledger_sets_the_rows_a_alone() {
    use motion_stats::Read;
    let look = |quantity, model: f64, step: f64| Look { output: 1, quantity, account: Account { model, step, statistics: 0.01, target: 0.05 }, read: Read { x: model.hypot(step), se: 0.002, nu: 7.0 } };
    let rebook = Rebook { looks: vec![look(Quantity::Row(0), 0.001, 0.003), look(Quantity::Temperature, 0.002, 0.004), look(Quantity::Row(1), 0.001, 0.003)], rows: vec![(0, 2.0, 0.001), (2, 2.0, 0.001)] };
    let errors = ModelAccount { times: vec![(2.0, vec![(Quantity::Row(0), 0.02, 0.03)])], flags: Vec::new(), lines: None, parts: Vec::new() };
    let got = rebook.with(&errors);
    assert_eq!(got[0].account.model, 0.02 + 0.001);
    assert_eq!(got[0].read.x, (0.02f64 + 0.001).hypot(0.003));
    assert_eq!((got[0].read.se, got[0].read.nu, got[0].account.statistics), (0.002, 7.0, 0.01));
    assert_eq!(got[1], rebook.looks[1], "not a row: as built");
    assert!(got[2].account.model.is_nan() && got[2].read.x.is_nan(), "a row not read: no number");
}
