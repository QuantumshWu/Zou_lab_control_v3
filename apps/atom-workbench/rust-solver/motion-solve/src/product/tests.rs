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
        account: Account { model, step, statistics, target, range: f64::INFINITY },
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

/// A look its range settles (`Look::settled`): never chased, never room-less -- no count is asked for it, and a step
/// error past its target (a companion that lost the atoms) leaves the level standable; no part of an item.
#[test]
fn a_settled_look_asks_no_count() {
    use motion_stats::Read;
    let settled = Look {
        output: 1,
        quantity: Quantity::Temperature,
        account: Account { model: 1.0, step: 80.0, statistics: 30.0, target: 50.0, range: 40.0 },
        read: Read { x: 80.0, se: 10.0, nu: 7.0 },
    };
    let open = Look { account: Account { range: f64::INFINITY, ..settled.account }, ..settled };
    assert!(!chaseable(&settled) && !roomless(&settled));
    assert!(roomless(&open), "unsettled, the same step leaves no room");
    assert_eq!(stop_count(&[open], 64, 64), None);
    assert_eq!(stop_count(&[settled], 64, 64), Some(64));
    let row = Look { quantity: Quantity::Row(0), account: Account { model: 0.01, step: 0.0, statistics: 0.02, target: 0.05, range: f64::INFINITY }, ..settled };
    let shares = items(&[row, Look { account: Account { step: f64::NAN, ..settled.account }, ..settled }]);
    assert!(shares.iter().all(|i| i.estimate.is_some()), "the settled look's unread step is no item's: {shares:?}");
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
    let look = |quantity, model: f64, step: f64| Look { output: 1, quantity, account: Account { model, step, statistics: 0.01, target: 0.05, range: f64::INFINITY }, read: Read { x: model.hypot(step), se: 0.002, nu: 7.0 } };
    let rebook = Rebook { looks: vec![look(Quantity::Row(0), 0.001, 0.003), look(Quantity::Temperature, 0.002, 0.004), look(Quantity::Row(1), 0.001, 0.003)], rows: vec![(0, 2.0, 0.001), (2, 2.0, 0.001)] };
    let errors = ModelAccount { times: vec![(2.0, vec![(Quantity::Row(0), 0.02, 0.03)])], flags: Vec::new(), lines: None, parts: Vec::new() };
    let got = rebook.with(&errors);
    assert_eq!(got[0].account.model, 0.02 + 0.001);
    assert_eq!(got[0].read.x, (0.02f64 + 0.001).hypot(0.003));
    assert_eq!((got[0].read.se, got[0].read.nu, got[0].account.statistics), (0.002, 7.0, 0.01));
    assert_eq!(got[1], rebook.looks[1], "not a row: as built");
    assert!(got[2].account.model.is_nan() && got[2].read.x.is_nan(), "a row not read: no number");
}

#[test]
fn priced_counts_reuse_only_the_fixed_targets() {
    let make = |i: usize, quantity, se, target| Look {
        output: i, quantity,
        account: Account { model: 0.002, step: 0.003, statistics: 0.0, target, range: f64::INFINITY },
        read: motion_stats::Read { x: 0.0, se, nu: 9.0 },
    };
    let rows: Vec<_> = (0..32).map(|i| make(i, Quantity::Row(i), 0.003 * (i % 12) as f64, 0.05)).collect();
    let t = make(1, Quantity::Temperature, 6.0, 10.0);
    let moving = [(&t, Drift { aim: Aim::Temperature(1.0), held: 0.95, value: 100.0 })];
    let fixed: Vec<_> = rows.iter().collect();
    let all: Vec<_> = rows.iter().map(|l| (l, Drift { aim: Aim::Fixed, held: 1., value: 0. })).chain(moving).collect();
    let cache: Vec<_> = (0..=MOST_TRAJECTORIES as usize / GROUP).map(|_| std::sync::OnceLock::new()).collect();
    for z in [0., -5., 2.5, -1., 5.] {
        let expected = drawn_count(&[], &all, z, 80, 80, &[]);
        assert_eq!(drawn_count(&fixed, &moving, z, 80, 80, &cache), expected);
    }
    assert!(cache[10].get().is_some());
}

#[test]
fn the_projected_stop_matches_a_materialized_ledger() {
    let target = 0.05;
    for se in [0.0, 0.01, 0.05, f64::INFINITY] {
        for groups in [1, 2, 15, 150] {
            let e = motion_stats::Estimate { value: 0.0, se: Some(se), groups };
            let mut l = Look {
                output: 1, quantity: Quantity::Row(0), read: read_of(0.0, 0.0, &e),
                account: Account { model: 0.0, step: 0.0, statistics: own_interval(&e), target, range: f64::INFINITY },
            };
            let expected = Ledger::new(vec![l]).stop();
            let mut demand = Demand { within: true, need: 0.0 };
            let unit = own_interval(&motion_stats::Estimate { se: Some(1.0), ..e });
            demand.add(&l, target, groups * GROUP, 1.0, unit).unwrap();
            assert_eq!(demand.within, expected == Verdict::Within);
            l.account.step = target;
            assert!(demand.add(&l, target, groups * GROUP, 1.0, unit).is_none());
        }
    }
}

#[test]
fn a_level_without_a_usable_pair_has_no_step_error_estimate() {
    let short = Settled { tau: 0.25, rung: 2, groups: 20, tally: Tally::default(), step_errors: Vec::new(), short: true };
    for q in [Quantity::Row(0), Quantity::Temperature, Quantity::Loss] {
        assert!(step_of(Some(&short), 1, q).is_nan());
    }
}
