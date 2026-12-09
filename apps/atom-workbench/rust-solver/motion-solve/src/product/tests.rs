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
        quantity: Quantity::Loss,
        account: Account { model, step, statistics, target },
        read,
    };
    let items = items(&[look(0.01, 0.0, 0.02, 0.05), look(0.0, 0.03, 0.0, 0.1)]);
    assert_eq!(items.len(), 3);
    assert!((items[0].estimate - 0.2).abs() < 1e-15);
    assert!((items[1].estimate - 0.3).abs() < 1e-15);
    assert!((items[2].estimate - 0.4).abs() < 1e-15);
    // A look with no number (no estimate: no target; or a part unread) is the hints', not an item's largest share --
    // a NaN item made the app refuse the whole result.
    let read = super::items(&[look(0.01, 0.0, 0.02, 0.05), look(f64::NAN, f64::NAN, f64::INFINITY, f64::NAN), look(0.0, f64::NAN, f64::INFINITY, 0.05)]);
    assert!(read.iter().all(|i| i.estimate.is_finite()), "{read:?}");
    assert!((read[0].estimate - 0.2).abs() < 1e-15 && read[1].estimate == 0.0 && (read[2].estimate - 0.4).abs() < 1e-15);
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
    let rebook = Rebook { looks: vec![look(Quantity::Row(0), 0.001, 0.003), look(Quantity::Loss, 0.002, 0.004), look(Quantity::Row(1), 0.001, 0.003)], rows: vec![(0, 2.0, 0.001), (2, 2.0, 0.001)] };
    let errors = ModelAccount { times: vec![(2.0, vec![(Quantity::Row(0), 0.02, 0.03)])], flags: Vec::new(), lines: None };
    let got = rebook.with(&errors);
    assert_eq!(got[0].account.model, 0.02 + 0.001);
    assert_eq!(got[0].read.x, (0.02f64 + 0.001).hypot(0.003));
    assert_eq!((got[0].read.se, got[0].read.nu, got[0].account.statistics), (0.002, 7.0, 0.01));
    assert_eq!(got[1], rebook.looks[1], "not a row: as built");
    assert!(got[2].account.model.is_nan() && got[2].read.x.is_nan(), "a row not read: no number");
}

/// The rebooked looks -- what the pilot's count and the model error's pricing read -- are the controlled quantities'
/// alone (`looks::controlled`), in the ledger's order.
#[test]
fn only_the_controlled_quantities_looks_are_rebooked() {
    use motion_atom::Control;
    let estimate = motion_stats::Estimate { value: 0.1, se: Some(0.01), groups: 11 };
    let pending: Vec<Pending> = [Quantity::Row(0), Quantity::Row(1), Quantity::Loss, Quantity::Temperature]
        .into_iter()
        .map(|quantity| Pending { output: 1, t: 2.0, quantity, estimate, target: 0.05, strict: 0.001, parts: [("", 0.0); 4], step: 0.002 })
        .collect();
    let tally = Tally::default();
    let of = |control| Rebook::of(pending.clone(), &tally, control);
    let all = of(Control::ALL);
    assert_eq!(all.looks.iter().map(|l| l.quantity).collect::<Vec<_>>(), pending.iter().map(|p| p.quantity).collect::<Vec<_>>());
    assert_eq!(all.rows.iter().map(|r| r.0).collect::<Vec<_>>(), [0, 1]);
    let t = of(Control { temperature: true, loss: false, populations: false });
    assert_eq!(t.looks, [all.looks[3]]);
    assert!(t.rows.is_empty());
    let rows = of(Control { temperature: false, loss: false, populations: true });
    assert_eq!(rows.looks, all.looks[..2]);
    assert_eq!(rows.rows, all.rows);
    assert!(of(Control { temperature: false, loss: false, populations: false }).looks.is_empty());
}

/// The unseen share's count is a need where the loss or a population is controlled, and none where only T is: on a
/// look of T within its target the count is the trajectories read on, however few.
#[test]
fn the_unseen_shares_need_is_the_probabilities_alone() {
    assert_eq!(unseen_need([Quantity::Temperature].into_iter()), Vec::<f64>::new());
    assert_eq!(unseen_need([Quantity::Temperature, Quantity::Loss].into_iter()), vec![unseen_count()]);
    assert_eq!(unseen_need([Quantity::Row(3)].into_iter()), vec![unseen_count()]);
    // A look not yet within on 24 trajectories, its need 40: the next batch 16 with T alone, 24 (towards the unseen
    // share's 80) with the loss beside.
    let look = |quantity: Quantity, statistics: f64| Look {
        output: 1,
        quantity,
        account: Account { model: 0.0, step: 0.0, statistics, target: 1.0 },
        read: motion_stats::Read { x: 0.0, se: statistics / own_interval(&motion_stats::Estimate { value: 0.0, se: Some(1.0), groups: 3 }), nu: 2.0 },
    };
    let alone = stop_count(&[look(Quantity::Temperature, 1.2)], 24, 24).expect("reached");
    let beside = stop_count(&[look(Quantity::Temperature, 1.2), look(Quantity::Row(0), 0.0)], 24, 24).expect("reached");
    assert!(alone < unseen_count() as usize, "{alone}");
    assert!(beside >= alone, "{beside} {alone}");
}
