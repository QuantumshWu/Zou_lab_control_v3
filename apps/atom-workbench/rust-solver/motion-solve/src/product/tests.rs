use super::*;
use motion_core::units::GROUP;

#[test]
fn batch_size_at_most_doubles_in_whole_groups() {
    assert_eq!(batch_size(88, &[1000.0]), 88, "at most doubling");
    assert_eq!(batch_size(88, &[100.0]), 16, "12 more, rounded up to whole groups");
    assert_eq!(batch_size(88, &[10.0]), GROUP, "needs met, the evidence undecided: one group");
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
fn fast_items_only_where_drawn() {
    assert!(fast_items((0.0, 0.0)).is_empty());
    let v = fast_items((0.02, 0.0));
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].estimate, 0.02);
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
}

/// X̄(t) is the held atoms' mean ∫x dt to the time (`13_node.md` §4, the old engine's `deviation_at`; AUDIT2_FINAL E10:
/// the whole run's X̄ at every time ate the target): an atom lost before t and a time no atom is held at take nothing.
#[test]
fn held_deviation_is_the_held_atoms_mean_to_the_time() {
    use crate::testkit::{outcome, reading, trajectory};
    use motion_step::Fate;
    let at = |t: f64, held: bool, x: f64| motion_step::Reading { deviation: (x, 2.0 * x), ..reading(t, held, vec![1.0], [0.0; 3]) };
    let runs = vec![
        (trajectory(0, 3.0), outcome(Fate::Held, vec![at(1.0, true, 0.1), at(2.0, true, 0.3)], 0.0, 0, 0.0)),
        (trajectory(1, 3.0), outcome(Fate::Held, vec![at(1.0, true, 0.2), at(2.0, true, 0.5)], 0.0, 0, 0.0)),
        (trajectory(2, 3.0), outcome(Fate::Lost { t: 1.5 }, vec![at(1.0, true, 0.6), at(2.0, false, 0.9)], 0.0, 0, 0.0)),
    ];
    let close = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-15 && (a.1 - b.1).abs() < 1e-15;
    assert!(close(held_deviation(&runs, 1.0), (0.3, 0.6)));
    assert!(close(held_deviation(&runs, 2.0), (0.4, 0.8)));
    assert_eq!(held_deviation(&runs, 2.5), (0.0, 0.0));
}

/// |dO/dt| is the neighbours' difference over their span (the old engine's `deviation_at`), one-sided at the last
/// output: a noise that alternates from output to output does not read as a slope.
#[test]
fn the_slope_is_the_neighbours_difference_over_their_span() {
    let at = |t: f64, loss: f64| Outputs {
        t,
        loss: motion_stats::Estimate { value: loss, se: None, groups: 0 },
        rows: vec![],
        temperature: [None; 3],
        temperature_total: None,
        velocity: [None; 3],
        push: [None; 3],
        occupation: [None; 3],
        path: [None; 3],
        uncounted: 0.0,
    };
    // A line 0.01/µs with ±0.05 alternating on it.
    let outputs: Vec<Outputs> = (0..5).map(|k| at(10.0 * k as f64, 0.01 * 10.0 * k as f64 + if k % 2 == 0 { 0.05 } else { -0.05 })).collect();
    for k in 1..4 {
        assert!((slope(&outputs, k, Quantity::Loss) - 0.01).abs() < 1e-12, "{k}: {}", slope(&outputs, k, Quantity::Loss));
    }
    // The last: one-sided, (0.45 − 0.25)/10.
    assert!((slope(&outputs, 4, Quantity::Loss) - 0.02).abs() < 1e-12);
    assert_eq!(slope(&outputs, 1, Quantity::Temperature), 0.0);
}

/// The lift's tail is in the reading's account (AUDIT2_FINAL; `13_node.md` §3.2): the held readings' bounds
/// (`Reading::lifted`) over the counted trajectories -- a lost one counts, its rows none -- are a strict part of the shown
/// rows' A, and of nothing else (the loss, T and the motion read no lift). The node's generator and deviation do not
/// change by it: `motion_model`'s `model_lift_leaves_the_node_unchanged`.
#[test]
fn the_lifts_tail_is_in_the_readings_account() {
    use crate::testkit::{outcome, reading, trajectory};
    use motion_step::Fate;
    let at = |t: f64, held: bool, lifted: f64| motion_step::Reading { lifted, ..reading(t, held, vec![1.0], [0.0; 3]) };
    let runs = vec![
        (trajectory(0, 3.0), outcome(Fate::Held, vec![at(1.0, true, 0.002), at(2.0, true, 0.004)], 0.0, 0, 0.0)),
        (trajectory(1, 3.0), outcome(Fate::Held, vec![at(1.0, true, 0.004), at(2.0, true, 0.002)], 0.0, 0, 0.0)),
        (trajectory(2, 3.0), outcome(Fate::Lost { t: 1.5 }, vec![at(1.0, true, 0.006)], 0.0, 0, 0.0)),
    ];
    assert!((held_lift(&runs, 1.0) - 0.004).abs() < 1e-15);
    assert!((held_lift(&runs, 2.0) - 0.002).abs() < 1e-15, "the lost one counted, its rows none");
    assert_eq!(held_lift(&runs, 2.5), 0.0);
    let s = Strict { uncounted: 0.0, dropped: 0.0, deviation: (0.0, 0.0), rate: (0.0, 0.0), lifted: 0.003, kinetic: 0.0, fast: 0.0 };
    assert_eq!(s.bound(Quantity::Row(3), 0.4, 0.0, [0.0; 3], [0.0; 3]), 0.003);
    assert_eq!(s.bound(Quantity::Loss, 0.1, 0.0, [0.0; 3], [0.0; 3]), 0.0);
    assert_eq!(s.bound(Quantity::Temperature, 10.0, 0.0, [0.0; 3], [0.0; 3]), 0.0);
    assert_eq!(s.bound(Quantity::Velocity(0), 0.1, 0.0, [1.0; 3], [0.0; 3]), 0.0);
}
