use super::*;
use crate::testkit::{outcome, reading, tally, trajectory};
use motion_stats::{estimate, Context, Status};
use motion_step::{Fate, Reading};

fn context() -> Context {
    Context { hbar_over_mass: 1e-3, trap_frequencies: [1.0; 3] }
}

/// The tally's outputs are the estimators' on the runs' observations at the time, bit for bit (the one reading path:
/// the sums taken in the runs' order within each group), whether the runs come at once or in chunks; the runs stay,
/// their readings let go.
#[test]
fn the_tally_reads_as_the_observations_do_in_any_chunks() {
    let runs: Vec<(Trajectory, Outcome)> = (0..24u64)
        .map(|n| {
            let held = n % 5 != 3;
            let rows = vec![0.01 * n as f64, 1.0 - 0.01 * n as f64];
            let readings = if held { vec![reading(1.0, rows.clone(), [0.1 * n as f64, 0.2, -0.1 * n as f64])] } else { vec![] };
            let fate = if held { Fate::Held } else { Fate::Lost { t: 0.5 } };
            (trajectory(n, 2.0), outcome(fate, readings, 0.0, 0))
        })
        .collect();
    let observations: Vec<_> = runs.iter().map(|r| observation_at(r, 1.0)).collect();
    let direct = estimate(1.0, &observations, 3, &context());
    let whole = tally(runs.clone(), &[1.0]);
    assert_eq!(whole.estimate(1.0, &context()), direct);
    let mut chunked = Tally::new(vec![1.0], Vec::new(), vec![0.0; 2]);
    for part in runs.chunks(5) {
        chunked.add(part.to_vec());
    }
    assert_eq!(chunked.estimate(1.0, &context()), direct);
    assert_eq!(chunked.groups(), 3);
    assert_eq!(chunked.runs.len(), 24);
    assert!(chunked.runs.iter().all(|(_, o)| o.readings.is_empty()));
}

/// X̄(t) is the held atoms' mean ∫x dt to the time (`13_node.md` §4, the old engine's `deviation_at`; AUDIT2_FINAL E10):
/// an atom lost before t and a time no atom is held at take nothing.
#[test]
fn held_deviation_is_the_held_atoms_mean_to_the_time() {
    let at = |t: f64, x: f64| Reading { deviation: (x, 2.0 * x), ..reading(t, vec![1.0], [0.0; 3]) };
    let runs = vec![
        (trajectory(0, 3.0), outcome(Fate::Held, vec![at(1.0, 0.1), at(2.0, 0.3)], 0.0, 0)),
        (trajectory(1, 3.0), outcome(Fate::Held, vec![at(1.0, 0.2), at(2.0, 0.5)], 0.0, 0)),
        (trajectory(2, 3.0), outcome(Fate::Lost { t: 1.5 }, vec![at(1.0, 0.6)], 0.0, 0)),
    ];
    let t = tally(runs, &[1.0, 2.0, 2.5]);
    let close = |a: f64, b: f64| (a - b).abs() < 1e-15;
    assert!(close(t.held_deviation(1.0), 0.3));
    assert!(close(t.held_deviation(2.0), 0.4));
    assert_eq!(t.held_deviation(2.5), 0.0);
}

/// The lift's tail at a time (AUDIT2_FINAL; `13_node.md` §3.2): the held readings' bounds (`Reading::lifted`) over the
/// counted trajectories -- one lost before the time counts, with no rows.
#[test]
fn held_lift_is_over_the_counted_trajectories() {
    let at = |t: f64, lifted: f64| Reading { lifted, ..reading(t, vec![1.0], [0.0; 3]) };
    let runs = vec![
        (trajectory(0, 3.0), outcome(Fate::Held, vec![at(1.0, 0.002), at(2.0, 0.004)], 0.0, 0)),
        (trajectory(1, 3.0), outcome(Fate::Held, vec![at(1.0, 0.004), at(2.0, 0.002)], 0.0, 0)),
        (trajectory(2, 3.0), outcome(Fate::Lost { t: 1.5 }, vec![at(1.0, 0.006)], 0.0, 0)),
        (trajectory(3, 3.0), outcome(Fate::Failed { t: 0.5, reason: "x".into() }, vec![], 0.0, 0)),
    ];
    let t = tally(runs, &[1.0, 2.0, 2.5]);
    assert!((t.held_lift(1.0) - 0.004).abs() < 1e-15);
    assert!((t.held_lift(2.0) - 0.002).abs() < 1e-15, "the lost one counted, its rows none; the failed one not");
    assert_eq!(t.held_lift(2.5), 0.0);
    assert_eq!(observation_at(&t.runs[3], 1.0).status, Status::Uncounted);
}

/// The photons per atom at a time (`Tally::photons`): the mean over the counted trajectories, a held one's reading, a
/// lost one's count at its loss from then on, a failed one not counted after it ended; none yet for any at t = 0, and
/// no mean where none is counted.
#[test]
fn photons_are_per_counted_atom_a_lost_one_with_its_count_at_the_loss() {
    let at = |t: f64, d2: u64, d1: u64| Reading { photons: [d2, d1], ..reading(t, vec![1.0], [0.0; 3]) };
    let lost = Outcome { photons: [7, 1], ..outcome(Fate::Lost { t: 1.5 }, vec![at(1.0, 4, 1)], 0.0, 0) };
    let runs = vec![
        (trajectory(0, 3.0), outcome(Fate::Held, vec![at(1.0, 2, 0), at(2.0, 6, 2)], 0.0, 0)),
        (trajectory(1, 3.0), lost),
        (trajectory(2, 3.0), outcome(Fate::Failed { t: 0.5, reason: "x".into() }, vec![], 0.0, 0)),
    ];
    let t = tally(runs, &[0.0, 1.0, 2.0]);
    assert_eq!(t.photons(0.0), Some([0.0, 0.0]), "every trajectory at its start");
    assert_eq!(t.photons(1.0), Some([3.0, 0.5]), "the held and the not yet lost; the failed one not counted");
    assert_eq!(t.photons(2.0), Some([6.5, 1.5]), "the lost one at its count at the loss");
    let none = tally(vec![(trajectory(0, 3.0), outcome(Fate::Failed { t: 0.5, reason: "x".into() }, vec![], 0.0, 0))], &[1.0]);
    assert_eq!(none.photons(1.0), None);
}

#[test]
fn the_product_keeps_the_sums_but_stops_recording_pilot_paths() {
    let run = |i| {
        let sample = reading(1.0, vec![0.4, 0.6], [0.1, -0.2, 0.3]);
        (trajectory(i, 2.0), outcome(Fate::Held, vec![sample], 0.0, 0))
    };
    let mut measured = Tally::new(vec![1.0], Vec::new(), vec![0.0; 2]);
    measured.keep_paths();
    measured.add((0..8).map(run).collect());
    let snapshot = measured.paths().unwrap().to_vec();
    measured.add((8..16).map(run).collect());
    let paths = measured.take_paths().unwrap();
    assert_eq!(paths.len(), 16);
    assert!(std::sync::Arc::ptr_eq(&snapshot[0].points, &paths[0].points));
    measured.add((16..24).map(run).collect());
    assert!(measured.paths().is_none());
    let all = tally((0..24).map(run).collect(), &[1.0]);
    assert_eq!(measured.estimate(1.0, &context()), all.estimate(1.0, &context()));
}
