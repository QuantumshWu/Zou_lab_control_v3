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
            (trajectory(n, 2.0), outcome(fate, readings, 0.0, 0, 0.0))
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
        (trajectory(0, 3.0), outcome(Fate::Held, vec![at(1.0, 0.1), at(2.0, 0.3)], 0.0, 0, 0.0)),
        (trajectory(1, 3.0), outcome(Fate::Held, vec![at(1.0, 0.2), at(2.0, 0.5)], 0.0, 0, 0.0)),
        (trajectory(2, 3.0), outcome(Fate::Lost { t: 1.5 }, vec![at(1.0, 0.6)], 0.0, 0, 0.0)),
    ];
    let t = tally(runs, &[1.0, 2.0, 2.5]);
    let close = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-15 && (a.1 - b.1).abs() < 1e-15;
    assert!(close(t.held_deviation(1.0), (0.3, 0.6)));
    assert!(close(t.held_deviation(2.0), (0.4, 0.8)));
    assert_eq!(t.held_deviation(2.5), (0.0, 0.0));
}

/// The lift's tail at a time (AUDIT2_FINAL; `13_node.md` §3.2): the held readings' bounds (`Reading::lifted`) over the
/// counted trajectories -- one lost before the time counts, with no rows.
#[test]
fn held_lift_is_over_the_counted_trajectories() {
    let at = |t: f64, lifted: f64| Reading { lifted, ..reading(t, vec![1.0], [0.0; 3]) };
    let runs = vec![
        (trajectory(0, 3.0), outcome(Fate::Held, vec![at(1.0, 0.002), at(2.0, 0.004)], 0.0, 0, 0.0)),
        (trajectory(1, 3.0), outcome(Fate::Held, vec![at(1.0, 0.004), at(2.0, 0.002)], 0.0, 0, 0.0)),
        (trajectory(2, 3.0), outcome(Fate::Lost { t: 1.5 }, vec![at(1.0, 0.006)], 0.0, 0, 0.0)),
        (trajectory(3, 3.0), outcome(Fate::Failed { t: 0.5, reason: "x".into() }, vec![], 0.0, 0, 0.0)),
    ];
    let t = tally(runs, &[1.0, 2.0, 2.5]);
    assert!((t.held_lift(1.0) - 0.004).abs() < 1e-15);
    assert!((t.held_lift(2.0) - 0.002).abs() < 1e-15, "the lost one counted, its rows none; the failed one not");
    assert_eq!(t.held_lift(2.5), 0.0);
    assert_eq!(observation_at(&t.runs[3], 1.0).status, Status::Uncounted);
}
