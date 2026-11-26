use super::*;
use crate::testkit::{outcome, reading, trajectory};

fn trap(omega: [f64; 3]) -> Trap {
    Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: omega }
}

#[test]
fn schedule_windows_end_and_spacing() {
    let omega = [2.0, 1.0, 0.5];
    let times: Vec<f64> = (0..11).map(|i| i as f64).collect();
    let s = Schedule::new(&times, &trap(omega), 1e-3);
    // Half a period on either side, cut at t.
    assert_eq!(s.halves[1], [(PI / 2.0).min(1.0), 1.0, 1.0]);
    assert_eq!(s.halves[10], [PI / 2.0, PI, 2.0 * PI]);
    assert_eq!(s.end, 10.0 + 2.0 * PI);
    assert_eq!(s.window, PI);
    assert!(s.spacing <= s.window / 4.0 && s.spacing > s.window / 8.0);
    assert_eq!((s.end / s.spacing).log2().fract(), 0.0);
    assert_eq!(s.stops, times[1..].to_vec());
    assert_eq!(s.reads.windows.len(), 30);
    let full = s.reads.windows.iter().find(|w| w.at == 10.0 && w.axis == 0).unwrap();
    assert_eq!((full.lower, full.upper, full.origin, full.degree), (10.0 - PI / 2.0, 10.0 + PI / 2.0, 10.0, shape_degree(PI)));
    assert_eq!(full.degree, 13);
}

#[test]
fn observations_count_held_lost_and_uncounted() {
    let s = Schedule::new(&[0.0, 1.0, 2.0], &trap([1.0; 3]), 1e-3);
    let initial = vec![0.25; 4];
    let held = (trajectory(9, s.end), outcome(Fate::Lost { t: 1.5 }, vec![reading(1.0, true, vec![1.0], [0.0; 3])], 0.0, 0, 0.0));
    let o = observation(&initial, &s, &held, 1);
    assert_eq!((o.status, o.group), (Status::Held, 1));
    assert_eq!(observation(&initial, &s, &held, 2).status, Status::Lost);
    let failed = (trajectory(0, s.end), outcome(Fate::Failed { t: 0.5, reason: "x".into() }, vec![], 0.0, 0, 0.0));
    assert_eq!(observation(&initial, &s, &failed, 1).status, Status::Uncounted);
    let start = observation(&initial, &s, &failed, 0);
    assert_eq!(start.status, Status::Held);
    assert_eq!(start.rows, initial);
    let w = start.windows[2].as_ref().unwrap();
    assert_eq!((w.one, w.kappa, w.kappa2, w.moments.clone()), (1.0, 0.3, 0.09, vec![0.3]));
}

#[test]
fn photon_k2_and_time_run() {
    let runs = vec![
        (trajectory(0, 10.0), outcome(Fate::Held, vec![], 0.0, 2, 8.0)),
        (trajectory(1, 10.0), outcome(Fate::Lost { t: 4.0 }, vec![], 0.0, 2, 24.0)),
    ];
    assert_eq!(photon_k2(&runs), Some(8.0));
    assert_eq!(photon_k2(&runs[..0]), None);
    assert_eq!(time_run(&runs[0].0, &runs[0].1), 10.0);
    assert_eq!(time_run(&runs[1].0, &runs[1].1), 4.0);
    assert_eq!(groups_of(&runs), 1);
}

#[test]
fn analysis_windows_are_centred_and_cut_at_both_ends() {
    let s = Schedule::new(&[0.0, 10.0], &trap([2.0, 1.0, 0.5]), 1e-3);
    let w = analysis_windows(&s, 5.0);
    assert_eq!(w.len(), 3);
    for x in &w {
        assert_eq!((x.origin, x.at), (5.0, 5.0));
        assert!((x.upper - 5.0 - (5.0 - x.lower)).abs() < 1e-12);
        assert!(x.upper <= s.end);
    }
    assert_eq!(w[2].upper - w[2].lower, 10.0, "the slow axis cut at t = 0");
    let near_end = analysis_windows(&s, s.end - 0.25);
    assert!(near_end.iter().all(|x| x.upper <= s.end + 1e-12 && x.upper - x.lower <= 0.5 + 1e-12));
    // The points join the reading times; an output time among them keeps its own windows.
    let (stops, reads) = s.with_points(&[5.0, 10.0]);
    assert_eq!(stops, vec![5.0, 10.0]);
    assert_eq!(reads.windows.len(), s.reads.windows.len() + 3);
}

/// The outputs of runs whose groups do not start at 0 (the pilot's doubled groups, read at a checkpoint before the
/// earlier ones are joined): the estimators take them as groups 0..g, the same outputs as the same runs numbered from 0
/// (judgement AUDIT2_FINAL E6: the count of groups against their numbers).
#[test]
fn outputs_of_runs_of_later_groups_are_those_of_the_same_runs_numbered_from_0() {
    let s = Schedule::new(&[0.0, 1.0], &trap([1.0; 3]), 1e-3);
    let initial = vec![0.25; 4];
    let runs = |first: u64| -> Vec<(Trajectory, Outcome)> {
        (0..4)
            .map(|i| {
                let held = i % 3 != 0;
                let fate = if held { Fate::Held } else { Fate::Lost { t: 0.5 } };
                let readings = if held { vec![reading(1.0, true, vec![0.1 * i as f64, 0.9], [0.1 * i as f64, 0.2, 0.3])] } else { vec![] };
                (trajectory(first + 4 * i, s.end), outcome(fate, readings, 0.0, 0, 0.0))
            })
            .collect()
    };
    let (late, _) = outputs_of(&initial, &s, &runs(8 * 11));
    let (early, _) = outputs_of(&initial, &s, &runs(0));
    assert_eq!(late, early);
    assert!(late[1].loss.se.is_some());
}
