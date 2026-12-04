use super::*;
use crate::testkit::{outcome, reading, trajectory};

fn trap(omega: [f64; 3]) -> Trap {
    Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: omega }
}

#[test]
fn schedule_windows_and_end() {
    let omega = [2.0, 1.0, 0.5];
    let times: Vec<f64> = (0..11).map(|i| i as f64).collect();
    let s = Schedule::new(&times, &trap(omega), 1e-3);
    // Half a period on either side, cut at t.
    let half = |t: f64, axis: usize| {
        let w = s.reads.windows.iter().find(|w| w.at == t && w.axis == axis).unwrap();
        (w.upper - w.lower) / 2.0
    };
    let near = |a: [f64; 3], b: [f64; 3]| a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 1e-14 * y);
    assert!(near([0, 1, 2].map(|a| half(1.0, a)), [(PI / 2.0).min(1.0), 1.0, 1.0]));
    assert!(near([0, 1, 2].map(|a| half(10.0, a)), [PI / 2.0, PI, 2.0 * PI]));
    assert_eq!(s.end, 10.0 + 2.0 * PI);
    assert_eq!(s.stops, times[1..].to_vec());
    assert_eq!(s.reads.windows.len(), 30);
    let full = s.reads.windows.iter().find(|w| w.at == 10.0 && w.axis == 0).unwrap();
    assert_eq!((full.lower, full.upper, full.degree), (10.0 - PI / 2.0, 10.0 + PI / 2.0, shape_degree(PI)));
    assert_eq!(full.degree, 13);
}

#[test]
fn observations_count_held_lost_and_uncounted() {
    let s = Schedule::new(&[0.0, 1.0, 2.0], &trap([1.0; 3]), 1e-3);
    let initial = vec![0.25; 4];
    let held = (trajectory(9, s.end), outcome(Fate::Lost { t: 1.5 }, vec![reading(1.0, vec![1.0], [0.0; 3])], 0.0, 0, 0.0));
    let o = observation_at(&held, 1.0);
    assert_eq!((o.status, o.group), (Status::Held, 1));
    assert_eq!(observation_at(&held, 2.0).status, Status::Lost, "nothing read after the loss: lost there");
    let failed = (trajectory(0, s.end), outcome(Fate::Failed { t: 0.5, reason: "x".into() }, vec![], 0.0, 0, 0.0));
    assert_eq!(observation_at(&failed, 1.0).status, Status::Uncounted);
    let start = at_start(&initial, &failed.0, 0);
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
}
