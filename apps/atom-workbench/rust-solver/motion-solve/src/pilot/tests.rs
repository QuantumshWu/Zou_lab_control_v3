use super::*;
use crate::testkit::{outcome, reading, trajectory};
use motion_atom::Trap;
use motion_step::Fate;

fn schedule() -> Schedule {
    let trap = Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0, 1.0, 1.0] };
    Schedule::new(&[0.0, 1.0], &trap, 1e-3)
}

/// Four groups' first trajectories held at t = 1 with row 0 at `row0`.
fn runs(row0: f64, end: f64) -> Vec<(Trajectory, Outcome)> {
    (0..4u64)
        .map(|g| {
            let mut rows = vec![0.0; 32];
            rows[0] = row0;
            rows[1] = 1.0 - row0;
            (trajectory(8 * g, end), outcome(Fate::Held, vec![reading(1.0, true, rows, [0.1, 0.2, 0.3])], 10.0, 0, 0.0))
        })
        .collect()
}

#[test]
fn pair_reads_the_level_error_against_its_share_of_the_target() {
    let s = schedule();
    let initial = {
        let mut v = vec![0.0; 32];
        v[0] = 1.0;
        v
    };
    // Equal levels: no step error, every look within.
    let same = pair(&initial, 1e-3, &s, &runs(0.5, s.end), &runs(0.5, s.end), None);
    assert!(!same.reads.is_empty());
    for (l, r) in same.looks.iter().zip(&same.reads) {
        assert!(r.x == 0.0 && r.se == 0.0, "{:?} {r:?}", l.quantity);
    }
    assert_eq!(same.verdict(), Verdict::Within);
    // A shift δ in row 0: e = δ/(1 − 2²), read relative to (STEP_SHARE·ε)².
    for (delta, verdict) in [(0.03, Verdict::Within), (0.3, Verdict::Beyond)] {
        let read = pair(&initial, 1e-3, &s, &runs(0.5 + delta, s.end), &runs(0.5, s.end), None);
        let i = read.looks.iter().position(|l| l.quantity == Quantity::Row(0)).unwrap();
        let expected = (delta / 3.0).powi(2) / (STEP_SHARE * POPULATION_TARGET).powi(2);
        assert!((read.reads[i].x - expected).abs() < 1e-9 * expected, "{} vs {expected}", read.reads[i].x);
        assert_eq!(read.verdict(), verdict);
        assert!((read.step_error(i) - delta / 3.0).abs() < 1e-9);
    }
}

#[test]
fn predicted_step_scales_as_the_inverse_fourth_root() {
    let r = Read { x: 16.0, se: 0.0, nu: 10.0 };
    assert!((predicted(1.0, &[r]) - 0.5).abs() < 1e-15);
    assert_eq!(predicted(1.0, &[Read { x: -1.0, se: 0.0, nu: 10.0 }]), f64::INFINITY);
}

#[test]
fn unseen_count_is_the_least_n_within_the_target() {
    let n = unseen_count();
    assert!(unseen(0, n as u64, CONFIDENCE) <= POPULATION_TARGET);
    assert!(unseen(0, n as u64 - 1, CONFIDENCE) > POPULATION_TARGET);
}

#[test]
fn an_analysis_time_reads_the_loss_the_rows_and_each_axis_t() {
    let e = |value| Estimate { value, se: Some(0.01), groups: 4 };
    let o = Outputs {
        t: 1.0,
        loss: e(0.1),
        rows: vec![e(0.5), e(0.4)],
        temperature: [Some(e(10.0)), None, Some(e(12.0))],
        temperature_total: None,
        velocity: [None; 3],
        push: [None; 3],
        occupation: [None; 3],
        path: [None; 3],
        uncounted: 0.0,
    };
    let a = analysed(&o);
    assert_eq!(a.len(), 1 + 2 + 3);
    assert_eq!(a[0].unwrap().value, 0.1);
    assert_eq!(a[3].unwrap().value, 10.0);
    assert!(a[4].is_none());
}
