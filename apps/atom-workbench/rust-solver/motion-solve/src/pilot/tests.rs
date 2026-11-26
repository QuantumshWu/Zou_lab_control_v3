use super::*;
use crate::testkit::{outcome, reading, trajectory};
use motion_atom::Trap;
use motion_step::Fate;

fn schedule() -> Schedule {
    let trap = Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0, 1.0, 1.0] };
    Schedule::new(&[0.0, 1.0], &trap, 1e-3)
}

/// Four groups of two trajectories, held and read at t = 0.5 and 1 (the outputs' 1 and the candidate 0.5) with row 0
/// at `row0` and κ by the group.
fn runs(row0: f64, end: f64) -> Vec<(Trajectory, Outcome)> {
    (0..8u64)
        .map(|n| {
            let mut rows = vec![0.0; 32];
            rows[0] = row0;
            rows[1] = 1.0 - row0;
            let kappa = [0.1 * (n / 2) as f64, 0.2, 0.3];
            let readings = [0.5, 1.0].iter().map(|&t| reading(t, true, rows.clone(), kappa)).collect();
            (trajectory(4 * n, end), outcome(Fate::Held, readings, 10.0, 0, 0.0))
        })
        .collect()
}

/// The pair's read on a window (AUDIT2_FINAL D7, the old engine's `between`): equal levels read zero, every look
/// within; a shift δ in row 0 at every time and in every group reads its mean square (δ/3)²/ε² over STEP_SHARE² with
/// no spread, within or clearly beyond by its size; the ledger's c is the window's far end at the output.
#[test]
fn pair_reads_the_mean_square_of_the_level_error_on_its_windows() {
    let s = schedule();
    let candidates = [0.5, 1.0];
    let (same, observed) = pair(1e-3, &s, &candidates, &runs(0.5, s.end), &runs(0.5, s.end), None);
    assert_eq!(same.times, vec![0.5, 1.0]);
    assert_eq!(observed.len(), 2);
    assert!(!same.reads.is_empty());
    for (l, r) in same.looks.iter().zip(&same.reads) {
        assert_eq!(l.window, [0.5, 1.0]);
        assert!(r.x == 0.0 && r.se == 0.0, "{:?} {r:?}", l.quantity);
    }
    assert_eq!(same.verdict(), Verdict::Within);
    for (delta, verdict) in [(0.03, Verdict::Within), (0.3, Verdict::Beyond)] {
        let (read, _) = pair(1e-3, &s, &candidates, &runs(0.5 + delta, s.end), &runs(0.5, s.end), None);
        let i = read.looks.iter().position(|l| l.quantity == Quantity::Row(0)).unwrap();
        let expected = (delta / 3.0 / POPULATION_TARGET).powi(2) / (STEP_SHARE * STEP_SHARE);
        assert!((read.reads[i].x - expected).abs() < 1e-9 * expected, "{} vs {expected}", read.reads[i].x);
        assert_eq!(read.verdict(), verdict);
        assert!((read.share_at(1.0, Quantity::Row(0)).unwrap() * POPULATION_TARGET - delta / 3.0).abs() < 1e-9);
        assert_eq!(read.share_at(0.2, Quantity::Row(0)), read.share_at(0.5, Quantity::Row(0)), "before the first time: the first window");
    }
}

/// The third level counts only where the order is refuted statistically on a look it bears on (the old engine's
/// `ordered` and `bears`): changes all within the step's share are no reason to read on, whatever their signs (the
/// three levels here change sign, which a per-time order check reads not asymptotic); a change beyond the share with
/// the two estimates clearly apart is.
#[test]
fn the_third_level_refutes_only_where_the_order_bears() {
    let s = schedule();
    let candidates = [0.5, 1.0];
    let (fine, coarse) = (runs(0.501, s.end), runs(0.5, s.end));
    let (small, _) = pair(1e-3, &s, &candidates, &fine, &coarse, Some(&runs(0.501, s.end)));
    assert!(small.not_asymptotic.iter().all(|&b| !b));
    assert_eq!(small.verdict(), Verdict::Within);
    let (fine, third) = (runs(0.53, s.end), runs(0.7, s.end));
    let (large, _) = pair(1e-3, &s, &candidates, &fine, &coarse, Some(&third));
    let i = large.looks.iter().position(|l| l.quantity == Quantity::Row(0)).unwrap();
    assert!(large.not_asymptotic[i]);
    assert_eq!(large.verdict(), Verdict::Unclear);
}

/// The verdict (the old engine's `screen` and `within`): within by every estimate, however wide its spread; beyond by
/// one near end above its bound at the family's tail; else unclear; nothing read is unclear.
#[test]
fn the_step_verdict_is_within_by_the_estimates_and_beyond_by_the_family() {
    let r = |x: f64, se: f64| Read { x, se, nu: 10.0 };
    assert_eq!(step_verdict(&[r(0.9, 5.0), r(0.1, 0.1)]), Verdict::Within);
    assert_eq!(step_verdict(&[r(1.2, 5.0), r(0.1, 0.1)]), Verdict::Unclear);
    assert_eq!(step_verdict(&[r(30.0, 1.0), r(0.1, 0.1)]), Verdict::Beyond);
    assert_eq!(step_verdict(&[]), Verdict::Unclear);
}

/// The first rung (AUDIT2_FINAL D8): predicted where the scout reads clearly, the ladder's first where it does not.
#[test]
fn the_first_rung_is_predicted_only_from_a_clear_read() {
    let ladder = Ladder { length: 8.0, rungs: vec![1.0, 0.5, 0.25, 0.125], stable: vec![true; 4], first: 0 };
    let r = |x: f64, se: f64| Read { x, se, nu: 10.0 };
    assert_eq!(first_rung(&ladder, 1.0, &[r(16.0, 0.1)]), 1, "beyond: τ* = 0.5");
    assert_eq!(first_rung(&ladder, 1.0, &[r(0.5, 0.1)]), 0, "within: the first");
    assert_eq!(first_rung(&ladder, 1.0, &[r(256.0, 1000.0)]), 0, "unclear: the first, not the prediction 0.25");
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

/// An unclear level some look of which lies above its bound by its own interval -- its near end at one look past the
/// bound -- while the family's Šidák tail does not put it beyond is left for the next level, not doubled (the old
/// engine's `Unseeing` remedy, solve.rs l.1568–1594): no pairs bring that look within. Without such a look, the
/// doubling as before.
#[test]
fn an_unclear_level_with_a_look_beyond_at_one_look_goes_down_without_doubling() {
    // The PGC3D 0.948 µs level's worst look at 88 pairs: x 7.239, se 2.607, ν 10, among 1800.
    let worst = Read { x: 7.239, se: 2.607, nu: 10.0 };
    let mut reads = vec![Read { x: 0.2, se: 0.1, nu: 10.0 }; 1799];
    reads.push(worst);
    assert_eq!(step_verdict(&reads), Verdict::Unclear, "not beyond at the family's tail");
    assert!(unseeing(&reads), "beyond at one look: near end {}", worst.x - quantile(10.0, 1) * worst.se);
    assert_eq!(unclear_course(&reads, true, 1.0, 2.0, true), Course::Below, "cheaper pairs, still the next level");
    assert_eq!(unclear_course(&reads, true, 1.0, 2.0, false), Course::Double, "the ladder's foot: pairs");
    // A look above its bound whose near end is not: the doubling by the work.
    let unclear = vec![Read { x: 1.5, se: 1.0, nu: 10.0 }, Read { x: 0.2, se: 0.1, nu: 10.0 }];
    assert!(!unseeing(&unclear));
    assert_eq!(unclear_course(&unclear, true, 1.0, 2.0, true), Course::Double);
    assert_eq!(unclear_course(&unclear, true, 3.0, 2.0, true), Course::Below);
    assert_eq!(unclear_course(&unclear, false, 1.0, 2.0, false), Course::End);
}
