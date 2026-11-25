//! Tests of the drop tier (spec `12_structure_fold.md` §3).

use super::*;

/// `distance`'s guarantee: ½(e^{2YT} − 1), with its small-argument digits, zero for nothing dropped.
#[test]
fn drop_distance_is_the_trace_bound() {
    let b = DropBound { prefix: vec![0], y: 0.25, ..DropBound::default() };
    assert!((b.distance(2.0) - 0.5 * (1.0f64.exp() - 1.0)).abs() <= 4.0 * f64::EPSILON);
    assert_eq!(DropBound::default().distance(10.0), 0.0);
    let tiny = DropBound { prefix: vec![0], y: 1e-12, ..DropBound::default() };
    assert!((tiny.distance(1.0) / 1e-12 - 1.0).abs() < 1e-11);
}

/// `choose`'s guarantee: the prefix of least W; none where dropping does not pay or cannot meet the targets; the
/// temperature's bound D/(held − D).
#[test]
fn drop_choose_takes_the_prefix_of_least_w() {
    let t = 100.0;
    let rows = [(0.05, 0.01, false)];
    // Two beats of tiny norms that halve the work each: dropping both pays.
    let work = [4.0, 2.0, 1.0];
    let b = DropBound::choose(&[1e-9, 2e-9], &work, &rows, t, 2, 1.0);
    assert_eq!(b.prefix, vec![0, 1]);
    assert!((b.y - 3e-9).abs() < 1e-20);
    // The second beat's bound breaks the target: only the first is dropped.
    let b = DropBound::choose(&[1e-9, 1e-3], &work, &rows, t, 2, 1.0);
    assert_eq!(b.prefix, vec![0]);
    // No saving: nothing dropped (a tie keeps the shorter prefix).
    let b = DropBound::choose(&[1e-9], &[1.0, 1.0], &rows, t, 2, 1.0);
    assert!(b.prefix.is_empty());
    assert_eq!(b.y, 0.0);
    // The selection's error alone beyond the target: nothing feasible, nothing dropped.
    let b = DropBound::choose(&[1e-9], &[2.0, 1.0], &[(0.05, 0.06, false)], t, 2, 1.0);
    assert!(b.prefix.is_empty());
    // The temperature with a small held share: D/(held − D) breaks it where D alone would not.
    let y = 1e-4; // D(100) ≈ 0.0101
    let ok = DropBound::choose(&[y], &[2.0, 1.0], &[(0.1, 0.09, true)], t, 2, 1.0);
    assert!(ok.prefix.is_empty(), "0.09 + 0.0101/0.99 > 0.1");
    let ok = DropBound::choose(&[y], &[2.0, 1.0], &[(0.1, 0.05, true)], t, 2, 1.0);
    assert_eq!(ok.prefix, vec![0]);
    let tight = DropBound::choose(&[y], &[2.0, 1.0], &[(0.1, 0.05, true)], t, 2, 0.2);
    assert!(tight.prefix.is_empty(), "0.05 + 0.0101/0.19 > 0.1");
}

/// The W measure: +∞ beyond a target, the least margin's power otherwise.
#[test]
fn drop_the_w_measure() {
    assert_eq!(least_work_measure(3.0, &[0.1, 0.05], &[0.0, 0.05], 2), f64::INFINITY);
    let w = least_work_measure(2.0, &[0.1, 0.05], &[0.0, 0.03], 2);
    let margin: f64 = 0.05 * 0.05 - 0.03 * 0.03;
    assert!((w / (2.0 * margin.powf(-1.25)) - 1.0).abs() < 1e-14);
}
