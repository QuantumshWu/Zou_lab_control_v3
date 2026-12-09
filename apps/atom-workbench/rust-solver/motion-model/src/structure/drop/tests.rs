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
/// temperature priced as the ledger books it (`TemperatureScale::share`).
#[test]
fn drop_choose_takes_the_prefix_of_least_w() {
    use motion_core::units::{share_move, KT_PER_UK};
    let t = 100.0;
    let rows = [(0.05, 0.01, false)];
    // 2K_max = 10 µK·k_B against a floor of 1 µK: the share w moves T by about 10·w floors.
    let scale = TemperatureScale { kinetic: 5.0 * KT_PER_UK, floor: 1.0 };
    // Two beats of tiny norms that halve the work each: dropping both pays.
    let work = [4.0, 2.0, 1.0];
    let b = DropBound::choose(&[1e-9, 2e-9], &work, &rows, t, 2, 1.0, &scale);
    assert_eq!(b.prefix, vec![0, 1]);
    assert!((b.y - 3e-9).abs() < 1e-20);
    // The second beat's bound breaks the target: only the first is dropped.
    let b = DropBound::choose(&[1e-9, 1e-3], &work, &rows, t, 2, 1.0, &scale);
    assert_eq!(b.prefix, vec![0]);
    // No saving: nothing dropped (a tie keeps the shorter prefix).
    let b = DropBound::choose(&[1e-9], &[1.0, 1.0], &rows, t, 2, 1.0, &scale);
    assert!(b.prefix.is_empty());
    assert_eq!(b.y, 0.0);
    // The model error given alone beyond the target: nothing feasible, nothing dropped.
    let b = DropBound::choose(&[1e-9], &[2.0, 1.0], &[(0.05, 0.06, false)], t, 2, 1.0, &scale);
    assert!(b.prefix.is_empty());
    // The temperature: D ≈ 0.0101, w = D/(1 − D) ≈ 0.0102 moves T by 10·w·(1 + 2w)² ≈ 0.106 floors, 0.0106 of ε_T.
    let y = 1e-4;
    let d = distance(y, t);
    let share = scale.share(d, 1.0);
    assert_eq!(share, 0.1 * share_move(d / (1.0 - d), scale.kinetic, 0.0) / scale.floor, "the ledger's measure");
    assert!((share - 0.0106).abs() < 2e-4, "{share}");
    let ok = DropBound::choose(&[y], &[2.0, 1.0], &[(0.1, 0.09, true)], t, 2, 1.0, &scale);
    assert!(ok.prefix.is_empty(), "0.09 + 0.0106 > 0.1");
    let ok = DropBound::choose(&[y], &[2.0, 1.0], &[(0.1, 0.05, true)], t, 2, 1.0, &scale);
    assert_eq!(ok.prefix, vec![0]);
    // A small held share: the share D/(n − D) breaks it where the whole ensemble's would not.
    let tight = DropBound::choose(&[y], &[2.0, 1.0], &[(0.1, 0.05, true)], t, 2, 0.2, &scale);
    assert!(tight.prefix.is_empty(), "0.05 + 0.1·10·0.053·1.22 > 0.1");
    // The same D against a floor ten times lower: w ≈ 0.0102 -- the old choice's price, a share of T well within 0.1 --
    // moves T by about 1.06 floors, and nothing is dropped.
    let low = TemperatureScale { kinetic: 5.0 * KT_PER_UK, floor: 0.1 };
    assert!(DropBound::choose(&[y], &[2.0, 1.0], &[(0.1, 0.0, true)], t, 2, 1.0, &low).prefix.is_empty());
    // No D, no share, whatever the scale; none to price against without a floor.
    assert_eq!(TemperatureScale::default().share(0.0, 1.0), 0.0);
    assert_eq!(TemperatureScale::default().share(1e-6, 1.0), f64::INFINITY);
}

/// The W factor prices T as `choose` does: its T room closes where the drop's share of T fills ε_T, the population's
/// room still open.
#[test]
fn drop_factor_closes_where_the_share_fills_the_temperature() {
    use motion_core::units::KT_PER_UK;
    // 2K_max = 10 µK·k_B against a floor of 0.1 µK: the share w moves T by about 100·w floors.
    let account = Account { scale: TemperatureScale { kinetic: 5.0 * KT_PER_UK, floor: 0.1 }, ..Account::default() };
    let t = 100.0;
    // y = 5e-5: D ≈ 0.0050, w ≈ 0.0051 moves T by about 0.52 floors: room.
    assert!(factor(&account, 5e-5, t, 1.0).is_finite());
    // y = 1e-4: D ≈ 0.0101 leaves the population room (against 0.05), but w ≈ 0.0102 moves T by about 1.06 floors.
    assert_eq!(factor(&account, 1e-4, t, 1.0), f64::INFINITY);
}

/// The W measure: +∞ beyond a target, the least margin's power otherwise.
#[test]
fn drop_the_w_measure() {
    assert_eq!(least_work_measure(3.0, &[0.1, 0.05], &[0.0, 0.05], 2), f64::INFINITY);
    let w = least_work_measure(2.0, &[0.1, 0.05], &[0.0, 0.03], 2);
    let margin: f64 = 0.05 * 0.05 - 0.03 * 0.03;
    assert!((w / (2.0 * margin.powf(-1.25)) - 1.0).abs() < 1e-14);
}
