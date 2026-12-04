use super::purchase::target_of;

// ---------------------------------------------------------------------------------------------------------------------
// The bounds' formulas.





/// The pieces' target (the prototype's `target_of`): the values' the least of share_r/q and share_f/a, the slopes'
/// what the values leave of share_f over b.
#[test]
fn tables_target_of_ratios() {
    assert_eq!(target_of([1e-4, 1e-2], [2.0, 0.0, 1.0]), [5e-5, 1e-2]);
    let [v, s] = target_of([1e-4, 1e-2], [2.0, 1000.0, 4.0]);
    assert_eq!(v, 1e-5);
    assert!((s - (1e-2 - 1000.0 * 1e-5) / 4.0).abs() <= 1e-18);
}

