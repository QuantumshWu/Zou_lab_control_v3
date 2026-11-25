use super::*;

#[test]
fn cut_takes_the_largest_ratio_at_or_above_the_floor() {
    // Populations 0, 1e-3, 2e-3 (floor 3), a cluster's coherence at 3e-3, then a gap to 1.0 across clusters.
    let moduli = [0.0, 1e-3, 2e-3, 3e-3, 1.0, 1.1];
    assert_eq!(cut(&moduli, 3, 50.0), 4);
    // No gap across clusters (near resonance): every ground-like pair goes in, the optical gap the largest ratio.
    let flat = [0.0, 1e-3, 2e-3, 3e-3, 4e-3];
    assert_eq!(cut(&flat, 3, 50.0), 5);
}

#[test]
fn cut_never_goes_below_the_floor() {
    let moduli = [0.0, 1.0, 1.0, 1e3];
    assert_eq!(cut(&moduli, 2, 1e4), 3);
    assert!(cut(&moduli, 4, 1e4) >= 4);
}

#[test]
fn majority_is_the_most_frequent_cut_ties_to_the_larger() {
    assert_eq!(majority(&[3, 4, 4, 5]), 4);
    assert_eq!(majority(&[3, 5, 3, 5]), 5);
    assert_eq!(majority(&[7]), 7);
}

#[test]
fn usable_uses_grows_or_falls_back() {
    assert_eq!(usable(true, 0.2, 0.3, true, true, true), Usable::Use);
    assert_eq!(usable(false, 0.2, 0.3, true, true, true), Usable::Grow);
    assert_eq!(usable(true, 1.0, 0.3, true, true, true), Usable::Grow);
    assert_eq!(usable(true, 0.2, 0.3, true, false, false), Usable::Whole);
    assert_eq!(usable(true, 0.2, 1.5, true, true, false), Usable::Whole);
}
