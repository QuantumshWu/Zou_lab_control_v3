use super::*;

#[test]
fn cut_takes_the_largest_ratio_at_or_above_the_floor() {
    // Populations up to |μ| 2e-3 (the floor), a cluster's coherence at 3e-3, then a gap to 1.0 across clusters.
    let moduli = [0.0, 1e-3, 2e-3, 3e-3, 1.0, 1.1];
    assert_eq!(cut(&moduli, 2e-3, 50.0, 0), Some(4));
    // No gap across clusters (near resonance): every ground-like pair goes in, the optical gap the largest ratio.
    let flat = [0.0, 1e-3, 2e-3, 3e-3, 4e-3];
    assert_eq!(cut(&flat, 2e-3, 50.0, 0), Some(5));
}

#[test]
fn cut_holds_every_population_whatever_its_place() {
    // A population relaxing at 0.13 behind coherences at 1e-3 to 3e-2: the floor is its |μ|, not the populations'
    // count, so no cut leaves it out (PGC3D, 2026-11-25: P without it did not separate, sep 0.03 against 0.13).
    let moduli = [0.0, 1e-3, 2e-3, 3e-2, 0.13, 0.5, 5.0];
    assert_eq!(cut(&moduli, 0.13, 50.0, 0), Some(6));
}

#[test]
fn the_cut_above_takes_the_largest_ratio_of_the_larger_cuts_and_keeps_clusters() {
    // A degenerate pair at 0.2, 0.2: the cut between them (ratio 1) is never taken; above 2 the next cut is past both.
    let moduli = [0.0, 1e-3, 0.1, 0.2, 0.2, 3.0, 3.5];
    assert_eq!(cut(&moduli, 1e-3, 50.0, 0), Some(2));
    assert_eq!(cut(&moduli, 1e-3, 50.0, 2), Some(5));
    assert_eq!(cut(&moduli, 1e-3, 50.0, 7), None);
}

#[test]
fn majority_is_the_most_frequent_cut_ties_to_the_larger() {
    assert_eq!(majority(&[3, 4, 4, 5]), 4);
    assert_eq!(majority(&[3, 5, 3, 5]), 5);
    assert_eq!(majority(&[7]), 7);
}
