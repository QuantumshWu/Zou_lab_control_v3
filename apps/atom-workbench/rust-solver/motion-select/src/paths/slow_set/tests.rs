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

/// A scan whose every variant reads `rows` at two nodes of one window, V₂ and V reading `v2` and `v` instead.
fn scanned(rows: &[f64], v: &[f64], v2: &[f64]) -> (crate::paths::Paths, crate::paths::Path, Scanned) {
    use crate::paths::read::Read;
    use crate::paths::site::{V, V2, VARIANTS};
    let path = crate::paths::Path { walk: 0, group: 0, lost: false, late: false, weight: 1.0, start: 0.0, nodes: vec![(0.0, [0.0; 3], [0.0; 3]), (1.0, [0.0; 3], [0.0; 3])], ground: Vec::new(), history: Vec::new(), lost_at: None };
    let paths = crate::paths::Paths { set: crate::paths::PathSet { paths: vec![path.clone()] }, spacing: 1.0, length: 1.0, windows: vec![(0.0, 1.0)], window_ids: vec![0], run: 1.0, late: None, substeps: 1, step: 0.05, memory: 0.0 };
    let read = |t: f64, r: &[f64]| Read { t, rows: r.to_vec(), force: [0.0; 3], diffusion: [0.0; 3], rho: None, populations: [0.0; motion_atom::GROUND], trace: 1.0, rate: 0.0, round: 0.0 };
    let mut reads: [Vec<(usize, Read)>; VARIANTS] = Default::default();
    for (variant, out) in reads.iter_mut().enumerate() {
        let r = if variant == V { v } else if variant == V2 { v2 } else { rows };
        *out = vec![(0, read(0.0, r)), (1, read(1.0, r))];
    }
    let s = Scanned {
        reads,
        records: Vec::new(),
        maps: Default::default(),
        checks: Vec::new(),
        landed: Vec::new(),
        entries: Default::default(),
        separated: Default::default(),
        slow_k: Default::default(),
        checked: Default::default(),
        bridge: None,
        e_fibre: 0.0,
        start: 0,
        memory: 0.0,
        work: motion_core::Work::default(),
        pending_in: None,
        stations: Default::default(),
    };
    (paths, path, s)
}

#[test]
fn rows_that_left_the_densities_go_to_h_within_its_side_else_to_p() {
    let fine = [0.5, 0.5];
    let (paths, _, s) = scanned(&fine, &fine, &fine);
    assert_eq!(left(&paths, &s), None);
    // Out of [0, 1] by 0.3 with V and V₂ alike: no h side holds it, the slow set's (P grown at the window).
    let (paths, _, s) = scanned(&fine, &[1.3, -0.3], &[1.3, -0.3]);
    assert_eq!(left(&paths, &s), Some(Left::P(0)));
    // Out by 0.1 with V against V₂ apart by 0.6, V₄ at V₂ (asymptotic, |ΔV|/3 = 0.2): the h side holds it, h halved.
    let (paths, _, s) = scanned(&fine, &[1.1, -0.1], &[0.5, 0.5]);
    assert_eq!(left(&paths, &s), Some(Left::H));
    // V against V₂ apart but both densities: the probe's account, not this one.
    let (paths, _, s) = scanned(&fine, &[0.5, 0.5], &[0.51, 0.49]);
    assert_eq!(left(&paths, &s), None);
}


#[test]
fn a_coarse_lattices_excursion_does_not_grow_p() {
    use crate::paths::site::V4;
    // V₄ (on 4h) out of [0, 1] by 0.14, every variant on the h lattice within: h's matter or none, never P's.
    let fine = [0.5, 0.5];
    let (paths, _, mut s) = scanned(&fine, &fine, &fine);
    for (_, r) in s.reads[V4].iter_mut() {
        r.rows = vec![1.14, -0.14];
    }
    assert_eq!(left(&paths, &s), None);
}
