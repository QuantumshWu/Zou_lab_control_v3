//! Tests of the structure (spec `12_structure_fold.md` §1–§4).

use super::*;
use crate::fold::tests::{ground, setup};
use motion_core::units::{rounding, UNIT_ROUNDOFF};

/// `zero`'s guarantee: an element within γ_K·S of its terms' moduli is zero, one beyond it is not, an exact zero is.
#[test]
fn zero_is_the_rounding_of_its_terms() {
    let s = 3.0;
    let k = 7;
    let edge = rounding(k) * s;
    assert!(zero(C64::new(edge, 0.0), s, k));
    assert!(zero(C64::new(0.6 * edge, 0.8 * edge), s, k));
    assert!(!zero(C64::new(edge * (1.0 + 4.0 * UNIT_ROUNDOFF), 0.0), s, k));
    assert!(!zero(C64::new(0.0, 2.0 * edge), s, k));
    assert!(zero(C64::ZERO, 0.0, 0));
    // An element that is the whole of its scale is never zero.
    assert!(!zero(C64::new(1.0, 0.0), 1.0, k));
}

/// `Structure::of`'s guarantees: the rest beat first and exactly zero; the blocks partition P; the tones the kept
/// beats but the rest one, closed under negation; nothing dropped; a P without every ground state refused.
#[test]
fn structure_of_a_scene() {
    let (_, _, tweezer, frame) = setup("travelling");
    let p = ground();
    let (s, _) = Structure::of(&tweezer, &frame, &p).expect("the structure");
    assert_eq!(s.beats[0].value, 0.0);
    assert!(s.beats[0].coordinates.iter().all(|&c| c == 0));
    let mut all: Vec<usize> = s.blocks.iter().flatten().copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..p.states.len()).collect::<Vec<_>>());
    for t in &s.tones {
        assert!(t.coordinates.iter().any(|&c| c != 0));
        let minus: Vec<i32> = t.coordinates.iter().map(|c| -c).collect();
        assert!(s.tones.iter().any(|u| u.coordinates == minus));
    }
    assert!(s.dropped_bound.prefix.is_empty());
    // Distinct beats are distinct frequencies (α read back on the generators): no two slots of one value.
    for (i, a) in s.beats.iter().enumerate() {
        for b in &s.beats[i + 1..] {
            assert_ne!(a.value, b.value, "two slots of one frequency: {:?} and {:?}", a.coordinates, b.coordinates);
        }
    }
    assert!(Structure::of(&tweezer, &frame, &Retained { states: vec![0, 1] }).is_err());
}
