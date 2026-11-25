use super::*;
use motion_core::C64;
use motion_model::IntensityBox;

#[test]
fn unresolved_above_the_fastest_decay_or_beyond_the_split_certificate() {
    let mut c = Mat { rows: 3, cols: 3, data: vec![C64::ZERO; 9] };
    // Excited states 1 and 2 (ground 0): decays 4 and 9.
    c[(0, 1)] = C64::real(2.0);
    c[(0, 2)] = C64::new(0.0, 3.0);
    let zero = Mat { rows: 3, cols: 3, data: vec![C64::ZERO; 9] };
    let limit = fastest_decay(&[c, zero.clone(), zero], 1);
    assert_eq!(limit, 9.0);
    assert!(resolved(limit, None, 9.0, 0.5, &[1e9, 0.0, 0.0]));
    assert!(!resolved(limit, None, 9.0 + 1e-12, 0.5, &[0.0; 3]));
    let boxed = |s_lo, s_hi| IntensityBox { s_lo, s_hi, kappa_max: 0.0, amplitude_bounds: Vec::new() };
    let reach = Reach { kappa_escape: 1.0, boxes: vec![boxed(0.0, 0.5), boxed(0.5, 1.0)] };
    let split = [10.0, 3.0];
    assert!(resolved(limit, Some((&reach, &split)), 1.0, 0.2, &[6.0, 8.0, 0.0]));
    assert!(!resolved(limit, Some((&reach, &split)), 1.0, 0.7, &[3.0, 0.1, 0.0]));
}
