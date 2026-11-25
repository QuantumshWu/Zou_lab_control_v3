use super::*;
use motion_core::{expm_eig, Mat, C64};

#[test]
fn tangent_is_unimodular_and_harmonic() {
    let hm = 0.7;
    for &(lambda, t) in &[(2.0, 0.3), (2.0, 5.0), (-3.0, 0.4), (-3.0, 4.0), (0.0, 1.0)] {
        let p = tangent(lambda, t, hm);
        let det = p[0][0] * p[1][1] - p[0][1] * p[1][0];
        // Within the round-off of the products (cosh² grows where the axis is unstable).
        let scale = (p[0][0] * p[1][1]).abs() + (p[0][1] * p[1][0]).abs();
        assert!((det - 1.0).abs() < 1e-14 * scale.max(1.0), "det {det} at {lambda} {t}");
    }
    let (lambda, t) = (2.0, 5.0);
    let w = (hm * lambda as f64).sqrt();
    let p = tangent(lambda, t, hm);
    assert!((p[0][0] - (w * t).cos()).abs() < 1e-13);
    assert!((p[1][0] + lambda * (w * t).sin() / w).abs() < 1e-13);
    // Composition: two halves make the whole.
    let half = tangent(lambda, t / 2.0, hm);
    let both = times(&half, &half);
    for i in 0..2 {
        for j in 0..2 {
            assert!((both[i][j] - p[i][j]).abs() < 1e-12);
        }
    }
}

#[test]
fn magnus_kernel_is_continuous_across_its_switch() {
    // h(z) by the series at |z| ≤ 1 and the closed form beyond agree at the switch to round-off.
    for &z in &[C64::new(1.0, 0.0), C64::new(0.6, 0.8), C64::new(0.0, 1.0)] {
        let inside = h(z.scale(1.0 - 1e-12));
        let beyond = h(z.scale(1.0 + 1e-12));
        assert!((inside - beyond).abs() < 1e-10, "{inside:?} {beyond:?}");
    }
    // h(z) ≈ 2z/3 for small z.
    let z = C64::new(1e-3, 2e-3);
    assert!((h(z) - z.scale(2.0 / 3.0)).abs() < 1e-8);
}

#[test]
fn propagator_is_exact_for_a_frozen_generator() {
    let g = Mat { rows: 2, cols: 2, data: vec![C64::new(-1.0, 0.5), C64::new(0.3, 0.0), C64::new(0.2, 0.1), C64::new(-0.4, -2.0)] };
    let zero = Mat::zeros(2, 2);
    let (u, _) = propagator(&g, &zero, 0.7, 3).unwrap();
    let (e, _) = motion_core::eig(&g).unwrap();
    let (want, _) = expm_eig(&e, 0.7);
    for (a, b) in u.data.iter().zip(&want.data) {
        assert!((*a - *b).abs() < 1e-13);
    }
}

#[test]
fn propagator_converges_at_second_order_in_the_substeps() {
    // G(t) = G + tĠ on [−c/2, c/2]: the sub-steps' Magnus first term converges to the reference at least as fast as
    // the square of the sub-step.
    let g = Mat { rows: 2, cols: 2, data: vec![C64::new(-1.0, 0.0), C64::new(0.5, 0.0), C64::new(0.5, 0.0), C64::new(-2.0, 0.0)] };
    let gd = Mat { rows: 2, cols: 2, data: vec![C64::new(0.0, 0.0), C64::new(0.8, 0.0), C64::new(-0.8, 0.0), C64::new(0.3, 0.0)] };
    let (reference, _) = propagator(&g, &gd, 1.0, 256).unwrap();
    let err = |m: usize| {
        let (u, _) = propagator(&g, &gd, 1.0, m).unwrap();
        u.data.iter().zip(&reference.data).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max)
    };
    let (e4, e8) = (err(4), err(8));
    assert!(e8 < e4 / 3.0, "{e4} {e8}");
}
