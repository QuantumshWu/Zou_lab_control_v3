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
fn the_carried_kernel_is_continuous_and_small_at_the_origin() {
    // κ(w) by the series at |w| ≤ 1 and the closed form beyond agree at the switch to round-off.
    for &w in &[C64::new(-1.0, 0.0), C64::new(-0.6, 0.8), C64::new(0.0, 1.0)] {
        let inside = kappa(w.scale(1.0 - 1e-12));
        let beyond = kappa(w.scale(1.0 + 1e-12));
        assert!((inside - beyond).abs() < 1e-12, "{inside:?} {beyond:?}");
    }
    // κ(w) ≈ w/12 for small w.
    let w = C64::new(-1e-3, 2e-3);
    // The next term is w²/24.
    assert!((kappa(w) - w.scale(1.0 / 12.0)).abs() < 2.0 * w.norm_sqr() / 24.0);
}

#[test]
fn a_stiff_cell_stays_bounded_and_converges() {
    // Decays 0 and −2000/µs over a cell of 1 µs: the interaction picture's own term grows as e^{1000}, beyond the
    // floating point; the cell's propagator is bounded and its sub-steps converge to one value.
    let g = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::new(0.3, 0.0), C64::new(0.0, 0.0), C64::new(-2000.0, 5.0)] };
    let gd = Mat { rows: 2, cols: 2, data: vec![C64::new(0.0, 0.1), C64::new(0.2, 0.0), C64::new(0.4, 0.0), C64::new(1.0, 0.0)] };
    let (u1, _) = propagator(&g, &gd, &Mat::zeros(2, 2), 1.0, 1).unwrap();
    assert!(u1.data.iter().all(|x| x.re.is_finite() && x.im.is_finite() && x.abs() < 10.0), "{u1:?}");
    let (fine, _) = propagator(&g, &gd, &Mat::zeros(2, 2), 1.0, 2048).unwrap();
    let err = |m: usize| {
        let (u, _) = propagator(&g, &gd, &Mat::zeros(2, 2), 1.0, m).unwrap();
        u.data.iter().zip(&fine.data).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max)
    };
    let (e8, e16) = (err(8), err(16));
    assert!(e16 < e8 / 3.0 && e16 < 1e-2, "{e8} {e16}");
}

#[test]
fn propagator_is_exact_for_a_frozen_generator() {
    let g = Mat { rows: 2, cols: 2, data: vec![C64::new(-1.0, 0.5), C64::new(0.3, 0.0), C64::new(0.2, 0.1), C64::new(-0.4, -2.0)] };
    let zero = Mat::zeros(2, 2);
    let (u, _) = propagator(&g, &zero, &zero, 0.7, 3).unwrap();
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
    let (reference, _) = propagator(&g, &gd, &Mat::zeros(2, 2), 1.0, 256).unwrap();
    let err = |m: usize| {
        let (u, _) = propagator(&g, &gd, &Mat::zeros(2, 2), 1.0, m).unwrap();
        u.data.iter().zip(&reference.data).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max)
    };
    let (e4, e8) = (err(4), err(8));
    assert!(e8 < e4 / 3.0, "{e4} {e8}");
}

#[test]
fn the_second_kernel_is_continuous_and_reads_its_origin() {
    for &w in &[C64::new(-1.0, 0.0), C64::new(-0.6, 0.8), C64::new(0.0, 1.0)] {
        let inside = kappa2(w.scale(1.0 - 1e-12));
        let beyond = kappa2(w.scale(1.0 + 1e-12));
        assert!((inside - beyond).abs() < 1e-11, "{inside:?} {beyond:?}");
    }
    // κ₂(0) = ∫₀¹ (x − ½)² dx = 1/12.
    assert!((kappa2(C64::ZERO) - C64::real(1.0 / 12.0)).abs() < 1e-15);
}

#[test]
fn a_quadratic_generator_converges_at_second_order() {
    // G(τ) = G + τĠ + ½τ²G̈ on one cell: the sub-steps converge to one value at least as the square of the sub-step.
    let g = Mat { rows: 2, cols: 2, data: vec![C64::new(-1.0, 0.0), C64::new(0.5, 0.0), C64::new(0.5, 0.0), C64::new(-2.0, 0.0)] };
    let gd = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::new(0.8, 0.0), C64::new(-0.8, 0.0), C64::new(0.3, 0.0)] };
    let gdd = Mat { rows: 2, cols: 2, data: vec![C64::new(0.5, 0.0), C64::ZERO, C64::new(0.2, 0.0), C64::new(-0.4, 0.0)] };
    let (reference, _) = propagator(&g, &gd, &gdd, 1.0, 512).unwrap();
    let err = |m: usize| {
        let (u, _) = propagator(&g, &gd, &gdd, 1.0, m).unwrap();
        u.data.iter().zip(&reference.data).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max)
    };
    let (e4, e8) = (err(4), err(8));
    assert!(e8 < e4 / 3.0, "{e4} {e8}");
}
