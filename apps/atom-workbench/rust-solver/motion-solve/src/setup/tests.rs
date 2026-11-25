use super::*;
use motion_atom::Beam;

#[test]
fn prior_step_takes_the_step_share_of_the_temperature_target() {
    let tau = prior_step(2.0, 0.5);
    assert!(((2.0 * 0.5 * tau).powi(2) - STEP_SHARE * TEMPERATURE_TARGET).abs() < 1e-15);
    assert_eq!(prior_step(0.0, 1.0), f64::INFINITY);
}

#[test]
fn principal_axes_of_a_symmetric_matrix() {
    let (axes, curvatures) = principal(&[[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
    assert!((curvatures[0] - 1.0).abs() < 1e-14 && (curvatures[1] - 3.0).abs() < 1e-14 && (curvatures[2] - 5.0).abs() < 1e-14);
    let h = [[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 5.0]];
    for k in 0..3 {
        for i in 0..3 {
            let hv: f64 = (0..3).map(|j| h[i][j] * axes[k][j]).sum();
            assert!((hv - curvatures[k] * axes[k][i]).abs() < 1e-13);
        }
    }
}

#[test]
fn envelope_beam_frame_is_orthonormal_with_the_direction_last() {
    let beam = Beam {
        id: "tw".into(),
        name: "tw".into(),
        direction: [0.0, 0.6, 0.8],
        wave_number: 7.0,
        waist: Some(2.0),
        frequency_index: vec![1],
        coupling: Mat::zeros(0, 0),
        counter_coupling: Mat::zeros(0, 0),
        field: [C64::ZERO; 3],
    };
    let e = envelope_beam(&beam).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3).map(|a| e.frame[i][a] * e.frame[j][a]).sum();
            assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-15);
        }
    }
    assert_eq!(e.frame[2], [0.0, 0.6, 0.8]);
    assert_eq!((e.waist, e.rayleigh, e.focus), (2.0, 14.0, [0.0; 3]));
    assert!(envelope_beam(&Beam { waist: None, ..beam }).is_err());
}
