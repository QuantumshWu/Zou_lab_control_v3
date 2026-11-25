use super::*;

fn one(z: C64) -> Mat {
    Mat { rows: 1, cols: 1, data: vec![z] }
}

/// A z-dipole channel of class 0 on one state with an absorbed wave vector along x.
fn dipole(k_abs: f64) -> ChannelAt {
    ChannelAt { class: 0, axis: 2, part: None, value: one(C64::real(2.0)), gradient: [one(C64::new(0.0, 2.0 * k_abs)), one(C64::ZERO), one(C64::ZERO)] }
}

#[test]
fn a_dipole_s_photon_recoils_by_k_off_its_axis_and_lands_normalized() {
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 8.0 }];
    let (mut along, draws) = (0.0, 2000);
    for j in 0..draws {
        let mut stream = Stream::new(5, motion_core::Purpose::Jump(j), 1);
        let (photon, _) = emit(&[dipole(3.0)], &classes, &[C64::real(0.3)], &mut stream).unwrap();
        let k2: f64 = photon.recoil.iter().map(|x| x * x).sum();
        assert!((k2.sqrt() - 8.0).abs() < 1e-12);
        assert!((photon.state[0].abs() - 1.0).abs() < 1e-15);
        assert!((photon.absorbed[0] - 3.0).abs() < 1e-12 && photon.absorbed[1] == 0.0);
        along += (photon.recoil[2] / 8.0).powi(2);
    }
    // A z dipole's pattern sin²θ: ⟨cos²θ⟩ = 1/5 (isotropic would be 1/3); five standard errors.
    let mean = along / draws as f64;
    assert!((mean - 0.2).abs() < 5.0 * (0.0457_f64 / draws as f64).sqrt(), "{mean}");
}

#[test]
fn the_absorbed_momentum_is_bounded_by_one_photon_s() {
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 1.0 }];
    let mut stream = Stream::new(5, motion_core::Purpose::Jump(0), 1);
    let (photon, _) = emit(&[dipole(3.0)], &classes, &[C64::real(1.0)], &mut stream).unwrap();
    assert!((photon.absorbed[0] - 1.0).abs() < 1e-15);
    let mut stream = Stream::new(5, motion_core::Purpose::Jump(0), 1);
    let none = ChannelAt { value: one(C64::ZERO), ..dipole(0.0) };
    assert!(emit(&[none], &classes, &[C64::ONE], &mut stream).is_err());
}
