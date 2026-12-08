use super::*;

/// The lab map of channels written on the lab axes themselves.
const IDENTITY: [[C64; 3]; 3] = [[C64::ONE, C64::ZERO, C64::ZERO], [C64::ZERO, C64::ONE, C64::ZERO], [C64::ZERO, C64::ZERO, C64::ONE]];

/// A dipole channel of class 0 on axis `axis` and one state, amplitude `l`, with an absorbed wave vector k_abs along x:
/// its layout and its jump element and gradient.
struct Dipole {
    layout: ChannelLayout,
    values: Vec<C64>,
    gradients: Vec<[C64; 3]>,
}

fn dipole_on(axis: usize, l: f64, k_abs: f64) -> Dipole {
    Dipole { layout: ChannelLayout::single(0, axis, None, vec![(0, 0, 0, 0)]), values: vec![C64::real(l)], gradients: vec![[C64::new(0.0, l * k_abs), C64::ZERO, C64::ZERO]] }
}

/// A z dipole (lab axis 2) of amplitude 2.
fn dipole(k_abs: f64) -> Dipole {
    dipole_on(2, 2.0, k_abs)
}

impl Dipole {
    fn emit(&self, classes: &[Class], lab: &[[C64; 3]; 3], x: f64, stream: &mut Stream) -> Result<(Photon, Work), String> {
        emit(&self.layout, (&self.values, &self.gradients), &[C64::ONE], classes, lab, &[C64::real(x)], stream, (&[], &[]))
    }
}

#[test]
fn a_dipole_s_photon_recoils_by_k_off_its_axis_and_lands_normalized() {
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 8.0 }];
    let (mut along, draws) = (0.0, 2000);
    for j in 0..draws {
        let mut stream = Stream::new(5, motion_core::Purpose::Jump(j), 1);
        let (photon, _) = dipole(3.0).emit(&classes, &IDENTITY, 0.3, &mut stream).unwrap();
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
    let (photon, _) = dipole(3.0).emit(&classes, &IDENTITY, 1.0, &mut stream).unwrap();
    assert!((photon.absorbed[0] - 1.0).abs() < 1e-15);
    let mut stream = Stream::new(5, motion_core::Purpose::Jump(0), 1);
    let none = dipole_on(2, 0.0, 0.0);
    assert!(none.emit(&classes, &IDENTITY, 1.0, &mut stream).is_err());
}

/// W = Q·E (`Atom::lab_map`'s form): E's columns e_{−1} = (x̂ − iŷ)/√2, e_0 = ẑ, e_{+1} = −(x̂ + iŷ)/√2, Q a turn about
/// y by θ.
fn spherical(theta: f64) -> [[C64; 3]; 3] {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let e = [[C64::real(h), C64::ZERO, C64::real(-h)], [C64::new(0.0, -h), C64::ZERO, C64::new(0.0, -h)], [C64::ZERO, C64::ONE, C64::ZERO]];
    let (c, s) = (theta.cos(), theta.sin());
    let q = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]];
    std::array::from_fn(|a| std::array::from_fn(|k| (0..3).fold(C64::ZERO, |acc, b| acc + e[b][k].scale(q[a][b]))))
}

#[test]
fn a_channel_in_spherical_components_emits_as_on_the_lab_axes() {
    // A z dipole on the lab axes and the same as the spherical q = 0 through the untilted map: the same photon, bit
    // for bit, from the same stream.
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 8.0 }];
    let q0 = dipole_on(1, 2.0, 3.0);
    for j in 0..50 {
        let mut a = Stream::new(9, motion_core::Purpose::Jump(j), 2);
        let mut b = Stream::new(9, motion_core::Purpose::Jump(j), 2);
        let (lab, _) = dipole(3.0).emit(&classes, &IDENTITY, 0.3, &mut a).unwrap();
        let (sph, _) = q0.emit(&classes, &spherical(0.0), 0.3, &mut b).unwrap();
        assert_eq!(lab.recoil, sph.recoil);
    }
    // Tilted by 40°: the q = 0 dipole lies along Q ẑ, its pattern sin² about that axis (⟨cos²⟩ = 1/5).
    let theta = 40f64.to_radians();
    let axis = [theta.sin(), 0.0, theta.cos()];
    let draws = 2000;
    let mut along = 0.0;
    for j in 0..draws {
        let mut stream = Stream::new(9, motion_core::Purpose::Jump(j), 3);
        let (photon, _) = q0.emit(&classes, &spherical(theta), 0.3, &mut stream).unwrap();
        let c = (photon.recoil[0] * axis[0] + photon.recoil[2] * axis[2]) / -8.0;
        along += c * c;
    }
    let mean = along / draws as f64;
    assert!((mean - 0.2).abs() < 5.0 * (0.0457_f64 / draws as f64).sqrt(), "{mean}");
}

/// The line a class's photons are counted on (`lines_of`): by its wavelength, 780 nm (D2) and the D2 side of the middle
/// between the lines on the D2 line, 795 nm (D1) and the D1 side on the D1 line, the tweezer's 852 nm (outside the band
/// of the light on D1/D2) on neither.
#[test]
fn a_class_is_counted_on_the_line_of_its_wavelength() {
    let atom = motion_atom::Atom::of(&motion_atom::testing::scene("tweezer")).unwrap().0;
    let at = |nm: f64| Class { wave_number: std::f64::consts::TAU / (nm * 1e-3), spread: 0.0, absorbed: 0.0 };
    let classes = [at(780.241), at(794.979), at(852.0), at(787.0), at(788.0), at(770.0), at(808.0)];
    assert_eq!(lines_of(&classes, &atom), vec![Some(0), Some(1), None, Some(0), Some(1), Some(0), Some(1)]);
}
