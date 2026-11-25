use super::*;
use crate::atom::Atom;
use crate::scene::Depths;
use crate::testing::scene;

fn lone() -> Scene {
    let request = scene("tweezer");
    let atom = Atom::of(&request).unwrap().0;
    Scene::of(&request, &atom).unwrap().0
}

/// A lone Gaussian tweezer (spec §4.3): each ground state's potential is its own multiple of the beam's intensity, so the
/// descent ends at the focus as it stands (the slope vanishes there exactly) and the frequencies are the Gaussian beam's
/// closed forms, ω_ρ² = 4|V_min|(ħ/m)/w₀² across and ω_ζ² = 2|V_min|(ħ/m)/z_R² along (the beam runs along x), to 1e-10.
#[test]
fn a_lone_tweezer_s_trap_frequencies_are_the_gaussian_beam_s() {
    let s = lone();
    let depths = Depths([-500.0; GROUND]);
    let (trap, work) = s.trap(&|r| {
        let (wells, w) = s.trap_potential(&depths, r);
        (wells[5], w)
    })
    .unwrap();
    assert!(work.0 > 0.0);
    assert_eq!(trap.centre, [0.0; 3]);
    let beam = &s.light().field.beams()[0];
    let (w, k) = (beam.waist.unwrap(), beam.wave_number);
    let zr = k * w * w / 2.0;
    let u = -s.trap_potential(&depths, &[0.0; 3]).0[5].value;
    let hm = s.hbar_over_mass();
    let (radial, axial) = ((4.0 * u * hm).sqrt() / w, (2.0 * u * hm).sqrt() / zr);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-10 * a.abs().max(b.abs());
    assert!(close(trap.frequencies[0], axial) && close(trap.frequencies[1], radial) && close(trap.frequencies[2], radial), "{:?}", trap.frequencies);
    assert!(close(trap.hessian[1][1] * hm, radial * radial));
}

/// A bowl off the focus is descended to (a shifted paraboloid inside the region: its centre to the rounding of the
/// descent's stop); a repulsive tweezer (positive depth) does not confine the atom; a potential that is not a number
/// ends the descent with its error.
#[test]
fn the_descent_finds_a_bowl_and_refuses_what_is_none() {
    let s = lone();
    let centre = [0.05, -0.03, 0.2];
    let bowl = |r: &Vec3| {
        let d: Vec3 = std::array::from_fn(|i| r[i] - centre[i]);
        let curvature = [[3.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let g: Vec3 = std::array::from_fn(|i| (0..3).map(|j| curvature[i][j] * d[j]).sum());
        let value = -10.0 + 0.5 * (0..3).map(|i| d[i] * g[i]).sum::<f64>();
        (Quadratic { value, gradient: g, hessian: curvature }, Work(1.0))
    };
    let (trap, _) = s.trap(&bowl).unwrap();
    for i in 0..3 {
        assert!((trap.centre[i] - centre[i]).abs() <= 1e-6, "{:?}", trap.centre);
    }
    let repulsive = Depths([500.0; GROUND]);
    let e = s.trap(&|r| (s.trap_potential(&repulsive, r).0[0], Work(0.0))).unwrap_err();
    assert!(e.contains("光镊不约束原子"), "{e}");
    let nan = |_: &Vec3| (Quadratic { value: f64::NAN, ..Quadratic::default() }, Work(0.0));
    assert!(s.trap(&nan).unwrap_err().contains("不是数"));
}
