use motion_core::larger;
use super::*;
use crate::testing::scene;
use motion_core::units::{rounding, UNIT_ROUNDOFF};

fn norm(v: &Vec3) -> f64 {
    dot(v, v).sqrt()
}

/// A beam of the sample's (the tweezer's numbers) with another direction and waist.
fn beam(direction: Vec3, wave_number: f64, waist: Option<f64>) -> Beam {
    Beam { direction, wave_number, waist, ..scene("tweezer").beams[0].clone() }
}

/// The paraxial Gaussian beam's closed forms (spec §3): on its axis e^{i(kz − atan(z/z_R))}/√(1 + z²/z_R²) (the Gouy
/// phase); across its focus the real exp(−ρ²/w₀²); off its axis the modulus (w₀/w(z)) exp(−ρ²/w(z)²) and the phase
/// kz − atan(z/z_R) + kρ²/(2R(z)); a plane wave e^{ik n·r}; each to its phase's rounding γ₁₆(1 + k|r|); |a| ≤ 1.
#[test]
fn a_beam_s_amplitude_is_its_closed_form() {
    let (k, w) = (7.37, 0.8);
    let zr = k * w * w / 2.0;
    let gaussian = beam([0.0, 0.0, 2.0], k, Some(w));
    let close = |b: &Beam, r: Vec3, expected: C64| {
        let (a, work) = b.amplitude(&r);
        assert!(work.0 > 0.0);
        assert!(a.a.abs() <= 1.0 + rounding(4));
        assert!((a.a - expected).abs() <= rounding(16) * (1.0 + k * norm(&r)), "{r:?}: {:?} against {expected:?}", a.a);
    };
    for z in [-3.0, -0.4, 0.0, 0.9, 5.0] {
        close(&gaussian, [0.0, 0.0, z], C64::cis(k * z - (z / zr).atan()) * (1.0 / (1.0 + (z / zr).powi(2)).sqrt()));
    }
    close(&gaussian, [0.6, 0.0, 0.0], C64::real((-0.36 / (w * w)).exp()));
    for [x, y, z] in [[0.5, -0.3, 1.7], [0.2, 0.4, -2.5]] {
        let rho2 = x * x + y * y;
        let w2 = w * w * (1.0 + (z / zr).powi(2));
        let curvature = z * (1.0 + (zr / z).powi(2));
        let modulus = (w * w / w2).sqrt() * (-rho2 / w2).exp();
        close(&gaussian, [x, y, z], C64::cis(k * z - (z / zr).atan() + k * rho2 / (2.0 * curvature)) * modulus);
    }
    let plane = beam([0.6, 0.0, 0.8], k, None);
    close(&plane, [0.3, -1.0, 0.83], C64::cis(k * (0.6 * 0.3 + 0.8 * 0.83)));
}

/// ∇a and ∇∇a against central differences of a and of the analytic ∇a (spec §3): at the step h = u^{1/3}/K, K the
/// beam's largest log-derivative scale, within the difference's truncation (h²/6)K³ and rounding γ₄(1 + k|r|)/h.
#[test]
fn a_beam_s_derivatives_are_its_amplitude_s() {
    let beams = [beam([0.0, 0.6, 0.8], 7.37, Some(0.8)), beam([1.0, 1.0, 0.0], 8.05, Some(1.3)), beam([0.0, 0.0, -1.0], 7.9, None)];
    let third = UNIT_ROUNDOFF.cbrt();
    for b in &beams {
        for r in [[0.0, 0.0, 0.0], [0.3, -0.2, 0.7], [-0.9, 0.4, -1.8], [1.6, 0.0, 0.2]] {
            let n = b.unit_direction();
            let t: Vec3 = std::array::from_fn(|j| r[j] - dot(&r, &n) * n[j]);
            let rho = norm(&t);
            let scale = b.wave_number + b.waist.map_or(0.0, |w| 2.0 / w + 2.0 * rho / (w * w) + (1.0 + rho * rho / (w * w)) / (b.wave_number * w * w / 2.0));
            let own = rounding(4) * (1.0 + b.wave_number * norm(&r) + b.waist.map_or(0.0, |w| rho * rho / (w * w)));
            let h = third / scale;
            let (a, _) = b.amplitude(&r);
            let within = 2.0 * (h * h / 6.0 * scale.powi(3) + own / h) * a.a.abs();
            let shifted = |x: usize, s: f64| {
                let mut p = r;
                p[x] += s;
                b.amplitude(&p).0
            };
            for x in 0..3 {
                let (plus, minus) = (shifted(x, h), shifted(x, -h));
                let d = (plus.a - minus.a) * (0.5 / h);
                assert!((d - a.gradient[x]).abs() <= within, "{r:?} ∂{x}");
                for y in 0..3 {
                    let d = (plus.gradient[y] - minus.gradient[y]) * (0.5 / h);
                    assert!((d - a.hessian[x][y]).abs() <= scale * within, "{r:?} ∂{x}∂{y}");
                }
            }
        }
    }
}

/// One coherent field per frequency (spec §3): E_ω(r) = Σ_{l∈ω} a_l(r) E_l and its gradient, the two beams of the
/// standing wave added with their phases (at the focus their fields' sum, a node of the counter-propagating pair a
/// quarter wave along z where lin ∥ lin cancels); `beams` the request's, `frequencies` the outside forms' count.
#[test]
fn the_beams_of_one_frequency_are_one_field() {
    let r = scene("standing-1d");
    let field = Field::of(&r);
    assert_eq!(field.frequencies(), r.outside_forms.len());
    assert_eq!(field.beams(), &r.beams[..]);
    let omega = (0..field.frequencies()).find(|&w| field.frequency(w).1.len() == 2).expect("the standing wave's frequency");
    let (at_focus, work) = field.at(omega, &[0.0; 3]);
    assert!(work.0 > 0.0);
    let (l, m) = (field.frequency(omega).1[0], field.frequency(omega).1[1]);
    for q in 0..3 {
        assert_eq!(at_focus.e[q], r.beams[l].field[q] + r.beams[m].field[q]);
    }
    let node = [0.0, 0.0, std::f64::consts::FRAC_PI_2 / r.beams[l].wave_number];
    let (there, _) = field.at(omega, &node);
    let top = r.beams[l].field.iter().map(|z| z.abs()).fold(0.0, larger);
    assert!(there.e.iter().all(|z| z.abs() <= 1e-12 * top), "a node: {:?}", there.e);
    let (al, am) = (r.beams[l].amplitude(&node).0, r.beams[m].amplitude(&node).0);
    for i in 0..3 {
        for q in 0..3 {
            let expected = al.gradient[i] * r.beams[l].field[q] + am.gradient[i] * r.beams[m].field[q];
            assert!((there.gradient[i][q] - expected).abs() <= 1e-14 * expected.abs().max(top));
        }
    }
}

/// The tweezer's intensity share s = |a_tw|² ∈ [0, 1] (spec §3), 1 at the focus, falling across; the trap region
/// is where the trap light is at or above `REGION_INTENSITY` of its focus value: across the tweezer beyond
/// ρ = w₀√(ln 20/2) it is outside, and no other beam widens it.
#[test]
fn the_intensity_share_and_the_region_are_the_tweezer_s() {
    let r = scene("tweezer-beam");
    let light = Light { field: Field::of(&r), trap_beam: r.trap_beam };
    assert_eq!(light.intensity_share(&[0.0; 3]).0, 1.0);
    let w = r.beams[0].waist.unwrap();
    let radial = w * ((1.0 / REGION_INTENSITY).ln() / 2.0).sqrt();
    let margin = 1.0 + 1e-9;
    let (inside, _) = light.in_region(&[0.0, radial / margin, 0.0]);
    let (outside, _) = light.in_region(&[0.0, radial * margin, 0.0]);
    assert!(inside && !outside);
    for p in [[0.3, 0.2, 0.1], [5.0, 0.0, 1.0], [0.0, 0.0, 3.0]] {
        let (s, _) = light.intensity_share(&p);
        assert!((0.0..1.0).contains(&s), "{p:?}: {s}");
    }
    // The probe (500 µm waist) is bright where the tweezer is not: still outside.
    assert!(!light.in_region(&[0.0, 0.0, 100.0]).0);
}
