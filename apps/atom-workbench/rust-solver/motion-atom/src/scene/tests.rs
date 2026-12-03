use motion_core::larger;
use super::*;
use crate::testing::scene;
use motion_core::units::rounding;

fn made(name: &str) -> (Request, Scene) {
    let request = scene(name);
    let atom = Atom::of(&request).unwrap().0;
    let (s, work) = Scene::of(&request, &atom).unwrap();
    assert!(work.0 > 0.0);
    (request, s)
}

/// With every light off H is the bare atom (spec §4.1): H0 − Σ_ω O_ω(E_ω(0)) is the request's H0 without its focus
/// outside forms (the scenes' scalar forms shift every state by o·|E_ω(0)|²) to the rounding of H0's largest; the
/// outside forms are the request's; at the focus Σ_ω O_ω(E_ω(r)) is the focus value taken out.
#[test]
fn the_dark_scene_is_the_bare_atom() {
    let (request, s) = made("standing-1d");
    assert_eq!(s.outside_forms(), &request.outside_forms[..]);
    let (at_focus, gradient, work) = s.outside(&[0.0; 3]);
    assert!(work.0 > 0.0);
    let top = (0..STATES).map(|i| request.hamiltonian[(i, i)].re.abs()).fold(0.0, larger);
    for i in 0..STATES {
        for j in 0..STATES {
            let back = s.bare()[(i, j)] + at_focus[(i, j)];
            assert!((back - request.hamiltonian[(i, j)]).abs() <= rounding(8) * top, "({i}, {j})");
        }
    }
    // The standing wave's own gradient at the focus is along z only (the pair's sum is even there): zero.
    for g in &gradient {
        assert!(g.data.iter().all(|z| z.abs() <= 1e-9), "the focus is a turning point of the fields");
    }
}

/// The outside form's gradient (spec §4.1): ∂_i Σ_ω O_ω(E_ω(r)) against a central difference at h = 1e-4 µm, to the
/// difference's truncation (relative 1e-6 of the form's scale).
#[test]
fn the_outside_gradient_is_the_form_s_derivative() {
    let (_, s) = made("six-beam-3d");
    let r = [0.13, -0.21, 0.08];
    let (_, gradient, _) = s.outside(&r);
    let h = 1e-4;
    for i in 0..3 {
        let (mut plus, mut minus) = (r, r);
        plus[i] += h;
        minus[i] -= h;
        let (op, _, _) = s.outside(&plus);
        let (om, _, _) = s.outside(&minus);
        let scale = gradient[i].data.iter().map(|z| z.abs()).fold(1e-30, larger);
        for k in 0..STATES * STATES {
            let d = (op.data[k] - om.data[k]) * (0.5 / h);
            assert!((d - gradient[i].data[k]).abs() <= 1e-6 * scale + 1e-6, "∂{i} at {k}");
        }
    }
}

/// The couplings and their frequencies (spec §4.1): every beam's co-rotating X_l at its own generator, the tweezer's
/// counter-rotating R_tw at −e_tw − 2e_ν; a vector's frequency Σ c_g ω_g, exactly zero for the zero vector; the
/// generators one per beam and the carrier; ħ/m the mass's.
#[test]
fn the_couplings_carry_exact_frequency_vectors() {
    let (request, s) = made("standing-1d");
    let n = request.beams.len();
    assert_eq!(s.generators(), n + 1);
    assert_eq!(s.couplings().len(), n + 1);
    for (l, c) in s.couplings().iter().take(n).enumerate() {
        assert!(!c.counter && c.beam == l && c.matrix == request.beams[l].coupling);
        assert_eq!(c.frequency, (0..=n).map(|g| (g == l) as i32).collect::<Vec<_>>());
    }
    let counter = &s.couplings()[n];
    assert!(counter.counter && counter.beam == request.trap_beam && counter.matrix == request.beams[request.trap_beam].counter_coupling);
    let carrier = TAU * request.frequencies_mhz[request.frequencies_mhz.len() - 1];
    let tweezer = s.frequency(&s.couplings()[request.trap_beam].frequency);
    assert_eq!(s.frequency(&counter.frequency), -tweezer - 2.0 * carrier);
    assert_eq!(s.frequency(&vec![0; n + 1]), 0.0);
    // Two beams of one frequency beat at exactly zero.
    let beat: Vec<i32> = (0..=n).map(|g| (g == 1) as i32 - (g == 2) as i32).collect();
    assert_eq!(s.frequency(&beat), 0.0);
    assert_eq!(s.hbar_over_mass(), motion_core::units::hbar_over_mass(request.mass_kg));
    assert_eq!(s.light().trap_beam, request.trap_beam);
}

/// The Doppler shift (spec §4.1, `12_structure_fold.md` §5.2): a beam's ħ(k·κ + |k|²/2)/m; of the counter-propagating
/// pair's beat e_1 − e_2 the recoils cancel, −2ħk·κ/m along them; the carrier has none.
#[test]
fn the_doppler_shift_is_the_kinetic_energy_s_change() {
    let (request, s) = made("standing-1d");
    let n = request.beams.len();
    let kappa = [3.0, -1.0, 12.0];
    let k = request.beams[1].wave_number;
    let hm = s.hbar_over_mass();
    let one: Vec<i32> = (0..=n).map(|g| (g == 1) as i32).collect();
    let expected = hm * (k * kappa[2] + 0.5 * k * k);
    assert!((s.doppler(&one, &kappa) - expected).abs() <= 1e-14 * expected.abs());
    let beat: Vec<i32> = (0..=n).map(|g| (g == 1) as i32 - (g == 2) as i32).collect();
    let pair = 2.0 * hm * k * kappa[2];
    assert!((s.doppler(&beat, &kappa) - pair).abs() <= 1e-13 * pair.abs());
    let carrier: Vec<i32> = (0..=n).map(|g| (g == n) as i32).collect();
    assert_eq!(s.doppler(&carrier, &kappa), 0.0);
}

/// The trap light's potential (spec §4.2): W_g = I_tw(r)·(depth_g + Re O_tw(E_tw)_gg) with I_tw the Gaussian beam's
/// |a|², its gradient and Hessian against central differences; the loss energy (spec §4.3) the kinetic energy plus the
/// population-weighted potential, the escape value zero.
#[test]
fn the_trap_potential_and_the_loss_energy_are_the_tweezer_s() {
    let (request, s) = made("travelling");
    let depths = Depths(std::array::from_fn(|g| -100.0 - g as f64));
    let r = [0.2, -0.15, 0.4];
    let (wells, work) = s.trap_potential(&depths, &r);
    assert!(work.0 > 0.0);
    let own = request.outside_forms[0].matrices[0][(0, 0)].re * request.beams[0].field.iter().map(|z| z.norm_sqr()).sum::<f64>();
    let intensity = request.beams[0].amplitude(&r).0.a.norm_sqr();
    let h = 1e-4;
    for g in 0..GROUND {
        let d = depths.0[g] + own;
        assert!((wells[g].value - intensity * d).abs() <= 1e-13 * d.abs());
        for i in 0..3 {
            let (mut plus, mut minus) = (r, r);
            plus[i] += h;
            minus[i] -= h;
            let (wp, wm) = (s.trap_potential(&depths, &plus).0[g], s.trap_potential(&depths, &minus).0[g]);
            assert!(((wp.value - wm.value) / (2.0 * h) - wells[g].gradient[i]).abs() <= 1e-6 * d.abs());
            for j in 0..3 {
                assert!(((wp.gradient[j] - wm.gradient[j]) / (2.0 * h) - wells[g].hessian[i][j]).abs() <= 1e-5 * d.abs());
            }
        }
    }
    let mut populations = [0.0; GROUND];
    populations[3] = 0.25;
    populations[6] = 0.75;
    let kappa = [1.0, 2.0, -2.0];
    let (loss, _) = s.loss_energy(&depths, &r, &kappa, &populations);
    let expected = 0.5 * s.hbar_over_mass() * 9.0 + 0.25 * wells[3].value + 0.75 * wells[6].value;
    assert!((loss.energy - expected).abs() <= 1e-14 * expected.abs());
    assert_eq!(loss.escape, 0.0);
    // Far across the tweezer the potential is the escape value.
    let (far, _) = s.loss_energy(&depths, &[0.0, 1e4, 0.0], &[0.0; 3], &populations);
    assert!(far.energy.abs() <= 1e-12);
}

/// A tweezer beside other light needs a frequency axis of its own: on the sample with the tweezer moved onto the other
/// light's axis it is refused.
#[test]
fn a_tweezer_needs_an_axis_of_its_own_beside_other_light() {
    let mut request = scene("travelling");
    request.beams[0].frequency_index = vec![0, 2, 0];
    request.outside_forms[0].frequency_index = vec![0, 2, 0];
    let atom = Atom::of(&request).unwrap().0;
    let e = Scene::of(&request, &atom).err().expect("refused");
    assert!(e.contains("分开的频率轴"), "{e}");
    let lone = scene("tweezer");
    let atom = Atom::of(&lone).unwrap().0;
    assert!(Scene::of(&lone, &atom).is_ok());
}
