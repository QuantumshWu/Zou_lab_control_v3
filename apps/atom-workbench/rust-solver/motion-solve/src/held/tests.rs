use super::*;
use crate::solve;
use motion_atom::{testing, Beam, MEAN_HORIZONS_US};
use motion_core::units::KERNEL_TOLERANCE;
use motion_core::C64;
use std::f64::consts::TAU;

fn index(r: &Request, label: &str) -> usize {
    r.states.iter().position(|l| l == label).expect("a state")
}

fn scale_field(beam: &mut Beam, strength: f64) {
    for z in beam.coupling.data.iter_mut().chain(beam.counter_coupling.data.iter_mut()).chain(beam.field.iter_mut()) {
        *z = z.scale(strength);
    }
}

/// The scene `two-level-rest` held at the focus, its σ+ beam's field scaled by `strength`, the atom in `initial`.
fn held(strength: f64, initial: &str) -> Request {
    let mut r = testing::scene("two-level-rest");
    r.temperature_uk = None;
    let probe = r.beams.iter_mut().find(|b| b.id == "probe").expect("the probe");
    scale_field(probe, strength);
    let start = index(&r, initial);
    r.initial_density.data.fill(C64::ZERO);
    r.initial_density[(start, start)] = C64::ONE;
    r
}

/// Of the transition e ← g as the held atom's node holds it: (Ω, Δ, Γ) in rad/µs, Ω twice the rest element, Δ the
/// light's detuning in the node's frame (light shifts included), Γ twice the excited state's decay.
fn transition(r: &Request, g: &str, e: &str) -> (f64, f64, f64) {
    let (atom, scene, tweezer, _) = light(r).unwrap();
    let (model, _) = Model::build_whole(scene, atom, tweezer, Retained { states: (0..STATES).collect() }, 1.0).unwrap();
    let node = model.point_node([0.0; 3], [0.0; 3], 0.0, Making::default()).unwrap();
    let (g, e) = (index(r, g), index(r, e));
    let rest = node.generator(0);
    (2.0 * rest[e * STATES + g].abs(), rest[g * STATES + g].re - rest[e * STATES + e].re, -2.0 * rest[e * STATES + e].im)
}

/// The light's frequency moved so that it is `detuning` (rad/µs) from e ← g in the node's frame.
fn tuned(mut r: Request, g: &str, e: &str, detuning: f64) -> Request {
    let (_, now, _) = transition(&r, g, e);
    r.frequencies_mhz[1] += (detuning - now) / TAU;
    let (_, after, gamma) = transition(&r, g, e);
    assert!((after - detuning).abs() < 1e-6 * gamma, "tuned to {after}, asked {detuning}");
    r
}

/// The closed σ+ line ground-2-2 → D2-3-3 driven on resonance: the excited population is Torrey's closed form
/// ρ_ee(t) = Ω²/(2Ω² + Γ²)·[1 − e^{−3Γt/4}(cos λt + (3Γ/4λ) sin λt)], λ = √(Ω² − Γ²/16), Ω and Γ read from the node.
#[test]
fn held_two_level_rabi_with_decay_is_torreys_closed_form() {
    let mut r = tuned(held(20.0, "ground-2-2"), "ground-2-2", "D2-3-3", 0.0);
    r.times_us = (0..41).map(|i| 0.01 * i as f64).collect();
    let (omega, _, gamma) = transition(&r, "ground-2-2", "D2-3-3");
    assert!(omega > gamma / 4.0, "the drive oscillates: Ω {omega}, Γ {gamma}");
    let lambda = (omega * omega - gamma * gamma / 16.0).sqrt();
    let s = solve(&r, &mut |_| {}).unwrap();
    let e = index(&r, "D2-3-3");
    let mut worst = 0.0_f64;
    let mut peak = 0.0_f64;
    for (k, &t) in r.times_us.iter().enumerate() {
        let closed = omega * omega / (2.0 * omega * omega + gamma * gamma) * (1.0 - (-0.75 * gamma * t).exp() * ((lambda * t).cos() + 0.75 * gamma / lambda * (lambda * t).sin()));
        worst = worst.max((s.populations[k][e] - closed).abs());
        peak = peak.max(closed);
    }
    assert!(peak > 0.2, "the line is driven: peak {peak}");
    assert!(worst < 2.0 * KERNEL_TOLERANCE, "largest difference from the closed form {worst}");
    assert_eq!(s.trajectories, 0);
    assert!(s.beyond.is_empty());
}

/// The same line driven 100 MHz off resonance: after the transient the excited population is the closed form
/// (Ω²/4)/(Δ² + Γ²/4 + Ω²/2) (the scattering rate is Γ times it).
#[test]
fn held_detuned_drive_excites_the_closed_form_share() {
    let mut r = tuned(held(250.0, "ground-2-2"), "ground-2-2", "D2-3-3", TAU * 100.0);
    r.times_us = vec![0.0, 1.0, 2.0];
    let (omega, delta, gamma) = transition(&r, "ground-2-2", "D2-3-3");
    let closed = 0.25 * omega * omega / (delta * delta + 0.25 * gamma * gamma + 0.5 * omega * omega);
    assert!(closed > 0.02 && delta > 10.0 * gamma, "far from resonance and driven: {closed}, Δ/Γ {}", delta / gamma);
    let s = solve(&r, &mut |_| {}).unwrap();
    let e = index(&r, "D2-3-3");
    assert!((s.populations[2][e] - closed).abs() < 2.0 * KERNEL_TOLERANCE, "{} against {closed}", s.populations[2][e]);
}

/// σ+ light on F = 2 → F′ = 2 from ground-2-0: every atom ends in a state the light does not excite, ground-2-2 or
/// F = 1; nothing stays in the other F = 2 states or in an excited state.
#[test]
fn held_sigma_plus_light_pumps_to_the_dark_states() {
    let mut r = tuned(held(5.0, "ground-2-0"), "ground-2-1", "D2-2-2", 0.0);
    r.times_us = (0..11).map(|i| 50.0 * i as f64).collect();
    let s = solve(&r, &mut |_| {}).unwrap();
    let last = s.populations.last().unwrap();
    let of = |prefix: &str| -> f64 { r.states.iter().zip(last).filter(|(l, _)| l.starts_with(prefix)).map(|(_, p)| *p).sum() };
    let stretched = last[index(&r, "ground-2-2")];
    let dark = stretched + of("ground-1-");
    let bright = of("ground-2-") - stretched;
    let excited = of("D1-") + of("D2-");
    assert!(stretched > 0.1, "the stretched state is reached: {stretched}");
    assert!(dark > 1.0 - 2.0 * KERNEL_TOLERANCE && bright < 2.0 * KERNEL_TOLERANCE && excited < 2.0 * KERNEL_TOLERANCE, "dark {dark}, bright {bright}, excited {excited}");
}

/// The long-time mean of the closed line driven on resonance: the steady share Ω²/(Γ² + 2Ω²) in the excited state,
/// the rest in the ground state, with its error.
#[test]
fn held_long_time_mean_of_a_driven_closed_line_is_the_steady_state() {
    let mut r = tuned(held(20.0, "ground-2-2"), "ground-2-2", "D2-3-3", 0.0);
    r.times_us = vec![];
    r.mean_horizons_us = vec![100.0];
    let (omega, _, gamma) = transition(&r, "ground-2-2", "D2-3-3");
    let closed = omega * omega / (gamma * gamma + 2.0 * omega * omega);
    let s = solve(&r, &mut |_| {}).unwrap();
    let mean = &s.means[0];
    let (g, e) = (index(&r, "ground-2-2"), index(&r, "D2-3-3"));
    assert!((mean.populations[e] - closed).abs() < 2.0 * KERNEL_TOLERANCE, "{} against {closed}", mean.populations[e]);
    assert!((mean.populations[g] - (1.0 - closed)).abs() < 2.0 * KERNEL_TOLERANCE);
    assert!(mean.error < POPULATION_TARGET);
    assert!(s.populations.len() <= 1);
}

/// A π tweezer cannot couple D2 |3,+3⟩ to any ground state (|m| ≤ 2). Its population decays as exp(−ΓT),
/// Γ the sum of the squared emission amplitudes to its only daughter |2,+2⟩. Give this test atom a lifetime of
/// one second by scaling all emission amplitudes together so both standard means resolve the transient.
#[test]
fn held_means_keep_slow_decay_at_both_standard_horizons() {
    let mut r = testing::scene("tweezer");
    r.temperature_uk = None;
    r.times_us.clear();
    r.mean_horizons_us = MEAN_HORIZONS_US.to_vec();
    let (g, e) = (index(&r, "ground-2-2"), index(&r, "D2-3-3"));
    r.initial_density.data.fill(C64::ZERO);
    r.initial_density[(e, e)] = C64::ONE;
    let gamma: f64 = r.emission.iter().map(|c| c[(g, e)].norm_sqr()).sum();
    let lifetime = 1e6;
    let scale = 1.0 / (gamma * lifetime).sqrt();
    for c in &mut r.emission {
        for z in &mut c.data {
            *z = z.scale(scale);
        }
    }
    let s = solve(&r, &mut |_| {}).unwrap();
    assert_eq!(s.means.len(), MEAN_HORIZONS_US.len());
    for (mean, t) in s.means.iter().zip(MEAN_HORIZONS_US) {
        let expected = (-t / lifetime).exp();
        assert_eq!(mean.time_us, t);
        assert!((mean.populations[e] - expected).abs() < 2.0 * KERNEL_TOLERANCE, "T {t}: {} against {expected}", mean.populations[e]);
    }
}

fn second_tone(r: &mut Request, delta_mhz: f64) -> Beam {
    r.frequencies_mhz.insert(2, r.frequencies_mhz[1] + delta_mhz);
    for beam in &mut r.beams {
        beam.frequency_index.insert(2, 0);
    }
    for form in &mut r.outside_forms {
        form.frequency_index.insert(2, 0);
    }
    let mut copy = r.beams.iter().find(|b| b.id == "probe").unwrap().clone();
    let mut form = r.outside_forms.iter().find(|f| f.frequency_index == copy.frequency_index).unwrap().clone();
    copy.id = "other".into();
    copy.frequency_index.swap(1, 2);
    form.frequency_index = copy.frequency_index.clone();
    r.outside_forms.push(form);
    copy
}

/// The same weak closed line, read as a trajectory, as both means, and together. Two positive
/// times a beat period apart distinguish the initial transient from the periodic response even
/// when the solver returns the initial state explicitly at t = 0.
#[test]
fn held_two_tone_response_is_independent_of_requested_outputs() {
    let mut r = held(1.0, "ground-2-2");
    scale_field(&mut r.beams[r.trap_beam], 1e-6);
    let mut r = tuned(r, "ground-2-2", "D2-3-3", 0.0);
    let e = index(&r, "D2-3-3");
    let (omega, _, _) = transition(&r, "ground-2-2", "D2-3-3");
    let other = second_tone(&mut r, 1.0);
    r.beams.push(other);
    let grid = |duration: usize, per_us: usize| (0..=duration * per_us).map(|k| k as f64 / per_us as f64).collect::<Vec<_>>();
    r.times_us = grid(2, 8);
    r.mean_horizons_us = MEAN_HORIZONS_US.to_vec();
    let joint = solve(&r, &mut |_| {}).unwrap();
    assert_eq!(joint.populations.len(), r.times_us.len());
    assert_eq!(joint.means.len(), MEAN_HORIZONS_US.len());

    // With two drives of Rabi frequency Ω the excitation amplitude grows at most as Ωt.
    // At 1/8 µs the excited share still obeys this short-time limit. One period later
    // the response to the same drive phase has grown past it.
    let bound = (omega * r.times_us[1]).powi(2);
    assert!(joint.populations[1][e] <= bound + 1e-3);
    assert!(joint.populations[9][e] > bound + 1e-3);

    let only_means = solve(&Request { times_us: Vec::new(), ..r.clone() }, &mut |_| {}).unwrap();
    assert_eq!(only_means.means.len(), joint.means.len());
    for (k, m) in only_means.means.iter().enumerate() {
        assert_eq!(m.time_us, MEAN_HORIZONS_US[k]);
        assert_eq!(joint.means[k].time_us, m.time_us);
        assert_eq!(joint.means[k].populations, m.populations, "mean at {} µs", m.time_us);
    }

    r.mean_horizons_us.clear();
    let trajectory = solve(&r, &mut |_| {}).unwrap();
    assert!(trajectory.means.is_empty());
    assert_eq!(trajectory.populations.len(), joint.populations.len());
    for (k, row) in trajectory.populations.iter().enumerate() {
        assert_eq!(row, &joint.populations[k], "trajectory at {} µs", r.times_us[k]);
    }
    // Vary only one of the grid spacing and the end time at a time.
    for (duration, per_us) in [(2, 16), (3, 8)] {
        r.times_us = grid(duration, per_us);
        let changed = solve(&r, &mut |_| {}).unwrap();
        assert_eq!(changed.populations.len(), r.times_us.len());
        for (k, row) in trajectory.populations.iter().enumerate() {
            let j = k * per_us / 8;
            for s in 0..STATES {
                let diff = (row[s] - changed.populations[j][s]).abs();
                assert!(diff <= 1e-3, "{duration} µs, {per_us} samples/µs, t = {} µs, {}: {diff}", r.times_us[j], r.states[s]);
            }
        }
    }
}

/// A slow beat between two equal closed-line drives. At beat phase φ the squared Rabi frequency
/// is 4 Ω² cos²(φ/2). The Bloch vector contracts at least at Γ/2, so the lag behind its frozen
/// solution is at most 4 Ω |dφ/dt| / Γ² in vector norm (differentiate the steady equation).
/// At 1 Hz this is negligible. Integrate the frozen excited share over a tenth and a full cycle.
/// This checks the finite window as well as a nonzero beat that must remain a distinct axis.
#[test]
fn held_slow_beat_resolves_the_finite_window_at_both_horizons() {
    let mut r = held(1.0, "ground-2-2");
    // Suppress off-resonant depumping by the tweezer. At full power the atom leaks to
    // F = 1 on this time scale and the closed-line formula does not apply.
    scale_field(&mut r.beams[r.trap_beam], 1e-6);
    let mut r = tuned(r, "ground-2-2", "D2-3-3", 0.0);
    let e = index(&r, "D2-3-3");
    let (omega, _, gamma) = transition(&r, "ground-2-2", "D2-3-3");
    let beat = 1e-6;
    let other = second_tone(&mut r, beat);
    r.beams.push(other);
    r.times_us.clear();
    r.mean_horizons_us = MEAN_HORIZONS_US.to_vec();
    let s = solve(&r, &mut |_| {}).unwrap();
    let a = (1.0 + 8.0 * (omega / gamma).powi(2)).sqrt();
    let x = std::f64::consts::PI * beat * MEAN_HORIZONS_US[0];
    let expected = [0.5 * (1.0 - (x.tan() / a).atan() / (a * x)), 0.5 * (1.0 - 1.0 / a)];
    assert!(expected[0] - expected[1] > 0.001, "distinguishable means {expected:?}");
    assert!(4.0 * omega * TAU * beat / gamma.powi(2) < KERNEL_TOLERANCE);
    assert_eq!(s.means.len(), expected.len());
    for (m, want) in s.means.iter().zip(expected) {
        assert!((m.populations[e] - want).abs() < 2.0 * KERNEL_TOLERANCE, "T {}: {} against {want}", m.time_us, m.populations[e]);
    }
}

/// At the normal tweezer power the ground F = 1 manifold is populated by off-resonant scattering.
/// A one-hertz beat must stay explicit, and the trace pole must not swamp this slow transfer.
#[test]
fn held_slow_beat_with_tweezer_transfers_population_to_the_other_manifold() {
    let mut r = tuned(held(1.0, "ground-2-2"), "ground-2-2", "D2-3-3", 0.0);
    let other = second_tone(&mut r, 1e-6);
    r.beams.push(other);
    r.times_us.clear();
    r.mean_horizons_us = MEAN_HORIZONS_US.to_vec();
    let s = solve(&r, &mut |_| {}).unwrap();
    let mut earlier = 0.0;
    for mean in &s.means {
        let pop = &mean.populations;
        assert!(mean.error <= 1e-3, "T {}: error {}", mean.time_us, mean.error);
        assert!((pop.iter().sum::<f64>() - 1.0).abs() < 1e-3);
        assert!(pop.iter().all(|&p| p >= -1e-3 && p <= 1.0 + 1e-3));
        let f1: f64 = r.states.iter().zip(pop).filter(|(s, _)| s.starts_with("ground-1-")).map(|(_, &p)| p).sum();
        assert!(f1 > earlier + mean.error);
        earlier = f1;
    }
}

/// Two copies of the resonant σ+ drive on distinct axes of exactly the same frequency. At the focus their
/// fields add or cancel. At the first peak of the doubled drive, both the trajectory and the mean must read
/// Torrey's peak or zero according to their relative phase.
#[test]
fn held_equal_frequency_axes_preserve_interference_at_finite_time() {
    let mut r = tuned(held(20.0, "ground-2-2"), "ground-2-2", "D2-3-3", 0.0);
    let e = index(&r, "D2-3-3");
    let (single, _, gamma) = transition(&r, "ground-2-2", "D2-3-3");
    let omega = 2.0 * single;
    let t = 0.5 * TAU / (omega * omega - gamma * gamma / 16.0).sqrt();
    let peak = omega * omega / (2.0 * omega * omega + gamma * gamma) * (1.0 + (-0.75 * gamma * t).exp());
    r.times_us = vec![0.0, t];
    r.mean_horizons_us = vec![t];
    let copy = second_tone(&mut r, 0.0);
    for (sign, expected) in [(1.0, peak), (-1.0, 0.0)] {
        let mut pair = r.clone();
        let mut other = copy.clone();
        scale_field(&mut other, sign);
        pair.beams.push(other);
        let s = solve(&pair, &mut |_| {}).unwrap();
        for p in [s.populations[1][e], s.means[0].populations[e]] {
            assert!((p - expected).abs() < 2.0 * KERNEL_TOLERANCE, "field sign {sign}: {p} against {expected}");
        }
    }
}

#[test]
fn held_points_of_a_batch_are_each_their_own_solve() {
    let requests = [held(20.0, "ground-2-2"), held(5.0, "ground-2-2"), held(20.0, "ground-2-2")];
    let mut events: Vec<Vec<String>> = vec![Vec::new(); requests.len()];
    let mut ended: Vec<Option<Solution>> = vec![None; requests.len()];
    crate::solve_batch(&requests, &mut |point, event| {
        assert!(ended[point].is_none(), "a point's end is its last event");
        match event {
            crate::Event::Message(m) => events[point].push(format!("{m:?}")),
            crate::Event::Ended(result) => ended[point] = Some(result.unwrap()),
        }
    });
    for (point, request) in requests.iter().enumerate() {
        let mut alone = Vec::new();
        let solution = solve(request, &mut |m| alone.push(format!("{m:?}"))).unwrap();
        let batched = ended[point].as_ref().expect("every point ends");
        assert_eq!(batched.populations, solution.populations, "point {point}");
        assert_eq!(batched.estimated_errors, solution.estimated_errors, "point {point}");
        assert_eq!(events[point], alone, "point {point}: the messages of its own solve");
    }
    assert_ne!(ended[0].as_ref().unwrap().populations, ended[1].as_ref().unwrap().populations, "the points are told apart");
}
