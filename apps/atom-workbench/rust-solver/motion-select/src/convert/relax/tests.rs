use super::*;

fn s(energy: f64, power: f64, force: f64, d_force: f64) -> Sample {
    Sample {
        path: 0,
        weight: 1.0,
        energy,
        mu: 0.0,
        diffusion: 0.0,
        d_mu: 0.0,
        d_diffusion: 0.0,
        power: [power; 3],
        d_power: [0.0; 3],
        bound: [0.0; 3],
        force: [force; 3],
        d_force: [d_force; 3],
    }
}

#[test]
fn the_relaxation_is_v3s_heating_less_warming_over_temperature() {
    // α = (H − Ṫ)/T, none below nought, nought where T is not positive (V3 select.rs l.1564–1570).
    let a = relaxation([0.05, 0.05, 0.01], [10.0, 5.0, 0.0], [0.01, 0.1, 0.0]);
    assert!((a[0] - 0.004).abs() < 1e-15, "{a:?}");
    assert_eq!(a[1], 0.0, "warming faster than the heating: no relaxation read");
    assert_eq!(a[2], 0.0, "no temperature");
}

#[test]
fn a_constant_source_relaxes_to_its_steady_state() {
    // ∫₀ᵗ e^{−α(t−s)}·g ds = g(1 − e^{−αt})/α on a fine lattice.
    let series: Vec<(f64, f64, f64)> = (0..100_000).map(|k| (k as f64 * 1e-4, 1e-4, 2.0)).collect();
    let got = relax(&series, 0.5, 8.0);
    let want = 2.0 * (1.0 - (-0.5f64 * 8.0).exp()) / 0.5;
    assert!((got - want).abs() < 1e-3, "{got} {want}");
}

#[test]
fn the_motion_regresses_the_force_and_reads_the_walks_period() {
    // δF = 0.1·F; F̄ = 2: the push's difference (ħ/m)·0.2.
    let samples = vec![s(0.0, 0.0, 1.0, 0.1), s(0.0, 0.0, 3.0, 0.3)];
    let (beta, mean) = regression(&samples);
    assert!((beta[0] - 0.1).abs() < 1e-14 && (mean[0] - 2.0).abs() < 1e-14);
    // A walk with v = cos(t): sign changes every π, so 1/ω = 1.
    let h: Vec<(f64, f64, [f64; 3])> = (0..20_000).map(|k| {
        let t = k as f64 * 1e-3;
        (t, 0.0, [t.cos(), t.cos(), 1.0])
    }).collect();
    let walks = [Walk { weight: 1.0, history: &h, lost_at: None }];
    let inv = inverse_frequencies(&walks);
    assert!((inv[0] - 1.0).abs() < 1e-3, "{inv:?}");
    assert!(inv[2].is_infinite());
    let m = motion(&samples, &walks, &[0.5, 10.0], 1.0);
    assert!((m[0][0] - 0.2).abs() < 1e-14);
    assert!((m[0][3] - 0.1).abs() < 1e-12);
    assert!((m[1][3] - 0.2 * inv[0]).abs() < 1e-12);
}

#[test]
fn a_noisy_temperature_does_not_cut_the_relaxation_to_nought() {
    // T = 10 µK with a ±3 µK zigzag every 10 µs: each neighbour's slope ±0.6 µK/µs is ten times the heating 0.06, so
    // a rate read point by point and held at nought would vanish at every other output; over the run the trend is
    // flat and the rate (H − 0)/T.
    let points: Vec<(f64, f64)> = (0..101).map(|k| (10.0 * k as f64, 10.0 + if k % 2 == 0 { 3.0 } else { -3.0 })).collect();
    let (t, slope) = trend(&points);
    assert!((t - 10.0).abs() < 0.1 && slope.abs() < 1e-3, "{t} {slope}");
    let a = relaxation([0.06; 3], [t; 3], [slope; 3]);
    assert!(a.iter().all(|&x| x > 0.005), "{a:?}");
}

