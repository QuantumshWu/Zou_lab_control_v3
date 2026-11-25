use super::*;

fn s(path: usize, energy: f64, weight: f64) -> Sample {
    Sample {
        path,
        weight,
        energy,
        mu: energy,
        diffusion: 1.0,
        d_mu: 0.0,
        d_diffusion: 0.0,
        power: [0.0; 3],
        d_power: [0.0; 3],
        bound: [0.0; 3],
        force: [0.0; 3],
        d_force: [0.0; 3],
    }
}

#[test]
fn bins_are_equal_count_and_ascending() {
    // 4 paths × 4 readings: ⌈√16⌉ = 4 bins of equal weight.
    let samples: Vec<Sample> = (0..16).map(|k| s(k % 4, k as f64, 1.0)).collect();
    let b = bins(&samples);
    assert_eq!(b.len(), 4);
    for w in b.windows(2) {
        assert!(w[0].energy < w[1].energy);
    }
    assert!((b[0].energy - 1.5).abs() < 1e-12, "{:?}", b[0]);
    // The conditional mean of μ = E is the centre.
    assert!((b[2].mu - b[2].energy).abs() < 1e-12);
}

#[test]
fn bin_values_are_linear_between_centres() {
    let b = bins(&(0..4).map(|k| s(k, k as f64, 1.0)).collect::<Vec<_>>());
    assert_eq!(b.len(), 2);
    let mid = 0.5 * (b[0].energy + b[1].energy);
    assert!((at(&b, mid, &|x| x.mu) - mid).abs() < 1e-12);
    assert_eq!(at(&b, -10.0, &|x| x.mu), b[0].mu);
    assert_eq!(at(&b, 10.0, &|x| x.mu), b[1].mu);
}

#[test]
fn a_sample_reads_the_table_of_17_2_2() {
    let r = WalkWindow { heating: [2.0, 0.0, 0.0], force: [1.0, 0.0, 0.0], trap_force: [0.5, 0.0, 0.0], velocity: [3.0, 0.0, 0.0], ..Default::default() };
    let c = WalkWindow { heating: [3.0, 0.0, 0.0], force: [1.5, 0.0, 0.0], ..r.clone() };
    let x = sample(&r, &c, 1.0, 2.0);
    // μ = ½k_B·2 + 3·(1 − 0.5); δμ = ½k_B·1 + 0.5·3; D = 9·(2·k_B/(2·2)); δD = 9·(k_B/4).
    let k = KT_PER_UK;
    assert!((x.mu - (k + 1.5)).abs() < 1e-12);
    assert!((x.d_mu - (0.5 * k + 1.5)).abs() < 1e-12);
    assert!((x.diffusion - 9.0 * 2.0 * k / 4.0).abs() < 1e-9);
    assert!((x.d_diffusion - 9.0 * k / 4.0).abs() < 1e-9);
}

#[test]
fn bins_at_one_energy_are_one_bin() {
    let samples: Vec<Sample> = (0..8).map(|k| s(k % 4, 3.0, 1.0)).collect();
    let b = bins(&samples);
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].energy, 3.0);
}
