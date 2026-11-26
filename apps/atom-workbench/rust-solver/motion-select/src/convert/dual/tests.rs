use super::*;

/// Bins of the process μ = −g·E + h, D = d·E + d₀ on [0, 1), the escape at 1, δμ = x·μ and δD = x·D.
fn process(n: usize, x: f64) -> Vec<Bin> {
    (0..n)
        .map(|i| {
            let e = (i as f64 + 0.5) / n as f64;
            let (mu, d) = (-0.5 * e + 0.3, 0.2 * e + 0.05);
            Bin { energy: e, mu, diffusion: d, d_mu: x * mu, d_diffusion: x * d, d_power: [0.0; 3], bound: [0.0; 3] }
        })
        .collect()
}

#[test]
fn the_backward_solution_is_a_probability_rising_in_time_and_energy() {
    let b = process(24, 0.0);
    let back = backward(&b, 1.0, 20.0, 0.01).unwrap();
    let last = back.u.last().unwrap();
    for w in last.windows(2) {
        assert!(w[0] <= w[1] + 1e-12, "u rises towards the escape");
    }
    for k in 1..back.u.len() {
        assert!(back.u[k][0] >= back.u[k - 1][0] - 1e-12, "u rises in time");
    }
    assert!(last.iter().all(|&u| (0.0..=1.0 + 1e-9).contains(&u)));
}

#[test]
fn a_proportional_change_is_the_other_clock() {
    // δμ/μ = δD/D = x: δ𝒜u = x·∂_τu, so along a walk held at E, δL(t) = x·u(E, t) exactly (spec §2.2).
    let x = 0.1;
    let b = process(40, x);
    let back = backward(&b, 1.0, 10.0, 0.002).unwrap();
    let e = b[10].energy;
    let history: Vec<(f64, f64, [f64; 3])> = (0..5000).map(|k| (k as f64 * 0.002, e, [0.0; 3])).collect();
    let walks = [Walk { weight: 1.0, history: &history, lost_at: None }];
    let times = [2.0, 6.0];
    let dl = delta_loss(&b, &back, &walks, &times);
    for (k, &t) in times.iter().enumerate() {
        let want = x * back.u(e, t);
        assert!((dl[k] - want).abs() < 2e-3 * want.max(1e-3), "t {t}: {} against {want}", dl[k]);
    }
}

#[test]
fn the_loss_curves_read_the_walks() {
    let h: Vec<(f64, f64, [f64; 3])> = vec![(0.0, 0.2, [0.0; 3]), (1.0, 0.2, [0.0; 3])];
    let walks = [
        Walk { weight: 1.0, history: &h, lost_at: Some(1.5) },
        Walk { weight: 3.0, history: &h, lost_at: None },
    ];
    assert_eq!(walked_loss(&walks, &[1.0, 2.0]), vec![0.0, 0.25]);
}

#[test]
fn a_drift_dominated_backward_solution_stays_a_probability() {
    // Bins 0.5 apart, drift 2e-2 against a diffusion 1e-5 (cell Péclet 1e3), the escape far above the last bin.
    let bins: Vec<Bin> = (0..12)
        .map(|i| {
            let mu = if i % 2 == 0 { 0.02 } else { -0.02 };
            Bin { energy: -135.0 + 0.5 * i as f64, mu, diffusion: 1e-5, d_mu: 0.0, d_diffusion: 0.0, d_power: [0.0; 3], bound: [0.0; 3] }
        })
        .collect();
    let back = backward(&bins, 0.0, 1000.0, 5.0).unwrap();
    for row in &back.u {
        assert!(row.iter().all(|&u| (0.0..=1.0).contains(&u)), "{row:?}");
    }
}


#[test]
fn a_wide_gap_to_the_escape_does_not_carry_the_loss_by_numerical_diffusion() {
    // PGC3D's top bins (2026-11-26): the highest at −103 rad/µs, a small positive drift 0.033 and D 0.045, the escape
    // at 0. Over 1000 µs no atom crosses the 103 rad/µs gap; across one cell the drift's one-sided difference read
    // u = 0.245 there. On the bins' own spacing, and on half of it, u stays a loss below the share, the two alike.
    let top = |spacing: f64| -> f64 {
        let n = (7.0 / spacing) as usize + 1;
        let bins: Vec<Bin> = (0..n)
            .map(|i| {
                let e = -110.0 + spacing * i as f64;
                let mu = if i + 1 == n { 0.033 } else { -0.03 };
                Bin { energy: e, mu, diffusion: 0.045, d_mu: 0.0, d_diffusion: 0.0, d_power: [0.0; 3], bound: [0.0; 3] }
            })
            .collect();
        let back = backward(&bins, 0.0, 1000.0, 2.0).unwrap();
        assert!(back.nodes.len() > n, "the gap filled");
        back.u(-103.0, 1000.0)
    };
    let (coarse, fine) = (top(1.0), top(0.5));
    let share = crate::paths::share();
    assert!(coarse <= share && fine <= share, "u {coarse:e} on the bins' spacing, {fine:e} on half of it");
}

#[test]
fn two_close_bins_below_a_wide_gap_fill_it_with_a_bounded_count() {
    // The scene that asked 741 683 cells (8.8 TB as a dense factor): two bins 2.8e-4 apart, 211 below the escape.
    let bin = |e: f64, mu: f64| Bin { energy: e, mu, diffusion: 0.01, d_mu: 0.0, d_diffusion: 0.0, d_power: [0.0; 3], bound: [0.0; 3] };
    let bins = vec![bin(-211.3647, -0.01), bin(-211.36444, 0.02)];
    let step = 0.25;
    let back = backward(&bins, 0.0, 2.0, step).unwrap();
    // Cells no finer than the distance a step covers: √(2D·Δτ) = √(2·0.01·0.25).
    let cell = (2.0 * 0.01 * step as f64).sqrt();
    assert!(back.nodes.len() <= 2 + (211.36444 / cell).ceil() as usize, "{} nodes", back.nodes.len());
    assert!(back.u.iter().flatten().all(|&u| (0.0..=1.0).contains(&u)));
}

#[test]
fn the_tridiagonal_step_is_the_dense_one_to_round_off() {
    // I − ½Δτ𝒜 solved by elimination against the dense LU on a small process.
    let bins = process(12, 0.0);
    let back = backward(&bins, 1.0, 1.0, 0.01).unwrap();
    let n = back.nodes.len();
    let (mu, dd): (Vec<f64>, Vec<f64>) = (bins.iter().map(|b| b.mu).collect(), bins.iter().map(|b| b.diffusion).collect());
    let mut left = motion_core::Mat::identity(n);
    let mut a = vec![[0.0f64; 3]; n];
    for i in 0..n {
        let (d1, d2) = (upwind(&back.nodes, 1.0, i, mu[i]), second(&back.nodes, 1.0, i));
        a[i] = [0, 1, 2].map(|k| mu[i] * d1[k] + dd[i] * d2[k]);
        for (k, j) in [(0usize, i as isize - 1), (1, i as isize), (2, i as isize + 1)] {
            if j >= 0 && (j as usize) < n {
                left[(i, j as usize)] += motion_core::C64::real(-0.5 * 0.01 * a[i][k]);
            }
        }
    }
    let (lu, _) = motion_core::Lu::factor(&left).unwrap();
    let mut u = vec![0.0; n];
    for k in 1..back.u.len() {
        let mut rhs = motion_core::Mat::zeros(n, 1);
        for i in 0..n {
            let mut x = u[i] + 0.5 * 0.01 * a[i][1] * u[i] + if i + 1 == n { 0.01 * a[i][2] } else { 0.0 };
            if i > 0 {
                x += 0.5 * 0.01 * a[i][0] * u[i - 1];
            }
            if i + 1 < n {
                x += 0.5 * 0.01 * a[i][2] * u[i + 1];
            }
            rhs[(i, 0)] = motion_core::C64::real(x);
        }
        let (next, _) = lu.solve(&rhs);
        u = next.data.iter().map(|c| c.re).collect();
        for (x, y) in u.iter().zip(&back.u[k]) {
            assert!((x - y).abs() <= 1e-12 * x.abs().max(1.0), "step {k}: {x} against {y}");
        }
    }
}

#[test]
fn two_close_bins_below_a_wide_gap_fill_it_with_a_bounded_count() {
    // The scene that asked 741 683 cells (8.8 TB as a dense factor): two bins 2.8e-4 apart, 211 below the escape.
    let bin = |e: f64, mu: f64| Bin { energy: e, mu, diffusion: 0.01, d_mu: 0.0, d_diffusion: 0.0, d_power: [0.0; 3], bound: [0.0; 3] };
    let bins = vec![bin(-211.3647, -0.01), bin(-211.36444, 0.02)];
    let step = 0.25;
    let back = backward(&bins, 0.0, 2.0, step).unwrap();
    // Cells no finer than the distance a step covers: √(2D·Δτ) = √(2·0.01·0.25).
    let cell = (2.0 * 0.01 * step as f64).sqrt();
    assert!(back.nodes.len() <= 2 + (211.36444 / cell).ceil() as usize, "{} nodes", back.nodes.len());
    assert!(back.u.iter().flatten().all(|&u| (0.0..=1.0).contains(&u)));
}

#[test]
fn the_tridiagonal_step_is_the_dense_one_to_round_off() {
    // I − ½Δτ𝒜 solved by elimination against the dense LU on a small process.
    let bins = process(12, 0.0);
    let back = backward(&bins, 1.0, 1.0, 0.01).unwrap();
    let n = back.nodes.len();
    let (mu, dd): (Vec<f64>, Vec<f64>) = (bins.iter().map(|b| b.mu).collect(), bins.iter().map(|b| b.diffusion).collect());
    let mut left = motion_core::Mat::identity(n);
    let mut a = vec![[0.0f64; 3]; n];
    for i in 0..n {
        let (d1, d2) = (upwind(&back.nodes, 1.0, i, mu[i]), second(&back.nodes, 1.0, i));
        a[i] = [0, 1, 2].map(|k| mu[i] * d1[k] + dd[i] * d2[k]);
        for (k, j) in [(0usize, i as isize - 1), (1, i as isize), (2, i as isize + 1)] {
            if j >= 0 && (j as usize) < n {
                left[(i, j as usize)] += motion_core::C64::real(-0.5 * 0.01 * a[i][k]);
            }
        }
    }
    let (lu, _) = motion_core::Lu::factor(&left).unwrap();
    let mut u = vec![0.0; n];
    for k in 1..back.u.len() {
        let mut rhs = motion_core::Mat::zeros(n, 1);
        for i in 0..n {
            let mut x = u[i] + 0.5 * 0.01 * a[i][1] * u[i] + if i + 1 == n { 0.01 * a[i][2] } else { 0.0 };
            if i > 0 {
                x += 0.5 * 0.01 * a[i][0] * u[i - 1];
            }
            if i + 1 < n {
                x += 0.5 * 0.01 * a[i][2] * u[i + 1];
            }
            rhs[(i, 0)] = motion_core::C64::real(x);
        }
        let (next, _) = lu.solve(&rhs);
        u = next.data.iter().map(|c| c.re).collect();
        for (x, y) in u.iter().zip(&back.u[k]) {
            assert!((x - y).abs() <= 1e-12 * x.abs().max(1.0), "step {k}: {x} against {y}");
        }
    }
}
