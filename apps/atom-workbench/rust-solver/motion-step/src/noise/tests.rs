use super::*;
use motion_atom::Quadratic;

fn plane(gamma: f64, k: f64) -> ChannelAt<'static> {
    let l = C64::real(gamma.sqrt());
    ChannelAt { class: 0, axis: 2, part: None, n: 1, at: &[(0, 0)], v: vec![l, C64::new(0.0, k) * l, C64::ZERO, C64::ZERO] }
}

#[test]
fn a_plane_wave_s_jumps_carry_its_whole_absorption() {
    let (gamma, k) = (6.0, 8.0);
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 2.0 * k }];
    let (c, f, _, _) = diffusion(&[plane(gamma, k)], &classes, &[[0.5 * k * k * gamma, 0.0, 0.0], [0.0; 3], [0.0; 3]], None, &[C64::real(0.7)]);
    for row in c {
        for v in row {
            assert!(v.abs() < 1e-12 * gamma * k * k, "{c:?}");
        }
    }
    assert!(f.iter().all(|v| v.abs() < 1e-12));
    // A bound below one photon's: the step carries the rest of the mean, and of the second moment.
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 0.5 * k }];
    let (c, f, _, _) = diffusion(&[plane(gamma, k)], &classes, &[[0.5 * k * k * gamma, 0.0, 0.0], [0.0; 3], [0.0; 3]], None, &[C64::real(0.7)]);
    assert!((f[0] - 0.5 * k * gamma).abs() < 1e-12);
    assert!((c[0][0] - 0.75 * k * k * gamma).abs() < 1e-10);
}

#[test]
fn the_factor_reproduces_the_rate_and_drops_null_directions() {
    let rate = [[4.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let (l, _) = factor(&rate, 4.0, 10);
    for a in 0..3 {
        for b in 0..3 {
            let llt: f64 = (0..3).map(|c| l[a][c] * l[b][c]).sum();
            assert!((llt - rate[a][b]).abs() < 1e-14);
        }
    }
    // Rounding-sized pivots are no direction.
    let (l, _) = factor(&[[1.0, 0.0, 0.0], [0.0, 1e-18, 0.0], [0.0, 0.0, -1e-18]], 1.0, 10);
    assert_eq!((l[1][1], l[2][2], l[2][1]), (0.0, 0.0, 0.0));
}

#[test]
fn spreading_is_the_identity_in_free_flight() {
    let reference = Reference {
        p: [0.0; 3],
        potential: Quadratic::default(),
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        curvatures: [0.0; 3],
        gradients: [0.0; 3],
    };
    let (push, shift) = spreading(&reference, 1.0, 0.5, &[1.0, 2.0, 3.0], &[-1.0, 0.5, 0.0]);
    assert_eq!(push, [1.0, 2.0, 3.0]);
    assert!(shift.iter().zip([-1.0, 0.5, 0.0]).all(|(a, b)| (a - b).abs() < 1e-15));
}

/// LIMIT_S part 2 (LIMIT_N2 §5.6): the pending split closes. A sequence of indefinite fast parts τW (diagonals of
/// either sign, sizes 10⁶ apart): each step's drawn part positive semidefinite, the pending negative semidefinite,
/// drawn + Δpending = τW to rounding, and over the sequence Σ drawn + pending_end = Σ τW.
#[test]
#[ignore = "LIMIT_S part 2 (research): run by name"]
fn pending_split_closes() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut uniform = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let sizes: [f64; 3] = [1e-4, 1.0, 1e2];
    let mut pending = [[0.0f64; 3]; 3];
    let (mut drawn_sum, mut tw_sum) = ([[0.0f64; 3]; 3], [[0.0f64; 3]; 3]);
    for _ in 0..2000 {
        let mut tw = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in a..3 {
                let v = uniform() * (sizes[a] * sizes[b]).sqrt();
                tw[a][b] = v;
                tw[b][a] = v;
            }
        }
        let cov: Mat3 = std::array::from_fn(|a| std::array::from_fn(|b| pending[a][b] + tw[a][b]));
        let (drawn, kept) = split3(&cov);
        let size = (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).map(|(a, b)| cov[a][b].abs().max(tw[a][b].abs())).fold(0.0, f64::max);
        let (vd, _) = eigen3(&drawn);
        let (vk, _) = eigen3(&kept);
        assert!(vd.iter().all(|&l| l >= -1e-13 * size), "drawn {vd:?}");
        assert!(vk.iter().all(|&l| l <= 1e-13 * size), "kept {vk:?}");
        for a in 0..3 {
            for b in 0..3 {
                let off = drawn[a][b] + kept[a][b] - pending[a][b] - tw[a][b];
                assert!(off.abs() <= 1e-13 * size, "step closes: {off:e} of {size:e}");
                drawn_sum[a][b] += drawn[a][b];
                tw_sum[a][b] += tw[a][b];
            }
        }
        pending = kept;
    }
    for a in 0..3 {
        for b in 0..3 {
            let scale = 2000.0 * (sizes[a] * sizes[b]).sqrt();
            assert!((drawn_sum[a][b] + pending[a][b] - tw_sum[a][b]).abs() <= 1e-12 * scale, "sum {a}{b}");
        }
    }
}

/// LIMIT_S part 2 (LIMIT_N2 §5.6): the factor refuses an indefinite rate -- LIMIT_N §1.3's step (C_xx 2.5e-4, C_yy
/// 3.8e-4, C_zz −69.3, C_yz −54.0, C_xz −4.2) -- instead of a Λ with ΛΛᵀ ≠ C; a semidefinite one it factors.
#[test]
#[ignore = "LIMIT_S part 2 (research): run by name"]
fn factor_refuses_indefinite() {
    let c = [[2.5e-4, 0.0, -4.2], [0.0, 3.8e-4, -54.0], [-4.2, -54.0, -69.3]];
    assert!(factor_strict(&c, 69.3, 45).is_err());
    let good = [[4.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let (l, _) = factor_strict(&good, 4.0, 10).expect("semidefinite");
    for a in 0..3 {
        for b in 0..3 {
            let llt: f64 = (0..3).map(|k| l[a][k] * l[b][k]).sum();
            assert!((llt - good[a][b]).abs() < 1e-14);
        }
    }
}
