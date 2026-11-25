use super::*;
use motion_atom::Quadratic;

fn plane(gamma: f64, k: f64) -> ChannelAt {
    let l = C64::real(gamma.sqrt());
    let one = |z: C64| Mat { rows: 1, cols: 1, data: vec![z] };
    ChannelAt { class: 0, axis: 2, part: None, value: one(l), gradient: [one(C64::new(0.0, k) * l), one(C64::ZERO), one(C64::ZERO)] }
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
