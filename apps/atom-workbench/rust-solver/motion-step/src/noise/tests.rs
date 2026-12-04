use super::*;
use motion_atom::Quadratic;

/// One plane-wave channel √Γ·e^{ikx} on one state: its layout, its jump element and gradient.
fn plane(gamma: f64, k: f64) -> (ChannelLayout, Vec<C64>, Vec<[C64; 3]>) {
    let l = C64::real(gamma.sqrt());
    (ChannelLayout::single(1, 0, 2, None, vec![(0, 0, 0, 0)]), vec![l], vec![[C64::new(0.0, k) * l, C64::ZERO, C64::ZERO]])
}

/// The diffusion of `plane` at phase 1.
fn plane_diffusion(gamma: f64, k: f64, classes: &[Class]) -> (Mat3, Vec3, f64) {
    let (layout, values, gradients) = plane(gamma, k);
    diffusion(&layout, (&values, &gradients), &[C64::ONE], classes, &[C64::real(0.7)])
}

#[test]
fn a_plane_wave_s_jumps_carry_its_whole_absorption() {
    let (gamma, k) = (6.0, 8.0);
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 2.0 * k }];
    let (c, f, _) = plane_diffusion(gamma, k, &classes);
    for row in c {
        for v in row {
            assert!(v.abs() < 1e-12 * gamma * k * k, "{c:?}");
        }
    }
    assert!(f.iter().all(|v| v.abs() < 1e-12));
    // A bound below one photon's: the step carries the rest of the mean, and of the second moment.
    let classes = [Class { wave_number: 8.0, spread: 0.0, absorbed: 0.5 * k }];
    let (c, f, _) = plane_diffusion(gamma, k, &classes);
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
