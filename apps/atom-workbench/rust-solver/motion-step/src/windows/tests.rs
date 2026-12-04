use super::*;
use crate::reference::Reference;
use crate::trajectory::Window;
use motion_atom::Quadratic;
use motion_core::gauss_legendre;

/// A step's path on a rotated reference with a stable, an unstable and a free axis, a gradient and a drive: its
/// oscillation over the step is three rates' worth (ω·τ ≈ 6), so the stretch takes several pieces.
fn path() -> Path {
    let (c, s) = (0.6, 0.8);
    let reference = Reference {
        p: [0.1, -0.2, 0.05],
        potential: Quadratic { value: 0.0, gradient: [0.0; 3], hessian: [[0.0; 3]; 3] },
        axes: [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]],
        curvatures: [3.0, -0.5, 0.0],
        gradients: [0.4, -1.2, 0.7],
    };
    Path {
        reference,
        t0: 2.0,
        tau: 3.0,
        r0: [0.3, 0.1, -0.2],
        kappa0: [1.5, -0.7, 2.0],
        drive: [0.2, 0.1, -0.3],
        factor: [[0.0; 3]; 3],
        increment: [0.0; 3],
        moment: [0.0; 3],
        hbar_over_mass: 1.5,
    }
}

/// The stretch's ∫κ, ∫κ² and z_k = ∫κ((t − c)/S)^k against a 400-point composite Gauss–Legendre sum of the path's own
/// flow, on the whole step and on a part of it: within 1e-13 of the integrals' sizes (the round-off's).
#[test]
fn a_stretch_is_its_paths_integrals() {
    let path = path();
    let reads = Reads { windows: (0..3).map(|a| Window { at: 4.0, axis: a, lower: 2.0 + 0.3 * a as f64, upper: 5.0, degree: 6 }).collect() };
    let windows = Windows::new(&reads);
    let rule = gauss_legendre(40);
    for (from, to) in [(2.0, 5.0), (2.7, 4.1)] {
        let mut work = 0.0;
        let mut s = Stretch::default();
        windows.stretch(from, to, &path, &mut work, &mut s, &mut Vec::new(), &mut Vec::new());
        assert!(work > 0.0);
        let panels = 10;
        let width = (to - from) / panels as f64;
        for a in 0..3 {
            let scale = windows.axes[a].scale();
            let (mut sums, mut sizes) = ([0.0; 2], [0.0; 2]);
            let mut z = vec![0.0; 7];
            let mut zs = vec![0.0; 7];
            for p in 0..panels {
                let c = from + (p as f64 + 0.5) * width;
                for (x, w) in rule.nodes.iter().zip(&rule.weights) {
                    let t = c + 0.5 * width * x;
                    let w = 0.5 * width * w;
                    let k = path.at(t).1[a];
                    sums[0] += w * k;
                    sums[1] += w * k * k;
                    sizes[0] += w * k.abs();
                    sizes[1] += w * k * k;
                    let y = (t - s.centre) / scale;
                    for j in 0..7 {
                        z[j] += w * k * y.powi(j as i32);
                        zs[j] += w * (k * y.powi(j as i32)).abs();
                    }
                }
            }
            let (got, gz) = (&s.axes[a].0, &s.axes[a].1);
            for i in 0..2 {
                assert!((got[i] - sums[i]).abs() <= 1e-13 * sizes[i], "axis {a} sum {i}: {} against {}", got[i], sums[i]);
            }
            for j in 0..7 {
                assert!((gz[j] - z[j]).abs() <= 1e-13 * zs[j].max(sizes[0]), "axis {a} z{j}: {} against {}", gz[j], z[j]);
            }
        }
    }
}
