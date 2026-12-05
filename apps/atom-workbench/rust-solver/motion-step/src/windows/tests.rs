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

/// Three windows, one an axis, of degree 6.
fn reads() -> Reads {
    Reads { windows: (0..3).map(|a| Window { at: 4.0, axis: a, lower: 2.0 + 0.3 * a as f64, upper: 5.0, degree: 6 }).collect() }
}

/// z moved from the centre `from` to the centre `to` on axis a (`shift`'s binomial).
fn moved(windows: &Windows, a: usize, z: &[f64], from: f64, to: f64) -> Vec<f64> {
    let b = (from - to) / windows.axes[a].scale();
    (0..z.len())
        .map(|j| {
            let (mut bp, mut sum) = (1.0, 0.0);
            for k in (0..=j).rev() {
                sum += windows.binomial[j][k] * bp * z[k];
                bp *= b;
            }
            sum
        })
        .collect()
}

/// The stretch's ∫κ, ∫κ² and z_k = ∫κ((t − c)/S)^k against a 400-point composite Gauss–Legendre sum of the path's own
/// flow, on the whole step and on a part of it: within 1e-13 of the integrals' sizes (the round-off's).
#[test]
fn a_stretch_is_its_paths_integrals() {
    let path = path();
    let windows = Windows::new(&reads());
    let rule = gauss_legendre(40);
    for (from, to) in [(2.0, 5.0), (2.7, 4.1)] {
        let mut work = 0.0;
        let mut s = Area::default();
        windows.stretch(from, to, &path, &mut work, &mut s);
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
            let (got, gz) = (&s.whole[a].0, &s.whole[a].1);
            for i in 0..2 {
                assert!((got[i] - sums[i]).abs() <= 1e-13 * sizes[i], "axis {a} sum {i}: {} against {}", got[i], sums[i]);
            }
            for j in 0..7 {
                assert!((gz[j] - z[j]).abs() <= 1e-13 * zs[j].max(sizes[0]), "axis {a} z{j}: {} against {}", gz[j], z[j]);
            }
        }
    }
}

/// A window end inside a stretch read on the stretch's own pieces, on its own axis alone (`integrate` to the end, no
/// flow), its moments moved straight to an origin's centre, is the stretch from its start to the end integrated
/// afresh and moved there, within the round-off (1e-13 of the integrals' sizes), at ends inside a piece, on a piece's
/// edge and at the stretch's end; the whole stretch read so is the stretch itself.
#[test]
fn an_end_is_its_stretch_to_the_end() {
    let path = path();
    let windows = Windows::new(&reads());
    let (from, to) = (2.0, 5.0);
    let (mut work, mut area) = (0.0, Area::default());
    windows.stretch(from, to, &path, &mut work, &mut area);
    let Area { pieces, mut powers, mut w, .. } = area.clone();
    assert!(pieces.len() > 2, "several pieces: {}", pieces.len());
    let edge = pieces[1].centre + pieces[1].half;
    for at in [2.37, edge, 3.9, 4.999, to] {
        let (mut fresh_work, mut fresh) = (0.0, Area::default());
        windows.stretch(from, at, &path, &mut fresh_work, &mut fresh);
        for a in 0..3 {
            let axis = &windows.axes[a];
            let cq = axis.centre(axis.origin(from));
            let (mut end_work, mut sums, mut z) = (0.0, [0.0; 2], vec![0.0; 7]);
            integrate(&windows.binomial, axis.scale(), &pieces, a, (from, at), false, cq, &mut sums, &mut z, &mut powers, &mut w, &mut end_work);
            assert!(end_work > 0.0 && fresh_work > 0.0);
            let (want, fz) = (&fresh.whole[a].0, moved(&windows, a, &fresh.whole[a].1, fresh.centre, cq));
            let size = want[0].abs().max(want[1].abs()).max(1.0);
            for i in 0..2 {
                assert!((sums[i] - want[i]).abs() <= 1e-13 * size, "end {at} axis {a} sum {i}: {} against {}", sums[i], want[i]);
            }
            for j in 0..fz.len() {
                assert!((z[j] - fz[j]).abs() <= 1e-13 * size.max(fz[j].abs()), "end {at} axis {a} z{j}: {} against {}", z[j], fz[j]);
            }
        }
    }
    for a in 0..3 {
        let (mut again, mut z, mut w2) = ([0.0; 2], vec![0.0; 7], 0.0);
        integrate(&windows.binomial, windows.axes[a].scale(), &pieces, a, (from, to), true, area.centre, &mut again, &mut z, &mut powers, &mut w, &mut w2);
        assert_eq!(again, area.whole[a].0);
        assert_eq!(z, area.whole[a].1);
    }
}
