use super::*;
use motion_core::{expm_eig, Mat, C64};

#[test]
fn tangent_is_unimodular_and_harmonic() {
    let hm = 0.7;
    for &(lambda, t) in &[(2.0, 0.3), (2.0, 5.0), (-3.0, 0.4), (-3.0, 4.0), (0.0, 1.0)] {
        let p = tangent(lambda, t, hm);
        let det = p[0][0] * p[1][1] - p[0][1] * p[1][0];
        // Within the round-off of the products (cosh² grows where the axis is unstable).
        let scale = (p[0][0] * p[1][1]).abs() + (p[0][1] * p[1][0]).abs();
        assert!((det - 1.0).abs() < 1e-14 * scale.max(1.0), "det {det} at {lambda} {t}");
    }
    let (lambda, t) = (2.0, 5.0);
    let w = (hm * lambda as f64).sqrt();
    let p = tangent(lambda, t, hm);
    assert!((p[0][0] - (w * t).cos()).abs() < 1e-13);
    assert!((p[1][0] + lambda * (w * t).sin() / w).abs() < 1e-13);
    // Composition: two halves make the whole.
    let half = tangent(lambda, t / 2.0, hm);
    let both = times(&half, &half);
    for i in 0..2 {
        for j in 0..2 {
            assert!((both[i][j] - p[i][j]).abs() < 1e-12);
        }
    }
}

/// ∫₀¹ f(x) e^{wx} dx by Gauss–Legendre on 64 panels (the tests' reference).
fn quad(w: C64, f: impl Fn(f64) -> f64) -> C64 {
    let rule = motion_core::gauss_legendre(8);
    let panels = 64;
    let mut s = C64::ZERO;
    for p in 0..panels {
        let (a, b) = (p as f64 / panels as f64, (p + 1) as f64 / panels as f64);
        for (x, wt) in rule.nodes.iter().zip(&rule.weights) {
            let t = 0.5 * (a + b) + 0.5 * (b - a) * x;
            s += (w.scale(t)).exp().scale(0.5 * (b - a) * wt * f(t));
        }
    }
    s
}

#[test]
fn the_kernels_match_their_integrals_on_both_sides_of_the_switch() {
    for &w in &[C64::new(-1.0, 0.0), C64::new(-0.6, 0.8), C64::new(0.0, 1.0), C64::new(-3.0, 2.0), C64::new(-0.2, -0.1)] {
        for &w in &[w.scale(1.0 - 1e-12), w.scale(1.0 + 1e-12)] {
            let (phi, psi, _) = kernels_counted(w);
            for m in 0..3 {
                let want_phi = quad(w, |x| x.powi(m as i32));
                let want_psi = quad(w, |x| (1.0 - x).powi(m as i32));
                assert!((phi[m] - want_phi).abs() < 1e-12, "φ_{m}({w:?}) {:?} {want_phi:?}", phi[m]);
                assert!((psi[m] - want_psi).abs() < 1e-12, "ψ_{m}({w:?}) {:?} {want_psi:?}", psi[m]);
            }
        }
    }
}

fn mat2(a: [f64; 4]) -> Mat {
    Mat { rows: 2, cols: 2, data: a.iter().map(|&x| C64::real(x)).collect() }
}

#[test]
fn a_frozen_cell_is_exact() {
    let g = Mat { rows: 2, cols: 2, data: vec![C64::new(-1.0, 0.5), C64::new(0.3, 0.0), C64::new(0.2, 0.1), C64::new(-0.4, -2.0)] };
    let zero = Mat::zeros(2, 2);
    let (c, _) = cells(&g, &zero, &zero).unwrap();
    let (u, _, _) = c.map(-0.35, 0.35, 3).unwrap();
    let (e, _) = motion_core::eig(&g).unwrap();
    let (want, _) = expm_eig(&e, 0.7);
    for (a, b) in u.data.iter().zip(&want.data) {
        assert!((*a - *b).abs() < 1e-13);
    }
}

/// The exact propagator of G(δ) = G₀ + δG₁ + ½δ²G₂ from a to b by many midpoint exponentials (the tests' reference).
fn exact(g: [&Mat; 3], a: f64, b: f64) -> Mat {
    let steps = 20000;
    let h = (b - a) / steps as f64;
    let mut u = Mat::identity(2);
    for k in 0..steps {
        let d = a + (k as f64 + 0.5) * h;
        let mut m = g[0].clone();
        m.add_scaled(C64::real(d), g[1]);
        m.add_scaled(C64::real(0.5 * d * d), g[2]);
        let (e, _) = motion_core::eig(&m).unwrap();
        let (s, _) = expm_eig(&e, h);
        u = Mat::mul(&s, &u).0;
    }
    u
}

#[test]
fn the_sub_steps_converge_to_the_exact_cell() {
    // About the node G(δ) = G₀ + δG₁ + ½δ²G₂, one half cell from the node: the sub-steps' Magnus first term, each on
    // its own middle's decomposition, converges to the exact propagator.
    let g0 = mat2([-1.0, 0.5, 0.5, -2.0]);
    let g1 = mat2([0.0, 0.8, -0.8, 0.3]);
    let g2 = mat2([0.5, 0.0, 0.2, -0.4]);
    let (c, _) = cells(&g0, &g1, &g2).unwrap();
    let want = exact([&g0, &g1, &g2], 0.0, 0.5);
    let err = |m: usize| {
        let (u, _, _) = c.map(0.0, 0.5, m).unwrap();
        u.data.iter().zip(&want.data).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max)
    };
    // Each sub-step frozen at its own middle: second order in the sub-steps.
    let (e4, e8, e16) = (err(4), err(8), err(16));
    assert!(e8 < e4 / 3.0 && e16 < e8 / 3.0, "{e4} {e8} {e16}");
}

#[test]
fn a_stiff_cell_stays_bounded() {
    // Decays 0 and −2000/µs over half a cell of 1 µs: e^{Ω₁} would grow as e^{1000}; the cell stays bounded.
    let g = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::new(0.3, 0.0), C64::new(0.0, 0.0), C64::new(-2000.0, 5.0)] };
    let gd = Mat { rows: 2, cols: 2, data: vec![C64::new(0.0, 0.1), C64::new(0.2, 0.0), C64::new(0.4, 0.0), C64::new(1.0, 0.0)] };
    let (c, _) = cells(&g, &gd, &Mat::zeros(2, 2)).unwrap();
    for m in [1, 2, 16] {
        let (u, _, _) = c.map(0.0, 1.0, m).unwrap();
        assert!(u.data.iter().all(|x| x.re.is_finite() && x.im.is_finite() && x.abs() < 10.0), "{u:?}");
    }
}

#[test]
fn a_stiff_cell_takes_the_per_sub_step_form_and_a_mild_one_the_frozen_form() {
    // Decays 0 and −2000/µs over a half cell of 1 µs: the frozen form's Ω̃ overflows, the per-sub-step form is taken.
    let g = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::new(0.3, 0.0), C64::new(0.0, 0.0), C64::new(-2000.0, 5.0)] };
    let gd = Mat { rows: 2, cols: 2, data: vec![C64::new(0.0, 0.1), C64::new(0.2, 0.0), C64::new(0.4, 0.0), C64::new(1.0, 0.0)] };
    let (c, _) = cells(&g, &gd, &Mat::zeros(2, 2)).unwrap();
    assert!(c.frozen_or_not(&Mat::identity(2), 0.0, 1.0, 1).is_none());
    // A mild generator: the frozen form stands and agrees with the per-sub-step form to the scheme's order.
    let g0 = mat2([-1.0, 0.5, 0.5, -2.0]);
    let g1 = mat2([0.0, 0.8, -0.8, 0.3]);
    let (c, _) = cells(&g0, &g1, &Mat::zeros(2, 2)).unwrap();
    let (frozen, _, _) = c.frozen_or_not(&Mat::identity(2), 0.0, 0.1, 1).expect("the frozen form");
    let want = exact([&g0, &g1, &Mat::zeros(2, 2)], 0.0, 0.1);
    let err = frozen.data.iter().zip(&want.data).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max);
    assert!(err < 1e-4, "{err}");
}

#[test]
fn a_sub_steps_omega_is_made_once_for_its_map_and_its_advances() {
    let g0 = mat2([-1.0, 0.5, 0.5, -2.0]);
    let g1 = mat2([0.0, 0.8, -0.8, 0.3]);
    let (c, _) = cells(&g0, &g1, &Mat::zeros(2, 2)).unwrap();
    let (m, _, w_map) = c.map(0.0, 0.2, 2).unwrap();
    assert_eq!(c.omegas.lock().unwrap().len(), 2);
    let x = vec![C64::new(0.3, 0.1), C64::new(-0.2, 0.4)];
    let (y, _, w_adv) = c.advance(&x, 0.0, 0.2, 2).unwrap();
    // No Ω̃ made again; the advance's work is its products alone, below the map's (which made both Ω̃).
    assert_eq!(c.omegas.lock().unwrap().len(), 2);
    assert!(w_adv.0 < w_map.0, "{} {}", w_adv.0, w_map.0);
    let (again, _, _) = c.advance(&x, 0.0, 0.2, 2).unwrap();
    assert_eq!(again, y);
    // The advance is the map applied, to the products' round-off.
    for i in 0..2 {
        let want = m[(i, 0)] * x[0] + m[(i, 1)] * x[1];
        assert!((want - y[i]).abs() < 1e-14, "{want:?} {:?}", y[i]);
    }
}
