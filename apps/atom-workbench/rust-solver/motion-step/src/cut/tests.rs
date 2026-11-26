use super::*;
use motion_core::gauss_legendre;

#[test]
fn the_spherical_bessels_both_ways() {
    for &x in &[0.3_f64, 2.0, 7.5, 40.0, -3.0] {
        let j = bessels(x, 30);
        let (s, c) = x.sin_cos();
        assert!((j[0] - s / x).abs() < 1e-15);
        assert!((j[1] - (s / (x * x) - c / x)).abs() < 1e-14);
        let j2 = (3.0 / (x * x) - 1.0) * s / x - 3.0 * c / (x * x);
        assert!((j[2] - j2).abs() < 1e-13, "{x}: {} {j2}", j[2]);
        // The recurrence's identity j_{l−1} + j_{l+1} = (2l + 1)/x · j_l everywhere.
        for l in 1..28 {
            let r = j[l - 1] + j[l + 1] - (2 * l + 1) as f64 / x * j[l];
            assert!(r.abs() < 1e-12 * (1.0 + j[l].abs() * (2 * l + 1) as f64 / x.abs()), "{x} l {l}");
        }
    }
}

#[test]
fn the_phase_weights_integrate_a_polynomial_against_the_phase_exactly() {
    // ∫_{−1}^{1} (1 + t + t³) e^{iκt} dt by the 6-point interpolant against the phase, and by a fine midpoint sum.
    for &kappa in &[0.0, 3.0, 80.0] {
        let (w, _) = phase_weights(6, kappa);
        let rule = gauss_legendre(6);
        let f = |t: f64| 1.0 + t + t * t * t;
        let got = (0..6).fold(C64::ZERO, |s, k| s + w[k].scale(f(rule.nodes[k])));
        let m = 400_000;
        let exact = (0..m).fold(C64::ZERO, |s, i| {
            let t = -1.0 + (i as f64 + 0.5) * 2.0 / m as f64;
            s + C64::cis(kappa * t).scale(f(t) * 2.0 / m as f64)
        });
        assert!((got - exact).abs() < 1e-8, "{kappa}: {got:?} {exact:?}");
    }
}

#[test]
fn a_quotient_by_groups_is_the_flat_rule_s() {
    use crate::picture::Picture;
    // Two pairs 1000 rad/µs apart in one block (a weak coupling joins them), the state in both: ∫ tr(Oρ) ds over a
    // skip by the groups' demodulated envelopes against the exact phases, and by a fine flat rule.
    let mut g0 = Mat { rows: 4, cols: 4, data: vec![C64::ZERO; 16] };
    for (i, e) in [0.0, 3.0, 1000.0, 1004.0].iter().enumerate() {
        g0[(i, i)] = C64::new(*e, -0.01 * i as f64);
    }
    g0[(0, 1)] = C64::real(0.7);
    g0[(1, 0)] = C64::real(0.7);
    g0[(2, 3)] = C64::real(0.5);
    g0[(3, 2)] = C64::real(0.5);
    g0[(0, 2)] = C64::real(1e-30);
    g0[(2, 0)] = C64::real(1e-30);
    let (picture, _) = Picture::new(&g0, &[vec![0, 1, 2, 3]], Vec::new(), 0.3).unwrap();
    let x0 = [C64::new(0.6, 0.0), C64::new(0.0, 0.3), C64::new(0.5, 0.1), C64::real(0.2)];
    let (skip, _) = picture.begin(-0.5, 0.5, &x0).unwrap();
    let o: Vec<C64> = (0..16).map(|k| C64::new((k % 5) as f64 * 0.1, (k % 3) as f64 * 0.05)).collect();
    let quotient = |x: &[C64]| -> C64 {
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let mut s = C64::ZERO;
        for p in 0..4 {
            for q in 0..4 {
                s += x[p].conj() * o[p * 4 + q] * x[q];
            }
        }
        s.scale(1.0 / norm)
    };
    // Flat: 20 panels of 60 points.
    let mut flat = C64::ZERO;
    for p in 0..20 {
        let (c, h) = (-0.5 + (p as f64 + 0.5) / 20.0, 0.5 / 20.0);
        let rule = gauss_legendre(60);
        for k in 0..60 {
            let (x, _) = picture.state_at(&skip, c + h * rule.nodes[k]);
            flat += quotient(&x).scale(h * rule.weights[k]);
        }
    }
    // Groups: {eigencomponents near 0} and {near 1000}, centres their midpoints; one panel of 16 points.
    let near: Vec<usize> = (0..4).filter(|&p| picture.lambda[p].re < 500.0).collect();
    let far: Vec<usize> = (0..4).filter(|&p| picture.lambda[p].re >= 500.0).collect();
    let centre = |g: &[usize]| 0.5 * g.iter().map(|&p| picture.lambda[p].re).fold(f64::INFINITY, f64::min) + 0.5 * g.iter().map(|&p| picture.lambda[p].re).fold(f64::NEG_INFINITY, f64::max);
    let groups = [near.clone(), far.clone()];
    let centres = [centre(&near), centre(&far)];
    let (points, h, c) = (16, 0.5, 0.0);
    let rule = gauss_legendre(points);
    let mut grouped = C64::ZERO;
    for gi in 0..2 {
        for qi in 0..2 {
            let omega = centres[gi] - centres[qi];
            let (w, _) = phase_weights(points, -omega * 0.3 * h);
            let shift = C64::cis(-omega * 0.3 * (c - skip.a));
            for k in 0..points {
                let s = c + h * rule.nodes[k];
                let (z, _) = picture.eigen_at(&skip, s);
                let parts: Vec<Vec<C64>> = (0..2).map(|g| demodulated(&picture, &z, &groups[g], centres[g], s - skip.a).0).collect();
                let norm: f64 = parts.iter().map(|v| v.iter().map(|c| c.norm_sqr()).sum::<f64>()).sum();
                // tr(O x̂_g x̂_q†) = x̂_q† O x̂_g.
                let mut t = C64::ZERO;
                for p in 0..4 {
                    for q in 0..4 {
                        t += parts[qi][p].conj() * o[p * 4 + q] * parts[gi][q];
                    }
                }
                grouped += (w[k] * shift * t).scale(h / norm);
            }
        }
    }
    assert!((grouped - flat).abs() < 1e-12 * flat.abs(), "{grouped:?} {flat:?}");
}

#[test]
fn a_carried_weighing_stands_at_its_counts() {
    use crate::picture::Picture;
    // 14 §3 "选切"; T.report l.186: two pairs 1000 rad/µs apart, the cut of two groups chosen by the search; carried at
    // the same flat and reaching counts it is built alone (no search, less work) or, carried flat, the flat rule at once;
    // at another flat count the whole search again. Where no cut can pay its least cost and the search's price, none.
    let mut g0 = Mat { rows: 4, cols: 4, data: vec![C64::ZERO; 16] };
    for (i, e) in [0.0, 3.0, 1000.0, 1004.0].iter().enumerate() {
        g0[(i, i)] = C64::new(*e, -0.01 * i as f64);
    }
    g0[(0, 1)] = C64::real(0.7);
    g0[(1, 0)] = C64::real(0.7);
    g0[(2, 3)] = C64::real(0.5);
    g0[(3, 2)] = C64::real(0.5);
    let (picture, _) = Picture::new(&g0, &[vec![0, 1], vec![2, 3]], Vec::new(), 0.3).unwrap();
    let x0 = [C64::new(0.6, 0.0), C64::new(0.0, 0.3), C64::new(0.5, 0.1), C64::real(0.2)];
    let (skip, _) = picture.begin(-0.5, 0.5, &x0).unwrap();
    let amplitudes: Vec<f64> = skip.z.iter().map(|z| z.abs()).collect();
    let bound = vec![1.0; 16];
    let bandwidth = 2.0 * 1004.0;
    let flat = (flat_points(bandwidth, 0.3, 4), bandwidth);
    let (point_work, pair_work) = (1000.0, 100.0);
    let (searched, weighed, w0) = choose(&picture, &skip, 0.5, &amplitudes, &bound, flat, point_work, pair_work, 4, None);
    let cut = searched.expect("the two groups pay");
    let weighed = weighed.expect("weighed");
    assert_eq!((weighed.flat, weighed.reach, weighed.groups), (flat.0, 4, 2));
    assert_eq!(cut.groups.len(), 2);
    let (again, carried, w1) = choose(&picture, &skip, 0.5, &amplitudes, &bound, flat, point_work, pair_work, 4, Some(weighed));
    assert_eq!(again.as_ref(), Some(&cut));
    assert_eq!(carried, Some(weighed));
    assert!(w1.0 < w0.0, "{} {}", w1.0, w0.0);
    let flat_kept = Weighed { groups: 0, ..weighed };
    let (none, carried, w2) = choose(&picture, &skip, 0.5, &amplitudes, &bound, flat, point_work, pair_work, 4, Some(flat_kept));
    assert!(none.is_none() && carried == Some(flat_kept) && w2.0 < w1.0);
    let elsewhere = Weighed { flat: flat.0 + 1, ..flat_kept };
    let (anew, carried, _) = choose(&picture, &skip, 0.5, &amplitudes, &bound, flat, point_work, pair_work, 4, Some(elsewhere));
    assert_eq!((anew.as_ref(), carried), (Some(&cut), Some(weighed)));
    let (few, nothing, _) = choose(&picture, &skip, 0.5, &amplitudes, &bound, (8, bandwidth), point_work, pair_work, 4, None);
    assert!(few.is_none() && nothing.is_none());
}
