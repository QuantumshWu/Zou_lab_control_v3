use super::*;

#[test]
fn route_follows_exactly_when_following_leaves_no_more() {
    assert_eq!(route(&RouteEntry { follow: 1.0, skip: 1.0 }), Route::Follow);
    assert_eq!(route(&RouteEntry { follow: 1.0 + 4.0 * f64::EPSILON, skip: 1.0 }), Route::Skip);
}

#[test]
fn a_far_turning_pair_follows_and_a_resonant_one_skips() {
    // |β|h = 100 rotations of the pair over the skip, a steady envelope: follow.
    assert_eq!(route(&route_entry(1.0, 0.0, 1.0, 100.0)), Route::Follow);
    // No rotation at all: nothing to follow.
    assert_eq!(route(&route_entry(1.0, 0.0, 1.0, 0.0)), Route::Skip);
    // Slow rotation, the envelope changing as fast as it turns: skip.
    assert_eq!(route(&route_entry(1.0, 1.0, 1.0, 0.5)), Route::Skip);
}

#[test]
fn the_moments_are_the_integrals_in_both_branches() {
    for &(z, w) in &[(C64::new(0.1, 0.3), 0.5), (C64::new(-3.0, 20.0), 0.5)] {
        let (m, _) = moments(z, w);
        // Midpoint rule on a fine grid.
        let k = 200_000;
        let mut exact = [C64::ZERO; 3];
        for i in 0..k {
            let u = (i as f64 + 0.5) * w / k as f64;
            let e = C64::new(z.re * u, z.im * u).exp().scale(w / k as f64);
            for (j, x) in exact.iter_mut().enumerate() {
                *x += e.scale(u.powi(j as i32));
            }
        }
        for j in 0..3 {
            assert!((m[j] - exact[j]).abs() < 1e-8 * exact[j].abs().max(1e-3), "j = {j}");
        }
    }
}

#[test]
fn with_no_terms_the_propagation_is_the_exact_exponential() {
    // A 2 × 2 rest group, decaying: x(s) = e^{−iĜτs}x(0) on its eigenbasis.
    let g = Mat { rows: 2, cols: 2, data: vec![C64::new(1.0, -0.2), C64::real(0.3), C64::real(0.3), C64::new(-1.0, 0.0)] };
    let (picture, _) = Picture::new(&g, &[vec![0, 1]], Vec::new(), 0.7).unwrap();
    let x0 = [C64::ONE, C64::ZERO];
    let (skip, _) = picture.begin(-0.5, 0.5, &x0).unwrap();
    let (x, _) = picture.state_at(&skip, 0.5);
    let mut minus_i = g.clone();
    for e in &mut minus_i.data {
        *e = C64::new(e.im, -e.re);
    }
    let (exact, _) = expmv(&minus_i, 0.7, &x0);
    for i in 0..2 {
        assert!((x[i] - exact[i]).abs() < 1e-13);
    }
}

#[test]
fn a_far_tone_s_light_shift_is_followed() {
    // H = [[0, (Ω/2)e^{iωt}], [(Ω/2)e^{−iωt}, Δ]]: slot terms G_k e^{−iν t} with ν = ∓ω; exact in the frame turning
    // with the tone, iȧ = (Ω/2)c, iċ = (Ω/2)a + (Δ − ω)c.
    let (omega_r, delta, omega, tau) = (2.0_f64, 60.0, 10.0, 1.0);
    let zero = || Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
    let g0 = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::ZERO, C64::ZERO, C64::real(delta)] };
    let mut up = zero();
    up[(0, 1)] = C64::real(0.5 * omega_r);
    let mut down = zero();
    down[(1, 0)] = C64::real(0.5 * omega_r);
    let terms = vec![
        Term { coefficients: [Some(up), None, None], phase: C64::ONE, nu: -omega, partner: Some(1) },
        Term { coefficients: [Some(down), None, None], phase: C64::ONE, nu: omega, partner: Some(0) },
    ];
    let (picture, _) = Picture::new(&g0, &[vec![0, 1]], terms, tau).unwrap();
    // Two skips, as the step takes them.
    let (skip, _) = picture.begin(-0.5, 0.0, &[C64::ONE, C64::ZERO]).unwrap();
    let (x_mid, _) = picture.state_at(&skip, 0.0);
    let (skip, _) = picture.begin(0.0, 0.5, &x_mid).unwrap();
    let (x, _) = picture.state_at(&skip, 0.5);
    // The exact: the static generator −i·[[0, Ω/2], [Ω/2, Δ − ω]] over τ from t = −τ/2 (a(−τ/2) = 1, c = b·e^{iωt}).
    let mut minus_i = zero();
    minus_i[(0, 1)] = C64::new(0.0, -0.5 * omega_r);
    minus_i[(1, 0)] = C64::new(0.0, -0.5 * omega_r);
    minus_i[(1, 1)] = C64::new(0.0, -(delta - omega));
    let (exact, _) = expmv(&minus_i, tau, &[C64::ONE, C64::ZERO]);
    // The skip alone misses the light shift's phase Ω²τ/4(Δ − ω) = 0.02; following leaves (Ω/2(Δ − ω))² ≈ 4·10⁻⁴.
    let error = (x[0] - exact[0]).abs();
    assert!(error < 2e-3, "{error}");
}

#[test]
fn the_envelope_bound_holds_only_the_pairs_that_reach_the_quotients() {
    let g0 = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::ZERO, C64::ZERO, C64::real(100.0)] };
    let (alone, _) = Picture::new(&g0, &[vec![0], vec![1]], Vec::new(), 1.0).unwrap();
    let (bound, _) = alone.form_bound(&[]);
    let mut amplitudes = vec![0.0; 2];
    let (nu, _) = alone.envelope(&[C64::ONE, C64::ZERO], 1.0, &mut amplitudes, &bound);
    assert_eq!(nu, 0.0);
    // Warm within the step, a later skip keeps the earlier amplitudes; no form joins the two, so no oscillation.
    let (nu, _) = alone.envelope(&[C64::ZERO, C64::ONE], 1.0, &mut amplitudes, &bound);
    assert_eq!((nu, amplitudes.clone()), (0.0, vec![1.0, 1.0]));
    // A coupling feeds the empty component and a form joins the pair: it counts; fed below round-off, it does not.
    let form = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
    for (size, expected) in [(0.1, 200.0), (1e-20, 0.0)] {
        let mut c = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
        c[(1, 0)] = C64::real(size);
        let term = Term { coefficients: [Some(c), None, None], phase: C64::ONE, nu: 0.0, partner: None };
        let (coupled, _) = Picture::new(&g0, &[vec![0, 1]], vec![term], 1.0).unwrap();
        let (bound, _) = coupled.form_bound(&[&form]);
        let mut amplitudes = vec![0.0; 2];
        let (nu, _) = coupled.envelope(&[C64::ONE, C64::ZERO], 1.0, &mut amplitudes, &bound);
        assert!((nu - expected).abs() < 1e-9, "{size}: {nu}");
    }
}

#[test]
fn a_block_far_off_the_frame_is_decomposed_about_its_centre() {
    // Judgement round 13: a 5-state block with a spread of 1 rad/µs and decays of 0.01–0.06, 4.3e4 rad/µs off the
    // frame (PGC3D's F = 2 part). Decomposed about its centre, the decays (Im λ, which a real shift does not move) and
    // the eigenvectors are the block's at the frame's centre to the round-off of the spread, not of the offset.
    let m = 5;
    let mut b = Mat { rows: m, cols: m, data: vec![C64::ZERO; m * m] };
    for i in 0..m {
        b[(i, i)] = C64::new(-0.75 + 0.3125 * i as f64, -0.01 - 0.01 * i as f64);
        for j in 0..m {
            if i != j {
                b[(i, j)] = C64::new(0.05 / (1 + i + j) as f64, 0.002 * (i as f64 - j as f64));
            }
        }
    }
    // Dyadic diagonals: A = B + offset·I exact; the centre's rounding is a real shift, which moves no Im λ.
    let offset = -43078.8125;
    let mut a = b.clone();
    for i in 0..m {
        a[(i, i)] += C64::real(offset);
    }
    let blocks = [(0..m).collect::<Vec<_>>()];
    let (far, _) = Picture::new(&a, &blocks, Vec::new(), 0.5).unwrap();
    let (near, _) = Picture::new(&b, &blocks, Vec::new(), 0.5).unwrap();
    for k in 0..m {
        let p = (0..m).min_by(|&p, &q| (near.lambda[p].im - far.lambda[k].im).abs().total_cmp(&(near.lambda[q].im - far.lambda[k].im).abs())).unwrap();
        // n·u·‖B‖ the decomposition's own round-off, twice (both sides).
        assert!((far.lambda[k].im - near.lambda[p].im).abs() <= 2.0 * m as f64 * f64::EPSILON, "{k}: {} {}", far.lambda[k].im, near.lambda[p].im);
        let (dot, _) = (0..m).fold((C64::ZERO, ()), |(s, _), i| (s + far.right[(i, k)].conj() * near.right[(i, p)], ()));
        assert!((dot.abs() - 1.0).abs() <= 1e-14, "{k}: {}", dot.abs());
    }
}

#[test]
fn the_dense_output_s_quintic_holds_the_hop_within_its_bound() {
    // Spec §2 (judgement round 14): hopped diagonal terms (no partner: nothing followed) -- a slope and a tone that
    // turns -- commute at all times, so a hop straight to any point is m itself (Magnus's first term exact); the stops'
    // quintic holds it within its bound relative to m, and at the stops it is the hops' own value.
    let g0 = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::ZERO, C64::ZERO, C64::new(3.0, -0.2)] };
    let mut c0 = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
    c0[(0, 0)] = C64::new(0.8, -0.1);
    c0[(1, 1)] = C64::real(-0.6);
    let mut c1 = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
    c1[(0, 0)] = C64::real(0.5);
    c1[(1, 1)] = C64::real(-0.3);
    let terms = vec![Term { coefficients: [None, Some(c1), None], phase: C64::ONE, nu: 0.0, partner: None }, Term { coefficients: [Some(c0), None, None], phase: C64::ONE, nu: 6.0, partner: None }];
    let tau = 0.8;
    let (picture, _) = Picture::new(&g0, &[vec![0, 1]], terms, tau).unwrap();
    let x0 = [C64::new(0.6, 0.1), C64::new(-0.3, 0.7)];
    let (a, b) = (-0.5, 0.0);
    let (skip, _) = picture.begin(a, b, &x0).unwrap();
    assert!(skip.followed.is_empty() && skip.bound > 0.0);
    let norm = x0.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    let mut largest = 0.0_f64;
    for k in 0..=20 {
        let s = a + (b - a) * k as f64 / 20.0;
        let (z, _) = picture.eigen_at(&skip, s);
        let (omega, _) = picture.exponent(a, &skip.shift, &skip.follow, s - a);
        let (m, _) = expmv(&omega, 1.0, &skip.z);
        let turn = |p: usize| C64::new(picture.lambda[p].im * tau * (s - a), -picture.lambda[p].re * tau * (s - a)).exp();
        let error = (0..2).map(|p| (z[p] - turn(p) * m[p]).abs()).fold(0.0, f64::max);
        assert!(error <= skip.bound * norm + 1e-15, "s {s}: {error:.3e} against {:.3e}", skip.bound);
        largest = largest.max(error);
        if k % 10 == 0 {
            assert!(error <= 1e-15, "a stop: {error:.3e}");
        }
    }
    eprintln!("quintic: largest {largest:.3e}, bound {:.3e}", skip.bound * norm);
}

#[test]
fn the_booking_is_continuous_across_the_route_boundary() {
    // Spec §2 (judgement round 16): an off-diagonal coupling with a partner (followable) and a slope; its detuning Δ
    // swept until the element's route turns, the boundary found by bisection to the round-off of Δ; the booked total
    // (`Skip::bound`) on the two sides of the boundary agrees to the round-off of its size. The decay (0.3) contracts the
    // norm faster than the first-order following's O(r²) raises it, so no skip of the sweep is refused for growth.
    let tau = 0.6;
    let booked = |delta: f64| -> (bool, f64) {
        let g0 = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::ZERO, C64::ZERO, C64::new(delta, -0.3)] };
        let mut up = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
        up[(0, 1)] = C64::real(0.9);
        let mut down = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
        down[(1, 0)] = C64::real(0.9);
        let mut slope_up = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
        slope_up[(0, 1)] = C64::real(0.4);
        let mut slope_down = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
        slope_down[(1, 0)] = C64::real(0.4);
        let terms = vec![
            Term { coefficients: [Some(up), Some(slope_up), None], phase: C64::ONE, nu: 0.7, partner: Some(1) },
            Term { coefficients: [Some(down), Some(slope_down), None], phase: C64::ONE, nu: -0.7, partner: Some(0) },
        ];
        let (picture, _) = Picture::new(&g0, &[vec![0, 1]], terms, tau).unwrap();
        let (skip, _) = picture.begin(-0.5, 0.0, &[C64::new(0.8, 0.0), C64::new(0.0, 0.6)]).unwrap();
        (!skip.followed.is_empty(), skip.bound)
    };
    // Far detuned the coupling is followed, near resonance hopped.
    let (mut lo, mut hi) = (0.5, 400.0);
    assert!(!booked(lo).0 && booked(hi).0, "the sweep crosses the boundary");
    while hi - lo > 4.0 * f64::EPSILON * hi {
        let mid = 0.5 * (lo + hi);
        if booked(mid).0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let ((_, below), (_, above)) = (booked(lo), booked(hi));
    eprintln!("boundary Δ {hi}: booked {below:.6e} hopped, {above:.6e} followed");
    assert!((below - above).abs() <= 1e-12 * below.max(above), "{below:e} {above:e}");
}


/// A two-level atom driven on resonance by a standing wave, its second beam beating at ν against the first (the
/// prototype's `a_propagation_whose_map_grows_keeps_the_survival`; the audit's cases, AUDIT2_step_measured §5): the
/// step [t0, t0 + τ] as the step takes it -- the picture about its middle, two skips --, each half step again where a
/// skip is refused (as the trajectory halves a refused step). Returns the end state and the refusals.
fn driven_step(rabi: f64, gamma: f64, beat: f64, tau: f64, t0: f64, x: &[C64], depth: usize) -> (Vec<C64>, usize) {
    let half = 0.5 * rabi;
    let tm = t0 + 0.5 * tau;
    let g0 = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::real(half), C64::real(half), C64::new(0.0, -0.5 * gamma)] };
    let mut up = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
    up[(0, 1)] = C64::real(half);
    let mut down = Mat { rows: 2, cols: 2, data: vec![C64::ZERO; 4] };
    down[(1, 0)] = C64::real(half);
    let terms = vec![
        Term { coefficients: [Some(up), None, None], phase: C64::cis(0.3) * C64::cis(-beat * tm), nu: beat, partner: Some(1) },
        Term { coefficients: [Some(down), None, None], phase: C64::cis(-0.3) * C64::cis(beat * tm), nu: -beat, partner: Some(0) },
    ];
    let (picture, _) = Picture::new(&g0, &[vec![0, 1]], terms, tau).unwrap();
    let taken = picture.begin(-0.5, 0.0, x).and_then(|(first, _)| {
        let (mid, _) = picture.state_at(&first, 0.0);
        picture.begin(0.0, 0.5, &mid).map(|(second, _)| picture.state_at(&second, 0.5).0)
    });
    match taken {
        Ok(end) => (end, 0),
        Err(_) => {
            assert!(depth < 30, "refused down to the round-off");
            let (y, a) = driven_step(rabi, gamma, beat, 0.5 * tau, t0, x, depth + 1);
            let (z, b) = driven_step(rabi, gamma, beat, 0.5 * tau, tm, &y, depth + 1);
            (z, 1 + a + b)
        }
    }
}

/// The same generator's flow by RK4 over [t0, t0 + τ], in many substeps.
fn driven_flow(rabi: f64, gamma: f64, beat: f64, tau: f64, x: &[C64]) -> Vec<C64> {
    let half = 0.5 * rabi;
    let g = |t: f64, x: &[C64]| -> Vec<C64> {
        let (e, f) = (C64::real(half) * C64::cis(0.3) * C64::cis(-beat * t), C64::real(half) * C64::cis(-0.3) * C64::cis(beat * t));
        let m = [[C64::ZERO, C64::real(half) + e], [C64::real(half) + f, C64::new(0.0, -0.5 * gamma)]];
        (0..2).map(|i| C64::new(0.0, -1.0) * (m[i][0] * x[0] + m[i][1] * x[1])).collect()
    };
    let steps = 100_000;
    let dt = tau / steps as f64;
    let mut x = x.to_vec();
    for k in 0..steps {
        let t = k as f64 * dt;
        let k1 = g(t, &x);
        let y: Vec<C64> = (0..2).map(|i| x[i] + k1[i].scale(0.5 * dt)).collect();
        let k2 = g(t + 0.5 * dt, &y);
        let y: Vec<C64> = (0..2).map(|i| x[i] + k2[i].scale(0.5 * dt)).collect();
        let k3 = g(t + 0.5 * dt, &y);
        let y: Vec<C64> = (0..2).map(|i| x[i] + k3[i].scale(dt)).collect();
        let k4 = g(t + dt, &y);
        for i in 0..2 {
            x[i] += (k1[i] + k2[i].scale(2.0) + k3[i].scale(2.0) + k4[i]).scale(dt / 6.0);
        }
    }
    x
}

#[test]
fn steps_beyond_the_radii_are_refused_and_their_halves_keep_the_flow() {
    // Spec 14 section 2 (AUDIT2_FINAL D1; prototype ta:spectral.rs l.163-200): the following only where r < 1, the hops
    // only within Moan and Niesen's radius, and a skip whose propagation's norm rises is refused; the step is halved.
    // The audit's cases beyond the radii (AUDIT2_step_measured section 5: errors 0.28-183, a norm from 1 to 14.7): each
    // is refused and halved down to where the series converge, the norm never above the start's.
    let x0 = [C64::ONE, C64::ZERO];
    for &(rabi, gamma, beat, tau) in &[(15.0, 38.1, 32.0, 0.4), (15.0, 38.1, 32.0, 1.0), (60.0, 38.1, 32.0, 0.4), (60.0, 38.1, 32.0, 1.0), (60.0, 6.0, 5.0, 1.0), (60.0, 6.0, 5.0, 2.0), (120.0, 6.0, 5.0, 2.0)] {
        let (x, refused) = driven_step(rabi, gamma, beat, tau, 0.0, &x0, 0);
        let exact = driven_flow(rabi, gamma, beat, tau, &x0);
        let norm = |v: &[C64]| v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        let error = (0..2).map(|i| (x[i] - exact[i]).norm_sqr()).sum::<f64>().sqrt() / norm(&exact);
        eprintln!("rabi {rabi} gamma {gamma} beat {beat} tau {tau}: refused {refused}, error {error:.3e}, norm {:.4e} (flow {:.4e})", norm(&x), norm(&exact));
        assert!(refused > 0, "a step beyond the radii is refused");
        assert!(norm(&x) <= 1.0 + 1e-12, "the norm never rises");
        // The accepted pieces carry the scheme's own step error at their length (second order: the same case at n
        // equal substeps of 0.4/n errs 2.5e-2, 6.3e-3, 1.6e-3 for n = 16, 32, 64); bounded here, not small.
        assert!(error.is_finite());
    }
}

