use super::*;
use motion_atom::Quadratic;

fn harmonic(lambda: Vec3, g: Vec3) -> Reference {
    Reference {
        p: [0.0; 3],
        potential: Quadratic { value: 0.0, gradient: g, hessian: [[lambda[0], 0.0, 0.0], [0.0, lambda[1], 0.0], [0.0, 0.0, lambda[2]]] },
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        curvatures: lambda,
        gradients: g,
    }
}

#[test]
fn stumpff_functions_match_their_closed_forms() {
    for &x in &[4.0_f64, 0.25, 1e-12, 0.0, -0.25, -4.0] {
        let (c0, c1, c2) = stumpff(x);
        let s = x.abs().sqrt();
        let (e0, e1, e2) = if x > 0.0 {
            (s.cos(), s.sin() / s, (1.0 - s.cos()) / x)
        } else if x < 0.0 {
            (s.cosh(), s.sinh() / s, (1.0 - s.cosh()) / x)
        } else {
            (1.0, 1.0, 0.5)
        };
        // c₂'s closed form cancels near 0: compare against the series there.
        let e2 = if x.abs() < 1e-6 { 0.5 - x / 24.0 } else { e2 };
        assert!((c0 - e0).abs() < 1e-15 && (c1 - e1).abs() < 1e-15 && (c2 - e2).abs() < 1e-12, "x = {x}");
        let c3 = stumpff3(x);
        let e3 = if x.abs() < 1e-6 { 1.0 / 6.0 - x / 120.0 } else { (1.0 - e1) / x };
        assert!((c3 - e3).abs() < 1e-12, "c3 at {x}: {c3} {e3}");
    }
}

#[test]
fn stable_is_the_edge_cos_minus_kick_above_minus_one() {
    // Free kick (ω = 0): 1 − ω_k²τ²/2 > −1 ⇔ ω_k τ < 2, the leapfrog edge.
    let kick = Stability { omega: 0.0, kick_curvature: 1.0 };
    assert!(stable(1.99, &kick) && !stable(2.01, &kick));
    // Exact flow, no kick: cos ωτ > −1 everywhere but at ωτ = π.
    let exact = Stability { omega: 1.0, kick_curvature: 0.0 };
    assert!(stable(3.0, &exact) && !stable(std::f64::consts::PI, &exact));
    // Past the half turn ωτ = π the map aliases, whatever the cosine says (ωτ = 2π − 0.1: cos > −1).
    assert!(!stable(2.0 * std::f64::consts::PI - 0.1, &exact));
}

#[test]
fn the_flow_is_exact_on_a_harmonic_well_and_time_reversible() {
    let (hm, lambda) = (0.5, [2.0, -0.3, 0.0]);
    let reference = harmonic(lambda, [0.1, -0.2, 0.05]);
    let (r0, k0) = ([0.3, -0.1, 0.2], [1.0, 0.5, -2.0]);
    let t = 0.7;
    let (r1, k1, _) = reference.flow(&r0, &k0, t, hm);
    // Axis 0: y'' = −hm(λy + g), y = −g/λ + A cos ωt + B sin ωt.
    let w = (hm * lambda[0]).sqrt();
    let (g, y0, v0) = (0.1, 0.3, hm * 1.0);
    let y = -g / lambda[0] + (y0 + g / lambda[0]) * (w * t).cos() + v0 / w * (w * t).sin();
    assert!((r1[0] - y).abs() < 1e-14);
    // Axis 2: free fall under g.
    assert!((r1[2] - (0.2 + hm * -2.0 * t - 0.5 * hm * 0.05 * t * t)).abs() < 1e-14);
    assert!((k1[2] - (-2.0 - 0.05 * t)).abs() < 1e-14);
    let (r2, k2, _) = reference.flow(&r1, &k1, -t, hm);
    for a in 0..3 {
        assert!((r2[a] - r0[a]).abs() < 1e-14 && (k2[a] - k0[a]).abs() < 1e-14);
    }
}

#[test]
fn a_drive_lowers_the_gradient_and_the_force_is_the_expansion_s() {
    let reference = harmonic([1.0, 1.0, 1.0], [0.2, 0.0, 0.0]);
    let (r0, k0) = ([0.1, 0.0, 0.0], [0.0; 3]);
    let (a, b, _) = reference.driven(&r0, &k0, 0.3, 0.4, &[0.2, 0.0, 0.0]);
    let (c, d, _) = harmonic([1.0, 1.0, 1.0], [0.0; 3]).flow(&r0, &k0, 0.3, 0.4);
    assert_eq!((a, b), (c, d));
    let f = reference.force_at(&[0.5, 1.0, -1.0]);
    assert!((f[0] - 0.7).abs() < 1e-15 && (f[1] - 1.0).abs() < 1e-15 && (f[2] + 1.0).abs() < 1e-15);
}

#[test]
fn the_middle_is_a_fixed_point_of_the_half_flow() {
    let q = |r: &Vec3| {
        let hessian = [[2.0 + r[0], 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 0.5]];
        let gradient = [2.0 * r[0] + 0.5 * r[0] * r[0] + 0.1 * r[1], r[1] + 0.1 * r[0], 0.5 * r[2]];
        (Quadratic { value: 0.0, gradient, hessian }, Work(0.0))
    };
    let (r, k, half, hm) = ([0.2, 0.1, -0.1], [0.3, -0.2, 0.1], 0.05, 1.0);
    let (reference, (rh, _), _) = Reference::at(&q, &r, &k, half, hm).unwrap();
    for a in 0..3 {
        assert!((reference.p[a] - rh[a]).abs() < 1e-12);
    }
}

#[test]
fn a_refused_middle_hands_back_the_work_it_spent() {
    // A gradient that is no number: the first round's reach is none, refused with that round's work.
    let q = |_: &Vec3| (Quadratic { value: 0.0, gradient: [f64::NAN, 0.0, 0.0], hessian: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] }, Work(5.0));
    let Err((reason, spent)) = Reference::at(&q, &[0.0; 3], &[0.0; 3], 0.1, 1.0) else { panic!("refused") };
    assert!(reason.contains("not a number") && spent.0 > 5.0, "{reason} {spent:?}");
}
