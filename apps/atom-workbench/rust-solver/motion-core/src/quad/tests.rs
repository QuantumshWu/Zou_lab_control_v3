use crate::larger;
use super::*;

fn ulp(x: f64) -> f64 {
    if x == 0.0 {
        f64::MIN_POSITIVE
    } else {
        f64::from_bits(x.abs().to_bits() + 1) - x.abs()
    }
}

/// Every rule up to 40 nodes integrates x^{2n−2} exactly and x^{2n−1} to zero, to round-off; the weights sum to 2; the
/// nodes ascend and are symmetric; the cache gives the same rule.
#[test]
fn quad_gauss_legendre_is_exact_to_its_degree() {
    for n in 1..=40usize {
        let rule = gauss_legendre(n);
        assert_eq!(rule.nodes.len(), n);
        assert!(rule.nodes.windows(2).all(|p| p[0] < p[1]), "n {n} ascending");
        assert!((0..n).all(|i| rule.nodes[i] == -rule.nodes[n - 1 - i] && rule.weights[i] == rule.weights[n - 1 - i]));
        let sum: f64 = rule.weights.iter().sum();
        assert!((sum - 2.0).abs() <= 4.0 * n as f64 * UNIT_ROUNDOFF, "n {n}: Σw = {sum}");
        let degree = 2 * n - 2;
        let integral: f64 = rule.nodes.iter().zip(&rule.weights).map(|(x, w)| w * x.powi(degree as i32)).sum();
        let exact = 2.0 / (degree + 1) as f64;
        assert!((integral - exact).abs() <= 8.0 * n as f64 * UNIT_ROUNDOFF, "n {n}: {integral} against {exact}");
        let odd: f64 = rule.nodes.iter().zip(&rule.weights).map(|(x, w)| w * x.powi(degree as i32 + 1)).sum();
        assert!(odd.abs() <= 8.0 * n as f64 * UNIT_ROUNDOFF);
        let (Cow::Borrowed(a), Cow::Borrowed(b)) = (&rule, gauss_legendre(n)) else { panic!("n {n} not cached") };
        assert!(std::ptr::eq(*a, b));
    }
}

/// The FastGL rules (n > 100) against Newton's method on the recurrence node by node (nodes within 4 of their ulps or the
/// recurrence's own γ_n, weights within 8 ε of the largest or its γ_{6n+12} -- the old port's measured bounds) and against
/// nodes in 34 digits (within 4 ulps, nodes and weights).
#[test]
fn quad_gauss_legendre_beyond_a_hundred_is_newton_s() {
    for n in [101usize, 102, 150, 543, 1031, 4097] {
        let rule = gauss_legendre(n);
        let largest = rule.weights.iter().cloned().fold(0.0, larger);
        for k in 1..=n.div_ceil(2) {
            let (x, w) = newton(n, k);
            let (y, v) = (rule.nodes[n - k], rule.weights[n - k]);
            // The reference's node from the n-term recurrence errs by up to γ_n of the spacing's scale.
            assert!((y - x).abs() <= (4.0 * ulp(x)).max(crate::units::rounding(n) * x.abs()), "n {n} node {k}: {y} against {x}");
            // The reference's weight from the n-term recurrence errs by up to γ_{6n+12} of itself.
            let within = (8.0 * f64::EPSILON * largest).max(crate::units::rounding(6 * n + 12) * w);
            assert!((v - w).abs() <= within, "n {n} node {k}: weight {v} against {w}");
        }
        let sum: f64 = rule.weights.iter().sum();
        assert!((sum - 2.0).abs() <= 1e-13);
    }
    // (n, node from the largest, 0-based, x, w) in 34 digits, rounded once.
    let exact: [(usize, usize, f64, f64); 5] = [
        (102, 50, 0.015324060066795877, 0.03064572085097281),
        (543, 225, 0.2627716195275319, 0.00557716580544647),
        (1031, 0, 0.9999972823190721, 6.974443721552675e-06),
        (1031, 515, 0.0, 0.003045654177905244),
        (10007, 0, 0.9999999711273955, 7.409642661908499e-08),
    ];
    for (n, j, x, w) in exact {
        let rule = gauss_legendre(n);
        let (y, v) = (rule.nodes[n - 1 - j], rule.weights[n - 1 - j]);
        assert!((y - x).abs() <= 4.0 * ulp(x) && (v - w).abs() <= 4.0 * ulp(w), "n {n} node {j}: {y}, {v}");
    }
}

/// Within the Newton bound every rule is the cache's, borrowed, bit for bit the rule Newton's method makes; beyond it
/// the rule is made at the call and owned, the same bits each call, and the cache holds no order above the bound.
#[test]
fn quad_gauss_legendre_caches_only_the_newton_rules() {
    let bits = |r: &Rule| r.nodes.iter().chain(&r.weights).map(|x| x.to_bits()).collect::<Vec<u64>>();
    for n in 1..=GAUSS_LEGENDRE_NEWTON {
        let rule = gauss_legendre(n);
        assert!(matches!(rule, Cow::Borrowed(_)), "n {n} not cached");
        assert_eq!(bits(&rule), bits(&make(n)), "n {n}");
    }
    for n in [GAUSS_LEGENDRE_NEWTON + 1, 150, 543, 4097] {
        let (rule, again) = (gauss_legendre(n), gauss_legendre(n));
        assert!(matches!(rule, Cow::Owned(_)), "n {n} cached");
        assert_eq!(bits(&rule), bits(&again), "n {n}");
    }
    let cache = CACHE.get().expect("the cache made").lock().unwrap_or_else(|e| e.into_inner());
    assert!(cache.keys().all(|&n| n <= GAUSS_LEGENDRE_NEWTON), "orders beyond the bound kept");
}

/// ln Γ at known values and its recurrence ln Γ(a + 1) = ln Γ(a) + ln a.
#[test]
fn quad_ln_gamma() {
    assert!(ln_gamma(1.0).abs() <= 8.0 * UNIT_ROUNDOFF && ln_gamma(2.0).abs() <= 8.0 * UNIT_ROUNDOFF);
    assert!((ln_gamma(0.5) - 0.5 * PI.ln()).abs() <= 8.0 * UNIT_ROUNDOFF);
    assert!((ln_gamma(10.0) - 362_880f64.ln()).abs() <= 1e-14 * 12.8);
    assert!((ln_gamma(1e-3) - 6.907_178_885_383_854).abs() <= 1e-14 * 6.9);
    for a in [0.1, 0.7, 3.3, 25.0, 170.5] {
        let d = ln_gamma(a + 1.0) - ln_gamma(a) - f64::ln(a);
        assert!(d.abs() <= 1e-14 * ln_gamma(a + 1.0).abs().max(1.0), "a {a}: {d:e}");
    }
}

/// P + Q = 1; P(1, x) = 1 − e^{−x}; P(½, 1) = erf 1; Q small to its own relative round-off; the ends.
#[test]
fn quad_incomplete_gamma() {
    for (a, x) in [(0.5, 0.2), (1.0, 3.0), (3.5, 2.0), (3.5, 9.0), (40.0, 35.0), (40.0, 60.0)] {
        let (p, w) = gamma_lower(a, x);
        let (q, _) = gamma_upper(a, x);
        assert!(w.0 > 0.0);
        assert!((p + q - 1.0).abs() <= 1e-14, "a {a}, x {x}: {p} + {q}");
    }
    for x in [0.1, 1.0, 2.5, 7.0] {
        assert!((gamma_lower(1.0, x).0 - (1.0 - f64::exp(-x))).abs() <= 1e-15);
    }
    assert!((gamma_lower(0.5, 1.0).0 - 0.842_700_792_949_714_9).abs() <= 1e-15);
    let (q, _) = gamma_upper(1.0, 50.0);
    assert!((q / f64::exp(-50.0) - 1.0).abs() <= 1e-13, "{q:e}");
    assert_eq!((gamma_lower(2.0, 0.0).0, gamma_upper(2.0, 0.0).0), (0.0, 1.0));
}

/// The points of the second kind; the interpolant passes through its values and approximates eˣ within Bernstein's
/// bound; the bound is its formula.
#[test]
fn quad_chebyshev_interpolation() {
    let (a, b) = (-0.5, 2.0);
    let (p, _) = Chebyshev::points(a, b, 5);
    assert!((p[0] - b).abs() <= 8.0 * UNIT_ROUNDOFF && (p[4] - a).abs() <= 8.0 * UNIT_ROUNDOFF && (p[2] - 0.75).abs() <= 8.0 * UNIT_ROUNDOFF);
    for n in [2usize, 3, 9, 20] {
        let (pts, _) = Chebyshev::points(a, b, n);
        let values: Vec<f64> = pts.iter().map(|x| x.exp()).collect();
        let (c, w) = Chebyshev::fit(a, b, &values);
        assert!(w.0 > 0.0 && c.coefficients.len() == n);
        for (x, f) in pts.iter().zip(&values) {
            assert!((c.eval(*x).0 - f).abs() <= 16.0 * n as f64 * UNIT_ROUNDOFF * 7.4, "n {n} at {x}");
        }
        // eˣ on the ellipse of parameter ρ about [a, b] is at most e^{(a+b)/2 + (b−a)/2·(ρ + 1/ρ)/2}.
        let rho: f64 = 4.0;
        let m = (0.75 + 1.25 * 0.5 * (rho + 1.0 / rho)).exp();
        let bound = Chebyshev::bernstein_bound(m, rho, n) + 64.0 * UNIT_ROUNDOFF * 7.4;
        for i in 0..=50 {
            let x = a + (b - a) * i as f64 / 50.0;
            assert!((c.eval(x).0 - x.exp()).abs() <= bound, "n {n} at {x}");
        }
    }
    let (c, _) = Chebyshev::fit(0.0, 1.0, &[3.0]);
    assert_eq!(c.eval(0.4).0, 3.0);
    assert_eq!(Chebyshev::bernstein_bound(2.0, 3.0, 2), 4.0 * 2.0 / 9.0 / 2.0);
}
