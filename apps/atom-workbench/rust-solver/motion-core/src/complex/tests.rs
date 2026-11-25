use super::*;

fn close(a: C64, b: C64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

/// The operators are the field's: products, quotients (Smith's, no overflow of |o|²), conjugate, moduli without
/// overflow, cis and exp, the multiply-add, the scale, the assigning forms.
#[test]
fn complex_arithmetic_is_the_field_s() {
    let (a, b) = (C64::new(1.5, -2.0), C64::new(-0.25, 3.0));
    assert_eq!(a + b, C64::new(1.25, 1.0));
    assert_eq!(a - b, C64::new(1.75, -5.0));
    assert_eq!(a * b, C64::new(1.5 * -0.25 - (-2.0 * 3.0), 1.5 * 3.0 + -2.0 * -0.25));
    assert_eq!(a * 2.0, C64::new(3.0, -4.0));
    assert_eq!(a.scale(2.0), C64::new(3.0, -4.0));
    assert_eq!(-a, C64::new(-1.5, 2.0));
    assert_eq!(a.conj(), C64::new(1.5, 2.0));
    assert_eq!(a.norm_sqr(), 6.25);
    assert_eq!(a.abs(), 2.5);
    assert!(close((a / b) * b, a, 4.0 * f64::EPSILON));
    // Smith's quotient where |o|² would overflow, both orderings of |re| and |im|.
    let big = C64::new(1e300, 2e300);
    assert!(close(big / big, C64::ONE, 4.0 * f64::EPSILON));
    let big = C64::new(3e300, 1e300);
    assert!(close(big / big, C64::ONE, 4.0 * f64::EPSILON));
    assert!((C64::new(1e200, 1e200).abs() - 2f64.sqrt() * 1e200).abs() <= 1e185);
    assert_eq!(C64::ZERO.mul_add(a, b), a * b);
    assert_eq!(b.mul_add(a, C64::ONE), b + a);
    let z = C64::cis(0.75);
    assert!(close(z, C64::new(0.75f64.cos(), 0.75f64.sin()), 0.0));
    assert!(close(C64::new(0.3, 0.75).exp(), z.scale(0.3f64.exp()), 2.0 * f64::EPSILON));
    let (mut x, mut y, mut w) = (a, a, a);
    x += b;
    y -= b;
    w *= b;
    assert_eq!((x, y, w), (a + b, a - b, a * b));
    assert_eq!(a.abs1(), 3.5);
    assert!(a.is_finite() && !C64::new(f64::NAN, 0.0).is_finite());
}

/// The principal root: its square is the number, Re ≥ 0, the cut's side by Im's sign.
#[test]
fn complex_sqrt_is_the_principal_root() {
    for z in [C64::new(4.0, 0.0), C64::new(-4.0, 0.0), C64::new(-4.0, -0.0), C64::new(3.0, -4.0), C64::new(-3.0, 4.0), C64::new(1e-300, 1e300), C64::ZERO] {
        let r = z.sqrt();
        assert!(r.re >= 0.0, "{z:?}: {r:?}");
        assert!(close(r * r, z, 4.0 * f64::EPSILON), "{z:?}: {r:?}");
    }
    assert_eq!(C64::new(-4.0, 0.0).sqrt(), C64::new(0.0, 2.0));
    assert_eq!(C64::new(-4.0, -0.0).sqrt(), C64::new(0.0, -2.0));
}
