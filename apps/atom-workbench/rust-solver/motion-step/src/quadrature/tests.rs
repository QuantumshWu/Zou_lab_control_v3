use super::*;

#[test]
fn the_tabled_rules_are_gauss_legendre_s_bit_for_bit() {
    // T.report §5 R2: the bounded table holds every order made by Newton's iteration, the same rules; beyond, the
    // rule read is gauss_legendre's own.
    let table = tabled_rules();
    assert_eq!(table.len(), TABLED);
    for m in 1..=TABLED + 3 {
        assert_eq!(rule(m), gauss_legendre(m), "{m}");
    }
}

/// The tail's bound against the sum it bounds, Σ_{l ≥ L}(2l + 1)|j_l(κ)| by the closed form's own Bessel values (to 100
/// terms), at κ from 0.5 to 40 and every L to 60 where the bound is finite.
#[test]
fn the_tail_bounds_the_bessel_sum() {
    for kappa in [0.5, 3.0, 11.0, 40.0] {
        let mut j = vec![0.0; 100];
        let (sn, cs) = f64::sin_cos(kappa);
        crate::closed::sbessel(kappa, sn, cs, 100, &mut j);
        for l in 0..=60 {
            let sum: f64 = (l..100).map(|q| (2 * q + 1) as f64 * j[q].abs()).sum();
            let bound = tail(kappa, l);
            assert!(sum <= bound * (1.0 + 1e-12), "κ {kappa} L {l}: {sum} > {bound}");
        }
    }
}
