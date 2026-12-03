use super::*;

#[test]
fn the_rule_grows_with_the_phase_and_holds_the_polynomial() {
    // No oscillation: a polynomial of degree d needs ⌈(d + 1)/2⌉ points.
    assert_eq!(fewest(0.0, 1.0, 1, 4), 3);
    let few = fewest(10.0, 1.0, 1, 0);
    let many = fewest(1000.0, 1.0, 1, 0);
    assert!(few < many && many >= 250, "{few} {many}");
    // The tail bound is below the round-off where the rule stops.
    let kappa = 0.5 * 1000.0;
    assert!(tail(kappa, 2 * many) <= UNIT_ROUNDOFF);
}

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
