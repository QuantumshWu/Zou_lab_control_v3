use super::*;

/// The derived values are their formulas: s = √(1/5) to round-off; k_B/ħ = 0.1309203 rad/µs per µK; ħ/m of Rb87
/// (1.4432e-25 kg) 7.3072e-4 µm²/µs; γ_k against k·u.
#[test]
fn units_derived_values() {
    assert!((STEP_SHARE - 0.2_f64.sqrt()).abs() <= f64::EPSILON * STEP_SHARE, "{STEP_SHARE}");
    assert!((KT_PER_UK - 0.130_920_3).abs() <= 1e-7, "{KT_PER_UK}");
    assert!((hbar_over_mass(1.4432e-25) - 7.307_2e-4).abs() <= 1e-8);
    assert!(rounding(0) == 0.0 && (rounding(10) / (10.0 * UNIT_ROUNDOFF) - 1.0).abs() <= 1e-14);
}
