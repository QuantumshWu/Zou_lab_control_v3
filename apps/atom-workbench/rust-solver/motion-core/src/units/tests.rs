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

/// The kernel share solves its least-work condition a·(A_m + a) = e_k·S²/2 with S²·(1 + 1/(2p)) = 1 − (A_m + a)²
/// to round-off at A_m = 0 and at the cap 1/√2; the tolerance is the rows' share at the cap, 4.1e-4.
#[test]
fn kernel_share_is_the_least_work_split() {
    let p = ORDER as f64;
    for model in [0.0, std::f64::consts::FRAC_1_SQRT_2] {
        let a = kernel_share(model);
        let x = model + a;
        let s2 = (1.0 - x * x) / (1.0 + 1.0 / (2.0 * p));
        assert!((a * x - KERNEL_ELASTICITY * s2 / 2.0).abs() <= 1e-15, "{model}: {a}");
    }
    assert!(KERNEL_TOLERANCE == POPULATION_TARGET * kernel_share(std::f64::consts::FRAC_1_SQRT_2));
    assert!((KERNEL_TOLERANCE - 4.1e-4).abs() < 0.05e-4, "{KERNEL_TOLERANCE}");
}
