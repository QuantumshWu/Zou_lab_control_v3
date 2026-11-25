use super::purchase::target_of;
use super::*;

// ---------------------------------------------------------------------------------------------------------------------
// The bounds' formulas.

/// The tail ‖R‖·s₂′·ρⁿ/(1 − ρ), infinite at ρ ≥ 1 or an infinite norm.
#[test]
fn tables_tail_formula() {
    assert_eq!(tail(2.0, 0.5, 0.5, 3), 2.0 * 0.5 * 0.125 / 0.5);
    assert_eq!(tail(2.0, 0.5, 1.0, 3), f64::INFINITY);
    assert_eq!(tail(f64::INFINITY, 0.5, 0.1, 3), f64::INFINITY);
    assert_eq!(tail(1.0, 0.0, 0.1, 0), 0.0);
}

/// ε_p = x/(1 − x), infinite at x ≥ 1.
#[test]
fn tables_epsilon_formula() {
    assert_eq!(epsilon(0.25), 0.25 / 0.75);
    assert_eq!(epsilon(0.0), 0.0);
    assert_eq!(epsilon(1.0), f64::INFINITY);
}

/// s₂′ = numerator/largest; zero without elements; infinite where the elements vanish and the bound does not; a
/// class's base is its tail before any term; the larger of two reads a NaN as infinite.
#[test]
fn tables_s2_base_most() {
    let c = |n: f64, l: f64| ClassScale { class: ElementClass::Jump, numerator: n, largest: l };
    assert_eq!(s2(&c(3.0, 1.5)), 2.0);
    assert_eq!(s2(&c(0.0, 0.0)), 0.0);
    assert_eq!(s2(&c(1.0, 0.0)), f64::INFINITY);
    assert_eq!(base(&c(3.0, 1.5), 2.0, 0.5), 2.0 * 2.0 / 0.5);
    assert_eq!(most(1.0, f64::NAN), f64::INFINITY);
    assert_eq!(most(1.0, 2.0), 2.0);
    assert!(ElementClass::Lift.is_rate() && !ElementClass::JumpGradient.is_rate());
}

/// W = w·max_l (E_l² − A_l²)^{−(1 + 1/2p)}: grows with work and deviation, infinite at a deviation reaching its
/// target.
#[test]
fn tables_weight_rule() {
    let power = -(1.0 + 1.0 / (2.0 * ORDER as f64));
    let w = weight(10.0, 0.01, 0.0);
    let want = 10.0 * (POPULATION_TARGET.powi(2) - 1e-4).powf(power).max((TEMPERATURE_TARGET.powi(2)).powf(power));
    assert!((w - want).abs() <= 1e-12 * want);
    assert!(weight(20.0, 0.01, 0.0) > w && weight(10.0, 0.02, 0.0) > w);
    assert_eq!(weight(1.0, POPULATION_TARGET, 0.0), f64::INFINITY);
    assert_eq!(weight(1.0, 0.0, TEMPERATURE_TARGET), f64::INFINITY);
}

/// The pieces' target (the prototype's `target_of`): the values' the least of share_r/q and share_f/a, the slopes'
/// what the values leave of share_f over b.
#[test]
fn tables_target_of_ratios() {
    assert_eq!(target_of([1e-4, 1e-2], [2.0, 0.0, 1.0]), [5e-5, 1e-2]);
    let [v, s] = target_of([1e-4, 1e-2], [2.0, 1000.0, 4.0]);
    assert_eq!(v, 1e-5);
    assert!((s - (1e-2 - 1000.0 * 1e-5) / 4.0).abs() <= 1e-18);
}

