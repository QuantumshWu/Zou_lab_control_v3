use super::*;

/// e = d/(1 − r^q): at r = ½, q = 2 the coarse level's error is 4/3 of the difference; an exact power law
/// e(h) = C·h² gives back C·h² from e(h) − e(h/2).
#[test]
fn richardson_recovers_a_power_law() {
    let e = |h: f64| 3.0 * h * h;
    let h = 0.7;
    assert!((richardson(e(h) - e(0.5 * h), 0.5, 2.0) - e(h)).abs() <= 4.0 * f64::EPSILON * e(h));
    assert!((richardson(1.0, 0.5, 2.0) - 4.0 / 3.0).abs() <= f64::EPSILON);
}

/// Three levels of an exact second-order error are asymptotic (ratio 4); a ratio in [0, 8] is, a change of sign or a
/// ratio beyond 2^{q+1} is not; no difference at all is, a coarser difference over none is not; NaN is not.
#[test]
fn order_check_reads_the_ratio_of_differences() {
    let e = |h: f64| 1.0 + 0.3 * h * h;
    assert_eq!(order_check(e(0.1), e(0.2), e(0.4)), Order::Asymptotic);
    assert_eq!(order_check(0.0, 1.0, 9.0), Order::Asymptotic);
    assert_eq!(order_check(0.0, 1.0, 9.0 + 1e-9), Order::NotAsymptotic);
    assert_eq!(order_check(0.0, 1.0, 1.5), Order::Asymptotic);
    assert_eq!(order_check(0.0, 1.0, 0.5), Order::NotAsymptotic);
    assert_eq!(order_check(0.0, 1.0, 1.0 - 1.0), Order::NotAsymptotic);
    assert_eq!(order_check(1.0, 1.0, 1.0), Order::Asymptotic);
    assert_eq!(order_check(1.0, 1.0, 2.0), Order::NotAsymptotic);
    assert_eq!(order_check(0.0, f64::NAN, 1.0), Order::NotAsymptotic);
}

/// The three verdicts at their edges; a reading below zero is within where its interval is and never beyond; the
/// ends; a reading that is no number is unclear.
#[test]
fn a_read_has_three_verdicts() {
    let read = |x: f64, se: f64| Read { x, se, nu: 10.0 };
    assert_eq!(read(0.5, 0.25).judge(1.0, 2.0), Verdict::Within);
    assert_eq!(read(0.5, 0.26).judge(1.0, 2.0), Verdict::Unclear);
    assert_eq!(read(1.5, 0.24).judge(1.0, 2.0), Verdict::Beyond);
    assert_eq!(read(1.5, 0.25).judge(1.0, 2.0), Verdict::Unclear);
    assert_eq!(read(-0.5, 0.5).judge(1.0, 2.0), Verdict::Within);
    assert_eq!(read(-0.5, 0.51).judge(1.0, 2.0), Verdict::Unclear);
    assert_eq!(read(-5.0, 0.1).judge(1.0, 2.0), Verdict::Within);
    assert_eq!(read(f64::NAN, 0.1).judge(1.0, 2.0), Verdict::Unclear);
    assert_eq!(read(0.5, 0.25).most(2.0), 1.0);
    assert_eq!(read(0.5, 0.25).least(2.0), 0.0);
    assert_eq!(read(1.5, 0.25).least(2.0), 1.0);
}

/// A family: beyond if any reading is beyond at the Šidák tail; within only when every reading is within at its own
/// tail; else unclear. ν = 7 at the family tail 0.05: the one-look two-sided quantile is 2.3646.
#[test]
fn a_family_refines_on_any_and_keeps_on_all() {
    let t = 2.364_624_251_6;
    let read = |x: f64| Read { x, se: 1.0, nu: 7.0 };
    assert_eq!(Read::family(&[read(0.0), read(-1.0)], &[t + 1e-9, t + 1e-9], 0.05), Verdict::Within);
    assert_eq!(Read::family(&[read(0.0), read(1e-6)], &[t + 1e-9, t + 1e-9], 0.05), Verdict::Unclear);
    assert_eq!(Read::family(&[read(0.0), read(20.0)], &[t + 1e-9, 1.0], 0.05), Verdict::Beyond);
    // Beyond at one look but not among two (the Šidák quantile is larger): unclear.
    let t2 = student_t_quantile(7.0, 0.5 * sidak(0.05, 2));
    assert!(t2 > t);
    assert_eq!(Read::family(&[read(0.0), read(1.0 + 0.5 * (t + t2))], &[t + 1e-9, 1.0], 0.05), Verdict::Unclear);
}
