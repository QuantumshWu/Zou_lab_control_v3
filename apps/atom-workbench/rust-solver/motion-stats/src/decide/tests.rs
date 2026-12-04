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

/// The three verdicts at their edges; a reading below zero is within where its interval is and never beyond; a reading
/// that is no number is unclear.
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
}
