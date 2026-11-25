use super::*;
use crate::testkit::{outcome, trajectory};
use motion_atom::testing;

#[test]
fn all_failed_before_the_first_output_is_refused_with_the_reasons() {
    let trap = motion_atom::Trap { centre: [0.0; 3], hessian: [[0.0; 3]; 3], frequencies: [1.0; 3] };
    let s = Schedule::new(&[0.0, 1.0], &trap, 1e-3);
    let failed = |reason: &str| (trajectory(0, s.end), outcome(Fate::Failed { t: 0.5, reason: reason.into() }, vec![], 0.0, 0, 0.0));
    let e = refuse_if_all_failed(&[failed("a"), failed("b"), failed("a")], &s).unwrap_err();
    assert!(e.contains("a；b"));
    let held = (trajectory(8, s.end), outcome(Fate::Held, vec![], 0.0, 0, 0.0));
    assert!(refuse_if_all_failed(&[failed("a"), held.clone()], &s).is_ok());
    assert_eq!(failures(&[held.clone()]), None);
    assert!(failures(&[failed("a"), held]).unwrap().starts_with("1 条"));
}

#[test]
#[ignore = "waits for motion_atom::testing::scene"]
fn the_cache_key_drops_the_times() {
    let a = testing::scene("two-level-rest");
    let mut b = a.clone();
    b.times_us = vec![0.0, 7.0];
    assert_eq!(key(&a), key(&b));
}

#[test]
#[ignore = "waits for motion_atom, motion_model, motion_step and motion_select"]
fn the_same_request_solves_bit_for_bit_the_same() {
    let r = testing::scene("two-level-rest");
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let x = solve(&r, &mut |m| a.push(format!("{m:?}"))).unwrap();
    let y = solve(&r, &mut |m| b.push(format!("{m:?}"))).unwrap();
    assert_eq!(x.populations, y.populations);
    assert_eq!(x.temperature_uk, y.temperature_uk);
    assert!(a.iter().any(|m| m.contains("Product")));
}
