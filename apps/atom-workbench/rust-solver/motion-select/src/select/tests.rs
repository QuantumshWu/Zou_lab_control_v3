use super::*;

fn errors_at(t: f64, a: f64, e: f64) -> ModelErrors {
    ModelErrors { t, entries: vec![(Quantity::Loss, a, e), (Quantity::Temperature, 2.0 * a, 0.0)] }
}

#[test]
fn choice_interpolates_between_its_outputs() {
    let choice = Choice { p: Retained { states: vec![0] }, accounts: vec![errors_at(0.0, 0.0, 0.0), errors_at(10.0, 1.0, 0.5)], record: Vec::new(), context: None };
    let at = choice.at(2.5);
    assert_eq!(at.entries[0], (Quantity::Loss, 0.25, 0.125));
    assert_eq!(at.entries[1].1, 0.5);
    assert_eq!(choice.at(50.0).entries[0].1, 1.0);
    assert_eq!(choice.at(-1.0).entries[0].1, 0.0);
}

#[test]
fn judge_reads_the_family_by_its_evidence() {
    let e = vec![errors_at(1.0, 0.0, 0.0)];
    let read = |x: f64, se: f64| Read { x, se, nu: 10.0 };
    assert_eq!(judge(&e, &[read(0.001, 0.001), read(0.002, 0.001)], &[0.05, 0.05]), Judgement::Complete);
    assert_eq!(judge(&e, &[read(0.2, 0.001), read(0.002, 0.001)], &[0.05, 0.05]), Judgement::Incomplete);
    assert_eq!(judge(&e, &[read(0.04, 0.01), read(0.002, 0.001)], &[0.05, 0.05]), Judgement::Undecided);
}

#[test]
fn paths_double_only_where_deciding_pays() {
    // room = 0.05 − 0.01 − 0.01 = 0.03; n_pass = 4·(2·0.03/0.03)² = 16 ≥ 2n: 8 paths.
    let cheap = |_: f64| 1.0;
    assert_eq!(paths_needed(4, 0.01, 0.01, 0.03, 2.0, 0.05, &cheap, 10.0), Some(8));
    // n_pass = 4·(2·0.02/0.03)² ≈ 7.1 < 8: 8 rounded up from 7.1.
    assert_eq!(paths_needed(4, 0.01, 0.01, 0.02, 2.0, 0.05, &cheap, 10.0), Some(8));
    // n_pass = 4·(2·0.012/0.03)² = 2.56: at least n + 1.
    assert_eq!(paths_needed(4, 0.01, 0.01, 0.012, 2.0, 0.05, &cheap, 10.0), Some(5));
    // Failing outright, or not paying.
    assert_eq!(paths_needed(4, 0.045, 0.01, 0.01, 2.0, 0.05, &cheap, 10.0), None);
    assert_eq!(paths_needed(4, 0.01, 0.01, 0.03, 2.0, 0.05, &|_| 20.0, 10.0), None);
}

#[test]
fn the_work_of_a_candidate_grows_as_its_room_shrinks() {
    let look = |x: f64| Look { quantity: Quantity::Loss, output: 0, read: Read { x, se: 0.0, nu: 10.0 }, target: 0.05 };
    let near = work_of(&[look(0.04)], 1.0, false);
    let far = work_of(&[look(0.01)], 1.0, false);
    assert!(near > far && far >= 1.0);
    assert!(work_of(&[look(0.06)], 1.0, false).is_infinite());
}
