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
    let look = |x: f64| Look { quantity: Quantity::Loss, output: 0, read: Read { x, se: 0.0, nu: 10.0 }, target: 0.05, nodes: 0.0, asymptotic: true };
    let near = work_of(&[look(0.04)], 1.0, false);
    let far = work_of(&[look(0.01)], 1.0, false);
    assert!(near > far && far >= 1.0);
    assert!(work_of(&[look(0.06)], 1.0, false).is_infinite());
}

#[test]
fn the_velocity_and_push_references_read_the_walks_and_the_reference() {
    use crate::paths::{Path, PathSet, Paths, WalkWindow};
    let path = |weight: f64, v: f64, lost_at: Option<f64>| Path {
        walk: 0,
        group: 0,
        lost: lost_at.is_some(),
        weight,
        start: 0.0,
        nodes: Vec::new(),
        ground: Vec::new(),
        history: vec![(0.0, 0.0, [v, 0.0, 0.0]), (1.0, 0.0, [v, 0.0, 0.0])],
        lost_at,
    };
    let paths = Paths { set: PathSet { paths: vec![path(1.0, 2.0, None), path(3.0, 6.0, Some(0.5))] }, spacing: 1.0, length: 1.0, windows: vec![(0.0, 1.0)], run: 1.0 };
    let w = |path: usize, f: f64| WalkWindow { path, model: 0, force: [f, 0.0, 0.0], ..WalkWindow::default() };
    let accounts = Accounts { walks: vec![w(0, 1.0), w(1, 3.0)], paths: Some(paths), hbar_over_mass: 0.5, ..Accounts::default() };
    let v = errors::walked_velocity(&accounts, &[0.0, 1.0]);
    // At 0 both walks: (2 + 3·6)/4 = 5; at 1 the lost one is out: 2.
    assert!((v[0][0] - 5.0).abs() < 1e-12 && (v[1][0] - 2.0).abs() < 1e-12, "{v:?}");
    let a = errors::reference_push(&accounts);
    assert!((a[0] - 0.5 * (1.0 + 9.0) / 4.0).abs() < 1e-12);
}

#[test]
fn e_nodes_decides_only_where_taking_it_out_changes_the_verdict() {
    let e = vec![errors_at(1.0, 0.0, 0.0)];
    let look = |x: f64, nodes: f64, asymptotic: bool| Look { quantity: Quantity::Loss, output: 0, read: Read { x, se: 0.001, nu: 10.0 }, target: 0.05, nodes, asymptotic };
    let check = |l: Look| {
        let reads = [l.read];
        let v = judge(&e, &reads, &[0.05]);
        decided_by_nodes(&e, &[l], &reads, &[0.05], v)
    };
    assert!(check(look(0.06, 0.03, false)), "beyond with it, within without");
    assert!(!check(look(0.06, 0.03, true)), "asymptotic: booked as read");
    assert!(!check(look(0.02, 0.01, false)), "within either way");
}
