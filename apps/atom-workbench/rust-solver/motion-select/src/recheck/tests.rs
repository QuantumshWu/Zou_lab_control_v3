use super::*;
use motion_stats::Quantity;

#[test]
fn the_recheck_is_wanted_exactly_where_e_path_decides() {
    let accounts = vec![ModelErrors { t: 1.0, entries: vec![(Quantity::Loss, 0.03, 0.03)] }];
    let look = Look { quantity: Quantity::Loss, output: 0, read: Read { x: 0.03, se: 0.001, nu: 10.0 }, target: 0.05 };
    // Complete without e_path (0.03), beyond with it (0.06): wanted.
    assert!(wanted(&accounts, &[look], &[0.03]));
    // Complete either way: not wanted.
    assert!(!wanted(&accounts, &[look], &[0.001]));
    // Beyond without e_path already: not wanted (the selection judged it so).
    let bad = Look { read: Read { x: 0.08, ..look.read }, ..look };
    assert!(!wanted(&accounts, &[bad], &[0.0]));
}

#[test]
fn a_choice_without_context_is_not_rechecked() {
    let choice = Choice { p: motion_model::Retained { states: vec![] }, accounts: Vec::new(), record: Vec::new(), context: None };
    let (r, _) = recheck(&choice, &[]).unwrap();
    assert!(!r.done && r.before.is_empty() && r.after.is_empty());
}
