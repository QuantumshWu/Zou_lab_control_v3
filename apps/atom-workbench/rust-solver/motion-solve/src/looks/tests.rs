use super::*;
use motion_core::units::{POPULATION_TARGET, TEMPERATURE_TARGET};

/// T_sc: the larger of the atom's recoil floor and the trap's zero point -- the atom's and the trap's number, read off
/// no batch; where the recoil part is the smaller (here none at k = 0), the zero point, so no target is ever zero. Rb87
/// on D2: 30 recoil temperatures, 10.86 µK.
#[test]
fn scales_are_the_larger_of_the_atoms_recoil_floor_and_the_zero_point() {
    use motion_core::units::{hbar_over_mass, sub_doppler, KT_PER_UK, SUB_DOPPLER_RECOILS};
    let s = Scales::of(0.0, [1.0; 3], 1e-3);
    assert!((s.t_sc - 1.0 / (2.0 * KT_PER_UK)).abs() <= 1e-15 * s.t_sc && s.t_sc > 0.0);
    let (h, k, w) = (1e-3, 8.0, [0.1, 0.2, 0.3]);
    let s = Scales::of(k, w, h);
    let recoil = SUB_DOPPLER_RECOILS * h * k * k / KT_PER_UK;
    let zero_point = (0.1 + 0.2 + 0.3) / 3.0 / (2.0 * KT_PER_UK);
    assert!(recoil > zero_point);
    assert!((s.t_sc - recoil).abs() <= 1e-15 * s.t_sc);
    let rb87 = sub_doppler(std::f64::consts::TAU / 0.780241, hbar_over_mass(1.443160648e-25));
    assert!((rb87 - 10.86).abs() < 0.01, "{rb87}");
}

#[test]
fn targets() {
    assert_eq!(temperature_target(30.0, 0.0), TEMPERATURE_TARGET * 30.0);
    assert!((temperature_target(30.0, 4.0) - 5.0).abs() < 1e-12);
}

#[test]
fn two_sided_tail_at_two_sigma() {
    assert!((two_sided_tail() - 0.045_500_263_896_358_42).abs() < 1e-14);
}

/// A group's model error is formed for the sum: the rows' readings added with their signs, each line's size taken
/// after, the rest of each row's A added whole -- below the rows' A added where their readings cancel.
#[test]
fn a_groups_model_error_is_its_sums_own() {
    let parts = vec![vec![(0.03, -0.01, 0.002), (-0.025, 0.004, 0.001), (0.01, 0.0, 0.0)]];
    let e = ModelAccount { times: vec![(2.0, Vec::new())], parts, ..ModelAccount::default() };
    let a = e.group(2.0, &[0, 1]).expect("read");
    assert!((a - (0.005 + 0.006 + 0.003)).abs() < 1e-15, "{a}");
    assert!(a < (0.03 + 0.01 + 0.002) + (0.025 + 0.004 + 0.001));
    assert_eq!(e.group(2.0, &[2]), Some(0.01), "one row alone: its own A");
    assert_eq!(e.group(1.0, &[0]), None, "an output not read");
    assert_eq!(e.group(2.0, &[0, 3]), None, "a row not read");
}

#[test]
fn the_model_error_is_read_at_its_output_alone_and_none_where_unread() {
    let e = ModelAccount { times: vec![(1.0, vec![(Quantity::Loss, 0.01, 0.04)]), (3.0, vec![(Quantity::Loss, 0.03, 0.06)])], flags: Vec::new(), lines: None, parts: Vec::new() };
    assert_eq!(e.error(1.0, Quantity::Loss), Some(0.01));
    assert_eq!(e.reported(3.0, Quantity::Loss), Some(0.06), "the read A, uncapped");
    assert_eq!(e.error(2.0, Quantity::Loss), None, "an output not read borrows no neighbour's value");
    assert_eq!(e.error(5.0, Quantity::Loss), None);
    assert_eq!(e.error(1.0, Quantity::Temperature), None, "not measured, not zero");
    assert_eq!(ModelAccount::default().error(2.0, Quantity::Loss), None);
}

/// The rows and the loss at the population target; the total T over the held share 1 − L (FINAL §2.6, §2.9); nothing
/// else (per-axis T is shown, not judged).
#[test]
fn quantities_list_rows_and_temperature_with_their_targets_the_loss_reported() {
    let e = |value| Estimate { value, se: Some(0.01), groups: 4 };
    let o = Outputs {
        t: 1.0,
        loss: e(0.1),
        rows: vec![e(0.5), e(0.4)],
        temperature: [Some(e(10.0)), Some(e(10.0)), Some(e(10.0))],
        temperature_total: Some(e(10.0)),
        occupation: [None; 3],
        path: [None; 3],
        uncounted: 0.0,
    };
    let scales = Scales { t_sc: 0.0, ceiling: f64::INFINITY };
    let q = quantities(&o, &scales);
    assert_eq!(q.iter().map(|x| x.0).collect::<Vec<_>>(), [Quantity::Row(0), Quantity::Row(1), Quantity::Temperature]);
    assert!(q.iter().filter(|x| matches!(x.0, Quantity::Row(_))).all(|x| x.2 == POPULATION_TARGET));
    // The loss at every output, the groups' sums at the last: reported, under no target.
    assert_eq!(reported(false, 2), [Quantity::Loss]);
    assert_eq!(reported(true, 2), [Quantity::Loss, Quantity::Group(0), Quantity::Group(1)]);
    let t = q.iter().find(|x| x.0 == Quantity::Temperature).unwrap();
    assert_eq!(t.2, temperature_target(10.0, 0.0) / 0.9);
    // Nothing held: no target for the held atoms' quantities.
    let gone = Outputs { loss: e(1.0), ..o.clone() };
    assert_eq!(target(&gone, Quantity::Temperature, &scales), None);
    assert_eq!(target(&gone, Quantity::Loss, &scales), Some(POPULATION_TARGET));
    // Fewer than two atoms held: the total T is there all the same, unread, no target.
    let few = Outputs { temperature_total: None, ..o.clone() };
    let t = quantities(&few, &scales).into_iter().find(|x| x.0 == Quantity::Temperature).unwrap();
    assert!(t.1.value.is_nan() && t.2.is_nan());
}

/// T's range (`settled`): the exact total T and its estimate both lie in [0, T_max], so T's whole error is at most
/// R = max(T̂, T_max − T̂); where R is within T's target (δT over the held share) the look is settled at R -- with
/// nearly every atom lost, not with most held; never without a ceiling, never another quantity, never without an
/// estimate.
#[test]
fn a_nearly_emptied_trap_settles_t_by_its_range() {
    let e = |value| Estimate { value, se: Some(0.01), groups: 4 };
    let at = |held: f64, t: f64| Outputs {
        t: 1.0,
        loss: e(1.0 - held),
        rows: vec![e(0.5)],
        temperature: [None; 3],
        temperature_total: Some(e(t)),
        occupation: [None; 3],
        path: [None; 3],
        uncounted: 0.0,
    };
    let scales = Scales { t_sc: 10.0, ceiling: 900.0 };
    // 1 % held at 100 µK: R = 800 µK against δT/h = √(10² + 10²)/0.01 ≈ 1414 µK.
    assert_eq!(settled(&at(0.01, 100.0), Quantity::Temperature, &scales), Some(800.0));
    // Most held: R = 800 µK against δT/h ≈ 16 µK.
    assert_eq!(settled(&at(0.9, 100.0), Quantity::Temperature, &scales), None);
    // T̂ above half the ceiling: R = T̂.
    assert_eq!(settled(&at(0.01, 600.0), Quantity::Temperature, &scales), Some(600.0));
    assert_eq!(settled(&at(0.01, 100.0), Quantity::Temperature, &Scales { ceiling: f64::INFINITY, ..scales }), None);
    assert_eq!(settled(&at(0.01, 100.0), Quantity::Row(0), &scales), None);
    assert_eq!(settled(&Outputs { temperature_total: None, ..at(0.01, 100.0) }, Quantity::Temperature, &scales), None);
}

/// The ceiling (`motion_core::units::held_ceiling`): the total T of atoms each with kinetic energy K_max at most,
/// (2/3)·K_max/k_B.
#[test]
fn the_ceiling_is_two_thirds_of_the_depth() {
    use motion_core::units::{held_ceiling, KT_PER_UK};
    assert!((held_ceiling(1.5 * KT_PER_UK) - 1.0).abs() < 1e-15);
    assert_eq!(held_ceiling(f64::INFINITY), f64::INFINITY);
}

#[test]
fn strict_bounds_on_probabilities() {
    let s = Strict { uncounted: 0.01, dropped: 0.002, deviation: 0.5, rate: 0.3, lifted: 0.0, kinetic: 1.0 };
    assert!((s.bound(Quantity::Temperature, 10.0, 0.0, [0.0; 3]) - (Estimate::moved(0.01 + 0.002 / 0.998, 1.0, 0.0) + 3.0)).abs() < 1e-12);
    assert!((s.bound(Quantity::Loss, 0.1, 0.004, [0.0; 3]) - 0.014).abs() < 1e-15);
    // The rows P = E[held·ρ]: the uncounted share u whole, as the loss.
    assert!((s.bound(Quantity::Row(0), 0.3, 0.004, [0.0; 3]) - (0.01 + 0.002 + 0.002)).abs() < 1e-15);
    // No atom held: the rows (0, a number) are read against the population target, as the loss; T has no estimate.
    let zero = Estimate { value: 0.0, se: Some(0.0), groups: 3 };
    let none = Outputs { t: 1.0, loss: Estimate { value: 1.0, se: Some(0.0), groups: 3 }, rows: vec![zero; 2], temperature: [None; 3], temperature_total: None, occupation: [None; 3], path: [None; 3], uncounted: 0.0 };
    let q = quantities(&none, &Scales { t_sc: 1.0, ceiling: f64::INFINITY });
    assert!(q.iter().filter(|x| matches!(x.0, Quantity::Row(_))).all(|x| x.1.value == 0.0 && x.2 == POPULATION_TARGET));
    assert!(q.iter().filter(|x| x.0 == Quantity::Temperature).all(|x| x.2.is_nan()));
}

#[test]
fn a_looks_reading_is_the_estimates_se() {
    let r = read_of(3.0, 4.0, &Estimate { value: 1.0, se: Some(0.5), groups: 11 });
    assert_eq!((r.x, r.se, r.nu), (5.0, 0.5, 10.0));
    let none = read_of(3.0, 4.0, &Estimate { value: 1.0, se: None, groups: 1 });
    assert_eq!((none.se, none.nu), (f64::INFINITY, f64::INFINITY));
}

/// A look's need is n·S₁²/room at one look's interval (AUDIT2_FINAL D9; the old engine's `Look::need`), the same
/// however many looks the ledger holds; none without room, unbounded while unread.
#[test]
fn the_need_takes_one_looks_interval() {
    let e = Estimate { value: 0.4, se: Some(0.01), groups: 11 };
    let s1 = e.interval(two_sided_tail(), 1).unwrap();
    let need = need_on(88, own_interval(&e), 0.0025 - 0.0009).unwrap();
    assert_eq!(need, 88.0 * s1 * s1 / (0.0025 - 0.0009));
    assert!(s1 < e.interval(two_sided_tail(), 4000).unwrap());
    assert_eq!(need_on(88, own_interval(&e), 0.0), None);
    assert_eq!(need_on(88, own_interval(&Estimate { se: None, ..e }), 1.0), Some(f64::INFINITY));
}

/// The account's S is the look's own interval, at one look (the old engine's `shown_statistics`, `interval`), whatever
/// the family's size: the stop takes each look's own account (`motion_stats::Ledger::stop`, FINAL §2.8).
#[test]
fn the_accounts_s_is_the_looks_own_interval() {
    let e = Estimate { value: 0.4, se: Some(0.01), groups: 22 };
    assert_eq!(own_interval(&e), student_t_quantile(21.0, 0.5 * two_sided_tail()) * 0.01);
    assert!(own_interval(&e) < e.interval(two_sided_tail(), 4731).unwrap());
    assert_eq!(own_interval(&Estimate { se: None, ..e }), f64::INFINITY);
}

/// The loss's interval is no narrower than Wilson's on its events (FINAL §5 item 7): with no event the jackknife reads
/// none, Wilson z²/(N + z²); with many events the jackknife's own rules where it is wider; other quantities their own.
#[test]
fn the_loss_interval_counts_its_events() {
    let none = Estimate { value: 0.0, se: Some(0.0), groups: 11 };
    let s = interval(Quantity::Loss, &none, 88);
    assert!((s - 4.0 / 92.0).abs() < 1e-15, "{s}");
    assert_eq!(interval(Quantity::Row(0), &none, 88), 0.0);
    let many = Estimate { value: 0.5, se: Some(0.2), groups: 11 };
    assert_eq!(interval(Quantity::Loss, &many, 88), own_interval(&many));
    assert_eq!(need_on(88, 0.1, 0.0), None);
    assert!((need_on(88, 0.1, 0.01).unwrap() - 88.0).abs() < 1e-12);
}
