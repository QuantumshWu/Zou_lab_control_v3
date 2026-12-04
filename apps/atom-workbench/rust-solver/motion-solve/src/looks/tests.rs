use super::*;
use motion_core::units::{POPULATION_TARGET, TEMPERATURE_TARGET};

#[test]
fn scales_zero_without_photons_and_the_larger_floor_with() {
    let s = Scales::of(None, [1.0; 3], 1e-3);
    assert_eq!(s, Scales { t_sc: 0.0, v_sc: 0.0 });
    let (h, k2, w) = (1e-3, 64.0, [0.1, 0.2, 0.3]);
    let s = Scales::of(Some(k2), w, h);
    let recoil = SUB_DOPPLER_RECOILS * h * k2 / KT_PER_UK;
    let zero_point = (0.1 + 0.2 + 0.3) / 3.0 / (2.0 * KT_PER_UK);
    assert!((s.t_sc - recoil.max(zero_point)).abs() <= 1e-15 * s.t_sc);
    assert!((s.v_sc - (KT_PER_UK * s.t_sc * h).sqrt()).abs() <= 1e-15 * s.v_sc);
}

#[test]
fn targets() {
    assert_eq!(temperature_target(30.0, 0.0), TEMPERATURE_TARGET * 30.0);
    assert!((temperature_target(30.0, 4.0) - 5.0).abs() < 1e-12);
    assert_eq!(relative_target(-2.0, 0.1), 0.2);
    assert_eq!(relative_target(0.0, 0.1), 0.1);
}

#[test]
fn two_sided_tail_at_two_sigma() {
    assert!((two_sided_tail() - 0.045_500_263_896_358_42).abs() < 1e-14);
}

#[test]
fn the_model_error_is_linear_between_times_and_none_where_unread() {
    let e = ModelAccount { times: vec![(1.0, vec![(Quantity::Loss, 0.01)]), (3.0, vec![(Quantity::Loss, 0.03)])] };
    assert!((e.error(2.0, Quantity::Loss).unwrap() - 0.02).abs() < 1e-15);
    assert_eq!(e.error(5.0, Quantity::Loss), Some(0.03));
    assert_eq!(e.error(2.0, Quantity::Temperature), None, "not measured, not zero");
    assert_eq!(ModelAccount::default().error(2.0, Quantity::Loss), None);
}

#[test]
fn quantities_list_rows_loss_and_motion_with_their_targets() {
    let e = |value| Estimate { value, se: Some(0.01), groups: 4 };
    let o = Outputs {
        t: 1.0,
        loss: e(0.1),
        rows: vec![e(0.5), e(0.4)],
        temperature: [Some(e(10.0)), Some(e(10.0)), Some(e(10.0))],
        temperature_total: Some(e(10.0)),
        velocity: [Some(e(0.2)), None, None],
        push: [None, Some(e(-3.0)), None],
        occupation: [None; 3],
        path: [None; 3],
        uncounted: 0.0,
    };
    let scales = Scales { t_sc: 0.0, v_sc: 0.05 };
    let q = quantities(&o, [1.0, 2.0, 3.0], &scales);
    assert_eq!(q.len(), 2 + 1 + 1 + 1 + 1);
    assert!(q.iter().filter(|x| matches!(x.0, Quantity::Row(_) | Quantity::Loss)).all(|x| x.2 == POPULATION_TARGET));
    let push = q.iter().find(|x| x.0 == Quantity::Push(1)).unwrap();
    assert_eq!(push.2, (TEMPERATURE_TARGET * 3.0_f64).max(0.05 / 2.0));
    let velocity = q.iter().find(|x| x.0 == Quantity::Velocity(0)).unwrap();
    assert_eq!(velocity.2, 0.05);
    let a = analysis_quantities(&o, &scales);
    assert_eq!(a.len(), 4);
    assert_eq!(a[3].0, Quantity::Temperature);
}

#[test]
fn strict_bounds_on_probabilities() {
    let s = Strict { uncounted: 0.01, dropped: 0.002, deviation: (0.5, 0.0), rate: (0.0, 0.0), lifted: 0.0, kinetic: 1.0, fast: 0.3 };
    assert!((s.bound(Quantity::Temperature, 10.0, 0.0, [0.0; 3], [0.0; 3]) - (Estimate::moved(0.01 + 0.002 / 0.998, 1.0, 0.0) + 3.0)).abs() < 1e-12);
    assert!((s.bound(Quantity::Loss, 0.1, 0.004, [0.0; 3], [0.0; 3]) - 0.014).abs() < 1e-15);
}

#[test]
fn evidence_reads_the_estimates_se() {
    let r = evidence(3.0, 4.0, &Estimate { value: 1.0, se: Some(0.5), groups: 11 });
    assert_eq!((r.x, r.se, r.nu), (5.0, 0.5, 10.0));
    let none = evidence(3.0, 4.0, &Estimate { value: 1.0, se: None, groups: 1 });
    assert_eq!((none.se, none.nu), (f64::INFINITY, f64::INFINITY));
}

/// A look's need is n·S₁²/room at one look's interval (AUDIT2_FINAL D9; the old engine's `Look::need`), the same
/// however many looks the ledger holds; none without room, unbounded while unread.
#[test]
fn need_of_takes_one_looks_interval() {
    let e = Estimate { value: 0.4, se: Some(0.01), groups: 11 };
    let s1 = e.interval(two_sided_tail(), 1).unwrap();
    let need = need_of(88, &e, 0.0025 - 0.0009).unwrap();
    assert_eq!(need, 88.0 * s1 * s1 / (0.0025 - 0.0009));
    assert!(s1 < e.interval(two_sided_tail(), 4000).unwrap());
    assert_eq!(need_of(88, &e, 0.0), None);
    assert_eq!(need_of(88, &Estimate { se: None, ..e }, 1.0), Some(f64::INFINITY));
}

/// The account's S is the look's own interval, at one look (the old engine's `shown_statistics`, `interval`), whatever
/// the family's size: the family's Šidák tail is the evidence's alone (`motion_stats::Ledger::stop`).
#[test]
fn the_accounts_s_is_the_looks_own_interval() {
    let e = Estimate { value: 0.4, se: Some(0.01), groups: 22 };
    assert_eq!(own_interval(&e), student_t_quantile(21.0, 0.5 * two_sided_tail()) * 0.01);
    assert!(own_interval(&e) < e.interval(two_sided_tail(), 4731).unwrap());
    assert_eq!(own_interval(&Estimate { se: None, ..e }), f64::INFINITY);
}
