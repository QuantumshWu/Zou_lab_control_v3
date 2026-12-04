use super::*;

fn look(output: usize, quantity: Quantity, model: f64, statistics: f64, target: f64, se: f64) -> Look {
    Look { output, quantity, account: Account { model, step: 0.0, statistics, target }, read: Read { x: 0.0, se, nu: 15.0 } }
}

/// E = √(A² + c² + S²).
#[test]
fn an_account_totals_in_quadrature() {
    let a = Account { model: 3.0, step: 4.0, statistics: 12.0, target: 1.0 };
    assert_eq!(a.total(), 13.0);
}

/// The stop (FINAL §2.8): within when every look's whole account √(A² + c² + S²) is within its target, beyond when one
/// is not -- a look whose interval alone exceeds the target is beyond, whatever its SE's lower end. The flags (`flag`):
/// beyond outputs ascend, each once, with the worst look's parts; an unread look (S no number) is a hint, not beyond.
/// The totals are the a-priori parts where they take the most of their targets.
#[test]
fn the_stop_and_the_flags_go_by_the_whole_account() {
    let name = |_: Quantity| "量";
    let mut within = Ledger::new(vec![look(1, Quantity::Row(0), 0.01, 0.01, 0.05, 0.005), look(1, Quantity::Loss, 0.03, 0.039, 0.05, 0.02)]);
    within.flag(&name);
    assert_eq!(within.stop(), Verdict::Within);
    assert!(within.beyond().is_empty() && within.flagged.is_none() && within.hints.is_empty());
    let mut interval = Ledger::new(vec![look(1, Quantity::Row(0), 0.01, 0.01, 0.05, 0.005), look(2, Quantity::Loss, 0.0, 0.06, 0.05, 0.06 / 2.13)]);
    interval.flag(&name);
    assert_eq!(interval.stop(), Verdict::Beyond);
    assert_eq!(interval.beyond(), vec![2]);
    assert!(interval.flagged.as_ref().unwrap().contains("统计 1.20 倍"));
    let mut unread = Ledger::new(vec![look(1, Quantity::Temperature, 0.0, f64::INFINITY, 1.0, f64::INFINITY), look(2, Quantity::Loss, 0.0, 0.01, 0.05, 0.005)]);
    unread.flag(&name);
    assert_eq!((unread.stop(), unread.beyond(), unread.unread()), (Verdict::Beyond, vec![], vec![1]));
    assert!(unread.flagged.is_none());
    assert!(unread.hints[0].starts_with("输出 1：") && unread.hints[0].contains("统计一项读不出"), "{:?}", unread.hints);
    let nan_step = Look { output: 4, quantity: Quantity::Loss, account: Account { model: 0.0, step: f64::NAN, statistics: 0.01, target: 0.05 }, read: Read { x: f64::NAN, se: 0.005, nu: 15.0 } };
    assert!(nan_step.unread() && !nan_step.beyond());
    let mut ledger = Ledger::new(vec![
        look(3, Quantity::Temperature, 2.0, 0.1, 1.0, 0.05),
        look(1, Quantity::Loss, 0.06, 0.0, 0.05, 0.0),
        look(3, Quantity::Row(2), 0.07, 0.0, 0.05, 0.0),
        look(2, Quantity::Row(2), 0.01, 0.0, 0.05, 0.0),
    ]);
    ledger.flag(&name);
    assert_eq!(ledger.stop(), Verdict::Beyond);
    assert_eq!(ledger.beyond(), vec![1, 3]);
    assert!(ledger.flagged.as_ref().unwrap().contains("2.00"));
    assert_eq!(ledger.totals.population, Total { error: 0.07, target: 0.05 });
    assert_eq!(ledger.totals.temperature, Total { error: 2.0, target: 1.0 });
    assert_eq!(ledger.looks().len(), 4);
}
