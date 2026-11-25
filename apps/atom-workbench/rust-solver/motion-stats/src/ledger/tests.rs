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

/// The stop: within when every look's account with S at its least is within; beyond when one is not -- a look whose
/// interval alone exceeds the target but whose SE's lower end does not is no evidence. The flagged outputs ascend,
/// each once; the totals are the a-priori parts where they take the most of their targets.
#[test]
#[ignore = "waits for motion-core::gamma_upper"]
fn the_stop_and_the_flags_go_by_the_evidence() {
    // S = 2.1·se, its least about 1.4·se at 16 groups among few looks: S beyond the target, its least not.
    let unclear = look(1, Quantity::Loss, 0.0, 0.06, 0.05, 0.06 / 2.13);
    let ledger = Ledger::new(vec![look(1, Quantity::Row(0), 0.01, 0.01, 0.05, 0.005), unclear]);
    assert_eq!(ledger.stop(), Verdict::Within);
    assert!(ledger.beyond().is_empty() && ledger.flagged.is_none());
    let ledger = Ledger::new(vec![
        look(3, Quantity::Temperature, 2.0, 0.1, 1.0, 0.05),
        look(1, Quantity::Loss, 0.06, 0.0, 0.05, 0.0),
        look(3, Quantity::Row(2), 0.07, 0.0, 0.05, 0.0),
        look(2, Quantity::Row(2), 0.01, 0.0, 0.05, 0.0),
    ]);
    assert_eq!(ledger.stop(), Verdict::Beyond);
    assert_eq!(ledger.beyond(), vec![1, 3]);
    assert!(ledger.flagged.as_ref().unwrap().contains("2.00"));
    assert_eq!(ledger.totals.population, Total { error: 0.07, target: 0.05 });
    assert_eq!(ledger.totals.temperature, Total { error: 2.0, target: 1.0 });
    assert_eq!(ledger.looks().len(), 4);
}
