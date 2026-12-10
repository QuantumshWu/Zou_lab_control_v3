use super::*;

fn look(output: usize, quantity: Quantity, model: f64, statistics: f64, target: f64, se: f64) -> Look {
    Look { output, quantity, account: Account { model, step: 0.0, statistics, target, range: f64::INFINITY }, read: Read { x: 0.0, se, nu: 15.0 } }
}

/// E = √(A² + c² + S²).
#[test]
fn an_account_totals_in_quadrature() {
    let a = Account { model: 3.0, step: 4.0, statistics: 12.0, target: 1.0, range: f64::INFINITY };
    assert_eq!(a.total(), 13.0);
}

/// A look its range settles (`Account::range`): its whole error the smaller of its parts and R, R where a part is
/// unread -- within its target, neither beyond nor unread; with no range the parts alone, an unread part unread still.
/// Where R is the whole error the range alone gives it (`Look::range_only`), and the hint names those outputs alone.
#[test]
fn a_range_bounds_the_whole_account() {
    let settled = |step: f64| Account { model: 1.0, step, statistics: 2.0, target: 50.0, range: 40.0 };
    assert_eq!(settled(f64::NAN).total(), 40.0, "a part unread: the range");
    assert_eq!(settled(2.0).total(), 3.0, "the parts the smaller");
    assert_eq!(settled(100.0).total(), 40.0, "the range the smaller");
    let look = Look { output: 3, quantity: Quantity::Temperature, account: settled(f64::NAN), read: Read { x: f64::NAN, se: f64::INFINITY, nu: f64::INFINITY } };
    assert!(!look.unread() && !look.beyond() && look.estimated() && look.settled());
    // Given by the range alone where it is the whole error: a part unread, or the parts no smaller.
    assert!(look.range_only());
    assert!(Look { account: settled(100.0), ..look }.range_only(), "the range the smaller");
    let read = Look { output: 6, account: settled(2.0), ..look };
    assert!(read.settled() && !read.range_only(), "the parts the smaller: a reading like any other");
    let mut ledger = Ledger::new(vec![look, Look { output: 4, ..look }, Look { output: 5, ..look }, read]);
    ledger.flag(&|_| "温度");
    assert_eq!(ledger.stop(), Verdict::Within);
    assert!(ledger.flagged.is_none());
    assert_eq!(ledger.hints, ["输出 3–5：留在光阱中的原子太少，不给温度（只知道它不超过阱深的 2/3）"]);
    let open = Account { range: f64::INFINITY, ..settled(f64::NAN) };
    assert!(open.total().is_nan(), "no range: unread stays unread");
    assert!(!Look { account: open, ..look }.range_only(), "no range: not the range's");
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
    assert!(interval.flagged.as_ref().unwrap().contains("统计 1.20"));
    let mut unread = Ledger::new(vec![look(1, Quantity::Temperature, 0.0, f64::INFINITY, 1.0, f64::INFINITY), look(2, Quantity::Loss, 0.0, 0.01, 0.05, 0.005)]);
    unread.flag(&name);
    assert_eq!((unread.stop(), unread.beyond(), unread.unread()), (Verdict::Beyond, vec![], vec![1]));
    assert!(unread.flagged.is_none());
    assert!(unread.hints[0].starts_with("输出 1：") && unread.hints[0].ends_with("读不出（统计）"), "{:?}", unread.hints);
    let nan_step = Look { output: 4, quantity: Quantity::Loss, account: Account { model: 0.0, step: f64::NAN, statistics: 0.01, target: 0.05, range: f64::INFINITY }, read: Read { x: f64::NAN, se: 0.005, nu: 15.0 } };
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
    assert_eq!(ledger.looks().len(), 4);
}

/// A held atoms' quantity with no estimate (fewer than two atoms held): its look is unread, apart from the looks that
/// lack one part -- its own hint, the outputs in runs --, never beyond, never within.
#[test]
fn a_quantity_without_an_estimate_is_unread_and_said_apart() {
    let name = |q: Quantity| if q == Quantity::Temperature { "温度" } else { "量" };
    let none = |output: usize| Look { output, quantity: Quantity::Temperature, account: Account { model: f64::NAN, step: f64::NAN, statistics: f64::INFINITY, target: f64::NAN, range: f64::INFINITY }, read: Read { x: f64::NAN, se: f64::INFINITY, nu: f64::INFINITY } };
    let mut looks: Vec<Look> = (80..=83).map(none).collect();
    looks.push(none(90));
    looks.push(look(99, Quantity::Row(0), 0.01, f64::INFINITY, 0.05, f64::INFINITY));
    let mut ledger = Ledger::new(looks);
    ledger.flag(&name);
    assert!(ledger.looks().iter().all(|l| l.unread() && !l.beyond()));
    assert!(!ledger.looks()[0].estimated() && ledger.looks()[5].estimated());
    assert!(ledger.flagged.is_none());
    assert_eq!(ledger.hints.len(), 2, "{:?}", ledger.hints);
    assert!(ledger.hints[0].starts_with("输出 99：量的误差读不出（统计）"), "{:?}", ledger.hints);
    // Said as nothing to estimate, not as unread (2026-12-09: three states, each in its own words).
    assert!(ledger.hints[1].starts_with("输出 80–83、90：留在光阱中的原子少于两个，没有温度"), "{:?}", ledger.hints);
    assert!(ledger.tightest(3).is_empty(), "no look here has a whole account to rank");
}
