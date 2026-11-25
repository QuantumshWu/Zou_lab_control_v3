use super::*;

#[test]
fn listed_outputs_hold_the_ends_and_at_most_21() {
    let l = listed(1000);
    assert_eq!(l.len(), DISTRIBUTION_TIMES);
    assert_eq!(l[0], 0);
    assert_eq!(*l.last().unwrap(), 999);
    assert!(l.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(listed(2), vec![0, 1]);
}

#[test]
fn histograms_are_odd_symmetric_normalized_and_carry_an_empty_output() {
    let samples = vec![vec![-1.0, 0.0, 0.5, 1.0, 0.2, -0.3, 0.9, 0.1, 0.0], vec![]];
    let d = histograms(&samples, &[0, 5]);
    assert!(d.grid.len() % 2 == 1 && d.grid.len() >= 3);
    assert!(d.grid.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(d.grid[d.grid.len() / 2], 0.0);
    for row in &d.probabilities {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    assert_eq!(d.probabilities[0], d.probabilities[1], "an output with no atom carries the one before");
    assert_eq!(d.samples, vec![0, 5]);
}

#[test]
fn totals_take_the_worst_look_in_the_contracts_units() {
    use motion_stats::{Account, Look, Read};
    let read = Read { x: 0.0, se: 0.0, nu: 1.0 };
    let look = |output, q, model, target| Look { output, quantity: q, account: Account { model, step: 0.0, statistics: 0.0, target }, read };
    let looks = [
        look(1, Quantity::Loss, 0.01, 0.05),
        look(1, Quantity::Row(3), 0.02, 0.05),
        look(2, Quantity::Temperature, 1.0, 2.0),
        look(1, Quantity::Velocity(0), 0.003, 0.01),
        look(2, Quantity::Velocity(1), 0.001, 0.01),
        look(2, Quantity::Push(2), 0.5, 4.0),
    ];
    let t = totals(&looks, &[0.0, 5.0, 10.0]);
    assert_eq!(t.population, Total { error: 0.02, target: 0.05 });
    assert_eq!(t.temperature, Total { error: 0.1, target: 0.2 }, "relative to T at its output");
    assert_eq!(t.velocity, Total { error: 0.003, target: 0.01 }, "absolute, m/s");
    assert_eq!(t.push, Total { error: 0.5, target: 4.0 }, "absolute, µm/µs²");
    assert_eq!(totals(&[], &[]).velocity, Total { error: 0.0, target: 0.0 });
}

#[test]
fn notes_say_the_range_of_validity_first() {
    let n = notes(&RunRecord::default());
    assert!(n[0].contains("点粒子"));
}

#[test]
fn notes_carry_the_tables_beyond_count_and_the_split_remainder() {
    let mut r = RunRecord::default();
    r.tables = Some(motion_model::TableRecord { shares: (1e-3, 2e-3), terms: (4, 5), refused: 2, beyond: 7 });
    r.split = Some(motion_model::SplitRecord { least_gap: vec![], least_ratio: 0.5, terms: vec![], remainder: 3e-4 });
    let n = notes(&r).join("\n");
    assert!(n.contains("照实记账 7 次"));
    assert!(n.contains("3.00e-4"));
}

#[test]
fn notes_say_why_a_candidate_could_not_be_built() {
    let mut r = RunRecord::default();
    r.candidates = vec![(vec![], "Complete".into(), 1.0), (vec![2], "Incomplete（模型建不成：tables）".into(), 0.0)];
    let n = notes(&r);
    assert_eq!(n.iter().filter(|x| x.contains("模型建不成")).count(), 1);
    assert!(n.iter().any(|x| x.contains("[2]") && x.contains("tables")));
}
