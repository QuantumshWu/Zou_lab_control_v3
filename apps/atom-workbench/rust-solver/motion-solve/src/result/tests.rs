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
fn histograms_are_odd_symmetric_normalized_and_leave_out_an_empty_output() {
    let samples = vec![vec![-1.0, 0.0, 0.5, 1.0, 0.2, -0.3, 0.9, 0.1, 0.0], vec![], vec![0.4]];
    let d = histograms(&samples, &[0, 5, 9]);
    assert!(d.grid.len() % 2 == 1 && d.grid.len() >= 3);
    assert!(d.grid.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(d.grid[d.grid.len() / 2], 0.0);
    for row in &d.probabilities {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    assert_eq!(d.samples, vec![0, 9], "an output with no atom held has no distribution");
    assert_eq!(d.probabilities.len(), 2);
}

#[test]
fn totals_take_the_worst_look_in_the_contracts_units() {
    use motion_stats::{Account, Look, Read};
    let read = Read { x: 0.0, se: 0.0, nu: 1.0 };
    let look = |output, q, model, target| Look { output, quantity: q, account: Account { model, step: 0.0, statistics: 0.0, target, range: f64::INFINITY }, read };
    let looks = [
        look(1, Quantity::Row(0), 0.01, 0.05),
        look(1, Quantity::Row(3), 0.02, 0.05),
        look(2, Quantity::Temperature, 1.0, 2.0),
    ];
    let t = totals(&looks, &[Some(0.0), Some(5.0), Some(10.0)]);
    assert_eq!(t.population, Some(Total { error: 0.02, target: 0.05 }));
    assert_eq!(t.temperature, Some(Total { error: 0.1, target: 0.2 }), "relative to T at its output");
    assert_eq!(totals(&[], &[]), Totals { population: None, temperature: None }, "none looked at: no stand-in");
    // A look its range settles takes no part, as in the items.
    let settled = Look { account: Account { model: 30.0, step: f64::NAN, statistics: 0.0, target: 40.0, range: 35.0 }, ..looks[2] };
    assert_eq!(totals(&[looks[2], settled], &[Some(0.0), Some(5.0), Some(10.0)]).temperature, Some(Total { error: 0.1, target: 0.2 }));
    assert_eq!(totals(&[settled], &[Some(0.0), Some(5.0), Some(10.0)]).temperature, None);
}

/// T is withheld where its look is given by its range alone (`Look::range_only`: a part unread, or the parts no
/// smaller than the range) -- not where the range settles a look whose parts are the smaller, not where there is no
/// range, never for a row, never past the outputs.
#[test]
fn t_its_range_alone_gives_is_withheld() {
    use motion_stats::{Account, Look, Read};
    let read = Read { x: 0.0, se: 0.0, nu: 1.0 };
    let t = |output, step, range| Look { output, quantity: Quantity::Temperature, account: Account { model: 1.0, step, statistics: 2.0, target: 50.0, range }, read };
    let looks = [t(1, f64::NAN, 40.0), t(2, 2.0, 40.0), t(3, f64::NAN, f64::INFINITY), t(4, 100.0, 40.0), Look { quantity: Quantity::Row(0), ..t(5, f64::NAN, 40.0) }, t(9, f64::NAN, 40.0)];
    assert_eq!(withheld(&looks, 6), [false, true, false, false, true, false]);
}

/// A look without an estimate (no target, no a-priori part: fewer than two atoms held) takes no part in the totals;
/// a kind with no other look has none, never a NaN or a zero.
#[test]
fn a_look_without_an_estimate_leaves_its_kind_without_a_total() {
    use motion_stats::{Account, Look, Read};
    let none = |output, q| Look { output, quantity: q, account: Account { model: f64::NAN, step: f64::NAN, statistics: f64::INFINITY, target: f64::NAN, range: f64::INFINITY }, read: Read { x: f64::NAN, se: f64::INFINITY, nu: f64::INFINITY } };
    let read = Read { x: 0.0, se: 0.0, nu: 1.0 };
    let looks = [
        Look { output: 1, quantity: Quantity::Row(0), account: Account { model: 0.01, step: 0.0, statistics: 0.0, target: 0.05, range: f64::INFINITY }, read },
        none(2, Quantity::Temperature),
    ];
    let t = totals(&looks, &[Some(5.0), Some(5.0), None]);
    assert_eq!(t.population, Some(Total { error: 0.01, target: 0.05 }));
    assert_eq!(t.temperature, None);
}

#[test]
fn notes_say_the_range_of_validity_first() {
    let n = notes(&RunRecord::default());
    assert!(n[0].contains("点粒子"));
}

#[test]
fn notes_carry_the_tables_beyond_count_and_the_split() {
    let mut r = RunRecord::default();
    r.tables = vec![motion_model::TableRecord { low: 0.5, shares: (1e-3, 2e-3), terms: (4, 5), refused: 2, beyond: 7 }];
    r.split = Some(motion_model::SplitRecord { refused: None, least_ratio: 0.5, folded: 3, groups: 2, within: 0, diffusion_share: 0.0 });
    let n = notes(&r).join("\n");
    assert!(n.contains("超份额 7 次"));
    assert!(n.contains("折 3 个拍"));
    r.split = Some(motion_model::SplitRecord { refused: Some("每个块里只有一种 F".into()), ..Default::default() });
    assert!(notes(&r).join("\n").contains("不拆块：每个块里只有一种 F"));
}
