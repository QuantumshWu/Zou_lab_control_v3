use super::*;
use crate::paths::WalkWindow;
use motion_atom::{Cluster, Manifold};

/// Hand-made clusters {8, 9} and {10, 11} of a 12-state atom, every excited state decaying at Γ = 1 + its index − 8.
fn clusters() -> (Vec<Cluster>, Vec<f64>) {
    let gamma = (0..12).map(|e| if e < 8 { 0.0 } else { (1 + e - 8) as f64 }).collect();
    (vec![Cluster { states: vec![8, 9], line: Manifold::D2 }, Cluster { states: vec![10, 11], line: Manifold::D2 }], gamma)
}

fn window(model: usize, rows: Vec<f64>) -> WalkWindow {
    WalkWindow { path: 0, model, window: 0, rows, ..WalkWindow::default() }
}

#[test]
fn the_chain_climbs_from_g_to_every_state() {
    let chain = chain_of(&clusters().0, 12);
    assert_eq!(chain.models.first().unwrap().states, (0..8).collect::<Vec<_>>());
    assert_eq!(chain.models.last().unwrap().states, (0..12).collect::<Vec<_>>());
    for w in chain.models.windows(2) {
        assert!(w[0].states.iter().all(|s| w[1].states.contains(s)));
    }
}

#[test]
fn nominations_are_prefixes_by_the_proxy() {
    let (cl, gamma) = clusters();
    // The reference's excited rows exceed G's by 0.01 on cluster 0 and 0.002 on cluster 1; Γ 1–2 against 3–4:
    // proxies 0.01·(1 + 2) = 0.03 and 0.002·(3 + 4) = 0.014, so cluster 0 first.
    let mut r = vec![0.0; 12];
    r[8] = 0.01;
    r[9] = 0.01;
    r[10] = 0.002;
    r[11] = 0.002;
    let accounts = Accounts { walks: vec![window(0, r), window(1, vec![0.0; 12])], ..Accounts::default() };
    let p = proxies(&accounts, &cl, &gamma);
    assert!((p[0] - 0.03).abs() < 1e-15 && (p[1] - 0.014).abs() < 1e-15, "{p:?}");
    let n = nominate_of(&accounts, &cl, &gamma);
    assert_eq!(n.len(), 3);
    assert!(n[0].clusters.is_empty());
    assert_eq!(n[1].clusters, vec![0]);
    assert_eq!(n[1].p.states, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(n[2].clusters, vec![0, 1]);
}
