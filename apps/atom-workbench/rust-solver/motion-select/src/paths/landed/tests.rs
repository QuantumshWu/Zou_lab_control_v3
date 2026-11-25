use super::*;
use crate::testing::{hand_blocks, hand_classes, hand_node};

fn make(t: f64, _: Vec3, _: Vec3) -> Result<(Base, Work), String> {
    let (blocks, counts) = hand_blocks();
    super::super::frame::base_of(hand_node(t), &blocks, Some(&counts), &hand_classes(), 1.0)
}

fn node(t: f64, separated: bool) -> NodeState {
    let mut rho = Mat::zeros(crate::testing::N, crate::testing::N);
    rho[(0, 0)] = C64::new(0.9, 0.0);
    rho[(8, 8)] = C64::new(0.1, 0.0);
    NodeState { t, separated, rho }
}

fn path(times: &[f64]) -> Path {
    Path {
        walk: 3,
        group: 0,
        lost: false,
        weight: 1.0,
        start: 0.0,
        nodes: times.iter().map(|&t| (t, [0.0; 3], [0.0; 3])).collect(),
        ground: Vec::new(),
        history: Vec::new(),
        lost_at: None,
    }
}

#[test]
fn landings_take_a_node_separated_in_every_model() {
    let times = [0.0, 1.0, 2.0, 3.0];
    let p = path(&times);
    let walk = |sep: [bool; 4]| Walk { make: Box::new(make), k: usize::MAX, maps: 1, nodes: times.iter().zip(sep).map(|(&t, s)| node(t, s)).collect() };
    // The two models agree on node 2 alone in the second window: both read a landing there.
    let walks = [walk([true, true, true, false]), walk([true, false, true, true])];
    let (d, _) = diffusions(&p, &[(0.0, 1.5), (1.5, 3.0)], &walks);
    for m in 0..2 {
        for w in 0..2 {
            let (white, error) = d[m][w].expect("a landing in every window");
            assert!(white.iter().all(|x| x.is_finite()) && error.iter().all(|x| *x >= 0.0));
        }
    }
    // No node of the window separated in both: none.
    let walks = [walk([false, true, false, true]), walk([true, false, true, false])];
    let (d, _) = diffusions(&p, &[(0.0, 1.5)], &walks);
    assert!(d[0][0].is_none() && d[1][0].is_none());
    // The same static node in both models gives the same landing.
    let walks = [walk([true; 4]), walk([true; 4])];
    let (d, _) = diffusions(&p, &[(0.0, 3.0)], &walks);
    assert_eq!(d[0][0], d[1][0]);
}
