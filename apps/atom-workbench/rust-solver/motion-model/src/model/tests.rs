//! Tests of the run model (`13_node.md` §7, `02_pipeline.md` step 5).

use super::*;
use crate::fold::tests::{ground, setup};

/// `Model::build`'s guarantees on the tweezer and a beam, all-ground P: the tables bought; the node from the tables
/// within its own deviation of the point fold's; the frame's vectors per state of P; the classes the fold's; nothing
/// dropped without the selection's errors; a dropped prefix only where it pays.
#[test]
fn model_build_and_nodes() {
    let (scene, atom, tweezer, _) = setup("tweezer-beam");
    let samples = [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]];
    let (model, work) = Model::build(scene, atom, tweezer, ground(), &samples, None, 100.0, &|_| 10.0).expect("the model");
    assert!(work.0 > 0.0);
    assert!(model.tables().is_some());
    assert!(!model.is_explicit());
    assert_eq!(model.state_frames().len(), GROUND);
    assert_eq!(model.state_waves().len(), GROUND);
    assert!(!model.classes().is_empty());
    assert!(model.structure().dropped_bound.prefix.is_empty());
    let r = [0.05, -0.02, 0.01];
    let kappa = [0.5, 0.2, -0.1];
    let table = model.node(&r, &kappa, 0.0).expect("the node");
    let point = model.point_node(&r, &kappa, 0.0).expect("the point node");
    let n = table.dimension();
    let scale = point.generator(0).iter().map(|z| z.abs()).fold(0.0, f64::max);
    let x = table.deviation().x_pop.max(table.deviation().x_t);
    for k in 0..n * n {
        let d = (table.generator(0)[k] - point.generator(0)[k]).abs();
        assert!(d <= (x + 1e-9) * scale, "element {k}: {d} against {x}·{scale}");
    }
}

/// An explicit model (P with an excited cluster): built, its nodes carry the excited states and the decay is Σ L†L.
#[test]
fn model_explicit_builds() {
    let (scene, atom, tweezer, _) = setup("two-level-rest");
    let cluster = atom.clusters.iter().max_by_key(|c| c.states.len()).unwrap().clone();
    let mut states: Vec<usize> = (0..GROUND).chain(cluster.states.iter().copied()).collect();
    states.sort_unstable();
    let p = Retained { states };
    let samples = [[0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, -0.5]];
    let (model, _) = Model::build(scene, atom, tweezer, p.clone(), &samples, None, 10.0, &|_| 1.0).expect("the explicit model");
    assert!(model.is_explicit());
    let node = model.point_node(&[0.0; 3], &[0.0; 3], 0.0).unwrap();
    assert_eq!(node.dimension(), p.states.len());
    assert!(node.decay(0).data.iter().any(|z| z.re > 0.0), "the explicit excited states decay");
}

/// On the app's R1_TWEEZER the model builds -- with or without tables -- and its node at the focus is finite.
#[test]
fn model_builds_on_r1_tweezer() {
    let line: serde_json::Value = serde_json::from_str(include_str!("../../../motion/refs/scenes/R1_TWEEZER.json")).unwrap();
    let request = motion_atom::Request::from_native(&line).expect("R1_TWEEZER");
    let (scene, atom, tweezer, _) = crate::fold::tests::setup_request(request);
    let samples = [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]];
    let (model, _) = Model::build(scene, atom, tweezer, ground(), &samples, None, 1000.0, &|_| 10.0).expect("the model");
    let node = model.node(&[0.0; 3], &[0.0; 3], 0.0).expect("the node");
    assert!(node.generator(0).iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!(model.depths().0.iter().all(|d| d.is_finite() && *d < 0.0));
}
