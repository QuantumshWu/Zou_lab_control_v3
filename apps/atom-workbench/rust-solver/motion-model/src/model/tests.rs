//! Tests of the run model (`13_node.md` §7, `02_pipeline.md` step 5).

use super::*;
use motion_core::{Mat, C64};
use crate::fold::tests::{ground, setup};

/// `Model::build`'s guarantees on the tweezer and a beam, all-ground P: the tables bought; the node from the tables
/// within its own deviation of the point fold's; the frame's vectors per state of P; the classes the fold's; nothing
/// dropped without the selection's errors; a dropped prefix only where it pays.
#[test]
fn model_build_and_nodes() {
    let (scene, atom, tweezer, _) = setup("tweezer-beam");
    let samples = [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]];
    let (mut model, mut work) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _, _| 10.0).expect("the model");
    assert!(model.tables().is_none(), "no tables before they are bought");
    work += model.buy_tables(&samples, 0.0).expect("the purchase");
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
    let (mut model, _) = Model::build(scene, atom, tweezer, p.clone(), None, 10.0, &|_, _, _| 1.0).expect("the explicit model");
    model.buy_tables(&samples, 0.0).expect("the purchase");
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
    let (mut model, _) = Model::build(scene, atom, tweezer, ground(), None, 1000.0, &|_, _, _| 10.0).expect("the model");
    model.buy_tables(&samples, 0.0).expect("the purchase");
    let node = model.node(&[0.0; 3], &[0.0; 3], 0.0).expect("the node");
    assert!(node.generator(0).iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!(model.depths().0.iter().all(|d| d.is_finite() && *d < 0.0));
}

/// PGC 3D's all-ground model (the old engine's reference request): whether the tables are bought, and the node's
/// time by part -- a timing (run by name, `--release`).
#[test]
#[ignore = "timing: run by name with --release"]
fn model_time_pgc3d_nodes() {
    use std::time::Instant;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, atom, tweezer, _) = crate::fold::tests::setup_request(request);
    let samples = [[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]];
    let t = Instant::now();
    let (mut model, _) = Model::build(scene.clone(), atom, tweezer, ground(), None, 3.0, &|_, _, _| 0.0).unwrap();
    model.buy_tables(&samples, 0.0).unwrap();
    eprintln!("TIME dropped {:?}", model.structure().dropped_bound);
    eprintln!("TIME build {:.3} s; tables {}; split {}; beats {}; segments {}; blocks {:?}", t.elapsed().as_secs_f64(), model.tables().is_some(), model.split().split, model.structure().beats.len(), model.rs.plan.segments.len(), model.rs.plan.blocks.iter().map(|b| b.states.len()).collect::<Vec<_>>());
    if let Some(p) = model.tables() {
        eprintln!("TIME record {:?}", p.record());
    }
    let per: usize = model.rs.plan.segments.iter().map(|s| s.rows * s.cols).sum();
    eprintln!("TIME elements per order {per}; families {}; hamiltonian legs {:?}; channel legs {}", model.rs.legs.families.len(), model.rs.legs.hamiltonian.iter().map(|l| l.coef).collect::<Vec<_>>(), model.rs.legs.channels.len());
    let mut by: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for run in &model.rs.plan.runs {
        let seg = &model.rs.plan.segments[run.segment];
        let key = format!("{:?} block {}", match run.output { crate::fold::Output::Pair(_) => "pair", crate::fold::Output::Jump(_) => "jump", crate::fold::Output::Lift => "lift" }, run.block);
        let e = by.entry(key).or_insert((0, 0));
        e.0 += 1;
        e.1 += seg.rows * seg.cols;
    }
    for (k, (n, el)) in by {
        eprintln!("TIME   {k}: segments {n} elements {el}");
    }
    let r = [0.05, 0.01, -0.02];
    let kappa = [1.0, -1.0, 0.5];
    let reps = 200;
    let time = |label: &str, f: &mut dyn FnMut()| {
        f();
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        eprintln!("TIME {label:28} {:9.1} µs", t.elapsed().as_secs_f64() / reps as f64 * 1e6);
    };
    time("model.node", &mut || {
        model.node(&r, &kappa, 0.0).unwrap();
    });
    time("model.point_node", &mut || {
        model.point_node(&r, &kappa, 0.0).unwrap();
    });
    if let Some(p) = model.tables() {
        time("plan.node (tables)", &mut || {
            p.node(&model.rs, &r, &kappa, 0.0);
        });
    }
    let rs = &model.rs;
    let (point, _) = crate::fold::Point::of(&scene, &rs.legs, &r, &kappa, 0.0).unwrap();
    time("point: coefficients", &mut || {
        crate::fold::Point::of(&scene, &rs.legs, &r, &kappa, 0.0).unwrap();
    });
    let (delta, _) = rs.legs.delta_g(&point);
    time("point: delta G", &mut || {
        rs.legs.delta_g(&point);
    });
    let shift: Vec<f64> = (0..32).map(|x| delta[(x, x)].re).collect();
    time("point: spectra", &mut || {
        rs.plan.spectra_with(point.s, Some(&delta)).unwrap();
    });
    let (spectra, _) = rs.plan.spectra_with(point.s, Some(&delta)).unwrap();
    time("point: fixed (J = 2)", &mut || {
        rs.plan.fixed_general(&rs.legs, &spectra, point.s, Some(&shift), None, 2, None);
    });
    let fixed = rs.plan.fixed_general(&rs.legs, &spectra, point.s, Some(&shift), None, 2, None).0.fixed;
    time("point: contraction", &mut || {
        rs.contract_node(&point, &fixed, crate::tables::Terms { rate: 1, friction: 2 }).unwrap();
    });
    time("scales (J = 0)", &mut || {
        rs.class_scales(&point, &fixed);
    });
    let bounds: Vec<Vec<[f64; 2]>> = rs.plan.segments.iter().map(|_| vec![[1.0, 1.0]; 2]).collect();
    time("interpolated (J = 2)", &mut || {
        rs.class_interpolations(&point, &bounds, crate::tables::Terms { rate: 2, friction: 2 });
    });
    let elements: usize = rs.plan.segments.iter().map(|s| s.rows * s.cols).sum();
    eprintln!("TIME segment elements per order {elements} in {} segments, runs {}", rs.plan.segments.len(), rs.plan.runs.len());
    time("point: resolvent bound", &mut || {
        rs.plan.resolvent_bound(&rs.legs, &spectra, point.s, Some(&shift));
    });
    let (dg, _) = rs.legs.delta_g_gradient(&point);
    eprintln!("TIME dg scalar? {:?}", dg.iter().map(|d| (0..32).all(|i| (0..32).all(|j| d[(i, j)] == if i == j { d[(0, 0)] } else { C64::ZERO }))).collect::<Vec<_>>());
    let hats: Vec<Mat> = rs.plan.blocks.iter().map(|b| Mat { rows: b.states.len(), cols: b.states.len(), data: vec![C64::ZERO; b.states.len() * b.states.len()] }).collect();
    time("point: fixed with one inner axis", &mut || {
        rs.plan.fixed_general(&rs.legs, &spectra, point.s, Some(&shift), Some(&[(hats.clone(), vec![0.0; 32]), (Vec::new(), Vec::new()), (Vec::new(), Vec::new())]), 2, None);
    });
    let base = rs.point(&r, &kappa, 0.0).unwrap().0;
    time("split_into", &mut || {
        let mut n = base.clone();
        crate::split::split_into(&mut n, model.split());
    });
    let node = model.node(&r, &kappa, 0.0).unwrap();
    eprintln!("TIME node n {} slots {} channels {}", node.dimension(), node.beats().len(), node.channels().len());
}

/// PGC 3D's selection reference (P all 32 states, nothing folded but the tweezer): the point fold's time by part (run
/// by name, `--release`).
#[test]
#[ignore = "timing: run by name with --release"]
fn model_time_pgc3d_reference() {
    use std::time::Instant;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, _, tweezer, frame) = crate::fold::tests::setup_request(request);
    let p = Retained { states: (0..32).collect() };
    let t = Instant::now();
    let (structure, _) = Structure::of(&tweezer, &frame, &p).unwrap();
    let (rs, _) = Rs::of(tweezer.clone(), &structure, &p).unwrap();
    eprintln!("TIME ref build {:.3} s; beats {}; segments {}; direct {}; blocks {:?}", t.elapsed().as_secs_f64(), structure.beats.len(), rs.plan.segments.len(), rs.plan.direct.len(), rs.plan.blocks.iter().map(|b| b.states.len()).collect::<Vec<_>>());
    let r = [0.05, 0.01, -0.02];
    let kappa = [1.0, -1.0, 0.5];
    let reps = 5;
    let time = |label: &str, f: &mut dyn FnMut()| {
        f();
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        eprintln!("TIME {label:28} {:9.1} µs", t.elapsed().as_secs_f64() / reps as f64 * 1e6);
    };
    time("ref point", &mut || {
        rs.point(&r, &kappa, 0.0).unwrap();
    });
    let (point, _) = crate::fold::Point::of(&scene, &rs.legs, &r, &kappa, 0.0).unwrap();
    let (spectra, _) = rs.plan.spectra_at(point.s).unwrap();
    time("ref spectra", &mut || {
        rs.plan.spectra_at(point.s).unwrap();
    });
    let fixed = rs.plan.fixed_general(&rs.legs, &spectra, point.s, None, None, 2, None).0.fixed;
    time("ref fixed (J = 2)", &mut || {
        rs.plan.fixed_general(&rs.legs, &spectra, point.s, None, None, 2, None);
    });
    time("ref contraction", &mut || {
        rs.contract_node(&point, &fixed, crate::tables::Terms { rate: 1, friction: 2 }).unwrap();
    });
    let node = rs.contract_node(&point, &fixed, crate::tables::Terms { rate: 1, friction: 2 }).unwrap();
    let comps: usize = node.channels().iter().map(|c| c.components.len()).sum();
    eprintln!("TIME ref node slots {} channels {} components {}", node.beats().len(), node.channels().len(), comps);
    let pair = |a: usize, b: usize| if a == b { Some(0) } else { None };
    time("ref decay products", &mut || {
        crate::node::Node::decay_of(node.channels(), 32, node.beats().len(), &pair);
    });
}

/// PGC3D all-ground on the new path (spec 12 B5–B12, §7): elements per order and segments after the drop, the point
/// fold's time per node from the pool. Ignored: a measurement.
#[test]
#[ignore]
fn model_pgc3d_fold_path() {
    use std::time::Instant;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, atom, tweezer, _) = crate::fold::tests::setup_request(request);
    let t = Instant::now();
    let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 3.0, &|_, _, _| 0.0).unwrap();
    let plan = model.fold_plan();
    eprintln!("PATH build {:.2} s; blocks {:?}; elements per order {}; segments {}; slots {}", t.elapsed().as_secs_f64(), plan.blocks.iter().map(|b| (b.states.len(), b.part, b.of_q)).collect::<Vec<_>>(), plan.elements_per_order(), plan.segments.len(), model.layout().beats.len());
    eprintln!("PATH J_tw {} (coefficients {}), r_tw {:.3e}", plan.atoms.terms, plan.atoms.coefficients, plan.atoms.radius);
    let (r, kappa) = ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]);
    let making = crate::node::flat::Making { lift: false, probes: false };
    drop(model.point_node_flat(r, kappa, 0.0, making).unwrap());
    let reps = 200;
    let t = Instant::now();
    for _ in 0..reps {
        drop(model.point_node_flat(r, kappa, 0.0, making).unwrap());
    }
    eprintln!("PATH point fold {:.1} us per node", t.elapsed().as_secs_f64() * 1e6 / reps as f64);
}
