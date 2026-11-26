//! Tests of the run model (`13_node.md` §7, `02_pipeline.md` step 5).

use super::*;
use motion_core::C64;
use crate::fold::tests::{ground, setup};
use crate::structure::{Term, Tier};

/// A scout's walk of `nodes` nodes at rms momentum `k` per axis, its least tweezer intensity share `low`.
fn walked(k: f64, low: f64) -> Walked {
    Walked { sum_k2: [k * k * 16.0; 3], nodes: 16, least_s: low }
}

/// `Model::build`'s guarantees on the tweezer and a beam, all-ground P: the tables bought; the node from the tables
/// within its own deviation of the point fold's; the frame's vectors per state of P; the classes the fold's; nothing
/// dropped without the selection's errors; a dropped prefix only where it pays.
#[test]
fn model_build_and_nodes() {
    let (scene, atom, tweezer, _) = setup("tweezer-beam");
    let (mut model, mut work) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
    assert!(model.tables().is_none(), "no tables before they are bought");
    work += model.buy(&walked(1.0, 0.0)).expect("the purchase");
    assert!(work.0 > 0.0);
    assert!(model.tables().is_some());
    assert!(!model.is_explicit());
    assert_eq!(model.state_frames().len(), GROUND);
    assert_eq!(model.state_waves().len(), GROUND);
    assert!(!model.classes().is_empty());
    assert!(model.structure().dropped_bound.prefix.is_empty());
    let r = [0.05, -0.02, 0.01];
    let kappa = [0.5, 0.2, -0.1];
    let table = model.node(r, kappa, 0.0, Making::default()).expect("the node");
    let point = model.point_node(r, kappa, 0.0, Making::default()).expect("the point node");
    let n = table.dimension();
    let scale = point.generator(0).iter().map(|z| z.abs()).fold(0.0, f64::max);
    let x = table.deviation()[0].max(table.deviation()[1]);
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
    let (mut model, _) = Model::build(scene, atom, tweezer, p.clone(), None, 10.0, &|_, _| 1.0).expect("the explicit model");
    model.buy(&walked(0.5, 0.0)).expect("the purchase");
    assert!(model.is_explicit());
    let node = model.point_node([0.0; 3], [0.0; 3], 0.0, Making::default()).unwrap();
    assert_eq!(node.dimension(), p.states.len());
    assert!(node.decay(0).iter().any(|z| z.re > 0.0), "the explicit excited states decay");
}

/// On the app's R1_TWEEZER the model builds, its plan tables nothing and buys no tables, and its node at the focus is
/// finite.
#[test]
fn model_builds_on_r1_tweezer() {
    let line: serde_json::Value = serde_json::from_str(include_str!("../../../motion/refs/scenes/R1_TWEEZER.json")).unwrap();
    let request = motion_atom::Request::from_native(&line).expect("R1_TWEEZER");
    let (scene, atom, tweezer, _) = crate::fold::tests::setup_request(request);
    let (mut model, _) = Model::build(scene, atom, tweezer, ground(), None, 1000.0, &|_, _| 10.0).expect("the model");
    model.buy(&walked(1.0, 0.0)).expect("the purchase");
    // Its plan tables nothing (every term direct): no tables bought, every node the point fold.
    assert!(model.fold_plan().tables.is_empty());
    assert!(model.tables().is_none(), "no tables on a plan without a tabled element");
    let node = model.node([0.0; 3], [0.0; 3], 0.0, Making::default()).expect("the node");
    assert!(node.generator(0).iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!(model.depths().0.iter().all(|d| d.is_finite() && *d < 0.0));
}

/// PGC 3D's all-ground model on the new path (spec 13 §2.4, §8): the purchase's time and record, the table node's and
/// the point fold's time per node from the pool, against spec 13's ~20–26 µs a table node. The walk: `PGC3D_WALK`
/// = "k low" (rms momentum per axis, 1/µm; least share), default "6 0.5". A timing (run by name, `--release`).
#[test]
#[ignore = "timing: run by name with --release"]
fn model_time_pgc3d_nodes() {
    use std::time::Instant;
    let (scene, atom, tweezer) = pgc3d();
    let walk = std::env::var("PGC3D_WALK").unwrap_or_else(|_| "6 0.5".into());
    let w: Vec<f64> = walk.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let t = Instant::now();
    let (mut model, _) = Model::build(scene, atom, tweezer, ground(), None, 3.0, &|_, _| 0.0).unwrap();
    let plan = model.fold_plan();
    eprintln!("TIME build {:.3} s; split {}; slots {}; elements per order {}; segments {}; dropped {:?}", t.elapsed().as_secs_f64(), model.split().split, model.layout().beats.len(), plan.elements_per_order(), plan.segments.len(), model.structure().dropped_bound);
    {
        let plan = model.fold_plan();
        let by = |t: crate::fold::TableTarget| -> (usize, usize) {
            let e = plan.tables.iter().filter(|x| x.target == t).map(|x| { let rz = plan.families[plan.amplitudes[x.amplitude as usize].family as usize].rank as usize; let rw = x.leg.map_or(1, |w| plan.families[plan.legs[w as usize].family as usize].rank as usize); (x.rows * x.cols) as usize * rw * rz }).sum();
            (e, plan.segments.iter().filter(|s| s.target == t).count())
        };
        eprintln!("TIME elements per order (segments): H {:?} jump {:?} lift {:?}", by(crate::fold::TableTarget::Generator), by(crate::fold::TableTarget::Jump), by(crate::fold::TableTarget::Lift));
    }
    let t = Instant::now();
    let work = model.buy(&walked(w[0], w[1])).unwrap();
    eprintln!("TIME buy {:.3} s (work {:.3e}); tables {}", t.elapsed().as_secs_f64(), work.0, model.tables().is_some());
    if let Some(p) = model.tables() {
        eprintln!("TIME record {:?}", p.record());
    }
    // The least over batches of the mean per call (one thread, one process: the load's share least).
    let (batches, reps) = (40, 50);
    let time = |label: &str, f: &mut dyn FnMut()| {
        f();
        let mut least = f64::INFINITY;
        for _ in 0..batches {
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            least = least.min(t.elapsed().as_secs_f64() / reps as f64 * 1e6);
        }
        eprintln!("TIME {label:28} {:9.2} µs", least);
    };
    let making = Making { lift: false, probes: crate::node::Probing::NONE };
    for (r, kappa) in [([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]), ([0.2, -0.1, 0.3], [4.0, 2.0, -3.0])] {
        eprintln!("TIME at r {r:?} κ {kappa:?}");
        time("model.node", &mut || {
            drop(model.node(r, kappa, 0.0, making).unwrap());
        });
        time("model.node (probes)", &mut || {
            drop(model.node(r, kappa, 0.0, Making { lift: false, probes: crate::node::Probing::ALL }).unwrap());
        });
        time("model.node (probes: force)", &mut || {
            drop(model.node(r, kappa, 0.0, Making { lift: false, probes: crate::node::Probing::FORCE }).unwrap());
        });
        time("model.node (probes: diffusion)", &mut || {
            drop(model.node(r, kappa, 0.0, Making { lift: false, probes: crate::node::Probing { force: false, gradient: true, emission: true } }).unwrap());
        });
        time("model.point_node", &mut || {
            drop(model.point_node(r, kappa, 0.0, making).unwrap());
        });
        let node = model.node(r, kappa, 0.0, making).unwrap();
        eprintln!("TIME node deviation {:?}, work {:.3e}", node.deviation(), node.work().0);
        drop(node);
        time("D1 FoldPoint::of", &mut || {
            FoldPoint::of(model.fold_plan(), model.scene(), r, kappa, 0.0);
        });
        let (point, _) = FoldPoint::of(model.fold_plan(), model.scene(), r, kappa, 0.0);
        time("inputs_at", &mut || {
            model.with_side(|side| crate::tables::glue_inputs_at(side, &point));
        });
        time("node.start", &mut || {
            let mut node = crate::node::flat::take_node(model.id.0, model.layout());
            node.start(r, kappa, 0.0, making);
        });
        {
            let node = model.node(r, kappa, 0.0, making).unwrap();
            let mut copy: crate::node::Node = (*node).clone();
            time("finish_decay alone", &mut || {
                copy.finish_decay();
            });
            let pairs = model.layout().decay_pairs.len();
            let comps: usize = model.layout().classes.iter().map(|c| c.components.len()).sum();
            let ent: Vec<usize> = model.layout().classes.iter().flat_map(|c| c.components.iter().map(|x| x.entries.len())).collect();
            let f = model.fold_plan();
            eprintln!("TIME directs {}: atoms·r {}, places·r {}, places {}", f.directs.len(), f.directs.iter().map(|d| d.atoms.len() * d.basis.len()).sum::<usize>(), f.directs.iter().map(|d| d.places.len() * d.basis.len()).sum::<usize>(), f.directs.iter().map(|d| d.places.len()).sum::<usize>());
            eprintln!("TIME decay pairs {pairs}, components {comps}, entries {:?}", ent);
        }
        {
            let node = model.node(r, kappa, 0.0, making).unwrap();
            let phases: Vec<C64> = node.beats().iter().map(|b| C64::cis(-b.value * 0.3)).collect();
            let x: Vec<C64> = (0..node.dimension()).map(|i| C64::new(0.3 + 0.1 * i as f64, -0.2)).collect();
            time("gradient_moment on a state", &mut || {
                std::hint::black_box(node.gradient_moment(&phases, std::hint::black_box(&x)));
            });
            time("force_moment on a state", &mut || {
                std::hint::black_box(node.force_moment(&phases, std::hint::black_box(&x)));
            });
        }
        time("node.start (probes)", &mut || {
            let mut node = crate::node::flat::take_node(model.id.0, model.layout());
            node.start(r, kappa, 0.0, Making { lift: false, probes: crate::node::Probing::ALL });
        });
        {
            let node = model.node(r, kappa, 0.0, Making { lift: false, probes: crate::node::Probing::ALL }).unwrap();
            let mut copy: crate::node::Node = (*node).clone();
            time("finish_decay (probes)", &mut || {
                copy.finish_decay();
            });
        }
        {
            // The tables a node reads at J* (the kernel's numbers: per segment and term m·2·padded reals) and the
            // node cold: 8 MB written between two nodes.
            let t = model.plan.as_ref().unwrap();
            let piece = t.piece_at(point.s).unwrap();
            let m = t.pieces[piece].m;
            let j = t.pair[0].max(t.pair[1]);
            let (mut bytes, mut lines) = (0usize, 0usize);
            for (k, seg) in model.fold_plan().segments.iter().enumerate() {
                if seg.target == crate::fold::TableTarget::Lift {
                    continue;
                }
                let st = &t.segments[k];
                let terms = st.rank_w * st.rank_z * j;
                let b = terms * m * 2 * st.padded * 8;
                bytes += b;
                // Each term's block contiguous (m·2·padded reals); the blocks of one (k′, k) at J = 0..j side by side.
                lines += st.rank_w * st.rank_z * (j * m * 2 * st.padded * 8).div_ceil(64);
            }
            eprintln!("TIME tables read a node: {} segments, m {m}, J {j}: {bytes} bytes, {lines} cache lines", t.segments.len());
            let mut flush = vec![0u8; 8 << 20];
            let mut least = f64::INFINITY;
            for i in 0..200 {
                for (k, x) in flush.iter_mut().enumerate().step_by(64) {
                    *x = (i + k) as u8;
                }
                std::hint::black_box(&flush);
                let t0 = Instant::now();
                drop(model.node(r, kappa, 0.0, making).unwrap());
                least = least.min(t0.elapsed().as_secs_f64() * 1e6);
            }
            eprintln!("TIME model.node cold (8 MB between) {least:9.2} µs");
        }
        time("take_node + drop", &mut || {
            drop(crate::node::flat::take_node(model.id.0, model.layout()));
        });
        time("node_into alone", &mut || {
            let mut node = crate::node::flat::take_node(model.id.0, model.layout());
            node.start(r, kappa, 0.0, making);
            model.with_side(|side| crate::tables::node_into_for_tests(side, model.plan.as_ref().unwrap(), &point, making, model.id.0, &mut node));
        });
        time("table_node (D2-D12)", &mut || {
            model.with_side(|side| drop(crate::tables::table_node(model.id.0, side, model.plan.as_ref().unwrap(), &point, making).unwrap()));
        });
        // The stages: per batch the mean per node, the least per stage over the batches; the counted work per node.
        let mut least = [f64::INFINITY; 16];
        let mut work = [0.0; 16];
        for _ in 0..batches {
            crate::tables::read_stages_reset();
            for _ in 0..reps {
                model.with_side(|side| drop(crate::tables::table_node(model.id.0, side, model.plan.as_ref().unwrap(), &point, making).unwrap()));
            }
            let st = crate::tables::read_stages_reset();
            for k in 0..16 {
                least[k] = least[k].min(st[k].0 / reps as f64 * 1e6);
                work[k] = st[k].1 / reps as f64;
            }
        }
        let names = ["D2", "D3-D4", "D5", "D6", "D7", "D8", "D9", "D11 check (tails)", "D11", "D12", "D10 lay", "most (kinds)", "D3 atoms", "D3 coords", "weights", "-"];
        for k in 0..16 {
            eprintln!("TIME   stage {:20} {:7.2} µs  work {:9.0} ({:.2} Gwork/s)", names[k], least[k], work[k], work[k] / least[k] * 1e-3);
        }
        eprintln!("TIME   stages sum {:.2} µs, work {:.0}", least.iter().sum::<f64>(), work.iter().sum::<f64>());
    }
    if let Some(p) = model.tables() {
        eprintln!("TIME record after {:?}", p.record());
    }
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
        crate::node::LegacyNode::decay_of(node.channels(), 32, node.beats().len(), &pair);
    });
}

/// The old engine's PGC 3D request (`refs/requests/PGC3D_1ms.json`).
pub(crate) fn pgc3d() -> (Arc<Scene>, Arc<Atom>, Arc<Tweezer>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, atom, tweezer, _) = crate::fold::tests::setup_request(request);
    (scene, atom, tweezer)
}

/// PGC3D all-ground on the new path (spec 12 B5–B12, §7): elements per order and segments after the drop, the point
/// fold's time per node from the pool. Ignored: a measurement.
#[test]
#[ignore]
fn model_pgc3d_fold_path() {
    use std::time::Instant;
    let (scene, atom, tweezer) = pgc3d();
    let t = Instant::now();
    let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 3.0, &|_, _| 0.0).unwrap();
    let plan = model.fold_plan();
    eprintln!("PATH build {:.2} s; blocks {:?}; elements per order {}; segments {}; slots {}", t.elapsed().as_secs_f64(), plan.blocks.iter().map(|b| (b.states.len(), b.part, b.of_q)).collect::<Vec<_>>(), plan.elements_per_order(), plan.segments.len(), model.layout().beats.len());
    eprintln!("PATH J_tw {} (coefficients {}), r_tw {:.3e}", plan.atoms.terms, plan.atoms.coefficients, plan.atoms.radius);
    let by_target = |t: crate::fold::TableTarget| -> usize { plan.tables.iter().filter(|x| x.target == t).map(|x| { let rz = plan.families[plan.amplitudes[x.amplitude as usize].family as usize].rank as usize; let rw = x.leg.map_or(1, |w| plan.families[plan.legs[w as usize].family as usize].rank as usize); (x.rows * x.cols) as usize * rw * rz }).sum() };
    eprintln!("PATH elements per order: H {} jump {} lift {}; split record {:?}", by_target(crate::fold::TableTarget::Generator), by_target(crate::fold::TableTarget::Jump), by_target(crate::fold::TableTarget::Lift), model.split().record);
    eprintln!("PATH split {} folded {:?} products {} dressings {} jump elements {}; dropped beats {} parts {:?} y {:.3e}; exact blocks {:?}", model.split().split, model.split().layout.folded.iter().map(|f| (f.0, f.1.len())).collect::<Vec<_>>(), model.split().layout.product_terms.len(), model.split().layout.dressing_terms.len(), plan.jump_elements.len(), model.structure().dropped_bound.beats.len(), model.structure().dropped_bound.parts, model.structure().dropped_bound.y, model.structure().blocks);
    let (r, kappa) = ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]);
    let making = crate::node::flat::Making { lift: false, probes: crate::node::Probing::NONE };
    drop(model.point_node(r, kappa, 0.0, making).unwrap());
    let reps = 200;
    let t = Instant::now();
    for _ in 0..reps {
        drop(model.point_node(r, kappa, 0.0, making).unwrap());
    }
    eprintln!("PATH point fold {:.1} us per node", t.elapsed().as_secs_f64() * 1e6 / reps as f64);
}

/// B13 on the new path: where an all-ground model splits, the split flat node (`point_node`: the point fold,
/// `split_into_flat`, the decay after the dressing) agrees with the old path's split node slot by slot (matched by
/// beat value), generator and decay, to the two folds' difference (rounding of their different orders); every cell
/// between parts zero on every slot.
#[test]
fn model_split_flat_matches_old() {
    let mut split_seen = 0;
    for name in ["tweezer-beam", "travelling", "standing-1d", "PGC3D"] {
        let (scene, atom, tweezer) = if name == "PGC3D" { pgc3d() } else { let (s, a, t, _) = setup(name); (s, a, t) };
        let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
        eprintln!("SPLIT {name}: split {} folded {:?} slots {}", model.split().split, model.split().layout.folded.iter().map(|f| f.0).collect::<Vec<_>>(), model.layout().beats.len());
        if !model.split().split {
            continue;
        }
        split_seen += 1;
        let (r, kappa) = ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]);
        let old = model.legacy_point_node(&r, &kappa, 0.0).unwrap();
        let new = model.point_node(r, kappa, 0.0, crate::node::flat::Making::default()).unwrap();
        let n = new.dimension();
        let parts = &model.split().layout.parts;
        let scale = old.generator(0).iter().map(|z| z.abs()).fold(0.0, f64::max);
        for (k, beat) in new.beats().iter().enumerate() {
            for a in 0..n {
                for b in 0..n {
                    if parts[a] != parts[b] {
                        assert_eq!(new.generator(k)[a * n + b], C64::ZERO, "{name}: slot {k} ({a}, {b}) between parts");
                    }
                }
            }
            let Some(ko) = old.beats().iter().position(|&v| (v - beat.value).abs() <= 1e-9 * (1.0 + v.abs())) else {
                let largest = new.generator(k).iter().map(|z| z.abs()).fold(0.0, f64::max);
                eprintln!("SPLIT {name}: new slot {k} ({}) not in the old node, largest {largest:.3e}", beat.value);
                continue;
            };
            for c in 0..n * n {
                let (x, y) = (new.generator(k)[c], old.generator(ko)[c]);
                assert!((x - y).abs() <= 1e-8 * scale, "{name}: slot {k} cell {c}: {x:?} vs {y:?}");
                let (x, y) = (new.decay(k)[c], old.decay(ko).data[c]);
                assert!((x - y).abs() <= 1e-8 * scale, "{name}: decay slot {k} cell {c}: {x:?} vs {y:?}");
            }
        }
    }
    eprintln!("SPLIT models split: {split_seen}");
}

/// B13's laid targets with a folded term (`lay_split`, `split_into_flat`) against the old path's `split_into` with the
/// same term folded, on PGC 3D's all-ground model (which splits, its rest beat's term left unfolded by the W rule):
/// the rest beat's S folded on both, the generator, its gradients and the decay agree slot by slot (by beat value).
#[test]
fn model_split_flat_folds_as_old() {
    let (scene, atom, tweezer) = pgc3d();
    let (model, _) = Model::build(scene.clone(), atom, tweezer, ground(), None, 3.0, &|_, _| 0.0).unwrap();
    assert!(model.split().split, "PGC 3D's all-ground model splits");
    let mut split = model.split().clone();
    let mut plan = (**model.fold_plan()).clone();
    let gone = model.structure().dropped_bound.beats.clone();
    let cells = crate::split::lay_split(&mut split, &mut plan, &[0], &gone);
    assert!(!split.layout.folded.is_empty() && !split.layout.product_terms.is_empty() && !split.layout.dressing_terms.is_empty());
    let absorbed = scene.light().field.beams().iter().map(|b| b.wave_number).fold(0.0, f64::max);
    let layout = Arc::new(layout_of_plan(&plan, absorbed, &gone, Some(LayoutSplit { parts: &split.layout.parts, cells: &cells })));
    let (r, kappa) = ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]);
    let mut node = crate::node::flat::Node::template(&layout);
    let mut buf = FoldScratch::default();
    point_into(&plan, None, &scene, r, kappa, 0.0, Making::default(), Some(&split), &mut buf, &mut node).unwrap();
    let mut old_split = model.split().clone();
    old_split.folded = vec![0];
    let mut old = model.rs.point(&r, &kappa, 0.0).unwrap().0;
    crate::split::split_into(&mut old, &old_split);
    let n = node.dimension();
    let scale = old.generator(0).iter().map(|z| z.abs()).fold(0.0, f64::max);
    let mut largest = 0.0_f64;
    for (k, beat) in node.beats().iter().enumerate() {
        let Some(ko) = old.beats().iter().position(|&v| (v - beat.value).abs() <= 1e-9 * (1.0 + v.abs())) else {
            let big = node.generator(k).iter().map(|z| z.abs()).fold(0.0, f64::max);
            assert!(big <= 1e-8 * scale, "new slot {k} ({}) not in the old node: {big:.3e}", beat.value);
            continue;
        };
        for c in 0..n * n {
            let pairs = [(node.generator(k)[c], old.generator(ko)[c]), (node.decay(k)[c], old.decay(ko).data[c])];
            for (x, y) in pairs.into_iter().chain((0..3).map(|i| (node.gradient(i, k)[c], old.gradient(i, ko)[c]))) {
                largest = largest.max((x - y).abs());
                assert!((x - y).abs() <= 1e-8 * scale, "slot {k} cell {c}: {x:?} vs {y:?}");
            }
        }
    }
    eprintln!("SPLIT folded rest beat: {} S entries, {} product terms, {} dressing terms; largest difference {largest:.3e} of {scale:.3e}", split.layout.folded[0].1.len(), split.layout.product_terms.len(), split.layout.dressing_terms.len());
}

/// B9 `Structure::of_plan`'s guarantees on the new path's structure: its exact blocks partition P, each within one of
/// the old path's blocks; its beats the layout's slots, the rest beat first; the tones closed under negation and
/// without the rest beat; a kept term per generator place, none of them between two exact blocks; the folded tier
/// present (the model folds Q).
#[test]
fn model_structure_of_plan() {
    for name in ["tweezer-beam", "standing-1d", "PGC3D"] {
        let (scene, atom, tweezer) = if name == "PGC3D" { pgc3d() } else { let (s, a, t, _) = setup(name); (s, a, t) };
        let (old, _) = Structure::of(&tweezer, &Floquet::choose(&scene, &tweezer.energies()), &ground()).unwrap();
        let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
        let s = model.structure();
        assert_eq!(s.beats, model.layout().beats, "{name}: the beats are the layout's slots");
        // Every new block within one old block: the old path's Cartesian emission axes link m and m ± 2 through
        // decay products that cancel over the three axes; the spherical axes (`Atoms::of`) do not carry them.
        for blk in &s.blocks {
            assert!(old.blocks.iter().any(|o| blk.iter().all(|i| o.contains(i))), "{name}: block {blk:?} across the old blocks {:?}", old.blocks);
        }
        let mut all: Vec<usize> = s.blocks.iter().flatten().copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..model.retained().states.len()).collect::<Vec<_>>(), "{name}: the blocks partition P");
        assert_eq!(s.beats[0].value, 0.0);
        assert!(s.beats.iter().all(|x| model.layout().beats.contains(x)), "{name}: the beats are the layout's slots");
        for t in &s.tones {
            assert!(t.coordinates.iter().any(|&c| c != 0));
            let minus: Vec<i32> = t.coordinates.iter().map(|x| -x).collect();
            assert!(s.tones.iter().any(|u| u.coordinates == minus));
        }
        let block_of = |state: usize| s.blocks.iter().position(|blk| blk.iter().any(|&i| model.retained().states[i] == state));
        let kept: Vec<&Term> = s.tiers.iter().filter(|t| t.1 == Tier::Kept).map(|t| &t.0).collect();
        assert!(!kept.is_empty());
        assert!(kept.iter().all(|t| block_of(t.row) == block_of(t.column)), "{name}: a kept term between exact blocks");
        assert!(s.tiers.iter().any(|t| t.1 == Tier::Folded), "{name}: the folded tier");
        eprintln!("STRUCTURE {name}: blocks {:?}, beats {}, tones {}, kept {}, folded {}", s.blocks, s.beats.len(), s.tones.len(), kept.len(), s.tiers.iter().filter(|t| t.1 == Tier::Folded).count());
    }
}

/// The step reads `Structure::beats` by node slot: on every scene, split or not, with tables and without, the model's
/// structure's beats are the slots of the nodes `node` and `point_node` give, in order (the split's product and
/// dressing slots among them).
#[test]
fn model_structure_beats_are_node_slots() {
    let mut split_seen = 0;
    for name in ["tweezer-beam", "travelling", "standing-1d", "PGC3D"] {
        let (scene, atom, tweezer) = if name == "PGC3D" { pgc3d() } else { let (s, a, t, _) = setup(name); (s, a, t) };
        let (mut model, _) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
        split_seen += model.split().split as usize;
        let (r, kappa) = ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]);
        let check = |model: &Model, what: &str| {
            let beats = &model.structure().beats;
            assert_eq!(beats, model.layout().beats.as_slice(), "{name}: the structure's beats against the layout's slots");
            for node in [model.node(r, kappa, 0.0, Making::default()).unwrap(), model.point_node(r, kappa, 0.0, Making::default()).unwrap()] {
                assert_eq!(node.beats(), beats.as_slice(), "{name} ({what}): the node's slots against the structure's beats");
                assert_eq!(node.slots(), beats.len());
            }
        };
        check(&model, "no tables");
        model.buy(&walked(1.0, 0.0)).expect("the purchase");
        check(&model, if model.tables().is_some() { "tables" } else { "no tables bought" });
    }
    assert!(split_seen > 0, "a split model among the scenes");
}

/// A reading is a bystander (`14_step.md` §9; AUDIT2_flow_measured §9.2): at one point the node made with the lift and
/// the node made without it carry the same generator, decay, jump elements, channels and deviation bit for bit -- the
/// lift adds no term to them, it only fills the lift -- on the table road and on the point fold, at points of
/// different terms, on a scene that splits and one that does not. The lift's tail at its own terms is the lifted node's
/// alone (`Node::lift_tail`, the reading's account: off the tables its tail and interpolation bound, on the point fold
/// the tweezer truncation's and the span's share), never in its deviation: zero without the lift.
#[test]
fn model_lift_leaves_the_node_unchanged() {
    let (mut tabled, mut tails, mut points) = (0, 0, 0);
    for name in ["tweezer-beam", "PGC3D"] {
        let (scene, atom, tweezer) = if name == "PGC3D" { pgc3d() } else { let (s, a, t, _) = setup(name); (s, a, t) };
        let (mut model, _) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
        model.buy(&walked(2.0, 0.0)).expect("the purchase");
        tabled += model.tables().is_some() as usize;
        let lifted = Making { lift: true, probes: crate::node::Probing::NONE };
        for (r, kappa, t) in [([0.0; 3], [0.0; 3], 0.0), ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5], 0.3), ([0.3, -0.2, 0.4], [6.0, 3.0, -4.0], 1.7)] {
            let same = |a: &Node, b: &Node, road: &str| {
                assert!(!b.lift.is_empty() && a.lift.is_empty(), "{name} {road}: the lift only with the lift");
                assert_eq!(a.elements, b.elements, "{name} {road} at {r:?}, {kappa:?}: the generator");
                assert_eq!(a.decay, b.decay, "{name} {road}: the decay");
                assert_eq!((&a.jump, &a.jump_grad), (&b.jump, &b.jump_grad), "{name} {road}: the jump elements");
                assert_eq!(a.deviation, b.deviation, "{name} {road}: the deviation");
                assert_eq!(a.lift_tail, 0.0, "{name} {road}: no lift, no tail");
                assert!(b.lift_tail.is_finite() && b.lift_tail >= 0.0, "{name} {road}: {}", b.lift_tail);
                assert_eq!(format!("{:?}", a.channels()), format!("{:?}", b.channels()), "{name} {road}: the channels");
            };
            let node = model.node(r, kappa, t, lifted).unwrap();
            same(&model.node(r, kappa, t, Making::default()).unwrap(), &node, "node");
            tails += (model.tables().is_some() && node.lift_tail > 0.0) as usize;
            let point = model.point_node(r, kappa, t, lifted).unwrap();
            same(&model.point_node(r, kappa, t, Making::default()).unwrap(), &point, "point fold");
            points += (point.lift_tail > 0.0) as usize;
        }
    }
    assert!(tabled > 0, "a scene with tables");
    assert!(tails > 0, "the tables' lifted nodes carry their lift's tail");
    assert!(points > 0, "the point fold's lifted nodes carry their lift's tail");
}

/// most (spec 13 §3.2, PLAN l.265), read in the pass that writes the node: on the written node before D12 it equals
/// its definition bit for bit -- per kind the root of the largest |z|² of the values and of the gradients over the generator
/// cells the tables (their places and conjugate places) and the directs write, over every jump element, over the lift
/// --, at points of different terms, on a scene that splits and one that does not.
#[test]
fn model_table_most_by_definition() {
    let mut seen = 0;
    crate::tables::keep_before_d12(true);
    for name in ["tweezer-beam", "PGC3D"] {
        let (scene, atom, tweezer) = if name == "PGC3D" { pgc3d() } else { let (s, a, t, _) = setup(name); (s, a, t) };
        let (mut model, _) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
        model.buy(&walked(2.0, 0.0)).expect("the purchase");
        if model.tables().is_none() {
            continue;
        }
        let fold = model.fold_plan().clone();
        for (r, kappa) in [([0.0; 3], [0.0; 3]), ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]), ([0.3, -0.2, 0.4], [6.0, 3.0, -4.0])] {
            for making in [Making::default(), Making { lift: true, probes: crate::node::Probing::NONE }] {
                drop(model.node(r, kappa, 0.0, making).unwrap());
                let Some((node, most)) = crate::tables::before_d12() else { continue };
                seen += 1;
                let (n2, slots) = (node.dimension() * node.dimension(), node.slots());
                let mut want = [[0.0f64; 2]; 3];
                let mut cell = |p: u32| {
                    if p == u32::MAX {
                        return;
                    }
                    let p = p as usize;
                    want[0][0] = want[0][0].max(node.elements[p].norm_sqr());
                    for i in 0..3 {
                        want[0][1] = want[0][1].max(node.elements[(1 + i) * slots * n2 + p].norm_sqr());
                    }
                };
                for t in fold.tables.iter().filter(|t| t.target == crate::fold::TableTarget::Generator) {
                    t.place.iter().chain(&t.conjugate_place).for_each(|&p| cell(p));
                }
                for d in fold.directs.iter().filter(|d| d.target == crate::fold::TableTarget::Generator) {
                    d.places.iter().for_each(|&p| cell(p));
                }
                for (v, g) in node.jump.iter().zip(&node.jump_grad) {
                    want[1][0] = want[1][0].max(v.norm_sqr());
                    for x in g {
                        want[1][1] = want[1][1].max(x.norm_sqr());
                    }
                }
                let q = node.lift.len() / 4;
                for (k, x) in node.lift.iter().enumerate() {
                    let i = usize::from(k >= q);
                    want[2][i] = want[2][i].max(x.norm_sqr());
                }
                let want = want.map(|k| k.map(f64::sqrt));
                assert_eq!(most, want, "{name} at {r:?}, {kappa:?}, {making:?}");
            }
        }
    }
    crate::tables::keep_before_d12(false);
    assert!(seen > 0, "a table node read");
}

/// The force probe's sign (17 §2.3, F_tot = −∂H − (i/2)Σ(L†∂L − ∂L†L), the Lindbladian's d⟨p⟩/dt): on the ground
/// states evenly filled, at rest and t = 0 (every slot), the travelling probe adds to the bare tweezer's Tr(ρ·F_tot) its
/// radiation pressure -- along its +k (+x), k_probe times the scattering rate it adds, Tr(ρ·ΣL†L), the absorbed
/// momentum of a plane wave --; and in the bare tweezer the conservative part −∂H points to the trap's centre from
/// either side across the beam.
#[test]
fn model_force_probe_signs() {
    let read = |name: &str, r: Vec3| -> (Vec3, f64, f64) {
        let (scene, atom, tweezer, _) = setup(name);
        let k_probe = scene.light().field.beams().iter().enumerate().filter(|(i, _)| *i != scene.light().trap_beam).map(|(_, b)| b.wave_number).fold(0.0, f64::max);
        let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
        let node = model.point_node(r, [0.0; 3], 0.0, Making { lift: false, probes: crate::node::Probing::ALL }).unwrap();
        let (n, slots) = (node.dimension(), node.slots());
        let probes = node.probes().expect("the probes");
        // Tr(ρ·X) summed over the slots, X per slot n × n back to back.
        let trace = |x: &[C64]| (0..slots).map(|k| (0..n).map(|g| x[k * n * n + g * n + g].re).sum::<f64>()).sum::<f64>() / n as f64;
        let decay: Vec<C64> = (0..slots).flat_map(|k| node.decay(k).to_vec()).collect();
        let force = std::array::from_fn(|a| trace(&probes.force[a]));
        (force, trace(&decay), k_probe)
    };
    let (bare, rate0, _) = read("tweezer", [0.0; 3]);
    let (with, rate1, k) = read("travelling", [0.0; 3]);
    let push = with[0] - bare[0];
    let want = k * (rate1 - rate0);
    eprintln!("FORCE probe's push {push:.6e} against k·ΔR {want:.6e} (bare {bare:?}, with {with:?})");
    assert!(push > 0.0, "the radiation pressure along +k (+x): {push:e}");
    assert!((push - want).abs() <= 1e-6 * want.abs(), "the absorbed momentum k per scattered photon: {push:e} against {want:e}");
    assert!(with[1].abs() <= 1e-12 * push && with[2].abs() <= 1e-12 * push, "along the beam: {with:?}");
    for side in [1.0, -1.0] {
        let (f, _, _) = read("tweezer", [0.0, 0.3 * side, 0.0]);
        assert!(f[1] * side < 0.0, "towards the trap's centre: {f:?}");
    }
}

/// `Node::gradient_moment` against the probes' `gradient` composed at the slots' phases and read on the state: equal
/// to rounding (relative 1e-12) on PGC 3D's all-ground node (split) and the tweezer-beam's, at a time with every slot's
/// phase turned and an arbitrary state.
#[test]
fn model_gradient_moment_is_the_probes() {
    for name in ["tweezer-beam", "PGC3D"] {
        let (scene, atom, tweezer) = if name == "PGC3D" { pgc3d() } else { let (s, a, t, _) = setup(name); (s, a, t) };
        let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
        let node = model.point_node([0.05, 0.01, -0.02], [1.0, -1.0, 0.5], 0.3, Making { lift: false, probes: crate::node::Probing::ALL }).unwrap();
        let n = node.dimension();
        let phases: Vec<C64> = node.beats().iter().map(|b| C64::cis(-b.value * 0.3)).collect();
        let x: Vec<C64> = (0..n).map(|i| C64::new(0.3 + 0.1 * i as f64, -0.2 + 0.05 * (i % 3) as f64)).collect();
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let probes = node.probes().unwrap();
        let (got, _) = node.gradient_moment(&phases, &x);
        let mut largest = 0.0f64;
        let mut want = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let part = &probes.gradient[crate::node::tensor_index(a, b)];
                let mut v = C64::ZERO;
                for (k, ph) in phases.iter().enumerate() {
                    for i in 0..n {
                        for j in 0..n {
                            v += x[i].conj() * part[k * n * n + i * n + j] * x[j] * *ph;
                        }
                    }
                }
                want[a][b] = v.re / norm;
                largest = largest.max(want[a][b].abs());
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                assert!((got[a][b] - want[a][b]).abs() <= 1e-12 * largest, "{name} ({a},{b}): {} against {}", got[a][b], want[a][b]);
            }
        }
        eprintln!("MOMENT {name}: {got:?}");
    }
}

/// `Node::force_moment` against the probes' `force` composed at the slots' phases and read on the state: equal to
/// rounding (relative 1e-12 of the largest component) on PGC 3D's explicit model (the ground states and its largest
/// excited cluster) and tweezer-beam's all-ground one, at a time with every slot's phase turned and an arbitrary state.
#[test]
fn model_force_moment_is_the_probes() {
    for name in ["tweezer-beam", "PGC3D"] {
        let (scene, atom, tweezer) = if name == "PGC3D" { pgc3d() } else { let (s, a, t, _) = setup(name); (s, a, t) };
        let p = if name == "PGC3D" {
            let cluster = atom.clusters.iter().max_by_key(|c| c.states.len()).unwrap().clone();
            let mut states: Vec<usize> = (0..GROUND).chain(cluster.states.iter().copied()).collect();
            states.sort_unstable();
            states.dedup();
            Retained { states }
        } else {
            ground()
        };
        let (model, _) = Model::build(scene, atom, tweezer, p, None, 100.0, &|_, _| 10.0).expect("the model");
        let node = model.point_node([0.05, 0.01, -0.02], [1.0, -1.0, 0.5], 0.3, Making { lift: false, probes: crate::node::Probing::ALL }).unwrap();
        let n = node.dimension();
        let phases: Vec<C64> = node.beats().iter().map(|b| C64::cis(-b.value * 0.3)).collect();
        let x: Vec<C64> = (0..n).map(|i| C64::new(0.3 + 0.1 * i as f64, -0.2 + 0.05 * (i % 3) as f64)).collect();
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let probes = node.probes().unwrap();
        let (got, _) = node.force_moment(&phases, &x);
        let want: [f64; 3] = std::array::from_fn(|a| {
            let mut v = C64::ZERO;
            for (k, ph) in phases.iter().enumerate() {
                for i in 0..n {
                    for j in 0..n {
                        v += x[i].conj() * probes.force[a][k * n * n + i * n + j] * x[j] * *ph;
                    }
                }
            }
            v.re / norm
        });
        let largest = want.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let worst = (0..3).map(|a| (got[a] - want[a]).abs() / largest).fold(0.0, f64::max);
        eprintln!("FORCE MOMENT {name} (n {n}): {got:?} against {want:?}, largest relative difference {worst:.2e}");
        assert!(worst <= 1e-12, "{name}: {got:?} against {want:?}");
    }
}

/// The probes part by part (`Probing`, 【判定 第十二轮】): a node made with some parts holds those, bit for bit the
/// ones a node made with all of them holds, and the others empty; with none, no probes.
#[test]
fn model_probes_part_by_part() {
    use crate::node::Probing;
    let (scene, atom, tweezer, _) = setup("tweezer-beam");
    let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 100.0, &|_, _| 10.0).expect("the model");
    let at = |probes: Probing| model.point_node([0.05, 0.01, -0.02], [1.0, -1.0, 0.5], 0.3, Making { lift: false, probes }).unwrap();
    let all = at(Probing::ALL);
    let full = all.probes().unwrap().clone();
    assert!(full.force.iter().chain(&full.gradient).chain(&full.emission).all(|v| !v.is_empty()));
    for parts in [Probing::FORCE, Probing { force: false, gradient: true, emission: false }, Probing { force: false, gradient: false, emission: true }, Probing { force: false, gradient: true, emission: true }] {
        let node = at(parts);
        assert_eq!(node.probing(), parts);
        let p = node.probes().unwrap();
        for (made, (got, want)) in [(parts.force, (&p.force[..], &full.force[..])), (parts.gradient, (&p.gradient[..], &full.gradient[..])), (parts.emission, (&p.emission[..], &full.emission[..]))] {
            for (g, w) in got.iter().zip(want) {
                if made {
                    assert_eq!(g, w, "{parts:?}: a part made as with all");
                } else {
                    assert!(g.is_empty(), "{parts:?}: a part not asked is empty");
                }
            }
        }
        assert_eq!(node.generator(0), all.generator(0));
        assert_eq!(node.decay(0), all.decay(0));
    }
    assert!(at(Probing::NONE).probes().is_none());
}


/// The table node's ΔG bound before the shared atoms (round 12, item 5): PGC 3D's model plan, per block the outside
/// atoms' Frobenius norms summed with key zero (what `Residuals::of` took) and with a nonzero key (what it left out).
/// Ignored: a look.
#[test]
#[ignore]
fn model_residual_atoms_by_key() {
    let (scene, atom, tweezer) = pgc3d();
    let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 3.0, &|_, _| 0.0).unwrap();
    let plan = model.fold_plan();
    let res = plan.residual_atoms();
    for (x, norms) in res.blocks.iter().enumerate() {
        let (mut zero, mut other, mut powers) = (0.0, 0.0, 0.0);
        let (mut nz, mut no) = (0, 0);
        for (i, &a) in res.atoms.iter().enumerate() {
            let at = &plan.atoms.atoms[a];
            let rest = plan.atoms.rest[at.factor as usize].abs();
            let w = (1.0 + rest) * norms[i];
            match at.kind {
                crate::fold::AtomKind::Outside { .. } if at.key.iter().all(|&c| c == 0) => {
                    zero += w;
                    nz += 1;
                }
                crate::fold::AtomKind::Outside { .. } => {
                    other += w;
                    no += 1;
                }
                _ => powers += norms[i],
            }
        }
        eprintln!("RESIDUAL block {x} (d {}): key zero {nz} atoms Σ(1+|rest|)‖O‖ {zero:.3e}; nonzero key {no} atoms {other:.3e}; powers Σ‖T_j‖ {powers:.3e}", plan.blocks[x].states.len());
    }
}

/// PGC 3D's real scout (AUDIT2 node §5.2 input 乙: rms momentum (60.83, 41.19, 53.13) /µm, least s 0.7315117365): the
/// tables bought -- their pieces and bounds, their size, the purchase's time -- and their nodes against the point fold
/// (each point decomposed in full), the same with the least s's seventh digit changed. A measurement (run by name,
/// `--release`).
#[test]
#[ignore = "a measurement: run by name with --release"]
fn model_purchase_pgc3d_scout() {
    use std::time::Instant;
    let (scene, atom, tweezer) = pgc3d();
    let (base, _) = Model::build(scene, atom, tweezer, ground(), None, 1000.0, &|_, _| 0.0).unwrap();
    for least in [0.7315117365, 0.731512] {
        let mut model = base.clone();
        let nodes = 11 * 1070;
        let rms = [60.83f64, 41.19, 53.13];
        let walked = Walked { sum_k2: rms.map(|k| k * k * nodes as f64), nodes, least_s: least };
        let t = Instant::now();
        model.buy(&walked).unwrap();
        let bought = t.elapsed().as_secs_f64();
        let tables = model.tables().expect("tables");
        let bytes: usize = tables.segments.iter().map(|s| s.coef.len() * 8).sum();
        eprintln!("SCOUT least {least}: {} pieces, held {}, pair {:?}, shares {:?}, {:.3} MB, bought in {bought:.3} s", tables.pieces.len(), tables.held, tables.pair, tables.share, bytes as f64 / 1e6);
        for p in &tables.pieces {
            eprintln!("SCOUT   piece [{:.6}, {:.6}] m {} worst [{:.2e}, {:.2e}] void {}", p.range[0], p.range[1], p.m, p.worst[0], p.worst[1], p.void);
        }
        // Nodes on the walk's ranges: s from least to 1 (r across the tweezer), κ at the rms.
        drop(model.node([0.0; 3], [0.0; 3], 0.0, Making::default()).unwrap());
        let (mut worst, mut dev, mut count, mut time) = ([0.0f64; 2], [0.0f64; 2], 0usize, 0.0f64);
        for i in 0..60 {
            let f = i as f64 / 60.0;
            let r = [0.25 * (f * 7.0).sin(), 0.25 * (f * 5.0).cos(), 0.6 * (f * 3.0).sin()];
            let kappa = [rms[0] * (f * 11.0).cos(), rms[1] * (f * 13.0).sin(), rms[2] * (f * 17.0).cos()];
            let t = Instant::now();
            let node = model.node(r, kappa, 0.0, Making::default()).unwrap();
            time += t.elapsed().as_secs_f64();
            let exact = model.point_node(r, kappa, 0.0, Making::default()).unwrap();
            let sn2 = node.slots() * node.dimension() * node.dimension();
            let class = |a: &[C64], b: &[C64]| {
                let m = b.iter().map(|z| z.abs()).fold(0.0, f64::max);
                if m > 0.0 { a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / m } else { 0.0 }
            };
            worst[0] = worst[0].max(class(&node.elements[..sn2], &exact.elements[..sn2])).max(class(&node.jump, &exact.jump));
            worst[1] = worst[1].max(class(&node.elements[sn2..], &exact.elements[sn2..]));
            dev[0] += node.deviation()[0];
            dev[1] += node.deviation()[1];
            count += 1;
        }
        // The lift's account on the shown rows' nodes: its tail and interpolation bound off the tables, the point fold's
        // tweezer truncation and span share, absolute, against the lift's largest element.
        let lifted = Making { lift: true, probes: crate::node::Probing::NONE };
        let (mut on, mut off) = ([0.0f64; 2], [0.0f64; 2]);
        for i in 0..20 {
            let f = i as f64 / 20.0;
            let r = [0.25 * (f * 7.0).sin(), 0.25 * (f * 5.0).cos(), 0.6 * (f * 3.0).sin()];
            let kappa = [rms[0] * (f * 11.0).cos(), rms[1] * (f * 13.0).sin(), rms[2] * (f * 17.0).cos()];
            for (acc, node) in [(&mut on, model.node(r, kappa, 0.0, lifted).unwrap()), (&mut off, model.point_node(r, kappa, 0.0, lifted).unwrap())] {
                let q = node.lift.len() / 4;
                let most = node.lift[..q].iter().map(|z| z.abs()).fold(0.0, f64::max);
                acc[0] = acc[0].max(node.lift_tail());
                acc[1] = acc[1].max(node.lift_tail() / most);
            }
        }
        eprintln!("SCOUT   the lift's account: off the tables largest {:.2e} ({:.2e} of the lift's largest), the point fold {:.2e} ({:.2e})", on[0], on[1], off[0], off[1]);
        eprintln!("SCOUT   table node against the point fold: values {:.2e}, gradients {:.2e}; deviation mean [{:.2e}, {:.2e}]; {:.1} µs a node (with the first use); record {:?}", worst[0], worst[1], dev[0] / count as f64, dev[1] / count as f64, time / count as f64 * 1e6, tables.record());
    }
}

/// PGC 3D's real scout (AUDIT2 node §5.2 乙) with the least s as found and with its seventh digit changed: the tables
/// bought have the same pieces, each one's bounds within a tenth of the other's -- the bounds read off the samples'
/// decomposition by clusters do not move with the rounding (AUDIT2 node §5.3, E21).
#[test]
fn model_table_bounds_hold_under_rounding() {
    let (scene, atom, tweezer) = pgc3d();
    let (base, _) = Model::build(scene, atom, tweezer, ground(), None, 1000.0, &|_, _| 0.0).unwrap();
    let rms = [60.83f64, 41.19, 53.13];
    let bought = |least: f64| {
        let mut model = base.clone();
        model.buy(&Walked { sum_k2: rms.map(|k| k * k * 11770.0), nodes: 11770, least_s: least }).unwrap();
        model.tables().expect("tables").pieces.iter().map(|p| (p.range, p.worst)).collect::<Vec<_>>()
    };
    let (a, b) = (bought(0.7315117365), bought(0.731512));
    assert_eq!(a.len(), b.len(), "the pieces: {a:?} against {b:?}");
    assert!(a.len() > 1, "the scout's range is laid in more than one piece: {a:?}");
    for (x, y) in a.iter().zip(&b) {
        assert!((x.0[1] - y.0[1]).abs() <= 1e-5, "the pieces' ends: {x:?} against {y:?}");
        for k in 0..2 {
            assert!((x.1[k] - y.1[k]).abs() <= 0.1 * x.1[k].max(y.1[k]), "the bounds: {x:?} against {y:?}");
        }
    }
}

/// The pieces' bounds fall as they are halved (E21, D10): on PGC 3D's real scout, a piece of its range and its halves,
/// the halves' worst bounds below the whole's, three halvings down.
#[test]
fn model_table_bounds_fall_by_halving() {
    let (scene, atom, tweezer) = pgc3d();
    let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 1000.0, &|_, _| 0.0).unwrap();
    let rms = [60.83f64, 41.19, 53.13];
    let walked = Walked { sum_k2: rms.map(|k| k * k * 11770.0), nodes: 11770, least_s: 0.7315117365 };
    let (mut a, b) = (0.7315117365, 1.0);
    for _ in 0..3 {
        let [whole, left, right] = model.with_side(|side| crate::tables::halved_bounds(side, &walked, a, b, 2)).unwrap();
        eprintln!("HALVED [{a:.6}, {b}]: {whole:?} -> {left:?}, {right:?}");
        for k in 0..2 {
            assert!(left[k] < whole[k] && right[k] < whole[k], "[{a}, {b}] class {k}: {whole:?} -> {left:?}, {right:?}");
        }
        a = 0.5 * (a + b);
    }
}


/// X's bound over the reach (`FoldPlan::member_spread_bound`, the table nodes' x_W input once per model, E18) holds the
/// spread at every κ of the reach: PGC 3D's, at κ_esc along the axes and the beams and at points inside.
#[test]
fn model_member_spread_bound_holds() {
    let (scene, atom, tweezer) = pgc3d();
    let (model, _) = Model::build(scene, atom, tweezer, ground(), None, 1000.0, &|_, _| 0.0).unwrap();
    let plan = model.fold_plan();
    let k = model.kinematics.kappa_escape;
    let bound = plan.member_spread_bound(k);
    let mut most = 0.0f64;
    for i in 0..64 {
        let f = i as f64 / 64.0;
        let dir = [(f * 7.0).sin(), (f * 11.0).cos(), (f * 5.0).sin()];
        let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        for scale in [0.25, 1.0] {
            let kappa = dir.map(|x| x / n * k * scale);
            for e in 0..plan.jump_elements.len() {
                most = most.max(plan.member_spread(e, &kappa));
            }
        }
    }
    eprintln!("SPREAD bound {bound:.3e} against the largest found {most:.3e} (κ_esc {k:.1})");
    assert!(bound.is_finite() && bound >= most, "{bound} against {most}");
}
