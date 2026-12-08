use motion_core::larger;
use super::*;
use motion_atom::{testing, Atom, Scene};
use motion_model::{Retained, Tweezer};
use std::sync::Arc;

/// The all-ground model of a named test scene (G: every ground state), built as the solve builds G, no tables
/// bought.
fn model(name: &str) -> Model {
    let request = testing::scene(name);
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let p = Retained { states: (0..GROUND).collect() };
    Model::build(scene, atom, tweezer, p, 2.0).unwrap().0
}

fn trajectory() -> Trajectory {
    Trajectory {
        start: Start { trajectory: 3, state: 4, r: [0.05, -0.02, 0.1], kappa: [1.0, -2.0, 0.5] },
        seed: 17,
        lattice: 0.4,
        end: 2.0,
    }
}

fn windows() -> Reads {
    Reads { windows: vec![Window { at: 1.0, axis: 0, lower: 0.5, upper: 1.5, degree: 3 }] }
}

#[test]
fn two_runs_are_bit_for_bit_the_same() {
    let model = model("tweezer-beam");
    let (a, b) = (trajectory().run(&model, 0.1, &[0.35, 1.0, 2.0], &windows()), trajectory().run(&model, 0.1, &[0.35, 1.0, 2.0], &windows()));
    assert_eq!(a, b);
    assert_eq!(a.readings.len(), 3);
}

/// A reading is a bystander (`14_step.md` §9; AUDIT2_flow_measured §9.2): the same trajectory read at more times, with
/// more windows, is the same trajectory bit for bit -- its jumps, deviation, walked nodes, fate, steps, and its readings
/// (position, momentum, rows) and windows at the times both read, the end among them (the windows are the running sums'
/// differences, the same whatever else the table holds) -- on point folds and on tables.
#[test]
fn the_readings_change_no_trajectory() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, 30.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 40.0 * tau;
    let trajectory = Trajectory { start: Start { trajectory: 3, state: 4, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end };
    let few = [5.0, 10.0, end];
    let mut many: Vec<f64> = (1..80).map(|m| m as f64 * 0.25).filter(|&t| t < end).chain(few).collect();
    many.sort_by(f64::total_cmp);
    many.dedup();
    let table = |at: &[f64]| Reads { windows: at.iter().flat_map(|&t| (0..3).map(move |axis| Window { at: t, axis, lower: (t - 2.0).max(0.0), upper: (t + 2.0).min(end), degree: 5 })).collect() };
    for tabled in [false, true] {
        if tabled {
            let first = trajectory.run(&model, tau, &[end], &Reads::default());
            model.buy(&first.walked).unwrap();
        }
        let a = trajectory.run(&model, tau, &few, &table(&few));
        let b = trajectory.run(&model, tau, &many, &table(&many));
        assert!(a.jumps > 0, "jumps to read through");
        assert_eq!((a.jumps, a.photon_k2, a.photons, a.deviation, &a.walked, &a.fate, a.steps), (b.jumps, b.photon_k2, b.photons, b.deviation, &b.walked, &b.fate, b.steps));
        // The photons per line (`Reading::photons`): all of this D2 scene's light on 780 nm, none on 795 nm, the
        // tweezer's scattered light on neither; a reading's count never falls, and the last reading's (at the end of
        // a held run) is the run's.
        assert!(a.photons[0] > 0 && a.photons[1] == 0 && a.photons[0] <= a.jumps, "{:?} of {} jumps", a.photons, a.jumps);
        assert!(b.readings.windows(2).all(|w| w[0].photons[0] <= w[1].photons[0]));
        if a.fate == Fate::Held {
            assert_eq!(a.readings.last().unwrap().photons, a.photons);
        }
        for r in &a.readings {
            let other = b.readings.iter().find(|x| x.t == r.t).expect("read at both");
            assert_eq!(r, other, "tabled {tabled}: the reading at {}", r.t);
        }
    }
}

/// A native request of the old engine's reference folder (`motion-solve/refs/requests`), read as the old stepcost reads it.
fn native(file: &str) -> motion_atom::Request {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion-solve/refs/requests").join(file);
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    line["options"]["device"] = serde_json::json!("cpu");
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    motion_atom::Request::from_native(&line).unwrap()
}

#[test]
fn every_stop_on_a_step_end_has_its_reading() {
    // τ = 1/24 µs (no binary fraction): the stops m·2τ computed apart from the steps' accumulated time.
    let model = model("tweezer-beam");
    let tau = 1.0 / 24.0;
    let stops: Vec<f64> = (1..=24).map(|m| (2 * m) as f64 / 24.0).collect();
    let outcome = trajectory().run(&model, tau, &stops, &Reads::default());
    assert_eq!(outcome.fate, Fate::Held);
    let times: Vec<f64> = outcome.readings.iter().map(|r| r.t).collect();
    assert_eq!(times, stops);
}

#[test]
fn the_least_intensity_is_the_walked_nodes_least() {
    let model = model("tweezer-beam");
    let start = trajectory().start;
    let outcome = trajectory().run(&model, 0.1, &[2.0], &Reads::default());
    let (at_start, _) = model.scene().light().intensity_share(&start.r);
    let least = outcome.walked.least_s;
    assert!(least > 0.0 && least <= 1.0, "{least}");
    // The first node is a half step from the start: the least is near the start's share or below it.
    assert!(least <= at_start + 0.05, "{least} {at_start}");
}

#[test]
fn the_walked_range_sums_every_node_s_momentum() {
    let model = model("tweezer-beam");
    let outcome = trajectory().run(&model, 0.1, &[2.0], &Reads::default());
    // An all-ground model: one node a step.
    assert_eq!(outcome.walked.nodes, outcome.steps);
    let k2 = outcome.walked.sum_k2;
    assert!(k2.iter().all(|k| k.is_finite() && *k >= 0.0) && k2.iter().sum::<f64>() > 0.0);
}

/// The diffusion's one pass on the jump elements (`noise::diffusion`) is the gathered channels' (each channel's L and
/// ∂_iL summed dense from the components on their phases, dressed dense L(1 − S)P_b and its gradient, a channel per
/// class, axis and part, then applied): on PGC3D's
/// all-ground model (split) at two points and phases, with the jumps carrying none of
/// the absorption (absorbed 0, so the rate is the whole second moment and the drift the whole mean), the second moment
/// and the drift within 1e-13 of the largest entry (the summing order only).
#[test]
fn the_diffusion_s_one_pass_is_the_gathered_channels() {
    use crate::noise::diffusion;
    use crate::step::Context;
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let (model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, 2.0).unwrap();
    let ctx = Context::of(&model, 1, 3, 4);
    let split = model.split();
    assert!(split.split, "the split model's parts too");
    let classes: Vec<motion_model::Class> = model.classes().iter().map(|c| motion_model::Class { absorbed: 0.0, ..c.clone() }).collect();
    for (r, kappa, t) in [([0.05, -0.02, 0.1], [1.0, -2.0, 0.5], 0.3), ([-0.3, 0.2, 0.15], [40.0, 12.0, -25.0], 1.1)] {
        let node = model.node(r, kappa, t, motion_model::Making::default()).unwrap();
        let n = node.dimension();
        let phases: Vec<C64> = node.beats().iter().map(|b| C64::cis(-b.value * 0.37 * t)).collect();
        let x: Vec<C64> = (0..n).map(|a| C64::new(0.3 + 0.1 * a as f64, -0.05 * a as f64)).collect();
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let side = ctx.state_channels.as_ref().zip(node.split_s()).map(|(c, s)| (c, s.0, s.1));
        let (rate, drift, _) = diffusion(&ctx.channels, node.jumps(), &phases, &classes, &x, side);
        // the reference: A = 1 − S and ∂_iA = −∂_iS dense at the phases; per channel (class, axis) its matrices L and
        // ∂_iL gathered dense from the components on their slots' phases; per part b, u = L·A·P_b x and
        // ∂_iu = (∂_iL·A + L·∂_iA)·P_b x
        let (sv, sg) = node.split_s().expect("a split model's node carries S");
        let mut a_of: Vec<[C64; 4]> = (0..n * n).map(|p| [if p / n == p % n { C64::ONE } else { C64::ZERO }, C64::ZERO, C64::ZERO, C64::ZERO]).collect();
        let mut e = 0;
        for (k, cells) in &split.layout.folded {
            for &(r, c) in cells {
                let (f, cell) = (phases[*k as usize], &mut a_of[r as usize * n + c as usize]);
                cell[0] -= f * sv[e];
                for i in 0..3 {
                    cell[1 + i] -= f * sg[e][i];
                }
                e += 1;
            }
        }
        let mut channels: Vec<((usize, u8), Vec<[C64; 4]>)> = Vec::new();
        for (class, cl) in model.layout().classes.iter().enumerate() {
            for k in 0..cl.components.len() {
                let (c, values, gradients) = node.component(class, k);
                let f = phases[c.slot as usize];
                let key = (class, c.axis);
                let at = match channels.iter().position(|o| o.0 == key) {
                    Some(i) => i,
                    None => {
                        channels.push((key, vec![[C64::ZERO; 4]; n * n]));
                        channels.len() - 1
                    }
                };
                for (e, &(b, a)) in c.entries.iter().enumerate() {
                    let v = &mut channels[at].1[b as usize * n + a as usize];
                    v[0] += f * values[e];
                    for i in 0..3 {
                        v[1 + i] += f * gradients[e][i];
                    }
                }
            }
        }
        let parts = 1 + (0..n).filter_map(|a| split.part_of(a)).max().unwrap();
        let apply = |m: &[[C64; 4]], w: usize, v: &[C64]| -> Vec<C64> { (0..n).map(|b| (0..n).fold(C64::ZERO, |s, a| s + m[b * n + a][w] * v[a])).collect() };
        let (mut c2, mut m) = ([[0.0f64; 3]; 3], [0.0f64; 3]);
        for (_, l) in &channels {
            for part in 0..parts {
                let xb: Vec<C64> = (0..n).map(|a| if split.part_of(a) == Some(part) { x[a] } else { C64::ZERO }).collect();
                let y = apply(&a_of, 0, &xb);
                let mut u = vec![apply(l, 0, &y)];
                for i in 0..3 {
                    let (first, second) = (apply(l, 1 + i, &y), apply(l, 0, &apply(&a_of, 1 + i, &xb)));
                    u.push(first.iter().zip(&second).map(|(p, q)| *p + *q).collect());
                }
                for p in 0..n {
                    for i in 0..3 {
                        m[i] += (u[0][p].conj() * u[1 + i][p]).im / norm;
                        for j in 0..3 {
                            c2[i][j] += (u[1 + i][p].conj() * u[1 + j][p]).re / norm;
                        }
                    }
                }
            }
        }
        // the node's decay is Σ_b P_b·A†(Σ L†L)A·P_b of the same dense matrices (one slot: the phases are 1)
        assert_eq!(node.beats().len(), 1, "PGC3D's all-ground model has the rest slot alone");
        let mut g = vec![C64::ZERO; n * n];
        for (_, l) in &channels {
            for b in 0..n {
                for a1 in 0..n {
                    for a2 in 0..n {
                        g[a1 * n + a2] += l[b * n + a1][0].conj() * l[b * n + a2][0];
                    }
                }
            }
        }
        let most = g.iter().map(|z| z.abs()).fold(0.0, larger);
        let mut dressed = 0.0f64;
        for a1 in 0..n {
            for a2 in 0..n {
                let mut want = C64::ZERO;
                if split.part_of(a1) == split.part_of(a2) {
                    for r in 0..n {
                        for c in 0..n {
                            want += a_of[r * n + a1][0].conj() * g[r * n + c] * a_of[c * n + a2][0];
                        }
                    }
                }
                let got = node.decay(0)[a1 * n + a2];
                assert!((got - want).abs() <= 1e-12 * most, "decay ({a1}, {a2}): {got:?} against {want:?}");
                dressed = dressed.max((want - if split.part_of(a1) == split.part_of(a2) { g[a1 * n + a2] } else { C64::ZERO }).abs());
            }
        }
        assert!(dressed > 1e-9 * most, "S changes the decay here: the comparison reads it");
        let size = c2.iter().flatten().chain(&m).map(|v| v.abs()).fold(0.0, larger);
        assert!(size > 0.0);
        for i in 0..3 {
            assert!((drift[i] - m[i]).abs() <= 1e-13 * size, "drift {i}: {} against {}", drift[i], m[i]);
            for j in 0..3 {
                assert!((rate[i][j] - c2[i][j]).abs() <= 1e-13 * size, "rate {i}{j}: {} against {}", rate[i][j], c2[i][j]);
            }
        }
    }
}

/// PGC3D's all-ground model per step on the tables: a 446-step trajectory at τ = 0.474 µs, the tables bought on its
/// walked range, run fifteen times, the least time a step (a measurement, ignored; run by name pinned to one core).
#[test]
#[ignore = "timing: run by name"]
fn time_pgc3d_step() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, 210.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 446.0 * tau;
    let trajectory = Trajectory { start: Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end };
    let first = trajectory.run(&model, tau, &[end], &Reads::default());
    model.buy(&first.walked).unwrap();
    let mut least = f64::INFINITY;
    for _ in 0..15 {
        let t = std::time::Instant::now();
        let outcome = trajectory.run(&model, tau, &[end], &Reads::default());
        least = least.min(t.elapsed().as_secs_f64() / outcome.steps as f64);
    }
    eprintln!("tables: least {:.1} µs a step over fifteen runs", least * 1e6);
}

/// A window's values are the running sums' differences (`windows.rs`): the same window read on a table whose grid is
/// coarser (a longer window on the axis beside it, so another origin and scale) gives the same integrals -- ∫1, ∫κ, ∫κ²
/// to the bit (no grid in them), and its moments, taken to the window's own centre and half width, to the round-off.
#[test]
fn a_window_is_the_same_whatever_grid_its_sums_are_kept_on() {
    let model = model("tweezer-beam");
    let w = Window { at: 1.0, axis: 0, lower: 0.5, upper: 1.5, degree: 6 };
    let alone = trajectory().run(&model, 0.1, &[1.0, 2.0], &Reads { windows: vec![w.clone()] });
    let wide = Window { at: 2.0, axis: 0, lower: 0.2, upper: 2.0, degree: 6 };
    let beside = trajectory().run(&model, 0.1, &[1.0, 2.0], &Reads { windows: vec![w.clone(), wide] });
    let (a, b) = (alone.readings[0].windows[0].clone().unwrap(), beside.readings[0].windows[0].clone().unwrap());
    assert_eq!((a.one, a.kappa, a.kappa2), (b.one, b.kappa, b.kappa2));
    assert!(a.scale != b.scale, "two grids");
    // ∫κ·((t − c)/h)^j dt from ∫κ·((t − o)/s)^k dt: (t − c)/h = (s/h)·y + (o − c)/h.
    let centred = |x: &motion_stats::AxisWindow| -> Vec<f64> {
        let (c, h) = (0.5 * (w.lower + w.upper), 0.5 * (w.upper - w.lower));
        let (alpha, beta) = (x.scale / h, (x.origin - c) / h);
        (0..x.moments.len())
            .map(|j| {
                let mut binomial = 1.0;
                let mut sum = 0.0;
                for k in 0..=j {
                    sum += binomial * alpha.powi(k as i32) * beta.powi((j - k) as i32) * x.moments[k];
                    binomial *= (j - k) as f64 / (k + 1) as f64;
                }
                sum
            })
            .collect()
    };
    let (ca, cb) = (centred(&a), centred(&b));
    let scale = ca.iter().map(|x| x.abs()).fold(0.0, larger);
    for (x, y) in ca.iter().zip(&cb) {
        assert!((x - y).abs() <= 1e-12 * scale, "{ca:?} against {cb:?}");
    }
}

/// PGC3D's all-ground model on the tables, one thread: the same 446-step trajectory as `time_pgc3d_step` with no
/// reading, and read at every step end (each step then makes its lift node apart), the least of five runs a
/// step -- the lift's cost on a reading step (a measurement, ignored; run by name pinned to one core).
#[test]
#[ignore = "timing: run by name"]
fn time_reading_steps() {
    let request = native("PGC3D_1ms.json");
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, 210.0).unwrap();
    let tau = 0.4741346189956611;
    let end = 446.0 * tau;
    let trajectory = Trajectory { start: Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end };
    let first = trajectory.run(&model, tau, &[end], &Reads::default());
    model.buy(&first.walked).unwrap();
    let every: Vec<f64> = (1..=446).map(|k| k as f64 * tau).collect();
    for (what, stops) in [("no reading", vec![end]), ("a reading every step", every)] {
        let mut least = f64::INFINITY;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let outcome = trajectory.run(&model, tau, &stops, &Reads::default());
            least = least.min(t.elapsed().as_secs_f64() / outcome.steps as f64);
        }
        eprintln!("tables, {what}: least {:.2} µs a step over five runs", least * 1e6);
    }
}
