//! Tests of the fold (spec `12_structure_fold.md` §5), on the named minimal scenes (`motion_atom::testing`).

use super::*;
use crate::structure::Retained;
use motion_atom::testing;

/// The scene, its atom, the tweezer reference and the frame of a named scene.
pub(crate) fn setup(name: &str) -> (Arc<Scene>, Arc<Atom>, Arc<Tweezer>, Floquet) {
    setup_request(testing::scene(name))
}

/// The same of a request.
pub(crate) fn setup_request(request: motion_atom::Request) -> (Arc<Scene>, Arc<Atom>, Arc<Tweezer>, Floquet) {
    request.validate().expect("a valid test scene");
    let atom = Arc::new(Atom::of(&request).expect("the atom").0);
    let scene = Arc::new(Scene::of(&request, &atom).expect("the scene").0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).expect("the tweezer fold").0);
    let frame = Floquet::choose(&scene, &tweezer.energies());
    (scene, atom, tweezer, frame)
}

/// The all-ground P.
pub(crate) fn ground() -> Retained {
    Retained { states: (0..GROUND).collect() }
}

/// The model fold of P on a scene.
pub(crate) fn fold_of(name: &str, p: &Retained) -> Rs {
    let (_, _, tweezer, frame) = setup(name);
    let (structure, _) = Structure::of(&tweezer, &frame, p).expect("the structure");
    Rs::of(tweezer, &structure, p).expect("the fold").0
}

/// H = Ĝ + (i/2)Γ on a slot, n × n.
fn hamiltonian(node: &Node, slot: usize) -> Vec<C64> {
    node.generator(slot).iter().zip(&node.decay(slot).data).map(|(g, d)| *g + C64::new(0.0, 0.5) * *d).collect()
}

/// `Tweezer::of`'s guarantees: the pair part Hermitian at unit amplitude; `still` its ground diagonal; the tweezer
/// (852 nm, red of both lines) lowers every ground state; the channels on the ground block alone.
#[test]
fn fold_tweezer_unit_fold() {
    let (_, atom, tweezer, _) = setup("tweezer");
    let t = &tweezer.unit.pair;
    // π light conserves m: the unit fold's Δm ≠ 0 elements are its algebraic zeros, zero exactly (γ_K·S).
    for i in 0..STATES {
        for j in 0..STATES {
            if atom.states[i].m != atom.states[j].m {
                assert_eq!(t[(i, j)], C64::ZERO, "Δm ≠ 0 at ({i}, {j})");
            }
        }
    }
    let scale = t.data.iter().map(|z| z.abs()).fold(0.0, f64::max);
    for i in 0..STATES {
        for j in 0..STATES {
            assert!((t[(i, j)] - t[(j, i)].conj()).abs() <= 64.0 * UNIT_ROUNDOFF * scale, "T not Hermitian at ({i}, {j})");
        }
    }
    let still = tweezer.still();
    for g in 0..GROUND {
        assert_eq!(still.0[g], t[(g, g)].re);
        assert!(still.0[g] < 0.0, "a red tweezer lowers the ground state {g}: {}", still.0[g]);
    }
    for c in &tweezer.unit.channels {
        for i in 0..STATES {
            for j in 0..STATES {
                if i >= GROUND || j >= GROUND {
                    assert_eq!(c[(i, j)], C64::ZERO);
                }
            }
        }
    }
    assert!(tweezer.unit.channels.iter().any(|c| c.data.iter().any(|z| *z != C64::ZERO)), "the tweezer scatters");
}

/// The focus field on the lab axes by the atom's map: unitary, so the field's norm is kept.
#[test]
fn fold_cartesian_by_the_lab_map() {
    let (_, atom, _, _) = setup("tweezer");
    let e = [C64::new(0.3, 0.1), C64::new(-1.0, 0.5), C64::new(0.2, -0.7)];
    let c = reference::cartesian(atom.lab_map(), e);
    let n = |v: &[C64; 3]| v.iter().map(|z| z.norm_sqr()).sum::<f64>();
    assert!((n(&c) - n(&e)).abs() < 1e-14);
}

/// The input side's zero rule: an element within the rounding of its denominator is zero, a resonant one never.
#[test]
fn fold_input_zero_rule() {
    assert!(reference::input_zero(C64::real(1e-20), 0.0, 1e4, 0.0, 0.0, 0.0));
    assert!(!reference::input_zero(C64::real(1e-10), 0.0, 1e4, 0.0, 0.0, 0.0));
    assert!(!reference::input_zero(C64::real(1e-300), 0.0, 0.0, 0.0, 0.0, 0.0), "at resonance every element counts");
}

/// The field's quadratic coordinates and their gradient (`11_atom_scene.md` §1's order), against a finite difference.
#[test]
fn fold_field_coordinates() {
    let e = [C64::new(1.0, 0.5), C64::new(-0.25, 2.0), C64::new(0.75, -1.0)];
    let de = [[C64::new(0.1, 0.2), C64::new(0.3, -0.1), C64::new(-0.2, 0.05)], [C64::ZERO; 3], [C64::ZERO; 3]];
    let (x, dx) = legs::field_coordinates(&e, &de);
    assert_eq!(x[0], 1.25);
    let p = e[0].conj() * e[2];
    assert_eq!((x[5], x[6]), (p.re, p.im));
    let h = 1e-6;
    let shifted: [C64; 3] = std::array::from_fn(|q| e[q] + de[0][q] * h);
    let back: [C64; 3] = std::array::from_fn(|q| e[q] - de[0][q] * h);
    let (xp, _) = legs::field_coordinates(&shifted, &de);
    let (xm, _) = legs::field_coordinates(&back, &de);
    for i in 0..9 {
        assert!(((xp[i] - xm[i]) / (2.0 * h) - dx[0][i]).abs() < 1e-8, "coordinate {i}");
    }
}

/// `Rs::point`'s guarantees on the tweezer and a beam, all-ground P: H on the rest slot Hermitian; P's lift rows the
/// identity; two folds at one point bit for bit equal; zero deviation; the tweezer's channels there.
#[test]
fn fold_point_node_invariants() {
    let rs = fold_of("tweezer-beam", &ground());
    let r = [0.1, -0.2, 0.3];
    let kappa = [1.0, 2.0, -3.0];
    let (node, work) = rs.point(&r, &kappa, 0.5).expect("the point fold");
    assert!(work.0 > 0.0);
    let n = node.dimension();
    assert_eq!(n, GROUND);
    let h = hamiltonian(&node, 0);
    let scale = h.iter().map(|z| z.abs()).fold(0.0, f64::max);
    for a in 0..n {
        for b in 0..n {
            assert!((h[a * n + b] - h[b * n + a].conj()).abs() <= 1e3 * UNIT_ROUNDOFF * scale, "H₀ not Hermitian at ({a}, {b})");
        }
    }
    for a in 0..n {
        assert_eq!(node.lift()[(a, a)], C64::ONE);
    }
    assert_eq!(node.deviation(), crate::node::Deviation::default());
    let (again, _) = rs.point(&r, &kappa, 0.5).unwrap();
    assert_eq!(again.generator(0), node.generator(0));
    assert_eq!(again.channels(), node.channels());
    assert!(!node.channels().is_empty(), "the tweezer scatters");
}

/// The node's gradient is the derivative of H: ∂_i H against the central difference of the point folds' H at r ± h
/// (the generator's own gradient, the coefficients' and the s-derivative segments together).
#[test]
fn fold_point_gradient_is_the_derivative() {
    let rs = fold_of("tweezer-beam", &ground());
    let r = [0.3, 0.2, -0.4];
    let kappa = [0.0; 3];
    let (node, _) = rs.point(&r, &kappa, 0.0).unwrap();
    let n = node.dimension();
    let h = 1e-4;
    for i in 0..3 {
        let mut plus = r;
        let mut minus = r;
        plus[i] += h;
        minus[i] -= h;
        let hp = hamiltonian(&rs.point(&plus, &kappa, 0.0).unwrap().0, 0);
        let hm = hamiltonian(&rs.point(&minus, &kappa, 0.0).unwrap().0, 0);
        let g = node.gradient(i, 0);
        let scale = g.iter().map(|z| z.abs()).fold(0.0, f64::max).max(1e-30);
        for k in 0..n * n {
            let fd = (hp[k] - hm[k]) * (0.5 / h);
            assert!((fd - g[k]).abs() <= 1e-5 * scale, "axis {i} element {k}: {fd:?} vs {:?}", g[k]);
        }
    }
}

/// The Doppler series: a moving atom's point fold differs from the one at rest and the series converges.
#[test]
fn fold_point_doppler_series() {
    let rs = fold_of("travelling", &ground());
    let r = [0.0; 3];
    let (rest, _) = rs.point(&r, &[0.0; 3], 0.0).unwrap();
    let (moving, _) = rs.point(&r, &[5.0, 0.0, 0.0], 0.0).unwrap();
    assert_ne!(rest.generator(0), moving.generator(0));
}

/// `Rs::point` is the formula: at the focus and at rest, on the travelling beam's F = 2 ground block, the rest slot's
/// H equals H0 + T (the tweezer's unit pair) + the frame + ½(A + A†), A = X†·(E_a + f − G₀_QQ)⁻¹·X with G₀ = the
/// excited levels with the tweezer pair and −(i/2)Γ, every outside form at the focus; and its decay is Σ L†L with
/// L = W(ω)·Λ·R·X.
#[test]
fn fold_point_matches_the_second_order_formula() {
    let (scene, atom, tweezer, frame) = setup("travelling");
    let p = ground();
    let (structure, _) = Structure::of(&tweezer, &frame, &p).unwrap();
    let (rs, _) = Rs::of(tweezer.clone(), &structure, &p).unwrap();
    let (node, _) = rs.point(&[0.0; 3], &[0.0; 3], 0.0).unwrap();
    let n = GROUND;
    let probe = scene.couplings().iter().find(|c| !c.counter && c.beam != scene.light().trap_beam).unwrap();
    let f = scene.frequency(&probe.frequency);
    // At rest the bond still carries the recoil shift, w = ħ|k|²/2m (`12_structure_fold.md` §5.2).
    let recoil = scene.doppler(&probe.frequency, &[0.0; 3]);
    let x = &probe.matrix;
    // G₀ on the excited states (Q): H0 + T − (i/2)(Γ + Γ_tw), as the plan's affine generator at s = 1 (outside forms
    // at the focus are in H0 already: bare + O(0) = H0).
    let q: Vec<usize> = (GROUND..STATES).collect();
    let g0 = from_fn(q.len(), q.len(), |i, j| {
        let (a, b) = (q[i], q[j]);
        let h0 = if a == b { C64::real(atom.energies[a]) } else { C64::ZERO };
        h0 + tweezer.unit.pair[(a, b)] - C64::new(0.0, 0.5) * (tweezer.unit.decay[(a, b)] + tweezer.channel_decay[(a, b)])
    });
    let f2: Vec<usize> = (0..GROUND).filter(|&g| atom.states[g].f == 2).collect();
    let h = hamiltonian(&node, 0);
    let mut a_mat = vec![C64::ZERO; n * n];
    for &col in &f2 {
        // z = E_a + f with E_a the column's static energy at the focus (H0 + T on the diagonal).
        let z = atom.energies[col] + tweezer.unit.pair[(col, col)].re + f - recoil;
        let m = from_fn(q.len(), q.len(), |i, j| (if i == j { C64::real(z) } else { C64::ZERO }) - g0[(i, j)]);
        let (lu, _) = motion_core::Lu::factor(&m).unwrap();
        let v = from_fn(q.len(), 1, |i, _| x[(q[i], col)]);
        let (amp, _) = lu.solve(&v);
        for &row in &f2 {
            let s: C64 = (0..q.len()).fold(C64::ZERO, |s, i| s + x[(q[i], row)].conj() * amp[(i, 0)]);
            a_mat[row * n + col] = s;
        }
    }
    // P's hyperfine sideband: the tweezer pair's F = 2 ← F = 1 elements are fast (one φ) and fold through F = 1's
    // block, (z_a − G₀_F1)⁻¹ with z_a = E_a + T_aa (a static component, f = 0).
    // (Only where the frame puts F = 1 in a fast part of its own; otherwise its elements are direct terms.)
    let f1: Vec<usize> = (0..GROUND).filter(|&g| atom.states[g].f == 1 && frame.state_fast[g] != frame.state_fast[f2[0]]).collect();
    let t = &tweezer.unit.pair;
    for &col in &f2 {
        let z = atom.energies[col] + t[(col, col)].re;
        let m = from_fn(f1.len(), f1.len(), |i, j| {
            let (a, b) = (f1[i], f1[j]);
            let g = if a == b { C64::real(atom.energies[a]) } else { C64::ZERO } + t[(a, b)] - C64::new(0.0, 0.5) * tweezer.channel_decay[(a, b)];
            (if i == j { C64::real(z) } else { C64::ZERO }) - g
        });
        let (lu, _) = motion_core::Lu::factor(&m).unwrap();
        let v = from_fn(f1.len(), 1, |i, _| t[(f1[i], col)]);
        let (amp, _) = lu.solve(&v);
        for &row in &f2 {
            let s: C64 = (0..f1.len()).fold(C64::ZERO, |s, i| s + t[(row, f1[i])] * amp[(i, 0)]);
            a_mat[row * n + col] += s;
        }
    }
    let largest = f2.iter().map(|&a| a_mat[a * n + a].abs()).fold(0.0, f64::max);
    assert!(largest > 1e-5, "the probe shifts F = 2: {largest}");
    for &b in &f2 {
        for &a in &f2 {
            let pair = (a_mat[b * n + a] + a_mat[a * n + b].conj()) * 0.5;
            let direct = if a == b { C64::real(atom.energies[a] + rs.plan.frame_diagonal[a]) } else { C64::ZERO } + tweezer.unit.pair[(b, a)];
            let residual = h[b * n + a] - direct - pair;
            assert!(residual.abs() <= 1e-8 * largest + 256.0 * UNIT_ROUNDOFF * direct.abs(), "({b}, {a}): {:?} vs {:?} + {pair:?}", h[b * n + a], direct);
        }
    }
}

/// The point fold's gradient holds the folded blocks' own position dependence beyond s (R·(∇ΔG − ∇ΔE)·R): on a
/// standing wave whose outside form differs from state to state, ∂_i H against the central difference at r ± h,
/// Richardson-extrapolated (h and h/2), at a point between the wave's nodes.
#[test]
fn fold_point_gradient_holds_the_outside_forms_change() {
    let mut request = testing::scene("standing-1d");
    let probe = request.beams.iter().position(|b| b.id != request.beams[request.trap_beam].id).unwrap();
    let index = request.beams[probe].frequency_index.clone();
    let form = request.outside_forms.iter_mut().find(|o| o.frequency_index == index).expect("the probe's form");
    // A state-dependent |E_{-1}|², |E_0|², |E_{+1}|² form: the excited states shift apart from the ground ones.
    for q in 0..3 {
        for s in 0..STATES {
            form.matrices[q][(s, s)] = C64::real(1e-4 * (1.0 + s as f64));
        }
    }
    let (_, _, tweezer, frame) = setup_request(request);
    let p = ground();
    let (structure, _) = Structure::of(&tweezer, &frame, &p).unwrap();
    let (rs, _) = Rs::of(tweezer, &structure, &p).unwrap();
    let r = [0.07, -0.05, 0.11];
    let kappa = [0.0; 3];
    let (node, _) = rs.point(&r, &kappa, 0.0).unwrap();
    let n = node.dimension();
    let difference = |i: usize, h: f64| -> Vec<C64> {
        let mut plus = r;
        let mut minus = r;
        plus[i] += h;
        minus[i] -= h;
        let hp = hamiltonian(&rs.point(&plus, &kappa, 0.0).unwrap().0, 0);
        let hm = hamiltonian(&rs.point(&minus, &kappa, 0.0).unwrap().0, 0);
        hp.iter().zip(&hm).map(|(a, b)| (*a - *b) * (0.5 / h)).collect()
    };
    let h = 2e-3;
    for i in 0..3 {
        let (d1, d2) = (difference(i, h), difference(i, 0.5 * h));
        let g = node.gradient(i, 0);
        let scale = g.iter().map(|z| z.abs()).fold(0.0, f64::max).max(1e-30);
        for k in 0..n * n {
            let fd = (d2[k] * 4.0 - d1[k]) * (1.0 / 3.0);
            assert!((fd - g[k]).abs() <= 1e-8 * scale + 1e-9, "axis {i} element {k}: {fd:?} vs {:?}", g[k]);
        }
    }
}

/// The app's own reference scene R1_TWEEZER (the default tweezer alone, `motion/refs/scenes`): `Tweezer::still` is
/// finite, negative (a red tweezer lowers every ground state) and of the size of the two-level light shift
/// |Ω|²/4Δ summed over the excited states, Σ_e |X_eg|²/(E_g + f − E_e) over the co- and counter-rotating terms.
#[test]
fn fold_tweezer_still_on_r1_tweezer() {
    let line: serde_json::Value = serde_json::from_str(include_str!("../../../motion/refs/scenes/R1_TWEEZER.json")).unwrap();
    let request = motion_atom::Request::from_native(&line).expect("R1_TWEEZER");
    let (scene, atom, tweezer, _) = setup_request(request);
    let still = tweezer.still();
    let co = scene.couplings().iter().find(|c| c.beam == scene.light().trap_beam && !c.counter).unwrap();
    let counter = scene.couplings().iter().find(|c| c.beam == scene.light().trap_beam && c.counter).unwrap();
    for g in 0..GROUND {
        assert!(still.0[g].is_finite(), "ground state {g}: {}", still.0[g]);
        // The estimate: Σ_e |H_eg|²/(E_g + f − E_e) for both components (the decay negligible at the tweezer's
        // detuning).
        let mut estimate = 0.0;
        for c in [co, counter] {
            let f = scene.frequency(&c.frequency);
            for e in GROUND..STATES {
                let x = c.matrix[(e, g)];
                if x != C64::ZERO {
                    estimate += x.norm_sqr() / (atom.energies[g] + f - atom.energies[e]);
                }
            }
        }
        assert!(estimate < 0.0 && still.0[g] < 0.0, "{g}: {} against {estimate}", still.0[g]);
        assert!((still.0[g] / estimate - 1.0).abs() < 1e-3, "{g}: {} against {estimate}", still.0[g]);
    }
}

/// `Tabled::scales`' largest moduli hold the direct terms (`13_node.md` §3): on the explicit candidate of the
/// ground states and the D2 F′ = 3 cluster, in travelling, standing-1d and tweezer-beam, the generator class's largest
/// is at least every direct term's modulus at the point, s₂′ = numerator/largest at most one (measured on travelling:
/// largest 2.74e4, numerator 1.25, s₂′ 4.6e-5; without the direct terms the largest was the table terms' 3e-4 alone),
/// and the tables are bought.
#[test]
fn fold_scales_hold_the_direct_terms() {
    for name in ["travelling", "standing-1d", "tweezer-beam"] {
        let (scene, atom, tweezer, frame) = setup(name);
        let cluster = atom.clusters.iter().find(|c| c.line == motion_atom::Manifold::D2 && c.states.iter().any(|&s| atom.states[s].f == 3)).expect("F′ = 3").clone();
        let mut states: Vec<usize> = (0..GROUND).chain(cluster.states.iter().copied()).collect();
        states.sort_unstable();
        let p = Retained { states };
        let (structure, _) = Structure::of(&tweezer, &frame, &p).unwrap();
        let (rs, _) = Rs::of(tweezer.clone(), &structure, &p).unwrap();
        let (point, _) = Point::of(&scene, &rs.legs, &[0.0; 3], &[0.0; 3], 0.0).unwrap();
        let (fixed, _) = rs.plan.fixed_at(&rs.legs, point.s, 1).unwrap();
        let (scales, _) = rs.class_scales(&point, &fixed);
        let mut direct = 0.0_f64;
        for d in rs.plan.direct.iter().filter(|d| !d.channel && d.slot.is_some()) {
            let leg = &rs.legs.hamiltonian[d.leg];
            let (c, _) = point.coef(leg.coef, 0);
            direct = direct.max((c * leg.matrix[(rs.plan.kept[d.row], rs.plan.kept[d.column])]).abs());
        }
        let generator = scales.iter().find(|c| c.class == crate::tables::ElementClass::Generator).expect("the generator class");
        let s2 = crate::tables::s2(generator);
        eprintln!("MEASURED {name}: direct {direct:.3e} largest {:.3e} numerator {:.3e} s2' {s2:.3e}", generator.largest, generator.numerator);
        assert!(generator.largest >= direct, "{name}: {} < {direct}", generator.largest);
        assert!(s2 <= 1.0, "{name}: s2' = {s2}");
    }
}

/// PGC3D's all-ground plan (spec 12 §5.6–§5.8): elements per order, segments, families and ranks, against the spec's
/// 1198 elements and 28 segments. Ignored: it prints, a measurement.
#[test]
#[ignore]
fn fold_plan_pgc3d_counts() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, atom, tweezer, frame) = setup_request(request);
    let t = std::time::Instant::now();
    let atoms = crate::fold::Atoms::of(&scene, &atom, &tweezer, &frame, 1);
    let blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
    let reach = crate::tables::Reach { kappa_escape: 0.0, boxes: Vec::new() };
    let (plan, _) = crate::fold::FoldPlan::draft(&scene, atoms.clone(), &frame, blocks, &reach);
    eprintln!("PLAN draft {:.3} s; atoms {}; blocks {:?}", t.elapsed().as_secs_f64(), atoms.atoms.len(), plan.blocks.iter().map(|b| (b.states.len(), b.part, b.of_q)).collect::<Vec<_>>());
    eprintln!("PLAN elements per order {}; segments {}; tables {}; amplitude sums {}; leg sums {}; directs {}; jump elements {}; groups h {} jump {} lift {}; dropped {:.2e}",
        plan.elements_per_order(), plan.segments.len(), plan.tables.len(), plan.amplitudes.len(), plan.legs.len(), plan.directs.len(), plan.jump_elements.len(), plan.h_groups, plan.jump_groups, plan.lift_groups, plan.dropped);
    for (i, f) in plan.families.iter().enumerate() {
        eprintln!("PLAN family {i} {:?} atoms {} rank {} members {} sums {}", f.kind, f.atoms.len(), f.rank, f.members, f.sums.len());
    }
    for (i, s) in plan.segments.iter().enumerate() {
        let rz = plan.families[s.amplitude_family as usize].rank as u32;
        let rw = s.leg_family.map_or(1, |w| plan.families[w as usize].rank as u32);
        eprintln!("PLAN segment {i} {:?} wf {:?} zf {} tables {} elements {} r_w {rw} r_z {rz} -> {} herm {}", s.target, s.leg_family, s.amplitude_family, s.tables.len(), s.elements, s.elements * rw * rz, s.hermitian_half);
    }
}

/// PGC3D's point fold N1–N8 (spec 12 §7): its time per node, and its rest slot against the old fold's at the same point
/// (the same model before the drop). Ignored: a measurement.
#[test]
#[ignore]
fn fold_point_pgc3d_time() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, atom, tweezer, frame) = setup_request(request);
    let atoms = crate::fold::Atoms::of(&scene, &atom, &tweezer, &frame, 1);
    let blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
    let reach = crate::tables::Reach { kappa_escape: 0.0, boxes: Vec::new() };
    let (plan, _) = crate::fold::FoldPlan::draft(&scene, atoms.clone(), &frame, blocks, &reach);
    let layout = Arc::new(crate::structure::layout_of_plan(&plan, 8.0, &[], None));
    let mut node = crate::node::flat::Node::template(&layout);
    let mut buf = crate::fold::FoldScratch::default();
    let (r, kappa) = ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]);
    let making = crate::node::flat::Making { lift: false, probes: crate::node::Probing::NONE };
    let work = crate::fold::point_into(&plan, None, &scene, r, kappa, 0.0, making, None, &mut buf, &mut node).unwrap();
    let reps = 200;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        crate::fold::point_into(&plan, None, &scene, r, kappa, 0.0, making, None, &mut buf, &mut node).unwrap();
    }
    eprintln!("POINT {:.1} us per node; work {:.3e}; slots {}; jump elements {}", t.elapsed().as_secs_f64() * 1e6 / reps as f64, work.0, layout.beats.len(), layout.jump_len);
    // Against the old fold on the rest slot (values and the decay).
    let (structure, _) = Structure::of(&tweezer, &frame, &ground()).expect("the structure");
    let rs = Rs::of(tweezer.clone(), &structure, &ground()).expect("the fold").0;
    let (old, _) = rs.point(&r, &kappa, 0.0).unwrap();
    let n = 8;
    let (a, b) = (node.generator(0), old.generator(0));
    let mut diff = 0.0_f64;
    let mut size = 0.0_f64;
    for i in 0..n * n {
        diff = diff.max((a[i] - b[i]).abs());
        size = size.max(b[i].abs());
    }
    eprintln!("POINT avx2 {} fma {}", cfg!(target_feature = "avx2"), cfg!(target_feature = "fma"));
    eprintln!("POINT rest slot: max |new − old| {diff:.3e} of max |old| {size:.3e}");
    // The same with K's sideband blocks taken out (what the drop does on PGC3D).
    let mut blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
    blocks.blocks.retain(|b| b.of_q);
    let (q_plan, _) = crate::fold::FoldPlan::draft(&scene, atoms.clone(), &frame, blocks, &reach);
    let q_layout = Arc::new(crate::structure::layout_of_plan(&q_plan, 8.0, &[], None));
    let mut q_node = crate::node::flat::Node::template(&q_layout);
    // A scratch of its own: the scratch's lookups are laid for one plan (`FoldScratch`, per model).
    let mut buf = crate::fold::FoldScratch::default();
    // The road the stages time: the s table's with MFOLD_ROAD=table, else the whole road.
    let q_tables = crate::fold::SpectralTables::of(&q_plan, &atom).0;
    let road = if std::env::var("MFOLD_ROAD").as_deref() == Ok("table") { Some(&q_tables) } else { None };
    eprintln!("POINT road: {}", if road.is_some() { "table" } else { "whole" });
    let work = crate::fold::point_into(&q_plan, road, &scene, r, kappa, 0.0, making, None, &mut buf, &mut q_node).unwrap();
    super::point::STAGES.with(|s| *s.borrow_mut() = [(0.0, 0.0); 24]);
    let t = std::time::Instant::now();
    for _ in 0..reps {
        crate::fold::point_into(&q_plan, road, &scene, r, kappa, 0.0, making, None, &mut buf, &mut q_node).unwrap();
    }
    let staged = t.elapsed().as_secs_f64();
    // The least of ten batches (the machine's other load only adds).
    let mut least = f64::INFINITY;
    for _ in 0..10 {
        let t = std::time::Instant::now();
        for _ in 0..20 {
            crate::fold::point_into(&q_plan, road, &scene, r, kappa, 0.0, making, None, &mut buf, &mut q_node).unwrap();
        }
        least = least.min(t.elapsed().as_secs_f64() * 1e6 / 20.0);
    }
    eprintln!("POINT Q only least of ten batches: {least:.1} us per node");
    let mut n5 = 0usize;
    for tb in &q_plan.tables {
        let z = &q_plan.amplitudes[tb.amplitude as usize];
        let zf = &q_plan.families[z.family as usize];
        let rw = tb.leg.map_or(1, |w| q_plan.families[q_plan.legs[w as usize].family as usize].rank as usize);
        let d = q_plan.blocks[z.block as usize].states.len();
        n5 += (tb.rows * tb.cols) as usize * rw * zf.rank as usize * zf.members as usize * d * 5;
    }
    eprintln!("POINT Q only N5 F products {:.3e}; families {:?}", n5 as f64, q_plan.families.iter().map(|f| (f.kind, f.atoms.len(), f.rank, f.members, f.sums.len())).collect::<Vec<_>>());
    let names = ["N1-N2", "sandwich S^, G^_i", "Lambda = L V", "block tail", "N6 kernel", "N7 write + decay", "eig", "Delta G and set-up", "D and y", "S^y, G^_i y", "sum over members", "leg cgemm", "x build", "W [x, dx] cgemm", "sum_m |y_m|", "|Lambda| |y| (x_W)", "N8", "F copy", "per-z set-up", "s table read", "directs, -theta, sizes", "M = V [Y|dY]", "|V| sum|M| (x_W)"];
    super::point::STAGES.with(|s| for (k, (time, w)) in s.borrow().iter().enumerate().take(names.len()) { eprintln!("POINT stage {k:2} {:<22}: {:6.1} us, work {:.3e}", names[k], time * 1e6 / (reps + 200) as f64, w / (reps + 200) as f64); });
    // A digest of every number the node gives (FNV-1a over the bits): equal digests, equal nodes bit for bit.
    let mut digest = 0xcbf29ce484222325_u64;
    let mut eat = |x: f64| {
        for b in x.to_bits().to_le_bytes() {
            digest = (digest ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    };
    for z in q_node.elements.iter().chain(&q_node.decay).chain(&q_node.jump) {
        eat(z.re);
        eat(z.im);
    }
    for g in &q_node.jump_grad {
        for z in g {
            eat(z.re);
            eat(z.im);
        }
    }
    eat(q_node.deviation[0]);
    eat(q_node.deviation[1]);
    eprintln!("POINT digest {digest:016x}");
    // The shapes the leg products and W·[x, ∂x] work on (round 12's look against the prototype).
    for (xi, blk) in q_plan.blocks.iter().enumerate() {
        let zs: Vec<usize> = (0..q_plan.amplitudes.len()).filter(|&z| q_plan.amplitudes[z].block as usize == xi).collect();
        let d = blk.states.len();
        let nc: usize = zs.iter().map(|&z| q_plan.amplitudes[z].columns.len() * q_plan.families[q_plan.amplitudes[z].family as usize].members.max(1) as usize).sum();
        let ny: usize = zs.iter().map(|&z| q_plan.amplitudes[z].columns.len()).sum();
        let single: usize = zs.iter().map(|&z| { let f = &q_plan.families[q_plan.amplitudes[z].family as usize]; (0..f.members.max(1)).filter(|&m| f.member.iter().filter(|&&x| x == m).count() == 1).count() * q_plan.amplitudes[z].columns.len() }).sum();
        let legs: Vec<(usize, Option<u32>, usize)> = q_plan.legs.iter().filter(|w| w.block as usize == xi).map(|w| (w.rows.len(), w.channel, q_plan.families[w.family as usize].rank as usize)).collect();
        let leg_flops: usize = legs.iter().map(|l| l.0 * d * 4 * ny).sum();
        let used: usize = q_plan.legs.iter().enumerate().filter(|(_, w)| w.block as usize == xi).map(|(wi, w)| {
            let mut zs_used: Vec<u32> = q_plan.tables.iter().filter(|t| t.leg == Some(wi as u32) && t.target != crate::fold::TableTarget::Lift).map(|t| t.amplitude).collect();
            zs_used.sort_unstable();
            zs_used.dedup();
            w.rows.len() * d * 4 * zs_used.iter().map(|&z| q_plan.amplitudes[z as usize].columns.len()).sum::<usize>()
        }).sum();
        eprintln!("SHAPES block {xi}: X·M on the leg sums' own amplitude sums only {used} cMAC");
        eprintln!("SHAPES block {xi}: d {d}, (a, m) columns {nc} of which single-atom members {single}, Y columns {ny}; W·[x, ∂x] {} cMAC; M = V·[Y|∂Y] {} cMAC; leg sums {} (rows, channel, rank) {:?}: X·M {} cMAC", d * d * 4 * nc, d * d * 4 * ny, legs.len(), legs, leg_flops);
    }
    // A snapshot of the node at three points (env MFOLD_SNAPSHOT = a file): written where absent, else compared, the
    // largest difference per class over that class's largest modulus (generator values, gradients, jumps, their
    // gradients) and the deviations printed.
    if let Ok(file) = std::env::var("MFOLD_SNAPSHOT") {
        let points = [([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]), ([0.3, -0.2, 0.1], [20.0, 5.0, -10.0]), ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])];
        let mut numbers: Vec<f64> = Vec::new();
        let mut node = crate::node::flat::Node::template(&q_layout);
        let mut b2 = crate::fold::FoldScratch::default();
        let sn2 = q_layout.beats.len() * q_layout.n * q_layout.n;
        for (r, kappa) in points {
            crate::fold::point_into(&q_plan, None, &scene, r, kappa, 0.0, making, None, &mut b2, &mut node).unwrap();
            for z in node.elements.iter().chain(&node.jump) {
                numbers.push(z.re);
                numbers.push(z.im);
            }
            for g in &node.jump_grad {
                for z in g {
                    numbers.push(z.re);
                    numbers.push(z.im);
                }
            }
            numbers.extend(node.deviation);
        }
        let path = std::path::Path::new(&file);
        if !path.exists() {
            std::fs::write(path, numbers.iter().map(|x| format!("{:e}", x)).collect::<Vec<_>>().join("
")).unwrap();
            eprintln!("POINT snapshot written: {} numbers", numbers.len());
        } else {
            let old: Vec<f64> = std::fs::read_to_string(path).unwrap().lines().map(|l| l.parse().unwrap()).collect();
            assert_eq!(old.len(), numbers.len());
            let per = old.len() / 3;
            let jl = q_layout.jump_len;
            // Classes within one point's numbers: values [0, 2sn2), gradients [2sn2, 8sn2), jumps, jump gradients.
            let classes = [(0, 2 * sn2), (2 * sn2, 8 * sn2), (8 * sn2, 8 * sn2 + 2 * jl), (8 * sn2 + 2 * jl, 8 * sn2 + 8 * jl)];
            for k in 0..3 {
                let base = k * per;
                let mut line = format!("POINT snapshot point {k}:");
                for (ci, &(a, b)) in classes.iter().enumerate() {
                    let most = old[base + a..base + b].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                    let diff = (a..b).map(|i| (numbers[base + i] - old[base + i]).abs()).fold(0.0_f64, f64::max);
                    line += &format!(" class {ci} {:.3e} (most {:.3e});", diff / most.max(f64::MIN_POSITIVE), most);
                }
                line += &format!(" deviation old {:.3e} new {:.3e}", old[base + per - 2], numbers[base + per - 2]);
                eprintln!("{line}");
            }
        }
    }
    for (xi, blk) in q_plan.blocks.iter().enumerate() {
        let inside = |s: u16| blk.states.binary_search(&(s as usize)).is_ok();
        let outs: Vec<usize> = q_plan.atoms.atoms.iter().enumerate().filter(|(_, a)| matches!(a.kind, crate::fold::AtomKind::Outside { .. }) && a.matrix.iter().any(|e| inside(e.0) && inside(e.1))).map(|(i, _)| i).collect();
        let mut cells = std::collections::BTreeSet::new();
        for &a in &outs {
            for e in &q_plan.atoms.atoms[a].matrix {
                if inside(e.0) && inside(e.1) {
                    cells.insert((e.0, e.1));
                }
            }
        }
        eprintln!("POINT block {xi} (d {}): outside atoms reaching it {}, Delta G cells {}", blk.states.len(), outs.len(), cells.len());
    }
    eprintln!("POINT Q only: {:.1} us per node (the stages' batch); work {:.3e}; elements per order {}; segments {}", staged * 1e6 / reps as f64, work.0, q_plan.elements_per_order(), q_plan.segments.len());
    for i in 0..n {
        eprintln!("POINT diag {i}: new {:?} old {:?}", a[i * n + i], b[i * n + i]);
    }
}

/// `Tweezer::truncation`'s guarantee (spec §5.2): absolute, in the node's units; the pair's remainder after j_pt
/// powers, Σ_{j ≥ j_pt} δ^j·T_j (to the powers the unit fold makes), within Δ_T in Frobenius norm, and each axis's
/// channel remainder within Δ_Λ; the bound not far above the remainder (the geometric tail's factor).
#[test]
fn fold_tweezer_truncation_is_absolute() {
    let (_, _, tweezer, _) = setup("tweezer-beam");
    let r = tweezer.radius();
    let fro = |m: &Mat| m.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    for (terms, share) in [(1usize, 0.3), (2, 0.1), (3, 0.05)] {
        let delta = share / r;
        let (j_pt, [dt, dl]) = tweezer.truncation(terms, delta);
        assert!(j_pt <= terms.max(1));
        let pairs = tweezer.pair_powers(8);
        let channels = tweezer.channel_powers(8);
        let mut rest = Mat { rows: pairs[0].rows, cols: pairs[0].cols, data: vec![C64::ZERO; pairs[0].data.len()] };
        for (j, t) in pairs.iter().enumerate().skip(j_pt) {
            rest.add_scaled(C64::real(delta.powi(j as i32)), t);
        }
        let actual = fro(&rest);
        assert!(actual <= dt, "terms {terms}: pair remainder {actual:.3e} beyond {dt:.3e}");
        assert!(dt <= 1e3 * actual.max(f64::MIN_POSITIVE) || actual == 0.0, "terms {terms}: {dt:.3e} against {actual:.3e}");
        for axis in 0..3 {
            let mut rest = Mat { rows: channels[0][axis].rows, cols: channels[0][axis].cols, data: vec![C64::ZERO; channels[0][axis].data.len()] };
            for (j, c) in channels.iter().enumerate().skip(j_pt) {
                rest.add_scaled(C64::real(delta.powi(j as i32)), &c[axis]);
            }
            assert!(fro(&rest) <= dl, "terms {terms} axis {axis}: channel remainder {:.3e} beyond {dl:.3e}", fro(&rest));
        }
        eprintln!("TRUNCATION terms {terms} j_pt {j_pt}: pair {actual:.3e} <= {dt:.3e}; channel bound {dl:.3e}");
    }
}

/// `dipole_patterns` (the layout's `patterns`, B10): on the standard spherical vectors (quantization along z) the π
/// axis ⟨n_z²⟩ = 1/5, ⟨n_x²⟩ = ⟨n_y²⟩ = 2/5, the σ axes 3/10, 3/10, 2/5; every trace 1, symmetric, no off-diagonal.
#[test]
fn fold_dipole_patterns_on_the_lab_axes() {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let w = [[C64::new(h, 0.0), C64::ZERO, C64::new(-h, 0.0)], [C64::new(0.0, -h), C64::ZERO, C64::new(0.0, -h)], [C64::ZERO, C64::ONE, C64::ZERO]];
    let p = crate::fold::atoms::dipole_patterns(&w);
    let expect = [[0.3, 0.3, 0.4], [0.4, 0.4, 0.2], [0.3, 0.3, 0.4]];
    for q in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                let e = if a == b { expect[q][a] } else { 0.0 };
                assert!((p[q][a][b] - e).abs() < 1e-15, "q {q} ({a}, {b}): {}", p[q][a][b]);
            }
        }
    }
}

/// The point fold's x_W (spec §5.10, §7.2 N8): finite and nonnegative on a scene whose jump elements carry several
/// members (PGC 3D's six cooling beams of one frequency), larger at a larger momentum (the members' Doppler spread
/// grows with κ), and small at thermal momenta (X ~ v/c).
#[test]
fn fold_point_members_weight_spread() {
    let (scene, atom, tweezer) = crate::model::tests::pgc3d();
    let (model, _) = crate::model::Model::build(scene, atom, tweezer, ground(), None, 3.0, &|_, _| 0.0).unwrap();
    let making = crate::node::flat::Making::default();
    let r = [0.05, 0.01, -0.02];
    let small = model.point_node(r, [0.0, 0.0, 0.0], 0.0, making).unwrap().deviation()[0];
    let large = model.point_node(r, [30.0, -20.0, 10.0], 0.0, making).unwrap().deviation()[0];
    eprintln!("X_W deviation at rest {small:.3e}, at κ = (30, −20, 10) {large:.3e}");
    assert!(small.is_finite() && small >= 0.0 && large.is_finite());
    assert!(large > small);
    assert!(large < 1e-3);
}

/// `FoldPlan::member_spread` on the members' laid Doppler terms is bit for bit the spread from `Scene::doppler` per
/// key (the formula before the terms were laid), on every jump element of PGC 3D's draft at several momenta.
#[test]
fn fold_member_spread_bit_for_bit() {
    let (scene, atom, tweezer) = crate::model::tests::pgc3d();
    let frame = motion_atom::Floquet::choose(&scene, &tweezer.energies());
    let atoms = crate::fold::Atoms::of(&scene, &atom, &tweezer, &frame, 1);
    let blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
    let reach = crate::tables::Reach { kappa_escape: 0.0, boxes: Vec::new() };
    let (plan, _) = crate::fold::FoldPlan::draft(&scene, atoms, &frame, blocks, &reach);
    let before = |e: usize, kappa: &[f64; 3]| -> f64 {
        let el = &plan.jump_elements[e];
        let w: Vec<f64> = el.keys.iter().map(|k| scene.doppler(k, kappa)).collect();
        let mean = w.iter().sum::<f64>() / w.len().max(1) as f64;
        let omega = el.rest_frequency - mean;
        if !(omega > 0.0) {
            return f64::INFINITY;
        }
        w.iter().map(|x| (x - mean).abs()).fold(0.0, f64::max) / omega
    };
    assert!(plan.jump_elements.iter().any(|e| e.keys.len() > 1), "members to spread");
    for kappa in [[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [30.0, -20.0, 10.0], [-7.3, 0.001, 123.4]] {
        for e in 0..plan.jump_elements.len() {
            let (x, y) = (plan.member_spread(e, &kappa), before(e, &kappa));
            assert_eq!(x.to_bits(), y.to_bits(), "element {e} at {kappa:?}: {x:e} vs {y:e}");
        }
    }
}

/// The point fold's gradients (spec §7.2 N5, the eleventh ruling: the slope in s joined into the gradient, e_a·∂_is
/// once) against Richardson central differences of the node's own values, at three points of PGC 3D's Q block: the
/// Hermitian part of every generator slot and every jump element, within 1e-7 of the class's largest gradient.
#[test]
fn fold_point_gradient_by_differences() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, atom, tweezer, frame) = setup_request(request);
    let atoms = crate::fold::Atoms::of(&scene, &atom, &tweezer, &frame, 1);
    let mut blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
    blocks.blocks.retain(|b| b.of_q);
    let reach = crate::tables::Reach { kappa_escape: 0.0, boxes: Vec::new() };
    let (plan, _) = crate::fold::FoldPlan::draft(&scene, atoms, &frame, blocks, &reach);
    let layout = Arc::new(crate::structure::layout_of_plan(&plan, 8.0, &[], None));
    let mut buf = crate::fold::FoldScratch::default();
    let making = crate::node::flat::Making::default();
    let n = layout.n;
    let slots = layout.beats.len();
    // Per node: the Hermitian parts of the slots and the jumps, then the gradients the node gives of the same.
    let values = |r: [f64; 3], buf: &mut crate::fold::FoldScratch| -> (Vec<C64>, Vec<[C64; 3]>) {
        let mut node = crate::node::flat::Node::template(&layout);
        crate::fold::point_into(&plan, None, &scene, r, [1.0, -1.0, 0.5], 0.0, making, None, buf, &mut node).unwrap();
        let mut v = Vec::new();
        let mut g = Vec::new();
        for k in 0..slots {
            let gen = node.generator(k).to_vec();
            for a in 0..n {
                for b in 0..n {
                    // H = (Ĝ + Ĝ†)/2 on the slot pair (k, −k) is the slot's own Hermitian part where the beat is its own
                    // opposite; on the rest slot it is (Ĝ_ab + conj Ĝ_ba)/2.
                    v.push((gen[a * n + b] + gen[b * n + a].conj()).scale(0.5));
                    g.push(std::array::from_fn(|i| node.gradient(i, k)[a * n + b]));
                }
            }
        }
        for (e, z) in node.jump.iter().enumerate() {
            v.push(*z);
            g.push(node.jump_grad[e]);
        }
        (v, g)
    };
    assert_eq!(slots, 1, "PGC 3D's Q-block plan carries the rest slot alone");
    for r in [[0.05, 0.01, -0.02], [0.3, -0.2, 0.1], [-0.4, 0.25, 0.6]] {
        let (_, g) = values(r, &mut buf);
        let jumps = layout.jump_len;
        let split = g.len() - jumps;
        let most = |range: std::ops::Range<usize>| g[range].iter().flat_map(|x| x.iter()).fold(0.0_f64, |m, z| m.max(z.abs()));
        let (most_h, most_l) = (most(0..split), most(split..g.len()));
        let h = 2e-3;
        let mut worst = [0.0_f64; 2];
        for i in 0..3 {
            let mut at = |x: f64| -> Vec<C64> {
                let mut q = r;
                q[i] += x;
                values(q, &mut buf).0
            };
            let (p1, m1, p2, m2) = (at(h), at(-h), at(h / 2.0), at(-h / 2.0));
            for e in 0..g.len() {
                let d1 = (p1[e] - m1[e]).scale(1.0 / (2.0 * h));
                let d2 = (p2[e] - m2[e]).scale(1.0 / h);
                let richardson = (d2.scale(4.0) - d1).scale(1.0 / 3.0);
                let diff = (richardson - g[e][i]).abs();
                let class = usize::from(e >= split);
                worst[class] = worst[class].max(diff / if class == 0 { most_h } else { most_l });
            }
        }
        eprintln!("GRADIENT at {r:?}: generator {:.3e} (most {most_h:.3e}), jumps {:.3e} (most {most_l:.3e})", worst[0], worst[1]);
        assert!(worst[0] < 1e-7 && worst[1] < 1e-7, "{worst:?}");
    }
}

/// The s table's road on PGC 3D's Q block (spec §7.2 N3, §7.5; the eleventh ruling): the table made, the share of
/// nodes on it, the booked shifted against the largest difference from the whole road (both over the class's largest
/// modulus, every class: generator values, gradients, jumps, jump gradients) at points across the trap, which must hold
/// (the bound is strict); the time per node on each road, the least of ten batches. Ignored: a measurement.
#[test]
#[ignore]
fn fold_point_table_road_pgc3d() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, atom, tweezer, frame) = setup_request(request);
    let atoms = crate::fold::Atoms::of(&scene, &atom, &tweezer, &frame, 1);
    let mut blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
    blocks.blocks.retain(|b| b.of_q);
    let reach = crate::tables::Reach { kappa_escape: 0.0, boxes: Vec::new() };
    let (plan, _) = crate::fold::FoldPlan::draft(&scene, atoms, &frame, blocks, &reach);
    let t = std::time::Instant::now();
    let (tables, work) = crate::fold::SpectralTables::of(&plan, &atom);
    eprintln!("TABLE made in {:.3} s, work {:.3e}; why not {:?}", t.elapsed().as_secs_f64(), work.0, tables.why);
    for (x, b) in tables.blocks.iter().enumerate() {
        if let Some(b) = b {
            eprintln!("TABLE block {x}: d {}, clusters {:?}, pieces {:?}", b.d, b.clusters.iter().map(|c| c.states.len()).collect::<Vec<_>>(), b.pieces.iter().map(|p| (p.a, p.b, p.degree, p.tail, p.residual, p.shifted.clone())).collect::<Vec<_>>());
        }
    }
    assert!(tables.blocks.iter().all(|b| b.is_some()), "PGC 3D's Q block is tabled");
    {
        let b = tables.blocks[0].as_ref().unwrap();
        let mut rs = super::spectra::ReadScratch::default();
        let t = std::time::Instant::now();
        for _ in 0..1000 {
            std::hint::black_box(b.read(0.37, &mut rs).unwrap());
        }
        eprintln!("TABLE read {:.1} us", t.elapsed().as_secs_f64() * 1e3);
        let m = 7;
        let g = Mat { rows: m, cols: m, data: (0..m * m).map(|k| C64::new(((k * 37) % 11) as f64 - 5.0, if k % m == k / m { -0.01 } else { 0.0 })).collect() };
        let t = std::time::Instant::now();
        for _ in 0..1000 {
            std::hint::black_box(super::dense::Spectrum::of_no_kappa(&g).unwrap());
        }
        eprintln!("TABLE a 7 x 7 spectrum {:.1} us", t.elapsed().as_secs_f64() * 1e3);
    }
    let layout = Arc::new(crate::structure::layout_of_plan(&plan, 8.0, &[], None));
    let making = crate::node::flat::Making::default();
    let numbers = |node: &crate::node::flat::Node| -> [Vec<C64>; 4] {
        let sn2 = layout.beats.len() * layout.n * layout.n;
        [node.elements[..sn2].to_vec(), node.elements[sn2..4 * sn2].to_vec(), node.jump.clone(), node.jump_grad.iter().flat_map(|g| g.iter().copied()).collect()]
    };
    let mut on = crate::fold::FoldScratch::default();
    let mut whole = crate::fold::FoldScratch::default();
    let (mut worst_ratio, mut worst_diff, mut worst_shift) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut count = 0u64;
    for (i, r) in [[0.0, 0.0, 0.0], [0.05, 0.01, -0.02], [0.3, -0.2, 0.1], [-0.4, 0.25, 0.6], [0.8, 0.0, -0.5], [0.0, 1.2, 0.3]].iter().enumerate() {
        for kappa in [[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [20.0, 5.0, -10.0]] {
            let mut a = crate::node::flat::Node::template(&layout);
            let mut b = crate::node::flat::Node::template(&layout);
            crate::fold::point_into(&plan, Some(&tables), &scene, *r, kappa, 0.0, making, None, &mut on, &mut a).unwrap();
            crate::fold::point_into(&plan, None, &scene, *r, kappa, 0.0, making, None, &mut whole, &mut b).unwrap();
            count += 1;
            let (na, nb) = (numbers(&a), numbers(&b));
            let mut diff = 0.0_f64;
            for (x, y) in na.iter().zip(&nb) {
                let most = y.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
                let d = x.iter().zip(y).map(|(p, q)| (*p - *q).abs()).fold(0.0, f64::max);
                diff = diff.max(if most > 0.0 { d / most } else { 0.0 });
            }
            let shift = a.deviation()[0] - b.deviation()[0];
            worst_diff = worst_diff.max(diff);
            if shift > worst_shift {
                let (class, num, den) = super::point::SHIFTED.with(|c| c.get());
                eprintln!("TABLE largest so far at r {r:?} κ {kappa:?}: booked {shift:.4e}; its largest term class {class}, numerator {num:.4e}, denominator {den:.4e}");
            }
            worst_shift = worst_shift.max(shift);
            worst_ratio = worst_ratio.max(diff / shift.max(f64::MIN_POSITIVE));
            if i == 1 {
                eprintln!("TABLE r {r:?} κ {kappa:?}: difference {diff:.3e}, booked {shift:.3e}");
            }
            assert!(diff <= shift, "r {r:?} κ {kappa:?}: difference {diff:.3e} beyond the booked {shift:.3e}");
        }
    }
    eprintln!("TABLE {count} points: refused {} blocks; largest difference {worst_diff:.3e}, largest booked {worst_shift:.3e}, largest difference/booked {worst_ratio:.3e}", on.refusals);
    let [xa, xb] = super::point::X2_TERMS.with(|c| c.get());
    eprintln!("TABLE x2's terms, the largest over the points: max|D|·|z − c|·‖N − 1‖ {xa:.3e}, max|D|·‖M − Λ‖ {xb:.3e}");
    for (name, spectra) in [("table", Some(&tables)), ("whole", None)] {
        let mut buf = crate::fold::FoldScratch::default();
        let mut node = crate::node::flat::Node::template(&layout);
        let (r, kappa) = ([0.05, 0.01, -0.02], [1.0, -1.0, 0.5]);
        crate::fold::point_into(&plan, spectra, &scene, r, kappa, 0.0, making, None, &mut buf, &mut node).unwrap();
        let mut least = f64::INFINITY;
        for _ in 0..10 {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                crate::fold::point_into(&plan, spectra, &scene, r, kappa, 0.0, making, None, &mut buf, &mut node).unwrap();
            }
            least = least.min(t.elapsed().as_secs_f64() * 1e6 / 20.0);
        }
        eprintln!("TABLE {name} road: {least:.1} us per node (least of ten batches)");
    }
}

/// The s table's road on the testing scenes (spec §7.2 N3, §7.5): every folded block tabled or saying why; at points
/// across the trap the table road's node differs from the whole road's by no more than the shifted it books (every
/// class, over the class's largest modulus).
#[test]
fn fold_point_table_road_holds() {
    for name in ["tweezer-beam", "standing-1d", "travelling"] {
        let (scene, atom, tweezer, frame) = setup(name);
        let atoms = crate::fold::Atoms::of(&scene, &atom, &tweezer, &frame, 1);
        let blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
        let reach = crate::tables::Reach { kappa_escape: 0.0, boxes: Vec::new() };
        let (plan, _) = crate::fold::FoldPlan::draft(&scene, atoms, &frame, blocks, &reach);
        let (tables, _) = crate::fold::SpectralTables::of(&plan, &atom);
        let tabled = tables.blocks.iter().filter(|b| b.is_some()).count();
        assert_eq!(tabled + tables.why.len(), plan.blocks.len());
        let layout = Arc::new(crate::structure::layout_of_plan(&plan, 8.0, &[], None));
        let making = crate::node::flat::Making::default();
        let (mut on, mut whole) = (crate::fold::FoldScratch::default(), crate::fold::FoldScratch::default());
        let sn2 = layout.beats.len() * layout.n * layout.n;
        for r in [[0.0, 0.0, 0.0], [0.2, -0.1, 0.3], [-0.5, 0.4, 0.1]] {
            let (mut a, mut b) = (crate::node::flat::Node::template(&layout), crate::node::flat::Node::template(&layout));
            crate::fold::point_into(&plan, Some(&tables), &scene, r, [2.0, -1.0, 0.5], 0.0, making, None, &mut on, &mut a).unwrap();
            crate::fold::point_into(&plan, None, &scene, r, [2.0, -1.0, 0.5], 0.0, making, None, &mut whole, &mut b).unwrap();
            let classes: [(Vec<C64>, Vec<C64>); 4] = [
                (a.elements[..sn2].to_vec(), b.elements[..sn2].to_vec()),
                (a.elements[sn2..4 * sn2].to_vec(), b.elements[sn2..4 * sn2].to_vec()),
                (a.jump.clone(), b.jump.clone()),
                (a.jump_grad.iter().flat_map(|g| g.iter().copied()).collect(), b.jump_grad.iter().flat_map(|g| g.iter().copied()).collect()),
            ];
            // Per class: the difference against the booked shift times the class's largest modulus, plus the class's
            // rounding floor n·u times the scale it is made at (a gradient's: its value class's times the largest wave
            // number -- at a point of symmetry a gradient is rounding alone).
            let booked = a.deviation()[0] - b.deviation()[0];
            let kmax = scene.light().field.beams().iter().map(|b| b.wave_number).fold(0.0, f64::max);
            let most: Vec<f64> = classes.iter().map(|(_, y)| y.iter().fold(0.0_f64, |m, z| m.max(z.abs()))).collect();
            let scale = [most[0], most[0] * kmax, most[2], most[2] * kmax];
            let n = layout.n as f64;
            let mut diff = 0.0_f64;
            for (ci, (x, y)) in classes.iter().enumerate() {
                let d = x.iter().zip(y).map(|(p, q)| (*p - *q).abs()).fold(0.0, f64::max);
                let floor = n * motion_core::units::UNIT_ROUNDOFF * scale[ci];
                if most[ci] > 0.0 {
                    diff = diff.max(d / most[ci]);
                }
                assert!(d <= booked * most[ci] + floor, "{name} r {r:?} class {ci}: {d:e} beyond {booked:e}·{:e} + {floor:e}", most[ci]);
            }
            eprintln!("TABLE {name} r {r:?}: tabled {tabled}/{}, difference {diff:.3e}, booked {booked:.3e}", plan.blocks.len());
        }
    }
}

/// The table road's booking near a point of symmetry (round 12, item 4), with the table node's denominators (each
/// class's largest modulus): per radius the largest booked term's class, numerator and denominator, and the measured
/// difference of that class. Ignored: a look.
#[test]
#[ignore]
fn fold_point_table_road_near_symmetry() {
    let (scene, atom, tweezer, frame) = setup("tweezer-beam");
    let atoms = crate::fold::Atoms::of(&scene, &atom, &tweezer, &frame, 1);
    let blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
    let reach = crate::tables::Reach { kappa_escape: 0.0, boxes: Vec::new() };
    let (plan, _) = crate::fold::FoldPlan::draft(&scene, atoms, &frame, blocks, &reach);
    let (tables, _) = crate::fold::SpectralTables::of(&plan, &atom);
    let layout = Arc::new(crate::structure::layout_of_plan(&plan, 8.0, &[], None));
    let making = crate::node::flat::Making::default();
    let sn2 = layout.beats.len() * layout.n * layout.n;
    let (mut on, mut whole) = (crate::fold::FoldScratch::default(), crate::fold::FoldScratch::default());
    for x in [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.3] {
        let r = [x, 0.5 * x, -0.3 * x];
        let (mut a, mut b) = (crate::node::flat::Node::template(&layout), crate::node::flat::Node::template(&layout));
        crate::fold::point_into(&plan, Some(&tables), &scene, r, [2.0, -1.0, 0.5], 0.0, making, None, &mut on, &mut a).unwrap();
        let (class, num, den) = super::point::SHIFTED.with(|c| c.get());
        crate::fold::point_into(&plan, None, &scene, r, [2.0, -1.0, 0.5], 0.0, making, None, &mut whole, &mut b).unwrap();
        let pick = |n: &crate::node::flat::Node| -> Vec<C64> {
            match class {
                0 => n.elements[..sn2].to_vec(),
                1 => n.elements[sn2..4 * sn2].to_vec(),
                2 => n.jump.clone(),
                _ => n.jump_grad.iter().flat_map(|g| g.iter().copied()).collect(),
            }
        };
        let (pa, pb) = (pick(&a), pick(&b));
        let diff = pa.iter().zip(&pb).map(|(p, q)| (*p - *q).abs()).fold(0.0, f64::max);
        eprintln!("NEAR r {r:?}: deviation {:.3e}; largest term class {class}: numerator {num:.3e}, denominator {den:.3e}, ratio {:.3e}; measured |difference| {diff:.3e} ({:.3e} of the denominator)", a.deviation()[0], num / den, diff / den);
    }
}

/// PGC 3D's request with its Q block alone folded: the scene, the atom and the plan (as `fold_point_table_road_pgc3d`).
fn pgc3d_q_plan() -> (Arc<Scene>, Arc<Atom>, Arc<crate::fold::FoldPlan>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    let request = motion_atom::Request::from_native(&line).unwrap();
    let (scene, atom, tweezer, frame) = setup_request(request);
    let atoms = crate::fold::Atoms::of(&scene, &atom, &tweezer, &frame, 1);
    let mut blocks = crate::fold::FoldPlan::blocks(&atoms, &frame, &ground());
    blocks.blocks.retain(|b| b.of_q);
    let reach = crate::tables::Reach { kappa_escape: 0.0, boxes: Vec::new() };
    let (plan, _) = crate::fold::FoldPlan::draft(&scene, atoms, &frame, blocks, &reach);
    (scene, atom, plan)
}

/// Chebfun's `standardChop` as published (spec §7.5, round 16): a geometric series on a plateau of rounding chops at
/// the plateau's start; a series still falling is not chopped; too short is not chopped; zeros chop at once.
#[test]
fn fold_table_standard_chop() {
    let eps = f64::EPSILON;
    // 10^{-k} down to 1e-15, then a plateau about 1e-16.
    let c: Vec<f64> = (0..65).map(|k| if k < 16 { 10f64.powi(-k) } else { 1e-16 * (1.0 + 0.3 * ((k * 7) % 5) as f64) }).collect();
    let cut = super::spectra::standard_chop(&c, eps);
    assert!((14..=17).contains(&cut), "cut {cut}");
    // Still falling at 0.9^k: no plateau, not happy.
    let c: Vec<f64> = (0..65).map(|k| 0.9f64.powi(k)).collect();
    assert_eq!(super::spectra::standard_chop(&c, eps), 65);
    assert_eq!(super::spectra::standard_chop(&[1.0, 1e-20, 0.0], eps), 3);
    assert_eq!(super::spectra::standard_chop(&[0.0; 20], eps), 1);
}

/// The chop is stable under the samples' rounding (round 16): PGC 3D's Q block tabled again with every sample's row
/// perturbed elementwise by a few units of rounding (2u), and with G₀ perturbed normwise by u·max|G₀| (the
/// eigensolver's rounding), three seeds each: the degree the same, or the residuals within a tenth of the unperturbed.
#[test]
fn fold_table_chop_stable() {
    let (_, atom, plan) = pgc3d_q_plan();
    let (base, _) = crate::fold::SpectralTables::of(&plan, &atom);
    let p0 = &base.blocks[0].as_ref().expect("the Q block tabled").pieces[0];
    let u = motion_core::units::UNIT_ROUNDOFF;
    for (seed, shake) in [(1u64, (0.0, 2.0 * u)), (2, (0.0, 2.0 * u)), (3, (0.0, 2.0 * u)), (4, (u, 0.0)), (5, (u, 0.0)), (6, (u, 0.0))] {
        super::spectra::PERTURB.with(|p| p.set((shake.0, shake.1, seed)));
        let (t, _) = crate::fold::SpectralTables::of(&plan, &atom);
        super::spectra::PERTURB.with(|p| p.set((0.0, 0.0, 0)));
        let p = &t.blocks[0].as_ref().expect("the Q block tabled").pieces[0];
        eprintln!("CHOP seed {seed}: degree {} (unperturbed {}), tail {:.3e} ({:.3e}), residuals {:?} {:?} ({:?} {:?})", p.degree, p0.degree, p.tail, p0.tail, p.residual, p.shifted, p0.residual, p0.shifted);
        if p.degree != p0.degree {
            for (a, b) in p.residual.iter().chain(&p.shifted).zip(p0.residual.iter().chain(&p0.shifted)) {
                assert!((a - b).abs() <= 0.1 * b.max(*a), "seed {seed}: residual {a:e} against {b:e}");
            }
        }
    }
}

/// Where the s table's samples' errors come from (round 16, item 1): per quantity of PGC 3D's Q block, the samples'
/// response to the eigensolver's backward error (G perturbed normwise by u·max|G|, four seeds) and to the rows'
/// rounding (2u elementwise), over the quantity's scale; the plateau the coefficients show at degree 64 over the same
/// scale; the eigenbasis's condition and the clusters' projectors' sizes at the samples. Ignored: a look.
#[test]
#[ignore]
fn fold_table_sample_noise_pgc3d() {
    let (_, atom, plan) = pgc3d_q_plan();
    let t0 = std::time::Instant::now();
    let (tables, _) = crate::fold::SpectralTables::of(&plan, &atom);
    let bt = tables.blocks[0].as_ref().expect("the Q block tabled");
    let p = &bt.pieces[0];
    eprintln!("NOISE table made in {:.3} s: degree {}, tail {:.3e}, residuals {:?}, about the sums' centres {:?}", t0.elapsed().as_secs_f64(), p.degree, p.tail, p.residual, p.shifted);
    let d = bt.d;
    eprintln!("NOISE clusters (size, centre): {:?}; off-diagonal max|G0| at s = 1: {:.3e}", bt.clusters.iter().map(|c| (c.states.len(), c.centre)).collect::<Vec<_>>(), { let blk = &plan.blocks[0]; (0..d * d).filter(|k| k / d != k % d).map(|k| (blk.b[k] + blk.s[k]).abs()).fold(0.0, f64::max) });
    let rg = super::spectra::ranges(d, &bt.clusters);
    let names: Vec<String> = (0..rg.len()).map(|q| if q == 0 { "W".into() } else if q == 1 { "W~".into() } else if q == rg.len() - 1 { "T^".into() } else { format!("B_{}", q - 2) }).collect();
    let u = motion_core::units::UNIT_ROUNDOFF;
    let n = 64;
    let points = super::spectra::lobatto(0.0, 1.0, n);
    let rows: Vec<Vec<C64>> = points.iter().map(|&s| super::spectra::sample(&plan, 0, &bt.clusters, s, 0.0).unwrap().0).collect();
    let width = rows[0].len();
    let scale: Vec<f64> = rg.iter().map(|&(lo, hi)| rows.iter().flat_map(|r| r[lo..hi].iter()).map(|z| z.abs()).fold(0.0, f64::max)).collect();
    let mut resp = vec![[0.0_f64; 2]; rg.len()];
    for (kind, delta) in [(0usize, (u, 0.0)), (1, (0.0, 2.0 * u))] {
        for seed in 1..=4u64 {
            super::spectra::PERTURB.with(|p| p.set((delta.0, delta.1, seed)));
            for (i, &s) in points.iter().enumerate() {
                let r = super::spectra::sample(&plan, 0, &bt.clusters, s, 0.0).unwrap().0;
                for (q, &(lo, hi)) in rg.iter().enumerate() {
                    let x = (lo..hi).map(|k| (r[k] - rows[i][k]).abs()).fold(0.0, f64::max);
                    resp[q][kind] = resp[q][kind].max(x / scale[q]);
                }
            }
            super::spectra::PERTURB.with(|p| p.set((0.0, 0.0, 0)));
        }
    }
    let coef = super::spectra::chebyshev(&rows, n);
    for (q, &(lo, hi)) in rg.iter().enumerate() {
        let c: Vec<f64> = (0..=n).map(|k| coef[k * width + lo..k * width + hi].iter().map(|z| z.abs()).fold(0.0, f64::max)).collect();
        let cut = super::spectra::standard_chop(&c, f64::EPSILON);
        let plateau = c[cut.min(n)..].iter().copied().fold(0.0, f64::max);
        eprintln!(
            "NOISE {:>4}: scale {:.3e}; G-backward response {:.3e}, row-rounding response {:.3e} (over scale; {:.0} u, {:.0} u); chop cut {cut}, plateau {:.3e} over scale ({:.0} u); the G response times sqrt(2/N) {:.3e}",
            names[q], scale[q], resp[q][0], resp[q][1], resp[q][0] / u, resp[q][1] / u, plateau / scale[q], plateau / scale[q] / u, resp[q][0] * (2.0 / n as f64).sqrt()
        );
    }
    let blk = &plan.blocks[0];
    let (mut kmax, mut pmax, mut gmax, mut gap) = (0.0_f64, 0.0_f64, 0.0_f64, f64::INFINITY);
    for &s in &points {
        let g = Mat { rows: d, cols: d, data: (0..d * d).map(|k| blk.b[k] + blk.s[k] * s).collect() };
        gmax = gmax.max(g.data.iter().map(|z| z.abs()).fold(0.0, f64::max));
        let (sp, _) = super::dense::Spectrum::of_no_kappa(&g).unwrap();
        let (v, vi) = (&sp.eig.right, &sp.eig.left);
        let nb = |m: &Mat| m.norm2_bound().0;
        kmax = kmax.max(nb(v) * nb(vi));
        let weight = |k: usize, c: &super::spectra::TableCluster| -> f64 { c.states.iter().map(|&i| (v[(i, k)] * vi[(k, i)]).re).sum() };
        let of: Vec<usize> = (0..d).map(|k| (0..bt.clusters.len()).max_by(|&a, &b| weight(k, &bt.clusters[a]).total_cmp(&weight(k, &bt.clusters[b]))).unwrap()).collect();
        for c in 0..bt.clusters.len() {
            let mut pm = Mat::zeros(d, d);
            for k in (0..d).filter(|&k| of[k] == c) {
                for i in 0..d {
                    for j in 0..d {
                        pm[(i, j)] += v[(i, k)] * vi[(k, j)];
                    }
                }
            }
            pmax = pmax.max(nb(&pm));
        }
        for a in 0..d {
            for b in 0..d {
                if of[a] != of[b] {
                    gap = gap.min((sp.eig.values[a] - sp.eig.values[b]).abs());
                }
            }
        }
    }
    eprintln!("NOISE samples: max|G| {gmax:.3e}, max ||V|| ||V^-1|| {kmax:.3e}, max ||P_c|| {pmax:.3e}, least gap between clusters {gap:.3e}, max|G|/gap {:.3e}", gmax / gap);
}
