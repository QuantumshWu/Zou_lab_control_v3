use super::*;
use motion_core::Mat;

#[test]
fn memory_drops_the_trace_mode_and_reads_the_slowest_decay() {
    // Eigenvalues 0 (the trace mode), −0.5, −2: τ_mem = 2.
    assert_eq!(memory_of(&[0.0, 0.5, 2.0], &[0.0, 0.5, 2.0]), 2.0);
    // Only the trace mode: infinite.
    assert!(memory_of(&[1e-18], &[1e-18]).is_infinite());
}

#[test]
fn memory_reads_the_generators_eigenvalues() {
    let lambda = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::new(0.25, 0.0), C64::ZERO, C64::new(-0.25, 0.0)] };
    let (m, _) = memory_of_generator(&lambda);
    assert!((m - 4.0).abs() < 1e-12, "{m}");
}

#[test]
fn window_means_take_the_nodes_inside() {
    let read = |t: f64, v: f64| NodeRead {
        t,
        rows: [vec![v], vec![v + 1.0], vec![v + 2.0]],
        force: [0.0; 3],
        diffusion: [0.0; 3],
        rho: Mat::zeros(1, 1),
        populations: [0.0; motion_atom::GROUND],
    };
    let reads = vec![read(10.0, 1.0), read(11.0, 3.0), read(12.0, 100.0)];
    assert_eq!(window_rows(&reads, 10.0, (0.0, 1.0), 1), Some(vec![3.0]));
    assert_eq!(window_rows(&reads, 10.0, (5.0, 6.0), 0), None);
    assert_eq!(row_gap(&[1.0, 2.0], &[1.5, 0.0]), 2.0);
}

use crate::testing::{hand_blocks, hand_classes, hand_node, N};
use motion_core::expm_eig;

/// The hand node's base at time t (the reference's refinement on).
fn hand_base(t: f64) -> frame::Base {
    let (blocks, counts) = hand_blocks();
    frame::base_of(hand_node(t), &blocks, Some(&counts), &hand_classes(), 1.0).unwrap().0
}

/// The scout's ground block |0⟩⟨0|.
fn ground_zero() -> Vec<C64> {
    let mut g = vec![C64::ZERO; motion_atom::GROUND * motion_atom::GROUND];
    g[0] = C64::ONE;
    g
}

#[test]
fn the_slow_block_separates_and_the_start_lands_on_the_scouts_ground_block() {
    let b = hand_base(0.0);
    let k = cut(&b.moduli, b.floor, b.gap);
    assert!(k >= b.floor);
    let (s, _) = slow(&b, b.order.len());
    let s = s.expect("the hand node separates on its ground-like pairs");
    // At rest without beats L̂̇ = 0: Ẋ = X¹ = 0.
    assert!(parts::max_abs(&s.x1) < 1e-14);
    let frame = Frame { base: b, slow: Some(s) };
    let (st, _) = start::start(&frame, &ground_zero()).unwrap();
    let (full, _) = advance::lift(&frame, &st.rho, Some(&advance::graph(frame.slow.as_ref().unwrap(), 0.0, false)));
    let (rho, _) = frame.base.sector.unembed(&full);
    let tr: f64 = (0..N).map(|i| rho[(i, i)].re).sum();
    assert!((rho[(0, 0)].re / tr - 1.0).abs() < 1e-9 || st.e_fibre > 0.0, "the start's ground block {:?}", rho[(0, 0)]);
    for g in 1..motion_atom::GROUND {
        assert!((rho[(g, g)].re / tr).abs() < 1e-9 + st.e_fibre);
    }
}

#[test]
fn the_walk_on_a_static_path_follows_the_exact_flow() {
    // A path at rest: every node the same; the slow block on its exact invariant manifold, so its rows follow
    // e^{L̂t} of the whole sector to round-off.
    let nodes: Vec<(f64, Vec3, Vec3)> = (0..9).map(|k| (0.5 * k as f64, [0.0; 3], [0.0; 3])).collect();
    let make = |t: f64, _: Vec3, _: Vec3| Ok((hand_base(t), Work::default()));
    let (frames, _) = frame::frames(&nodes, &make, usize::MAX, false).unwrap();
    // Slimmed as made: no separated node keeps its d × d L̂̇ or its whole fold.
    assert!(frames.iter().skip(1).all(|f| f.slow.as_ref().is_some_and(|s| s.fold.full.is_none() && s.l_dot_ix.data.is_empty())));
    assert!(frames.iter().all(|f| f.slow.is_some()));
    let (st, _) = start::start(&frames[0], &ground_zero()).unwrap();
    let (walked, _) = walk(&frames, st.rho.clone(), 1, 1).unwrap();
    let f0 = &frames[0];
    let (full0, _) = advance::lift(f0, &st.rho, Some(&advance::graph(f0.slow.as_ref().unwrap(), 0.0, false)));
    // The whole sector's L̂ of the same node (the walk's frames dropped B and C; the decomposition is deterministic).
    let fresh = hand_base(0.0);
    let sector = &fresh.sector;
    let (mut l, _) = Mat::mul(&sector.b, &sector.c);
    for (i, m) in sector.mu.iter().enumerate() {
        l[(i, i)] += *m;
    }
    let (e, _) = motion_core::eig(&l).unwrap();
    let booked = frames.iter().filter_map(|f| f.slow.as_ref()).map(|s| s.fold.errors.map).fold(0.0, f64::max);
    for (k, read) in walked.reads.iter().enumerate() {
        let (u, _) = expm_eig(&e, read.t);
        let (x, _) = u.apply(&full0);
        let tr = parts::dot(&f0.base.functionals.trace, &x, &mut Work::default()).re;
        for s in 0..N {
            let want = parts::dot(&f0.base.functionals.rows[s], &x, &mut Work::default()).re / tr;
            // To the fold's booked k/k+1 error (the maps stop by riccati's rule, not at round-off).
            assert!((read.rows[1][s] - want).abs() < 1e-8 + booked, "node {k} row {s}: {} against {want} ({booked})", read.rows[1][s]);
        }
    }
    // The stride and the sub-steps change nothing on a frozen generator.
    let (w2, _) = walk(&frames, st.rho.clone(), 2, 2).unwrap();
    for (a, b) in w2.reads.iter().zip(walked.reads.iter().step_by(2)) {
        assert!(row_gap(&a.rows[1], &b.rows[1]) < 1e-9);
    }
}

#[test]
fn a_landing_on_the_slow_manifold_has_no_excess_photons() {
    let b = hand_base(0.0);
    let (s, _) = slow(&b, b.order.len());
    let mut s = s.unwrap();
    motion_model::riccati::dual(s.fold.full.as_mut().unwrap()).unwrap();
    let (full, _) = {
        let frame = Frame { base: hand_base(0.0), slow: Some(s.clone()) };
        let mut x = vec![C64::ZERO; s.p.len()];
        x[0] = C64::ONE;
        advance::lift(&frame, &x, Some(&s.fold.x))
    };
    let (rho, _) = b.sector.unembed(&full);
    let (l, _) = crate::Landing::at(&b.sector, s.fold.full.as_ref().unwrap(), &rho).unwrap();
    assert!(l.excess.abs() < 1e-10, "{l:?}");
    // A landing on a bare ground state is off the manifold: its excess photons are read (finite, signed).
    let mut bare = Mat::zeros(N, N);
    bare[(0, 0)] = C64::ONE;
    let (l, _) = crate::Landing::at(&b.sector, s.fold.full.as_ref().unwrap(), &bare).unwrap();
    assert!(l.excess.is_finite() && l.error >= 0.0);
}

#[test]
fn a_graph_moved_to_its_own_frame_is_itself() {
    let b = hand_base(0.0);
    let (s, _) = slow(&b, b.order.len());
    let s = s.unwrap();
    let (z, _) = frame::transfer_graph(&b, &s, &s.fold.x, &b, &s).unwrap();
    let gap = z.data.iter().zip(&s.fold.x.data).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max);
    assert!(gap < 1e-10, "{gap}");
}

#[test]
fn the_share_is_the_fourth_power_of_the_step_share_of_the_target() {
    // s = √(1/5): s⁴ = 1/25 of 0.05.
    assert!((share() - 0.05 / 25.0).abs() < 1e-15, "{}", share());
}

#[test]
fn memory_at_reads_the_node_frames_fold() {
    // The hand node: its frame's own fold on the cut, τ_mem finite (its slow block decays) and the same as `memory` on
    // that fold.
    let (blocks, counts) = hand_blocks();
    let m = memory_at(hand_node(0.0), &blocks, &hand_classes(), 1.0);
    let b = frame::base_of(hand_node(0.0), &blocks, Some(&counts), &hand_classes(), 1.0).unwrap().0;
    let (s, _) = slow(&b, cut(&b.moduli, b.floor, b.gap));
    let want = memory_of_generator(&s.unwrap().fold.lambda).0;
    assert!(m.is_finite() && m > 0.0, "{m}");
    assert_eq!(m, want);
}

#[test]
fn the_first_maps_check_is_read_while_the_fold_stands() {
    // Per shown row its functional on [0; ΔX̃] and ΔΛ = Λ_{k+1} − Λ_k, as `Fold::lambda_step` gives them column by column.
    let b = hand_base(0.0);
    let (s, _) = slow(&b, b.order.len());
    let s = s.unwrap();
    let k = s.p.len();
    assert_eq!((s.step_rows.rows, s.step_rows.cols), (b.functionals.rows.len(), k));
    assert_eq!((s.step_lambda.rows, s.step_lambda.cols), (k, k));
    let mut e = vec![C64::ZERO; k];
    e[0] = C64::ONE;
    let (col, _) = s.fold.full.as_ref().unwrap().lambda_step(&e);
    for (i, v) in col.iter().enumerate() {
        assert_eq!(*v, s.step_lambda[(i, 0)]);
    }
    assert!(s.memory > 0.0);
}
