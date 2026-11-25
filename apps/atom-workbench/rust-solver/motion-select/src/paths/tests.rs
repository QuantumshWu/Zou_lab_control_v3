use super::*;
use crate::testing::{hand_blocks, hand_node, N};
use hand::{full, Transfer};
use motion_core::{expm_eig, Mat};
use motion_model::riccati::Rates;
use site::{refill_landing, Kind, Making, Site};

#[test]
fn the_share_is_the_fourth_power_of_the_step_share_of_the_target() {
    // s = √(1/5): s⁴ = 1/25 of 0.05.
    assert!((share() - 0.05 / 25.0).abs() < 1e-15, "{}", share());
}

#[test]
fn window_means_take_the_nodes_inside() {
    let read = |t: f64, v: f64| {
        (
            0usize,
            Read { t, rows: vec![v], force: [0.0; 3], diffusion: [0.0; 3], rho: Mat::zeros(1, 1), populations: [0.0; motion_atom::GROUND], trace: 1.0, rate: 0.0, round: 0.0 },
        )
    };
    let reads = vec![read(10.0, 1.0), read(11.0, 3.0), read(12.0, 100.0)];
    assert_eq!(window_rows(&reads, (10.0, 11.0)), Some(vec![2.0]));
    assert_eq!(window_rows(&reads, (15.0, 16.0)), None);
    assert_eq!(row_gap(&[1.0, 2.0], &[1.5, 0.0]), 2.0);
}

/// The hand node's Site at time t on all its ground-like pairs (the reference's refinement on), static (no neighbours).
fn hand_site(t: f64, dual: bool) -> Site {
    let (blocks, counts) = hand_blocks();
    let shown: Vec<usize> = (0..N).collect();
    let making = Making { blocks: &blocks, ground: Some(counts), hbar_over_mass: 1.0, p_states: &shown, q_states: &[] };
    let node = hand_node(t);
    let (rates, _) = Rates::of(&node, [0.0; 3], t);
    Site::make(&node, None, &rates, None, &making, usize::MAX, false, dual, false).unwrap().0.expect("made")
}

/// The scout's ground block |0⟩⟨0|.
fn ground_zero() -> Vec<C64> {
    let mut g = vec![C64::ZERO; motion_atom::GROUND * motion_atom::GROUND];
    g[0] = C64::ONE;
    g
}

#[test]
fn the_hand_node_separates_and_the_start_lands_on_the_scouts_ground_block() {
    let mut s = hand_site(0.0, true);
    let Kind::Slow(sl) = &s.kind else { panic!("the hand node separates on its ground-like pairs") };
    // At rest without beats L̂̇ = 0: Ẋ = X¹ = 0.
    assert!(sl.x1.data.iter().chain(&sl.x_dot.data).all(|x| x.abs() < 1e-14));
    let (x, e_fibre, _) = start::enter(&mut s, start::Target::Ground(&ground_zero()), site::V, true).unwrap();
    // The lifted bare ground block is the scout's |0⟩⟨0| on what P represents; the rest is booked.
    let Kind::Slow(sl) = &s.kind else { unreachable!() };
    let (lifted, _) = full(&s, &x, Some(&sl.lift(site::V, 0.0, &mut Work::default())));
    let (rho, _) = s.sector.unembed(&lifted);
    assert!((rho[(0, 0)].re - 1.0).abs() < 1e-9 + e_fibre, "{:?} {e_fibre}", rho[(0, 0)]);
    for g in 1..motion_atom::GROUND {
        assert!(rho[(g, g)].abs() < 1e-9 + e_fibre);
    }
    assert!(e_fibre.is_finite() && e_fibre >= 0.0);
}

#[test]
fn the_value_variant_on_a_static_path_follows_the_exact_flow() {
    // A path at rest: every node the same; the slow block on its exact invariant manifold, so its rows follow
    // e^{L̂t} of the whole sector to the fold's booked error.
    let s = hand_site(0.0, false);
    assert!(s.slow(), "separated");
    let mut s = s;
    let (mut x, _, _) = start::enter(&mut s, start::Target::Ground(&ground_zero()), site::V, false).unwrap();
    let Kind::Slow(sl) = &s.kind else { unreachable!() };
    let (start_full, _) = full(&s, &x, Some(&sl.lift(site::V, 0.0, &mut Work::default())));
    let n: usize = s.eig.eig.blocks.iter().map(|b| b.len()).sum();
    let (b, _) = refill_landing(&s.sector, &s.eig, n);
    let (mut l, _) = Mat::mul(&b, &s.sector.c);
    for (i, m) in s.sector.mu.iter().enumerate() {
        l[(i, i)] += *m;
    }
    let (e, _) = motion_core::eig(&l).unwrap();
    let (t, _) = Transfer::of(&s, &s).unwrap();
    let h = 0.5;
    let cell = &sl.cells[0];
    for k in 1..=8 {
        let (u_out, _, _) = cell.map(0.0, 0.5 * h, 1).unwrap();
        let (hand_m, _) = hand::matrix(&t, &s, Some(&sl.lift(site::V, 0.5 * h, &mut Work::default())));
        let (u_in, _, _) = cell.map(-0.5 * h, 0.0, 1).unwrap();
        x = u_in.apply(&hand_m.apply(&u_out.apply(&x).0).0).0;
        let (got, _) = full(&s, &x, Some(&sl.lift(site::V, 0.0, &mut Work::default())));
        let (u, _) = expm_eig(&e, h * k as f64);
        let (want, _) = u.apply(&start_full);
        let (rg, tg, _) = read::rows_of(&s, &got);
        let (rw, tw, _) = read::rows_of(&s, &want);
        for r in 0..N {
            let d = (rg[r].re / tg - rw[r].re / tw).abs();
            assert!(d < 1e-8 + sl.fold.err, "node {k} row {r}: {d} ({})", sl.fold.err);
        }
    }
}

#[test]
fn the_variance_forms_equal_the_direct_variance() {
    // Var_ρ(y) = ¼·y†M·y + ½·Re(yᵀK·y) − (Re y·x)² against tr(H²ρ) − tr(Hρ)², H = (O_y + O_y†)/2, on the hand node's
    // slow block, a complex y and the start's state.
    let s = hand_site(0.0, false);
    assert!(s.slow(), "separated");
    let mut s = s;
    let (x, _, _) = start::enter(&mut s, start::Target::Ground(&ground_zero()), site::V, false).unwrap();
    let Kind::Slow(sl) = &s.kind else { unreachable!() };
    let (lifted, _) = full(&s, &x, Some(&sl.lift(site::V, 0.0, &mut Work::default())));
    let (rho, _) = s.sector.unembed(&lifted);
    let tr: f64 = (0..rho.rows).map(|i| rho[(i, i)].re).sum();
    let rho = Mat { rows: rho.rows, cols: rho.cols, data: rho.data.iter().map(|z| z.scale(1.0 / tr)).collect() };
    let xn: Vec<C64> = lifted.iter().map(|z| z.scale(1.0 / tr)).collect();
    let xn: Vec<C64> = sl.p().iter().map(|&i| xn[i]).collect();
    let y: Vec<C64> = (0..x.len()).map(|j| C64::new(0.3 + 0.1 * j as f64, -0.2 + 0.05 * (j as f64).sin())).collect();
    let (m, k, _) = record::forms(&s, &rho);
    let got = record::variance_of(&y, &m, &k, &xn, &mut Work::default());
    let mut f = vec![C64::ZERO; s.sector.dimension];
    for (yj, &i) in y.iter().zip(sl.p()) {
        f[i] = *yj;
    }
    let (o, _) = s.sector.operator(&f);
    let want = record::variance(&o, &rho, &mut Work::default());
    assert!((got - want).abs() < 1e-12 * (1.0 + want.abs()), "{got} {want}");
}

#[test]
fn a_landing_on_the_slow_manifold_has_no_excess_photons() {
    let s = hand_site(0.0, true);
    let Kind::Slow(sl) = &s.kind else { panic!("separated") };
    let dual = s.dual.as_ref().expect("made at F10");
    let mut x = vec![C64::ZERO; sl.p().len()];
    x[0] = C64::ONE;
    let (on, _) = full(&s, &x, Some(&sl.fold.x));
    let (rho, _) = s.sector.unembed(&on);
    let (l, _) = crate::Landing::at(&s.sector, &s.eig, &sl.fold, dual, &rho).unwrap();
    assert!(l.excess.abs() < 1e-10, "{l:?}");
    // A landing on a bare ground state is off the manifold: its excess photons are read (finite, signed).
    let mut bare = Mat::zeros(N, N);
    bare[(0, 0)] = C64::ONE;
    let (l, _) = crate::Landing::at(&s.sector, &s.eig, &sl.fold, dual, &bare).unwrap();
    assert!(l.excess.is_finite() && l.error >= 0.0);
}

#[test]
fn memory_at_reads_the_node_folds_decay() {
    let (blocks, _) = hand_blocks();
    let m = memory_at(&hand_node(0.0), &blocks, 1.0);
    assert!(m.is_finite() && m > 0.0, "{m}");
}


/// The pre-scan's cut inputs from the μ part (`node_spectrum`) are bit for bit those of the whole sector the pre-scan
/// made before the split (`node_sector`, `Sector::of`): the ground-like |μ| in order, the floor and the gap.
#[test]
fn the_pre_scans_cut_inputs_from_the_spectrum_are_the_sectors() {
    let (blocks, _) = hand_blocks();
    let ground: Vec<usize> = blocks.iter().map(|b| b.iter().filter(|&&i| i < motion_atom::GROUND).count()).collect();
    for (t, refined) in [(0.0, true), (0.4, true), (0.4, false)] {
        let making = Making { blocks: &blocks, ground: refined.then(|| ground.clone()), hbar_over_mass: 1.0, p_states: &[], q_states: &[] };
        let node = hand_node(t);
        let (spectrum, ws) = node_spectrum(&node, &making).unwrap();
        let (sector, w) = node_sector(&node, &making).unwrap();
        assert!(ws.0 < w.0, "t {t}: the pre-scan's work {ws:?} against the sector's {w:?}");
        let (a, b) = (CutInputs::of(&spectrum), CutInputs::of_places(sector.pairs(), &sector.mu, &sector.ground_like));
        let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
        assert!(!a.moduli.is_empty());
        assert_eq!(bits(&a.moduli), bits(&b.moduli), "t {t}: the moduli");
        assert_eq!((a.floor.to_bits(), a.gap.to_bits()), (b.floor.to_bits(), b.gap.to_bits()), "t {t}: the floor and the gap");
    }
}

#[test]
fn the_hand_over_matrix_by_one_product_is_the_column_by_column_one() {
    let (blocks, counts) = hand_blocks();
    let shown: Vec<usize> = (0..N).collect();
    let making = Making { blocks: &blocks, ground: Some(counts), hbar_over_mass: 1.0, p_states: &shown, q_states: &[] };
    let site_at = |t: f64, k: usize| {
        let node = hand_node(t);
        let (rates, _) = Rates::of(&node, [0.0; 3], t);
        Site::make(&node, None, &rates, None, &making, k, false, false, false).ok().and_then(|x| x.0)
    };
    let mut slow_seen = false;
    for k in (1..=16).chain([usize::MAX]) {
        let (Some(a), Some(b)) = (site_at(0.0, k), site_at(0.1, k)) else { continue };
        let z = match &a.kind {
            Kind::Slow(s) => {
                slow_seen = true;
                Some(s.lift(V, 0.05, &mut motion_core::Work::default()))
            }
            Kind::Whole(_) => None,
        };
        let (t, _) = Transfer::of(&a, &b).unwrap();
        let (m, _) = hand::matrix(&t, &a, z.as_ref());
        let sa = match &a.kind {
            Kind::Slow(s) => s.p().len(),
            Kind::Whole(_) => a.sector.dimension,
        };
        assert_eq!(m.cols, sa);
        for j in 0..sa {
            let mut e = vec![C64::ZERO; sa];
            e[j] = C64::ONE;
            let (w, _) = full(&a, &e, z.as_ref());
            let (col, _) = t.apply(&w);
            for (i, v) in col.iter().enumerate() {
                let scale = col.iter().map(|x| x.abs()).fold(1.0f64, f64::max);
                assert!((m[(i, j)] - *v).abs() <= 1e-13 * scale, "k {k} ({i}, {j}): {:?} {:?}", m[(i, j)], v);
            }
        }
    }
    assert!(slow_seen, "a slow site among the cuts");
}
