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
            Read { t, rows: vec![v], force: [0.0; 3], diffusion: [0.0; 3], rho: None, populations: [0.0; motion_atom::GROUND], trace: 1.0, rate: 0.0, round: 0.0 },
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

/// The reference Site's live heap and its thread time on PGC3D (the coordinator's ruling, round 17): the all-state
/// reference model of PGC3D_1ms, ten nodes 0.25 µs apart on a straight walk, the eight inner ones made into Sites
/// (`Site::make`, F3–F13, both neighbours' Rates). Measurement only (`prof`, run by name, `--release --nocapture`,
/// `--target x86_64-pc-windows-msvc`).
#[cfg(feature = "prof")]
mod site_memory {
    use super::*;
    use std::sync::Arc;

    fn model() -> motion_model::Model {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests/PGC3D_1ms.json");
        let line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let request = motion_atom::Request::from_native(&line).expect("PGC3D_1ms");
        let atom = Arc::new(motion_atom::Atom::of(&request).unwrap().0);
        let scene = Arc::new(motion_atom::Scene::of(&request, &atom).unwrap().0);
        let tweezer = Arc::new(motion_model::Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
        let all = motion_model::Retained { states: (0..motion_atom::STATES).collect() };
        motion_model::Model::build(scene, atom, tweezer, all, None, 1000.0, &|_, _| 10.0).expect("the model").0
    }

    /// The walk's nodes and their Rates (made on the calling thread: the model's pools are per thread).
    fn nodes(model: &motion_model::Model) -> Vec<(motion_model::NodeRef, Rates)> {
        let hm = model.scene().hbar_over_mass();
        let v = [0.1, 0.0, 0.0];
        let kappa = [v[0] / hm, 0.0, 0.0];
        (0..10)
            .map(|i| {
                let t = 0.25 * i as f64;
                let node = model.point_node([0.13 + v[0] * t, -0.07, 0.04], kappa, t, site::READ).expect("the node");
                let (rates, _) = Rates::of(&node, v, t);
                (node, rates)
            })
            .collect()
    }

    /// The slow set's size by the cut at the first inner node.
    fn slow_k(made: &[(motion_model::NodeRef, Rates)], making: &Making<'_>) -> usize {
        let (sector, _) = node_sector(&made[1].0, making).unwrap();
        let c = CutInputs::of_places(sector.pairs(), &sector.mu, &sector.ground_like);
        slow_set::cut(&c.moduli, c.floor, c.gap, 0).expect("a cut")
    }

    /// This thread's CPU time (s), kernel and user.
    fn thread_cpu() -> f64 {
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn GetThreadTimes(thread: isize, creation: *mut u64, exit: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        }
        let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
        // SAFETY: the current thread's pseudo-handle; four FILETIMEs (two u32 each, as one u64 here) written.
        unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
        (k + u) as f64 * 1e-7
    }

    /// The eight inner Sites made `rounds` times: thread CPU ms a Site.
    fn make_all(model: &motion_model::Model, rounds: usize) -> f64 {
        let making = site_making(model, true);
        let made = nodes(model);
        let k = slow_k(&made, &making);
        let start = thread_cpu();
        for _ in 0..rounds {
            for i in 1..9 {
                let (site, _) = Site::make(&made[i].0, Some(&made[i - 1].1), &made[i].1, Some(&made[i + 1].1), &making, k, false, false, false).unwrap();
                assert!(site.is_some_and(|s| s.slow()), "node {i} separates");
            }
        }
        (thread_cpu() - start) / (8 * rounds) as f64 * 1e3
    }

    #[test]
    #[ignore = "measure: the reference Site's live heap and thread time (run by name, --features prof, --release --nocapture)"]
    fn measure_site_memory_and_time() {
        let model = model();
        let making = site_making(&model, true);
        let made = nodes(&model);
        let k = slow_k(&made, &making);
        // The live heap at each step of one Site's making (its fourth inner node), relative to before it.
        let before = crate::memory::live();
        crate::memory::start();
        let (site, _) = Site::make(&made[4].0, Some(&made[3].1), &made[4].1, Some(&made[5].1), &making, k, false, false, false).unwrap();
        let marks = crate::memory::take();
        let kept = crate::memory::live() - before;
        let mut top = (0usize, "");
        eprintln!("PGC3D reference Site (k = {k}): live heap relative to before the making, MB (live at the mark; the peak since the mark before)");
        for (name, live, peak) in &marks {
            eprintln!("  {name:24} live {:6.2}  peak {:6.2}", (*live as f64 - before as f64) / 1e6, (*peak as f64 - before as f64) / 1e6);
            if *peak > top.0 {
                top = (*peak, name);
            }
        }
        eprintln!("  peak {:.2} MB, in the step ending at {:?}; the Site keeps {:.2} MB", (top.0 as f64 - before as f64) / 1e6, top.1, kept as f64 / 1e6);
        drop(site);
        {
            let before = crate::memory::live();
            crate::memory::start();
            let (lab, _) = lab::at(&made[4].0, made[4].1.t);
            crate::memory::mark("lab alone");
            let m = crate::memory::take();
            eprintln!("lab alone: live {:.2} MB, peak {:.2} MB", (m[0].1 - before) as f64 / 1e6, (m[0].2 - before) as f64 / 1e6);
            drop(lab);
        }
        // The eight Sites' numbers, hashed bit for bit (the round's changes leave them as they were).
        let mut hash: u64 = 0xcbf29ce484222325;
        let mut eat = |x: f64| {
            hash ^= x.to_bits();
            hash = hash.wrapping_mul(0x100000001b3);
        };
        for i in 1..9 {
            let (site, _) = Site::make(&made[i].0, Some(&made[i - 1].1), &made[i].1, Some(&made[i + 1].1), &making, k, false, false, false).unwrap();
            let site = site.unwrap();
            let Kind::Slow(sl) = &site.kind else { panic!("node {i} separates") };
            for m in [&site.sector.c, &sl.fold.x, &sl.fold.lambda, &sl.fold.dx, &sl.fold.c_f, &sl.x_dot, &sl.x_ddot, &sl.x1, &sl.z2] {
                for z in &m.data {
                    eat(z.re);
                    eat(z.im);
                }
            }
            for x in [sl.solve_error, sl.memory, sl.fold.c, sl.fold.q_hat, sl.fold.err] {
                eat(x);
            }
            let lab = &site.lab;
            // The jumps as the dense matrices they were (round 18 keeps them sparse; nought elsewhere).
            let dense: Vec<Mat> = lab.jumps.iter().flat_map(|j| [j.dense(None), j.dense(Some(0)), j.dense(Some(1)), j.dense(Some(2))]).collect();
            let mut mats: Vec<&Mat> = vec![&lab.decay];
            mats.extend(dense.iter());
            mats.extend(lab.force.iter().flatten());
            mats.extend(lab.diffusion.iter().flatten());
            for m in mats {
                for z in &m.data {
                    eat(z.re);
                    eat(z.im);
                }
            }
        }
        eprintln!("the eight Sites' bits: {hash:016x}");
        // The readings' jump loops (round 18) on a Site's own state: the record's (ρL†, L·ρL†, the rate and kicks as
        // traces) and the landing's (the kick, Lρ, LρL†), dense as before against the jumps' nonzeros -- the same bits,
        // and the time of each.
        {
            let (site, _) = Site::make(&made[4].0, Some(&made[3].1), &made[4].1, Some(&made[5].1), &making, k, false, false, false).unwrap();
            let site = site.unwrap();
            let n = site.lab.n;
            let mut draw = 0x9e3779b97f4a7c15u64;
            let mut next = || {
                draw = draw.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((draw >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            };
            let a = Mat { rows: n, cols: n, data: (0..n * n).map(|_| C64::new(next(), next())).collect() };
            let (rho, _) = Mat::adjoint_mul(&a, &a);
            let dense_record = |j: &lab::Jump| {
                let (v, g) = (j.dense(None), [j.dense(Some(0)), j.dense(Some(1)), j.dense(Some(2))]);
                let (a_mat, _) = Mat::mul(&rho, &v.adjoint());
                let (lrl, _) = Mat::mul(&v, &a_mat);
                let tr = |x: &Mat| (0..n).fold(C64::ZERO, |s, i| (0..n).fold(s, |s, jj| s.mul_add(x[(i, jj)], a_mat[(jj, i)])));
                let (rate, kicks) = (tr(&v), [tr(&g[0]), tr(&g[1]), tr(&g[2])]);
                (a_mat, lrl, rate, kicks)
            };
            let sparse_record = |j: &lab::Jump| {
                let mut w = Work::default();
                let (a_mat, _) = j.mul_adjoint(&rho);
                let (lrl, _) = j.mul(None, &a_mat);
                let rate = j.trace_with(None, &a_mat, &mut w);
                let kicks = [0, 1, 2].map(|i| j.trace_with(Some(i), &a_mat, &mut w));
                (a_mat, lrl, rate, kicks)
            };
            let dense_landing = |j: &lab::Jump| {
                let v = j.dense(None);
                let (lr, _) = Mat::mul(&v, &rho);
                let rate = trace_adjoint(&v, &lr, &mut Work::default());
                let kicks = [0, 1, 2].map(|i| {
                    let (gr, _) = Mat::mul(&j.dense(Some(i)), &rho);
                    trace_adjoint(&v, &gr, &mut Work::default())
                });
                let (lrl, _) = Mat::mul(&lr, &v.adjoint());
                (lr, lrl, rate, kicks)
            };
            let sparse_landing = |j: &lab::Jump| {
                let mut w = Work::default();
                let (lr, _) = j.mul(None, &rho);
                let rate = j.trace_adjoint(None, &lr, &mut w);
                let kicks = [0, 1, 2].map(|i| {
                    let (gr, _) = j.mul(Some(i), &rho);
                    j.trace_adjoint(None, &gr, &mut w)
                });
                let (lrl, _) = j.mul_adjoint(&lr);
                (lr, lrl, rate, kicks)
            };
            for j in &site.lab.jumps {
                let (x, y) = (dense_record(j), sparse_record(j));
                assert!(x.0 == y.0 && x.1 == y.1 && x.2 == y.2 && x.3 == y.3, "the record's jump loop bit for bit");
                let (x, y) = (dense_landing(j), sparse_landing(j));
                assert!(x.0 == y.0 && x.1 == y.1 && x.2 == y.2 && x.3 == y.3, "the landing's jump loop bit for bit");
            }
            let time = |f: &dyn Fn()| {
                let mut least = f64::INFINITY;
                for _ in 0..20 {
                    let t = std::time::Instant::now();
                    f();
                    least = least.min(t.elapsed().as_secs_f64());
                }
                least * 1e6
            };
            let jumps = &site.lab.jumps;
            let places: usize = jumps.iter().map(|j| j.at.len()).sum();
            eprintln!(
                "readings' jump loops over {} channels ({places} places): the record's dense {:.1} µs, sparse {:.1} µs; the landing's dense {:.1} µs, sparse {:.1} µs",
                jumps.len(),
                time(&|| jumps.iter().for_each(|j| { std::hint::black_box(dense_record(j)); })),
                time(&|| jumps.iter().for_each(|j| { std::hint::black_box(sparse_record(j)); })),
                time(&|| jumps.iter().for_each(|j| { std::hint::black_box(dense_landing(j)); })),
                time(&|| jumps.iter().for_each(|j| { std::hint::black_box(sparse_landing(j)); })),
            );
            let before = crate::memory::live();
            drop(site);
            eprintln!("a Site freed: {:.2} MB", (before - crate::memory::live()) as f64 / 1e6);
        }
        // Thread CPU a Site: one thread, then eight at once.
        let one = make_all(&model, 3);
        let eight: Vec<f64> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8).map(|_| scope.spawn(|| make_all(&model, 3))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mean = eight.iter().sum::<f64>() / 8.0;
        eprintln!("thread CPU a Site: one thread {one:.2} ms; eight at once {mean:.2} ms (each: {:?})", eight.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>());
    }
}

/// The jumps' products on their nonzeros (round 18) are the product kernel's on the dense matrices bit for bit (the
/// AVX2/FMA build; to rounding otherwise): L·ρ, ∂_iL·ρ, A·L†, and the traces tr(L†B), tr(LB), on the hand node's
/// channels and a random state.
#[test]
fn the_jumps_products_on_their_nonzeros_are_the_dense_ones() {
    let (lab, _) = lab::at(&hand_node(0.3), 0.3);
    let n = lab.n;
    let mut x = 0x2545f4914f6cdd1du64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let rho = Mat { rows: n, cols: n, data: (0..n * n).map(|_| C64::new(next(), next())).collect() };
    let same = |a: &Mat, b: &Mat| {
        if cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")) {
            a == b
        } else {
            a.data.iter().zip(&b.data).all(|(p, q)| (*p - *q).abs() <= 1e-14 * (1.0 + q.abs()))
        }
    };
    assert!(!lab.jumps.is_empty());
    for j in &lab.jumps {
        for which in [None, Some(0), Some(1), Some(2)] {
            let d = j.dense(which);
            let (got, _) = j.mul(which, &rho);
            assert!(same(&got, &Mat::mul(&d, &rho).0), "M·ρ");
            let mut w = Work::default();
            let t = j.trace_adjoint(which, &rho, &mut w);
            assert_eq!(t, trace_adjoint(&d, &rho, &mut Work::default()), "tr(M†ρ)");
            let t = j.trace_with(which, &rho, &mut w);
            let want = (0..n).fold(C64::ZERO, |s, i| (0..n).fold(s, |s, k| s.mul_add(d[(i, k)], rho[(k, i)])));
            assert_eq!(t, want, "tr(Mρ)");
        }
        let (got, _) = j.mul_adjoint(&rho);
        assert!(same(&got, &Mat::mul(&rho, &j.dense(None).adjoint()).0), "ρ·L†");
    }
}

/// A cell's Taylor work (spec 16 l.128, the prototype's `taylor_work`): one segment of K terms where Ω̃ vanishes, more
/// as Ω̃ grows; the whole cell's 6d³.
#[test]
fn a_cells_taylor_work_counts_its_segments() {
    let k = 4;
    let mut g0 = Mat::zeros(k, k);
    for i in 0..k {
        g0[(i, i)] = C64::real(-1.0 - i as f64);
    }
    let zero = Mat::zeros(k, k);
    let (quiet, _) = super::cell::cells(&g0, &zero, &zero).unwrap();
    let mut w = Work::default();
    let (mut terms, mut inverse) = (1usize, 1.0_f64);
    while inverse > motion_core::units::UNIT_ROUNDOFF {
        terms += 1;
        inverse /= terms as f64;
    }
    let entries = (k * k) as f64;
    assert_eq!(quiet.taylor_work(0.5, &mut w), motion_core::COMPLEX * entries * terms as f64 + motion_core::ELEMENTARY * entries);
    let mut g1 = Mat::zeros(k, k);
    for z in g1.data.iter_mut() {
        *z = C64::real(100.0);
    }
    let (loud, _) = super::cell::cells(&g0, &g1, &zero).unwrap();
    assert!(loud.taylor_work(0.5, &mut w) > 10.0 * quiet.taylor_work(0.5, &mut w));
    assert!(w.0 > 0.0, "the decomposition and the kernels counted");
    assert_eq!(super::cell::Cell::whole_work(3), motion_core::COMPLEX * 6.0 * 27.0);
}

/// tr(A†B) = Σ conj(a)·b, dense: the reference the sparse jumps' `trace_adjoint` is checked against.
fn trace_adjoint(a: &motion_core::Mat, b: &motion_core::Mat, _work: &mut Work) -> motion_core::C64 {
    let mut s = motion_core::C64::ZERO;
    for (x, y) in a.data.iter().zip(&b.data) {
        s = s.mul_add(x.conj(), *y);
    }
    s
}

/// LIMIT-G: the node's kernels at their sizes on this machine (PGC3D reference: r 64, q 542, s 34, block 24), each
/// timed alone, warm, the least of 50 rounds: what the fold's, C's and the eigenproblems' arithmetic costs when done
/// by the crate's own kernels without the node's copies and allocations.
#[test]
#[ignore = "LIMIT-G timing"]
fn limit_g_node_kernels() {
    use motion_core::{Mat, C64};
    let fill = |r: usize, c: usize, seed: u64| -> Mat {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut m = Mat::zeros(r, c);
        for x in m.data.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let b = ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            *x = C64::new(a, b);
        }
        m
    };
    let best = |f: &mut dyn FnMut()| -> f64 {
        let mut b = f64::INFINITY;
        for _ in 0..50 {
            let t = std::time::Instant::now();
            f();
            b = b.min(t.elapsed().as_secs_f64());
        }
        b * 1e3
    };
    let (r, q, s, n, g) = (64usize, 542usize, 34usize, 24usize, 8usize);
    let cf = fill(r, q, 1);
    let x = fill(q, s, 2);
    let mut out = Mat::zeros(r, s);
    let t_cfx = best(&mut || { let _ = Mat::mul_into(&cf, &x, &mut out); });
    // B_F C_S by the Kronecker form: per slow column U c U† (24×8 · 8×8 · 8×24).
    let u = fill(n, g, 3);
    let cs: Vec<Mat> = (0..s).map(|j| fill(g, g, 10 + j as u64)).collect();
    let uh = Mat { rows: g, cols: n, data: (0..g * n).map(|e| u[(e % n, e / n)].conj()).collect() };
    let mut t1 = Mat::zeros(n, g);
    let mut t2 = Mat::zeros(n, n);
    let t_land = best(&mut || { for c in &cs { let _ = Mat::mul_into(&u, c, &mut t1); let _ = Mat::mul_into(&t1, &uh, &mut t2); } });
    // C by 19 rank-one Kronecker terms on 64 × 576: Σ_k vec(ℓ_k) vec(ℓ̄_k), ℓ_k 8 × 24.
    let ls: Vec<Mat> = (0..19).map(|k| fill(g, n, 100 + k as u64)).collect();
    let mut c = Mat::zeros(g * g, n * n);
    let t_c = best(&mut || {
        for v in c.data.iter_mut() { *v = C64::ZERO; }
        for l in &ls {
            for i in 0..g { for j in 0..g {
                let row = &mut c.data[(i * g + j) * n * n..(i * g + j + 1) * n * n];
                for a in 0..n { let lia = l[(i, a)]; for b in 0..n { row[a * n + b] = row[a * n + b].mul_add(lia, l[(j, b)].conj()); } }
            } }
        }
    });
    let b24 = fill(n, n, 7);
    let t_eig24 = best(&mut || { let _ = motion_core::eig(&b24); });
    let b34 = fill(s, s, 8);
    let t_eig34 = best(&mut || { let _ = motion_core::eig(&b34); });
    eprintln!("LIMITG kernels (ms, least of 50): C_F X (64x542x34, {:.2e} cMAC) {t_cfx:.4} -> {:.3} ns/cMAC; B_F C_S by Kronecker (34 x (24x8x8 + 24x8x24)) {t_land:.4}; C by 19 Kronecker terms (19 x 64 x 576 = {:.2e} cMAC) {t_c:.4}; eig 24x24 {t_eig24:.4}; eig 34x34 {t_eig34:.4}", (r * q * s) as f64, t_cfx * 1e6 / (r * q * s) as f64, (19 * 64 * 576) as f64);
}
