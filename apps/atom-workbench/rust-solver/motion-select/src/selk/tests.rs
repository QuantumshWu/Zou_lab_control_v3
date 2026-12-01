//! LIMIT-K research tests (ignored; run by name, `--release --nocapture --test-threads=1`). Inputs by environment:
//! ZLC_KSCENE (request file stem under motion/refs/requests, default PGC3D_1ms), ZLC_KPATHS_FILE (a `dump_paths`
//! file), ZLC_KPATH (the path's index, default 0), ZLC_KNODES (nodes taken, default all), ZLC_KROUNDS (timing rounds).

use super::kernel::{self, KNode, Opts, Scratch, Tally};
use super::walk;
use crate::paths::read::Read;
use crate::paths::site::{Kind, Making, Site, READ};
use motion_atom::GROUND;
use motion_core::{Mat, C64};
use motion_model::riccati::Rates;
use motion_model::{Model, NodeRef, Retained};
use std::sync::Arc;

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

/// The product's frozen node with K_f off its own fold (LIMIT_Y2's K4 setting).
fn set_frozen() {
    if let Some(m) = std::env::var("ZLC_KTMIN").ok().and_then(|v| v.parse().ok()) {
        NALLOC_MIN.store(m, std::sync::atomic::Ordering::Relaxed);
    }
    let orders = std::env::var("ZLC_KORDERS").is_ok();
    for (k, v) in [("ZLC_NOORDERS", "1"), ("ZLC_LEAN", "1"), ("ZLC_FASTK", "1"), ("ZLC_YKF", "reuse")] {
        if orders && (k == "ZLC_NOORDERS" || k == "ZLC_LEAN") {
            continue;
        }
        if std::env::var(k).is_err() {
            std::env::set_var(k, v);
        }
    }
}

/// The scene's reference (every state) and G (the ground states), as the solve builds them.
fn models() -> (Model, Model) {
    let name = env_or("ZLC_KSCENE", "PGC3D_1ms");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../motion/refs/requests/{name}.json"));
    let line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let request = motion_atom::Request::from_native(&line).expect("the request");
    let duration = *request.times_us.last().unwrap();
    let atom = Arc::new(motion_atom::Atom::of(&request).unwrap().0);
    let scene = Arc::new(motion_atom::Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(motion_model::Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let hm = scene.hbar_over_mass();
    let memory = |node: &motion_model::Node, blocks: &[Vec<usize>]| crate::paths::memory_at(node, blocks, hm);
    let all = Retained { states: (0..motion_atom::STATES).collect() };
    let ground = Retained { states: (0..GROUND).collect() };
    let r = Model::build(scene.clone(), atom.clone(), tweezer.clone(), all, None, duration, &memory).unwrap().0;
    let g = Model::build(scene, atom, tweezer, ground, None, duration, &memory).unwrap().0;
    // LIMIT-K round 5 (item 3): ZLC_KMODEL=g puts the candidate G where the tests take the reference.
    if std::env::var("ZLC_KMODEL").as_deref() == Ok("g") {
        return (g, r);
    }
    (r, g)
}

fn making(model: &Model) -> Making<'_> {
    let blocks = &model.structure().blocks;
    let states = &model.retained().states;
    Making {
        blocks,
        ground: Some(blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < GROUND).count()).collect()),
        hbar_over_mass: model.scene().hbar_over_mass(),
        p_states: states,
        q_states: &model.fold_plan().q,
    }
}

fn ground_counts(model: &Model) -> Vec<usize> {
    let blocks = &model.structure().blocks;
    let states = &model.retained().states;
    blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < GROUND).count()).collect()
}

/// The path and its nodes (taken ZLC_KNODES).
fn the_path() -> (crate::paths::Paths, crate::paths::Path) {
    let file = std::env::var("ZLC_KPATHS_FILE").expect("ZLC_KPATHS_FILE");
    let paths = super::load_paths(&file).unwrap();
    let k: usize = env_or("ZLC_KPATH", "0").parse().unwrap();
    let mut path = paths.set.paths[k].clone();
    if let Ok(nn) = std::env::var("ZLC_KNODES") {
        let nn: usize = nn.parse().unwrap();
        path.nodes.truncate(nn);
    }
    (paths, path)
}

fn point_nodes(model: &Model, path: &crate::paths::Path) -> Vec<NodeRef> {
    // LIMIT-K round 6 (item 3, ZLC_K6SEL): the prototype's point node (no lift, D's diagonal alone).
    if std::env::var("ZLC_K6SEL").is_ok() {
        let sel = motion_model::Making { lift: false, probes: motion_model::Probing::ALL };
        return path.nodes.iter().map(|&(t, r, kappa)| motion_model::with_diag_probes(|| model.point_node(r, kappa, t, sel)).expect("the node")).collect();
    }
    path.nodes.iter().map(|&(t, r, kappa)| model.point_node(r, kappa, t, READ).expect("the node")).collect()
}

/// Pin the calling thread to one CPU.
fn pin(cpu: usize) {
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
        fn GetCurrentProcess() -> isize;
        fn SetProcessAffinityMask(process: isize, mask: usize) -> i32;
    }
    // SAFETY: the current process's and thread's pseudo-handles and a mask of one existing CPU (every thread of the
    // process, the pool's too, on that CPU).
    unsafe {
        SetProcessAffinityMask(GetCurrentProcess(), 1usize << cpu);
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
    }
}

/// Seconds on a monotonic clock (the timing tests pin their thread; GetThreadTimes ticks at 15.6 ms).
fn thread_cpu() -> f64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

/// This thread's CPU seconds (coarse).
#[allow(dead_code)]
fn thread_cpu_os() -> f64 {
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadTimes(thread: isize, creation: *mut u64, exit: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the current thread's pseudo-handle; four FILETIMEs written.
    unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    (k + u) as f64 * 1e-7
}

fn rel(a: &Mat, b: &Mat) -> f64 {
    if a.data.len() != b.data.len() {
        return f64::NAN;
    }
    let scale = b.data.iter().map(|z| z.abs()).fold(0.0, f64::max).max(1e-300);
    a.data.iter().zip(&b.data).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / scale
}

fn product_site(node: &NodeRef, mk: &Making<'_>, k: usize) -> Site {
    let v = node.kappa.map(|x| mk.hbar_over_mass * x);
    let rates = if std::env::var("ZLC_KORDERS").is_ok() { Rates::of(node, v, node.t).0 } else { Rates::bare(node.t, v) };
    let (site, _) = Site::make(node, None, &rates, None, mk, k, false, false, false).expect("the product's site");
    site.expect("separated")
}

/// The node's quantities against the product's (`Site::make` frozen, K_f reused): P, X₁, Λ₁, ΔX, Y (where checked),
/// K_f -- the largest elementwise difference relative to the product's largest element.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_node_check() {
    set_frozen();
    let (reference, _) = models();
    let (_, path) = the_path();
    let nodes = point_nodes(&reference, &path);
    let mk = making(&reference);
    let k = std::env::var("ZLC_KK").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| crate::paths::study_cut(&nodes[0], &mk).expect("a cut"));
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let o = Opts { k, kf: true, judge: true, dual_map: true };
    let mut sc = Scratch::default();
    let mut tally = Tally::default();
    let mut worst = [0.0f64; 6];
    for (i, node) in nodes.iter().enumerate() {
        let site = product_site(node, &mk, k);
        let Kind::Slow(sl) = &site.kind else { panic!("node {i} not slow") };
        let kn: KNode = kernel::build(node, blocks, &ground, &o, &mut sc, &mut tally).unwrap();
        assert_eq!(kn.places.len(), site.sector.dimension, "node {i}: the sectors");
        let rank: std::collections::HashMap<usize, usize> = kn.places.iter().enumerate().map(|(k, &pl)| (pl, k)).collect();
        let pr: Vec<usize> = kn.p.iter().map(|pl| rank[pl]).collect();
        assert_eq!(pr, sl.fold.p, "node {i}: the slow sets");
        let mu_prod: Vec<C64> = sl.fold.p.iter().map(|&pl| site.sector.mu[pl]).collect();
        let dmu = kn.mu_s.iter().zip(&mu_prod).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max) / mu_prod.iter().map(|z| z.abs()).fold(0.0, f64::max);
        let dxx = rel(&kn.x, &sl.fold.x);
        let dl = rel(&kn.lambda, &sl.fold.lambda);
        let ddx = rel(&kn.dx, &sl.fold.dx);
        let dkf = match (&kn.kf, &site.lab.fast) {
            (Some(a), Some(b)) => (0..3).map(|ax| rel(&a[ax], &b[ax])).fold(0.0, f64::max),
            _ => f64::NAN,
        };
        let ydy = if kn.dy.data.is_empty() { f64::NAN } else { kn.dy.data.iter().map(|z| z.abs()).fold(0.0, f64::max) / kn.y.data.iter().map(|z| z.abs()).fold(0.0, f64::max) };
        for (w, v) in worst.iter_mut().zip([dmu, dxx, dl, ddx, dkf, ydy]) {
            *w = w.max(v);
        }
        if i < 3 || i % 50 == 0 {
            eprintln!("KCHECK node {i} |X1| {:.3e} |Lambda1| {:.3e} |dX| {:.3e}", kn.x.data.iter().map(|z| z.abs()).fold(0.0, f64::max), kn.lambda.data.iter().map(|z| z.abs()).fold(0.0, f64::max), kn.dx.data.iter().map(|z| z.abs()).fold(0.0, f64::max));
            eprintln!("KCHECK node {i} t {:.4} s {} q {}: mu {dmu:.2e} X1 {dxx:.2e} Lambda1 {dl:.2e} dX {ddx:.2e} Kf {dkf:.2e} | dual |Y2-Y1|/|Y1| {ydy:.2e}", node.t, kn.p.len(), kn.q.len());
        }
    }
    eprintln!("KCHECK worst over {} nodes (k {k}): mu {:.2e} X1 {:.2e} Lambda1 {:.2e} dX {:.2e} Kf {:.2e} | dual's next iterate {:.2e}", nodes.len(), worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]);
    eprintln!("KCHECK tally {}", tally.line());
}

/// The node's thread time, pinned (ZLC_KCPU, default 1), the least of ZLC_KROUNDS rounds over the path's nodes: the
/// point node, the product's frozen Site (with K_f reused), and the prototype's node with and without K_f.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_node_time() {
    set_frozen();
    let cpu: usize = env_or("ZLC_KCPU", "1").parse().unwrap();
    pin(cpu);
    let rounds: usize = env_or("ZLC_KROUNDS", "5").parse().unwrap();
    let (reference, _) = models();
    let (_, path) = the_path();
    let mk = making(&reference);
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    // Warm: one round of everything.
    let nodes = point_nodes(&reference, &path);
    let k = std::env::var("ZLC_KK").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| crate::paths::study_cut(&nodes[0], &mk).expect("a cut"));
    let count = nodes.len() as f64;
    let mut best = [f64::INFINITY; 5];
    let mut sc = Scratch::default();
    let mut tallies = [Tally::default(), Tally::default(), Tally::default()];
    for round in 0..rounds {
        let t0 = thread_cpu();
        let made = point_nodes(&reference, &path);
        let t1 = thread_cpu();
        for node in &made {
            let _ = product_site(node, &mk, k);
        }
        let t2 = thread_cpu();
        let mut tl = Tally::default();
        for node in &made {
            let _ = kernel::build(node, blocks, &ground, &Opts { k, kf: true, judge: true, dual_map: false }, &mut sc, &mut tl).unwrap();
        }
        let t3 = thread_cpu();
        let mut tn = Tally::default();
        for node in &made {
            let _ = kernel::build(node, blocks, &ground, &Opts { k, kf: false, judge: true, dual_map: false }, &mut sc, &mut tn).unwrap();
        }
        let t4 = thread_cpu();
        let mut tm = Tally::default();
        for node in &made {
            let _ = kernel::build(node, blocks, &ground, &Opts { k, kf: false, judge: false, dual_map: false }, &mut sc, &mut tm).unwrap();
        }
        let t5 = thread_cpu();
        let per = [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4].map(|x| x / count * 1e3);
        eprintln!("KTIME round {round}: ms/node point {:.4} product-site {:.4} proto(Kf+judge) {:.4} proto(judge) {:.4} proto(Lambda only) {:.4}", per[0], per[1], per[2], per[3], per[4]);
        for (b, p) in best.iter_mut().zip(per) {
            *b = b.min(p);
        }
        if per[2] <= best[2] {
            tallies[0] = tl;
        }
        if per[3] <= best[3] {
            tallies[1] = tn;
        }
        if per[4] <= best[4] {
            tallies[2] = tm;
        }
    }
    eprintln!("KTIME best of {rounds} over {} nodes (cpu {cpu}, k {k}): ms/node point {:.4} product-site {:.4} proto(Kf+judge) {:.4} proto(judge) {:.4} proto(Lambda only) {:.4}", nodes.len(), best[0], best[1], best[2], best[3], best[4]);
    eprintln!("KTIME parts (Kf+judge) {}", tallies[0].line());
    eprintln!("KTIME parts (judge) {}", tallies[1].line());
    eprintln!("KTIME parts (Lambda) {}", tallies[2].line());
    // LIMIT-K round 8 (ZLC_KPAR=n): the same nodes' kernels made by n threads at once, each pinned to one core of
    // ZLC_K8MASK (hex), each with its own scratch: the per-node cost when n cores run nodes side by side (no walk, no
    // nodes kept) -- the share of the parallel runs' extra CPU that the node alone carries.
    if let Some(np) = std::env::var("ZLC_KPAR").ok().and_then(|v| v.parse::<usize>().ok()) {
        use rayon::prelude::*;
        let mask = std::env::var("ZLC_K8MASK").ok().and_then(|v| usize::from_str_radix(&v, 16).ok()).unwrap_or(0x3C03);
        let cores: Vec<usize> = (0..64).filter(|b| mask >> b & 1 == 1).collect();
        let list = cores.clone();
        // The process's affinity back to the mask (`pin` above set it to one core), then each thread to its own core.
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
            fn GetCurrentProcess() -> isize;
            fn SetProcessAffinityMask(process: isize, mask: usize) -> i32;
        }
        // SAFETY: pseudo-handles and masks of existing CPUs.
        unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(np)
            .start_handler(move |i| unsafe {
                SetThreadAffinityMask(GetCurrentThread(), 1usize << list[i % list.len()]);
            })
            .build()
            .unwrap();
        let mut bestp = f64::INFINITY;
        for round in 0..rounds {
            let t0 = std::time::Instant::now();
            let cpu: f64 = pool.install(|| {
                nodes
                    .par_iter()
                    .map_init(
                        || (Scratch::default(), Tally::default()),
                        |(sc, tl), node| {
                            let c0 = thread_cpu();
                            let _ = kernel::build(node, blocks, &ground, &Opts { k, kf: true, judge: true, dual_map: false }, sc, tl).unwrap();
                            thread_cpu() - c0
                        },
                    )
                    .sum()
            });
            let wall = t0.elapsed().as_secs_f64();
            let per = cpu / count * 1e3;
            bestp = bestp.min(per);
            eprintln!("KPAR round {round}: {np} threads on cores {cores:?}: wall {wall:.3} s, per node on its own core {:.4} ms (each thread alone on its core: its elapsed time), wall x threads {:.4} ms/node", per, wall * np as f64 / count * 1e3);
        }
        eprintln!("KPAR best of {rounds}: {np} threads: {bestp:.4} ms/node against one thread {:.4}", best[2]);
    }
}

/// The value variant along the path: the product's scan (frozen, K_f reused) against the prototype's walk on its own
/// nodes; every node's readings compared.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_walk() {
    set_frozen();
    pin(env_or("ZLC_KCPU", "1").parse().unwrap());
    let (reference, _) = models();
    let (paths, path) = the_path();
    let mk = making(&reference);
    let nodes = point_nodes(&reference, &path);
    let k = std::env::var("ZLC_KK").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| crate::paths::study_cut(&nodes[0], &mk).expect("a cut"));
    drop(nodes);
    let one = crate::paths::Paths { set: crate::paths::PathSet { paths: vec![path.clone()] }, ..paths.clone() };
    let t0 = std::time::Instant::now();
    let scanned = crate::paths::scan::scan(&one, &path, &reference, true, k, false, false, paths.substeps, 0, crate::paths::scan::Begin::Scout(path.ground.clone()), &[], None, &crate::paths::Width::fixed(1)).expect("the product's scan");
    let t_prod = t0.elapsed().as_secs_f64();
    let reads: &Vec<(usize, Read)> = &scanned.reads[if std::env::var("ZLC_KLAG").is_ok() { crate::paths::site::A } else { crate::paths::site::V }];
    // V against A on the product's own scan (the reference's part of e_ad), where orders are solved.
    if std::env::var("ZLC_KLAG").is_ok() {
        let (rv, ra) = (&scanned.reads[crate::paths::site::V], &scanned.reads[crate::paths::site::A]);
        let mut w = [0.0f64; 4];
        for ((_, a), (_, b)) in rv.iter().zip(ra) {
            let drows = a.rows.iter().zip(&b.rows).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            let drate = (a.rate - b.rate).abs() / a.rate.abs();
            let fs = a.force.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
            let ds = a.diffusion.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
            let df = a.force.iter().zip(&b.force).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / fs;
            let dd = a.diffusion.iter().zip(&b.diffusion).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / ds;
            for (x, v) in w.iter_mut().zip([drows, drate, df, dd]) {
                *x = x.max(v);
            }
        }
        eprintln!("KWALK product V vs A per node (the reference's second-order part): rows {:.2e} rate {:.2e} force {:.2e} D {:.2e}", w[0], w[1], w[2], w[3]);
    }
    // The prototype.
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let o = Opts { k, kf: true, judge: true, dual_map: false };
    let mut sc = Scratch::default();
    let mut tally = Tally::default();
    let t1 = std::time::Instant::now();
    let nodes = point_nodes(&reference, &path);
    let t_points = t1.elapsed().as_secs_f64();
    let lag = std::env::var("ZLC_KLAG").is_ok();
    let hm = mk.hbar_over_mass;
    let kn: Vec<KNode> = nodes.iter().map(|nd| kernel::build_with(nd, lag.then(|| nd.kappa.map(|x| hm * x)), blocks, &ground, &o, &mut sc, &mut tally).unwrap()).collect();
    let t_nodes = t1.elapsed().as_secs_f64() - t_points;
    let t2 = std::time::Instant::now();
    let start = reads.first().map(|r| r.0).unwrap_or(0);
    let mut x = walk::enter(&kn[start], &path.ground, lag).unwrap();
    let mut mine: Vec<(usize, walk::KRead)> = Vec::new();
    let mut cm_walk = 0.0;
    let (r0, c) = walk::read(&kn[start], &x, lag);
    cm_walk += c;
    mine.push((start, r0));
    for i in start + 1..kn.len() {
        let (x2, c) = walk::advance(&kn[i - 1], &kn[i], &x, lag);
        cm_walk += c;
        x = x2;
        let (r, c) = walk::read(&kn[i], &x, lag);
        cm_walk += c;
        mine.push((i, r));
    }
    let t_walk = t2.elapsed().as_secs_f64();
    let t_mine = t1.elapsed().as_secs_f64();
    // The product's Sites alone on the same thread (frozen, K_f reused), to split its scan into Sites and walk.
    let t3 = std::time::Instant::now();
    for nd in &nodes {
        let _ = product_site(nd, &mk, k);
    }
    let t_sites = t3.elapsed().as_secs_f64();
    let nn = nodes.len() as f64;
    eprintln!("KWALKTIME ms/node: product scan {:.4} (its Sites alone {:.4}, so walk {:.4}); prototype points {:.4} nodes {:.4} walk {:.4}", t_prod / nn * 1e3, t_sites / nn * 1e3, (t_prod - t_sites - t_points) / nn * 1e3, t_points / nn * 1e3, t_nodes / nn * 1e3, t_walk / nn * 1e3);
    let mut worst = [0.0f64; 6];
    let mut out = String::new();
    for ((i, pr), (j, mr)) in reads.iter().zip(&mine) {
        assert_eq!(i, j);
        let drows = pr.rows.iter().zip(&mr.rows).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let drate = (pr.rate - mr.rate).abs() / pr.rate.abs();
        let fs = pr.force.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
        let dforce = pr.force.iter().zip(&mr.force).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / fs;
        let ds = pr.diffusion.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
        let ddiff = pr.diffusion.iter().zip(&mr.diffusion).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / ds;
        let fastshare = mr.fast.iter().map(|x| x.abs()).fold(0.0, f64::max) / ds;
        let dtrace = (pr.trace - mr.trace).abs();
        for (w, v) in worst.iter_mut().zip([drows, drate, dforce, ddiff, fastshare, dtrace]) {
            *w = w.max(v);
        }
        out += &format!("{}\t{:.6}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\n", i, pr.t, drows, drate, dforce, ddiff, pr.rate, pr.force[0], pr.force[1], pr.force[2], pr.diffusion[0], pr.diffusion[1], pr.diffusion[2]);
    }
    if let Ok(f) = std::env::var("ZLC_KWALK_OUT") {
        std::fs::write(f, format!("node\tt\tdrows\tdrate_rel\tdforce_rel\tddiff_rel\trate\tF0\tF1\tF2\tD0\tD1\tD2\n{out}")).unwrap();
    }
    eprintln!("KWALK {} nodes (from {start}, k {k}): worst |d rows| {:.2e}, rate {:.2e}, force {:.2e}, D (with Kf) {:.2e}; Kf share of D up to {:.3}; trace {:.2e}", mine.len(), worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]);
    eprintln!("KWALK wall: product scan {t_prod:.3} s; prototype nodes + walk {t_mine:.3} s; walk {:.3e} cmac/node", cm_walk / mine.len() as f64);
    eprintln!("KWALK tally {}", tally.line());
}

/// The matrix-free following on a node's state x (§3 of LIMIT_K): y = X₁x against its expansion in μ_s/μ_f,
/// y_K = −Σ_{k≤K} μ_F^{−(k+1)} ⊙ [B·C_S(μ_S^k ⊙ x)]_Q, and the slow generator's refill part B_S·C_F·y against
/// B_S·C_F·y_K. Returns (max|μ_S|/min|μ_F|, relative errors of y_K, of Λx's refill part, K = 0..7).
fn matrix_free(kn: &KNode, x: &[C64]) -> (f64, [f64; 8], [f64; 8]) {
    let (m, s, g) = (kn.m, kn.p.len(), kn.wg.cols);
    let qn = kn.q.len();
    let land = |u: &[C64]| -> Mat {
        let gm = Mat { rows: g, cols: g, data: u.to_vec() };
        let (t1, _) = Mat::mul(&kn.wg, &gm);
        Mat::mul(&t1, &kn.wg.adjoint()).0
    };
    let y: Vec<C64> = (0..qn).map(|f| (0..s).fold(C64::ZERO, |a, j| a.mul_add(kn.x.data[f * s + j], x[j]))).collect();
    let refill_p = |yy: &[C64]| -> Vec<C64> {
        let u: Vec<C64> = (0..kn.c_f.rows).map(|i| (0..qn).fold(C64::ZERO, |a, f| a.mul_add(kn.c_f.data[i * qn + f], yy[f]))).collect();
        let l = land(&u);
        kn.p.iter().map(|&pl| l.data[pl]).collect()
    };
    let norm = |v: &[C64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let ry = refill_p(&y);
    // The whole refill part B_S(C_S x + C_F y) for scale.
    let csx: Vec<C64> = (0..kn.c_s.rows).map(|i| (0..s).fold(C64::ZERO, |a, j| a.mul_add(kn.c_s.data[i * s + j], x[j]))).collect();
    let lp = land(&csx);
    let whole: Vec<C64> = kn.p.iter().zip(&ry).map(|(&pl, r)| lp.data[pl] + *r).collect();
    let ratio = kn.mu_s.iter().map(|z| z.abs()).fold(0.0, f64::max) / kn.mu_f.iter().map(|z| z.abs()).fold(f64::INFINITY, f64::min);
    let mut ey = [0.0; 8];
    let mut el = [0.0; 8];
    let mut yk = vec![C64::ZERO; qn];
    let mut v: Vec<C64> = x.to_vec();
    for k in 0..8 {
        let u: Vec<C64> = (0..kn.c_s.rows).map(|i| (0..s).fold(C64::ZERO, |a, j| a.mul_add(kn.c_s.data[i * s + j], v[j]))).collect();
        let l = land(&u);
        for (f, &pl) in kn.q.iter().enumerate() {
            let mut pw = C64::ONE;
            for _ in 0..=k {
                pw = pw * kn.mu_f[f];
            }
            yk[f] = yk[f] - l.data[pl] / pw;
        }
        let d: Vec<C64> = yk.iter().zip(&y).map(|(a, b)| *a - *b).collect();
        ey[k] = norm(&d) / norm(&y);
        el[k] = norm(&refill_p(&d)) / norm(&whole);
        for (vj, mu) in v.iter_mut().zip(&kn.mu_s) {
            *vj = *vj * *mu;
        }
    }
    (ratio, ey, el)
}

/// §3: the matrix-free following and the number of Λ applications the advance takes, along the path's walk.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_matrix_free() {
    set_frozen();
    std::env::set_var("ZLC_KKEEP", "1");
    let (reference, _) = models();
    let (_, path) = the_path();
    let mk = making(&reference);
    let nodes = point_nodes(&reference, &path);
    let k = std::env::var("ZLC_KK").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| crate::paths::study_cut(&nodes[0], &mk).expect("a cut"));
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let o = Opts { k, kf: false, judge: false, dual_map: false };
    let mut sc = Scratch::default();
    let mut tally = Tally::default();
    let kn: Vec<KNode> = nodes.iter().map(|nd| kernel::build(nd, blocks, &ground, &o, &mut sc, &mut tally).unwrap()).collect();
    let mut x = walk::enter(&kn[0], &path.ground, false).unwrap();
    let (mut wr, mut wy, mut wl) = (0.0f64, [0.0f64; 8], [0.0f64; 8]);
    let mut apps = 0.0;
    let mut normd = 0.0f64;
    let s = kn[0].p.len() as f64;
    for i in 0..kn.len() {
        if i > 0 {
            let delta = 0.5 * (kn[i].t - kn[i - 1].t);
            let (_, c1) = walk::expmv(&kn[i - 1].lambda, delta, &x);
            let (_, c2) = walk::expmv(&kn[i].lambda, delta, &x);
            apps += (c1 + c2) / (s * s);
            let n1 = (0..kn[i].lambda.cols).map(|j| (0..kn[i].lambda.rows).map(|r| kn[i].lambda.data[r * kn[i].lambda.cols + j].abs()).sum::<f64>()).fold(0.0, f64::max) * delta;
            normd = normd.max(n1);
            let (x2, _) = walk::advance(&kn[i - 1], &kn[i], &x, false);
            x = x2;
        }
        let (ratio, ey, el) = matrix_free(&kn[i], &x);
        wr = wr.max(ratio);
        for kk in 0..8 {
            wy[kk] = wy[kk].max(ey[kk]);
            wl[kk] = wl[kk].max(el[kk]);
        }
    }
    let n = kn.len() as f64;
    eprintln!("KMF {} nodes: max |mu_S|/min |mu_F| {wr:.4}; largest ||Lambda delta||_1 (delta = h/2) {normd:.3}; Lambda applications per stretch (two half cells, Taylor to round-off) {:.1}", kn.len(), apps / (n - 1.0));
    for kk in 0..8 {
        eprintln!("KMF K {kk}: worst relative error of y_K {:.3e}; of the refill part of Lambda x {:.3e}", wy[kk], wl[kk]);
    }
}

/// Whether the jump operators' values change along the path (the refill's Kraus set made once a model if not), and
/// the refill's Kraus rank (the Gram matrix of the channels' values).
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_kraus() {
    set_frozen();
    let (reference, _) = models();
    let (_, path) = the_path();
    let nodes = point_nodes(&reference, &path);
    let labs: Vec<crate::paths::lab::Lab> = nodes.iter().map(|nd| crate::paths::lab::at(nd, nd.t).0).collect();
    let mut worst = 0.0f64;
    let scale = labs[0].jumps.iter().flat_map(|j| j.value.iter()).map(|z| z.abs()).fold(0.0, f64::max);
    for l in &labs[1..] {
        for (a, b) in l.jumps.iter().zip(&labs[0].jumps) {
            assert_eq!(a.at, b.at, "the same pattern");
            for (x, y) in a.value.iter().zip(&b.value) {
                worst = worst.max((*x - *y).abs());
            }
        }
    }
    // Gram of the channels as vectors on (row, column).
    let js = &labs[0].jumps;
    let nc = js.len();
    let n = js[0].n;
    let vecs: Vec<Vec<C64>> = js.iter().map(|j| { let mut v = vec![C64::ZERO; n * n]; for (e, &(i, c)) in j.at.iter().enumerate() { v[i * n + c] = j.value[e]; } v }).collect();
    let mut gram = Mat::zeros(nc, nc);
    for a in 0..nc {
        for b in 0..nc {
            gram[(a, b)] = vecs[a].iter().zip(&vecs[b]).fold(C64::ZERO, |s, (x, y)| s.mul_add(x.conj(), *y));
        }
    }
    let (e, _) = motion_core::eigh(&gram).unwrap();
    let top = e.values.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let count = |tol: f64| e.values.iter().filter(|v| v.abs() > tol * top).count();
    let nnz: usize = js.iter().map(|j| j.at.len()).sum();
    eprintln!("KKRAUS {} nodes, {nc} channels ({nnz} nonzeros): largest change of a jump value along the path {:.3e} (of {:.3e}); Kraus rank above 1e-3, 1e-6, 1e-10, 1e-14 of the top: {} {} {} {}", nodes.len(), worst, scale, count(1e-3), count(1e-6), count(1e-10), count(1e-14));
}

/// Throughput on the pool: every node of every path (point node and prototype node, made and dropped), in parallel,
/// against the same on one thread of the pool (RAYON_NUM_THREADS decides the pool). Wall seconds.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_throughput() {
    use rayon::prelude::*;
    set_frozen();
    let (reference, _) = models();
    let file = std::env::var("ZLC_KPATHS_FILE").expect("ZLC_KPATHS_FILE");
    let paths = super::load_paths(&file).unwrap();
    let all: Vec<(f64, [f64; 3], [f64; 3])> = paths.set.paths.iter().flat_map(|p| p.nodes.iter().copied()).collect();
    let mk = making(&reference);
    let n0 = reference.point_node(all[0].1, all[0].2, all[0].0, READ).unwrap();
    let k = crate::paths::study_cut(&n0, &mk).expect("a cut");
    drop(n0);
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let o = Opts { k, kf: true, judge: true, dual_map: false };
    let rounds: usize = env_or("ZLC_KROUNDS", "3").parse().unwrap();
    let mut best = f64::INFINITY;
    for _ in 0..rounds {
        let t0 = std::time::Instant::now();
        all.par_iter().for_each_init(Scratch::default, |sc, &(t, r, kappa)| {
            let nd = reference.point_node(r, kappa, t, READ).unwrap();
            let mut tl = Tally::default();
            let _ = kernel::build(&nd, blocks, &ground, &o, sc, &mut tl).unwrap();
        });
        best = best.min(t0.elapsed().as_secs_f64());
    }
    eprintln!("KTHRU {} nodes on {} threads: best of {rounds} {:.3} s wall, {:.4} ms/node", all.len(), rayon::current_num_threads(), best, best / all.len() as f64 * 1e3);
}

/// X¹ on the node (ZLC_KORDERS set): the prototype's Ẋ, X¹, Λ_lag, Λ̃₁ against the product's `Site::make` with its
/// orders solved (A's cell holds Λ_lag and Λ̃₁); then the thread time, pinned, the least of ZLC_KROUNDS rounds: the
/// point node, the product's Site with orders, the prototype frozen and with X¹ (K_f and the judge in both).
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_x1() {
    set_frozen();
    let cpu: usize = env_or("ZLC_KCPU", "1").parse().unwrap();
    pin(cpu);
    let rounds: usize = env_or("ZLC_KROUNDS", "3").parse().unwrap();
    let (reference, _) = models();
    let (_, path) = the_path();
    let mk = making(&reference);
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let hm = mk.hbar_over_mass;
    let nodes = point_nodes(&reference, &path);
    let k = std::env::var("ZLC_KK").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| crate::paths::study_cut(&nodes[0], &mk).expect("a cut"));
    let o = Opts { k, kf: true, judge: true, dual_map: false };
    let mut sc = Scratch::default();
    let mut tally = Tally::default();
    let mut worst = [0.0f64; 4];
    let mut steps = [0usize; 2];
    let mut size = [0.0f64; 3];
    for (i, node) in nodes.iter().enumerate() {
        let site = product_site(node, &mk, k);
        let Kind::Slow(sl) = &site.kind else { panic!("node {i} not slow") };
        let kn = kernel::build_with(node, Some(node.kappa.map(|x| hm * x)), blocks, &ground, &o, &mut sc, &mut tally).unwrap();
        let (g0, g1) = sl.cells[crate::paths::site::A].study_g();
        let d = [rel(&kn.xdot, &sl.x_dot), rel(&kn.x1, &sl.x1), rel(&kn.lambda_lag, g0), rel(&kn.ltilde1, g1)];
        for (w, v) in worst.iter_mut().zip(d) {
            *w = w.max(v);
        }
        steps[0] = steps[0].max(kn.steps[0]);
        steps[1] = steps[1].max(kn.steps[1]);
        let mx = |m: &Mat| m.data.iter().map(|z| z.abs()).fold(0.0, f64::max);
        size[0] = size[0].max(mx(&kn.x1) / mx(&kn.x));
        let mut rl = kn.lambda_lag.clone();
        rl.add_scaled(-C64::ONE, &kn.lambda);
        size[1] = size[1].max(mx(&rl) / mx(&kn.lambda));
        size[2] = size[2].max(mx(&kn.xdot) / mx(&kn.x));
        if i < 2 || i % 100 == 0 {
            eprintln!("KX1 node {i} t {:.4}: Xdot {:.2e} X1 {:.2e} Lambda_lag {:.2e} Ltilde1 {:.2e} steps {:?}", node.t, d[0], d[1], d[2], d[3], kn.steps);
        }
    }
    eprintln!("KX1 worst over {} nodes (k {k}): Xdot {:.2e} X1 {:.2e} Lambda_lag {:.2e} Ltilde1 {:.2e}; most steps {:?}; max |X1|/|X| {:.3e} |R_X1|/|Lambda| {:.3e} |Xdot|/|X| {:.3e} /us", nodes.len(), worst[0], worst[1], worst[2], worst[3], steps, size[0], size[1], size[2]);
    eprintln!("KX1 tally {}", tally.line());
    if rounds == 0 {
        return;
    }
    let count = nodes.len() as f64;
    let mut best = [f64::INFINITY; 4];
    let mut tbest = [Tally::default(), Tally::default()];
    for round in 0..rounds {
        let t0 = thread_cpu();
        let made = point_nodes(&reference, &path);
        let t1 = thread_cpu();
        for node in &made {
            let _ = product_site(node, &mk, k);
        }
        let t2 = thread_cpu();
        let mut tf = Tally::default();
        for node in &made {
            let _ = kernel::build(node, blocks, &ground, &o, &mut sc, &mut tf).unwrap();
        }
        let t3 = thread_cpu();
        let mut tx = Tally::default();
        for node in &made {
            let _ = kernel::build_with(node, Some(node.kappa.map(|x| hm * x)), blocks, &ground, &o, &mut sc, &mut tx).unwrap();
        }
        let t4 = thread_cpu();
        let per = [t1 - t0, t2 - t1, t3 - t2, t4 - t3].map(|x| x / count * 1e3);
        eprintln!("KX1TIME round {round}: ms/node point {:.4} product-site(orders) {:.4} proto frozen {:.4} proto X1 {:.4}", per[0], per[1], per[2], per[3]);
        if per[2] <= best[2] {
            tbest[0] = tf;
        }
        if per[3] <= best[3] {
            tbest[1] = tx;
        }
        for (b, p) in best.iter_mut().zip(per) {
            *b = b.min(p);
        }
    }
    eprintln!("KX1TIME best of {rounds} over {} nodes (cpu {cpu}): ms/node point {:.4} product-site(orders) {:.4} proto frozen {:.4} proto X1 {:.4}", nodes.len(), best[0], best[1], best[2], best[3]);
    eprintln!("KX1TIME parts frozen {}", tbest[0].line());
    eprintln!("KX1TIME parts X1 {}", tbest[1].line());
}

/// Process CPU seconds and peak working set (bytes).
fn process_usage() -> (f64, usize) {
    #[repr(C)]
    struct Counters {
        cb: u32,
        faults: u32,
        peak: usize,
        ws: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        e: usize,
        f: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(p: isize, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
        fn K32GetProcessMemoryInfo(p: isize, m: *mut Counters, cb: u32) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    let mut m = Counters { cb: std::mem::size_of::<Counters>() as u32, faults: 0, peak: 0, ws: 0, a: 0, b: 0, c: 0, d: 0, e: 0, f: 0 };
    // SAFETY: the current process's pseudo-handle; four FILETIMEs and one PROCESS_MEMORY_COUNTERS written.
    unsafe {
        GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u);
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut m, m.cb);
    }
    KERNEL_S.store((k as f64 * 1e-7).to_bits(), std::sync::atomic::Ordering::Relaxed);
    ((k + u) as f64 * 1e-7, m.peak)
}

/// The kernel-mode part of the last `process_usage` (seconds, f64 bits).
static KERNEL_S: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn kernel_s() -> f64 {
    f64::from_bits(KERNEL_S.load(std::sync::atomic::Ordering::Relaxed))
}

/// One walk of the prototype over the nodes `idx` (indices into `kn`) from the path's scout ground block; lag: the A
/// variant (X¹).
fn walk_on(kn: &[KNode], idx: &[usize], ground: &[C64], lag: bool, nsub: usize) -> Vec<(usize, walk::KRead)> {
    let mut x = walk::enter(&kn[idx[0]], ground, lag).unwrap();
    let mut out = vec![(0, walk::read(&kn[idx[0]], &x, lag).0)];
    for w in 1..idx.len() {
        x = walk::advance_n(&kn[idx[w - 1]], &kn[idx[w]], &x, lag, nsub).0;
        out.push((w, walk::read(&kn[idx[w]], &x, lag).0));
    }
    out
}

/// LIMIT-K item 2 (the selection's reference walks on the prototype's nodes): every path of the files ZLC_KFLOW_FILES
/// (';'), their points made once (shared between the probe's levels and the walks), all nodes first on the pool, then
/// the walks (V, and the strides ZLC_KFLOW_STRIDES; X¹ and the A walk on the files tagged porders) on the pool; wall,
/// process CPU, the nodes' bytes and the peak working set. ZLC_KFLOW_CHECK: the product's scans of the same paths,
/// readings compared.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_flow() {
    use rayon::prelude::*;
    set_frozen();
    let (reference, _) = models();
    let mk = making(&reference);
    let ground_n = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let hm = mk.hbar_over_mass;
    let files: Vec<String> = std::env::var("ZLC_KFLOW_FILES").unwrap().split('|').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
    let strides: Vec<usize> = env_or("ZLC_KFLOW_STRIDES", "1").split(',').map(|s| s.parse().unwrap()).collect();
    if let Ok(c) = std::env::var("ZLC_KFLOW_PIN") {
        pin(c.parse().unwrap());
    }
    let (cpu0, _) = process_usage();
    let k0 = kernel_s();
    let _ = alloc_take();
    let t0 = std::time::Instant::now();
    // The points, once each: key (t, r, kappa) bits.
    let mut keys: std::collections::HashMap<[u64; 7], usize> = std::collections::HashMap::new();
    let mut points: Vec<(f64, [f64; 3], [f64; 3], bool)> = Vec::new();
    let mut walks: Vec<(usize, usize, Vec<usize>, bool)> = Vec::new();
    let mut sets = Vec::new();
    for (fi, f) in files.iter().enumerate() {
        let paths = super::load_paths(f).unwrap();
        let orders = f.contains("porders") || std::env::var("ZLC_KFLOW_ORDERS").is_ok();
        for (pi, p) in paths.set.paths.iter().enumerate() {
            let mut ids = Vec::with_capacity(p.nodes.len());
            for &(t, r, kappa) in &p.nodes {
                let key = [t.to_bits(), r[0].to_bits(), r[1].to_bits(), r[2].to_bits(), kappa[0].to_bits(), kappa[1].to_bits(), kappa[2].to_bits()];
                let id = match keys.get(&key) {
                    Some(&id) => id,
                    None => {
                        points.push((t, r, kappa, false));
                        keys.insert(key, points.len() - 1);
                        points.len() - 1
                    }
                };
                if orders {
                    points[id].3 = true;
                }
                ids.push(id);
            }
            walks.push((fi, pi, ids, orders));
        }
        sets.push(paths);
    }
    let walked: usize = walks.iter().map(|w| w.2.len()).sum();
    let first = reference.point_node(points[0].1, points[0].2, points[0].0, READ).unwrap();
    let k = crate::paths::study_cut(&first, &mk).expect("a cut");
    drop(first);
    let o = Opts { k, kf: true, judge: true, dual_map: false };
    let fat = std::env::var("ZLC_KFLOW_FAT").is_ok();
    if std::env::var("ZLC_KFLOW_DROP").is_ok() {
        // Made and let go at once (the throughput of the nodes alone, nothing held).
        points.par_iter().for_each_init(
            || (Scratch::default(), Tally::default()),
            |(sc, tl), &(t, r, kappa, orders)| {
                let nd = reference.point_node(r, kappa, t, READ).expect("the node");
                let _ = kernel::build_with(&nd, orders.then(|| kappa.map(|x| hm * x)), blocks, &ground_n, &o, sc, tl).unwrap();
            },
        );
        let (an, at, ab) = alloc_take();
        eprintln!("KFLOW allocator (ZLC_KALLOC): {an} calls, {at:.2} s inside (all threads), {ab} of 512 KB or more");
        let (c, p) = process_usage();
        eprintln!("KFLOW dropped nodes: {} made, wall {:.3} s, CPU {:.2} s (kernel {:.2}), peak working set {:.0} MB", points.len(), t0.elapsed().as_secs_f64(), c - cpu0, kernel_s() - k0, p as f64 / 1e6);
        return;
    }
    // All nodes first, on the pool.
    let kn: Vec<KNode> = points
        .par_iter()
        .map_init(
            || (Scratch::default(), Tally::default()),
            |(sc, tl), &(t, r, kappa, orders)| {
                let nd = reference.point_node(r, kappa, t, READ).expect("the node");
                let mut n = kernel::build_with(&nd, orders.then(|| kappa.map(|x| hm * x)), blocks, &ground_n, &o, sc, tl).unwrap();
                if !fat {
                    n.slim();
                }
                n
            },
        )
        .collect();
    let t_nodes = t0.elapsed().as_secs_f64();
    let (an, at, ab) = alloc_take();
    eprintln!("KFLOW allocator (ZLC_KALLOC): {an} calls, {at:.2} s inside (all threads), {ab} of 512 KB or more");
    let (cpu1, peak1) = process_usage();
    eprintln!("KFLOW nodes kernel-mode CPU {:.2} s", kernel_s() - k0);
    let bytes: usize = kn.iter().map(|n| n.bytes()).sum();
    // The walks, on the pool: per (walk, stride) one job; on the orders' files the A walk too.
    let mut jobs: Vec<(usize, usize, bool)> = Vec::new();
    for (w, wk) in walks.iter().enumerate() {
        let all = std::env::var("ZLC_KFLOW_ORDERS").is_ok();
        for &s in &strides {
            jobs.push((w, s, all));
        }
        if wk.3 && !all {
            jobs.push((w, 1, true));
        }
    }
    let t1 = std::time::Instant::now();
    let reads: Vec<Vec<(usize, walk::KRead)>> = jobs
        .par_iter()
        .map(|&(w, s, lag)| {
            let (fi, pi, ids, _) = &walks[w];
            let idx: Vec<usize> = ids.iter().step_by(s).copied().collect();
            walk_on(&kn, &idx, &sets[*fi].set.paths[*pi].ground, lag, s)
        })
        .collect();
    let t_walks = t1.elapsed().as_secs_f64();
    let (cpu2, peak2) = process_usage();
    eprintln!(
        "KFLOW {} files, {} walks, {} nodes walked, {} points made (shared), {} with X1; k {k}; threads {}; fat {fat}",
        files.len(),
        walks.len(),
        walked,
        points.len(),
        points.iter().filter(|p| p.3).count(),
        rayon::current_num_threads()
    );
    eprintln!("KFLOW nodes: wall {t_nodes:.3} s, CPU {:.2} s; held {:.1} MB ({:.3} MB/node); peak working set {:.0} MB", cpu1 - cpu0, bytes as f64 / 1e6, bytes as f64 / 1e6 / kn.len() as f64, peak1 as f64 / 1e6);
    eprintln!("KFLOW walks: {} jobs, wall {t_walks:.3} s, CPU {:.2} s; peak working set {:.0} MB", jobs.len(), cpu2 - cpu1, peak2 as f64 / 1e6);
    if std::env::var("ZLC_KFLOW_CHECK").is_err() {
        return;
    }
    // The product's scans of the same paths (one at a time, its own parallel nodes), the variants compared by node.
    let names = ["V", "A", "N", "V2", "V4", "VF"];
    let mut worst: std::collections::BTreeMap<String, [f64; 5]> = std::collections::BTreeMap::new();
    let tp = std::time::Instant::now();
    let (cpu3, _) = process_usage();
    let mut scanned_once: std::collections::HashMap<(usize, bool), crate::paths::scan::Scanned> = std::collections::HashMap::new();
    for (j, &(w, s, lag)) in jobs.iter().enumerate() {
        let (fi, pi, _, _) = &walks[w];
        let paths = &sets[*fi];
        let path = &paths.set.paths[*pi];
        let scanned = scanned_once.entry((w, lag)).or_insert_with(|| {
            let one = crate::paths::Paths { set: crate::paths::PathSet { paths: vec![path.clone()] }, ..paths.clone() };
            if lag {
                crate::study::FORCE_ORDERS.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            let sc = crate::paths::scan::scan(&one, path, &reference, true, k, false, false, paths.substeps, 0, crate::paths::scan::Begin::Scout(path.ground.clone()), &[], None, &crate::paths::Width::fixed(1)).expect("the product's scan");
            crate::study::FORCE_ORDERS.store(false, std::sync::atomic::Ordering::Relaxed);
            sc
        });
        let variants: Vec<usize> = match (s, lag) {
            (1, true) => vec![crate::paths::site::A, crate::paths::site::V],
            (1, _) => vec![crate::paths::site::V, crate::paths::site::VF],
            (2, _) => vec![crate::paths::site::V2],
            _ => vec![crate::paths::site::V4],
        };
        for v in variants {
            let pr = &scanned.reads[v];
            let e = worst.entry(format!("{} stride {s}", names[v])).or_insert([0.0; 5]);
            for (i, p) in pr {
                if i % s != 0 {
                    continue;
                }
                let Some((_, m)) = reads[j].get(i / s) else { continue };
                e[4] += 1.0;
                let drows = p.rows.iter().zip(&m.rows).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                let drate = (p.rate - m.rate).abs() / p.rate.abs();
                let fs = p.force.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
                let ds = p.diffusion.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
                let (df, dd) = if lag { (0.0, 0.0) } else { (p.force.iter().zip(&m.force).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / fs, p.diffusion.iter().zip(&m.diffusion).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / ds) };
                for (x, y) in e.iter_mut().zip([drows, drate, df, dd]) {
                    *x = x.max(y);
                }
            }
        }
    }
    let (cpu4, _) = process_usage();
    eprintln!("KFLOW product scans of the same paths: wall {:.3} s, CPU {:.2} s", tp.elapsed().as_secs_f64(), cpu4 - cpu3);
    for (n, w) in &worst {
        eprintln!("KFLOW check {n}: {} reads compared; worst rows {:.2e} rate {:.2e} force {:.2e} D {:.2e}", w[4], w[0], w[1], w[2], w[3]);
    }
}

/// The landing (item 6): the prototype's n_opt against the product's `Landing::at` on its own Site with the dual, on
/// the lab density of the node's manifold point that best matches the path's scout ground block.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_landing() {
    set_frozen();
    std::env::set_var("ZLC_KKEEP", "1");
    let (reference, _) = models();
    let (_, path) = the_path();
    let nodes = point_nodes(&reference, &path);
    let mk = making(&reference);
    let k = std::env::var("ZLC_KK").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| crate::paths::study_cut(&nodes[0], &mk).expect("a cut"));
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let o = Opts { k, kf: true, judge: true, dual_map: false };
    let mut sc = Scratch::default();
    let mut tally = Tally::default();
    let (mut worst, mut largest, mut cm_all) = (0.0f64, 0.0f64, 0.0);
    for (i, node) in nodes.iter().enumerate() {
        let v = node.kappa.map(|x| mk.hbar_over_mass * x);
        let (site, _) = Site::make(node, None, &Rates::bare(node.t, v), None, &mk, k, false, true, false).expect("the product's site");
        let site = site.expect("separated");
        let Kind::Slow(sl) = &site.kind else { panic!("node {i} not slow") };
        let kn = kernel::build(node, blocks, &ground, &o, &mut sc, &mut tally).unwrap();
        let x = walk::enter(&kn, &path.ground, false).unwrap();
        let (full, _) = walk::lifted(&kn, &x, false);
        let (rb, _) = walk::unembed(&kn, &full);
        let n = kn.n;
        let mut rho = Mat::zeros(n, n);
        for a in 0..kn.m {
            for b in 0..kn.m {
                rho.data[kn.states[a] * n + kn.states[b]] = rb.data[a * kn.m + b];
            }
        }
        if std::env::var("ZLC_KLAND_BARE").is_ok() {
            // Off the manifold: the path's scout ground block alone (no excited state, no fast part).
            rho = Mat::zeros(n, n);
            let g = GROUND.min(n);
            for i in 0..g {
                for l in 0..g {
                    rho.data[i * n + l] = path.ground[i * GROUND + l];
                }
            }
        }
        let (prod, _) = crate::landing::Landing::at(&site.sector, &site.eig, &sl.fold, site.dual.as_ref().expect("the dual"), &rho).expect("the product's landing");
        let (mine, cm) = kn.landing(&rho);
        cm_all += cm;
        let d = (mine - prod.excess).abs() / prod.excess.abs().max(1e-300);
        worst = worst.max(d);
        largest = largest.max(prod.excess.abs());
        if i < 2 || i % 100 == 0 {
            eprintln!("KLAND node {i} t {:.4}: product n_opt {:.6e} (error {:.2e}), prototype {:.6e}, relative {d:.2e}", node.t, prod.excess, prod.error, mine);
        }
    }
    eprintln!("KLAND worst relative difference over {} nodes {worst:.2e} (largest |n_opt| {largest:.3e}); prototype landing {:.3e} cmac/node", nodes.len(), cm_all / nodes.len() as f64);
}

/// Item 5: the point node's stages (motion-model `fold::point`, ZLC_POINTSTAGES), pinned, over the path's nodes.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_point_stages() {
    set_frozen();
    pin(env_or("ZLC_KCPU", "1").parse().unwrap());
    let (reference, _) = models();
    let (_, path) = the_path();
    let _ = point_nodes(&reference, &path);
    let _ = motion_model::point_stages_take();
    let t0 = std::time::Instant::now();
    let nodes = point_nodes(&reference, &path);
    let wall = t0.elapsed().as_secs_f64();
    let st = motion_model::point_stages_take();
    let n = nodes.len() as f64;
    eprintln!("KPOINT {} nodes, {:.4} ms/node (with the stage clock)", nodes.len(), wall / n * 1e3);
    for (k, (s, w, c)) in st.iter().enumerate() {
        if *c > 0 {
            eprintln!("KPOINT stage {k}: {:.1} us/node, work {:.3e}/node, calls {:.2}/node", s / n * 1e6, w / n, *c as f64 / n);
        }
    }
    let nd = &nodes[0];
    eprintln!("KPOINT node: dimension {}, beats {}, channels {}", nd.dimension(), nd.beats().len(), motion_model::riccati::channel_views(nd).len());
}

/// LIMIT-K round 4, item 1: the in-cell interpolation against finer nodes. The probe's one path at h, h/2, … (the
/// files ZLC_KINTERP_FILES, '|', coarsest first), each walked by the product's own scan (the reference and G, orders
/// forced; and the frozen node, no order), every variant's reads written to ZLC_KINTERP_OUT (tsv: level, model,
/// mode, variant, node, t, rate, F, rows); and `probe_orders`' two-level estimate per level (the decision's reading).
/// The interpolation scheme is the process's (ZLC_KANO2, ZLC_KAFROZEN, ZLC_KCORR).
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_interp() {
    use std::io::Write;
    set_frozen();
    let (reference, g) = models();
    let files: Vec<String> = std::env::var("ZLC_KINTERP_FILES").unwrap().split('|').filter(|s| !s.is_empty()).map(String::from).collect();
    let out = std::env::var("ZLC_KINTERP_OUT").unwrap();
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    let first = super::load_paths(&files[0]).unwrap();
    let k = match std::env::var("ZLC_KK") {
        Ok(v) => v.parse().unwrap(),
        Err(_) => crate::paths::probe_cut(&first.set.paths[0], &reference).unwrap().0,
    };
    let skip_orders = std::env::var("ZLC_KINTERP_NOPO").is_ok();
    for (li, file) in files.iter().enumerate() {
        let paths = super::load_paths(file).unwrap();
        let path = &paths.set.paths[0];
        let t0 = std::time::Instant::now();
        for (mi, model) in [(0usize, &reference), (1, &g)] {
            for mode in 0..2 {
                if mode == 0 {
                    crate::study::FORCE_ORDERS.store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    crate::study::FORCE_FROZEN.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                let sc = crate::paths::scan::scan(&paths, path, model, mi == 0, k, false, false, paths.substeps.max(1), 0, crate::paths::scan::Begin::Scout(path.ground.clone()), &[], None, &crate::paths::Width::fixed(rayon::current_num_threads())).expect("the product's scan");
                crate::study::FORCE_ORDERS.store(false, std::sync::atomic::Ordering::Relaxed);
                crate::study::FORCE_FROZEN.store(false, std::sync::atomic::Ordering::Relaxed);
                for (vi, name) in [(crate::paths::site::V, "V"), (crate::paths::site::A, "A"), (crate::paths::site::N, "N")] {
                    for (i, r) in &sc.reads[vi] {
                        let rows: Vec<String> = r.rows.iter().map(|x| format!("{x:e}")).collect();
                        writeln!(f, "{li}\t{mi}\t{mode}\t{name}\t{i}\t{:e}\t{:e}\t{:e}\t{:e}\t{:e}\t{}", r.t, r.rate, r.force[0], r.force[1], r.force[2], rows.join("\t")).unwrap();
                    }
                }
            }
        }
        let scans = t0.elapsed().as_secs_f64();
        if skip_orders {
            eprintln!("KINTERP level {li} h {:.5} nodes {} (k {k}): scans {scans:.2} s", paths.spacing, path.nodes.len());
            continue;
        }
        let (e, _) = crate::paths::probe_orders(&paths, &reference, &g, k).unwrap();
        eprintln!("KINTERP level {li} h {:.5} nodes {} (k {k}): probe_orders rows {:.4e} rate/force {:.4e}; scans {scans:.2} s", paths.spacing, path.nodes.len(), e[0], e[1]);
    }
    f.flush().unwrap();
}

/// The m × m dressed matrix of the slow vector x on P with Z·x on Q (the sector's other places zero).
fn embed_pq(nd: &KNode, x: &[C64], z: &Mat) -> Mat {
    let (m, s) = (nd.m, nd.p.len());
    let mut full = Mat::zeros(m, m);
    for (j, &pl) in nd.p.iter().enumerate() {
        full.data[pl] = x[j];
    }
    for (fi, &pl) in nd.q.iter().enumerate() {
        let mut acc = C64::ZERO;
        for (a, b) in z.data[fi * s..(fi + 1) * s].iter().zip(x) {
            acc = acc.mul_add(*a, *b);
        }
        full.data[pl] = acc;
    }
    full
}

/// T·ρ̂·T† with T = W_to·V_from (the hand-over between two frozen dressed frames).
fn hand_over(from: &KNode, to: &KNode, rho: &Mat) -> Mat {
    let (k, _) = Mat::mul(&to.w, &from.v);
    let (t1, _) = Mat::mul(&k, rho);
    Mat::mul(&t1, &k.adjoint()).0
}

fn maxabs(m: &Mat) -> f64 {
    m.data.iter().map(|z| z.abs()).fold(0.0, f64::max)
}

fn minus(a: &Mat, b: &Mat) -> Mat {
    let mut c = a.clone();
    c.add_scaled(-C64::ONE, b);
    c
}

/// The manifold of `src` (lift Z_src, slow generator L_src, manifold rate Ż_src) seen in the frozen frame of `dst`:
/// X (q × s) and Λ (s × s) there, and the out-of-sector leak (largest element off P ∪ Q, relative).
fn seen_in(src: &KNode, z_src: &Mat, l_src: &Mat, zdot_src: &Mat, dst: &KNode) -> Option<(Mat, Mat, f64)> {
    let s = src.p.len();
    let qd = dst.q.len();
    if dst.p.len() != s || src.states != dst.states {
        return None;
    }
    let mut u = Mat::zeros(s, s);
    let mut wq = Mat::zeros(qd, s);
    let mut tdot = Mat::zeros(s, s);
    let mut leak = 0.0f64;
    let mut big = 0.0f64;
    let inside: std::collections::HashSet<usize> = dst.p.iter().chain(&dst.q).copied().collect();
    for j in 0..s {
        let mut e = vec![C64::ZERO; s];
        e[j] = C64::ONE;
        let r = hand_over(src, dst, &embed_pq(src, &e, z_src));
        for (i, &pl) in dst.p.iter().enumerate() {
            u[(i, j)] = r.data[pl];
        }
        for (i, &pl) in dst.q.iter().enumerate() {
            wq[(i, j)] = r.data[pl];
        }
        for (pl, z) in r.data.iter().enumerate() {
            big = big.max(z.abs());
            if !inside.contains(&pl) {
                leak = leak.max(z.abs());
            }
        }
        // The manifold's own motion in src's frame (0 on P, Ż·e on Q), seen on dst's P.
        let mut zd = Mat::zeros(src.m, src.m);
        for (fi, &pl) in src.q.iter().enumerate() {
            zd.data[pl] = zdot_src[(fi, j)];
        }
        let r2 = hand_over(src, dst, &zd);
        for (i, &pl) in dst.p.iter().enumerate() {
            tdot[(i, j)] = r2.data[pl];
        }
    }
    let (lu, _) = motion_core::Lu::factor(&u).ok()?;
    let (uinv, _) = lu.solve(&Mat::identity(s));
    let (x, _) = Mat::mul(&wq, &uinv);
    let (mut num, _) = Mat::mul(&u, l_src);
    num.add_scaled(C64::ONE, &tdot);
    let (lam, _) = Mat::mul(&num, &uinv);
    Some((x, lam, leak / big.max(1e-300)))
}

/// LIMIT-K round 4, item 1: the in-cell Taylor terms against the truth. For each cell a → b of the coarse file
/// (ZLC_KLIFT_FILES = coarse|fine, the fine one at half its spacing), the true manifold and slow generator at the
/// cell's middle (the fine file's node there, its X̃ + X¹ and Λ_lag, carried into a's frozen frame exactly) against
/// a's expansions Z₀ = X̃ + X¹, Z₁ = Z₀ + δẊ, Z₂ = Z₁ + ½δ²Ẍ and Λ_lag, + δΛ̃₁, + ½δ²Λ̃₂ (Ẍ, Λ̃₂ the product's Site
/// with its neighbours' rates, as the scan makes it); likewise from b backwards; and the hand-over to the far node's
/// P per unit slow amplitude, the lift Z_k against the truth. Per cell a tsv line (ZLC_KLIFT_OUT).
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_lift() {
    use rayon::prelude::*;
    use std::io::Write;
    std::env::set_var("ZLC_KORDERS", "1");
    set_frozen();
    let (reference, _) = models();
    let mk = making(&reference);
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let hm = mk.hbar_over_mass;
    let files: Vec<String> = std::env::var("ZLC_KLIFT_FILES").unwrap().split('|').map(String::from).collect();
    let coarse = super::load_paths(&files[0]).unwrap().set.paths[0].clone();
    let fine = super::load_paths(&files[1]).unwrap().set.paths[0].clone();
    let same = coarse.nodes.iter().enumerate().filter(|(i, n)| fine.nodes.get(2 * i).is_some_and(|f| f == *n)).count();
    eprintln!("KLIFT coarse {} nodes, fine {} nodes; coarse nodes equal to the fine's even ones: {same}", coarse.nodes.len(), fine.nodes.len());
    let nodes = point_nodes(&reference, &coarse);
    let k = match std::env::var("ZLC_KK") {
        Ok(v) => v.parse().unwrap(),
        Err(_) => crate::paths::study_cut(&nodes[0], &mk).expect("a cut"),
    };
    let o = Opts { k, kf: false, judge: false, dual_map: false };
    let rates: Vec<Rates> = nodes.iter().map(|n| Rates::of(n, n.kappa.map(|x| hm * x), n.t).0).collect();
    let out = std::env::var("ZLC_KLIFT_OUT").unwrap();
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    writeln!(f, "cell\tt\tdelta\tlamdelta\tz0\teZ0\teZ1\teZ2\teL0\teL1\teL2\tbeZ0\tbeZ1\tbeZ2\tbeL0\tbeL1\tbeL2\thZ0\thZ1\thZ2\tleak\txdot_over_x\tlam").unwrap();
    let ncell = nodes.len() - 1;
    let lines: Vec<Option<String>> = (0..ncell)
        .into_par_iter()
        .map_init(
            || (Scratch::default(), Tally::default()),
            |(sc, tl), i| {
                let site = |j: usize| -> Option<Box<crate::paths::site::Slow>> {
                    let lo = j.checked_sub(1).map(|x| &rates[x]);
                    let hi = rates.get(j + 1);
                    let (st, _) = Site::make(&nodes[j], lo, &rates[j], hi, &mk, k, false, false, false).ok()?;
                    match st?.kind {
                        Kind::Slow(sl) => Some(sl),
                        _ => None,
                    }
                };
                let (sa, sb) = (site(i)?, site(i + 1)?);
                let mid = fine.nodes.get(2 * i + 1)?;
                let nm = reference.point_node(mid.1, mid.2, mid.0, READ).ok()?;
                let ka = kernel::build_with(&nodes[i], Some(nodes[i].kappa.map(|x| hm * x)), blocks, &ground, &o, sc, tl).ok()?;
                let kb = kernel::build_with(&nodes[i + 1], Some(nodes[i + 1].kappa.map(|x| hm * x)), blocks, &ground, &o, sc, tl).ok()?;
                let km = kernel::build_with(&nm, Some(nm.kappa.map(|x| hm * x)), blocks, &ground, &o, sc, tl).ok()?;
                let delta = mid.0 - nodes[i].t;
                let mut zm = km.x.clone();
                zm.add_scaled(C64::ONE, &km.x1);
                let side = |kn: &KNode, sl: &crate::paths::site::Slow, far: &KNode, d: f64| -> Option<([f64; 3], [f64; 3], f64, [f64; 3])> {
                    let (xt, lt, leak) = seen_in(&km, &zm, &km.lambda_lag, &km.xdot, kn)?;
                    let mut z0 = kn.x.clone();
                    z0.add_scaled(C64::ONE, &kn.x1);
                    let mut z1 = z0.clone();
                    z1.add_scaled(C64::real(d), &kn.xdot);
                    let mut z2 = z1.clone();
                    z2.add_scaled(C64::real(0.5 * d * d), &sl.x_ddot);
                    let l0 = kn.lambda_lag.clone();
                    let mut l1 = l0.clone();
                    l1.add_scaled(C64::real(d), &kn.ltilde1);
                    let mut l2 = l1.clone();
                    l2.add_scaled(C64::real(0.5 * d * d), sl.cells[crate::paths::site::A].study_g2());
                    let ez = [maxabs(&minus(&xt, &z0)), maxabs(&minus(&xt, &z1)), maxabs(&minus(&xt, &z2))];
                    let el = [maxabs(&minus(&lt, &l0)), maxabs(&minus(&lt, &l1)), maxabs(&minus(&lt, &l2))];
                    let s = kn.p.len();
                    let hz = |z: &Mat| -> f64 {
                        let mut worst = 0.0f64;
                        for j in 0..s {
                            let mut e = vec![C64::ZERO; s];
                            e[j] = C64::ONE;
                            let a = hand_over(kn, far, &embed_pq(kn, &e, z));
                            let b = hand_over(kn, far, &embed_pq(kn, &e, &xt));
                            for &pl in &far.p {
                                worst = worst.max((a.data[pl] - b.data[pl]).abs());
                            }
                        }
                        worst
                    };
                    Some((ez, el, leak, [hz(&z0), hz(&z1), hz(&z2)]))
                };
                let (ez, el, leak, hzs) = side(&ka, &sa, &kb, delta)?;
                let (bez, bel, _, _) = side(&kb, &sb, &ka, -delta)?;
                let lam = maxabs(&ka.lambda_lag);
                let mut z0 = ka.x.clone();
                z0.add_scaled(C64::ONE, &ka.x1);
                let xr = maxabs(&ka.xdot) / maxabs(&ka.x);
                Some(format!(
                    "{i}\t{:.6}\t{delta:.5}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{leak:.2e}\t{xr:.3e}\t{lam:.3e}",
                    nodes[i].t, lam * delta, maxabs(&z0), ez[0], ez[1], ez[2], el[0], el[1], el[2], bez[0], bez[1], bez[2], bel[0], bel[1], bel[2], hzs[0], hzs[1], hzs[2]
                ))
            },
        )
        .collect();
    let mut skipped = 0;
    for l in &lines {
        match l {
            Some(l) => writeln!(f, "{l}").unwrap(),
            None => skipped += 1,
        }
    }
    f.flush().unwrap();
    eprintln!("KLIFT {} cells written, {skipped} skipped (k {k})", ncell - skipped);
}

/// LIMIT-K round 4, item 2: the prototype's reference scan (`scanp::scan_ref`) against the product's `scan` on the
/// same paths (ZLC_KPATHS_FILE, every path or ZLC_KPATH), every output the selection reads compared: the reads of all
/// variants, V's records, the checks, landings, entries, node bookkeeping, e_fibre, τ_mem, the stations, and the
/// temperature's sweep (the product's with J_lin, the prototype's without). Orders: ZLC_KORDERS (else frozen, lean).
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_scanp() {
    set_frozen();
    // LIMIT-K round 6 (item 4, ZLC_K6CAND): the candidate G's scan (the product's with reference = false against the
    // prototype's `scan_cand`, its sweep with J_lin from the maps).
    let cand = std::env::var("ZLC_K6CAND").is_ok();
    let (reference_model, g_model) = models();
    let reference = if cand { g_model } else { reference_model };
    let file = std::env::var("ZLC_KPATHS_FILE").unwrap();
    let paths = super::load_paths(&file).unwrap();
    let only: Option<usize> = std::env::var("ZLC_KPATH").ok().map(|v| v.parse().unwrap());
    let mk = making(&reference);
    let hm = mk.hbar_over_mass;
    let first = reference.point_node(paths.set.paths[0].nodes[0].1, paths.set.paths[0].nodes[0].2, paths.set.paths[0].nodes[0].0, READ).unwrap();
    let k = match std::env::var("ZLC_KK") {
        Ok(v) => v.parse().unwrap(),
        Err(_) => crate::paths::study_cut(&first, &mk).expect("a cut"),
    };
    let mut worst: std::collections::BTreeMap<&str, f64> = std::collections::BTreeMap::new();
    let mut put = |key: &'static str, v: f64| {
        let e = worst.entry(key).or_insert(0.0);
        if v > *e || v.is_nan() {
            *e = v;
        }
    };
    let names = ["V", "A", "N", "V2", "V4", "VF"];
    let (mut tp, mut tk) = (0.0, 0.0);
    for (pi, path) in paths.set.paths.iter().enumerate() {
        if only.is_some_and(|o| o != pi) {
            continue;
        }
        let landing = crate::paths::marked(&paths, path);
        let width = crate::paths::Width::fixed(rayon::current_num_threads());
        let t0 = std::time::Instant::now();
        let pr = crate::paths::scan::scan(&paths, path, &reference, !cand, k, false, false, paths.substeps.max(1), 0, crate::paths::scan::Begin::Scout(path.ground.clone()), &landing, None, &width).expect("the product's scan");
        tp += t0.elapsed().as_secs_f64();
        std::env::set_var("ZLC_KPROTO", "1");
        let t1 = std::time::Instant::now();
        let mut begin = crate::paths::scan::Begin::Scout(path.ground.clone());
        let ps = if cand { super::scanp::scan_cand(&paths, path, &reference, k, false, paths.substeps.max(1), 0, &mut begin, &landing) } else { super::scanp::scan_ref(&paths, path, &reference, k, false, paths.substeps.max(1), 0, &mut begin, &landing) }.expect("handled").expect("the prototype's scan");
        tk += t1.elapsed().as_secs_f64();
        std::env::remove_var("ZLC_KPROTO");
        // Reads.
        for v in 0..crate::paths::site::VARIANTS {
            let (a, b) = (&pr.reads[v], &ps.reads[v]);
            if a.len() != b.len() {
                eprintln!("KSCANP path {pi} variant {}: {} reads against {}", names[v], a.len(), b.len());
                put("reads count", f64::NAN);
            }
            for ((ia, ra), (ib, rb)) in a.iter().zip(b) {
                if ia != ib {
                    put("reads node", f64::NAN);
                }
                let dr = ra.rows.iter().zip(&rb.rows).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                let fs = ra.force.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
                let ds = ra.diffusion.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
                put(["V rows", "A rows", "N rows", "V2 rows", "V4 rows", "VF rows"][v], dr);
                put("rate (rel)", (ra.rate - rb.rate).abs() / ra.rate.abs());
                if fs > 1e-299 {
                    put("force (rel)", ra.force.iter().zip(&rb.force).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / fs);
                    put("D (rel)", ra.diffusion.iter().zip(&rb.diffusion).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / ds);
                }
                put("populations", ra.populations.iter().zip(&rb.populations).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max));
                put("trace (rel)", (ra.trace - rb.trace).abs() / ra.trace.abs());
                put("round (rel)", if ra.round > 0.0 { (ra.round - rb.round).abs() / ra.round } else { rb.round });
                if let (Some(x), Some(y)) = (&ra.rho, &rb.rho) {
                    put("V rho", rel(y, x));
                }
            }
        }
        // Records.
        if pr.records.len() != ps.records.len() {
            put("records count", f64::NAN);
        }
        for ((ia, a), (ib, b)) in pr.records.iter().zip(&ps.records) {
            if ia != ib {
                put("records node", f64::NAN);
            }
            put("record energy (rel)", (a.energy - b.energy).abs() / a.energy.abs().max(1e-300));
            let m3 = |x: &[f64; 3], y: &[f64; 3]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / x.iter().map(|p| p.abs()).fold(1e-300, f64::max);
            put("record trap force", m3(&a.trap_force, &b.trap_force));
            put("record curvature", m3(&a.curvature, &b.curvature));
            put("record velocity", m3(&a.velocity, &b.velocity));
            if cand {
                let vrel = |x: &[C64], y: &[C64]| -> f64 { let sc = x.iter().map(|z| z.abs()).fold(1e-300, f64::max); x.iter().zip(y).map(|(p, q)| (*p - *q).abs()).fold(0.0, f64::max) / sc };
                for ax in 0..3 {
                    put("record force covector (rel)", vrel(&a.force[ax], &b.force[ax]));
                    put("record source (rel)", vrel(&a.source[ax], &b.source[ax]));
                }
                put("record maps presence", ((a.u_out.is_some(), a.hand.is_some(), a.u_in.is_some()) != (b.u_out.is_some(), b.hand.is_some(), b.u_in.is_some())) as u8 as f64);
            }
        }
        // Checks, landings.
        if pr.checks.len() != ps.checks.len() {
            put("checks count", f64::NAN);
        }
        for (a, b) in pr.checks.iter().zip(&ps.checks) {
            put("check d (rel)", (a.d - b.d).abs() / a.d.abs().max(1e-300));
            put("check ratio", (a.ratio - b.ratio).abs());
            put("check solve", (a.solve - b.solve).abs());
        }
        if pr.landed.len() != ps.landed.len() {
            eprintln!("KSCANP path {pi}: landings {} against {}", pr.landed.len(), ps.landed.len());
            put("landings count", f64::NAN);
        }
        for (a, b) in pr.landed.iter().zip(&ps.landed) {
            put("landing excess (rel)", (a.excess - b.excess).abs() / a.excess.abs().max(1e-300));
            put("landing error (rel)", (a.error - b.error).abs() / a.error.abs().max(1e-300));
            put("landing kicks (rel)", a.kicks.iter().zip(&b.kicks).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / a.kicks.iter().map(|p| p.abs()).fold(1e-300, f64::max));
        }
        // Entries, bookkeeping, start, stations.
        for (id, ea) in &pr.entries {
            let Some(eb) = ps.entries.get(id) else {
                put("entries missing", f64::NAN);
                continue;
            };
            for v in 0..crate::paths::site::VARIANTS {
                match (&ea[v], &eb[v]) {
                    (Some((na, wa)), Some((nb, wb))) => {
                        if na != nb {
                            put("entry node", f64::NAN);
                        }
                        let sc = wa.iter().map(|z| z.abs()).fold(1e-300, f64::max);
                        put("entry state (rel)", wa.iter().zip(wb).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / sc);
                    }
                    (None, None) => {}
                    _ => put("entry presence", f64::NAN),
                }
            }
        }
        put("separated differ", (pr.separated != ps.separated) as u8 as f64);
        put("slow_k differ", (pr.slow_k != ps.slow_k) as u8 as f64);
        put("checked differ", (pr.checked != ps.checked) as u8 as f64);
        put("start differ", (pr.start != ps.start) as u8 as f64);
        put("e_fibre (rel)", (pr.e_fibre - ps.e_fibre).abs() / pr.e_fibre.abs().max(1e-300));
        put("memory (rel)", (pr.memory - ps.memory).abs() / pr.memory.abs().max(1e-300));
        for v in 0..crate::paths::site::VARIANTS {
            match (&pr.stations[v], &ps.stations[v]) {
                (Some(a), Some(b)) => {
                    if a.at != b.at {
                        put("station node", f64::NAN);
                    }
                    let sc = a.x.iter().map(|z| z.abs()).fold(1e-300, f64::max);
                    put("station x (rel)", a.x.iter().zip(&b.x).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / sc);
                }
                (None, None) => {}
                _ => put("station presence", f64::NAN),
            }
        }
        // The temperature's sweep: the product's (J_lin) against the prototype's (none).
        let ra: Vec<&crate::paths::record::Record> = pr.records.iter().map(|(_, r)| r).collect();
        let rb: Vec<&crate::paths::record::Record> = ps.records.iter().map(|(_, r)| r).collect();
        let (sa, _) = crate::paths::record::sweep(&ra, &pr.maps, hm).unwrap();
        std::env::set_var("ZLC_KPROTO", "1");
        let (sb, _) = crate::paths::record::sweep(&rb, &ps.maps, hm).unwrap();
        std::env::remove_var("ZLC_KPROTO");
        let hs = sa.heating.iter().flat_map(|h| h.iter()).map(|x| x.abs()).fold(1e-300, f64::max);
        let dh = sa.heating.iter().zip(&sb.heating).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0.0, f64::max);
        put("sweep heating (rel max)", dh / hs);
        let mean = |s: &crate::paths::record::Sweep| -> [f64; 3] { let n = s.heating.len() as f64; [0, 1, 2].map(|a| s.heating.iter().map(|h| h[a]).sum::<f64>() / n) };
        let (ma, mb) = (mean(&sa), mean(&sb));
        put("sweep heating path mean (rel)", ma.iter().zip(&mb).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / ma.iter().map(|x| x.abs()).fold(1e-300, f64::max));
        put("sweep power", sa.power.iter().zip(&sb.power).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0.0, f64::max));
        eprintln!("KSCANP path {pi}: {} nodes; product scan {:.3} s, prototype {:.3} s (wall); heating mean (µK/µs) product {:?} prototype {:?}", path.nodes.len(), t0.elapsed().as_secs_f64() - (t1.elapsed().as_secs_f64()), t1.elapsed().as_secs_f64(), ma, mb);
    }
    eprintln!("KSCANP total wall: product {tp:.3} s, prototype {tk:.3} s; fallbacks {}", super::scanp::FALLBACKS.load(std::sync::atomic::Ordering::Relaxed));
    for (k, v) in &worst {
        eprintln!("KSCANP worst {k}: {v:.3e}");
    }
}

/// LIMIT-K round 4, item 4: the point node's direct terms on contiguous rows (`motion_model::point_flat`) against the
/// default loop: every node of the path made both ways, the prototype's node quantities compared bit for bit (X₁,
/// Λ₁, K_f, and with ZLC_KORDERS Ẋ, X¹, Λ_lag, Λ̃₁), then pinned (ZLC_KCPU) the point node timed both ways, the least
/// of ZLC_KROUNDS rounds, with the direct terms' stage alone (ZLC_POINTSTAGES).
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_point_flat() {
    set_frozen();
    let cpu: usize = env_or("ZLC_KCPU", "1").parse().unwrap();
    pin(cpu);
    let rounds: usize = env_or("ZLC_KROUNDS", "3").parse().unwrap();
    let (reference, _) = models();
    let (_, path) = the_path();
    let mk = making(&reference);
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let hm = mk.hbar_over_mass;
    let orders = std::env::var("ZLC_KORDERS").is_ok();
    let k = crate::paths::study_cut(&point_nodes(&reference, &path)[0], &mk).expect("a cut");
    let o = Opts { k, kf: true, judge: false, dual_map: false };
    let mut sc = Scratch::default();
    let mut tl = Tally::default();
    let mut differ = 0usize;
    let mut worst = 0.0f64;
    for &(t, r, kappa) in &path.nodes {
        motion_model::point_flat(false);
        let a = reference.point_node(r, kappa, t, READ).unwrap();
        motion_model::point_flat(true);
        let b = reference.point_node(r, kappa, t, READ).unwrap();
        motion_model::point_flat(false);
        let v = orders.then(|| kappa.map(|x| hm * x));
        let ka = kernel::build_with(&a, v, blocks, &ground, &o, &mut sc, &mut tl).unwrap();
        let kb = kernel::build_with(&b, v, blocks, &ground, &o, &mut sc, &mut tl).unwrap();
        let mut pairs: Vec<(&Mat, &Mat)> = vec![(&ka.x, &kb.x), (&ka.lambda, &kb.lambda)];
        if let (Some(x), Some(y)) = (&ka.kf, &kb.kf) {
            for ax in 0..3 {
                pairs.push((&x[ax], &y[ax]));
            }
        }
        if orders {
            pairs.extend([(&ka.xdot, &kb.xdot), (&ka.x1, &kb.x1), (&ka.lambda_lag, &kb.lambda_lag), (&ka.ltilde1, &kb.ltilde1)]);
        }
        for (x, y) in pairs {
            if x.data != y.data {
                differ += 1;
                worst = worst.max(rel(y, x));
            }
        }
    }
    eprintln!("KFLAT {} nodes: matrices differing {differ}, worst relative {worst:.3e}", path.nodes.len());
    let n = path.nodes.len() as f64;
    let mut best = [f64::INFINITY; 2];
    let mut stage5 = [[f64::INFINITY; 2]; 2];
    for _ in 0..rounds {
        for (j, on) in [false, true].into_iter().enumerate() {
            motion_model::point_flat(on);
            let _ = motion_model::point_stages_take();
            let t0 = std::time::Instant::now();
            let made = point_nodes(&reference, &path);
            let dt = t0.elapsed().as_secs_f64() / n * 1e3;
            let st = motion_model::point_stages_take();
            drop(made);
            best[j] = best[j].min(dt);
            stage5[0][j] = stage5[0][j].min(st[20].0 / n * 1e6);
            stage5[1][j] = stage5[1][j].min(st[5].0 / n * 1e6);
        }
    }
    motion_model::point_flat(false);
    eprintln!("KFLAT best of {rounds} (cpu {cpu}): ms/point node default {:.4} flat {:.4}; stage 20 (the direct terms' loop) µs/node default {:.1} flat {:.1}; stage 5 (the decay) {:.1} / {:.1}", best[0], best[1], stage5[0][0], stage5[0][1], stage5[1][0], stage5[1][1]);
}

/// LIMIT-K round 5, item 4: the point node's decay and probe sums for the selection composed at the node's time t --
/// per channel the composed L_c(t), ∂L_c(t) (the lab's jumps) and Γ(t) = Σ_c L_c†L_c, the pair parts of F_a and D_a
/// from them, less the pairs whose beat has no slot (dropped) -- against the lab's slot-by-slot composition
/// (`lab::at`), element by element; and its time against the point node's decay stage (stage 5, ZLC_POINTSTAGES).
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_point_compose() {
    set_frozen();
    let cpu: usize = env_or("ZLC_KCPU", "1").parse().unwrap();
    pin(cpu);
    let rounds: usize = env_or("ZLC_KROUNDS", "3").parse().unwrap();
    let (reference, _) = models();
    let (_, path) = the_path();
    let nodes = point_nodes(&reference, &path);
    let n = nodes[0].dimension();
    let n2 = n * n;
    let layout = nodes[0].layout_of().clone();
    let dropped: Vec<_> = layout.decay_pairs.iter().filter(|p| p.slot.is_none()).copied().collect();
    let kept = layout.decay_pairs.len() - dropped.len();
    let comps: usize = layout.classes.iter().map(|c| c.components.len()).sum();
    // The channel of each composed jump (the order of `channel_views`: class, then axis at first sight).
    let mut chan: Vec<(usize, usize)> = Vec::new();
    for (ci, class) in layout.classes.iter().enumerate() {
        for c in &class.components {
            if !chan.contains(&(ci, c.axis as usize)) {
                chan.push((ci, c.axis as usize));
            }
        }
    }
    eprintln!("KCOMP n {n} slots {} classes {} components {comps} channels {} decay pairs {} (kept {kept}, no slot {})", layout.beats.len(), layout.classes.len(), chan.len(), layout.decay_pairs.len(), dropped.len());
    let (mut e_decay, mut e_force, mut e_diff, mut e_phase) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut best = f64::INFINITY;
    let mut pairs_done = 0usize;
    let half_i = C64::new(0.0, 0.5);
    for round in 0..rounds {
        let mut secs = 0.0;
        for node in &nodes {
            let t = node.t;
            let (lab0, _) = crate::paths::lab::at(node, t);
            let t0 = thread_cpu();
            let ph: Vec<C64> = node.beats().iter().map(|b| crate::paths::lab::phase(b.value, t)).collect();
            let mut decay = vec![C64::ZERO; n2];
            let mut fp = [vec![C64::ZERO; n2], vec![C64::ZERO; n2], vec![C64::ZERO; n2]];
            let mut dd = [vec![C64::ZERO; n2], vec![C64::ZERO; n2], vec![C64::ZERO; n2]];
            let mut count = 0usize;
            for (jc, jump) in lab0.jumps.iter().enumerate() {
                let (ci, axis) = chan[jc];
                let k2 = layout.classes[ci].class.wave_number.powi(2);
                let em: [f64; 3] = std::array::from_fn(|a| 0.5 * k2 * layout.patterns[axis][a][a]);
                // Rows: the places are row-major ascending, so each row's entries are one run.
                let at = &jump.at;
                let mut lo = 0;
                while lo < at.len() {
                    let row = at[lo].0;
                    let mut hi = lo;
                    while hi < at.len() && at[hi].0 == row {
                        hi += 1;
                    }
                    for il in lo..hi {
                        let (al, x) = (at[il].1, jump.value[il].conj());
                        let gx = [jump.gradient[0][il].conj(), jump.gradient[1][il].conj(), jump.gradient[2][il].conj()];
                        for ir in lo..hi {
                            let (ar, y) = (at[ir].1, jump.value[ir]);
                            let e = al * n + ar;
                            let xy = x * y;
                            decay[e] += xy;
                            for a in 0..3 {
                                let gy = jump.gradient[a][ir];
                                fp[a][e] += x * gy - gx[a] * y;
                                dd[a][e] += xy.scale(em[a]) + (gx[a] * gy).scale(0.5);
                            }
                            count += 1;
                        }
                    }
                    lo = hi;
                }
            }
            // The pairs whose beat has no slot: in the composed sum, not in the model's; taken off.
            for p in &dropped {
                let lc = &layout.classes[p.left.0 as usize].components[p.left.1 as usize];
                let rc = &layout.classes[p.right.0 as usize].components[p.right.1 as usize];
                let (_, lv, lg) = node.component(p.left.0 as usize, p.left.1 as usize);
                let (_, rv, rg) = node.component(p.right.0 as usize, p.right.1 as usize);
                let w = ph[lc.slot as usize].conj() * ph[rc.slot as usize];
                let k2 = layout.classes[p.left.0 as usize].class.wave_number.powi(2);
                let em: [f64; 3] = std::array::from_fn(|a| 0.5 * k2 * layout.patterns[lc.axis as usize][a][a]);
                for (il, &(bl, al)) in lc.entries.iter().enumerate() {
                    for (ir, &(br, ar)) in rc.entries.iter().enumerate() {
                        if bl != br {
                            continue;
                        }
                        let e = al as usize * n + ar as usize;
                        let (x, y) = (lv[il].conj(), rv[ir]);
                        let xy = x * y * w;
                        decay[e] -= xy;
                        for a in 0..3 {
                            fp[a][e] -= (x * rg[ir][a] - lg[il][a].conj() * y) * w;
                            dd[a][e] -= xy.scale(em[a]) + (lg[il][a].conj() * rg[ir][a] * w).scale(0.5);
                        }
                        count += 1;
                    }
                }
            }
            // F_a = −Σ_k ph_k ∂_aG_k − (i/2)·(pair part).
            let mut force = [vec![C64::ZERO; n2], vec![C64::ZERO; n2], vec![C64::ZERO; n2]];
            for a in 0..3 {
                for (k, p) in ph.iter().enumerate() {
                    let g = node.gradient(a, k);
                    for (o, x) in force[a].iter_mut().zip(g) {
                        *o = o.mul_add(-*p, *x);
                    }
                }
                for (o, x) in force[a].iter_mut().zip(&fp[a]) {
                    *o -= half_i * *x;
                }
            }
            secs += thread_cpu() - t0;
            pairs_done = count;
            if round == 0 {
                let rel = |a: &[C64], b: &[C64]| -> f64 {
                    let top = b.iter().map(|z| z.abs()).fold(0.0, f64::max).max(1e-300);
                    a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / top
                };
                e_decay = e_decay.max(rel(&decay, &lab0.decay.data));
                if let (Some(f0), Some(d0)) = (&lab0.force, &lab0.diffusion) {
                    for a in 0..3 {
                        e_force = e_force.max(rel(&force[a], &f0[a].data));
                        e_diff = e_diff.max(rel(&dd[a], &d0[a].data));
                    }
                }
                // The phases of the kept pairs against conj(ph_l)·ph_r.
                for p in layout.decay_pairs.iter().filter(|p| p.slot.is_some()) {
                    let lc = &layout.classes[p.left.0 as usize].components[p.left.1 as usize];
                    let rc = &layout.classes[p.right.0 as usize].components[p.right.1 as usize];
                    e_phase = e_phase.max((ph[p.slot.unwrap() as usize] - ph[lc.slot as usize].conj() * ph[rc.slot as usize]).abs());
                }
            }
        }
        let per = secs / nodes.len() as f64 * 1e6;
        best = best.min(per);
        eprintln!("KCOMP round {round}: composed decay + probes {per:.1} us/node ({pairs_done} pair products the last node)");
    }
    eprintln!("KCOMP max rel diff against lab::at: decay {e_decay:.3e} force {e_force:.3e} diffusion {e_diff:.3e}; kept pairs' phase against conj(ph_l)ph_r {e_phase:.3e}");
    eprintln!("KCOMP best of {rounds}: {best:.1} us/node over {} nodes (cpu {cpu})", nodes.len());
    // The point node's own stages on the same nodes (ZLC_POINTSTAGES).
    let _ = motion_model::point_stages_take();
    let t0 = thread_cpu();
    let again = point_nodes(&reference, &path);
    let all = thread_cpu() - t0;
    for (k, (t, _, c)) in motion_model::point_stages_take().iter().enumerate() {
        if *c > 0 && (k == 5 || k == 20) {
            eprintln!("KCOMP point stage {k}: {:.1} us/node ({c} calls)", 1e6 * t / again.len() as f64);
        }
    }
    eprintln!("KCOMP point node whole: {:.1} us/node", 1e6 * all / again.len() as f64);
}

/// LIMIT-K round 4, item 3: the test binary's allocator timed (ZLC_KALLOC on, `ALLOC_ON`): calls and seconds inside
/// alloc/dealloc/realloc over every thread, to see whether the nodes kept alive make the process heap the bottleneck.
struct TimedAlloc;
static ALLOC_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ALLOC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ALLOC_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ALLOC_BIG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// LIMIT-K round 7: the parts' allocation counts take only the calls of this size or more (ZLC_KTMIN, set at a test's
/// start).
static NALLOC_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn timed<T>(size: usize, f: impl FnOnce() -> T) -> T {
    if size >= NALLOC_MIN.load(std::sync::atomic::Ordering::Relaxed) {
        let _ = super::kernel::NALLOC.try_with(|c| c.set(c.get() + 1));
    }
    if !ALLOC_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return f();
    }
    let t0 = std::time::Instant::now();
    let r = f();
    ALLOC_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    ALLOC_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if size >= 512 * 1024 {
        ALLOC_BIG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    r
}
// SAFETY: every call forwards to the system allocator with the caller's layout; only a clock is read around it.
unsafe impl std::alloc::GlobalAlloc for TimedAlloc {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        timed(l.size(), || unsafe { std::alloc::System.alloc(l) })
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        timed(l.size(), || unsafe { std::alloc::System.dealloc(p, l) })
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        timed(l.size(), || unsafe { std::alloc::System.alloc_zeroed(l) })
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        timed(n, || unsafe { std::alloc::System.realloc(p, l, n) })
    }
}
#[global_allocator]
static TIMED_ALLOC: TimedAlloc = TimedAlloc;

/// The allocator's (calls, seconds, calls of 512 KB or more) since the last take; switched on by ZLC_KALLOC.
fn alloc_take() -> (u64, f64, u64) {
    ALLOC_ON.store(std::env::var("ZLC_KALLOC").is_ok(), std::sync::atomic::Ordering::Relaxed);
    (ALLOC_N.swap(0, std::sync::atomic::Ordering::Relaxed), ALLOC_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9, ALLOC_BIG.swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// LIMIT-K round 7 (item 2): eig(Λ) against what the scan reads of it -- the values alone (memory, separation) and
/// the frozen cell's two exponentials e^{Λδ} (Taylor, `expo`). Times (pinned, best of ZLC_KROUNDS) and differences.
#[test]
#[ignore = "LIMIT-K research"]
fn limit_k_eig_alt() {
    set_frozen();
    let cpu: usize = env_or("ZLC_KCPU", "1").parse().unwrap();
    pin(cpu);
    let rounds: usize = env_or("ZLC_KROUNDS", "5").parse().unwrap();
    let (reference, _) = models();
    let (_, path) = the_path();
    let mk = making(&reference);
    let ground = ground_counts(&reference);
    let blocks = &reference.structure().blocks;
    let nodes = point_nodes(&reference, &path);
    let k = std::env::var("ZLC_KK").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| crate::paths::study_cut(&nodes[0], &mk).expect("a cut"));
    let mut sc = Scratch::default();
    let mut tl = Tally::default();
    let kns: Vec<KNode> = nodes.iter().map(|n| kernel::build(n, blocks, &ground, &Opts { k, kf: true, judge: true, dual_map: false }, &mut sc, &mut tl).unwrap()).collect();
    let nn = kns.len();
    let ts: Vec<f64> = kns.iter().map(|kn| kn.t).collect();
    let dn = |i: usize| if i + 1 < nn { 0.5 * (ts[i + 1] - ts[i]) } else { 0.0 };
    let dp = |i: usize| if i > 0 { 0.5 * (ts[i] - ts[i - 1]) } else { 0.0 };
    // Checks.
    let (mut dval, mut dmem, mut dsep, mut dmap, mut dmap_rel_bound, mut rnd_eig, mut rnd_tay, mut maxnorm, mut maxj) = (0.0f64, 0.0f64, 0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    let mut es = motion_core::EigScratch::new();
    let mut vals = Vec::new();
    let (mut ex, mut tmp) = (Mat::zeros(0, 0), Mat::zeros(0, 0));
    for (i, kn) in kns.iter().enumerate() {
        let (e, _) = motion_core::eig(&kn.lambda).unwrap();
        motion_core::eigvals_in(&kn.lambda, &mut es, &mut vals).unwrap();
        for (a, b) in e.values.iter().zip(&vals) {
            dval = dval.max((*a - *b).abs());
        }
        let m1 = motion_model::riccati::memory(&e.values);
        let m2 = motion_model::riccati::memory(&vals);
        if m1 != m2 {
            dmem = dmem.max(((m1 - m2) / m1).abs());
        }
        let near = |v: C64, of: &[C64]| of.iter().map(|m| (*m - v).abs()).fold(f64::INFINITY, f64::min);
        let sep_of = |vs: &[C64]| vs.iter().map(|&v| near(v, &kn.mu_s)).fold(0.0, f64::max) < vs.iter().map(|&v| near(v, &kn.mu_f)).fold(f64::INFINITY, f64::min);
        if sep_of(&e.values) != sep_of(&vals) {
            dsep += 1;
        }
        let pw = super::expo::powers(&kn.lambda);
        maxnorm = maxnorm.max(pw.norm1 * dn(i).max(dp(i)));
        for d in [dn(i), dp(i)] {
            let r_t = super::expo::expm(&pw, d, &mut ex, &mut tmp);
            // The eigenbasis's: W diag(e^{λd}) W⁻¹ (the cell's `frozen_map` on the identity).
            let mut xh = e.left.clone();
            for a in 0..k {
                let f = e.values[a].scale(d).exp();
                for b in 0..k {
                    xh.data[a * k + b] = xh.data[a * k + b] * f;
                }
            }
            let (me, _) = Mat::mul(&e.right, &xh);
            let re = e.values.iter().map(|l| l.re);
            let spread = re.clone().fold(f64::NEG_INFINITY, f64::max) - re.fold(f64::INFINITY, f64::min);
            let r_e = e.kappa2 * motion_core::units::rounding(k) * (1.0 + d.abs() * spread.max(0.0));
            let diff = rel(&ex, &me);
            dmap = dmap.max(diff);
            dmap_rel_bound = dmap_rel_bound.max(diff / (r_e + r_t));
            rnd_eig = rnd_eig.max(r_e);
            rnd_tay = rnd_tay.max(r_t);
            let theta = pw.norm1 * d.abs();
            let mut j = 0;
            while theta / f64::powi(2.0, j as i32) > 0.8 {
                j += 1;
            }
            maxj = maxj.max(j);
        }
    }
    eprintln!("KEIG checks over {nn} nodes (k {k}): values max|diff| {dval:.3e}; memory rel diff {dmem:.3e}; separated differs at {dsep}; maps max rel diff {dmap:.3e} (= {dmap_rel_bound:.3} of the two roundings' sum); rounding eig-path max {rnd_eig:.3e}, Taylor max {rnd_tay:.3e}; max ‖Λδ‖₁ {maxnorm:.3}, max squarings {maxj}");
    // Times.
    let mut best = [f64::INFINITY; 5];
    for round in 0..rounds {
        let t0 = thread_cpu();
        for kn in &kns {
            let _ = motion_core::eig(&kn.lambda).unwrap();
        }
        let t1 = thread_cpu();
        let mut eo = motion_core::Eig::default();
        for kn in &kns {
            let _ = motion_core::eig_in(&kn.lambda, motion_core::EigOptions { kappa: false, centre: false }, &mut es, &mut eo).unwrap();
        }
        let t2 = thread_cpu();
        for kn in &kns {
            motion_core::eigvals_in(&kn.lambda, &mut es, &mut vals).unwrap();
        }
        let t3 = thread_cpu();
        for (i, kn) in kns.iter().enumerate() {
            let pw = super::expo::powers(&kn.lambda);
            super::expo::expm(&pw, dn(i), &mut ex, &mut tmp);
            super::expo::expm(&pw, dp(i), &mut ex, &mut tmp);
        }
        let t4 = thread_cpu();
        // The eig path's two maps (W·diag·W⁻¹ twice), given the decomposition.
        let (e, _) = motion_core::eig(&kns[0].lambda).unwrap();
        for _ in &kns {
            for _ in 0..2 {
                let (_, _) = Mat::mul(&e.right, &e.left);
            }
        }
        let t5 = thread_cpu();
        let per = [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4].map(|x| x / nn as f64 * 1e6);
        eprintln!("KEIG round {round}: us/node eig(kappa) {:.1} eig(no kappa) {:.1} values only {:.1} two Taylor exps {:.1} two eig-path maps {:.1}", per[0], per[1], per[2], per[3], per[4]);
        for (b, p) in best.iter_mut().zip(per) {
            *b = b.min(p);
        }
    }
    eprintln!("KEIG best of {rounds} (cpu {cpu}, {nn} nodes, k {k}): us/node eig(kappa) {:.1} eig(no kappa) {:.1} values only {:.1} two Taylor exps {:.1} two eig-path maps {:.1}", best[0], best[1], best[2], best[3], best[4]);
}

/// LIMIT-M7: a bitwise digest of a node's outputs (every matrix the scan reads), for "the same numbers" across switches.
fn m7_digest(kn: &KNode, h: &mut u64) {
    let mut eat = |m: &Mat| {
        for z in &m.data {
            for b in [z.re.to_bits(), z.im.to_bits()] {
                *h = (*h ^ b).wrapping_mul(0x100000001b3);
            }
        }
        *h = (*h ^ (m.rows as u64 * 7919 + m.cols as u64)).wrapping_mul(0x100000001b3);
    };
    for m in [&kn.v, &kn.w, &kn.x, &kn.dx, &kn.lambda, &kn.y, &kn.dy, &kn.c_s, &kn.wg, &kn.c_f, &kn.xdot, &kn.x1, &kn.lambda_lag, &kn.ltilde1, &kn.xddot, &kn.ltilde2, &kn.kmat, &kn.bscf] {
        eat(m);
    }
    if let Some(k) = &kn.kf {
        for m in k {
            eat(m);
        }
    }
    for z in kn.mu_s.iter().chain(&kn.mu_f).chain(&kn.nu) {
        *h = (*h ^ z.re.to_bits() ^ z.im.to_bits().rotate_left(17)).wrapping_mul(0x100000001b3);
    }
}

/// LIMIT-M7: the reference's node as the scan makes it (with X¹ where ZLC_M7LAG, the cell's second order from the
/// neighbours' Rates where ZLC_M7ORD2, K_f, the judge), on a dumped path's nodes, timed alone on one pinned core:
/// per node ms, the parts (`Tally`), and a digest of every output (bit for bit across switches). ZLC_KPAR=n: n threads
/// pinned to ZLC_K8MASK's cores at once (the concurrent per-node cost).
#[test]
#[ignore = "LIMIT-M7 research"]
fn limit_m7_node() {
    let cpu: usize = env_or("ZLC_KCPU", "10").parse().unwrap();
    pin(cpu);
    let rounds: usize = env_or("ZLC_KROUNDS", "3").parse().unwrap();
    let (reference, _) = models();
    let (_, path) = the_path();
    let blocks = &reference.structure().blocks;
    let ground = ground_counts(&reference);
    let hm = reference.scene().hbar_over_mass();
    let sel = motion_model::Making { lift: false, probes: motion_model::Probing::ALL };
    let t0 = std::time::Instant::now();
    let nodes: Vec<NodeRef> = path.nodes.iter().map(|&(t, r, kappa)| motion_model::with_diag_probes(|| reference.point_node(r, kappa, t, sel)).expect("the node")).collect();
    let point_ms = t0.elapsed().as_secs_f64() / nodes.len() as f64 * 1e3;
    let k: usize = env_or("ZLC_KK", "34").parse().unwrap();
    let lag = std::env::var("ZLC_M7LAG").is_ok();
    let ord2 = std::env::var("ZLC_M7ORD2").is_ok();
    let vel: Vec<[f64; 3]> = path.nodes.iter().map(|&(_, _, kappa)| kappa.map(|x| hm * x)).collect();
    let t1 = std::time::Instant::now();
    let rates: Vec<Rates> = if ord2 { nodes.iter().zip(&vel).map(|(n, v)| Rates::of(n, *v, n.t).0).collect() } else { Vec::new() };
    let rates_ms = t1.elapsed().as_secs_f64() / nodes.len() as f64 * 1e3;
    let o = Opts { k, kf: true, judge: true, dual_map: false };
    let count = nodes.len() as f64;
    let one = |i: usize, sc: &mut Scratch, tl: &mut Tally, h: &mut u64| {
        let o2 = ord2.then(|| kernel::Ord2 { at: &rates[i], lo: i.checked_sub(1).map(|j| &rates[j]), hi: rates.get(i + 1) });
        kernel::KEEP_CF.with(|c| c.set(true));
        let mut kn = kernel::build_with2(&nodes[i], lag.then_some(vel[i]), o2.as_ref(), blocks, &ground, &o, sc, tl).expect("the node");
        kernel::KEEP_CF.with(|c| c.set(false));
        m7_digest(&kn, h);
        *h = (*h ^ kernel::MAP_RATIO.with(|c| c.get()).to_bits() ^ kernel::SOLVE_ERR.with(|c| c.get()).to_bits().rotate_left(29)).wrapping_mul(0x100000001b3);
        kn.give_unread(false);
        kn.give_back();
    };
    let mut best = f64::INFINITY;
    let mut tbest = Tally::default();
    let mut sbest = ([0.0; kernel::M7T_N], [0u64; kernel::M7T_N]);
    let mut digest = 0u64;
    let mut sc = Scratch::default();
    for round in 0..rounds {
        let mut tl = Tally::default();
        let mut h = 0xcbf29ce484222325u64;
        kernel::M7T.with(|c| *c.borrow_mut() = ([0.0; kernel::M7T_N], [0; kernel::M7T_N]));
        let c0 = thread_cpu();
        for i in 0..nodes.len() {
            one(i, &mut sc, &mut tl, &mut h);
        }
        let per = (thread_cpu() - c0) / count * 1e3;
        eprintln!("M7NODE round {round}: {per:.4} ms/node digest {h:016x}");
        if round > 0 && h != digest {
            eprintln!("M7NODE digest differs between rounds");
        }
        digest = h;
        if per < best {
            best = per;
            tbest = tl;
            sbest = kernel::M7T.with(|c| *c.borrow());
        }
    }
    eprintln!("M7NODE best of {rounds} over {} nodes (cpu {cpu}, k {k}, lag {lag}, ord2 {ord2}): {best:.4} ms/node; point {point_ms:.4} ms/node, Rates {rates_ms:.4} ms/node; digest {digest:016x}", nodes.len());
    eprintln!("M7NODE parts {}", tbest.line());
    let subs: Vec<String> = (0..kernel::M7T_N).filter(|&i| sbest.1[i] > 0).map(|i| format!("{i}={:.1}us/{:.1}", sbest.0[i] / count * 1e6, sbest.1[i] as f64 / count)).collect();
    eprintln!("M7SUB per node (us/calls): {}", subs.join(" "));
    if std::env::var("ZLC_M8POINT").is_ok() {
        // LIMIT-M8: the point nodes again as the scan makes them (the probe sums on the thread's last sector, the
        // scan's `with_diag_probes` and SEL), best of the rounds, with the fold's stage clock (ZLC_POINTSTAGES).
        let mask = kernel::last_sector_states(blocks, nodes[0].dimension());
        let mut bestp = f64::INFINITY;
        let mut st_best = [(0.0, 0.0, 0u64); 24];
        for round in 0..rounds {
            let _ = motion_model::point_stages_take();
            let t0 = std::time::Instant::now();
            for &(t, r, kappa) in &path.nodes {
                let made = || motion_model::with_diag_probes(|| reference.point_node(r, kappa, t, sel));
                let nd = match &mask {
                    Some(on) => motion_model::with_probe_states(on, made),
                    None => made(),
                };
                std::hint::black_box(nd.expect("the node"));
            }
            let per = t0.elapsed().as_secs_f64() / count * 1e3;
            let st = motion_model::point_stages_take();
            eprintln!("M8POINT round {round}: {per:.4} ms/node (mask {})", mask.is_some());
            if per < bestp {
                bestp = per;
                st_best = st;
            }
        }
        let line: Vec<String> = st_best.iter().enumerate().filter(|(_, x)| x.2 > 0).map(|(k, (s, w, c))| format!("{k}={:.1}us/{:.2e}w/{:.1}", s / count * 1e6, w / count, *c as f64 / count)).collect();
        eprintln!("M8POINT best {bestp:.4} ms/node; stages (us/work/calls per node): {}", line.join(" "));
    }
    if let Some(np) = std::env::var("ZLC_KPAR").ok().and_then(|v| v.parse::<usize>().ok()) {
        use rayon::prelude::*;
        let mask = std::env::var("ZLC_K8MASK").ok().and_then(|v| usize::from_str_radix(&v, 16).ok()).unwrap_or(0x3C03);
        let cores: Vec<usize> = (0..64).filter(|b| mask >> b & 1 == 1).collect();
        let list = cores.clone();
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
            fn GetCurrentProcess() -> isize;
            fn SetProcessAffinityMask(process: isize, mask: usize) -> i32;
        }
        // SAFETY: pseudo-handles and masks of existing CPUs.
        unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(np)
            .start_handler(move |i| unsafe {
                SetThreadAffinityMask(GetCurrentThread(), 1usize << list[i % list.len()]);
            })
            .build()
            .unwrap();
        let mut bestp = f64::INFINITY;
        // LIMIT-M8: each pool thread keeps one Scratch (as the run's threads do), the node list repeated ZLC_KPARREP
        // times per round; the threads' CPU seconds read by a broadcast before and after.
        thread_local! { static PSC: std::cell::RefCell<(Scratch, Tally)> = std::cell::RefCell::new((Scratch::default(), Tally::default())); }
        let reps: usize = env_or("ZLC_KPARREP", "4").parse().unwrap();
        let total = nodes.len() * reps;
        for round in 0..rounds {
            pool.broadcast(|_| PSC.with(|c| c.borrow_mut().1 = Tally::default()));
            let cpu0: f64 = pool.broadcast(|_| thread_cpu_os()).iter().sum();
            let w0 = std::time::Instant::now();
            let busy: f64 = pool.install(|| {
                (0..total)
                    .into_par_iter()
                    .with_max_len(1)
                    .map(|j| {
                        let c0 = std::time::Instant::now();
                        let mut h = 0u64;
                        PSC.with(|c| {
                            let mut c = c.borrow_mut();
                            let (sc, tl) = &mut *c;
                            one(j % nodes.len(), sc, tl, &mut h);
                        });
                        c0.elapsed().as_secs_f64()
                    })
                    .sum()
            });
            let wall = w0.elapsed().as_secs_f64();
            let cpu1: f64 = pool.broadcast(|_| thread_cpu_os()).iter().sum();
            let per = busy / total as f64 * 1e3;
            if per < bestp {
                let mut tp = Tally::default();
                for t in pool.broadcast(|_| PSC.with(|c| c.borrow().1.clone())) {
                    tp.merge(&t);
                }
                eprintln!("M7PAR parts {}", tp.line());
            }
            bestp = bestp.min(per);
            eprintln!("M7PAR round {round}: {np} threads on {cores:?}: {per:.4} ms/node (each node's elapsed time on its core); cpu {:.4} ms/node; wall x threads {:.4} ms/node", (cpu1 - cpu0) / total as f64 * 1e3, wall * np as f64 / total as f64 * 1e3);
        }
        eprintln!("M7PAR best of {rounds}: {np} threads {bestp:.4} ms/node against one thread {best:.4}");
    }
}

/// LIMIT-M8 (measurement): the dumped sub-step generators (`cell::m8_dump`, ZLC_M8EIGDUMP) decomposed one by one,
/// best of 3 per matrix: the values alone, the decomposition on kept scratch without κ₂, `eig` (fresh scratch, κ₂).
#[test]
#[ignore = "LIMIT-M8 research"]
fn limit_m8_eig_dump() {
    let path = std::env::var("ZLC_M8EIGDUMP").unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let mut mats = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let n = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize;
        at += 8;
        let mut m = Mat::zeros(n, n);
        for z in m.data.iter_mut() {
            let re = f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
            let im = f64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
            *z = C64::new(re, im);
            at += 16;
        }
        mats.push(m);
    }
    let best = |f: &mut dyn FnMut()| -> f64 {
        (0..3).map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64()
        }).fold(f64::INFINITY, f64::min)
    };
    let (mut tv, mut ti, mut te) = (0.0, 0.0, 0.0);
    let mut sc = motion_core::EigScratch::new();
    let mut vals = Vec::new();
    let mut out = motion_core::Eig::default();
    for a in &mats {
        tv += best(&mut || { std::hint::black_box(motion_core::eigvals_in(a, &mut sc, &mut vals).unwrap()); });
        ti += best(&mut || { std::hint::black_box(motion_core::eig_in(a, motion_core::EigOptions { kappa: false, centre: false }, &mut sc, &mut out).unwrap()); });
        te += best(&mut || { std::hint::black_box(motion_core::eig(a).unwrap()); });
    }
    let n = mats.len() as f64;
    eprintln!("M8EIGDUMP {} matrices (n {}): values {:.1} us, decomposition (kept scratch, no kappa) {:.1} us, eig with kappa {:.1} us", mats.len(), mats.first().map_or(0, |m| m.rows), tv / n * 1e6, ti / n * 1e6, te / n * 1e6);
}
