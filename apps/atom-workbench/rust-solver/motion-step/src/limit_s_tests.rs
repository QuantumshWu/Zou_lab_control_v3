//! LIMIT_S (research only): the step prototype (`ZLC_MSTEP`) against the existing step on the same trajectories --
//! the same seeds, so the same Brownian tree and the same jump streams. Run by name with `ZLC_MSTEP=1`.
use crate::limit_f_tests::{envf, scene};
use crate::trajectory::{Fate, Reads, Trajectory};
use motion_stats::Start;
use std::sync::atomic::Ordering::Relaxed;

/// Per trajectory, off (existing step) against on (prototype), readings every `LIMS_EVERY` steps: the jumps, the fate,
/// the first reading where the two differ beyond `LIMS_SAME` (relative, κ and r), the largest difference before it,
/// the counted work and the booked ∫x dt (x_pop, x_T) at the end, and the time a step.
#[test]
#[ignore = "limit study S: run by name"]
fn limit_s_pair() {
    crate::step::mstep_init();
    crate::step::KERNEL_STEP.store(false, Relaxed);
    let name = std::env::var("LIMA_SCENE").unwrap_or_else(|_| "pgc3d".into());
    let tau = envf("LIMA_TAU", match name.as_str() { "tilt0" => 0.62, "tilt2" => 0.31, _ => 0.4741346189956611 });
    let ntraj = envf("LIMF_NTRAJ", 24.0) as u64;
    let steps = envf("LIMA_STEPS", 200.0) as usize;
    let end = steps as f64 * tau;
    // part 2: LIMS_X=1 the explicit model (LIMS_X_FILE, LIMS_X_KEEP; `explicit9`), its steps to the prototype with LIMF_X=1
    let explicit = envf("LIMS_X", 0.0) > 0.0;
    let (mut model, g) = if explicit { explicit9(tau, end) } else { let (m, g, _) = scene(&name, tau); (m, g) };
    crate::noise::NX_RECORD.store(explicit, Relaxed);
    let mut white = [0.0f64; 2];
    let mut k2 = [[0.0f64; 3]; 2];
    let every = envf("LIMS_EVERY", 10.0) as usize;
    let stops: Vec<f64> = (1..=steps / every).map(|i| (i * every) as f64 * tau).collect();
    let same = envf("LIMS_SAME", 1e-6);
    // the start's κ (1/µm): LIMS_K="kx,ky,kz" (a hot atom's, e.g. a whole run's thermal start), else LIMIT_F's cold one
    let k0: [f64; 3] = std::env::var("LIMS_K").ok().map(|v| { let x: Vec<f64> = v.split(',').map(|t| t.parse().unwrap()).collect(); [x[0], x[1], x[2]] }).unwrap_or([1.0, -1.0, 0.5]);
    let start = |id: u64| Start { trajectory: 100 + id, state: g, r: [0.05, 0.0, 0.0], kappa: k0 };
    // the tables on these trajectories' own walk (as a run buys them on its scout's)
    crate::step::KERNEL_STEP.store(false, Relaxed);
    let walks: Vec<motion_model::Walked> = (0..ntraj).map(|id| Trajectory { start: start(id), seed: 7, lattice: 2.0 * tau, end, spacing: end }.run(&model, tau, &stops, &Reads::default()).walked).collect();
    model.buy(&motion_model::Walked::reduce(walks.iter())).unwrap();
    let mut outs = Vec::new();
    let mut us = [0.0f64; 2];
    let stages = envf("LIMS_STAGES", 0.0) > 0.0;
    for mode in 0..2 {
        crate::step::KERNEL_STEP.store(mode == 1, Relaxed);
        motion_model::limit_a_counters::NODE_STAGES_ON.store(stages && mode == 1, Relaxed);
        crate::noise::NX_SUMS.with(|c| c.set([0.0; 6]));
        let t0 = std::time::Instant::now();
        let c0 = motion_core::kt::rdtsc();
        crate::step::EXT_FAST.with(|c| c.set(0));
        if mode == 1 {
            crate::step::XT.with(|c| c.set([0; 8]));
            crate::step::XT2.with(|c| c.set([0; 4]));
            crate::step::XW.with(|c| c.set([0.0; 4]));
            crate::limit_f16::W2T.with(|c| c.set([0; 4]));
            crate::limit_f16::W2C.with(|c| c.set([0.0; 4]));
            crate::limit_s_fdress::FDT.with(|c| c.set([0; 12]));
            crate::limit_s_fdress::FDC.with(|c| c.set([0.0; 12]));
        }
        let mut made = 0u64;
        let o: Vec<_> = (0..ntraj)
            .map(|id| {
                let out = Trajectory { start: start(id), seed: 7, lattice: 2.0 * tau, end, spacing: end }.run(&model, tau, &stops, &Reads::default());
                made += out.steps;
                out
            })
            .collect();
        us[mode] = t0.elapsed().as_secs_f64() / made.max(1) as f64 * 1e6;
        if mode == 0 && crate::step::KT16.load(Relaxed) {
            let cyc_per_us = motion_core::kt::rdtsc().wrapping_sub(c0) as f64 / (t0.elapsed().as_secs_f64() * 1e6);
            eprintln!("LIMS8 existing step: fast part {:.1} us a step of {:.1}", crate::step::EXT_FAST.with(|c| c.get()) as f64 / cyc_per_us / made.max(1) as f64, us[0]);
        }
        if mode == 1 && crate::step::KT16.load(Relaxed) {
            // LIMIT_S part 8: the prototype's step by parts (µs a step; TSC cycles to µs by this loop's own rate)
            let cyc_per_us = motion_core::kt::rdtsc().wrapping_sub(c0) as f64 / (t0.elapsed().as_secs_f64() * 1e6);
            let per = made.max(1) as f64;
            let x = crate::step::XT.with(|c| c.get());
            let tot: u64 = x.iter().sum();
            eprintln!("LIMS8 step parts (us a step; TSC {:.1} cycles/us; sum {:.1} of {:.1}): {}", cyc_per_us, tot as f64 / cyc_per_us / per, us[1], crate::step::XT_NAMES.iter().zip(x.iter()).map(|(nm, v)| format!("{nm} {:.1}", *v as f64 / cyc_per_us / per)).collect::<Vec<_>>().join(", "));
            let xw = crate::step::XW.with(|c| c.get());
            let x2 = crate::step::XT2.with(|c| c.get());
            eprintln!("LIMS8 counted work a step: whole runs {:.4e} (per us {:.0}), runs to s* {:.4e} (per us {:.0}), fast part {:.4e} (per us {:.0}), whole step {:.4e} (per us {:.0}); the rest {:.4e} (per us {:.0})", xw[0] / per, xw[0] / per / (x[2] as f64 / cyc_per_us / per), xw[1] / per, xw[1] / per / (x[5] as f64 / cyc_per_us / per).max(1e-9), xw[2] / per, xw[2] / per / (x2[1] as f64 / cyc_per_us / per).max(1e-9), xw[3] / per, xw[3] / per / us[1], (xw[3] - xw[0] - xw[1] - xw[2]) / per, (xw[3] - xw[0] - xw[1] - xw[2]) / per / (us[1] - (x[2] + x[5] + x2[1]) as f64 / cyc_per_us / per));
            eprintln!("LIMS8 after pieces (us a step): {}", crate::step::XT2_NAMES.iter().zip(x2.iter()).map(|(nm, v)| format!("{nm} {:.1}", *v as f64 / cyc_per_us / per)).collect::<Vec<_>>().join(", "));
            let w2 = crate::limit_f16::W2T.with(|c| c.get());
            let w2c = crate::limit_f16::W2C.with(|c| c.get());
            eprintln!("LIMS8 walk small (us a step): {}; counts a walked node: small Omega_2 elements {:.1}, N combos x powers {:.1}, small first-order elements {:.1} ({:.1} nodes a step)", crate::limit_f16::W2T_NAMES.iter().zip(w2.iter()).map(|(nm, v)| format!("{nm} {:.1}", *v as f64 / cyc_per_us / per)).collect::<Vec<_>>().join(", "), w2c[1] / w2c[0].max(1.0), w2c[2] / w2c[0].max(1.0), w2c[3] / w2c[0].max(1.0), w2c[0] / per);
            let ns = crate::step::kt16_ns();
            eprintln!("LIMS8 kernel sections (us a step, whole + to s*): {}", crate::limit_f16::SECTIONS16.iter().zip(ns.iter()).map(|(nm, v)| format!("{nm} {:.1}", *v as f64 / 1e3 / per)).collect::<Vec<_>>().join(", "));
            let f = crate::limit_s_fdress::FDT.with(|c| c.get());
            let ftot: u64 = f.iter().sum();
            let names: &[&str] = if crate::limit_s_fd8::FD8.load(Relaxed) == 1 { &crate::limit_s_fd8::FD8T_NAMES } else { &crate::limit_s_fdress::FDT_NAMES };
            eprintln!("LIMS8 dressed quadrature (us a step; sum {:.1}): {}", ftot as f64 / cyc_per_us / per, names.iter().zip(f.iter()).map(|(nm, v)| format!("{nm} {:.1}", *v as f64 / cyc_per_us / per)).collect::<Vec<_>>().join(", "));
            let q = crate::limit_s_fdress::FDC.with(|c| c.get());
            let r = q[0].max(1.0);
            eprintln!("LIMS8 dressed quadrature counts: runs {} ({:.2} a step); a run: nodes {:.1}, sum_b mb^3 a node {:.1}, sum_b mb^2 a node {:.1}, unresolved {:.1}, unres*m^2 {:.0}, cancel {:.1}, doubly fast {:.1}, used pairs a node {:.1}, slots {:.1}, pairs {:.1}, m {:.1}", q[0], q[0] / per, q[1] / r, q[2] / q[1].max(1.0), q[3] / q[1].max(1.0), q[4] / r, q[5] / r, q[6] / r, q[7] / r, q[8] / q[1].max(1.0), q[9] / r, q[10] / r, q[11] / r);
        }
        let x = crate::noise::NX_SUMS.with(|c| c.get());
        white[mode] = x[4] / x[5].max(1e-300);
        for out in &o {
            if let Some(r) = out.readings.last() {
                for a in 0..3 {
                    k2[mode][a] += r.kappa[a] * r.kappa[a] / ntraj as f64;
                }
            }
        }
        outs.push(o);
    }
    crate::step::KERNEL_STEP.store(false, Relaxed);
    motion_model::limit_a_counters::NODE_STAGES_ON.store(false, Relaxed);
    if stages {
        // the table node's stages (ns a prototype step; read.rs `stage(k)`), and the lean kernel's own
        let per = (ntraj as f64 * steps as f64).max(1.0);
        let st: Vec<String> = (0..16).map(|k| format!("{k}:{:.0}", motion_model::limit_a_counters::NODE_STAGES[k].load(Relaxed) as f64 / per)).collect();
        eprintln!("LIMS node stages ns a step: {}", st.join(" "));
    }
    let q = crate::limit_f::KSTAT.with(|c| c.get());
    let c = q[0].max(1) as f64;
    eprintln!("LIMS kernel calls {} per step {:.2}: nodes {:.1} rule points {:.1} pairs {:.1} kept {:.1} Filon {:.1}; calls' own time {:.1} us each (walk), {:.1} (reused)", q[0], q[0] as f64 / (steps as f64 * ntraj as f64), q[1] as f64 / c, q[2] as f64 / c, q[3] as f64 / c, q[4] as f64 / c, q[5] as f64 / c, q[26] as f64 / 1e3 / c, q[27] as f64 / 1e3 / q[8].max(1) as f64);
    eprintln!("LIMS scene {name} tau {tau} trajectories {ntraj} steps {steps} readings every {every}; us/step existing {:.2} prototype {:.2}; fallbacks {}", us[0], us[1], crate::step::FALLBACKS.with(|c| c.get()));
    eprintln!("LIMS3 walk unresolved (handed to the existing step): {}", crate::step::WALK_UNRESOLVED.load(std::sync::atomic::Ordering::Relaxed));
    {
        let x = crate::step::KCHK_SUMS.with(|c| c.get());
        if x[0] > 0.0 {
            eprintln!("LIMS4 kick check (dropped pairs against every pair kept): runs {} with a pair dropped {} (mean dropped {:.2}); rms |dk|/rms |k| {:.3e}; mean dk along kappa {:.3e} (rms {:.3e}) 1/um; largest |dk|/|k| {:.2e}; runs |dk|>1e-3|k| {} of them after a jump {}", x[0], x[1], x[2] / x[0], (x[3] / x[4].max(1e-300)).sqrt(), x[5] / x[0], (x[6] / x[0]).sqrt(), x[7], x[8], x[9]);
        }
    }
    {
        let x = crate::step::JCHK_SUMS.with(|c| c.get());
        if x[0] > 0.0 {
            eprintln!("LIMS4 jump law check over {} jumps: |kernel to s* - resolved| mean {:.2e} max {:.2e}; |search's partial gap - resolved| mean {:.2e} max {:.2e}; |search - target| mean {:.2e}; |fresh kernel to s* - kernel to s*| mean {:.2e} max {:.2e}; |fresh whole - whole| mean {:.2e} max {:.2e}", x[0], x[1] / x[0], x[3], x[2] / x[0], x[4], x[5] / x[0], x[6] / x[0], x[7], x[8] / x[0], x[9]);
        }
    }
    {
        let x = crate::step::RUN_SUMS.with(|c| c.get());
        if x[0] > 0.0 {
            eprintln!("LIMS4 explicit kernel runs {}: mean points {:.1} pairs {:.1} kept {:.1} Filon {:.1}; walk's largest |Omega_1|_F a gap mean {:.3e} max {:.3e}", x[0], x[1] / x[0], x[2] / x[0], x[3] / x[0], x[4] / x[0], x[5] / x[0], x[6]);
        }
    }
    {
        let x = crate::step::GX_SUMS.with(|c| c.get());
        if x[0] > 0.0 {
            let ns = crate::step::kt16_ns();
            let tot: u64 = ns.iter().take(7).sum();
            eprintln!("LIMS6 GX whole runs {}: Taylor terms a gap {:.2}, gaps a run {:.1}, x2 ops a run {:.3e}, walk_err mean {:.2e}; runs to s* {} mean points {:.1}; small x2 entries a run {:.1}; sections (us a whole run) {}", x[0], x[1] / x[2].max(1.0), x[2] / x[0], x[3] / x[0], x[4] / x[0], x[5], x[6] / x[5].max(1.0), x[7] / x[0], crate::limit_f16::SECTIONS16.iter().zip(ns.iter()).map(|(n, v)| format!("{n} {:.1}", *v as f64 / 1e3 / x[0])).collect::<Vec<_>>().join(", "));
            let _ = tot;
        }
    }
    {
        let x = crate::limit_s_fd8::FD8_CMP.with(|c| c.get());
        if x[0] > 0.0 {
            eprintln!("LIMS8 FD8 against part 7 over {} runs: largest |d sums|/max|sums| {:.3e}, largest |d booked|/booked {:.3e}", x[0], x[1], x[2]);
        }
    }
    eprintln!("LIMS4 jumps {} missing the law by > 1e-6: {}, largest miss {:.2e}", crate::step::JUMP_MISS[0].load(Relaxed), crate::step::JUMP_MISS[1].load(Relaxed), f64::from_bits(crate::step::JUMP_MISS[2].load(Relaxed)));
    if explicit {
        eprintln!("LIMS explicit: n {}; injected z second moment a us existing {:.4e} prototype {:.4e}; mean kappa^2 at the last reading (x, y, z) existing {:?} prototype {:?}", model.retained().states.len(), white[0], white[1], k2[0].map(|v| (v * 10.0).round() / 10.0), k2[1].map(|v| (v * 10.0).round() / 10.0));
    }
    {
        use motion_model::limit_a_counters as lc;
        eprintln!("LIMS lean nodes laid {} laid again at more terms {} read again in full {}; lean terms (generator, jump) {} {}", lc::LEAN_LAID.with(|c| c.get()), lc::LEAN_MORE.with(|c| c.get()), lc::LEAN_AGAIN.with(|c| c.get()), lc::LEAN_J_READ[0].load(Relaxed), lc::LEAN_J_READ[1].load(Relaxed));
    }
    let (mut same_jumps, mut tot) = (0, [0u64; 2]);
    let (mut wk, mut dev) = ([0.0f64; 2], [[0.0f64; 2]; 2]);
    for id in 0..ntraj as usize {
        let (a, b) = (&outs[0][id], &outs[1][id]);
        tot[0] += a.jumps;
        tot[1] += b.jumps;
        same_jumps += (a.jumps == b.jumps) as usize;
        wk[0] += a.work.0;
        wk[1] += b.work.0;
        dev[0][0] += a.deviation.0;
        dev[0][1] += a.deviation.1;
        dev[1][0] += b.deviation.0;
        dev[1][1] += b.deviation.1;
        // the first reading where they part, and the largest difference before it
        let (mut first, mut most) = (None, 0.0f64);
        for (k, (ra, rb)) in a.readings.iter().zip(&b.readings).enumerate() {
            let sk = ra.kappa.iter().map(|x| x.abs()).fold(1e-300, f64::max);
            let sr = ra.r.iter().map(|x| x.abs()).fold(1e-300, f64::max);
            let d = (0..3).map(|i| ((ra.kappa[i] - rb.kappa[i]).abs() / sk).max((ra.r[i] - rb.r[i]).abs() / sr)).fold(0.0, f64::max);
            let dr = ra.rows.iter().zip(&rb.rows).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            let d = d.max(dr);
            if d > same && first.is_none() {
                first = Some((k, d));
            }
            if first.is_none() {
                most = most.max(d);
            }
        }
        if (id as f64) < envf("LIMS_DETAIL", 0.0) {
            for (ra, rb) in a.readings.iter().zip(&b.readings) {
                let dk: Vec<String> = (0..3).map(|i| format!("{:.2e}", rb.kappa[i] - ra.kappa[i])).collect();
                let dr: Vec<String> = (0..3).map(|i| format!("{:.2e}", rb.r[i] - ra.r[i])).collect();
                let drow = ra.rows.iter().zip(&rb.rows).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                let top: Vec<String> = ra.rows.iter().zip(&rb.rows).take(8).map(|(x, y)| format!("{x:.4}/{y:.4}")).collect();
                eprintln!("LIMS   t {:.3}: kappa {:?} (|k| {:.3}) d {:?}; dr {:?}; rows max d {drow:.2e} [{}]", ra.t, ra.kappa.map(|x| (x * 1e3).round() / 1e3), ra.kappa.iter().map(|x| x * x).sum::<f64>().sqrt(), dk, dr, top.join(" "));
            }
        }
        let fate = |o: &crate::trajectory::Outcome| match &o.fate {
            Fate::Held => "held".to_string(),
            f => format!("{f:?}"),
        };
        eprintln!(
            "LIMS traj {id}: jumps {} / {}; fate {} / {}; same to reading {} of {} (largest before {:.1e}{}); work/step {:.3e} / {:.3e}; x_pop {:.3e} / {:.3e}; x_T {:.3e} / {:.3e}",
            a.jumps,
            b.jumps,
            fate(a),
            fate(b),
            first.map_or(a.readings.len(), |f| f.0),
            a.readings.len(),
            most,
            first.map_or(String::new(), |f| format!(", then {:.1e}", f.1)),
            a.work.0 / a.steps.max(1) as f64,
            b.work.0 / b.steps.max(1) as f64,
            a.deviation.0,
            b.deviation.0,
            a.deviation.1,
            b.deviation.1
        );
    }
    let n = ntraj as f64;
    eprintln!("LIMS sums: jumps {} / {} (same count on {same_jumps} of {ntraj}); work {:.4e} / {:.4e}; mean x_pop {:.4e} / {:.4e}; mean x_T {:.4e} / {:.4e}", tot[0], tot[1], wk[0], wk[1], dev[0][0] / n, dev[1][0] / n, dev[0][1] / n, dev[1][1] / n);
}

/// The prototype's lean node (`LEAN_NODE` with its f32 tables, the piece's first node's J and deviation) against the
/// full table node at the same points (states along a trajectory, `scene`'s picks): per point the largest relative
/// difference of the generator, the gradients, the decay and the jump elements (max |Δ| / max |full|, per slot or
/// component), beside the full node's deviation (x_pop, x_T) and the one the lean node books.
#[test]
#[ignore = "limit study S: run by name"]
fn limit_s_node() {
    use motion_core::C64;
    use motion_model::{Making, Probing};
    crate::step::mstep_init();
    crate::step::KERNEL_STEP.store(false, Relaxed);
    let name = std::env::var("LIMA_SCENE").unwrap_or_else(|_| "pgc3d".into());
    let tau = envf("LIMA_TAU", match name.as_str() { "tilt0" => 0.62, "tilt2" => 0.31, _ => 0.4741346189956611 });
    let (model, _, pick) = scene(&name, tau);
    let rel = |a: &[C64], b: &[C64]| -> f64 {
        let s = a.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
        if s == 0.0 {
            return 0.0;
        }
        a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).fold(0.0f64, f64::max) / s
    };
    let mk = Making { lift: false, probes: Probing::NONE };
    let scope = |on: bool| motion_model::limit_a_counters::SCOPE.with(|c| c.set(on));
    for (i, st) in pick.iter().enumerate() {
        scope(false);
        let full = model.node(st.r, st.kappa, st.t, mk).unwrap();
        scope(true);
        let first = model.node(st.r, st.kappa, st.t, mk).unwrap();
        let lean = model.node(st.r, st.kappa, st.t, mk).unwrap();
        scope(false);
        let cmp = |b: &motion_model::Node| -> [f64; 4] {
            let mut d = [0.0f64; 4];
            for k in 0..full.beats().len() {
                d[0] = d[0].max(rel(full.generator(k), b.generator(k)));
                d[2] = d[2].max(rel(full.decay(k), b.decay(k)));
                for a in 0..3 {
                    d[1] = d[1].max(rel(full.gradient(a, k), b.gradient(a, k)));
                }
            }
            for c in 0..full.classes().len() {
                for kk in 0..full.classes()[c].components.len() {
                    d[3] = d[3].max(rel(full.component(c, kk).1, b.component(c, kk).1));
                }
            }
            d
        };
        let (d1, d2) = (cmp(&first), cmp(&lean));
        // part 2: in the tails' unit (each kind's largest value): generator values, its gradients, the jump elements
        let top = |v: &mut f64, a: &[C64]| *v = a.iter().map(|z| z.abs()).fold(*v, f64::max);
        let (mut mg, mut mj) = (0.0f64, 0.0f64);
        for k in 0..full.beats().len() {
            top(&mut mg, full.generator(k));
        }
        for c in 0..full.classes().len() {
            for kk in 0..full.classes()[c].components.len() {
                top(&mut mj, full.component(c, kk).1);
            }
        }
        let unit = |b: &motion_model::Node| -> [f64; 3] {
            let mut d = [0.0f64; 3];
            for k in 0..full.beats().len() {
                d[0] = d[0].max(full.generator(k).iter().zip(b.generator(k)).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / mg.max(1e-300));
                for a in 0..3 {
                    d[1] = d[1].max(full.gradient(a, k).iter().zip(b.gradient(a, k)).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / mg.max(1e-300));
                }
            }
            for c in 0..full.classes().len() {
                for kk in 0..full.classes()[c].components.len() {
                    d[2] = d[2].max(full.component(c, kk).1.iter().zip(b.component(c, kk).1).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / mj.max(1e-300));
                }
            }
            d
        };
        let u2 = unit(&lean);
        // the gradients against the gradients' own largest (the force's relative error), beside x_T
        let mut gtop = 0.0f64;
        let mut gd = 0.0f64;
        for k in 0..full.beats().len() {
            for a in 0..3 {
                top(&mut gtop, full.gradient(a, k));
                gd = gd.max(full.gradient(a, k).iter().zip(lean.gradient(a, k)).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max));
            }
        }
        eprintln!("LIMSN3 point {i}: gradients lean-full over their largest {:.2e}; x_T full {:.2e} lean {:.2e}", gd / gtop.max(1e-300), full.deviation()[1], lean.deviation()[1]);
        // the same point read twice on the lean path: one number (no cache, no order)
        let same = (0..full.beats().len()).all(|k| first.generator(k) == lean.generator(k) && first.decay(k) == lean.decay(k)) && first.deviation() == lean.deviation();
        let dv = full.deviation();
        eprintln!(
            "LIMSN point {i} t {:.2}: first-in-piece gen {:.1e} grad {:.1e} decay {:.1e} jump {:.1e}; lean gen {:.1e} grad {:.1e} decay {:.1e} jump {:.1e}; full deviation [{:.1e}, {:.1e}], lean books [{:.1e}, {:.1e}]",
            st.t, d1[0], d1[1], d1[2], d1[3], d2[0], d2[1], d2[2], d2[3], dv[0], dv[1], lean.deviation()[0], lean.deviation()[1]
        );
        eprintln!(
            "LIMSN2 point {i}: in the kinds' unit lean-full gen {:.2e} grad {:.2e} jump {:.2e}; full books [{:.2e}, {:.2e}] lean books [{:.2e}, {:.2e}]; within (gen<=x_pop sum, grad<=x_T sum, jump<=x_pop sum) {} {} {}; twice the same {same}",
            u2[0], u2[1], u2[2], dv[0], dv[1], lean.deviation()[0], lean.deviation()[1],
            u2[0] <= dv[0] + lean.deviation()[0], u2[1] <= dv[1] + lean.deviation()[1], u2[2] <= dv[0] + lean.deviation()[0]
        );
    }
    let lc = &motion_model::limit_a_counters::LEAN_J_READ;
    eprintln!("LIMSN2 lean laid {} laid again at more terms {} read again in full {}; tables' lean terms (generator, jump) {} {}", motion_model::limit_a_counters::LEAN_LAID.with(|c| c.get()), motion_model::limit_a_counters::LEAN_MORE.with(|c| c.get()), motion_model::limit_a_counters::LEAN_AGAIN.with(|c| c.get()), lc[0].load(Relaxed), lc[1].load(Relaxed));
}

/// LIMIT_S part 2 (LIMIT_N2 §5.6): tilt0's explicit 9-state model (states 0–7 and 25, the existing step), tables
/// bought on a first trajectory as the runs do.
fn explicit9(tau: f64, end: f64) -> (motion_model::Model, usize) {
    use motion_atom::{Atom, Scene, GROUND};
    use motion_model::{Model, Retained, Tweezer};
    use std::sync::Arc;
    let file = std::env::var("LIMS_X_FILE").unwrap_or_else(|_| "PGC1D_TILT_0.json".into());
    let request = crate::limit_f_tests::native(&file);
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let keep: Vec<usize> = std::env::var("LIMS_X_KEEP").unwrap_or_else(|_| "0,1,2,3,4,5,6,7,25".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: keep }, None, end + 1.0, &|_, _| 0.0).unwrap();
    let first = Trajectory { start: Start { trajectory: 1, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 1, lattice: 2.0 * tau, end, spacing: end }.run(&model, tau, &[end], &Reads::default());
    model.buy(&first.walked).unwrap();
    (model, g)
}

/// The explicit runs' sums (`noise::NX_SUMS`) over `ntraj` trajectories (numbers 100.., seed 7, one Brownian lattice
/// for every τ so the two step sizes share their paths).
fn nx_runs(model: &motion_model::Model, g: usize, tau: f64, end: f64, ntraj: u64) -> ([f64; 6], u64) {
    crate::noise::NX_SUMS.with(|c| c.set([0.0; 6]));
    let mut steps = 0;
    for id in 0..ntraj {
        let o = Trajectory { start: Start { trajectory: 100 + id, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 7, lattice: 0.62, end, spacing: end }.run(model, tau, &[end], &Reads::default());
        steps += o.steps;
    }
    (crate::noise::NX_SUMS.with(|c| c.get()), steps)
}

/// LIMIT_N2 §5.6 `explicit_injection_equals_rate`: tilt0 9 states, 4 trajectories to 61 µs, τ = 0.077: on z the
/// second moment the step injects for the fast part (drawn + Δpending) sums to Σ τ·W_zz to 1e-10 (relative), and
/// every step closes (drawn + Δpending = τW) to 1e-12 of what it splits (pending + τW).
#[test]
#[ignore = "limit study S part 2: run by name"]
fn explicit_injection_equals_rate() {
    crate::noise::PENDING_FORCE.store(true, Relaxed);
    crate::noise::NX_RECORD.store(true, Relaxed);
    let (tau, end) = (envf("LIMA_TAU", 0.0775), envf("LIMS_END", 61.0));
    let (model, g) = explicit9(tau, end);
    assert!(model.is_explicit(), "an explicit model");
    let (x, steps) = nx_runs(&model, g, tau, end, envf("LIMF_NTRAJ", 4.0) as u64);
    let rel = (x[1] + x[2] - x[0]).abs() / x[0].abs().max(1e-300);
    eprintln!("LIMSX injection: steps {steps}; sum tauW_zz {:.6e}, sum drawn_zz {:.6e}, sum dpending_zz {:.6e}; (drawn + dpending - tauW)/tauW {rel:.2e}; largest step's {:.2e}; injected all z per us {:.4e}", x[0], x[1], x[2], x[3], x[4] / x[5]);
    assert!(x[0] != 0.0 && rel <= 1e-10 && x[3] <= 1e-12);
}

/// LIMIT_N2 §5.6 `explicit_white_noise_step_independent`: the same model, 16 trajectories to 101 µs at τ = 0.077 and
/// 0.155 (same numbers, seeds and Brownian lattice): the z second moment injected a µs (Σ τ(ΛΛᵀ)_zz / Σ τ) at the two
/// in 0.9–1.1 of each other with the pending kept; printed without it too (LIMIT_N: 0.17–5.7 before).
#[test]
#[ignore = "limit study S part 2: run by name"]
fn explicit_white_noise_step_independent() {
    crate::noise::NX_RECORD.store(true, Relaxed);
    let end = envf("LIMS_END", 101.0);
    let n = envf("LIMF_NTRAJ", 16.0) as u64;
    let taus = [0.0775, 0.155];
    let mut rate = [[0.0f64; 2]; 2];
    for (side, on) in [false, true].into_iter().enumerate() {
        crate::noise::PENDING_FORCE.store(on, Relaxed);
        for (i, &tau) in taus.iter().enumerate() {
            let (model, g) = explicit9(tau, end);
            let t0 = std::time::Instant::now();
            let (x, steps) = nx_runs(&model, g, tau, end, n);
            rate[side][i] = x[4] / x[5];
            eprintln!("LIMSX white: pending {on} tau {tau}: steps {steps} ({:.1} s); injected z per us {:.4e}", t0.elapsed().as_secs_f64(), rate[side][i]);
        }
        eprintln!("LIMSX white: pending {on}: ratio 0.077/0.155 {:.3}", rate[side][0] / rate[side][1]);
    }
    let r = rate[1][0] / rate[1][1];
    assert!((0.9..=1.1).contains(&r), "ratio {r}");
}

/// LIMIT_N2 §5.6 `pending_replay_bitwise`: an explicit trajectory with the pending kept, its states at step ends
/// replayed from checkpoints four steps apart (`state_at`) against the same trajectory's checkpoints at every step:
/// bit-equal, the pending too; at least one jump inside a replayed stretch with the pending nonzero across it.
#[test]
#[ignore = "limit study S part 2: run by name"]
fn pending_replay_bitwise() {
    crate::noise::PENDING_FORCE.store(true, Relaxed);
    let (tau, end) = (0.155, envf("LIMS_END", 31.0));
    let (model, g) = explicit9(tau, end);
    let start = Start { trajectory: 5, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] };
    let every = Trajectory { start: start.clone(), seed: 7, lattice: 4.0 * tau, end, spacing: tau }.run(&model, tau, &[end], &Reads::default());
    let sparse_t = Trajectory { start, seed: 7, lattice: 4.0 * tau, end, spacing: 4.0 * tau };
    let sparse = sparse_t.run(&model, tau, &[end], &Reads::default());
    let (mut compared, mut across, mut nonzero) = (0, 0, 0);
    for w in every.checkpoints.windows(2) {
        let (a, b) = (w[0].state_of(), w[1].state_of());
        let (got, _) = sparse_t.state_at(&model, &sparse, b.t).unwrap();
        assert!(got.r == b.r && got.kappa == b.kappa && got.psi == b.psi && got.pending == b.pending && got.jumps == b.jumps, "at t {}", b.t);
        compared += 1;
        if b.jumps > a.jumps {
            across += 1;
            nonzero += (a.pending != [[0.0; 3]; 3] && b.pending != [[0.0; 3]; 3]) as usize;
        }
    }
    eprintln!("LIMSX replay: {compared} step ends bit-equal; {across} with a jump in the step, {nonzero} of them with the pending nonzero on both sides");
    assert!(compared > 0 && nonzero > 0);
}

/// LIMIT_N2 §5.6 `all_ground_unchanged`: G (8 states) on tilt0, 4 trajectories, the pending switch off and on: the
/// outcomes equal (no fast part, so the pending's code is never entered).
#[test]
#[ignore = "limit study S part 2: run by name"]
fn all_ground_unchanged() {
    let tau = 0.31;
    let (model, g, _) = crate::limit_f_tests::scene("tilt0", tau);
    let end = 62.0;
    let run = || -> Vec<crate::trajectory::Outcome> { (0..4).map(|id| Trajectory { start: Start { trajectory: 200 + id, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] }, seed: 7, lattice: 2.0 * tau, end, spacing: 4.0 * tau }.run(&model, tau, &[end], &Reads::default())).collect() };
    crate::noise::PENDING_FORCE.store(false, Relaxed);
    let off = run();
    crate::noise::PENDING_FORCE.store(true, Relaxed);
    let on = run();
    crate::noise::PENDING_FORCE.store(false, Relaxed);
    eprintln!("LIMSX ground: {} trajectories, jumps {:?}; equal {}", off.len(), off.iter().map(|o| o.jumps).collect::<Vec<_>>(), off == on);
    assert!(!model.is_explicit() && off == on);
}

/// LIMIT_S part 5: RK4 on a kernel input's own generator (`OwnedIn`, block centres out as the kernel's frame), the
/// state and ln N = ln(‖x‖²/‖x(0)‖²) at each of `times` (ascending, in [0, τ]), at most `per_tau` steps a τ.
pub(crate) fn rk4_at(inp: &crate::limit_f16::StepIn, centre: &[f64], times: &[f64], per_tau: f64) -> Vec<(f64, Vec<motion_core::C64>)> {
    use motion_core::C64;
    let n = inp.n;
    let apply = |t: f64, x: &[C64], out: &mut [C64]| {
        for p in 0..n {
            let mut acc = C64::ZERO;
            for q in 0..n {
                acc = acc.mul_add(inp.g0[p * n + q], x[q]);
            }
            acc -= x[p].scale(centre[p]);
            for (m, nu, pk) in &inp.gk {
                let ph = *pk * C64::cis(-nu * t);
                let mut a2 = C64::ZERO;
                for q in 0..n {
                    let mut e = C64::ZERO;
                    for (pw, part) in m.iter().enumerate() {
                        if let Some(g) = part {
                            e += g[p * n + q].scale(t.powi(pw as i32));
                        }
                    }
                    a2 = a2.mul_add(e, x[q]);
                }
                acc += ph * a2;
            }
            out[p] = C64::new(acc.im, -acc.re);
        }
    };
    let norm0: f64 = inp.x0.iter().map(|c| c.norm_sqr()).sum();
    let mut x = inp.x0.to_vec();
    let (mut k1, mut k2, mut k3, mut k4, mut yv) = (vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n]);
    let mut t = 0.0f64;
    let mut out = Vec::new();
    for &target in times {
        let span = target - t;
        if span > 0.0 {
            let steps = ((span / inp.tau * per_tau).ceil() as usize).max(1);
            let dt = span / steps as f64;
            for _ in 0..steps {
                apply(t, &x, &mut k1);
                for p in 0..n {
                    yv[p] = x[p] + k1[p].scale(0.5 * dt);
                }
                apply(t + 0.5 * dt, &yv, &mut k2);
                for p in 0..n {
                    yv[p] = x[p] + k2[p].scale(0.5 * dt);
                }
                apply(t + 0.5 * dt, &yv, &mut k3);
                for p in 0..n {
                    yv[p] = x[p] + k3[p].scale(dt);
                }
                apply(t + dt, &yv, &mut k4);
                for p in 0..n {
                    x[p] = x[p] + (k1[p] + k2[p].scale(2.0) + k3[p].scale(2.0) + k4[p]).scale(dt / 6.0);
                }
                t += dt;
            }
        }
        t = target;
        let nr: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        out.push(((nr / norm0).ln(), x.clone()));
    }
    out
}

/// LIMIT_S part 5: the jump pieces the step wrote (`LIMS_JDUMP`; `LIMS_REPLAY=<dir>`) replayed: the kernel run as the step
/// runs it (the whole piece, the jump search, the run to s*), each against RK4 (`LIMS_NREF` steps a τ, default 40000;
/// `LIMS_NREF2` a second RK4 for its own convergence): ln N on the whole run's nodes, the search's partial gap at s*, the
/// run to s* and its nodes, and the states at s*.
#[test]
#[ignore = "limit study S: run by name"]
fn limit_s_replay() {
    use crate::limit_f16::{Kernel as K16, StepIn as In16};
    use motion_core::C64;
    let dir = std::env::var("LIMS_REPLAY").expect("LIMS_REPLAY=<dir>");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "txt")).collect();
    files.sort();
    let most = envf("LIMS_REPLAY_N", 1e9) as usize;
    let nref = envf("LIMS_NREF", 40000.0);
    let nref2 = envf("LIMS_NREF2", 0.0);
    let fresh = || {
        let mut k = K16::default();
        k.taylor = 3;
        k.magnus2 = true;
        k
    };
    let rel = |a: &[C64], b: &[C64]| -> f64 {
        let d: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sqr()).sum();
        let s: f64 = b.iter().map(|y| y.norm_sqr()).sum();
        (d / s).sqrt()
    };
    for path in files.iter().take(most) {
        let own = crate::step::OwnedIn::read(path.to_str().unwrap());
        let m = own.meta.clone();
        crate::limit_f16::WALK_CTL.store(m[9] > 0.0, Relaxed);
        crate::limit_f16::AMP_BOUND.store(m[10] > 0.0, Relaxed);
        crate::limit_f16::KEEP_ALL.store(m[11] > 0.0, Relaxed);
        crate::limit_f16::M2X.store(envf("LIMS_M2X", 0.0) > 0.0, Relaxed);
        let inp = own.input();
        let len = inp.tau;
        let mut whole = fresh();
        whole.run(&inp);
        let target = m[2];
        let sj = whole.jump_time(&inp, target, 1e-12 * len).unwrap_or(f64::NAN);
        let inp2 = In16 { tau: sj, gk: inp.gk.clone(), sums: inp.sums.clone(), grads: inp.grads.clone(), ..inp };
        let mut part = fresh();
        part.run(&inp2);
        let ia = whole.node_s.partition_point(|&t| t <= sj).max(1) - 1;
        let mut xs = Vec::new();
        let search = whole.x_at(&inp, sj, &mut xs);
        // RK4 at the whole run's nodes, s* and the run to s*'s nodes
        let mut times: Vec<f64> = whole.node_s.iter().chain(part.node_s.iter()).copied().chain([sj]).filter(|&t| t > 0.0).collect();
        times.sort_by(|a, b| a.total_cmp(b));
        times.dedup();
        let at = |t: f64| -> usize { times.iter().position(|&q| q == t).unwrap() };
        let r = rk4_at(&inp, &whole.centre, &times, nref);
        let (ln_ref, x_ref) = (r[at(sj)].0, r[at(sj)].1.clone());
        let conv = if nref2 > 0.0 {
            let r2 = rk4_at(&inp, &whole.centre, &times, nref2);
            r.iter().zip(&r2).map(|(a, b)| (a.0 - b.0).abs()).fold(0.0, f64::max)
        } else {
            f64::NAN
        };
        if envf("LIMS_RV_NODES", 0.0) > 0.0 {
            for (&s, &l) in whole.node_s.iter().zip(&whole.node_ln) {
                if s > 0.0 {
                    eprintln!("LIMS5N {s:.6e} {l:.9e} {:.9e}", r[at(s)].0);
                }
            }
        }
        let node_d: Vec<f64> = whole.node_s.iter().zip(&whole.node_ln).map(|(&s, &l)| if s > 0.0 { (l - r[at(s)].0).abs() } else { 0.0 }).collect();
        let part_d = part.node_s.iter().zip(&part.node_ln).map(|(&s, &l)| if s > 0.0 { (l - r[at(s)].0).abs() } else { 0.0 }).fold(0.0, f64::max);
        let to_ia = node_d[..=ia].iter().copied().fold(0.0, f64::max);
        eprintln!(
            "LIMS5 replay {}: piece from {:.4}tau len {:.4e} s* {:.4e} (step's {:.4e}); points whole {} part {} (step's {} {}); gap {ia} [{:.4e}, {:.4e}] of {} nodes; whole law {:.6e} (step's {:.6e}) RK4 {:.6e}",
            path.file_name().unwrap().to_string_lossy(),
            m[0] / m[1],
            len,
            sj,
            m[3],
            whole.points,
            part.points,
            m[7],
            m[8],
            whole.node_s[ia],
            whole.node_s.get(ia + 1).copied().unwrap_or(f64::NAN),
            whole.node_s.len(),
            whole.law,
            m[6],
            r[r.len() - 1].0
        );
        eprintln!(
            "LIMS5   ln N at s*: RK4 {ln_ref:.6e}; search {search:.6e} (d {:.2e}); run to s* {:.6e} (d {:.2e}); whole's nodes |d| to the gap {to_ia:.2e}, at its right end {:.2e}, largest {:.2e}; run to s*'s nodes largest {part_d:.2e}; RK4 own (NREF2) {conv:.1e}",
            search - ln_ref,
            part.law,
            part.law - ln_ref,
            node_d.get(ia + 1).copied().unwrap_or(f64::NAN),
            node_d.iter().copied().fold(0.0, f64::max)
        );
        eprintln!(
            "LIMS5   state at s*: |x_search - RK4|/|x| {:.2e}; |x_part - RK4|/|x| {:.2e}; booked: whole walk {:.2e} part walk {:.2e} gap {:.2e} (step's {:.2e} {:.2e} {:.2e}); |Omega_1| max a gap whole {:.2e} part {:.2e}",
            rel(&xs, &x_ref),
            rel(&part.x_end, &x_ref),
            whole.walk_err,
            part.walk_err,
            whole.gap_err_at(sj),
            m[12],
            m[13],
            m[14],
            whole.walk_rmax,
            part.walk_rmax
        );
        if m.len() > 16 {
            // the step's resolved run to s* (2x points up to 60, every pair) against RK4, and the run to s* again at 60
            let mut kf = fresh();
            kf.force_points = 60;
            kf.run(&inp2);
            let tf: Vec<f64> = kf.node_s.iter().copied().filter(|&t| t > 0.0).collect();
            let rf = rk4_at(&inp2, &kf.centre, &tf, nref);
            let worst = kf.node_ln[1..].iter().zip(&rf).map(|(l, r)| (l - r.0).abs()).fold(0.0, f64::max);
            eprintln!("LIMS5   resolved (step's) {:.6e} d {:.2e}; run to s* at 60 points {:.6e} d {:.2e} (its nodes largest {worst:.2e})", m[16], m[16] - ln_ref, kf.law, kf.law - rf[rf.len() - 1].0);
        }
        // LIMIT_S part 5: the whole run again with more points (`LIMS_RV_POINTS`, e.g. "2,3": times its own; at most
        // 60) and without Omega_2 (`LIMS_RV_M2=1`): ln N at the end and the largest |d ln N| on its own nodes against RK4
        let variants: Vec<f64> = std::env::var("LIMS_RV_POINTS").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or_default();
        let mut cases: Vec<(usize, bool)> = variants.iter().map(|&f| (((whole.points as f64 * f).round() as usize).min(60), true)).collect();
        if envf("LIMS_RV_M2", 0.0) > 0.0 {
            cases.push((0, false));
        }
        for (fp, m2) in cases {
            let mut kv = fresh();
            kv.force_points = fp;
            kv.magnus2 = m2;
            kv.run(&inp);
            let tv: Vec<f64> = kv.node_s.iter().copied().filter(|&t| t > 0.0).collect();
            let rv = rk4_at(&inp, &kv.centre, &tv, nref);
            let worst = kv.node_ln[1..].iter().zip(&rv).map(|(l, r)| (l - r.0).abs()).fold(0.0, f64::max);
            let xe = rel(&kv.x_end, &rv[rv.len() - 1].1);
            eprintln!("LIMS5   variant points {} magnus2 {m2}: law - RK4 {:.2e}, largest node |d ln N| {worst:.2e}, |x_end - RK4|/|x| {xe:.2e}, booked walk {:.2e}", kv.points, kv.law - rv[rv.len() - 1].0, kv.walk_err);
        }
    }
}

/// LIMIT_S part 5: RK4 over a whole kernel input with the kick's sums by Simpson on the same grid (as `limit_f9`):
/// (kick, x(τ), ln N(τ)).
pub(crate) fn rk4_kick(inp: &crate::limit_f16::StepIn, centre: &[f64], per_tau: f64) -> ([f64; 3], Vec<motion_core::C64>, f64, Vec<motion_core::C64>) {
    use motion_core::C64;
    let n = inp.n;
    let nref = ((per_tau as usize) / 2 * 2).max(2);
    let dt = inp.tau / nref as f64;
    let lagw = |t: f64, j: Option<usize>| match j {
        None => 1.0,
        Some(j) => {
            let s = inp.lag.0 + t / inp.lag.1;
            [2.0 * s * s - s, 1.0 - 4.0 * s * s, 2.0 * s * s + s][j]
        }
    };
    let nq = inp.sums.len();
    let mut sref = vec![C64::ZERO; nq * n * n];
    let norm0: f64 = inp.x0.iter().map(|c| c.norm_sqr()).sum();
    let mut x = inp.x0.to_vec();
    for i in 0..=nref {
        let t = i as f64 * dt;
        let wt = if i == 0 || i == nref { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 } * dt / 3.0;
        let nr: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        for (q, &(nk, pk, j)) in inp.sums.iter().enumerate() {
            let c = (pk * C64::cis(-nk * t)).scale(wt / nr * lagw(t, j));
            for a in 0..n {
                for b in 0..n {
                    sref[q * n * n + a * n + b] += c * x[a] * x[b].conj();
                }
            }
        }
        if i == nref {
            break;
        }
        let r = rk4_at_from(inp, centre, &x, t, t + dt);
        x = r;
    }
    let mut kick = [0.0f64; 3];
    for (i, k) in kick.iter_mut().enumerate() {
        let mut f = 0.0;
        for q in 0..nq {
            let gm = inp.grads[q][i];
            for p in 0..n {
                for r in 0..n {
                    f += (gm[p * n + r] * sref[q * n * n + r * n + p]).re;
                }
            }
        }
        *k = -f;
    }
    let ln = (x.iter().map(|c| c.norm_sqr()).sum::<f64>() / norm0).ln();
    (kick, x, ln, sref)
}

/// One RK4 step of the kernel input's generator (block centres out) from t0 to t1.
fn rk4_at_from(inp: &crate::limit_f16::StepIn, centre: &[f64], x: &[motion_core::C64], t0: f64, t1: f64) -> Vec<motion_core::C64> {
    use motion_core::C64;
    let n = inp.n;
    let apply = |t: f64, x: &[C64], out: &mut [C64]| {
        for p in 0..n {
            let mut acc = C64::ZERO;
            for q in 0..n {
                acc = acc.mul_add(inp.g0[p * n + q], x[q]);
            }
            acc -= x[p].scale(centre[p]);
            for (m, nu, pk) in &inp.gk {
                let ph = *pk * C64::cis(-nu * t);
                let mut a2 = C64::ZERO;
                for q in 0..n {
                    let mut e = C64::ZERO;
                    for (pw, part) in m.iter().enumerate() {
                        if let Some(g) = part {
                            e += g[p * n + q].scale(t.powi(pw as i32));
                        }
                    }
                    a2 = a2.mul_add(e, x[q]);
                }
                acc += ph * a2;
            }
            out[p] = C64::new(acc.im, -acc.re);
        }
    };
    let dt = t1 - t0;
    let (mut k1, mut k2, mut k3, mut k4, mut yv) = (vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n]);
    apply(t0, x, &mut k1);
    for p in 0..n {
        yv[p] = x[p] + k1[p].scale(0.5 * dt);
    }
    apply(t0 + 0.5 * dt, &yv, &mut k2);
    for p in 0..n {
        yv[p] = x[p] + k2[p].scale(0.5 * dt);
    }
    apply(t0 + 0.5 * dt, &yv, &mut k3);
    for p in 0..n {
        yv[p] = x[p] + k3[p].scale(dt);
    }
    apply(t1, &yv, &mut k4);
    (0..n).map(|p| x[p] + (k1[p] + k2[p].scale(2.0) + k3[p].scale(2.0) + k4[p]).scale(dt / 6.0)).collect()
}

/// LIMIT_S part 5: the step's pieces sampled (`LIMS_JDUMP_EVERY`; files s*.txt, meta[17] = 0 a whole piece, 1 a run to
/// s*) checked against RK4 as LIMIT_S §22.2 checks: truth = max(|x − x_RK4|/|x|, |Δ ln N|/2) at the run's end, booked =
/// max(booked, tol) + walk_err (relative, what the step books a unit time), and the kick's relative error; one line a
/// piece (`LIMS5C`).
#[test]
#[ignore = "limit study S: run by name"]
fn limit_s_check() {
    use crate::limit_f16::Kernel as K16;
    let dir = std::env::var("LIMS_REPLAY").expect("LIMS_REPLAY=<dir>");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.file_name().is_some_and(|x| x.to_string_lossy().starts_with('s'))).collect();
    files.sort();
    let most = envf("LIMS_REPLAY_N", 1e9) as usize;
    let nref = envf("LIMS_NREF", 40000.0);
    crate::limit_f16::M2X.store(envf("LIMS_M2X", 0.0) > 0.0, Relaxed);
    crate::limit_f16::X2THR.store(envf("LIMS_X2THR", 0.0) > 0.0, Relaxed);
    crate::limit_f16::FEST.store(envf("LIMS_FEST", 0.0) > 0.0, Relaxed);
    crate::limit_f16::FEST_BOOK_ONLY.store(envf("LIMS_FEST", 0.0) == 2.0, Relaxed);
    crate::limit_s_fdress::FDRESS.store(envf("LIMS_FDRESS", 0.0) > 0.0, Relaxed);
    crate::limit_s_fd8::FD8.store(envf("LIMS_FD8", 0.0) as u8, Relaxed);
    crate::limit_f16::FTZ.store(envf("LIMS_FTZ", 0.0) > 0.0, Relaxed);
    crate::limit_f16::W8.store(envf("LIMS_W8", 0.0) > 0.0, Relaxed);
    for path in files.iter().take(most) {
        let own = crate::step::OwnedIn::read(path.to_str().unwrap());
        let m = own.meta.clone();
        crate::limit_f16::WALK_CTL.store(m[9] > 0.0, Relaxed);
        crate::limit_f16::AMP_BOUND.store(m[10] > 0.0, Relaxed);
        crate::limit_f16::KEEP_ALL.store(m[11] > 0.0, Relaxed);
        let mut inp = own.input();
        // knobs: the cap (LIMS_CK_CAP; a large value = no Filon pair), the points (LIMS_CK_POINTS), the dressing
        // (LIMF_DRESS9 bits, as limit_f9)
        if let Some(c) = std::env::var("LIMS_CK_CAP").ok().and_then(|v| v.parse::<f64>().ok()) {
            inp.cap = Some(c);
        }
        let d9 = envf("LIMF_DRESS9", 0.0) as u64;
        crate::limit_f16::DRESS9.store(d9 & 1 != 0, Relaxed);
        crate::limit_f16::DRESS9_NEG.store(d9 & 2 != 0, Relaxed);
        crate::limit_f16::DRESS9_EXACT.store(d9 & 4 != 0, Relaxed);
        crate::limit_f16::DRESS9_ALL.store(d9 & 8 != 0, Relaxed); crate::limit_f16::DRESS9_EVERY.store(d9 & 16 != 0, Relaxed);
        let mut k = K16::default();
        k.taylor = 3;
        k.magnus2 = true;
        k.force_points = envf("LIMS_CK_POINTS", 0.0) as usize;
        k.run(&inp);
        let per = nref * inp.tau / m[1];
        let (kick, x_ref, ln_ref, sref) = rk4_kick(&inp, &k.centre, per.max(2000.0));
        let d: f64 = k.x_end.iter().zip(&x_ref).map(|(a, b)| (*a - *b).norm_sqr()).sum();
        let sx: f64 = x_ref.iter().map(|b| b.norm_sqr()).sum();
        let truth = (d / sx).sqrt().max((k.law - ln_ref).abs() / 2.0);
        let booked = k.booked.max(inp.tol) + k.walk_err;
        if envf("LIMS_CK_LOWER", 0.0) > 0.0 {
            // LIMIT_S part 6: the walk's next-term estimate beside the embedded pair
            eprintln!("LIMS6L {} walk_err {:.3e} walk_lower {:.3e} booked {:.3e} filon_est {:.3e} retry {} kmicro {:.1} points {}", path.file_name().unwrap().to_string_lossy(), k.walk_err, k.walk_lower, k.booked.max(inp.tol), k.filon_est, k.filon_retry, k.filon_kmicro, k.points);
        }
        let kn = kick.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        let kerr = (0..3).map(|i| (k.kick[i] - kick[i]).powi(2)).sum::<f64>().sqrt() / kn;
        let kap = inp.grads.len();
        if crate::limit_s_fdress::FDRESS.load(Relaxed) {
            // LIMIT_S part 7: the dressed quadrature's booked parts against the kick's true error
            eprintln!("LIMS7F {} kind {} len/tau {:.4} points {}: kick rel {kerr:.3e} booked {:.3e} (pair {:.2e} dd {:.2e} norm {:.2e}) ratio {:.3e}", path.file_name().unwrap().to_string_lossy(), m.get(17).copied().unwrap_or(0.0), inp.tau / m[1], k.points, k.booked.max(inp.tol), k.fd.b_pair, k.fd.b_dd, k.fd.b_norm, kerr / k.booked.max(inp.tol));
        }
        eprintln!(
            "LIMS5C {} kind {} from {:.4} len/tau {:.4} points {} |Omega_1| {:.2e}: truth {truth:.3e} booked {booked:.3e} ratio {:.3e}; dlnN {:.2e}; kick rel {kerr:.3e} (|k| {kn:.3e}, sums {kap}); Filon {} kept {}",
            path.file_name().unwrap().to_string_lossy(),
            m.get(17).copied().unwrap_or(0.0),
            m[0] / m[1],
            inp.tau / m[1],
            k.points,
            k.walk_rmax,
            truth / booked,
            k.law - ln_ref,
            k.filon.len(),
            k.kept.len()
        );
        if envf("LIMS_CK_PAIRS", 0.0) > 0.0 {
            // per pair (eigen basis) its share of the kick error: −Re Σ_q (V†∂_iG_q V)_ba (Ŝ^kern_ab − W S^ref W†_ab)
            let (n, nn, nq) = (inp.n, inp.n * inp.n, inp.sums.len());
            let mut rows: Vec<(usize, usize, f64, bool, f64, f64)> = Vec::new();
            for &(a, b) in &k.pairs {
                let (a, b) = (a as usize, b as usize);
                let mut df = [0.0f64; 3];
                let mut sd = 0.0f64;
                for q in 0..nq {
                    let mut sr = motion_core::C64::ZERO;
                    for p in 0..n {
                        for r in 0..n {
                            sr += k.w[a * n + p] * sref[q * nn + p * n + r] * k.w[b * n + r].conj();
                        }
                    }
                    let sk = k.sums[q * nn + a * n + b];
                    sd = sd.max((sk - sr).abs() / sr.abs().max(1e-300));
                    for (i, d) in df.iter_mut().enumerate() {
                        let gm = inp.grads[q][i];
                        let mut gba = motion_core::C64::ZERO;
                        for p in 0..n {
                            for r in 0..n {
                                gba += k.v[p * n + b].conj() * gm[p * n + r] * k.v[r * n + a];
                            }
                        }
                        *d -= (gba * (sk - sr)).re;
                    }
                }
                let filon = k.filon.iter().any(|&(x, y)| x as usize == a && y as usize == b);
                let dk = df.iter().map(|v| v * v).sum::<f64>().sqrt() / kn;
                rows.push((a, b, dk, filon, (k.lam[a] - k.lam[b]).re, sd));
            }
            rows.sort_by(|x, y| y.2.total_cmp(&x.2));
            let im: Vec<String> = k.lam.iter().map(|l| format!("{:.1}", l.im)).collect();
            eprintln!("LIMS5P {} worst pairs (a, b, dkick/|k|, Filon, Re(la-lb), |dS|/|S|): {}; Im lambda [{}]", path.file_name().unwrap().to_string_lossy(), rows.iter().take(4).map(|r| format!("({}, {}, {:.1e}, {}, {:.1}, {:.1e})", r.0, r.1, r.2, if r.3 { "F" } else { "-" }, r.4, r.5)).collect::<Vec<_>>().join(" "), im.join(" "));
        }
    }
}

/// LIMIT_S part 6: the G step's pieces sampled (`LIMS_JSAMPLE`, files g*.txt written by `step::gsample`) against RK4 on
/// the same generator over the same piece [0, end]: what the step took (x(end), ln N(end), the kick over [0, end], as
/// written in the file's meta) against RK4's (`LIMS_NREF` steps a τ, default 40000; `LIMS_NREF2=1` RK4 at twice that
/// as its own convergence). One line a piece (`LIMS6G`): start (0 the step's, else after a jump), branch (0 closed, 1
/// kernel, 2 remainder), jumped, truth = max(|x − x_RK4|/|x_RK4|, |Δ ln N|/2), booked (a unit time, as the step
/// books), the kick's relative error.
#[test]
#[ignore = "limit study S: run by name"]
fn limit_s_gcheck() {
    let dir = std::env::var("LIMS_REPLAY").expect("LIMS_REPLAY=<dir>");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.file_name().is_some_and(|x| x.to_string_lossy().starts_with('g'))).collect();
    files.sort();
    let most = envf("LIMS_REPLAY_N", 1e9) as usize;
    let nref = envf("LIMS_NREF", 40000.0);
    let twice = envf("LIMS_NREF2", 0.0) > 0.0;
    for path in files.iter().take(most) {
        let own = crate::step::OwnedIn::read(path.to_str().unwrap());
        let m = own.meta.clone();
        let n = own.n;
        let mut inp = own.input();
        let end = m[2];
        inp.tau = end;
        // the kernel's centres out (RK4 in the kernel's frame: x̃ = x·e^{ics}), as limit_s_check
        let centre: Vec<f64> = (0..n).map(|p| m[12 + 2 * n + p]).collect();
        let per = (nref * end / m[1]).max(2000.0);
        let (kick, x_ref, ln_ref, _) = rk4_kick(&inp, &centre, per);
        let xs: Vec<motion_core::C64> = (0..n).map(|p| motion_core::C64::new(m[12 + 2 * p], m[13 + 2 * p]) * motion_core::C64::cis(centre[p] * end)).collect();
        let d: f64 = xs.iter().zip(&x_ref).map(|(a, b)| (*a - *b).norm_sqr()).sum();
        let sx: f64 = x_ref.iter().map(|b| b.norm_sqr()).sum();
        let tx = (d / sx).sqrt();
        let dl = m[4] - ln_ref;
        let truth = tx.max(dl.abs() / 2.0);
        let kn = kick.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        let kerr = (0..3).map(|i| (m[5 + i] - kick[i]).powi(2)).sum::<f64>().sqrt() / kn;
        let mut selfd = f64::NAN;
        if twice {
            let (k2, x2, _, _) = rk4_kick(&inp, &centre, 2.0 * per);
            let dx: f64 = x2.iter().zip(&x_ref).map(|(a, b)| (*a - *b).norm_sqr()).sum::<f64>().sqrt() / sx.sqrt();
            let dk = (0..3).map(|i| (k2[i] - kick[i]).powi(2)).sum::<f64>().sqrt() / kn;
            selfd = dx.max(dk);
        }
        let booked = m[3];
        if envf("LIMS_RERUN", 0.0) > 0.0 {
            // the explicit kernel on the same piece (GX's kernel; for the G branches the kernel GX would put there), its
            // walk's two estimates: the embedded pair (walk_err, booked) and the next term (walk_lower)
            crate::limit_f16::WALK_CTL.store(true, Relaxed);
            crate::limit_f16::AMP_BOUND.store(true, Relaxed);
            crate::limit_f16::M2X.store(envf("LIMS_M2X", 1.0) > 0.0, Relaxed);
            crate::limit_f16::X2THR.store(envf("LIMS_X2THR", 0.0) > 0.0, Relaxed);
            let d9 = envf("LIMF_DRESS9", 0.0) as u64;
            crate::limit_f16::DRESS9.store(d9 & 1 != 0, Relaxed);
            crate::limit_f16::DRESS9_EVERY.store(d9 & 16 != 0, Relaxed);
            let mut k = crate::limit_f16::Kernel::default();
            k.taylor = 3;
            k.magnus2 = true;
            k.run(&inp);
            let d: f64 = (0..n).map(|p| (k.x_end[p] * motion_core::C64::cis((centre[p] - k.centre[p]) * end) - x_ref[p]).norm_sqr()).sum();
            let t2 = (d / sx).sqrt().max((k.law - ln_ref).abs() / 2.0);
            let ke = (0..3).map(|i| (k.kick[i] - kick[i]).powi(2)).sum::<f64>().sqrt() / kn;
            eprintln!(
                "LIMS6R {} truth {t2:.3e} kick {ke:.3e} | booked {:.3e} walk_err {:.3e} walk_lower {:.3e} | truth/walk_err {:.3e} truth/walk_lower {:.3e} | points {} filon {} gaps {} terms {} rmax {:.2e}",
                path.file_name().unwrap().to_string_lossy(),
                k.booked.max(inp.tol),
                k.walk_err,
                k.walk_lower,
                t2 / k.walk_err.max(1e-300),
                t2 / k.walk_lower.max(1e-300),
                k.points,
                k.filon.len(),
                k.walk_gaps,
                k.walk_terms,
                k.walk_rmax
            );
        }
        eprintln!(
            "LIMS6G {} from {:.4} len/tau {:.4} branch {} jumped {} points {} filon {} slots {}: truth {truth:.3e} booked {booked:.3e} ratio {:.3e}; dx {tx:.2e} dlnN {dl:.2e}; kick rel {kerr:.3e} ratio {:.3e} (|k| {kn:.3e}); ref self {selfd:.1e}",
            path.file_name().unwrap().to_string_lossy(),
            m[0] / m[1],
            end / m[1],
            m[8],
            m[9],
            m[10],
            m[11],
            inp.gk.len(),
            truth / booked.max(1e-300),
            kerr / booked.max(1e-300),
        );
    }
}
