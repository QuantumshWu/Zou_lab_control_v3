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
    let (mut model, g, _) = scene(&name, tau);
    let steps = envf("LIMA_STEPS", 200.0) as usize;
    let end = steps as f64 * tau;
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
    for mode in 0..2 {
        crate::step::KERNEL_STEP.store(mode == 1, Relaxed);
        let t0 = std::time::Instant::now();
        let mut made = 0u64;
        let o: Vec<_> = (0..ntraj)
            .map(|id| {
                let out = Trajectory { start: start(id), seed: 7, lattice: 2.0 * tau, end, spacing: end }.run(&model, tau, &stops, &Reads::default());
                made += out.steps;
                out
            })
            .collect();
        us[mode] = t0.elapsed().as_secs_f64() / made.max(1) as f64 * 1e6;
        outs.push(o);
    }
    crate::step::KERNEL_STEP.store(false, Relaxed);
    let q = crate::limit_f::KSTAT.with(|c| c.get());
    let c = q[0].max(1) as f64;
    eprintln!("LIMS kernel calls {} per step {:.2}: nodes {:.1} rule points {:.1} pairs {:.1} kept {:.1} Filon {:.1}; calls' own time {:.1} us each (walk), {:.1} (reused)", q[0], q[0] as f64 / (steps as f64 * ntraj as f64), q[1] as f64 / c, q[2] as f64 / c, q[3] as f64 / c, q[4] as f64 / c, q[5] as f64 / c, q[26] as f64 / 1e3 / c, q[27] as f64 / 1e3 / q[8].max(1) as f64);
    eprintln!("LIMS scene {name} tau {tau} trajectories {ntraj} steps {steps} readings every {every}; us/step existing {:.2} prototype {:.2}; fallbacks {}", us[0], us[1], crate::step::FALLBACKS.with(|c| c.get()));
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
        let dv = full.deviation();
        eprintln!(
            "LIMSN point {i} t {:.2}: first-in-piece gen {:.1e} grad {:.1e} decay {:.1e} jump {:.1e}; lean gen {:.1e} grad {:.1e} decay {:.1e} jump {:.1e}; full deviation [{:.1e}, {:.1e}], lean books [{:.1e}, {:.1e}]",
            st.t, d1[0], d1[1], d1[2], d1[3], d2[0], d2[1], d2[2], d2[3], dv[0], dv[1], lean.deviation()[0], lean.deviation()[1]
        );
    }
}
