//! LIMIT STUDY F: the kernel's tests (research only, never committed).
use crate::limit_f::*;
use crate::step::{Context, State, Step};
use crate::trajectory::{Reads, Trajectory};
use motion_atom::{Atom, Scene, GROUND};
use motion_core::C64;
use motion_model::{Model, Retained, Tweezer};
use motion_stats::Start;
use std::sync::Arc;

pub(crate) fn native(file: &str) -> motion_atom::Request {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../motion/refs/requests").join(file);
    let mut line: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    line["options"]["device"] = serde_json::json!("cpu");
    if let Some(forms) = line["model"]["motion"]["outsideForms"].as_array_mut() {
        for form in forms {
            form.as_object_mut().unwrap().entry("transitions").or_insert(serde_json::json!([]));
        }
    }
    motion_atom::Request::from_native(&line).unwrap()
}
pub(crate) fn envf(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().map_or(d, |v| v.parse().unwrap())
}

#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_cexp() {
    let n = 4096;
    let re: Vec<f64> = (0..n).map(|i| -1.5 + 3.0 * i as f64 / n as f64).collect();
    let im: Vec<f64> = (0..n).map(|i| -1200.0 + 2400.0 * ((i * 7919) % n) as f64 / n as f64).collect();
    let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
    cexp_batch(&re, &im, &mut a, &mut b);
    let mut worst = 0.0f64;
    for i in 0..n {
        let e = C64::new(re[i], im[i]).exp();
        worst = worst.max(((C64::new(a[i], b[i]) - e).abs()) / e.abs());
    }
    let mut best = f64::INFINITY;
    for _ in 0..50 {
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            cexp_batch(&re, &im, &mut a, &mut b);
        }
        std::hint::black_box(&a);
        best = best.min(t0.elapsed().as_secs_f64() / (20.0 * n as f64) * 1e9);
    }
    let mut lib = f64::INFINITY;
    for _ in 0..50 {
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            for i in 0..n {
                let e = C64::new(re[i], im[i]).exp();
                a[i] = e.re;
                b[i] = e.im;
            }
        }
        std::hint::black_box(&a);
        lib = lib.min(t0.elapsed().as_secs_f64() / (20.0 * n as f64) * 1e9);
    }
    eprintln!("LIMF cexp batch {best:.2} ns each (libm C64::exp {lib:.2} ns), largest relative error {worst:.2e} over |Im| <= 1200");
    let (mut a2, mut b2) = (vec![0.0; n], vec![0.0; n]);
    crate::limit_f::cexp_batch2(&re, &im, &mut a2, &mut b2);
    let same = a.iter().zip(&a2).chain(b.iter().zip(&b2)).filter(|(x, y)| x != y).count();
    let mut best2 = f64::INFINITY;
    for _ in 0..50 {
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            crate::limit_f::cexp_batch2(&re, &im, &mut a2, &mut b2);
        }
        std::hint::black_box(&a2);
        best2 = best2.min(t0.elapsed().as_secs_f64() / (20.0 * n as f64) * 1e9);
    }
    eprintln!("LIMF cexp batch2 (vectorizable power of two) {best2:.2} ns each; numbers differing from cexp_batch: {same} of {}", 2 * n);
}

/// The scene's model (8 states), its tables bought, and `pick` states of a trajectory.
pub(crate) fn scene(name: &str, tau: f64) -> (Model, usize, Vec<State>) {
    let file = match name {
        "tilt0" => "PGC1D_TILT_0.json",
        "tilt2" => "PGC1D_TILT_2.json",
        _ => "PGC3D_1ms.json",
    };
    let request = native(file);
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let steps = envf("LIMA_STEPS", 200.0);
    let end = steps * tau;
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states: (0..GROUND).collect() }, None, end + 1.0, &|_, _| 0.0).unwrap();
    // LIMIT_S part 3: the start's κ from LIMS_K ("kx,ky,kz", a hot atom's), else the cold one
    let k0: [f64; 3] = std::env::var("LIMS_K").ok().map(|v| { let x: Vec<f64> = v.split(',').map(|t| t.parse().unwrap()).collect(); [x[0], x[1], x[2]] }).unwrap_or([1.0, -1.0, 0.5]);
    let start = Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: k0 };
    let first = Trajectory { start: start.clone(), seed: 1, lattice: 2.0 * tau, end, spacing: 1.0 }.run(&model, tau, &[end], &Reads::default());
    model.buy(&first.walked).unwrap();
    let every = Trajectory { start, seed: 1, lattice: 2.0 * tau, end, spacing: tau }.run(&model, tau, &[end], &Reads::default());
    let all: Vec<State> = every.checkpoints.iter().map(|c| c.state_of().clone()).collect();
    let pick_n = envf("LIMA_PICK", 16.0) as usize;
    let pick: Vec<State> = (0..pick_n).map(|i| all[1 + (i * (all.len() - 1)) / pick_n].clone()).collect();
    (model, g, pick)
}

/// The kernel on a scene's 8-state model against the reference (RK4 resolving everything, 40 000 steps a τ) and
/// against the existing step on the same states.
#[cfg(feature = "prof")]
#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_kernel() {
    let name = std::env::var("LIMA_SCENE").unwrap_or_else(|_| "pgc3d".into());
    let tau = envf("LIMA_TAU", match name.as_str() { "tilt0" => 0.62, "tilt2" => 0.31, _ => 0.4741346189956611 });
    let tol = envf("LIMA_TOL", 1e-8);
    let (model, g, pick) = scene(&name, tau);
    let ctx = Context::of(&model, 1, 3, g);
    let hm = model.scene().hbar_over_mass();
    let n = model.retained().states.len();
    let nonzero = |m: &[C64]| m.iter().any(|z| *z != C64::ZERO);
    {
        use std::sync::atomic::Ordering::Relaxed;
        crate::limit_f::FAST_ABS.store(envf("LIMF_FASTABS", 0.0) > 0.0, Relaxed);
        crate::limit_f::FIX35.store(envf("LIMF_FIX35", 0.0) > 0.0, Relaxed);
        crate::limit_f::FIXN.store(envf("LIMF_FIXN", 0.0) > 0.0, Relaxed);
        crate::limit_f::CEXP2.store(envf("LIMF_CEXP2", 0.0) > 0.0, Relaxed);
        crate::limit_f::FFAST.store(envf("LIMF_FFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::EIGF.store(envf("LIMF_EIGF", 7.0) as u64, Relaxed);
        crate::limit_f::ABL.store(envf("LIMF_ABL", 0.0) as u64, Relaxed);
        crate::limit_f::WT.store(envf("LIMF_WT", 0.0) as u64, Relaxed);
        eprintln!("LIMF   walk cycle counts WT {}", crate::limit_f::WT.load(Relaxed));
        eprintln!("LIMF   kernel switches in effect: ABL {} FASTABS {} FIX35 {} FIXN {} CEXP2 {} FFAST {}", crate::limit_f::ABL.load(Relaxed), crate::limit_f::FAST_ABS.load(Relaxed), crate::limit_f::FIX35.load(Relaxed), crate::limit_f::FIXN.load(Relaxed), crate::limit_f::CEXP2.load(Relaxed), crate::limit_f::FFAST.load(Relaxed));
    }
    let mut kern = Kernel::default();
    kern.old_eig = std::env::var("LIMF_EIG").map_or(false, |v| v == "old");
    kern.small_store = std::env::var("LIMF_SMALLSTORE").is_ok();
    kern.mode_a = envf("LIMF_A", 0.0) > 0.0;
    kern.b_scale = envf("LIMF_BSCALE", 1.0);
    kern.taylor = envf("LIMF_TAYLOR", 3.0) as usize;
    kern.force_points = envf("LIMF_POINTS", 0.0) as usize;
    // LIMIT_S part 4: the walk by expm_block with its rests booked (LIMS_GWALK=1)
    crate::limit_f::GWALK.store(envf("LIMS_GWALK", 0.0) > 0.0, std::sync::atomic::Ordering::Relaxed);
    kern.magnus2 = envf("LIMF_M2", 0.0) > 0.0;
    let (mut e_kick, mut e_law, mut e_x, mut e_mid) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut ex_psi, mut ker_psi, mut ex_law, mut compared) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let mut kern_time = f64::INFINITY;
    let (mut kern_sum, mut kern_max, mut ns_sum) = (0.0f64, 0.0f64, [0u64; 11]);
    let (mut js_err, mut js_time, mut js_evals, mut js_hz) = (0.0f64, 0.0f64, 0usize, 0.0f64);
    let mut points_each: Vec<usize> = Vec::new();
    let mut books: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut mags: Vec<([f64; 3], f64, f64, f64)> = Vec::new();
    let (mut points, mut booked, mut bws) = (0usize, 0.0f64, 0.0);
    let (mut timed_runs, mut filon_max, mut small_max) = (0usize, 0usize, 0usize);
    for st in &pick {
        // the step's prelude, as `Step::attempt` makes it
        let half = 0.5 * tau;
        let tm = st.t + half;
        let (reference, (rh, kh), _) = crate::reference::Reference::at(&|p| ctx.potential(p), &st.r, &st.kappa, half, hm).unwrap();
        let mid = model.node(rh, kh, tm, motion_model::Making::default()).unwrap();
        let slots = mid.beats().len();
        let beats: Vec<f64> = mid.beats().iter().map(|b| b.value).collect();
        let at_middle: Vec<C64> = beats.iter().map(|b| C64::cis(-b * tm)).collect();
        let norm0: f64 = st.psi.iter().map(|c| c.norm_sqr()).sum();
        let rg = reference.force_at(&rh);
        let mut kp = kh;
        for i in 0..3 {
            let mut f = 0.0;
            for k in 0..slots {
                f += (at_middle[k] * ctx.pattern.form(mid.gradient(i, k), &st.psi)).re;
            }
            kp[i] = kh[i] + 0.5 * tau * (-f / norm0 + rg[i]);
        }
        let v: [f64; 3] = std::array::from_fn(|a| hm * kp[a]);
        let d: Vec<f64> = ctx.waves.iter().map(|k| k[0] * v[0] + k[1] * v[1] + k[2] * v[2]).collect();
        let nu: Vec<f64> = (0..slots).map(|k| beats[k] - ctx.beats.get(k).map_or(0.0, |(c, _)| model.scene().doppler(c, &kp) - model.scene().doppler(c, &[0.0; 3]))).collect();
        let x0: Vec<C64> = st.psi.iter().zip(&d).map(|(c, dd)| *c * C64::cis(dd * tau * 0.5)).collect();
        let mut g0: Vec<C64> = mid.generator(0).to_vec();
        for s in 0..n {
            g0[s * n + s] += C64::real(d[s]);
        }
        let active: Vec<usize> = (1..slots).filter(|&k| nonzero(mid.generator(k)) || (0..3).any(|i| nonzero(mid.gradient(i, k)))).collect();
        let gk: Vec<(&[C64], f64, C64)> = active.iter().map(|&k| (mid.generator(k), nu[k], at_middle[k] * C64::cis(nu[k] * tau * 0.5))).collect();
        let mut grads: Vec<[&[C64]; 3]> = vec![[mid.gradient(0, 0), mid.gradient(1, 0), mid.gradient(2, 0)]];
        for &k in &active {
            grads.push([mid.gradient(0, k), mid.gradient(1, k), mid.gradient(2, k)]);
        }
        let cap = std::env::var("LIMA_CAP").ok().map(|v| v.parse::<f64>().unwrap());
        // the step's predicted kick τ·F (the prelude's), the scale the dropped pairs are booked against (LIMF_KSCALE)
        let kick_scale = (envf("LIMF_KSCALE", 0.0) > 0.0).then(|| (0..3).map(|i| (2.0 * (kp[i] - kh[i])).abs()).fold(0.0, f64::max).max(1e-6));
        let inp = StepIn { n, blocks: &ctx.blocks, g0: &g0, gk: gk.clone(), grads: grads.clone(), tau, x0: &x0, tol, cap, kick_scale, harmonic: envf("LIMF_HARM", 0.0) };
        kern.run(&inp);
        let threads_list = std::env::var("LIMF_THREADS").unwrap_or_default();
        if !threads_list.is_empty() {
            // throughput: T threads, each its own kernel on this step, 3 s of runs each; per-thread µs and the machine's steps/µs
            for t in threads_list.split(',').map(|v| v.parse::<usize>().unwrap()) {
                let per: Vec<f64> = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..t)
                        .map(|_| {
                            let inp = &inp;
                            let (old, tay, m2) = (kern.old_eig, kern.taylor, kern.magnus2);
                            sc.spawn(move || {
                                let mut k = Kernel::default();
                                k.old_eig = old;
                                k.taylor = tay;
                                k.magnus2 = m2;
                                for _ in 0..200 {
                                    k.run(inp);
                                }
                                let t0 = std::time::Instant::now();
                                let mut made = 0usize;
                                while t0.elapsed().as_secs_f64() < 3.0 {
                                    for _ in 0..100 {
                                        k.run(inp);
                                    }
                                    made += 100;
                                }
                                t0.elapsed().as_secs_f64() / made as f64 * 1e6
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mean = per.iter().sum::<f64>() / t as f64;
                let thr: f64 = per.iter().map(|u| 1.0 / u).sum();
                eprintln!("LIMF threads {t}: {mean:.2} us a step a thread (least {:.2}, most {:.2}), machine {thr:.3} steps/us", per.iter().cloned().fold(f64::INFINITY, f64::min), per.iter().cloned().fold(0.0, f64::max));
            }
            return;
        }
        // per state: the least of 8 rounds of 25 runs (untimed), and the sections of the timed round with the least total
        let reps = 25;
        let mut best_state = f64::INFINITY;
        for _ in 0..8 {
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                kern.run(&inp);
            }
            best_state = best_state.min(t0.elapsed().as_secs_f64() / reps as f64 * 1e6);
        }
        kern_time = kern_time.min(best_state);
        kern_sum += best_state;
        kern_max = kern_max.max(best_state);
        kern.timing = true;
        let mut best_ns = [u64::MAX; 11];
        let mut best_tot = u64::MAX;
        for _ in 0..8 {
            kern.ns = [0; 11];
            for _ in 0..reps {
                kern.run(&inp);
            }
            let tot: u64 = kern.ns[..7].iter().sum::<u64>() + kern.ns[7..].iter().sum::<u64>();
            if tot < best_tot {
                best_tot = tot;
                best_ns = kern.ns;
            }
        }
        for i in 0..11 {
            ns_sum[i] += best_ns[i];
        }
        kern.timing = false;
        timed_runs += reps;
        filon_max = filon_max.max(kern.filon.len());
        small_max = small_max.max(kern.small.len());
        points = points.max(kern.points);
        points_each.push(kern.points);
        booked = booked.max(kern.booked);
        bws += kern.bandwidth;
        // the reference: RK4 on x̃ (block centres out)
        let centre = kern.centre.clone();
        let nref = envf("LIMA_NREF", 40000.0) as usize;
        let dt = tau / nref as f64;
        let apply = |s: f64, x: &[C64], out: &mut [C64]| {
            for p in 0..n {
                let mut acc = C64::ZERO;
                for q in 0..n {
                    acc = acc.mul_add(g0[p * n + q], x[q]);
                }
                acc -= x[p].scale(centre[p]);
                for &(gm, nuk, pk) in &gk {
                    let ph = pk * C64::cis(-nuk * s);
                    let mut a2 = C64::ZERO;
                    for q in 0..n {
                        a2 = a2.mul_add(gm[p * n + q], x[q]);
                    }
                    acc += ph * a2;
                }
                out[p] = C64::new(acc.im, -acc.re);
            }
        };
        let mut x = x0.clone();
        let (mut k1, mut k2, mut k3, mut k4, mut yv) = (vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n]);
        let nslots = grads.len();
        let mut sref = vec![C64::ZERO; nslots * n * n];
        let mut xmid_ref = Vec::new();
        let mut lnr: Vec<f64> = Vec::with_capacity(nref + 1);
        for i in 0..=nref {
            let s = i as f64 * dt;
            let wt = if i == 0 || i == nref { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 } * dt / 3.0;
            let nr: f64 = x.iter().map(|c| c.norm_sqr()).sum();
            lnr.push((nr / norm0).ln());
            for si in 0..nslots {
                let hk = if si == 0 { C64::ONE } else { gk[si - 1].2 * C64::cis(-gk[si - 1].1 * s) };
                let c = hk.scale(wt / nr);
                for qq in 0..n {
                    for pp in 0..n {
                        sref[si * n * n + qq * n + pp] += c * x[qq] * x[pp].conj();
                    }
                }
            }
            if i == nref / 2 {
                xmid_ref = x.clone();
            }
            if i == nref {
                break;
            }
            apply(s, &x, &mut k1);
            for p in 0..n {
                yv[p] = x[p] + k1[p].scale(0.5 * dt);
            }
            apply(s + 0.5 * dt, &yv, &mut k2);
            for p in 0..n {
                yv[p] = x[p] + k2[p].scale(0.5 * dt);
            }
            apply(s + 0.5 * dt, &yv, &mut k3);
            for p in 0..n {
                yv[p] = x[p] + k3[p].scale(dt);
            }
            apply(s + dt, &yv, &mut k4);
            for p in 0..n {
                x[p] = x[p] + (k1[p] + k2[p].scale(2.0) + k3[p].scale(2.0) + k4[p]).scale(dt / 6.0);
            }
        }
        let law_ref = (x.iter().map(|c| c.norm_sqr()).sum::<f64>() / norm0).ln();
        // the jump search: ln N(s*) = law/2, the kernel's against the reference's (linear between its steps)
        if !kern.mode_a {
            let target = 0.5 * law_ref;
            let j = (0..nref).find(|&j| lnr[j] >= target && lnr[j + 1] < target).unwrap();
            let s_ref = (j as f64 + (lnr[j] - target) / (lnr[j] - lnr[j + 1])) * dt;
            kern.run(&inp);
            let s_k = kern.jump_time(&inp, target, 1e-10 * tau).unwrap();
            let evals = kern.jump_evals;
            let mut best = f64::INFINITY;
            for _ in 0..8 {
                let t0 = std::time::Instant::now();
                for _ in 0..25 {
                    std::hint::black_box(kern.jump_time(&inp, target, 1e-10 * tau));
                }
                best = best.min(t0.elapsed().as_secs_f64() / 25.0 * 1e6);
            }
            let hz = (lnr[j] - lnr[j + 1]) / dt;
            js_err = js_err.max((s_k - s_ref).abs() / tau);
            js_time += best;
            js_evals = js_evals.max(evals);
            js_hz += hz;
        }
        let mut kick_ref = [0.0f64; 3];
        for i in 0..3 {
            let mut f = 0.0;
            for si in 0..nslots {
                let gm = grads[si][i];
                for p in 0..n {
                    for q in 0..n {
                        f += (gm[p * n + q] * sref[si * n * n + q * n + p]).re;
                    }
                }
            }
            kick_ref[i] = -f;
        }
        let kscale = kick_ref.iter().map(|x| x.abs()).fold(1e-300, f64::max);
        e_kick = e_kick.max((0..3).map(|i| (kern.kick[i] - kick_ref[i]).abs()).fold(0.0, f64::max) / kscale);
        let actual = (0..3).map(|i| (kern.kick[i] - kick_ref[i]).abs()).fold(0.0, f64::max);
        let pk = (0..3).map(|i| (2.0 * (kp[i] - kh[i])).abs()).fold(0.0, f64::max);
        books.push((kern.booked_abs, actual, kscale, pk));
        mags.push((kern.mag_est, (kern.law - law_ref).abs(), (0..n).map(|p| (kern.x_end[p] - x[p]).abs()).fold(0.0, f64::max) / x.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt(), actual / kscale));
        e_law = e_law.max((kern.law - law_ref).abs());
        let rel = |a: &[C64], b: &[C64]| a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sqr()).sum::<f64>().sqrt() / b.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        e_x = e_x.max(rel(&kern.x_end, &x));
        e_mid = e_mid.max(rel(&kern.x_mid, &xmid_ref));
        {
            // LIMIT_S part 4: the booked walk against the reference (as LIMS3 on the explicit kernel)
            let truth = rel(&kern.x_end, &x).max(0.5 * (kern.law - law_ref).abs());
            let booked = kern.walk_err.max(kern.booked.max(tol));
            eprintln!("LIMS4 G walk |kappa| {:.0}: booked walk {:.2e} (with tol {:.2e}); x_end rel {:.2e} law {:.2e}; truth/booked {:.2e}", st.kappa.iter().map(|k| k * k).sum::<f64>().sqrt(), kern.walk_err, booked, rel(&kern.x_end, &x), (kern.law - law_ref).abs(), truth / booked);
        }
        // the existing step from the same state: its end state and law against the reference (no-jump steps)
        let mut ex = st.clone();
        let mut br = crate::brownian::Brownian::new(1, 3, 2.0 * tau);
        if (Step { tau }).attempt(&ctx, &mut ex, &mut br, &[]).is_ok() && ex.jumps == st.jumps {
            let full: Vec<C64> = (0..n).map(|p| x[p] * C64::cis(-centre[p] * tau) * C64::cis(d[p] * tau * 0.5)).collect();
            let kfull: Vec<C64> = (0..n).map(|p| kern.x_end[p] * C64::cis(-centre[p] * tau) * C64::cis(d[p] * tau * 0.5)).collect();
            let unit = |v: &[C64]| {
                let s = v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
                v.iter().map(|c| c.scale(1.0 / s)).collect::<Vec<_>>()
            };
            let (rf, kf) = (unit(&full), unit(&kfull));
            let fid = |a: &[C64], b: &[C64]| 1.0 - a.iter().zip(b).fold(C64::ZERO, |s, (x, y)| s + x.conj() * *y).abs();
            ex_psi = ex_psi.max(fid(&ex.psi, &rf));
            ker_psi = ker_psi.max(fid(&kf, &rf));
            ex_law = ex_law.max(((ex.log_norm - st.log_norm) - law_ref).abs());
            compared += 1;
        }
    }
    eprintln!("LIMF scene {name} tau {tau} tol {tol:e}: kernel {:.2} us a step (no-jump part; mean over states of the least round, least {kern_time:.2}, most {kern_max:.2}), points {points}, mean bandwidth {:.1} rad/us, booked {booked:.2e}", kern_sum / pick.len() as f64, bws / pick.len() as f64);
    {
        let mut r: Vec<f64> = books.iter().map(|b| b.0 / b.1.max(1e-300)).collect();
        r.sort_by(f64::total_cmp);
        eprintln!("LIMF   booking: bound / actual kick error per state (sorted) {:?}", r.iter().map(|x| format!("{x:.2e}")).collect::<Vec<_>>());
        eprintln!("LIMF   booking: (bound, actual, |kick|, |predicted kick|) {:?}", books.iter().map(|b| format!("({:.1e}, {:.1e}, {:.1e}, {:.1e})", b.0, b.1, b.2, b.3)).collect::<Vec<_>>());
    }
    eprintln!("LIMF   Magnus estimates per state (sum r2, sum r1*r2, sum r2^2 | law err, x_end rel err, kick rel err): {:?}", mags.iter().map(|m| format!("({:.1e}, {:.1e}, {:.1e} | {:.1e}, {:.1e}, {:.1e})", m.0[0], m.0[1], m.0[2], m.1, m.2, m.3)).collect::<Vec<_>>());
    eprintln!("LIMF   points per state: {points_each:?}");
    eprintln!("LIMF   way A (last state): B entries {}, force terms {}, distinct Bessel sets {}, booked {:.1e}, oscillating second order estimate {:.1e}", kern.n_b, kern.n_terms_a, kern.n_bessel_a, kern.booked_abs, kern.est_a);
    eprintln!("LIMF   jump search (ln N = law/2): |s* - ref|/tau up to {js_err:.2e}, {:.2} us a search (mean), evaluations up to {js_evals}, mean hazard there {:.3} /us", js_time / pick.len() as f64, js_hz / pick.len() as f64);
    eprintln!("LIMF   sections (us a step, timed runs): {}; Filon pairs up to {filon_max}, small entries up to {small_max}", SECTIONS.iter().zip(ns_sum.iter()).map(|(nm, ns)| format!("{nm} {:.2}", *ns as f64 / timed_runs as f64 * 1e-3)).collect::<Vec<_>>().join(", "));
    eprintln!("LIMF   kernel against the reference: kick rel {e_kick:.2e}, law abs {e_law:.2e}, x_end rel {e_x:.2e}, x_mid rel {e_mid:.2e}");
    eprintln!("LIMF   on {compared} no-jump steps: 1 - |<psi_end|ref>| existing {ex_psi:.2e}, kernel {ker_psi:.2e}; law abs existing {ex_law:.2e}, kernel {e_law:.2e}");
    for s in &pick {
        let _ = crate::trajectory::probe_step(&model, s, tau, 1, 3, 2.0 * tau, f64::INFINITY);
    }
    let mut best = f64::INFINITY;
    let mut parts = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..3 {
        let _ = crate::prof::take();
        let t0 = std::time::Instant::now();
        let mut made = 0;
        for s in &pick {
            for _ in 0..3 {
                let _ = crate::trajectory::probe_step(&model, s, tau, 1, 3, 2.0 * tau, f64::INFINITY);
                made += 1;
            }
        }
        let wall = t0.elapsed().as_secs_f64() / made as f64 * 1e6;
        let table = crate::prof::take();
        let get = |nm: &str| table.iter().find(|x| x.0 == nm).map_or(0.0, |x| x.1 / made as f64 * 1e6);
        if wall < best {
            best = wall;
            parts = (get("step (total)"), get("node"), get("reference"), get("brownian"));
        }
    }
    eprintln!("LIMF   existing step {best:.2} us (prof): step section {:.2}, of which node {:.2}, reference {:.2}, brownian {:.2}; the rest {:.2} us", parts.0, parts.1, parts.2, parts.3, parts.0 - parts.1 - parts.2 - parts.3);
}

fn lane_data<const L: usize>(kc: usize, slots: usize, nodes: usize, seed: u64) -> crate::limit_f::LaneWalk<L> {
    // lane l's numbers depend on (seed, l) only, so lane 0 is the same trajectory for every L
    let mut st = [0u64; 8];
    for (l, s) in st.iter_mut().enumerate() {
        *s = seed.wrapping_add(1000 * l as u64);
    }
    let mut rnd = |l: usize| -> f64 {
        st[l] = st[l].wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st[l] >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let n = 8;
    let blocks = vec![(0usize, 3usize, 0usize), (3, 5, 9)];
    let np = 34;
    let mut fill = |len: usize, scale: f64, rnd: &mut dyn FnMut(usize) -> f64| -> Vec<[f64; L]> {
        (0..len).map(|_| {
            let mut a = [0.0; L];
            for l in 0..L {
                a[l] = scale * rnd(l);
            }
            a
        }).collect()
    };
    let gr = fill(kc * np, 0.02, &mut rnd);
    let gi = fill(kc * np, 0.02, &mut rnd);
    let mut vr = fill(np, 0.1, &mut rnd);
    let vi = fill(np, 0.1, &mut rnd);
    for &(_, m, po) in &blocks {
        for r in 0..m {
            for l in 0..L {
                vr[po + r * m + r][l] += 1.0;
            }
        }
    }
    let ph = fill(nodes * n, 6.0, &mut rnd);
    let (er, ei): (Vec<[f64; L]>, Vec<[f64; L]>) = ph.iter().map(|p| {
        let (mut a, mut b) = ([0.0; L], [0.0; L]);
        for l in 0..L {
            a[l] = p[l].cos() * 0.99;
            b[l] = p[l].sin() * 0.99;
        }
        (a, b)
    }).unzip();
    let ph2 = fill(nodes * kc.max(1), 6.0, &mut rnd);
    let (hr, hi): (Vec<[f64; L]>, Vec<[f64; L]>) = ph2.iter().map(|p| {
        let (mut a, mut b) = ([0.0; L], [0.0; L]);
        for l in 0..L {
            a[l] = p[l].cos();
            b[l] = p[l].sin();
        }
        (a, b)
    }).unzip();
    let y0r = fill(n, 1.0, &mut rnd);
    let y0i = fill(n, 1.0, &mut rnd);
    crate::limit_f::LaneWalk {
        n, np, kc, slots, nodes, blocks, gr, gi, vr, vi, er, ei, hr, hi,
        wt: (0..nodes).map(|i| 0.01 + 0.001 * i as f64).collect(),
        y0r, y0i,
        sr: vec![[0.0; L]; slots * np],
        si: vec![[0.0; L]; slots * np],
        nrm: [0.0; L],
    }
}

fn lane_time<const L: usize>(kc: usize, slots: usize, nodes: usize, avx: bool, ver: usize) -> (f64, f64) {
    let mut w = lane_data::<L>(kc, slots, nodes, 7);
    let run = |w: &mut crate::limit_f::LaneWalk<L>| match (ver, avx) {
        (1, true) => unsafe { crate::limit_f::lane_walk_avx2(w) },
        (1, false) => crate::limit_f::lane_walk_plain(w),
        (_, true) => unsafe { crate::limit_f::lane_walk2_avx2(w) },
        (_, false) => crate::limit_f::lane_walk2_plain(w),
    };
    run(&mut w);
    let mut best = f64::INFINITY;
    for _ in 0..10 {
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            run(&mut w);
            std::hint::black_box(&w.nrm);
        }
        best = best.min(t0.elapsed().as_secs_f64() / 200.0);
    }
    (best / (nodes * L) as f64 * 1e9, w.nrm[0] + w.sr[3][0])
}

#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_lanes() {
    for &(kc, slots, nodes, name) in &[(4usize, 5usize, 22usize, "tilt2-like (blocks 3+5, 4 coupling slots, 5 kick slots, 22 nodes)"), (0, 1, 10, "PGC3D-like (no couplings, 1 slot, 10 nodes)")] {
        for (ver, avx) in [(1, false), (1, true), (2, false), (2, true)] {
            let (t1, c1) = lane_time::<1>(kc, slots, nodes, avx, ver);
            let (t2, c2) = lane_time::<2>(kc, slots, nodes, avx, ver);
            let (t4, c4) = lane_time::<4>(kc, slots, nodes, avx, ver);
            let (t8, c8) = lane_time::<8>(kc, slots, nodes, avx, ver);
            eprintln!("LIMF lanes v{ver} {name}, {}: ns a node a trajectory: 1 lane {t1:.1}, 2 lanes {t2:.1}, 4 lanes {t4:.1}, 8 lanes {t8:.1}; lane 0 the same in all: {:.1e}", if avx { "AVX2+FMA" } else { "baseline SSE2" }, [(c2 - c1).abs(), (c4 - c1).abs(), (c8 - c1).abs()].iter().cloned().fold(0.0, f64::max) / c1.abs());
        }
    }
}

#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_eig() {
    crate::limit_f::EIGF.store(envf("LIMF_EIGF", 0.0) as u64, std::sync::atomic::Ordering::Relaxed);
    eprintln!("LIMF   eig switches in effect: EIGF {}", crate::limit_f::EIGF.load(std::sync::atomic::Ordering::Relaxed));
    let mut st = 12345u64;
    let mut rnd = move || -> f64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    // LIMIT F round 24: a 3x3 and a 5x5 block one after the other against eig_two (sweeps interleaved), 64 pairs,
    // 10 rounds the fewest; the results compared bit for bit
    {
        let mut mk = |m: usize| -> Vec<C64> {
            let mut a = vec![C64::ZERO; m * m];
            for r in 0..m {
                for c in r..m {
                    let v = C64::new(50.0 * rnd(), if r == c { 0.0 } else { 50.0 * rnd() });
                    a[r * m + c] += v;
                    if r != c {
                        a[c * m + r] += v.conj();
                    }
                }
            }
            for r in 0..m {
                for c in 0..m {
                    a[r * m + c] += C64::new(0.0, -1.5 * (rnd() + 0.5) * if r == c { 1.0 } else { 0.3 });
                }
            }
            let cen = (0..m).map(|i| a[i * m + i].re).sum::<f64>() / m as f64;
            for i in 0..m {
                a[i * m + i] -= C64::real(cen);
            }
            a
        };
        let pairs: Vec<(Vec<C64>, Vec<C64>)> = (0..64).map(|_| (mk(3), mk(5))).collect();
        let (mut t_seq, mut t_two) = (f64::INFINITY, f64::INFINITY);
        let mut same = true;
        for _ in 0..10 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                for (a3, a5) in &pairs {
                    let (mut v3, mut r3, mut l3) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                    let (mut v5, mut r5, mut l5) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                    crate::limit_f::eig_small(a3, 3, &mut v3, &mut r3, &mut l3).unwrap();
                    crate::limit_f::eig_small(a5, 5, &mut v5, &mut r5, &mut l5).unwrap();
                    std::hint::black_box((&l3, &l5));
                }
            }
            t_seq = t_seq.min(t0.elapsed().as_secs_f64() / (20.0 * 64.0) * 1e9);
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                for (a3, a5) in &pairs {
                    let (mut v3, mut r3, mut l3) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                    let (mut v5, mut r5, mut l5) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                    crate::limit_f::eig_two([a3, a5], [3, 5], [&mut v3, &mut v5], [&mut r3, &mut r5], [&mut l3, &mut l5]).unwrap();
                    std::hint::black_box((&l3, &l5));
                }
            }
            t_two = t_two.min(t0.elapsed().as_secs_f64() / (20.0 * 64.0) * 1e9);
        }
        for (a3, a5) in &pairs {
            let (mut v3, mut r3, mut l3) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
            let (mut v5, mut r5, mut l5) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
            crate::limit_f::eig_small(a3, 3, &mut v3, &mut r3, &mut l3).unwrap();
            crate::limit_f::eig_small(a5, 5, &mut v5, &mut r5, &mut l5).unwrap();
            let (mut w3, mut s3, mut k3) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
            let (mut w5, mut s5, mut k5) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
            crate::limit_f::eig_two([a3, a5], [3, 5], [&mut w3, &mut w5], [&mut s3, &mut s5], [&mut k3, &mut k5]).unwrap();
            same &= v3 == w3 && r3 == s3 && l3 == k3 && v5 == w5 && r5 == s5 && l5 == k5;
        }
        eprintln!("LIMF eig 3x3 + 5x5: one after the other {t_seq:.0} ns, interleaved (eig_two) {t_two:.0} ns; results bit for bit the same: {same}");
        // the parts: Hessenberg; Hessenberg + the QR sweeps; the whole (with X, its inverse, V, W)
        for (m, sel) in [(3usize, 0usize), (5, 1)] {
            let mut t = [f64::INFINITY; 3];
            for _ in 0..10 {
                for part in 0..3 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..20 {
                        for pr in &pairs {
                            let a = if sel == 0 { &pr.0 } else { &pr.1 };
                            let (mut h, mut q) = crate::limit_f::eig_hess(a, m);
                            if part >= 1 {
                                let mut st = (m - 1, 0usize, 0usize);
                                while !crate::limit_f::eig_sweep(&mut h, &mut q, m, &mut st).unwrap() {}
                            }
                            if part == 2 {
                                let (mut v, mut r, mut l) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                                crate::limit_f::eig_post(&h, &q, m, &mut v, &mut r, &mut l).unwrap();
                                std::hint::black_box(&l);
                            }
                            std::hint::black_box((&h, &q));
                        }
                    }
                    t[part] = t[part].min(t0.elapsed().as_secs_f64() / (20.0 * 64.0) * 1e9);
                }
            }
            eprintln!("LIMF eig {m}x{m} parts: Hessenberg {:.0} ns, QR sweeps {:.0} ns, vectors and inverse {:.0} ns", t[0], t[1] - t[0], t[2] - t[1]);
        }
    }
    for m in [3usize, 5, 8, 16, 24] {
        // a light-shift-like Hermitian part (spread ~ 50 rad/us) minus i/2 a decay (~ 3 /us), 64 matrices
        let mats: Vec<Vec<C64>> = (0..64)
            .map(|_| {
                let mut a = vec![C64::ZERO; m * m];
                for r in 0..m {
                    for c in r..m {
                        let v = C64::new(50.0 * rnd(), if r == c { 0.0 } else { 50.0 * rnd() });
                        a[r * m + c] += v;
                        if r != c {
                            a[c * m + r] += v.conj();
                        }
                    }
                }
                for r in 0..m {
                    for c in 0..m {
                        a[r * m + c] += C64::new(0.0, -1.5 * (rnd() + 0.5) * if r == c { 1.0 } else { 0.3 });
                    }
                }
                let cen = (0..m).map(|i| a[i * m + i].re).sum::<f64>() / m as f64;
                for i in 0..m {
                    a[i * m + i] -= C64::real(cen);
                }
                a
            })
            .collect();
        let (mut vals, mut rt, mut lf) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
        let mut worst = 0.0f64;
        for a in &mats {
            if m > 8 {
                continue;
            }
            crate::limit_f::eig_small(a, m, &mut vals, &mut rt, &mut lf).unwrap();
            let scale = a.iter().map(|z| z.abs()).fold(0.0, f64::max);
            for r in 0..m {
                for k in 0..m {
                    let mut av = C64::ZERO;
                    for c in 0..m {
                        av = av.mul_add(a[r * m + c], rt[c * m + k]);
                    }
                    worst = worst.max((av - rt[r * m + k] * vals[k]).abs() / scale);
                    let mut wv = C64::ZERO;
                    for c in 0..m {
                        wv = wv.mul_add(lf[r * m + c], rt[c * m + k]);
                    }
                    worst = worst.max((wv - if r == k { C64::ONE } else { C64::ZERO }).abs());
                }
            }
        }
        let mut best_small = f64::INFINITY;
        for _ in 0..10 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                for a in mats.iter().filter(|_| m <= 8) {
                    crate::limit_f::eig_small(a, m, &mut vals, &mut rt, &mut lf).unwrap();
                    std::hint::black_box(&lf);
                }
            }
            best_small = best_small.min(t0.elapsed().as_secs_f64() / (20.0 * 64.0) * 1e9);
        }
        // the same with the size a constant, and the QR sweeps a matrix
        let mut best_fixed = f64::INFINITY;
        crate::limit_f::EIG_FIXED.store(true, std::sync::atomic::Ordering::Relaxed);
        for _ in 0..10 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                for a in mats.iter().filter(|_| m <= 8) {
                    crate::limit_f::eig_small(a, m, &mut vals, &mut rt, &mut lf).unwrap();
                    std::hint::black_box(&lf);
                }
            }
            best_fixed = best_fixed.min(t0.elapsed().as_secs_f64() / (20.0 * 64.0) * 1e9);
        }
        crate::limit_f::EIG_FIXED.store(false, std::sync::atomic::Ordering::Relaxed);
        crate::limit_f::EIG_COUNT.store(true, std::sync::atomic::Ordering::Relaxed);
        crate::limit_f::EIG_SWEEPS.with(|c| c.set([0; 4]));
        for a in mats.iter().filter(|_| m <= 8) {
            crate::limit_f::eig_small(a, m, &mut vals, &mut rt, &mut lf).unwrap();
        }
        crate::limit_f::EIG_COUNT.store(false, std::sync::atomic::Ordering::Relaxed);
        let sw = crate::limit_f::EIG_SWEEPS.with(|c| c.get());
        if m <= 8 {
            eprintln!("LIMF eig {m}x{m}: size fixed {best_fixed:.0} ns; QR sweeps a matrix {:.2}", (sw[0] + sw[2]) as f64 / 64.0);
        }
        let mut scratch = motion_core::EigScratch::new();
        let mut out = motion_core::Eig::default();
        let mut best_core = f64::INFINITY;
        let mats_m: Vec<motion_core::Mat> = mats.iter().map(|a| motion_core::Mat { rows: m, cols: m, data: a.clone() }).collect();
        for _ in 0..10 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                for a in &mats_m {
                    motion_core::eig_in(a, motion_core::EigOptions { kappa: false, centre: true }, &mut scratch, &mut out).unwrap();
                    std::hint::black_box(&out);
                }
            }
            best_core = best_core.min(t0.elapsed().as_secs_f64() / (20.0 * 64.0) * 1e9);
        }
        eprintln!("LIMF eig {m}x{m}: eig_small {:.0} ns, motion_core::eig_in (scratch kept, same size) {:.0} ns; residual |AV - V L|/|A| and |WV - I| up to {worst:.1e}", best_small, best_core);
    }
}

/// Whole trajectories: the existing step against the kernel step (`step::attempt_kernel`, with the Brownian ends
/// snapped), the same starts, seeds and trajectory numbers; per mode the wall time a step and, at four reading times,
/// the held share, the shown rows and κ's mean and variance; and the pairs' own differences (the same random numbers).
#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_traj() {
    use std::sync::atomic::Ordering::Relaxed;
    use crate::trajectory::{Fate, Outcome, Reading};
    let name = std::env::var("LIMA_SCENE").unwrap_or_else(|_| "pgc3d".into());
    let tau = envf("LIMA_TAU", match name.as_str() { "tilt0" => 0.62, "tilt2" => 0.31, _ => 0.4741346189956611 });
    let ntraj = envf("LIMF_NTRAJ", 24.0) as u64;
    let (mut model, g, _) = scene(&name, tau);
    let steps = envf("LIMA_STEPS", 200.0);
    let end = steps * tau;
    let stops: Vec<f64> = (1..=4).map(|i| end * i as f64 / 4.0).collect();
    if envf("LIMF_BUYALL", 0.0) > 0.0 {
        // the tables bought on the walked range of these very trajectories (as a run's scout does), not on one
        let walks: Vec<motion_model::Walked> = (0..ntraj)
            .map(|id| {
                let start = Start { trajectory: 100 + id, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] };
                Trajectory { start, seed: 7, lattice: 2.0 * tau, end, spacing: end }.run(&model, tau, &stops, &Reads::default()).walked
            })
            .collect();
        let all = motion_model::Walked::reduce(walks.iter());
        model.buy(&all).unwrap();
    }
    let _ = crate::limit_f::RuleTable::shared(f64::from_bits(crate::step::KERNEL_TOL.load(Relaxed)));
    let mut runs: Vec<Vec<Outcome>> = Vec::new();
    let mut times = Vec::new();
    for mode in 0..2 {
        crate::step::KERNEL_STEP.store(mode == 1, Relaxed);
        crate::brownian::SNAP.store(mode == 1, Relaxed);
        motion_model::limit_a_counters::LEAN_NODE.store(mode == 1 && envf("LIMF_LEAN", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_SORT.store(mode == 1 && envf("LIMF_LSORT", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_F32.store(mode == 1 && envf("LIMF_LEANK", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::F64_KERNEL.store(envf("LIMF_KF32", 0.0) == 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_JMAX.store(mode == 1 && envf("LIMF_JMAX", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_JK.store(mode == 1 && envf("LIMF_JK", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_JUMP1.store(mode == 1 && envf("LIMF_J1", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_M.store(if mode == 1 { envf("LIMF_M", 0.0) as u64 } else { 0 }, Relaxed);
        crate::step::ONE_PASS.store(if mode == 1 { envf("LIMF_ONE", 0.0) as u8 } else { 0 }, Relaxed);
        crate::step::REUSE.store(mode == 1 && envf("LIMF_REUSE", 0.0) > 0.0, Relaxed);
        crate::reference::REF_STACK.store(mode == 1 && envf("LIMF_REFSTACK", 0.0) > 0.0, Relaxed);
        crate::step::PARTIAL.store(mode == 1 && envf("LIMF_PARTIAL", 0.0) > 0.0, Relaxed);
        crate::step::REMAINDER.store(mode == 1 && envf("LIMF_REM", 0.0) > 0.0, Relaxed);
        crate::step::PCHECK.store(mode == 1 && envf("LIMF_PCHECK", 0.0) > 0.0, Relaxed);
        crate::step::REMOLD.store(envf("LIMF_REMOLD", 0.0) > 0.0, Relaxed);
        crate::limit_f::REM_GATE.store(envf("LIMF_REMGATE", 0.0) > 0.0, Relaxed);
        crate::limit_f::EIG_FIXED.store(mode == 1 && envf("LIMF_EIGFIX", 0.0) > 0.0, Relaxed);
        crate::limit_f::FILON_PARTIAL.store(mode == 1 && envf("LIMF_FPART", 0.0) > 0.0, Relaxed);
        crate::limit_f::FAST_ABS.store(mode == 1 && envf("LIMF_FASTABS", 0.0) > 0.0, Relaxed);
        crate::limit_f::FIX35.store(mode == 1 && envf("LIMF_FIX35", 0.0) > 0.0, Relaxed);
        crate::limit_f::FIXN.store(mode == 1 && envf("LIMF_FIXN", 0.0) > 0.0, Relaxed);
        crate::limit_f::CEXP2.store(mode == 1 && envf("LIMF_CEXP2", 0.0) > 0.0, Relaxed);
        crate::limit_f::FFAST.store(mode == 1 && envf("LIMF_FFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::PFAST.store(mode == 1 && envf("LIMF_PFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::FCHECK.store(mode == 1 && envf("LIMF_FCHECK", 0.0) > 0.0, Relaxed);
        crate::limit_f::RULE2.store(mode == 1 && envf("LIMF_RULE2", 0.0) > 0.0, Relaxed);
        crate::limit_f::LEGC.store(mode == 1 && envf("LIMF_LEGC", 0.0) > 0.0, Relaxed);
        crate::limit_f::STORE2.store(mode == 1 && envf("LIMF_STORE2", 0.0) > 0.0, Relaxed);
        crate::limit_f::EIGF.store(if mode == 1 { envf("LIMF_EIGF", 0.0) as u64 } else { 0 }, Relaxed);
        crate::limit_f::LANECAP.store(mode == 1 && envf("LIMF_LANECAP", 0.0) > 0.0, Relaxed);
        crate::photon::UFAST.store(mode == 1 && envf("LIMF_UFAST", 0.0) > 0.0, Relaxed);
        crate::photon::UFAST2.store(mode == 1 && envf("LIMF_UFAST2", 0.0) > 0.0, Relaxed);
        crate::photon::UBANKS.store(envf("LIMF_UBANKS", 4.0) as u64, Relaxed);
        crate::photon::UDIAG.store(envf("LIMF_UDIAG", 0.0) > 0.0, Relaxed);
        crate::photon::UCHECK.store(mode == 1 && envf("LIMF_UCHECK", 0.0) > 0.0, Relaxed);
        crate::limit_f::EIG_TWO.store(mode == 1 && envf("LIMF_EIG2", 0.0) > 0.0, Relaxed);
        crate::step::RK4CHK.store(mode == 1 && envf("LIMF_RK4", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::NODE_FAST.store(if mode == 1 { envf("LIMF_NFAST", 0.0) as u64 } else { 0 }, Relaxed);
        motion_model::limit_a_counters::JDIRECT.store(mode == 1 && envf("LIMF_JDIRECT", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_K8.store(mode == 1 && envf("LIMF_K8", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_I8.store(mode == 1 && envf("LIMF_I8", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::DIRECT_FLAT.store(mode == 1 && envf("LIMF_DFLAT", 0.0) > 0.0, Relaxed);
        crate::photon::GATHER_FAST.store(mode == 1 && envf("LIMF_GFAST", 0.0) > 0.0, Relaxed);
        crate::photon::FUSED.store(mode == 1 && envf("LIMF_GFAST", 0.0) > 1.0, Relaxed);
        crate::photon::EFAST.store(mode == 1 && envf("LIMF_EFAST", 0.0) > 0.0, Relaxed);
        crate::photon::UROW.store(envf("LIMF_UROW", 0.0) > 0.0, Relaxed);
        crate::limit_f_closed::QFAST.store(envf("LIMF_QFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::XAT0.store(envf("LIMF_XAT0", 0.0) > 0.0, Relaxed);
        crate::limit_f::WT.store(if mode == 1 { envf("LIMF_WT", 0.0) as u64 } else { 0 }, Relaxed);
        crate::limit_f::WVEC.store(mode == 1 && envf("LIMF_WVEC", 0.0) > 0.0, Relaxed);
        crate::limit_f::WCHECK.store(mode == 1 && envf("LIMF_WCHECK", 0.0) > 0.0, Relaxed);
        crate::limit_f::WFUSE.store(mode == 1 && envf("LIMF_WFUSE", 0.0) > 0.0, Relaxed);
        crate::limit_f::CEXP3.store(mode == 1 && envf("LIMF_CEXP3", 0.0) > 0.0, Relaxed);
        crate::limit_f::CEXPCHK.store(mode == 1 && envf("LIMF_CEXPCHK", 0.0) > 0.0, Relaxed);
        crate::limit_f_closed::CVEC.store(mode == 1 && envf("LIMF_CVEC", 0.0) > 0.0, Relaxed);
        eprintln!("LIMF   round 28 switches: WT {} WVEC {} WCHECK {} WFUSE {} CEXP3 {} CVEC {}", crate::limit_f::WT.load(Relaxed), crate::limit_f::WVEC.load(Relaxed), crate::limit_f::WCHECK.load(Relaxed), crate::limit_f::WFUSE.load(Relaxed), crate::limit_f::CEXP3.load(Relaxed), crate::limit_f_closed::CVEC.load(Relaxed));
        crate::photon::ECHECK.store(mode == 1 && envf("LIMF_ECHECK", 0.0) > 0.0, Relaxed);
        crate::photon::GATHER_CHECK.store(mode == 1 && envf("LIMF_GCHECK", 0.0) > 0.0, Relaxed);
        crate::limit_f::EIG_COUNT.store(mode == 1 && envf("LIMF_EIGCOUNT", 0.0) > 0.0, Relaxed);
        crate::step::KEEPRULE.store(mode == 1 && envf("LIMF_KEEPRULE", 0.0) > 0.0, Relaxed);
        crate::step::REMCHK.store(mode == 1 && envf("LIMF_REMCHK", 0.0) > 0.0, Relaxed);
        crate::step::CLOSED.store(mode == 1 && envf("LIMF_CLOSED", 0.0) > 0.0, Relaxed);
        crate::step::CLCHK.store(mode == 1 && envf("LIMF_CLCHK", 0.0) > 0.0, Relaxed);
        crate::step::CLRK.store(envf("LIMF_CLRK", 0.0) as u64, Relaxed);
        crate::step::CLRKN.store(envf("LIMF_CLRKN", 20000.0) as u64, Relaxed);
        let mut outs = Vec::new();
        let t0 = std::time::Instant::now();
        let mut steps_made = 0u64;
        for id in 0..ntraj {
            crate::limit_f::CUR_TRAJ.with(|c| c.set(id as usize));
            let start = Start { trajectory: 100 + id, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] };
            let out = Trajectory { start, seed: 7, lattice: 2.0 * tau, end, spacing: end }.run(&model, tau, &stops, &Reads::default());
            steps_made += out.steps;
            outs.push(out);
        }
        let wall = t0.elapsed().as_secs_f64();
        if mode == 1 {
            let k = crate::step::KT.with(|c| c.get());
            let st = k[9].max(1) as f64;
            let oc = crate::step::ONE_CHECK.with(|c| c.get());
            {
                let c = crate::limit_f_closed::CSTAT.with(|c| c.get());
                let calls = c[0].max(1) as f64;
                let hist: Vec<String> = (0..35).filter(|&i| c[8 + i] > 0).map(|i| format!("{}:{}", i + 3, c[8 + i])).collect();
                eprintln!("LIMF   closed switches in effect: UFAST2 {} CLOSED {} CLCHK {} CLRK {} CLM {}", crate::photon::UFAST2.load(Relaxed), crate::step::CLOSED.load(Relaxed), crate::step::CLCHK.load(Relaxed), crate::step::CLRK.load(Relaxed), std::env::var("LIMF_CLM").unwrap_or_default());
                eprintln!("LIMF   closed: kick calls {:.3} a step, m mean {:.2} (histogram {}), retries {:.3} a call; ns a call: prepare {:.0} (a step), jump {:.0} ({:.2} evaluations), kick {:.0}, x {:.0}", calls / st, c[1] as f64 / calls, hist.join(" "), c[2] as f64 / calls, c[3] as f64 / st, c[4] as f64 / calls, c[7] as f64 / calls, c[5] as f64 / calls, c[6] as f64 / calls);
                eprintln!("LIMF   closed parts (ns a call): nodes+envelopes {:.0}, B {:.0}, moments {:.0}, fast terms + kick {:.0}; fast components {:.2} a call, first-order terms carried {:.2} a call", c[48] as f64 / calls, c[49] as f64 / calls, c[50] as f64 / calls, c[51] as f64 / calls, c[53] as f64 / calls, c[52] as f64 / calls);
                eprintln!("LIMF   QFAST {}", crate::limit_f_closed::QFAST.load(Relaxed));
                if c[66] > 0 {
                    let nspt = c[5] as f64 / c[70].max(1) as f64;
                    let km = c[66] as f64;
                    eprintln!("LIMF   closed kick_m (TSC, ns/tick {:.4}): calls {:.3} a kick, m {:.2}, m^2 {:.1}; ns a kick_m: classify {:.0}, phases {:.0}, node loop {:.0}, B {:.0}, moments prep {:.0}, Bessels {:.0}, contraction {:.0}", nspt, km / calls, c[68] as f64 / km, c[67] as f64 / km, c[60] as f64 * nspt / km, c[61] as f64 * nspt / km, c[62] as f64 * nspt / km, c[71] as f64 * nspt / km, c[63] as f64 * nspt / km, c[64] as f64 * nspt / km, c[65] as f64 * nspt / km);
                }
                eprintln!("LIMF   closed fast-term parts (ns a call): resonant terms {:.0}, the bound's sum {:.0}, the term list {:.0}, scans + carried terms {:.0}; lists made in {:.3} of the calls, {:.1} terms a list", c[54] as f64 / calls, c[55] as f64 / calls, c[56] as f64 / calls, c[57] as f64 / calls, c[59] as f64 / calls, c[58] as f64 / c[59].max(1) as f64);
                crate::step::CLDIFF.with(|d| {
                    let d = d.borrow();
                    if d.is_empty() {
                        return;
                    }
                    let q = |i: usize| {
                        let mut v: Vec<f64> = d.iter().map(|r| r[i]).filter(|x| x.is_finite()).collect();
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        if v.is_empty() { return (f64::NAN, f64::NAN, f64::NAN, 0); }
                        (v[v.len() / 2], v[(v.len() * 99) / 100], v[v.len() - 1], v.len())
                    };
                    for (i, name) in [(0, "kick rel vs kernel"), (1, "law abs vs kernel"), (2, "jump time vs kernel /tau"), (3, "eps, pairs kappa<1"), (4, "eps, kappa 1-4"), (5, "eps, kappa 4-16"), (6, "eps, kappa>=16"), (7, "estimate rel"), (8, "m"), (9, "kick rel vs RK4"), (10, "kernel's kick vs RK4"), (11, "law vs RK4"), (12, "RK4 n vs 2n"), (13, "piece/tau")] {
                        let (a, b, cc, nn) = q(i);
                        eprintln!("LIMF   closed check {name}: median {a:.2e}, 99% {b:.2e}, max {cc:.2e} ({nn} pieces)");
                    }
                    // the estimate against the actual: pieces whose actual error exceeds the estimate
                    let over = d.iter().filter(|r| r[0] > r[7].max(1e-300) * 1.0 && r[0] > 1e-12).count();
                    eprintln!("LIMF   closed check: pieces with the kernel difference above the estimate {over} of {}", d.len());
                });
                crate::step::CLMROWS.with(|d| {
                    let d = d.borrow();
                    for (j, &mm) in crate::step::CLMS.iter().enumerate() {
                        let mut v: Vec<f64> = d.iter().map(|r| r.0[j]).collect();
                        let mut w: Vec<f64> = d.iter().map(|r| r.0[6 + j]).collect();
                        if v.is_empty() { break; }
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let under = d.iter().filter(|r| r.0[j] > r.0[6 + j]).count();
                        // the error where the fast pairs' non-orthogonal part is large against where it is small
                        let big: Vec<f64> = d.iter().filter(|r| r.1[2].max(r.1[3]) > 1e-3).map(|r| r.0[j]).collect();
                        let bmax = big.iter().fold(0.0f64, |a, b| a.max(*b));
                        eprintln!("LIMF   closed at fixed m {mm}: kick rel vs RK4 median {:.2e}, 99% {:.2e}, max {:.2e}; estimate median {:.2e}, max {:.2e}; error above estimate {under} of {}; pieces with eps(kappa>=4) > 1e-3: {} (their max {bmax:.2e})", v[v.len() / 2], v[(v.len() * 99) / 100], v[v.len() - 1], w[w.len() / 2], w[w.len() - 1], v.len(), big.len());
                    }
                });
            }
            eprintln!("LIMF   one-pass diffusion against noise::diffusion (when checked): C {:.1e}, drift {:.1e}", oc.0, oc.1);
            eprintln!("LIMF   warm-start rounds 0..7 and fallbacks: {:?}", crate::step::warm_rounds());
            eprintln!("LIMF   switches in effect: NFAST {} GFAST {} FUSED {} GCHECK {} FIX35 {} FIXN {} EIG2 {} REM {} FASTABS {} FPART {} LEAN {} ONE {} K8 {} I8 {} DFLAT {} CEXP2 {} FFAST {} PFAST {} FCHECK {} RULE2 {} LEGC {} STORE2 {} EIGF {} UFAST {} UCHECK {} LANECAP {}; flat gather against the loop (when checked): {:.1e}", motion_model::limit_a_counters::NODE_FAST.load(Relaxed), crate::photon::GATHER_FAST.load(Relaxed), crate::photon::FUSED.load(Relaxed), crate::photon::GATHER_CHECK.load(Relaxed), crate::limit_f::FIX35.load(Relaxed), crate::limit_f::FIXN.load(Relaxed), crate::limit_f::EIG_TWO.load(Relaxed), crate::step::REMAINDER.load(Relaxed), crate::limit_f::FAST_ABS.load(Relaxed), crate::limit_f::FILON_PARTIAL.load(Relaxed), motion_model::limit_a_counters::LEAN_NODE.load(Relaxed), crate::step::ONE_PASS.load(Relaxed), motion_model::limit_a_counters::LEAN_K8.load(Relaxed), motion_model::limit_a_counters::LEAN_I8.load(Relaxed), motion_model::limit_a_counters::DIRECT_FLAT.load(Relaxed), crate::limit_f::CEXP2.load(Relaxed), crate::limit_f::FFAST.load(Relaxed), crate::limit_f::PFAST.load(Relaxed), crate::limit_f::FCHECK.load(Relaxed), crate::limit_f::RULE2.load(Relaxed), crate::limit_f::LEGC.load(Relaxed), crate::limit_f::STORE2.load(Relaxed), crate::limit_f::EIGF.load(Relaxed), crate::photon::UFAST.load(Relaxed), crate::photon::UCHECK.load(Relaxed), crate::limit_f::LANECAP.load(Relaxed), crate::photon::GATHER_DIFF.with(|c| c.get()));
            let q = crate::limit_f::KSTAT.with(|c| c.get());
            let c = q[0].max(1) as f64;
            eprintln!("LIMF   kernel calls {:.3} a step ({} on a reused decomposition); per call: nodes {:.1}, rule points {:.1}, pairs {:.1}, kept on the nodes {:.1}, Filon {:.1} ({:.1} with own weights), slots {:.2}; sub-sections (us a step): y+amp {:.2}, norms+gmax+sig {:.2}, kept loop {:.2}, cap {:.2}, rule+times {:.2}, Filon weights {:.2}, Filon sums {:.2}", c / st, q[8], q[1] as f64 / c, q[2] as f64 / c, q[3] as f64 / c, q[4] as f64 / c, q[5] as f64 / c, q[6] as f64 / c, q[7] as f64 / c, q[9] as f64 / st * 1e-3, q[10] as f64 / st * 1e-3, q[11] as f64 / st * 1e-3, q[12] as f64 / st * 1e-3, q[13] as f64 / st * 1e-3, q[14] as f64 / st * 1e-3, q[15] as f64 / st * 1e-3);
            eprintln!("LIMF   piece before a jump with Filon pairs: calls {:.3} a step; Gauss-branch points summed {:.0} a call; by-parts pairs {:.2} a call; ns: D tables {:.2}, Gauss q {:.2}, by-parts q {:.2}, node weights {:.2}, envelope sums {:.2} (us a step); Filon weights new vs old (when checked): kernel {:.1e}, prefix q {:.1e}", q[16] as f64 / st, q[17] as f64 / q[16].max(1) as f64, q[23] as f64 / q[16].max(1) as f64, q[18] as f64 / st * 1e-3, q[19] as f64 / st * 1e-3, q[20] as f64 / st * 1e-3, q[21] as f64 / st * 1e-3, q[22] as f64 / st * 1e-3, crate::limit_f::FCHK.with(|c| c.get())[0], crate::limit_f::FCHK.with(|c| c.get())[1]);
            eprintln!("LIMF   cap search: pointer vs table mismatches (when checked) {}; Legendre weight tables built {} ({:.3} a call)", q[24], q[25], q[25] as f64 / c);
            eprintln!("LIMF   kernel calls' own time (us a step): full {:.2} ({:.2} a call), on a reused decomposition {:.2} ({:.2} a call); diffusion fast pass against the old (when checked) {:.1e}", q[26] as f64 / st * 1e-3, q[26] as f64 * 1e-3 / (q[0] - q[8]).max(1) as f64, q[27] as f64 / st * 1e-3, q[27] as f64 * 1e-3 / q[8].max(1) as f64, crate::photon::UDIFF.with(|c| c.get()));
            if crate::limit_f::LANECAP.load(Relaxed) {
                lane_replay();
            }
            {
                let w = crate::limit_f::WSTAT.with(|c| c.get());
                if w[20] > 0 {
                    // ns per TSC tick from the walks' Instant time against their ticks (mode 1), else 1/4.48 GHz... printed raw too
                    let nspt = if w[22] > 0 && w[21] > 0 { w[21] as f64 / w[22] as f64 } else { 0.0 };
                    let names = ["prologue", "P", "rot+M+Om1", "small", "Om2 mat-vecs", "taylor", "z+x+ln", "node store", "rho", "slot sums", "kept+ends", "empty tick", "", "", "", "", "", "", "", "", "", "", "", "Om2 A build"];
                    let nodes = w[16].max(1) as f64;
                    eprintln!("LIMF   walk (TSC): ns/tick {:.4}; walks {:.3} a step, nodes {:.2} a step ({:.2} a walk); small {:.2} a node, Om2 nodes {}, weighted nodes {}", nspt, w[20] as f64 / st, w[16] as f64 / st, w[16] as f64 / w[20] as f64, w[17] as f64 / nodes, w[18], w[19]);
                    eprintln!("LIMF   walk (us a step): setup {:.3}, loop {:.3}, tail {:.3}; Instant total {:.3}", w[12] as f64 * nspt / st * 1e-3, w[13] as f64 * nspt / st * 1e-3, w[14] as f64 * nspt / st * 1e-3, w[21] as f64 / st * 1e-3);
                    eprintln!("LIMF   walk sections (ns a node): {}", names.iter().enumerate().filter(|(_, nm)| !nm.is_empty()).map(|(i, nm)| format!("{nm} {:.1}", w[i] as f64 * nspt / nodes)).collect::<Vec<_>>().join(", "));
                    eprintln!("LIMF   walk sections (ticks a node): {}", names.iter().enumerate().filter(|(_, nm)| !nm.is_empty()).map(|(i, nm)| format!("{nm} {:.1}", w[i] as f64 / nodes)).collect::<Vec<_>>().join(", "));
                }
            }
            {
                let d = crate::limit_f::WDIFF.with(|c| c.get());
                let cd = crate::limit_f::CEXPDIFF.with(|c| c.get());
                eprintln!("LIMF   CEXP3 against cexp_batch2 (when checked): values {}, largest relative difference {:.1e}", cd.1, cd.0);
                eprintln!("LIMF   WVEC {} WCHECK {}: calls checked {}, largest new vs old: y {:.1e}, sums {:.1e}, law {:.1e}, x ends {:.1e}, node ln {:.1e}, node count differs {}", crate::limit_f::WVEC.load(Relaxed), crate::limit_f::WCHECK.load(Relaxed), d[6], d[0], d[1], d[2], d[3], d[4], d[5]);
            }
            let ks = crate::step::kernel_sections();
            eprintln!("LIMF   kernel sections in the trajectories (us a step): {}", SECTIONS.iter().zip(ks.iter()).map(|(nm, ns)| format!("{nm} {:.2}", *ns as f64 / st * 1e-3)).collect::<Vec<_>>().join(", "));
            eprintln!("LIMF   kernel step parts (us a step): reference {:.2}, node {:.2}, prelude {:.2}, kernel {:.2}, kernel before jumps {:.2}, jumps+readings {:.2}, diffusion {:.2}, brownian {:.2}, end {:.2}; outside the step {:.2}", k[0] as f64 / st * 1e-3, k[1] as f64 / st * 1e-3, k[2] as f64 / st * 1e-3, k[3] as f64 / st * 1e-3, k[4] as f64 / st * 1e-3, k[5] as f64 / st * 1e-3, k[6] as f64 / st * 1e-3, k[7] as f64 / st * 1e-3, k[8] as f64 / st * 1e-3, k[9.min(9)] as f64 * 0.0);
            {
                let j = crate::step::JT.with(|c| c.get());
                let names = ["jump time", "readings' x", "middle's x", "readings' rows", "channels+emit", "loss", "remainder", "end readings"];
                let e = crate::photon::EDIFF.with(|c| c.get());
                eprintln!("LIMF   XAT0 {} UROW {}", crate::limit_f::XAT0.load(Relaxed), crate::photon::UROW.load(Relaxed));
                eprintln!("LIMF   fused emission (EFAST {}): checks {}, largest relative difference (recoil, absorbed, state) {:.1e}, sources chosen differently {}, fallbacks to emit {}", crate::photon::EFAST.load(Relaxed), e.0, e.1, e.2, e.3);
                eprintln!("LIMF   jumps+readings split (us a step [calls a step]): {}", names.iter().enumerate().map(|(i, nm)| format!("{nm} {:.2} [{:.3}]", j[i] as f64 / st * 1e-3, j[9 + i] as f64 / st)).collect::<Vec<_>>().join(", "));
            }
        }
        times.push((wall / steps_made as f64 * 1e6, steps_made, outs.iter().map(|o| o.jumps).sum::<u64>()));
        runs.push(outs);
    }
    crate::step::KERNEL_STEP.store(false, Relaxed);
    crate::brownian::SNAP.store(false, Relaxed);
    motion_model::limit_a_counters::LEAN_NODE.store(false, Relaxed);
    for (mode, (us, st, j)) in times.iter().enumerate() {
        let fates: Vec<String> = runs[mode].iter().filter(|o| !matches!(o.fate, Fate::Held)).map(|o| format!("{:?}", o.fate)).collect();
        if mode == 1 {
            eprintln!("LIMF   lean nodes made {} of {} steps (the rest the full path: reading steps, each piece's first node)", motion_model::limit_a_counters::LEAN_CALLS.load(Relaxed), times[1].1);
            eprintln!("LIMF   pieces after a jump by the walk's gaps: {}, back to a kernel: {}", crate::step::REM_USED.with(|c| c.get()), crate::step::REM_FALLBACK.with(|c| c.get()));
            crate::step::REMDIFF.with(|c| {
                let v = c.borrow();
                if !v.is_empty() {
                    let q = |f: &dyn Fn(&(f64, f64, f64, u8, f64)) -> f64, sel: &dyn Fn(&(f64, f64, f64, u8, f64)) -> bool| -> String {
                        let mut a: Vec<f64> = v.iter().filter(|e| sel(e)).map(f).collect();
                        if a.is_empty() { return "-".into(); }
                        a.sort_by(f64::total_cmp);
                        format!("n {} median {:.1e} p90 {:.1e} max {:.1e}", a.len(), a[a.len() / 2], a[a.len() * 9 / 10], a[a.len() - 1])
                    };
                    let all = |_: &(f64, f64, f64, u8, f64)| true;
                    eprintln!("LIMF   remainder against a second kernel: kick rel [{}], law abs [{}], x_end rel [{}]", q(&|e| e.0, &all), q(&|e| e.1, &all), q(&|e| e.2, &all));
                    let mut pts: Vec<u8> = v.iter().map(|e| e.3 >> 1).collect();
                    pts.sort();
                    pts.dedup();
                    for m in pts {
                        let sel = move |e: &(f64, f64, f64, u8, f64)| e.3 >> 1 == m;
                        eprintln!("LIMF     points {m}: kick rel [{}], law [{}], x_end [{}]", q(&|e| e.0, &sel), q(&|e| e.1, &sel), q(&|e| e.2, &sel));
                    }
                }
            });
            crate::step::RK4REC.with(|c| {
                let c = c.borrow();
                let st = |a: &mut Vec<f64>| -> String {
                    if a.is_empty() { return "-".into(); }
                    a.sort_by(f64::total_cmp);
                    format!("n {} p50 {:.1e} p90 {:.1e} max {:.1e}", a.len(), a[a.len() / 2], a[(a.len() * 9) / 10], a[a.len() - 1])
                };
                for kind in 0..2u8 {
                    for big in [false, true] {
                        for fil in [false, true] {
                            let sel: Vec<_> = c.1.iter().filter(|e| e.0 == kind && (e.3 > 1e-6) == big && (e.6 > 0) == fil).collect();
                            if sel.is_empty() { continue; }
                            let col = |f: &dyn Fn(&(u8, f64, f64, f64, f64, f64, u8, u8)) -> f64| { let mut v: Vec<f64> = sel.iter().map(|e| f(e)).collect(); st(&mut v) };
                            eprintln!("LIMF   RK4 third party: {} | {} | Filon {} | fast vs RK4 [{}] | rerun vs RK4 [{}] | fast vs rerun [{}] | RK4 n vs 2n [{}]", if kind == 0 { "partial weights [0, s*]" } else { "piece after the jump" }, if big { "fast vs rerun > 1e-6" } else { "sample 1/32" }, fil, col(&|e| e.1), col(&|e| e.2), col(&|e| e.3), col(&|e| e.4));
                        }
                    }
                }
                let mut w: Vec<_> = c.1.iter().filter(|e| e.0 == 1).collect();
                w.sort_by(|a, b| b.1.total_cmp(&a.1));
                for e in w.iter().take(4) {
                    eprintln!("LIMF     RK4 worst piece: fast {:.1e} rerun {:.1e} fast-rerun {:.1e} rk4 n/2n {:.1e} s*/len {:.3} Filon {} m {}", e.1, e.2, e.3, e.4, e.5, e.6, e.7);
                }
            });
            crate::step::REMX.with(|c| {
                let v = c.borrow();
                if v.is_empty() {
                    return;
                }
                let st = |a: &mut Vec<f64>| -> String {
                    if a.is_empty() { return "-".into(); }
                    a.sort_by(f64::total_cmp);
                    format!("n {} p50 {:.1e} p99 {:.1e} max {:.1e}", a.len(), a[a.len() / 2], a[(a.len() * 99) / 100], a[a.len() - 1])
                };
                let cls = |e: &(f64, f64, f64, u8, f64, f64, u8)| if e.3 == 0 { 0 } else if e.5 < 1.0 { 1 } else if e.4 >= 1.0 { 3 } else { 2 };
                let names = ["no Filon pairs", "Filon, all |κ| < m² (Gauss on the part)", "Filon, mixed", "Filon, all |κ| ≥ m² (by parts)"];
                let ub = [0.0, 0.1, 0.5, 0.9, 1.01];
                for c in 0..4 {
                    for b in 0..4 {
                        let sel: Vec<&(f64, f64, f64, u8, f64, f64, u8)> = v.iter().filter(|e| cls(e) == c && e.2 >= ub[b] && e.2 < ub[b + 1]).collect();
                        if sel.is_empty() { continue; }
                        let mut r: Vec<f64> = sel.iter().map(|e| e.0).collect();
                        let mut t: Vec<f64> = sel.iter().map(|e| e.1).collect();
                        let ms: Vec<u8> = sel.iter().map(|e| e.6).collect();
                        eprintln!("LIMF     remainder by kind and s*/len: {} | s*/len [{:.1}, {:.1}) | m {}..{} | kick rel to the piece [{}] | rel to the step [{}]", names[c], ub[b], ub[b + 1].min(1.0), ms.iter().min().unwrap(), ms.iter().max().unwrap(), st(&mut r), st(&mut t));
                    }
                }
                let mut w: Vec<&(f64, f64, f64, u8, f64, f64, u8)> = v.iter().collect();
                w.sort_by(|a, b| b.0.total_cmp(&a.0));
                for e in w.iter().take(6) {
                    eprintln!("LIMF     worst: kick rel {:.1e} (to the step {:.1e}), s*/len {:.3}, Filon pairs {}, |κ|/m² {:.2}..{:.2}, m {}", e.0, e.1, e.2, e.3, e.4, e.5, e.6);
                }
            });
            let dn = crate::photon::DIFF_NS.with(|c| c.get());
            eprintln!("LIMF   gathered diffusion: gather {:.2} us, the pass and the rest {:.2} us a call, {:.0} gathered values a call, {} calls", dn[0] as f64 / dn[2].max(1) as f64 * 1e-3, dn[1] as f64 / dn[2].max(1) as f64 * 1e-3, dn[3] as f64 / dn[2].max(1) as f64, dn[2]);
            let d2 = crate::photon::DIFF2.with(|c| c.get()); eprintln!("LIMF   diffusion AVX pass: list rebuilds {}, inside {:.2} us a call, before it {:.2} us a call ({} calls)", d2[0], d2[1] as f64 / d2[2].max(1) as f64 * 1e-3, d2[3] as f64 / d2[2].max(1) as f64 * 1e-3, d2[2]);
            let d3 = crate::photon::DIFF3.with(|c| c.get()); eprintln!("LIMF   diffusion AVX diagnostics: a second pass at once {:.2} us, an empty timed span {:.3} us ({} calls)", d3[0] as f64 / d3[2].max(1) as f64 * 1e-3, d3[1] as f64 / d3[2].max(1) as f64 * 1e-3, d3[2]);
            let d4 = crate::photon::DIFF4.with(|c| c.get()); eprintln!("LIMF   diffusion AVX parts: entries only {:.2} us, moments only {:.2} us", d4[0] as f64 / d3[2].max(1) as f64 * 1e-3, d4[1] as f64 / d3[2].max(1) as f64 * 1e-3);
            let sw = crate::limit_f::EIG_SWEEPS.with(|c| c.get());
            eprintln!("LIMF   QR sweeps (when counted): 3x3 blocks {}, 5x5 blocks {} over {} steps", sw[0], sw[2], times[1].1);
            let fs = crate::limit_f::FILON_SKIP.with(|c| c.get());
            eprintln!("LIMF   partial weights: calls without Filon pairs {}, with {}, of these skipped (|κ| below margin·m²) {}; checked against a kernel {}; Filon pairs by the Gauss rule on [−1, u] {}", (fs >> 32) & 0xffff, fs >> 48, fs & 0xffffffff, crate::step::PCOUNT.with(|c| c.get()), crate::limit_f::FILON_QUAD.with(|c| c.get()));
            let pd = crate::step::PDIFF.with(|c| c.get());
            eprintln!("LIMF   partial weights against a second kernel on [0, s*] (when checked): kick relative {:.2e}, absolute {:.2e}", pd.0, pd.1);
            let ms: Vec<u64> = motion_model::limit_a_counters::LEAN_MISS.iter().map(|c| c.load(Relaxed)).collect();
            eprintln!("LIMF   table nodes off the lean path: lifted {}, the piece's first {}, other {}; point (no-table) nodes and nodes outside the step not counted", ms[0], ms[1], ms[2]);
        }
        let dv = runs[mode].iter().fold((0.0, 0.0), |s, o| (s.0 + o.deviation.0, s.1 + o.deviation.1));
        eprintln!("LIMF   mode {mode}: the trajectories' node deviation (x_pop, x_T) accumulated, mean {:.3e}, {:.3e} us", dv.0 / runs[mode].len() as f64, dv.1 / runs[mode].len() as f64);
        eprintln!("LIMF traj {name} {}: {us:.2} us a step (whole trajectories, {st} steps, {j} jumps = {:.3} a step); not held: {fates:?}", if mode == 0 { "existing" } else { "kernel  " }, *j as f64 / *st as f64);
    }
    let stat = |v: &[f64]| -> (f64, f64) {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() as f64 - 1.0).max(1.0);
        (m, var)
    };
    for (ri, &t) in stops.iter().enumerate() {
        let take = |mode: usize, f: &dyn Fn(&Reading) -> f64| -> Vec<f64> { runs[mode].iter().filter_map(|o| o.readings.get(ri)).filter(|r| r.held).map(f).collect() };
        let held: Vec<usize> = (0..2).map(|m| runs[m].iter().filter(|o| o.readings.get(ri).map_or(false, |r| r.held)).count()).collect();
        let mut line = format!("LIMF   t {t:.1}: held {} / {}", held[0], held[1]);
        let mut zmax = 0.0f64;
        for (lab, f) in [("k0", Box::new(|r: &Reading| r.kappa[0]) as Box<dyn Fn(&Reading) -> f64>), ("k1", Box::new(|r: &Reading| r.kappa[1])), ("k2", Box::new(|r: &Reading| r.kappa[2])), ("row0", Box::new(|r: &Reading| r.rows[0])), ("row1", Box::new(|r: &Reading| r.rows[1])), ("row2", Box::new(|r: &Reading| r.rows[2]))] {
            let (a, b) = (take(0, &*f), take(1, &*f));
            if a.len() < 2 || b.len() < 2 {
                continue;
            }
            let ((ma, va), (mb, vb)) = (stat(&a), stat(&b));
            let z = (ma - mb) / (va / a.len() as f64 + vb / b.len() as f64).sqrt().max(1e-300);
            zmax = zmax.max(z.abs());
            // paired: the same trajectory in both modes
            let d: Vec<f64> = runs[0].iter().zip(&runs[1]).filter_map(|(x, y)| match (x.readings.get(ri), y.readings.get(ri)) {
                (Some(p), Some(q)) if p.held && q.held => Some(f(p) - f(q)),
                _ => None,
            }).collect();
            let dmax = d.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let dmed = {
                let mut s: Vec<f64> = d.iter().map(|x| x.abs()).collect();
                s.sort_by(f64::total_cmp);
                if s.is_empty() { 0.0 } else { s[s.len() / 2] }
            };
            line += &format!("; {lab}: mean {ma:.4} / {mb:.4}, var {va:.4} / {vb:.4}, z {z:.2}, paired |d| median {dmed:.1e} max {dmax:.1e}");
        }
        eprintln!("{line}; largest |z| {zmax:.2}");
    }
    let jumps: Vec<(u64, u64)> = runs[0].iter().zip(&runs[1]).map(|(a, b)| (a.jumps, b.jumps)).collect();
    let same = jumps.iter().filter(|(a, b)| a == b).count();
    eprintln!("LIMF   jumps a trajectory the same in both modes: {same} / {}; (existing, kernel): {:?}", jumps.len(), &jumps[..jumps.len().min(12)]);
}

/// Whole trajectories of the prototype step on several threads (LIMF_PAR = "1,6,16"): trajectory-steps a second per
/// thread count, the same trajectories split round-robin, against one thread.
#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_par() {
    use std::sync::atomic::Ordering::Relaxed;
    let name = std::env::var("LIMA_SCENE").unwrap_or_else(|_| "pgc3d".into());
    let tau = envf("LIMA_TAU", match name.as_str() { "tilt0" => 0.62, "tilt2" => 0.31, _ => 0.4741346189956611 });
    let ntraj = envf("LIMF_NTRAJ", 96.0) as u64;
    let (mut model, g, _) = scene(&name, tau);
    let steps = envf("LIMA_STEPS", 200.0);
    let end = steps * tau;
    let stops: Vec<f64> = (1..=4).map(|i| end * i as f64 / 4.0).collect();
    {
        let walks: Vec<motion_model::Walked> = (0..ntraj.min(24))
            .map(|id| {
                let start = Start { trajectory: 100 + id, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] };
                Trajectory { start, seed: 7, lattice: 2.0 * tau, end, spacing: end }.run(&model, tau, &stops, &Reads::default()).walked
            })
            .collect();
        let all = motion_model::Walked::reduce(walks.iter());
        model.buy(&all).unwrap();
    }
    let _ = crate::limit_f::RuleTable::shared(f64::from_bits(crate::step::KERNEL_TOL.load(Relaxed)));
        crate::step::KERNEL_STEP.store(true, Relaxed);
        crate::brownian::SNAP.store(true, Relaxed);
        motion_model::limit_a_counters::LEAN_NODE.store(true && envf("LIMF_LEAN", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_F32.store(true && envf("LIMF_LEANK", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::F64_KERNEL.store(envf("LIMF_KF32", 0.0) == 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_JMAX.store(true && envf("LIMF_JMAX", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_JK.store(true && envf("LIMF_JK", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_JUMP1.store(true && envf("LIMF_J1", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_M.store(if true { envf("LIMF_M", 0.0) as u64 } else { 0 }, Relaxed);
        crate::step::ONE_PASS.store(if true { envf("LIMF_ONE", 0.0) as u8 } else { 0 }, Relaxed);
        crate::step::REUSE.store(true && envf("LIMF_REUSE", 0.0) > 0.0, Relaxed);
        crate::reference::REF_STACK.store(true && envf("LIMF_REFSTACK", 0.0) > 0.0, Relaxed);
        crate::step::PARTIAL.store(true && envf("LIMF_PARTIAL", 0.0) > 0.0, Relaxed);
        crate::step::REMAINDER.store(true && envf("LIMF_REM", 0.0) > 0.0, Relaxed);
        crate::step::PCHECK.store(true && envf("LIMF_PCHECK", 0.0) > 0.0, Relaxed);
        crate::step::REMOLD.store(envf("LIMF_REMOLD", 0.0) > 0.0, Relaxed);
        crate::limit_f::REM_GATE.store(envf("LIMF_REMGATE", 0.0) > 0.0, Relaxed);
        crate::limit_f::EIG_FIXED.store(true && envf("LIMF_EIGFIX", 0.0) > 0.0, Relaxed);
        crate::limit_f::FILON_PARTIAL.store(true && envf("LIMF_FPART", 0.0) > 0.0, Relaxed);
        crate::limit_f::FAST_ABS.store(true && envf("LIMF_FASTABS", 0.0) > 0.0, Relaxed);
        crate::limit_f::EIG_COUNT.store(true && envf("LIMF_EIGCOUNT", 0.0) > 0.0, Relaxed);
        crate::step::KEEPRULE.store(true && envf("LIMF_KEEPRULE", 0.0) > 0.0, Relaxed);
        crate::step::REMCHK.store(true && envf("LIMF_REMCHK", 0.0) > 0.0, Relaxed);
        crate::limit_f::FIX35.store(envf("LIMF_FIX35", 0.0) > 0.0, Relaxed);
        crate::limit_f::FIXN.store(envf("LIMF_FIXN", 0.0) > 0.0, Relaxed);
        crate::limit_f::CEXP2.store(envf("LIMF_CEXP2", 0.0) > 0.0, Relaxed);
        crate::limit_f::FFAST.store(envf("LIMF_FFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::PFAST.store(envf("LIMF_PFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::RULE2.store(envf("LIMF_RULE2", 0.0) > 0.0, Relaxed);
        crate::limit_f::LEGC.store(envf("LIMF_LEGC", 0.0) > 0.0, Relaxed);
        crate::limit_f::STORE2.store(envf("LIMF_STORE2", 0.0) > 0.0, Relaxed);
        crate::limit_f::EIGF.store(envf("LIMF_EIGF", 0.0) as u64, Relaxed);
        crate::photon::UFAST.store(envf("LIMF_UFAST", 0.0) > 0.0, Relaxed);
        crate::photon::EFAST.store(envf("LIMF_EFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::XAT0.store(envf("LIMF_XAT0", 0.0) > 0.0, Relaxed);
        crate::limit_f_closed::QFAST.store(envf("LIMF_QFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::WVEC.store(envf("LIMF_WVEC", 0.0) > 0.0, Relaxed);
        crate::limit_f::WFUSE.store(envf("LIMF_WFUSE", 0.0) > 0.0, Relaxed);
        crate::limit_f::CEXP3.store(envf("LIMF_CEXP3", 0.0) > 0.0, Relaxed);
        crate::limit_f_closed::CVEC.store(envf("LIMF_CVEC", 0.0) > 0.0, Relaxed);
        eprintln!("LIMF   par switches: EFAST {} XAT0 {} QFAST {} WVEC {} WFUSE {} CEXP3 {} CVEC {}", crate::photon::EFAST.load(Relaxed), crate::limit_f::XAT0.load(Relaxed), crate::limit_f_closed::QFAST.load(Relaxed), crate::limit_f::WVEC.load(Relaxed), crate::limit_f::WFUSE.load(Relaxed), crate::limit_f::CEXP3.load(Relaxed), crate::limit_f_closed::CVEC.load(Relaxed));
        crate::step::CLOSED.store(envf("LIMF_CLOSED", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::NODE_FAST.store(envf("LIMF_NFAST", 0.0) as u64, Relaxed);
        motion_model::limit_a_counters::JDIRECT.store(envf("LIMF_JDIRECT", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_K8.store(envf("LIMF_K8", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_I8.store(envf("LIMF_I8", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::DIRECT_FLAT.store(envf("LIMF_DFLAT", 0.0) > 0.0, Relaxed);
        crate::photon::GATHER_FAST.store(envf("LIMF_GFAST", 0.0) > 0.0, Relaxed);
        crate::photon::FUSED.store(envf("LIMF_GFAST", 0.0) > 1.0, Relaxed);
        eprintln!("LIMF   par switches in effect: CLOSED {} K8 {} DFLAT {} FIX35 {} FIXN {} NFAST {} GFAST {} FUSED {} REM {} FPART {} FASTABS {} LEAN {}", crate::step::CLOSED.load(Relaxed), motion_model::limit_a_counters::LEAN_K8.load(Relaxed), motion_model::limit_a_counters::DIRECT_FLAT.load(Relaxed), crate::limit_f::FIX35.load(Relaxed), crate::limit_f::FIXN.load(Relaxed), motion_model::limit_a_counters::NODE_FAST.load(Relaxed), crate::photon::GATHER_FAST.load(Relaxed), crate::photon::FUSED.load(Relaxed), crate::step::REMAINDER.load(Relaxed), crate::limit_f::FILON_PARTIAL.load(Relaxed), crate::limit_f::FAST_ABS.load(Relaxed), motion_model::limit_a_counters::LEAN_NODE.load(Relaxed));

    let mode = std::env::var("LIMF_PARMODE").unwrap_or_else(|_| "kernel".into());
    if mode == "existing" {
        crate::step::KERNEL_STEP.store(false, Relaxed);
        motion_model::limit_a_counters::LEAN_NODE.store(false, Relaxed);
    }
    let list = std::env::var("LIMF_PAR").unwrap_or_else(|_| "1,6,16".into());
    let mut one = 0.0;
    for th in list.split(',').map(|v| v.parse::<usize>().unwrap()) {
        let model = &model;
        let stops = &stops;
        let t0 = std::time::Instant::now();
        let next = std::sync::atomic::AtomicU64::new(0);
        let next = &next;
        let made: u64 = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..th)
                .map(|_| {
                    sc.spawn(move || {
                        let mut st = 0u64;
                        loop {
                            // the next trajectory to whichever thread is free (the cores are not alike)
                            let id = next.fetch_add(1, Relaxed);
                            if id >= ntraj {
                                break;
                            }
                            let start = Start { trajectory: 100 + id, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] };
                            st += Trajectory { start, seed: 7, lattice: 2.0 * tau, end, spacing: end }.run(model, tau, stops, &Reads::default()).steps;
                        }
                        st
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        let rate = made as f64 / t0.elapsed().as_secs_f64();
        if th == 1 {
            one = rate;
        }
        eprintln!("LIMF par {name} {mode}: {th} threads, {ntraj} trajectories, {made} steps: {:.0} trajectory-steps a second ({:.2} us a step a thread){}", rate, th as f64 / rate * 1e6, if one > 0.0 { format!(", {:.2}x one thread", rate / one) } else { String::new() });
    }
}

#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_cfg() {
    eprintln!("LIMF cfg: avx2 {}, fma {}, sse4.1 {}, avx512f {}", cfg!(target_feature = "avx2"), cfg!(target_feature = "fma"), cfg!(target_feature = "sse4.1"), cfg!(target_feature = "avx512f"));
}

/// The explicit chain model (G plus the atom's first LIMF_CHAIN clusters; 9 states with one) on tilt2 / tilt0: the
/// 16-state kernel with the three nodes' quadratic couplings and the Lagrange-weighted sums, against RK4 (the same
/// generator, 40 000 steps) and against the existing `Step::attempt` on the no-jump steps.
#[test]
#[ignore = "limit study F: run by name"]
fn limit_f9() {
    use crate::limit_f16::{Kernel as K16, StepIn as In16};
    use crate::step::Context;
    let name = std::env::var("LIMA_SCENE").unwrap_or_else(|_| "tilt2".into());
    let file = match name.as_str() {
        "tilt0" => "PGC1D_TILT_0.json",
        "tilt2" => "PGC1D_TILT_2.json",
        _ => "PGC3D_1ms.json",
    };
    let chain = envf("LIMF_CHAIN", 1.0) as usize;
    let tau = envf("LIMA_TAU", match name.as_str() { "tilt0" => 0.62, _ => 0.31 });
    let steps = envf("LIMA_STEPS", 120.0);
    let tol = envf("LIMA_TOL", 1e-8);
    let request = native(file);
    let atom = Arc::new(Atom::of(&request).unwrap().0);
    let scene = Arc::new(Scene::of(&request, &atom).unwrap().0);
    let tweezer = Arc::new(Tweezer::of(scene.clone(), atom.clone()).unwrap().0);
    let g = (0..GROUND).max_by(|&a, &b| request.initial_density[(a, a)].re.total_cmp(&request.initial_density[(b, b)].re)).unwrap();
    let mut states: Vec<usize> = (0..GROUND).collect();
    for c in atom.clusters.iter().take(chain) {
        states.extend(&c.states);
    }
    states.sort();
    states.dedup();
    let end = steps * tau;
    let (mut model, _) = Model::build(scene, atom, tweezer, Retained { states }, None, end + 1.0, &|_, _| 0.0).unwrap();
    // LIMIT_S part 2: the start's κ from LIMS_K ("kx,ky,kz", a hot atom's), else the cold one
    let k0: [f64; 3] = std::env::var("LIMS_K").ok().map(|v| { let x: Vec<f64> = v.split(',').map(|t| t.parse().unwrap()).collect(); [x[0], x[1], x[2]] }).unwrap_or([1.0, -1.0, 0.5]);
    let start = Start { trajectory: 3, state: g, r: [0.05, 0.0, 0.0], kappa: k0 };
    let first = Trajectory { start: start.clone(), seed: 1, lattice: 2.0 * tau, end, spacing: 1.0 }.run(&model, tau, &[end], &Reads::default());
    model.buy(&first.walked).unwrap();
    let every = Trajectory { start, seed: 1, lattice: 2.0 * tau, end, spacing: tau }.run(&model, tau, &[end], &Reads::default());
    let all: Vec<State> = every.checkpoints.iter().map(|c| c.state_of().clone()).collect();
    let pick_n = envf("LIMA_PICK", 8.0) as usize;
    let pick: Vec<State> = (0..pick_n).map(|i| all[1 + (i * (all.len() - 1)) / pick_n].clone()).collect();
    let ctx = Context::of(&model, 1, 3, g);
    let hm = model.scene().hbar_over_mass();
    let n = model.retained().states.len();
    eprintln!("LIMF9 scene {name} chain {chain}: n {n} explicit {} blocks {:?}", ctx.explicit, ctx.blocks.iter().map(|b| b.len()).collect::<Vec<_>>());
    let nonzero = |m: &[C64]| m.iter().any(|z| *z != C64::ZERO);
    crate::limit_f16::DRESS9.store(envf("LIMF_DRESS9", 0.0) > 0.0, std::sync::atomic::Ordering::Relaxed);
    crate::limit_f16::DRESS9_NEG.store(envf("LIMF_DRESS9", 0.0) as u64 & 2 != 0, std::sync::atomic::Ordering::Relaxed);
    crate::limit_f16::DRESS9_EXACT.store(envf("LIMF_DRESS9", 0.0) as u64 & 4 != 0, std::sync::atomic::Ordering::Relaxed);
    crate::limit_f16::DRESS9_ALL.store(envf("LIMF_DRESS9", 0.0) as u64 & 8 != 0, std::sync::atomic::Ordering::Relaxed);
    eprintln!("LIMF9   switches in effect: DRESS9 {} POINTS9 {} TAYLOR9 {}", crate::limit_f16::DRESS9.load(std::sync::atomic::Ordering::Relaxed), envf("LIMF_POINTS9", 0.0), envf("LIMF_TAYLOR9", 3.0));
    let mut kern = K16::default();
    kern.taylor = envf("LIMF_TAYLOR9", 3.0) as usize;
    kern.magnus2 = true;
    kern.force_points = envf("LIMF_POINTS9", 0.0) as usize;
    crate::limit_f16::WALK_CTL.store(envf("LIMS_WALK", 0.0) > 0.0, std::sync::atomic::Ordering::Relaxed);
    // LIMIT_S part 4: the pair rules (LIMS_KEEPALL, LIMS_AMP) and the start state a pure state (LIMS_X0 = its index: a
    // jump's landing, every other component zero)
    crate::limit_f16::KEEP_ALL.store(envf("LIMS_KEEPALL", 0.0) > 0.0, std::sync::atomic::Ordering::Relaxed);
    crate::limit_f16::AMP_BOUND.store(envf("LIMS_AMP", 0.0) > 0.0, std::sync::atomic::Ordering::Relaxed);
    let pure: Option<usize> = std::env::var("LIMS_X0").ok().and_then(|v| v.parse().ok());
    let mut worst_ratio = 0.0f64;
    let (mut e_kick, mut e_law, mut e_x) = (0.0f64, 0.0f64, 0.0f64);
    let (mut ex_psi, mut ker_psi, mut ex_law, mut compared) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let (mut t_sum, mut pts, mut ex_time) = (0.0f64, 0usize, 0.0f64);
    for st in &pick {
        let half = 0.5 * tau;
        let tm = st.t + half;
        let (reference, (rh, kh), _) = crate::reference::Reference::at(&|p| ctx.potential(p), &st.r, &st.kappa, half, hm).unwrap();
        let mid = model.node(rh, kh, tm, motion_model::Making::default()).unwrap();
        let slots = mid.beats().len();
        let beats: Vec<f64> = mid.beats().iter().map(|b| b.value).collect();
        let at_middle: Vec<C64> = beats.iter().map(|b| C64::cis(-b * tm)).collect();
        let norm0: f64 = st.psi.iter().map(|c| c.norm_sqr()).sum();
        let rg = reference.force_at(&rh);
        let mut kp = kh;
        for i in 0..3 {
            let mut f = 0.0;
            for k in 0..slots {
                f += (at_middle[k] * ctx.pattern.form(mid.gradient(i, k), &st.psi)).re;
            }
            kp[i] = kh[i] + 0.5 * tau * (-f / norm0 + rg[i]);
        }
        let v: [f64; 3] = std::array::from_fn(|a| hm * kp[a]);
        let d: Vec<f64> = ctx.waves.iter().map(|k| k[0] * v[0] + k[1] * v[1] + k[2] * v[2]).collect();
        let nu: Vec<f64> = (0..slots).map(|k| beats[k] - ctx.beats.get(k).map_or(0.0, |(c, _)| model.scene().doppler(c, &kp) - model.scene().doppler(c, &[0.0; 3]))).collect();
        let minus = model.node(std::array::from_fn(|a| rh[a] - v[a] * half), kh, st.t, motion_model::Making::default()).unwrap();
        let plus = model.node(std::array::from_fn(|a| rh[a] + v[a] * half), kh, st.t + tau, motion_model::Making::default()).unwrap();
        let nodes = [&*minus, &*mid, &*plus];
        let x0: Vec<C64> = st.psi.iter().zip(&d).map(|(c, dd)| *c * C64::cis(dd * tau * 0.5)).collect();
        let x0: Vec<C64> = match pure { Some(g) => (0..n).map(|p| if p == g { C64::real(1.0) } else { C64::ZERO }).collect(), None => x0 };
        let mut g0: Vec<C64> = mid.generator(0).to_vec();
        for s in 0..n {
            g0[s * n + s] += C64::real(d[s]);
        }
        let active: Vec<usize> = (0..slots).filter(|&k| nodes.iter().any(|nd| nonzero(nd.generator(k)) || (0..3).any(|i| nonzero(nd.gradient(i, k))))).collect();
        // per active slot the quadratic in t (s = t/τ − ½): a₀ = c₀ − c₁/2 + c₂/4, a₁ = (c₁ − c₂)/τ, a₂ = c₂/τ²
        let mut polys: Vec<[Vec<C64>; 3]> = Vec::new();
        let mut meta: Vec<(f64, C64)> = Vec::new();
        for &k in &active {
            let (gm, gc, gp) = (minus.generator(k), mid.generator(k), plus.generator(k));
            let c1: Vec<C64> = (0..n * n).map(|e| gp[e] - gm[e]).collect();
            let c2: Vec<C64> = (0..n * n).map(|e| (gp[e] + gm[e] - gc[e].scale(2.0)).scale(2.0)).collect();
            let c0: Vec<C64> = if k == 0 { vec![C64::ZERO; n * n] } else { gc.to_vec() };
            let a0: Vec<C64> = (0..n * n).map(|e| c0[e] - c1[e].scale(0.5) + c2[e].scale(0.25)).collect();
            let a1: Vec<C64> = (0..n * n).map(|e| (c1[e] - c2[e]).scale(1.0 / tau)).collect();
            let a2: Vec<C64> = (0..n * n).map(|e| c2[e].scale(1.0 / (tau * tau))).collect();
            polys.push([a0, a1, a2]);
            meta.push((nu[k], at_middle[k] * C64::cis(nu[k] * tau * 0.5)));
        }
        let gk: Vec<([Option<&[C64]>; 3], f64, C64)> = polys
            .iter()
            .zip(&meta)
            .map(|(p, &(nk, pk))| {
                fn o(m: &[C64]) -> Option<&[C64]> {
                    if m.iter().any(|z| *z != C64::ZERO) { Some(m) } else { None }
                }
                ([o(&p[0]), o(&p[1]), o(&p[2])], nk, pk)
            })
            .collect();
        if envf("LIMF_XB", 0.0) > 0.0 {
            // LIMIT F round 24: the elements across G_0's blocks (the kernel keeps no pair across blocks)
            let mut of = vec![0usize; n];
            for (bi, b) in ctx.blocks.iter().enumerate() {
                for &p in b {
                    of[p] = bi;
                }
            }
            let cross = |m: &[C64]| (0..n * n).filter(|e| of[e / n] != of[e % n]).map(|e| m[e].abs()).fold(0.0, f64::max);
            let inside = |m: &[C64]| (0..n * n).filter(|e| of[e / n] == of[e % n] && e / n != e % n).map(|e| m[e].abs()).fold(0.0, f64::max);
            let gx = cross(&g0);
            let px: Vec<String> = active.iter().enumerate().map(|(ai, &k)| format!("slot {k}: {:.1e}/{:.1e} {:.1e}/{:.1e} {:.1e}/{:.1e}", cross(&polys[ai][0]), inside(&polys[ai][0]), cross(&polys[ai][1]) * tau, inside(&polys[ai][1]) * tau, cross(&polys[ai][2]) * tau * tau, inside(&polys[ai][2]) * tau * tau)).collect();
            let gr: Vec<String> = (0..3).map(|i| { let mut c = 0.0f64; let mut w = 0.0f64; for &k in &active { c = c.max(cross(mid.gradient(i, k))); w = w.max(inside(mid.gradient(i, k))); } format!("{c:.1e}/{w:.1e}") }).collect();
            eprintln!("LIMF9   across the blocks (largest |element|, across/inside, rad/us; the parts a1, a2 times tau, tau^2): G_0 {gx:.1e}; {}; the gradients {}", px.join("; "), gr.join(" "));
        }
        if envf("LIMF_GW", 0.0) > 0.0 {
            // LIMIT F round 24: the couplings in G_0's eigenbasis per block, |c| (a0's element; slot 0's a1·τ and a2·τ²)
            // against the pair's rotation |ω| = |Re(λ_a − λ_b) − ν_k|, the largest |c|/|ω| by |ω| band
            let mut bands = [0.0f64; 4]; // |ω| < 50, 50..500, 500..1200, ≥ 1200 rad/µs
            let mut most_c = [0.0f64; 4];
            for blk in ctx.blocks.iter().filter(|b| b.len() > 1) {
                let m = blk.len();
                let mut a = vec![C64::ZERO; m * m];
                for (r, &p) in blk.iter().enumerate() {
                    for (c, &q) in blk.iter().enumerate() {
                        a[r * m + c] = g0[p * n + q];
                    }
                }
                let (mut lam, mut v, mut w) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                crate::limit_f::eig_small(&a, m, &mut lam, &mut v, &mut w).unwrap();
                for (ai, &k) in active.iter().enumerate() {
                    let nu_k = if k == 0 { 0.0 } else { meta[ai].0 };
                    for (which, scale) in [(0usize, 1.0), (1, tau), (2, tau * tau)] {
                        if k > 0 && which > 0 || k == 0 && which == 0 {
                            continue;
                        }
                        let gm = &polys[ai][which];
                        // ĝ = W G V on the block
                        for ra in 0..m {
                            for cb in 0..m {
                                if ra == cb {
                                    continue;
                                }
                                let mut acc = C64::ZERO;
                                for r in 0..m {
                                    for c in 0..m {
                                        acc += w[ra * m + r] * gm[blk[r] * n + blk[c]] * v[c * m + cb];
                                    }
                                }
                                let cabs = acc.abs() * scale;
                                let om = ((lam[ra] - lam[cb]).re - nu_k).abs();
                                let band = if om < 50.0 { 0 } else if om < 500.0 { 1 } else if om < 1200.0 { 2 } else { 3 };
                                if om > 0.0 {
                                    bands[band] = bands[band].max(cabs / om);
                                }
                                most_c[band] = most_c[band].max(cabs);
                            }
                        }
                    }
                }
            }
            eprintln!("LIMF9   couplings by |ω| band (<50, 50-500, 500-1200, >=1200 rad/us): max |c|/|ω| {:.2e} {:.2e} {:.2e} {:.2e}; max |c| {:.2e} {:.2e} {:.2e} {:.2e} rad/us", bands[0], bands[1], bands[2], bands[3], most_c[0], most_c[1], most_c[2], most_c[3]);
        }
        if envf("LIMS_INTERP", 0.0) > 0.0 {
            // LIMIT_S part 3: the model's generator along the step's straight path against the kernel's quadratic
            // through the three nodes, at s = t/τ − ½ in {±1/4, ±3/8}: the largest element difference per slot, and
            // Σ_slots max|ΔG|·τ (rad, a bound on the state error a step's interpolation can make)
            let (mut worst, mut scale_g) = (0.0f64, 0.0f64);
            for &s in &[-0.375f64, -0.25, 0.25, 0.375] {
                let at = model.node(std::array::from_fn(|a| rh[a] + v[a] * s * tau), kh, tm + s * tau, motion_model::Making::default()).unwrap();
                let mut sum = 0.0;
                for &k in &active {
                    let (gm, gc, gp, gt) = (minus.generator(k), mid.generator(k), plus.generator(k), at.generator(k));
                    let mut most = 0.0f64;
                    for e in 0..n * n {
                        let c1 = gp[e] - gm[e];
                        let c2 = (gp[e] + gm[e] - gc[e].scale(2.0)).scale(2.0);
                        let q = gc[e] + c1.scale(s) + c2.scale(s * s);
                        most = most.max((gt[e] - q).abs());
                        scale_g = scale_g.max(gc[e].abs());
                    }
                    sum += most;
                }
                worst = worst.max(sum);
            }
            eprintln!("LIMS3 interp |kappa| {:.0} |v|tau {:.3} um: sum over slots of max|dG| {:.3e} rad/us (largest |G| element {:.1e}), times tau {:.3e} rad", st.kappa.iter().map(|k| k * k).sum::<f64>().sqrt(), (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() * tau, worst, scale_g, worst * tau);
            let est = crate::step::interp_bound(&nodes, slots, &v, tau);
            eprintln!("LIMS4 interp |kappa| {:.0}: truth {:.3e} rad, Hermite estimate {:.3e} rad, truth/estimate {:.2e}", st.kappa.iter().map(|k| k * k).sum::<f64>().sqrt(), worst * tau, est, worst * tau / est.max(1e-300));
        }
        let sum_slots: Vec<usize> = std::iter::once(0).chain(active.iter().copied().filter(|&k| k > 0)).collect();
        let mut sums: Vec<(f64, C64, Option<usize>)> = Vec::new();
        let mut grads: Vec<[&[C64]; 3]> = Vec::new();
        for &k in &sum_slots {
            for j in 0..3 {
                sums.push((nu[k], at_middle[k] * C64::cis(nu[k] * tau * 0.5), Some(j)));
                grads.push([nodes[j].gradient(0, k), nodes[j].gradient(1, k), nodes[j].gradient(2, k)]);
            }
        }
        let inp = In16 { n, blocks: &ctx.blocks, g0: &g0, gk: gk.clone(), sums: sums.clone(), lag: (-0.5, tau), grads: grads.clone(), tau, x0: &x0, tol, cap: std::env::var("LIMA_CAP").ok().map(|v| v.parse::<f64>().unwrap()), kick_scale: None };
        kern.run(&inp);
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                kern.run(&inp);
            }
            best = best.min(t0.elapsed().as_secs_f64() / 10.0 * 1e6);
        }
        t_sum += best;
        // LIMIT F round 24 (LIMF_B9): the fast couplings (|Re ω| ≥ LIMF_B9W rad/µs in G_0's eigenbasis, ω_ab = λ_a − λ_b
        // − ν_k) taken out of the slots, their secular second-order term B = −Σ_c f_ac f_cb/ω_cb (pairs of slots whose
        // ν cancel, |Re(ω_ac + ω_cb)| < 50) added to G_0 once a step; the rest of the second order bounded
        let b9 = envf("LIMF_B9", 0.0) > 0.0;
        let wcut = envf("LIMF_B9W", 1200.0);
        let mut g0m = g0.clone();
        let mut polysm = polys.clone();
        let (mut b_size, mut b_rest, mut f_most) = (0.0f64, 0.0f64, 0.0f64);
        if b9 {
            for blk in ctx.blocks.iter().filter(|b| b.len() > 1) {
                let m = blk.len();
                let mut a = vec![C64::ZERO; m * m];
                for (r, &pp) in blk.iter().enumerate() {
                    for (c, &qq) in blk.iter().enumerate() {
                        a[r * m + c] = g0[pp * n + qq];
                    }
                }
                let (mut lam, mut v, mut w) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                crate::limit_f::eig_small(&a, m, &mut lam, &mut v, &mut w).unwrap();
                let hat = |gm: &[C64]| -> Vec<C64> {
                    let mut h = vec![C64::ZERO; m * m];
                    for ra in 0..m {
                        for cb in 0..m {
                            let mut acc = C64::ZERO;
                            for r in 0..m {
                                for c in 0..m {
                                    acc += w[ra * m + r] * gm[blk[r] * n + blk[c]] * v[c * m + cb];
                                }
                            }
                            h[ra * m + cb] = acc;
                        }
                    }
                    h
                };
                // per (slot, part) the fast elements in the eigenbasis
                let mut fast: Vec<[Vec<C64>; 3]> = Vec::new();
                for (ai, &k) in active.iter().enumerate() {
                    let nu_k = if k == 0 { 0.0 } else { meta[ai].0 };
                    let mut f3: [Vec<C64>; 3] = [vec![C64::ZERO; m * m], vec![C64::ZERO; m * m], vec![C64::ZERO; m * m]];
                    for which in 0..3 {
                        let h = hat(&polys[ai][which]);
                        for ra in 0..m {
                            for cb in 0..m {
                                let om = (lam[ra] - lam[cb]).re - nu_k;
                                if ra != cb && om.abs() >= wcut {
                                    f3[which][ra * m + cb] = h[ra * m + cb];
                                    f_most = f_most.max(h[ra * m + cb].abs() / om.abs());
                                }
                            }
                        }
                        // G_m = G − V F W on the block
                        for r in 0..m {
                            for c in 0..m {
                                let mut acc = C64::ZERO;
                                for ra in 0..m {
                                    for cb in 0..m {
                                        acc += v[r * m + ra] * f3[which][ra * m + cb] * w[cb * m + c];
                                    }
                                }
                                polysm[ai][which][blk[r] * n + blk[c]] -= acc;
                            }
                        }
                    }
                    fast.push(f3);
                }
                // B from the constant parts of the beating slots (k > 0)
                let mut bh = vec![C64::ZERO; m * m];
                for (ai, &k) in active.iter().enumerate().filter(|(_, &k)| k > 0) {
                    for (aj, &kk) in active.iter().enumerate().filter(|(_, &kk)| kk > 0) {
                        let (nu1, nu2) = (meta[ai].0, meta[aj].0);
                        let (p1, p2) = (meta[ai].1, meta[aj].1);
                        let _ = (k, kk);
                        for ra in 0..m {
                            for cc in 0..m {
                                let f1 = fast[ai][0][ra * m + cc];
                                if f1 == C64::ZERO {
                                    continue;
                                }
                                let w1 = lam[ra] - lam[cc] - C64::real(nu1);
                                for cb in 0..m {
                                    let f2 = fast[aj][0][cc * m + cb];
                                    if f2 == C64::ZERO {
                                        continue;
                                    }
                                    let w2 = lam[cc] - lam[cb] - C64::real(nu2);
                                    let term = -(f1 * p1) * (f2 * p2) / w2;
                                    if (nu1 + nu2).abs() < 1e-6 && (w1 + w2).re.abs() < 50.0 {
                                        bh[ra * m + cb] += term;
                                    } else {
                                        // not secular: its effect over the step bounded by |term|/|ω₁ + ω₂|
                                        b_rest = b_rest.max(term.abs() / (w1 + w2).re.abs().max(1e-300));
                                    }
                                }
                            }
                        }
                    }
                }
                b_size = b_size.max(bh.iter().map(|z| z.abs()).fold(0.0, f64::max));
                for r in 0..m {
                    for c in 0..m {
                        let mut acc = C64::ZERO;
                        for ra in 0..m {
                            for cb in 0..m {
                                acc += v[r * m + ra] * bh[ra * m + cb] * w[cb * m + c];
                            }
                        }
                        g0m[blk[r] * n + blk[c]] += acc;
                    }
                }
            }
        }
        let gkm: Vec<([Option<&[C64]>; 3], f64, C64)> = polysm
            .iter()
            .zip(&meta)
            .map(|(p, &(nk, pk))| {
                fn o(m: &[C64]) -> Option<&[C64]> {
                    if m.iter().any(|z| z.abs() > 1e-300) { Some(m) } else { None }
                }
                ([o(&p[0]), o(&p[1]), o(&p[2])], nk, pk)
            })
            .collect();
        let mut kern_b = K16::default();
        kern_b.taylor = 3;
        kern_b.magnus2 = true;
        let mut best_b = 0.0;
        if b9 {
            let inp_b = In16 { g0: &g0m, gk: gkm.clone(), sums: sums.clone(), grads: grads.clone(), ..inp };
            kern_b.run(&inp_b);
            best_b = f64::INFINITY;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..10 {
                    kern_b.run(&inp_b);
                }
                best_b = best_b.min(t0.elapsed().as_secs_f64() / 10.0 * 1e6);
            }
            eprintln!("LIMF9   B: fast |c|/|ω| up to {f_most:.1e}, |B| {b_size:.1e} rad/us, non-secular rest bounded by {b_rest:.1e}; kernel on G_0 + B without the fast couplings: points {}, Filon {}, {best_b:.0} us (the full kernel {best:.0} us)", kern_b.points, kern_b.filon.len());
        }
        eprintln!("LIMF9   state: points {}, bandwidth {:.1}, kept {}, Filon {}, small {}, booked {:.1e}, eigen spread {:.1}", kern.points, kern.bandwidth, kern.kept.len(), kern.filon.len(), kern.small.len(), kern.booked, kern.lam.iter().map(|l| l.re).fold(f64::MIN, f64::max) - kern.lam.iter().map(|l| l.re).fold(f64::MAX, f64::min));
        pts = pts.max(kern.points);
        // RK4 on the same generator (block centres out)
        let centre = kern.centre.clone();
        let nref = envf("LIMA_NREF", 40000.0) as usize;
        let dt = tau / nref as f64;
        let apply = |t: f64, x: &[C64], out: &mut [C64]| {
            for p in 0..n {
                let mut acc = C64::ZERO;
                for q in 0..n {
                    acc = acc.mul_add(g0[p * n + q], x[q]);
                }
                acc -= x[p].scale(centre[p]);
                for (pl, &(nk, pk)) in polys.iter().zip(&meta) {
                    let ph = pk * C64::cis(-nk * t);
                    let mut a2 = C64::ZERO;
                    for q in 0..n {
                        let m = pl[0][p * n + q] + pl[1][p * n + q].scale(t) + pl[2][p * n + q].scale(t * t);
                        a2 = a2.mul_add(m, x[q]);
                    }
                    acc += ph * a2;
                }
                out[p] = C64::new(acc.im, -acc.re);
            }
        };
        let lagw = |t: f64, j: usize| {
            let s = -0.5 + t / tau;
            [2.0 * s * s - s, 1.0 - 4.0 * s * s, 2.0 * s * s + s][j]
        };
        let mut x = x0.clone();
        let (mut k1, mut k2, mut k3, mut k4, mut yv) = (vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n]);
        let nq = sums.len();
        let mut sref = vec![C64::ZERO; nq * n * n];
        // LIMIT_S part 4 (LIMS_SCHK=f): ln N at s_c = f·τ by RK4, by the kernel's partial gap, by a kernel run to s_c
        let schk = envf("LIMS_SCHK", 0.0);
        let i_c = (schk * nref as f64).round() as usize;
        let mut ln_c = f64::NAN;
        for i in 0..=nref {
            let t = i as f64 * dt;
            let wt = if i == 0 || i == nref { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 } * dt / 3.0;
            let nr: f64 = x.iter().map(|c| c.norm_sqr()).sum();
            if schk > 0.0 && i == i_c {
                ln_c = (nr / norm0).ln();
            }
            for (q, &(nk, pk, j)) in sums.iter().enumerate() {
                let c = (pk * C64::cis(-nk * t)).scale(wt / nr * lagw(t, j.unwrap()));
                for a in 0..n {
                    for b in 0..n {
                        sref[q * n * n + a * n + b] += c * x[a] * x[b].conj();
                    }
                }
            }
            if i == nref {
                break;
            }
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
        }
        let law_ref = (x.iter().map(|c| c.norm_sqr()).sum::<f64>() / norm0).ln();
        let mut kick_ref = [0.0f64; 3];
        if schk > 0.0 {
            let s_c = i_c as f64 * dt;
            let ia = kern.node_s.partition_point(|&q| q <= s_c).max(1) - 1;
            let gap = kern.ln_norm_at(&inp, ia, s_c, None);
            let inp_c = In16 { tau: s_c, gk: inp.gk.clone(), sums: inp.sums.clone(), grads: inp.grads.clone(), ..inp };
            let mut k2 = K16::default();
            k2.taylor = kern.taylor;
            k2.magnus2 = true;
            k2.run(&inp_c);
            eprintln!("LIMS4 schk s_c {s_c:.4e} (node {ia} at {:.4e}, next {:.4e}): ln N RK4 {ln_c:.6e}; partial gap {gap:.6e} (d {:.2e}); run to s_c {:.6e} (d {:.2e}, points {}); whole at tau {:.6e} vs RK4 {:.6e}", kern.node_s[ia], kern.node_s.get(ia + 1).copied().unwrap_or(f64::NAN), gap - ln_c, k2.law, k2.law - ln_c, k2.points, kern.law, law_ref);
        }
        for i in 0..3 {
            let mut f = 0.0;
            for q in 0..nq {
                let gm = grads[q][i];
                for p in 0..n {
                    for r in 0..n {
                        f += (gm[p * n + r] * sref[q * n * n + r * n + p]).re;
                    }
                }
            }
            kick_ref[i] = -f;
        }
        let kscale = kick_ref.iter().map(|x| x.abs()).fold(1e-300, f64::max);
        e_kick = e_kick.max((0..3).map(|i| (kern.kick[i] - kick_ref[i]).abs()).fold(0.0, f64::max) / kscale);
        if envf("LIMF_PAIR9", 0.0) > 0.0 {
            // per pair (eigen basis) its kick difference kernel − RK4: −Re Σ_q (V†∂_iG_q V)_ba (Ŝ^kern_ab − Ŝ^ref_ab),
            // Ŝ^ref = W S^ref W† (the RK4's lab sums taken to the kernel's eigen basis)
            let nn = n * n;
            let mut rows: Vec<(usize, usize, f64, bool, f64, f64, f64)> = Vec::new();
            let (mut tot_f, mut tot_r) = ([0.0f64; 3], [0.0f64; 3]);
            for &(a, b) in &kern.pairs {
                let (a, b) = (a as usize, b as usize);
                let mut df = [0.0f64; 3];
                let (mut sk_abs, mut sd_abs) = (0.0f64, 0.0f64);
                for q in 0..nq {
                    let mut sr = C64::ZERO;
                    for p in 0..n {
                        for r in 0..n {
                            sr += kern.w[a * n + p] * sref[q * nn + p * n + r] * kern.w[b * n + r].conj();
                        }
                    }
                    let sk = kern.sums[q * nn + a * n + b];
                    sk_abs = sk_abs.max(sr.abs());
                    sd_abs = sd_abs.max((sk - sr).abs());
                    for i in 0..3 {
                        let gm = grads[q][i];
                        let mut gba = C64::ZERO;
                        for p in 0..n {
                            for r in 0..n {
                                gba += kern.v[p * n + b].conj() * gm[p * n + r] * kern.v[r * n + a];
                            }
                        }
                        df[i] -= (gba * (sk - sr)).re;
                    }
                }
                let filon = kern.filon.iter().any(|&(x, y)| x as usize == a && y as usize == b);
                for i in 0..3 {
                    if filon { tot_f[i] += df[i] } else { tot_r[i] += df[i] }
                }
                let d = df.iter().map(|v| v.abs()).fold(0.0, f64::max) / kscale;
                rows.push((a, b, d, filon, (kern.lam[a] - kern.lam[b]).re, sd_abs / sk_abs.max(1e-300), sk_abs));
            }
            rows.sort_by(|x, y| y.2.total_cmp(&x.2));
            let tf = tot_f.iter().map(|v| v.abs()).fold(0.0, f64::max) / kscale;
            let tr = tot_r.iter().map(|v| v.abs()).fold(0.0, f64::max) / kscale;
            eprintln!("LIMF9   pairs: kick error (relative to |kick|) from the Filon pairs {tf:.2e}, from the rest {tr:.2e}; worst pairs (a, b, Δkick, Filon, Re(λa-λb), |ΔŜ|/|Ŝ|, |Ŝ|): {}", rows.iter().take(6).map(|r| format!("({}, {}, {:.1e}, {}, {:.1}, {:.1e}, {:.1e})", r.0, r.1, r.2, if r.3 { "F" } else { "-" }, r.4, r.5, r.6)).collect::<Vec<_>>().join(" "));
        }
        if b9 {
            let ek = (0..3).map(|i| (kern_b.kick[i] - kick_ref[i]).abs()).fold(0.0, f64::max) / kscale;
            let el = (kern_b.law - law_ref).abs();
            eprintln!("LIMF9   B against RK4 on the full model: kick rel {ek:.2e}, law abs {el:.2e} (the full kernel: kick {:.2e}, law {:.2e})", (0..3).map(|i| (kern.kick[i] - kick_ref[i]).abs()).fold(0.0, f64::max) / kscale, (kern.law - law_ref).abs());
            B9.with(|c| { let mut v = c.get(); v.0 = v.0.max(ek); v.1 = v.1.max(el); v.2 += best_b; v.3 += 1.0; c.set(v); });
        }
        e_law = e_law.max((kern.law - law_ref).abs());
        let xn = x.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        e_x = e_x.max((0..n).map(|p| (kern.x_end[p] - x[p]).abs()).fold(0.0, f64::max) / xn);
        {
            // LIMIT_S part 3: the walk's booked error (relative to the state) against RK4's x_end and law/2
            let ex1 = (0..n).map(|p| (kern.x_end[p] - x[p]).norm_sqr()).sum::<f64>().sqrt() / xn;
            let el1 = (kern.law - law_ref).abs();
            let truth = ex1.max(0.5 * el1);
            let booked = kern.walk_err.max(kern.booked.max(tol));
            worst_ratio = worst_ratio.max(truth / booked);
            eprintln!("LIMS3 lower |kappa| {:.0}: next-term estimate {:.2e}; truth/next {:.2e}", st.kappa.iter().map(|k| k * k).sum::<f64>().sqrt(), kern.walk_lower, truth / kern.walk_lower.max(kern.booked.max(tol)));
            eprintln!("LIMS3 walk |kappa| {:.0}: points {} gaps {} terms/gap {:.2} rmax {:.2e}; booked walk {:.2e} (with tol {:.2e}); RK4 x_end rel {:.2e} law {:.2e}; truth/booked {:.2e}", st.kappa.iter().map(|k| k * k).sum::<f64>().sqrt(), kern.points, kern.walk_gaps, kern.walk_terms as f64 / kern.walk_gaps.max(1) as f64, kern.walk_rmax, kern.walk_err, booked, ex1, el1, truth / booked);
        }
        // the existing step from the same state
        let mut ex = st.clone();
        let mut br = crate::brownian::Brownian::new(1, 3, 2.0 * tau);
        let t0 = std::time::Instant::now();
        let made = (Step { tau }).attempt(&ctx, &mut ex, &mut br, &[]);
        ex_time += t0.elapsed().as_secs_f64() * 1e6;
        if made.is_ok() && ex.jumps == st.jumps {
            let full: Vec<C64> = (0..n).map(|p| x[p] * C64::cis(-centre[p] * tau) * C64::cis(d[p] * tau * 0.5)).collect();
            let kfull: Vec<C64> = (0..n).map(|p| kern.x_end[p] * C64::cis(-centre[p] * tau) * C64::cis(d[p] * tau * 0.5)).collect();
            let unit = |v: &[C64]| {
                let s = v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
                v.iter().map(|c| c.scale(1.0 / s)).collect::<Vec<_>>()
            };
            let (rf, kf) = (unit(&full), unit(&kfull));
            let fid = |a: &[C64], b: &[C64]| 1.0 - a.iter().zip(b).fold(C64::ZERO, |s, (x, y)| s + x.conj() * *y).abs();
            ex_psi = ex_psi.max(fid(&ex.psi, &rf));
            ker_psi = ker_psi.max(fid(&kf, &rf));
            ex_law = ex_law.max(((ex.log_norm - st.log_norm) - law_ref).abs());
            compared += 1;
        }
    }
    let np = pick.len() as f64;
    B9.with(|c| { let v = c.get(); if v.3 > 0.0 { eprintln!("LIMF9 B summary: kick rel up to {:.2e}, law up to {:.2e}, kernel {:.0} us a step (mean over {} states)", v.0, v.1, v.2 / v.3, v.3); } });
    eprintln!("LIMF9 {name} chain {chain} tau {tau}: kernel {:.2} us a step (no-jump part, mean of the least of 5 x 10), points up to {pts}, Filon pairs {}, small entries {}; the existing step {:.0} us (one attempt, mean)", t_sum / np, kern.filon.len(), kern.small.len(), ex_time / np);
    eprintln!("LIMF9   sections (last state, us): {}", crate::limit_f16::SECTIONS16.iter().zip(kern.ns.iter()).map(|(nm, ns)| format!("{nm} {:.2}", *ns as f64 * 1e-3)).collect::<Vec<_>>().join(", "));
    eprintln!("LIMF9   kernel against RK4: kick rel {e_kick:.2e}, law abs {e_law:.2e}, x_end rel {e_x:.2e}");
    eprintln!("LIMS3 worst truth/booked {worst_ratio:.2e} (WALK_CTL {})", crate::limit_f16::WALK_CTL.load(std::sync::atomic::Ordering::Relaxed));
    eprintln!("LIMF9   on {compared} no-jump steps: 1 - |<psi|ref>| existing {ex_psi:.2e}, kernel {ker_psi:.2e}; law abs existing {ex_law:.2e}, kernel {e_law:.2e}");
}

/// tilt2's jump count: the existing step and the kernel step at τ and at τ/q (LIMF_MODES, e.g. "e1,k1,e4,k4"), the
/// same trajectory numbers, seeds, starts and Brownian lattice; per mode the jumps a trajectory (mean ± its standard
/// error) and against the first mode the paired difference.
#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_jumps() {
    use std::sync::atomic::Ordering::Relaxed;
    let name = std::env::var("LIMA_SCENE").unwrap_or_else(|_| "tilt2".into());
    let tau = envf("LIMA_TAU", match name.as_str() { "tilt0" => 0.62, "tilt2" => 0.31, _ => 0.4741346189956611 });
    let ntraj = envf("LIMF_NTRAJ", 200.0) as u64;
    let (model, g, _) = scene(&name, tau);
    let steps = envf("LIMA_STEPS", 200.0);
    let end = steps * tau;
    let modes = std::env::var("LIMF_MODES").unwrap_or_else(|_| "e1,k1".into());
    let _ = crate::limit_f::RuleTable::shared(1e-8);
    let mut all: Vec<(String, Vec<f64>, Vec<f64>)> = Vec::new();
    for m in modes.split(',') {
        let kernel = m.starts_with('k');
        let q: f64 = m[1..].parse().unwrap();
        crate::step::KERNEL_STEP.store(kernel, Relaxed);
        crate::brownian::SNAP.store(kernel, Relaxed);
        crate::step::ONE_PASS.store(if kernel { 1 } else { 0 }, Relaxed);
        let h = tau / q;
        let t0 = std::time::Instant::now();
        let (mut jumps, mut k2) = (Vec::new(), Vec::new());
        let mut made = 0u64;
        for id in 0..ntraj {
            let start = Start { trajectory: 100 + id, state: g, r: [0.05, 0.0, 0.0], kappa: [1.0, -1.0, 0.5] };
            let out = Trajectory { start, seed: 7, lattice: 2.0 * tau, end, spacing: end }.run(&model, h, &[end], &Reads::default());
            made += out.steps;
            jumps.push(out.jumps as f64);
            let r = out.readings.last().unwrap();
            k2.push(r.kappa.iter().map(|k| k * k).sum::<f64>());
        }
        let stat = |v: &[f64]| {
            let m = v.iter().sum::<f64>() / v.len() as f64;
            let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() as f64 - 1.0);
            (m, (var / v.len() as f64).sqrt())
        };
        let (jm, js) = stat(&jumps);
        let (km, ks) = stat(&k2);
        eprintln!("LIMF jumps {name} mode {m} (step {h:.4}): {:.1} s, {made} steps; jumps a trajectory {jm:.2} ± {js:.2} ({:.2} %), final kappa^2 {km:.1} ± {ks:.1}", t0.elapsed().as_secs_f64(), 100.0 * js / jm);
        all.push((m.to_string(), jumps, k2));
    }
    crate::step::KERNEL_STEP.store(false, Relaxed);
    crate::brownian::SNAP.store(false, Relaxed);
    crate::step::ONE_PASS.store(0, Relaxed);
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            let d: Vec<f64> = all[i].1.iter().zip(&all[j].1).map(|(a, b)| b - a).collect();
            let m = d.iter().sum::<f64>() / d.len() as f64;
            let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (d.len() as f64 - 1.0);
            let base = all[i].1.iter().sum::<f64>() / d.len() as f64;
            eprintln!("LIMF   {} − {}: jumps {:+.2} ± {:.2} a trajectory ({:+.2} % ± {:.2} %)", all[j].0, all[i].0, m, (var / d.len() as f64).sqrt(), 100.0 * m / base, 100.0 * (var / d.len() as f64).sqrt() / base);
        }
    }
}

/// The lean node (each piece's J and bounds once, grouped decay, LIMF_F32: single-precision contiguous tables of the
/// kept elements straight to the node) against the node as made now, on a trajectory's states: the largest relative
/// difference of the generator, its gradients and the decay per slot, and of the jump elements; and each node's time.
#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_node() {
    use std::sync::atomic::Ordering::Relaxed;
    let name = std::env::var("LIMA_SCENE").unwrap_or_else(|_| "pgc3d".into());
    let tau = envf("LIMA_TAU", match name.as_str() { "tilt0" => 0.62, "tilt2" => 0.31, _ => 0.4741346189956611 });
    let (model, _g, pick) = scene(&name, tau);
    let f32_on = envf("LIMF_F32", 1.0) > 0.0;
    motion_model::limit_a_counters::F64_KERNEL.store(envf("LIMF_KF32", 0.0) == 0.0, Relaxed);
    motion_model::limit_a_counters::LEAN_JMAX.store(envf("LIMF_JMAX", 0.0) > 0.0, Relaxed);
    motion_model::limit_a_counters::LEAN_JK.store(envf("LIMF_JK", 0.0) > 0.0, Relaxed);
    motion_model::limit_a_counters::LEAN_JUMP1.store(envf("LIMF_J1", 0.0) > 0.0, Relaxed);
    motion_model::limit_a_counters::LEAN_M.store(envf("LIMF_M", 0.0) as u64, Relaxed);
    let mk = motion_model::Making::default();
    let nfast = envf("LIMF_NFAST", 0.0) as u64;
    let (k8, dflat, lbench) = (envf("LIMF_K8", 0.0) > 0.0, envf("LIMF_DFLAT", 0.0) > 0.0, envf("LIMF_LBENCH", 0.0) > 0.0);
    let i8 = envf("LIMF_I8", 0.0) > 0.0;
    eprintln!("LIMF   node switches in effect: NFAST {nfast} K8 {k8} I8 {i8} DFLAT {dflat} LBENCH {lbench}");
    let mut efast = 0.0f64;
    let (mut eg, mut egr, mut ed, mut ej) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut t_old, mut t_new, mut t_staged) = (0.0f64, 0.0f64, 0.0f64);
    for c in motion_model::limit_a_counters::NODE_STAGES.iter() {
        c.store(0, Relaxed);
    }
    let slots;
    {
        let nd = model.node(pick[0].r, pick[0].kappa, pick[0].t, mk).unwrap();
        slots = nd.beats().len();
    }
    let rel = |a: &[C64], b: &[C64]| -> f64 {
        let s = a.iter().map(|z| z.abs()).fold(1e-300, f64::max);
        a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max) / s
    };
    for st in &pick {
        motion_model::limit_a_counters::NODE_FAST.store(0, Relaxed);
        motion_model::limit_a_counters::LEAN_NODE.store(false, Relaxed);
        motion_model::limit_a_counters::JDIRECT.store(false, Relaxed);
        motion_model::limit_a_counters::LEAN_F32.store(false, Relaxed);
        let old = model.node(st.r, st.kappa, st.t, mk).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            std::hint::black_box(model.node(st.r, st.kappa, st.t, mk).unwrap());
        }
        t_old += t0.elapsed().as_secs_f64() / 50.0 * 1e6;
        motion_model::limit_a_counters::LEAN_NODE.store(true, Relaxed);
        motion_model::limit_a_counters::LEAN_SORT.store(envf("LIMF_LSORT", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_F32.store(f32_on, Relaxed);
        let _ = model.node(st.r, st.kappa, st.t, mk).unwrap();
        motion_model::limit_a_counters::NODE_FAST.store(0, Relaxed);
        motion_model::limit_a_counters::LEAN_K8.store(false, Relaxed);
        motion_model::limit_a_counters::JDIRECT.store(false, Relaxed);
        motion_model::limit_a_counters::LEAN_I8.store(false, Relaxed);
        motion_model::limit_a_counters::DIRECT_FLAT.store(false, Relaxed);
        let ref0 = model.node(st.r, st.kappa, st.t, mk).unwrap();
        motion_model::limit_a_counters::NODE_FAST.store(nfast, Relaxed);
        motion_model::limit_a_counters::JDIRECT.store(envf("LIMF_JDIRECT", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::JSOA.store(envf("LIMF_JSOA", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::JSOA_CHECK.store(envf("LIMF_JSOA", 0.0) > 0.0, Relaxed);
        motion_model::limit_a_counters::LEAN_K8.store(k8, Relaxed);
        motion_model::limit_a_counters::LEAN_I8.store(i8, Relaxed);
        motion_model::limit_a_counters::DIRECT_FLAT.store(dflat, Relaxed);
        let new = model.node(st.r, st.kappa, st.t, mk).unwrap();
        if lbench {
            motion_model::limit_a_counters::LEAN_BENCH.store(true, Relaxed);
            let _ = model.node(st.r, st.kappa, st.t, mk).unwrap();
            motion_model::limit_a_counters::LEAN_BENCH.store(false, Relaxed);
        }
        {
            let mut d = 0.0f64;
            for k in 0..slots {
                d = d.max(rel(ref0.generator(k), new.generator(k))).max(rel(ref0.decay(k), new.decay(k)));
                for i in 0..3 {
                    d = d.max(rel(ref0.gradient(i, k), new.gradient(i, k)));
                }
            }
            for c in 0..ref0.classes().len() {
                for kk in 0..ref0.classes()[c].components.len() {
                    d = d.max(rel(ref0.component(c, kk).1, new.component(c, kk).1));
                    let (g0, g1) = (ref0.component(c, kk).2, new.component(c, kk).2);
                    let fl = |g: &[[C64; 3]]| g.iter().flatten().copied().collect::<Vec<C64>>();
                    d = d.max(rel(&fl(g0), &fl(g1)));
                }
            }
            efast = efast.max(d);
        }
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            std::hint::black_box(model.node(st.r, st.kappa, st.t, mk).unwrap());
        }
        t_new += t0.elapsed().as_secs_f64() / 50.0 * 1e6;
        motion_model::limit_a_counters::NODE_STAGES_ON.store(true, Relaxed);
        let t1 = std::time::Instant::now();
        for _ in 0..50 {
            std::hint::black_box(model.node(st.r, st.kappa, st.t, mk).unwrap());
        }
        t_staged += t1.elapsed().as_secs_f64() / 50.0 * 1e6;
        motion_model::limit_a_counters::NODE_STAGES_ON.store(false, Relaxed);
        for k in 0..slots {
            if old.generator(k).iter().any(|z| *z != C64::ZERO) {
                eg = eg.max(rel(old.generator(k), new.generator(k)));
            }
            for i in 0..3 {
                if old.gradient(i, k).iter().any(|z| *z != C64::ZERO) {
                    egr = egr.max(rel(old.gradient(i, k), new.gradient(i, k)));
                }
            }
            if old.decay(k).iter().any(|z| *z != C64::ZERO) {
                ed = ed.max(rel(old.decay(k), new.decay(k)));
            }
        }
        for c in 0..old.classes().len() {
            for kk in 0..old.classes()[c].components.len() {
                let (_, a, _) = old.component(c, kk);
                let (_, b, _) = new.component(c, kk);
                if a.iter().any(|z| *z != C64::ZERO) {
                    ej = ej.max(rel(a, b));
                }
            }
        }
    }
    motion_model::limit_a_counters::LEAN_NODE.store(false, Relaxed);
    motion_model::limit_a_counters::LEAN_F32.store(false, Relaxed);
    motion_model::limit_a_counters::NODE_FAST.store(0, Relaxed);
    motion_model::limit_a_counters::LEAN_K8.store(false, Relaxed);
    motion_model::limit_a_counters::LEAN_I8.store(false, Relaxed);
    motion_model::limit_a_counters::DIRECT_FLAT.store(false, Relaxed);
    {
        use motion_model::limit_a_counters as lc;
        let reps = lc::LEAN_BENCH_REPS.load(Relaxed).max(1) as f64;
        let ns: Vec<f64> = lc::LEAN_BENCH_NS.iter().map(|c| c.load(Relaxed) as f64 / reps * lc::LEAN_BENCH_REPS.load(Relaxed).min(1) as f64).collect();
        // per node: the bench ran once per state, REPS repeats per segment summed; per node = sum / (reps per seg)
        let per = |x: f64| x / (reps / pick.len() as f64) / pick.len() as f64 * (reps / pick.len() as f64) ;
        let _ = per;
        let states = pick.len() as f64;
        let segreps = 20.0;
        let pn = |i: usize| lc::LEAN_BENCH_NS[i].load(Relaxed) as f64 / segreps / states * 1e-3;
        let bytes = lc::LEAN_BENCH_BYTES.load(Relaxed) as f64 / states;
        let fma = lc::LEAN_BENCH_FMA.load(Relaxed) as f64 / states;
        let _ = ns;
        eprintln!("LIMF   lean kernel bench (us a node, {} states, 20 repeats each, hot): kernel {:.2}, plain read of the same {:.1} KB {:.2} ({:.1} B/ns), kernel on term 0's bytes {:.2}, f32-arithmetic kernel {:.2} (largest difference {:.1e} of each sum row's largest); vector FMAs a pass {:.0} = {:.2} us at 2 a clock and 4.1 GHz", pick.len(), pn(0), bytes / 1024.0, pn(1), bytes / (pn(1) * 1e3), pn(2), pn(3), f64::from_bits(lc::LEAN_BENCH_ERR.load(Relaxed)), fma, fma / 2.0 / 4.1e3);
        let calls = 50.0 * states;
        eprintln!("LIMF   JDIRECT {} JSOA {}: the node-wide jump sums' zeroing + finishing pass, or the segment-order weighing pass, {:.2} us a node; JSOA check (largest relative difference, elements on shared places, elements, jump elements) {:?}", envf("LIMF_JDIRECT", 0.0) > 0.0, envf("LIMF_JSOA", 0.0) > 0.0, lc::LEAN_NS[3].load(Relaxed) as f64 / calls * 1e-3, *lc::JSOA_DIFF.lock().unwrap());
        eprintln!("LIMF   write-out of the jump segments alone (us a node): {:.2}", lc::LEAN_NS[4].load(Relaxed) as f64 / calls * 1e-3);
        eprintln!("LIMF   lean D9 parts (us a node): setup {:.2}, kernel {:.2}, write-out {:.2}; D12 whole (split or finish_decay) {:.2}", lc::LEAN_NS[0].load(Relaxed) as f64 / calls * 1e-3, lc::LEAN_NS[1].load(Relaxed) as f64 / calls * 1e-3, lc::LEAN_NS[2].load(Relaxed) as f64 / calls * 1e-3, lc::DECAY_NS[3].load(Relaxed) as f64 / calls * 1e-3);
        eprintln!("LIMF   split parts (us a node): S and grad S {:.2}, products {:.2}, between {:.2}, jump copy {:.2}, dressing {:.2}", lc::SPLIT_NS[0].load(Relaxed) as f64 / calls * 1e-3, lc::SPLIT_NS[1].load(Relaxed) as f64 / calls * 1e-3, lc::SPLIT_NS[2].load(Relaxed) as f64 / calls * 1e-3, lc::SPLIT_NS[3].load(Relaxed) as f64 / calls * 1e-3, lc::SPLIT_NS[4].load(Relaxed) as f64 / calls * 1e-3);
    }
    eprintln!("LIMF   NFAST {nfast}: the lean node against the same with NFAST 0, largest relative difference over all its elements {efast:.1e}");
    let np = pick.len() as f64;
    {
        let names = ["D2 norms", "D3 tail prep", "D5 chebyshev", "D6 direct", "D7 kernel", "D8", "D9", "most", "D11 etc", "D12 decay", "D10 lay (or lean)", "kinds", "atoms", "coords", "weights", "-"];
        let calls = 50.0 * np_states(&pick);
        eprintln!("LIMF   lean node stages (us a node, timed run {:.2} us): {}", t_staged / np_states(&pick), names.iter().zip(motion_model::limit_a_counters::NODE_STAGES.iter()).map(|(nm, c)| format!("{nm} {:.2}", c.load(Relaxed) as f64 / calls * 1e-3)).collect::<Vec<_>>().join(", "));
        eprintln!("LIMF   D12's finish_decay parts (us a node): before {:.2}, products {:.2}, after {:.2}", motion_model::limit_a_counters::DECAY_NS[0].load(Relaxed) as f64 / calls * 1e-3, motion_model::limit_a_counters::DECAY_NS[1].load(Relaxed) as f64 / calls * 1e-3, motion_model::limit_a_counters::DECAY_NS[2].load(Relaxed) as f64 / calls * 1e-3);
        eprintln!("LIMF   lean node stages' counted work (complex multiply-adds a node = Work/4): {}", names.iter().zip(motion_model::limit_a_counters::NODE_WORK.iter()).map(|(nm, c)| format!("{nm} {:.0}", c.load(Relaxed) as f64 / calls / 4.0)).collect::<Vec<_>>().join(", "));
    }
    {
        let b = motion_model::limit_a_counters::LEAN_BYTES.load(Relaxed) as f64;
        let c = motion_model::limit_a_counters::LEAN_CALLS.load(Relaxed).max(1) as f64;
        eprintln!("LIMF   lean tables read: {:.1} KB a node (f32)", b / c / 1024.0);
        for l in motion_model::limit_a_counters::LEAN_LOG.lock().unwrap().iter() {
            eprintln!("LIMF   {l}");
        }
    }
    eprintln!("LIMF node {name} (f32 {f32_on}): now {:.2} us, lean {:.2} us (hot, the same point 50 times, mean over {} states); largest relative difference: generator {eg:.1e}, gradients {egr:.1e}, decay {ed:.1e}, jump elements {ej:.1e}", t_old / np, t_new / np, pick.len());
}

/// LIMIT F round 25: the captured walks of the first four trajectories, the k-th kernel call of each side by side:
/// four single-lane walks against one four-lane walk on the same inputs (groups with equal node counts and slots).
fn lane_replay() {
    let caps = crate::limit_f::CAPS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let by: Vec<Vec<&crate::limit_f::LaneCap>> = (0..4).map(|t| caps.iter().filter(|c| c.traj == t).collect()).collect();
    let k_max = by.iter().map(|v| v.len()).min().unwrap_or(0);
    let (mut used, mut skipped, mut nodes_used) = (0usize, 0usize, 0usize);
    let (mut t1, mut t4, mut t4n) = (0.0f64, 0.0f64, 0.0f64);
    let mut same = 0.0f64;
    let mut pad_nodes = 0usize;
    let (mut t4v, mut vdiff, mut vneq) = (0.0f64, 0.0f64, 0usize);
    let (mut t4f, mut fdiff) = (0.0f64, 0.0f64);
    for k in 0..k_max {
        let g: Vec<&crate::limit_f::LaneCap> = (0..4).map(|t| by[t][k]).collect();
        if g.iter().any(|c| c.slots != g[0].slots || c.kc != g[0].kc) {
            skipped += 1;
            continue;
        }
        let equal = g.iter().all(|c| c.nodes == g[0].nodes);
        let time = |f: &mut dyn FnMut()| -> f64 {
            f();
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..10 {
                    f();
                }
                best = best.min(t0.elapsed().as_secs_f64() / 10.0);
            }
            best
        };
        let mut singles: Vec<crate::limit_f::LaneWalk<1>> = g.iter().map(|c| crate::limit_f::lane_from::<1>(&[*c])).collect();
        let a = time(&mut || {
            for w in singles.iter_mut() {
                // SAFETY: AVX2 and FMA in the build
                unsafe { crate::limit_f::lane_walk2_avx2(w) };
                std::hint::black_box(&w.nrm);
            }
        });
        // unequal node counts: every lane walks the most nodes (the shorter ones' extra nodes are the padding's cost)
        let most = g.iter().map(|c| c.nodes).max().unwrap();
        let padded: Vec<crate::limit_f::LaneCap> = g.iter().map(|c| {
            let mut c = (*c).clone();
            while c.nodes < most {
                let (n8, kc) = (8, c.kc);
                let (er, ei) = (c.er[c.er.len() - n8..].to_vec(), c.ei[c.ei.len() - n8..].to_vec());
                c.er.extend(er);
                c.ei.extend(ei);
                let (hr, hi) = (c.hr[c.hr.len() - kc..].to_vec(), c.hi[c.hi.len() - kc..].to_vec());
                c.hr.extend(hr);
                c.hi.extend(hi);
                c.wt.push(0.0);
                c.nodes += 1;
            }
            c
        }).collect();
        pad_nodes += g.iter().map(|c| most - c.nodes).sum::<usize>();
        let refs: Vec<&crate::limit_f::LaneCap> = padded.iter().collect();
        let mut four = crate::limit_f::lane_from::<4>(&refs);
        let b = time(&mut || {
            // SAFETY: AVX2 and FMA in the build
            unsafe { crate::limit_f::lane_walk2_avx2(&mut four) };
            std::hint::black_box(&four.nrm);
        });
        let mut fourv = crate::limit_f::lane_from::<4>(&refs);
        let bv = time(&mut || {
            // SAFETY: AVX2 and FMA in the build
            unsafe { crate::limit_f::lane_walk4v(&mut fourv) };
            std::hint::black_box(&fourv.nrm);
        });
        for (q, (x, y)) in four.sr.iter().zip(&fourv.sr).chain(four.si.iter().zip(&fourv.si)).enumerate() {
            for l in 0..4 {
                if x[l] != y[l] {
                    vdiff = vdiff.max((x[l] - y[l]).abs() / x[l].abs().max(1e-300));
                    vneq += 1;
                    let _ = q;
                }
            }
        }
        t4v += bv;
        let mut fourf = crate::limit_f::lane_from::<4>(&refs);
        let bf = time(&mut || {
            // SAFETY: AVX2 and FMA in the build
            unsafe { crate::limit_f::lane_walk4f(&mut fourf) };
            std::hint::black_box(&fourf.nrm);
        });
        let fscale = four.sr.iter().chain(four.si.iter()).flat_map(|v| v.iter()).fold(0.0f64, |m, v| m.max(v.abs()));
        for (x, y) in four.sr.iter().zip(&fourf.sr).chain(four.si.iter().zip(&fourf.si)) {
            for l in 0..4 {
                fdiff = fdiff.max((x[l] - y[l]).abs() / fscale.max(1e-300));
            }
        }
        t4f += bf;
        if equal {
            same = same.max((four.sr[3][0] - singles[0].sr[3][0]).abs() / singles[0].sr[3][0].abs().max(1e-300));
            t4n += b;
        }
        t1 += a;
        t4 += b;
        used += 1;
        nodes_used += g.iter().map(|c| c.nodes).sum::<usize>();
    }
    eprintln!("LIMF   lanes replay (the first four trajectories' k-th kernel calls, real inputs, lane_walk2 AVX2): groups {used} (skipped {skipped}: slots differ), trajectory-nodes {nodes_used}, padding nodes {pad_nodes}; ns a trajectory-node: four single lanes {:.1}, one four-lane walk {:.1} (ratio {:.2}); lane 0 against its single walk (equal groups) {same:.1e}", t1 / nodes_used.max(1) as f64 * 1e9, t4 / nodes_used.max(1) as f64 * 1e9, t4 / t1.max(1e-300));
    let _ = t4n;
    eprintln!("LIMF   lanes replay, the same with fused multiply-adds (lane_walk4f): ns a trajectory-node {:.1} (ratio to four single lanes {:.2}); sums against the generic four-lane walk's, largest difference relative to the largest sum {fdiff:.1e}", t4f / nodes_used.max(1) as f64 * 1e9, t4f / t1.max(1e-300));
    eprintln!("LIMF   lanes replay, the four-lane walk on registers by hand (lane_walk4v): ns a trajectory-node {:.1} (ratio to four single lanes {:.2}, to the generic four-lane walk {:.2}); its sums against the generic four-lane walk's: {vneq} numbers differ, largest relative {vdiff:.1e}", t4v / nodes_used.max(1) as f64 * 1e9, t4v / t1.max(1e-300), t4v / t4.max(1e-300));
}

thread_local! {
    static B9: std::cell::Cell<(f64, f64, f64, f64)> = const { std::cell::Cell::new((0.0, 0.0, 0.0, 0.0)) };
}
fn np_states(p: &[State]) -> f64 {
    p.len() as f64
}

/// LIMIT F round 27: the machine's unit prices on one fast core, each the least of seven repeats: the ns of one
/// operation in the mechanism that bounds a pass (FMA throughput and latency, indexed loads and read-modify-writes into
/// an L1-sized array, store-to-load chains, unpredictable branches, sqrt / div / exp / sin-cos).
#[test]
#[ignore = "limit study F: run by name"]
fn limit_f_ubench() {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    fn best(reps: usize, f: &mut dyn FnMut()) -> f64 {
        f();
        let mut b = f64::INFINITY;
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            f();
            b = b.min(t0.elapsed().as_secs_f64());
        }
        b * 1e9
    }
    if std::env::var("LIMF_UB28").is_ok() {
        // round 28: the batched complex exponential, 76 values (tilt0's m x n), scalar-written against by hand
        let re: Vec<f64> = (0..76).map(|i| -0.02 * i as f64).collect();
        let im: Vec<f64> = (0..76).map(|i| 0.37 * i as f64 - 9.0).collect();
        let (mut a, mut b) = (vec![0.0f64; 76], vec![0.0f64; 76]);
        for (nm, on) in [("cexp_batch2", false), ("cexp_batch4 (CEXP3)", true)] {
            crate::limit_f::CEXP3.store(on, std::sync::atomic::Ordering::Relaxed);
            let t = best(7, &mut || {
                for _ in 0..20000 {
                    crate::limit_f::cexp_batch2(black_box(&re), black_box(&im), &mut a, &mut b);
                    black_box(&a);
                }
            });
            eprintln!("LIMF   ub28 {nm}: {:.2} ns a value", t / 20000.0 / 76.0);
        }
        crate::limit_f::CEXP3.store(false, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    // the clock: a chain of dependent integer adds (one cycle each)
    let n_add = 4_000_000u64;
    let t_clk = best(7, &mut || {
        let mut x = black_box(1u64);
        for _ in 0..n_add / 8 {
            unsafe {
                std::arch::asm!("imul {0}, {1}", "imul {0}, {1}", "imul {0}, {1}", "imul {0}, {1}", "imul {0}, {1}", "imul {0}, {1}", "imul {0}, {1}", "imul {0}, {1}", inout(reg) x, in(reg) 3u64);
            }
        }
        black_box(x);
    }) / n_add as f64 / 3.0;
    let ghz = 1.0 / t_clk;
    let mut lines = vec![format!("clock {:.3} GHz (a dependent 64-bit imul, 3 cycles, {:.4} ns)", ghz, 3.0 * t_clk)];
    let cyc = |ns: f64| ns * ghz;
    // vector FMA throughput (12 independent 256-bit chains) and latency (one chain)
    let n = 2_000_000usize;
    let t_vtp = unsafe {
        best(7, &mut || {
            let a = _mm256_set1_pd(black_box(0.999999));
            let b = _mm256_set1_pd(black_box(1e-9));
            let mut acc = [_mm256_set1_pd(1.0); 12];
            for _ in 0..n / 12 {
                for k in 0..12 {
                    acc[k] = _mm256_fmadd_pd(acc[k], a, b);
                }
            }
            black_box(acc);
        })
    } / (n / 12 * 12) as f64;
    let t_vlat = unsafe {
        best(7, &mut || {
            let a = _mm256_set1_pd(black_box(0.999999));
            let b = _mm256_set1_pd(black_box(1e-9));
            let mut acc = _mm256_set1_pd(1.0);
            for _ in 0..n / 4 {
                acc = _mm256_fmadd_pd(acc, a, b);
            }
            black_box(acc);
        })
    } / (n / 4) as f64;
    lines.push(format!("256-bit FMA: throughput {:.4} ns ({:.2} cycles, {:.2} a cycle), latency {:.3} ns ({:.2} cycles)", t_vtp, cyc(t_vtp), 1.0 / cyc(t_vtp), t_vlat, cyc(t_vlat)));
    // scalar complex multiply-add: 8 independent chains, and one chain
    let t_ctp = best(7, &mut || {
        let a = black_box(C64::new(0.6, 0.79));
        let mut acc = [C64::new(1.0, 0.0); 8];
        let b = black_box(C64::new(1e-9, 0.0));
        for _ in 0..n / 8 {
            for k in 0..8 {
                acc[k] = b.mul_add(acc[k], a);
            }
        }
        black_box(acc);
    }) / (n / 8 * 8) as f64;
    let t_clat = best(7, &mut || {
        let a = black_box(C64::new(0.6, 0.79));
        let b = black_box(C64::new(1e-9, 0.0));
        let mut acc = C64::new(1.0, 0.0);
        for _ in 0..n / 4 {
            acc = b.mul_add(acc, a);
        }
        black_box(acc);
    }) / (n / 4) as f64;
    lines.push(format!("scalar complex multiply-add (as compiled): independent {:.3} ns ({:.2} cycles), one chain {:.3} ns ({:.2} cycles)", t_ctp, cyc(t_ctp), t_clat, cyc(t_clat)));
    // a small xorshift
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // indexed loads of 64-byte records (value + three gradients) out of 576 (37 KB, the jump elements)
    let recs: Vec<[C64; 4]> = (0..576).map(|i| [C64::new(i as f64, 1.0); 4]).collect();
    let m = 576 * 64;
    let rand_idx: Vec<u32> = (0..m).map(|_| (rnd() % 576) as u32).collect();
    let seq_idx: Vec<u32> = (0..m).map(|i| (i % 576) as u32).collect();
    let tx: Vec<C64> = (0..64).map(|i| C64::new(1.0 + i as f64 * 1e-3, 0.5)).collect();
    for (name, idx) in [("random", &rand_idx), ("sequential", &seq_idx)] {
        let t = best(7, &mut || {
            let mut acc = [C64::ZERO; 4];
            for (q, &j) in idx.iter().enumerate() {
                let r = unsafe { recs.get_unchecked(j as usize) };
                let p = unsafe { *tx.get_unchecked(q & 63) };
                for w in 0..4 {
                    acc[w] = acc[w].mul_add(p, r[w]);
                }
            }
            black_box(acc);
        }) / m as f64;
        lines.push(format!("record (4 complex) loaded by {name} index, 4 complex multiply-adds into registers (one chain each): {:.3} ns ({:.2} cycles) a record", t, cyc(t)));
    }
    // the diffusion's pattern: u[b][w] += t * L[j][w], b over 8 rows (read-modify-write)
    let bs: Vec<u8> = (0..m).map(|_| (rnd() % 8) as u8).collect();
    let bs_seq: Vec<u8> = (0..m).map(|i| (i / 8 % 8) as u8).collect();
    let bs_cyc: Vec<u8> = (0..m).map(|i| (i % 8) as u8).collect();
    for (name, bb) in [("random b", &bs), ("runs of 8 on one b", &bs_seq), ("b cycling 0..8", &bs_cyc)] {
        let t2 = best(7, &mut || {
            let mut u = [[C64::ZERO; 8]; 4];
            for q in 0..m {
                let r = unsafe { recs.get_unchecked(*seq_idx.get_unchecked(q) as usize) };
                let p = unsafe { *tx.get_unchecked(q & 63) };
                let b = unsafe { *bb.get_unchecked(q) } as usize;
                for w in 0..4 {
                    let x = unsafe { u.get_unchecked_mut(w).get_unchecked_mut(b) };
                    *x = x.mul_add(p, r[w]);
                }
            }
            black_box(u);
        }) / m as f64;
        lines.push(format!("diffusion pattern u[b] += t*L (4 complex read-modify-writes an entry, {name}): {:.3} ns ({:.2} cycles) an entry", t2, cyc(t2)));
    }
    // scattered complex += into a node-sized array (the write-out)
    let big = 4608usize;
    let places_r: Vec<u32> = (0..m).map(|_| (rnd() % big as u64) as u32).collect();
    let places_s: Vec<u32> = (0..m).map(|i| (i % big) as u32).collect();
    let places_1: Vec<u32> = vec![7; m];
    for (name, pl) in [("random places", &places_r), ("sequential places", &places_s), ("one place (chain)", &places_1)] {
        let mut dst = vec![C64::ZERO; big];
        let t = best(7, &mut || {
            for (q, &p) in pl.iter().enumerate() {
                let v = unsafe { *tx.get_unchecked(q & 63) };
                let d = unsafe { dst.get_unchecked_mut(p as usize) };
                *d += v;
            }
            black_box(&dst);
        }) / m as f64;
        lines.push(format!("complex += into a 74 KB array by index, {name}: {:.3} ns ({:.2} cycles) each", t, cyc(t)));
    }
    // a contiguous complex axpy, re/im apart (the best layout for a write-out)
    {
        let (xr, xi) = (vec![1.0f64; big], vec![0.5f64; big]);
        let (mut yr, mut yi) = (vec![0.0f64; big], vec![0.0f64; big]);
        let t = best(7, &mut || {
            for _ in 0..8 {
                let (ar, ai) = (black_box(0.3), black_box(0.2));
                for (((yr, yi), xr), xi) in yr.iter_mut().zip(yi.iter_mut()).zip(&xr).zip(&xi) {
                    *yr += ar * *xr - ai * *xi;
                    *yi += ar * *xi + ai * *xr;
                }
                black_box((&mut yr, &mut yi));
            }
        }) / (8 * big) as f64;
        lines.push(format!("contiguous complex axpy, re/im apart (auto-vectorised): {:.3} ns ({:.2} cycles) an element", t, cyc(t)));
    }
    // unpredictable against predictable branch
    {
        let bits: Vec<u8> = (0..m).map(|_| (rnd() & 1) as u8).collect();
        let zeros = vec![0u8; m];
        for (name, bb) in [("random", &bits), ("always the same", &zeros)] {
            let t = best(7, &mut || {
                let mut s = 0.0f64;
                let mut c = 0u64;
                for &b in bb.iter() {
                    if black_box(b) != 0 {
                        s += 1.5;
                        c += 3;
                    } else {
                        s *= 0.999;
                        c ^= 1;
                    }
                }
                black_box((s, c));
            }) / m as f64;
            lines.push(format!("branch on a {name} bit: {:.3} ns ({:.2} cycles) each", t, cyc(t)));
        }
    }
    // transcendental and division throughput (independent) and latency (chain)
    {
        let xs: Vec<f64> = (0..4096).map(|i| 0.1 + i as f64 * 1e-4).collect();
        let k = 4096 * 16;
        let tp = |f: &dyn Fn(f64) -> f64| -> f64 {
            best(7, &mut || {
                let mut s = [0.0; 8];
                for _ in 0..16 {
                    for c in xs.chunks_exact(8) {
                        for q in 0..8 {
                            s[q] += f(c[q]);
                        }
                    }
                }
                black_box(s);
            }) / k as f64
        };
        let (ts, td, te, tc, th) = (tp(&|x| x.sqrt()), tp(&|x| 1.0 / x), tp(&|x| x.exp()), tp(&|x| { let (s, c) = x.sin_cos(); s + c }), tp(&|x| x.hypot(0.7)));
        let tdl = best(7, &mut || {
            let mut x = black_box(1.7f64);
            for _ in 0..k {
                x = 1.0 / x + 0.5;
            }
            black_box(x);
        }) / k as f64;
        let tsl = best(7, &mut || {
            let mut x = black_box(1.7f64);
            for _ in 0..k {
                x = x.sqrt() + 0.5;
            }
            black_box(x);
        }) / k as f64;
        lines.push(format!("a value, summed (calls through black_box): sqrt {:.2} ns, 1/x {:.2}, exp {:.2}, sin_cos {:.2}, hypot {:.2}; chained: 1/x + c {:.2} ns ({:.1} cycles), sqrt + c {:.2} ns ({:.1} cycles)", ts, td, te, tc, th, tdl, cyc(tdl), tsl, cyc(tsl)));
    }
    // streaming read of the node kernel's f32 bytes (47 KB) in 4 x 8 lanes
    {
        let tab = vec![1.0f32; 47 * 256];
        let t = unsafe {
            best(7, &mut || {
                for _ in 0..32 {
                    let mut acc = [_mm256_setzero_ps(); 4];
                    let p = tab.as_ptr();
                    let mut i = 0;
                    while i + 32 <= tab.len() {
                        for k in 0..4 {
                            acc[k] = _mm256_add_ps(acc[k], _mm256_loadu_ps(p.add(i + 8 * k)));
                        }
                        i += 32;
                    }
                    black_box(acc);
                }
            })
        } / 32.0;
        lines.push(format!("read 47 KB of f32 in order (4 x 8 lanes): {:.3} us ({:.1} B/ns)", t * 1e-3, 47.0 * 1024.0 / t));
    }
    for l in &lines {
        eprintln!("LIMF ubench {l}");
    }
}

/// CHECK8 §6: the S2 block the kernel's own QR did not reduce in 240 sweeps while it searched for a split at the
/// bottom two subdiagonals only (the former `LIMF_EIGF` bit 2) -- an 8 × 8 G₀ block, its centre removed, couplings of
/// 1e-25 beside entries of 1e3 (captured from the S2 run, `EIGFAIL` dump). With the split searched at every position
/// `eig_small` decomposes it: AV = VΛ and WV = I to rounding, the values those of the diagonal to the couplings' order.
#[test]
fn kernel_block_decomposition_s2_case() {
    let a: [C64; 64] = [C64::new(-1.0319087871047127e3, -1.1536037843586733e-1), C64::new(-3.6956680767560617e-25, -3.695669332373726e-25), C64::new(0e0, 0e0), C64::new(3.600996431184359e-1, -2.7596026032924614e-1), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(3.6956680767560617e-25, -3.695669332373726e-25), C64::new(-1.0452075495484282e3, -9.103860646058877e-2), C64::new(-1.95336374119065e-25, -1.953362945694203e-25), C64::new(0e0, 0e0), C64::new(4.8662525534526396e-1, -3.21719170842293e-1), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(1.95336374119065e-25, -1.953362945694203e-25), C64::new(-1.058047153553231e3, -5.0792998694848795e-2), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(3.877029843625687e-1, -2.3913001279421245e-1), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(3.758816138538631e-1, 2.530773307429718e-1), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(6.039631304370048e2, -5.308627059663428e-2), C64::new(-5.054202650345277e-25, -5.054202662873016e-25), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(5.038168974663002e-1, 2.943812840489975e-1), C64::new(0e0, 0e0), C64::new(5.054202650345277e-25, -5.054202662873016e-25), C64::new(6.163376634398218e2, -1.3267411858394618e-1), C64::new(3.3474214048260615e-25, 3.3474224500486625e-25), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(4.0015690149461475e-1, 2.1822028600711665e-1), C64::new(0e0, 0e0), C64::new(-3.3474214048260615e-25, 3.3474224500486625e-25), C64::new(6.281587206160223e2, -2.6476312175968736e-1), C64::new(-3.134256387692211e-25, -3.134257657213084e-25), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(3.134256387692211e-25, -3.134257657213084e-25), C64::new(6.390140365573162e2, -5.286608121556893e-1), C64::new(-2.538821691539309e-25, -2.538822631336841e-25), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(0e0, 0e0), C64::new(2.538821691539309e-25, -2.538822631336841e-25), C64::new(6.476899391562057e2, -1.2195466296622743e0)];
    let m = 8;
    let (mut lam, mut v, mut w) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
    crate::limit_f::EIGF.store(7, std::sync::atomic::Ordering::Relaxed);
    eig_small(&a, m, &mut lam, &mut v, &mut w).expect("the S2 block decomposes");
    let (res, ident) = eig_residuals(&a, m, &lam, &v, &w);
    assert!(res < 1e-14, "AV − VΛ relative {res:e}");
    assert!(ident < 1e-13, "WV − I {ident:e}");
    let mut d: Vec<f64> = (0..m).map(|i| a[i * m + i].re).collect();
    let mut l: Vec<f64> = lam.iter().map(|z| z.re).collect();
    d.sort_by(f64::total_cmp);
    l.sort_by(f64::total_cmp);
    let far = d.iter().zip(&l).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    assert!(far < 1e-2, "values against the diagonal {far:e}");
}

/// The largest |AV − VΛ|/max|A| and |WV − I| of a block's decomposition (V column k, W row k; row-major m × m).
fn eig_residuals(a: &[C64], m: usize, lam: &[C64], v: &[C64], w: &[C64]) -> (f64, f64) {
    let scale = a[..m * m].iter().map(|z| z.abs()).fold(0.0, f64::max);
    let (mut res, mut ident) = (0.0f64, 0.0f64);
    for r in 0..m {
        for k in 0..m {
            let (mut av, mut wv) = (C64::ZERO, C64::ZERO);
            for c in 0..m {
                av = av.mul_add(a[r * m + c], v[c * m + k]);
                wv = wv.mul_add(w[r * m + c], v[c * m + k]);
            }
            res = res.max((av - v[r * m + k] * lam[k]).abs() / scale);
            ident = ident.max((wv - if r == k { C64::ONE } else { C64::ZERO }).abs());
        }
    }
    (res, ident)
}

/// CHECK8 §6 measurement: the kernel's `eig_small` (EIGF 7: bits 1 and 4) against the framework's `motion_core::eig_in`
/// on the same matrices -- the light-shift-like batch of `limit_f_eig` (3, 5, 8; 64 each) and the S2 blocks of the
/// `EIGFAIL` dump (`ZLC_K8_EIGDUMP`, its `a` lines) -- residuals |AV − VΛ|/|A|, |WV − I| and ns a decomposition
/// (10 rounds of 20 passes, the fewest).
#[test]
#[ignore = "CHECK8 §6: run by name"]
fn check8_eig_compare() {
    crate::limit_f::EIGF.store(envf("LIMF_EIGF", 7.0) as u64, std::sync::atomic::Ordering::Relaxed);
    let mut st = 12345u64;
    let mut rnd = move || -> f64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let mut sets: Vec<(String, usize, Vec<Vec<C64>>)> = Vec::new();
    for m in [3usize, 5, 8] {
        let mats = (0..64)
            .map(|_| {
                let mut a = vec![C64::ZERO; m * m];
                for r in 0..m {
                    for c in r..m {
                        let v = C64::new(50.0 * rnd(), if r == c { 0.0 } else { 50.0 * rnd() });
                        a[r * m + c] += v;
                        if r != c {
                            a[c * m + r] += v.conj();
                        }
                    }
                }
                for r in 0..m {
                    for c in 0..m {
                        a[r * m + c] += C64::new(0.0, -1.5 * (rnd() + 0.5) * if r == c { 1.0 } else { 0.3 });
                    }
                }
                let cen = (0..m).map(|i| a[i * m + i].re).sum::<f64>() / m as f64;
                for i in 0..m {
                    a[i * m + i] -= C64::real(cen);
                }
                a
            })
            .collect();
        sets.push((format!("light-shift {m}x{m}"), m, mats));
    }
    if let Ok(path) = std::env::var("ZLC_K8_EIGDUMP") {
        let mats: Vec<Vec<C64>> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .filter(|l| l.starts_with("EIGFAIL a "))
            .map(|l| {
                let x: Vec<f64> = l["EIGFAIL a ".len()..].split_whitespace().map(|t| t.parse().unwrap()).collect();
                x.chunks(2).map(|p| C64::new(p[0], p[1])).collect()
            })
            .collect();
        sets.push(("S2 failed blocks".into(), 8, mats));
    }
    for (name, m, mats) in &sets {
        let m = *m;
        let (mut worst_s, mut worst_c, mut fails_s) = ((0.0f64, 0.0f64), (0.0f64, 0.0f64), 0usize);
        let mut scratch = motion_core::EigScratch::new();
        let mut out = motion_core::Eig::default();
        for a in mats {
            let (mut lam, mut v, mut w) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
            if eig_small(a, m, &mut lam, &mut v, &mut w).is_err() {
                fails_s += 1;
            } else {
                let r = eig_residuals(a, m, &lam, &v, &w);
                worst_s = (worst_s.0.max(r.0), worst_s.1.max(r.1));
            }
            let am = motion_core::Mat { rows: m, cols: m, data: a.clone() };
            motion_core::eig_in(&am, motion_core::EigOptions { kappa: false, centre: true }, &mut scratch, &mut out).unwrap();
            for k in 0..m {
                lam[k] = out.values[k];
                for l in 0..m {
                    v[l * m + k] = out.right[(l, k)];
                    w[k * m + l] = out.left[(k, l)];
                }
            }
            let r = eig_residuals(a, m, &lam, &v, &w);
            worst_c = (worst_c.0.max(r.0), worst_c.1.max(r.1));
        }
        let (mut t_s, mut t_c) = (f64::INFINITY, f64::INFINITY);
        let mats_m: Vec<motion_core::Mat> = mats.iter().map(|a| motion_core::Mat { rows: m, cols: m, data: a.clone() }).collect();
        for _ in 0..10 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                for a in mats {
                    let (mut lam, mut v, mut w) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                    let _ = eig_small(a, m, &mut lam, &mut v, &mut w);
                    std::hint::black_box(&w);
                }
            }
            t_s = t_s.min(t0.elapsed().as_secs_f64() / (20.0 * mats.len() as f64) * 1e9);
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                for a in &mats_m {
                    motion_core::eig_in(a, motion_core::EigOptions { kappa: false, centre: true }, &mut scratch, &mut out).unwrap();
                    std::hint::black_box(&out);
                }
            }
            t_c = t_c.min(t0.elapsed().as_secs_f64() / (20.0 * mats.len() as f64) * 1e9);
        }
        eprintln!(
            "CHECK8EIG {name} ({} matrices): eig_small (EIGF {}) {t_s:.0} ns, |AV-VL|/|A| {:.1e}, |WV-I| {:.1e}, failed {fails_s}; motion_core::eig_in {t_c:.0} ns, |AV-VL|/|A| {:.1e}, |WV-I| {:.1e}",
            mats.len(),
            crate::limit_f::EIGF.load(std::sync::atomic::Ordering::Relaxed),
            worst_s.0,
            worst_s.1,
            worst_c.0,
            worst_c.1
        );
    }
}
