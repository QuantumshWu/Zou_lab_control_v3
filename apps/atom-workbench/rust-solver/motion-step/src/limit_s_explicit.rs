// LIMIT_S part 2 (research only, included into step.rs): the step prototype's whole step on an explicit model (the
// limit_f16 kernel: three nodes, each slot's couplings a quadratic in t, the kick's sums with the Lagrange weights).
// Everything around the kernel -- the reference, the nodes and their places, the prediction, the Doppler frame, the
// photon at the jump on the three nodes, the loss, the diffusion with the fast part (its pending part, LIMIT_N2 §5),
// the Brownian increment and the second half flow -- is the existing step's. Pieces after a jump: the kernel again from
// the jump (its polynomials and phases shifted), no remainder. Switch: `LIMF_X=1` under `ZLC_MSTEP=1`.

/// LIMIT_S part 2: the explicit models' steps to the prototype (`LIMF_X=1`).
pub(crate) static KERNEL_EXPLICIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 3: the steps handed to the existing step because the walk was unresolved (`LIMS_WALK=1`).
pub(crate) static WALK_UNRESOLVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// LIMIT_S part 4 (diagnostic): the jumps, those whose state at the found time misses the threshold's law by more than
/// 1e-6, and the largest miss (f64 bits).
pub(crate) static JUMP_MISS: [std::sync::atomic::AtomicU64; 3] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// LIMIT_S part 4 (diagnostic, `LIMS_KCHK=1`): every piece's kernel run again with every pair kept, the two kicks
/// compared (`KCHK_SUMS`: runs, runs with a pair dropped, pairs dropped, Σ|Δk|², Σ|k|², Σ Δk·κ̂, Σ (Δk·κ̂)², the largest
/// |Δk|/|k|, runs with |Δk| > 1e-3|k|, of those on a piece after a jump).
pub(crate) static KCHK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 4 (diagnostic, `LIMS_JCHK=1`): at each jump the law at s* by a resolved kernel run (2× points up to 60, every
/// pair) against the search's partial gap and the kernel's run to s* (`JCHK_SUMS`: jumps, Σ|part − resolved|,
/// Σ|search − resolved|, their largest, Σ|search − target|).
pub(crate) static JCHK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 4 (diagnostic, `LIMS_JEXACT=1`): the jump time refined on the kernel's own run to it.
pub(crate) static JEXACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 4 (diagnostic, `LIMS_PFRESH=1`): the run to s* by a fresh kernel.
pub(crate) static PFRESH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static JCHK_SAID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
thread_local! {
    pub(crate) static KCHK_SUMS: std::cell::Cell<[f64; 10]> = const { std::cell::Cell::new([0.0; 10]) };
    /// LIMIT_S part 4 (research counts): whole runs, Σ points, Σ pairs, Σ kept (on the nodes), Σ Filon, Σ walk rmax, largest rmax
    pub(crate) static RUN_SUMS: std::cell::Cell<[f64; 7]> = const { std::cell::Cell::new([0.0; 7]) };
    pub(crate) static JCHK_SUMS: std::cell::Cell<[f64; 10]> = const { std::cell::Cell::new([0.0; 10]) };
    static KCHK_KERNEL: std::cell::RefCell<crate::limit_f16::Kernel> = std::cell::RefCell::new({
        let mut a = crate::limit_f16::Kernel::default();
        a.taylor = 3;
        a.magnus2 = true;
        a
    });
}
thread_local! {
    /// LIMIT_S part 8 (diagnostic, `LIMS_KT16=1`): the explicit step's parts in TSC cycles: before the pieces, a piece's
    /// input, the whole run, the jump search, readings and the rest of a piece, the run to s*, a jump's emission and
    /// loss, after the pieces (diffusion, flow)
    pub(crate) static XT: std::cell::Cell<[u64; 8]> = const { std::cell::Cell::new([0; 8]) };
}
thread_local! {
    /// LIMIT_S part 8 (diagnostic): "after pieces" split: channels + gradient moment, fast part, diffusion, the rest
    pub(crate) static XT2: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
}
thread_local! {
    /// LIMIT_S part 8 (diagnostic): counted work of the whole runs, the runs to s*, the fast part, the whole steps
    pub(crate) static XW: std::cell::Cell<[f64; 4]> = const { std::cell::Cell::new([0.0; 4]) };
}
fn xw(k: usize, w: f64) {
    XW.with(|c| {
        let mut a = c.get();
        a[k] += w;
        c.set(a);
    });
}
thread_local! {
    /// LIMIT_S part 8 (diagnostic): the existing step's fast part, TSC cycles
    pub(crate) static EXT_FAST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
pub(crate) const XT2_NAMES: [&str; 4] = ["channels, gradient moment", "fast part", "diffusion", "noise, flow, rest"];
#[inline]
fn xt2(on: bool, k: usize, t: &mut u64) {
    if on {
        let now = motion_core::kt::rdtsc();
        XT2.with(|c| {
            let mut a = c.get();
            a[k] += now.wrapping_sub(*t);
            c.set(a);
        });
        *t = now;
    }
}
pub(crate) const XT_NAMES: [&str; 8] = ["before pieces", "piece input", "whole run", "jump search", "readings, rest", "run to s*", "jump: emit, loss", "after pieces"];
#[inline]
fn xt(on: bool, k: usize, t: &mut u64) {
    if on {
        let now = motion_core::kt::rdtsc();
        XT.with(|c| {
            let mut a = c.get();
            a[k] += now.wrapping_sub(*t);
            c.set(a);
        });
        *t = now;
    }
}
thread_local! {
    static KERNELS16: std::cell::RefCell<(crate::limit_f16::Kernel, crate::limit_f16::Kernel)> = std::cell::RefCell::new({
        let mut a = crate::limit_f16::Kernel::default();
        a.taylor = 3;
        a.magnus2 = true;
        let mut b = crate::limit_f16::Kernel::default();
        b.taylor = 3;
        b.magnus2 = true;
        (a, b)
    });
}

/// The fast part of an explicit step's diffusion (`14_step.md` §7 step 7): the probes F_tot on each node at its own
/// time, K_f by the folds (`fast_noise_on_step`), its account (∫ map error, white-noise error). The one place both
/// steps take it from: LIMIT_Y9's handling of a K_f map that does not converge goes here (`fast_noise_on_step`'s
/// result, read before it is used).
#[allow(clippy::too_many_arguments)]
/// Its counted work added to `work` part by part (the existing step's order, so its sum is the same bits).
pub(crate) fn explicit_fast_part(nodes: [&Node; 3], times: [f64; 3], beats: &[f64], blocks: &[Vec<usize>], v: Vec3, doppler: &[f64], beat: f64, tau: f64, work: &mut f64) -> Result<(([Herm; 3], [Mat; 3]), (f64, f64)), StepError> {
    let n = nodes[1].dimension();
    let own = |node: &Node, t: f64| -> Result<([Mat; 3], Work), StepError> {
        let ph: Vec<C64> = beats.iter().map(|b| C64::cis(-b * t)).collect();
        total_force(node, &ph).map_err(StepError::Failed)
    };
    let ((fm, w0), (f0, w1), (fp, w2)) = (own(nodes[0], times[0])?, own(nodes[1], times[1])?, own(nodes[2], times[2])?);
    *work += w0.0 + w1.0 + w2.0;
    let slope: [Mat; 3] = std::array::from_fn(|a| Mat { rows: n, cols: n, data: fp[a].data.iter().zip(&fm[a].data).map(|(p, m)| (*p - *m).scale(1.0 / tau)).collect() });
    *work += 6.0 * (n * n) as f64;
    let (k, account, w) = fast_noise_on_step(nodes[1], blocks, times[1], &f0, &slope, v, doppler, beat).map_err(StepError::Failed)?;
    *work += w.0;
    Ok(((k, f0), (account.0 * tau, account.1 * tau)))
}

impl Step {
    pub(crate) fn attempt_kernel_explicit(&self, ctx: &Context, state: &mut State, brownian: &mut Brownian, stops: &[f64]) -> Result<Stepped, StepError> {
        use crate::limit_f16::StepIn as In16;
        let (tau, model, hm) = (self.tau, ctx.model, ctx.hbar_over_mass);
        let (half, t0) = (0.5 * tau, state.t);
        let tm = t0 + half;
        let refuse = |reason: String| StepError::Refused(Refused { t: t0, reason }, Work(0.0));
        let tol = f64::from_bits(KERNEL_TOL.load(std::sync::atomic::Ordering::Relaxed));
        let xon = KT16.load(std::sync::atomic::Ordering::Relaxed);
        let mut tx = if xon { motion_core::kt::rdtsc() } else { 0 };
        crate::reference::REF_SCOPE.with(|c| c.set(true));
        let made = Reference::at(&|p| ctx.potential(p), &state.r, &state.kappa, half, hm);
        crate::reference::REF_SCOPE.with(|c| c.set(false));
        let (reference, (rh, kh), w_ref) = made.map_err(|(e, _)| refuse(e))?;
        let mut work = w_ref.0;
        let mut kernel_err = 0.0f64;
        // the prototype's node switches act on its own nodes only (`limit_a_counters::SCOPE`)
        let scoped_node = |r: &Vec3, t: f64, making: Making| -> Result<NodeRef, StepError> {
            struct Scope;
            impl Drop for Scope {
                fn drop(&mut self) {
                    motion_model::limit_a_counters::SCOPE.with(|c| c.set(false));
                }
            }
            motion_model::limit_a_counters::SCOPE.with(|c| c.set(true));
            let _scope = Scope;
            node_at(model, r, &kh, t, making).map_err(StepError::Failed)
        };
        let mid = scoped_node(&rh, tm, Making { lift: !stops.is_empty(), probes: motion_model::Probing::FORCE })?;
        work += mid.work().0;
        let (n, slots) = (mid.dimension(), mid.beats().len());
        let beats: Vec<f64> = mid.beats().iter().map(|b| b.value).collect();
        let at_middle: Vec<C64> = beats.iter().map(|b| C64::cis(-b * tm)).collect();
        let norm0: f64 = state.psi.iter().map(|c| c.norm_sqr()).sum();
        let reference_gradient = reference.force_at(&rh);
        let mut predicted = [0.0; 3];
        for (i, p) in predicted.iter_mut().enumerate() {
            let mut f = 0.0;
            for k in 0..slots {
                f += (at_middle[k] * ctx.pattern.form(mid.gradient(i, k), &state.psi)).re;
            }
            *p = tau * (-f / norm0 + reference_gradient[i]);
        }
        work += 3.0 * slots as f64 * COMPLEX * (n * n + n) as f64 + slots as f64 * ELEMENTARY;
        let kp: Vec3 = std::array::from_fn(|a| kh[a] + 0.5 * predicted[a]);
        let v: Vec3 = kp.map(|k| hm * k);
        let state_doppler: Vec<f64> = ctx.waves.iter().map(|k| k[0] * v[0] + k[1] * v[1] + k[2] * v[2]).collect();
        let nu: Vec<f64> = (0..slots).map(|k| beats[k] - ctx.beats.get(k).map_or(0.0, |(c, _)| ctx.doppler(c, &kp))).collect();
        let to_x = |psi: &[C64], s: f64| -> Vec<C64> { psi.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(-d * tau * s)).collect() };
        let to_psi = |x: &[C64], s: f64| -> Vec<C64> { x.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(d * tau * s)).collect() };
        let x0 = to_x(&state.psi, -0.5);
        let minus = scoped_node(&std::array::from_fn(|a| rh[a] - v[a] * half), t0, Making { lift: false, probes: motion_model::Probing::FORCE })?;
        let plus = scoped_node(&std::array::from_fn(|a| rh[a] + v[a] * half), t0 + tau, Making { lift: false, probes: motion_model::Probing::FORCE })?;
        work += minus.work().0 + plus.work().0;
        let nodes: [&Node; 3] = [&minus, &mid, &plus];
        // LIMIT_S part 4: the nodes' quadratic along the path, booked as the existing step books it (`interp_bound`)
        if INTERP_BOOK.load(std::sync::atomic::Ordering::Relaxed) {
            kernel_err += interp_bound(&nodes, slots, &v, tau) * tau;
            work += (24 * slots * n * n) as f64;
        }
        let phase = |k: usize, s: f64| at_middle[k] * C64::cis(-nu[k] * tau * s);
        let start_hazard = {
            let l = lagrange(true, 0.0);
            let norm: f64 = x0.iter().map(|c| c.norm_sqr()).sum();
            let mut h = 0.0;
            for (node, lj) in nodes.iter().zip(&l) {
                for k in 0..slots {
                    h += lj * (phase(k, 0.0) * ctx.pattern.form(node.decay(k), &x0)).re;
                }
            }
            h / norm
        };
        work += (3 * slots) as f64 * COMPLEX * (n * n + n) as f64;
        let (intensity, _) = model.scene().light().intensity_share(&rh);
        let mut walked = Walked::default();
        for node in [&minus, &mid, &plus] {
            let (s, _) = model.scene().light().intensity_share(&node.r);
            walked.note(&node.kappa, s);
        }
        let split = model.split();
        let certificate = split.split.then(|| (model.reach(), split.kappa_split.as_slice()));
        let elements: usize = mid.classes().iter().flat_map(|c| c.components.iter()).map(|c| c.entries.len()).sum();
        let gathered = mid.classes().iter().map(|c| c.components.len()).sum::<usize>();
        let jump_work = 4.0 * COMPLEX * (elements * 3) as f64 + COMPLEX * (n * n) as f64 * gathered as f64 * 4.0 + 9.0 * COMPLEX * n as f64 + 2.0 * (3.0 * ELEMENTARY + 30.0) + 12.0 * n as f64 + 2.0 * ELEMENTARY;
        if !resolved(ctx.limit, certificate, start_hazard, intensity, &kh) {
            return Ok(Stepped { deviation: (0.0, 0.0), unresolved: true, lost: None, readings: Vec::new(), photons: Vec::new(), fast_account: (0.0, 0.0), walked, hazard: start_hazard, jump_work, path: None, work: Work(work) });
        }
        // B: G_0 (the middle's rest slot, the Doppler diagonal); per slot with a number its quadratic in t from the
        // step's start, a₀ + a₁t + a₂t² (the rest slot's constant part in G_0); the kick's sums per (slot, node).
        let nonzero = |m: &[C64]| m.iter().any(|z| *z != C64::ZERO);
        let mut g0: Vec<C64> = mid.generator(0).to_vec();
        for (s, d) in state_doppler.iter().enumerate() {
            g0[s * n + s] += C64::real(*d);
        }
        let active: Vec<usize> = (0..slots).filter(|&k| nodes.iter().any(|nd| nonzero(nd.generator(k)) || (0..3).any(|i| nonzero(nd.gradient(i, k))))).collect();
        let mut polys: Vec<[Vec<C64>; 3]> = Vec::new();
        for &k in &active {
            let (gm, gc, gp) = (minus.generator(k), mid.generator(k), plus.generator(k));
            let c1: Vec<C64> = (0..n * n).map(|e| gp[e] - gm[e]).collect();
            let c2: Vec<C64> = (0..n * n).map(|e| (gp[e] + gm[e] - gc[e].scale(2.0)).scale(2.0)).collect();
            let c0: Vec<C64> = if k == 0 { vec![C64::ZERO; n * n] } else { gc.to_vec() };
            let a0: Vec<C64> = (0..n * n).map(|e| c0[e] - c1[e].scale(0.5) + c2[e].scale(0.25)).collect();
            let a1: Vec<C64> = (0..n * n).map(|e| (c1[e] - c2[e]).scale(1.0 / tau)).collect();
            let a2: Vec<C64> = (0..n * n).map(|e| c2[e].scale(1.0 / (tau * tau))).collect();
            polys.push([a0, a1, a2]);
        }
        work += (active.len() * 8 * n * n) as f64;
        let sum_slots: Vec<usize> = std::iter::once(0).chain(active.iter().copied().filter(|&k| k > 0)).collect();
        let mut grads: Vec<[&[C64]; 3]> = Vec::new();
        for &k in &sum_slots {
            for node in nodes {
                grads.push([node.gradient(0, k), node.gradient(1, k), node.gradient(2, k)]);
            }
        }
        let mut stream = Stream::new(ctx.seed, Purpose::Jump(state.jumps), ctx.trajectory);
        let mut log_threshold = stream.uniform().ln();
        let (mut s_a, mut x_a, mut law_a) = (0.0f64, x0, state.log_norm);
        let (mut kick_sum, mut jump_kick, mut photons) = ([0.0f64; 3], [0.0f64; 3], Vec::new());
        let mut x_mid: Option<Vec<C64>> = None;
        let mut readings = Vec::new();
        let fraction = |t: f64| (t - tm) / tau;
        let mut next_stop = 0usize;
        let mut buf: Vec<C64> = Vec::with_capacity(n);
        let mut pieces = 0usize;
        xt(xon, 0, &mut tx);
        loop {
            xt(xon, 6, &mut tx);
            pieces += 1;
            if pieces > 10_000 {
                return Err(refuse("the prototype's explicit step does not end".into()));
            }
            let len = tau - s_a;
            // the piece's own start: each polynomial re-expanded at s_a, each phase at s_a
            let shifted: Vec<[Vec<C64>; 3]> = polys
                .iter()
                .map(|[a0, a1, a2]| {
                    let b0: Vec<C64> = (0..n * n).map(|e| a0[e] + a1[e].scale(s_a) + a2[e].scale(s_a * s_a)).collect();
                    let b1: Vec<C64> = (0..n * n).map(|e| a1[e] + a2[e].scale(2.0 * s_a)).collect();
                    [b0, b1, a2.clone()]
                })
                .collect();
            fn some(m: &[C64]) -> Option<&[C64]> {
                if m.iter().any(|z| *z != C64::ZERO) { Some(m) } else { None }
            }
            let gk: Vec<([Option<&[C64]>; 3], f64, C64)> = shifted.iter().zip(&active).map(|(p, &k)| ([some(&p[0]), some(&p[1]), some(&p[2])], nu[k], phase(k, s_a / tau - 0.5))).collect();
            let mut sums: Vec<(f64, C64, Option<usize>)> = Vec::new();
            for &k in &sum_slots {
                for j in 0..3 {
                    sums.push((nu[k], phase(k, s_a / tau - 0.5), Some(j)));
                }
            }
            let inp = In16 { n, blocks: &ctx.blocks, g0: &g0, gk, sums, lag: (s_a / tau - 0.5, tau), grads: grads.clone(), tau: len, x0: &x_a, tol, cap: None, kick_scale: KICK_SCALED.load(std::sync::atomic::Ordering::Relaxed).then(|| predicted.iter().map(|p| p.abs()).fold(0.0, f64::max).max(1e-6)) };
            let target = log_threshold - law_a;
            xt(xon, 1, &mut tx);
            let (jump, k_part, law_part, x_end, reads, xm) = KERNELS16.with(|kk| {
                let mut kk = kk.borrow_mut();
                let (whole, part) = &mut *kk;
                whole.timing = xon;
                part.timing = xon;
                whole.run(&inp);
                xt(xon, 2, &mut tx);
                jsample(&inp, s_a, tau, 0.0, &*whole);
                RUN_SUMS.with(|c| {
                    let mut x = c.get();
                    x[0] += 1.0;
                    x[1] += whole.points as f64;
                    x[2] += whole.pairs.len() as f64;
                    x[3] += whole.kept.len() as f64;
                    x[4] += whole.filon.len() as f64;
                    x[5] += whole.walk_rmax;
                    x[6] = x[6].max(whole.walk_rmax);
                    c.set(x);
                });
                if KCHK.load(std::sync::atomic::Ordering::Relaxed) {
                    let (dropped, all, k_drop) = (whole.pairs.len().saturating_sub(whole.kept.len() + whole.filon.len()), whole.pairs.len(), whole.kick);
                    let k_all = KCHK_KERNEL.with(|c| {
                        let mut c = c.borrow_mut();
                        crate::limit_f16::KEEP_ALL_HERE.with(|h| h.set(true));
                        c.run(&inp);
                        crate::limit_f16::KEEP_ALL_HERE.with(|h| h.set(false));
                        c.kick
                    });
                    let _ = all;
                    let kn = kh.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
                    let d: [f64; 3] = std::array::from_fn(|a| k_drop[a] - k_all[a]);
                    let d2: f64 = d.iter().map(|x| x * x).sum();
                    let k2: f64 = k_all.iter().map(|x| x * x).sum();
                    let along: f64 = (0..3).map(|a| d[a] * kh[a] / kn).sum();
                    KCHK_SUMS.with(|c| {
                        let mut x = c.get();
                        x[0] += 1.0;
                        x[1] += (dropped > 0) as u8 as f64;
                        x[2] += dropped as f64;
                        x[3] += d2;
                        x[4] += k2;
                        x[5] += along;
                        x[6] += along * along;
                        x[7] = x[7].max(d2.sqrt() / k2.sqrt().max(1e-300));
                        if d2 > 1e-6 * k2 {
                            x[8] += 1.0;
                            x[9] += (s_a > 0.0) as u8 as f64;
                        }
                        c.set(x);
                    });
                }
                let jump = whole.jump_time(&inp, target, 1e-12 * tau);
                xt(xon, 3, &mut tx);
                let mut centre = [0.0f64; 16];
                centre[..n].copy_from_slice(&whole.centre[..n]);
                let back = move |x: &mut Vec<C64>, s: f64| {
                    for (p, c) in x.iter_mut().enumerate() {
                        *c = *c * C64::cis(-centre[p] * s);
                    }
                };
                let end = jump.unwrap_or(len);
                // LIMIT_S part 3: a walk whose own error is not below the state itself (its e^Ω not resolved, or its
                // rounding as large as the result) carries no information: the existing step takes this step (the
                // prototype's fallback, an unwind without the panic hook)
                if crate::limit_f16::WALK_CTL.load(std::sync::atomic::Ordering::Relaxed) && !(whole.walk_err < 1.0) {
                    if WALK_UNRESOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                        eprintln!("LIMS3 unresolved: tau {tau:.4} piece {len:.4} from {s_a:.4} walk_err {:.3e} next-term {:.3e} rmax {:.3e} terms {} gaps {} points {}", whole.walk_err, whole.walk_lower, whole.walk_rmax, whole.walk_terms, whole.walk_gaps, whole.points);
                    }
                    std::panic::resume_unwind(Box::new("walk unresolved"));
                }
                if !whole.walk_err.is_finite() {
                    static SAID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                        eprintln!("LIMS3 walk not finite: tau {tau:.4} piece {len:.4} points {} gaps {} terms {} rmax {:.3e}", whole.points, whole.walk_gaps, whole.walk_terms, whole.walk_rmax);
                    }
                }
                kernel_err += whole.booked.max(tol) * end;
                if jump.is_none() {
                    // LIMIT_S part 3: the walk's rests (relative to the state) over the piece, as the existing step
                    // books its dense output's
                    kernel_err += whole.walk_err * end;
                }
                let wk_a = work;
                if whole.walk_gaps > 0 {
                    // the Taylor terms beyond the three the work counts, one block-dense product each
                    work += (whole.walk_terms as f64 - 3.0 * whole.walk_gaps as f64).max(0.0) * (n * n) as f64 * COMPLEX;
                }
                work += 8.0 * (n * n * n) as f64 * COMPLEX + (whole.points.max(1) * (3 * inp.gk.len() + 4 * sum_slots.len()) * n * n) as f64 * COMPLEX;
                if X2WORK.load(std::sync::atomic::Ordering::Relaxed) {
                    // LIMIT_S part 6 (`LIMS_X2WORK=1`): the exact Ω₂'s operations counted
                    work += whole.x2_ops * COMPLEX;
                }
                if crate::limit_s_fdress::FDRESS.load(std::sync::atomic::Ordering::Relaxed) {
                    // LIMIT_S part 7: the dressed quadrature's operations
                    work += whole.fd.ops * COMPLEX;
                }
                if WORK7.load(std::sync::atomic::Ordering::Relaxed) && whole.fest_discard > 0 {
                    // LIMIT_S part 7: the run a Filon rerun discarded
                    work += 8.0 * (n * n * n) as f64 * COMPLEX + (whole.fest_discard * (3 * inp.gk.len() + 4 * sum_slots.len()) * n * n) as f64 * COMPLEX;
                }
                if xon {
                    xw(0, work - wk_a);
                }
                let mut reads: Vec<(usize, f64, Vec<C64>, f64)> = Vec::new();
                while next_stop < stops.len() {
                    let u = fraction(stops[next_stop]);
                    let s = ((u + 0.5) * tau - s_a).max(0.0);
                    if s > end {
                        break;
                    }
                    let ln = whole.x_at(&inp, s, &mut buf);
                    let mut x = buf.clone();
                    back(&mut x, s);
                    reads.push((next_stop, u, x, ln));
                    next_stop += 1;
                }
                let mut xm = None;
                if x_mid.is_none() && half - s_a <= end {
                    let s = (half - s_a).max(0.0);
                    whole.x_at(&inp, s, &mut buf);
                    let mut x = buf.clone();
                    back(&mut x, s);
                    xm = Some(x);
                }
                match jump {
                    None => {
                        let mut x = whole.x_end.clone();
                        back(&mut x, len);
                        (None, whole.kick, whole.law, x, reads, xm)
                    }
                    Some(sj) => {
                        // the kick and the state at the jump: the kernel again on [s_a, s_a + s*]
                        let mut sj = sj;
                        let mut inp2 = In16 { tau: sj, gk: inp.gk.clone(), sums: inp.sums.clone(), grads: inp.grads.clone(), ..inp };
                        if PFRESH.load(std::sync::atomic::Ordering::Relaxed) {
                            // LIMIT_S part 4 (diagnostic): the run to s* by a kernel with nothing left from its last run
                            let mut fresh = crate::limit_f16::Kernel::default();
                            fresh.taylor = 3;
                            fresh.magnus2 = true;
                            *part = fresh;
                        }
                        xt(xon, 4, &mut tx);
                        part.run(&inp2);
                        xt(xon, 5, &mut tx);
                        jsample(&inp2, s_a, tau, 1.0, &*part);
                        if let Some(Some((dir, most))) = JDUMP.get() {
                            // LIMIT_S part 5 (diagnostic): the piece's input when the search and the run to s* disagree
                            let ia = whole.node_s.partition_point(|&t| t <= sj).max(1) - 1;
                            let search = whole.ln_norm_at(&inp, ia, sj, None);
                            if (search - part.law).abs() > 1e-3 {
                                let k = JDUMP_K.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if k < *most {
                                    use std::sync::atomic::Ordering::Relaxed;
                                    let meta = vec![s_a, tau, target, sj, search, part.law, whole.law, whole.points as f64, part.points as f64, crate::limit_f16::WALK_CTL.load(Relaxed) as u8 as f64, crate::limit_f16::AMP_BOUND.load(Relaxed) as u8 as f64, crate::limit_f16::KEEP_ALL.load(Relaxed) as u8 as f64, whole.walk_err, part.walk_err, whole.gap_err_at(sj), ia as f64];
                                    let _ = OwnedIn::of(&inp, meta).write(&format!("{dir}/j{k:03}.txt"));
                                }
                            }
                        }
                        if JCHK.load(std::sync::atomic::Ordering::Relaxed) {
                            let mut fresh = crate::limit_f16::Kernel::default();
                            fresh.taylor = 3;
                            fresh.magnus2 = true;
                            fresh.run(&inp2);
                            let d = (fresh.law - part.law).abs();
                            // and the piece's whole run by a fresh kernel against `whole`'s
                            let mut fw = crate::limit_f16::Kernel::default();
                            fw.taylor = 3;
                            fw.magnus2 = true;
                            fw.run(&inp);
                            let dw = (fw.law - whole.law).abs();
                            JCHK_SUMS.with(|c| {
                                let mut x = c.get();
                                x[6] += d;
                                x[7] = x[7].max(d);
                                x[8] += dw;
                                x[9] = x[9].max(dw);
                                c.set(x);
                            });
                        }
                        if JEXACT.load(std::sync::atomic::Ordering::Relaxed) {
                            // LIMIT_S part 4 (diagnostic): s* moved until the run to it meets the threshold's law (secant
                            // from the bracket's left node)
                            let ia = whole.node_s.partition_point(|&t| t <= sj).max(1) - 1;
                            let (mut s0, mut f0) = (whole.node_s[ia], whole.node_ln[ia] - target);
                            let mut f1 = part.law - target;
                            for _ in 0..8 {
                                if f1.abs() < 1e-10 || f1 == f0 {
                                    break;
                                }
                                let s2 = (sj - f1 * (sj - s0) / (f1 - f0)).clamp(1e-12 * len, len);
                                s0 = sj;
                                f0 = f1;
                                sj = s2;
                                inp2.tau = sj;
                                part.run(&inp2);
                                f1 = part.law - target;
                            }
                        }
                        {
                            use std::sync::atomic::Ordering::Relaxed;
                            let miss = (part.law - target).abs();
                            JUMP_MISS[0].fetch_add(1, Relaxed);
                            if miss > 1e-6 {
                                JUMP_MISS[1].fetch_add(1, Relaxed);
                            }
                            if miss.is_finite() {
                                JUMP_MISS[2].fetch_max(miss.to_bits(), Relaxed);
                            }
                            if JCHK.load(Relaxed) {
                                // the law at s* by a resolved run: four times the points, every pair
                                let (fine_law, fine_pts) = KCHK_KERNEL.with(|c| {
                                    let mut c = c.borrow_mut();
                                    c.force_points = (2 * part.points.max(whole.points)).min(60);
                                    crate::limit_f16::KEEP_ALL_HERE.with(|h| h.set(true));
                                    c.run(&inp2);
                                    crate::limit_f16::KEEP_ALL_HERE.with(|h| h.set(false));
                                    c.force_points = 0;
                                    (c.law, c.points)
                                });
                                let search = whole.ln_norm_at(&inp, whole.node_s.partition_point(|&t| t <= sj).max(1) - 1, sj, None);
                                let (dp, ds) = ((part.law - fine_law).abs(), (search - fine_law).abs());
                                JCHK_SUMS.with(|c| {
                                    let mut x = c.get();
                                    x[0] += 1.0;
                                    x[1] += dp;
                                    x[2] += ds;
                                    x[3] = x[3].max(dp);
                                    x[4] = x[4].max(ds);
                                    x[5] += (search - target).abs();
                                    c.set(x);
                                });
                                if dp.max(ds) > 1e-3 {
                                    // LIMIT_S part 5 (diagnostic): these pieces too (`LIMS_JDUMP`)
                                    if let Some(Some((dir, most))) = JDUMP.get() {
                                        let k = JDUMP_K.fetch_add(1, Relaxed);
                                        if k < *most {
                                            let ia = whole.node_s.partition_point(|&t| t <= sj).max(1) - 1;
                                            let meta = vec![s_a, tau, target, sj, search, part.law, whole.law, whole.points as f64, part.points as f64, crate::limit_f16::WALK_CTL.load(Relaxed) as u8 as f64, crate::limit_f16::AMP_BOUND.load(Relaxed) as u8 as f64, crate::limit_f16::KEEP_ALL.load(Relaxed) as u8 as f64, whole.walk_err, part.walk_err, whole.gap_err_at(sj), ia as f64, fine_law];
                                            let _ = OwnedIn::of(&inp, meta).write(&format!("{dir}/r{k:03}.txt"));
                                        }
                                    }
                                }
                                if dp.max(ds) > 1e-3 && JCHK_SAID.fetch_add(1, Relaxed) < 8 {
                                    let gap = whole.node_s.partition_point(|&t| t <= sj);
                                    eprintln!("LIMS4 jump check: s* {sj:.4e} of piece {len:.4e} (from {s_a:.4e}), gap {gap} of {} nodes [{:.4e}, {:.4e}]; target {target:.5e} search {search:.5e} part {:.5e} (points {}) resolved {fine_law:.5e} (points {fine_pts}); whole points {}", whole.node_s.len(), whole.node_s[gap.max(1) - 1], whole.node_s.get(gap).copied().unwrap_or(f64::NAN), part.law, part.points, whole.points);
                                }
                            }
                        }
                        if crate::limit_f16::WALK_CTL.load(std::sync::atomic::Ordering::Relaxed) && !(part.walk_err < 1.0) {
                            WALK_UNRESOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            std::panic::resume_unwind(Box::new("walk unresolved"));
                        }
                        // LIMIT_S part 3: the walk to the jump, and the jump search's partial gap (its Ω₂ left out)
                        kernel_err += part.walk_err * sj + whole.gap_err_at(sj) * sj;
                        let wk_b = work;
                        if part.walk_gaps > 0 {
                            work += (part.walk_terms as f64 - 3.0 * part.walk_gaps as f64).max(0.0) * (n * n) as f64 * COMPLEX;
                        }
                        let mut x = part.x_end.clone();
                        let mut c2 = [0.0f64; 16];
                        c2[..n].copy_from_slice(&part.centre[..n]);
                        for (p, c) in x.iter_mut().enumerate() {
                            *c = *c * C64::cis(-c2[p] * sj);
                        }
                        work += 8.0 * (n * n * n) as f64 * COMPLEX + (part.points.max(1) * (3 * inp.gk.len() + 4 * sum_slots.len()) * n * n) as f64 * COMPLEX;
                        if X2WORK.load(std::sync::atomic::Ordering::Relaxed) {
                            work += part.x2_ops * COMPLEX;
                        }
                        if crate::limit_s_fdress::FDRESS.load(std::sync::atomic::Ordering::Relaxed) {
                            work += part.fd.ops * COMPLEX;
                        }
                        if WORK7.load(std::sync::atomic::Ordering::Relaxed) && part.fest_discard > 0 {
                            work += 8.0 * (n * n * n) as f64 * COMPLEX + (part.fest_discard * (3 * inp.gk.len() + 4 * sum_slots.len()) * n * n) as f64 * COMPLEX;
                        }
                        if xon {
                            xw(1, work - wk_b);
                        }
                        (Some(sj), part.kick, part.law, x, reads, xm)
                    }
                }
            });
            xt(xon, 4, &mut tx);
            if xm.is_some() {
                x_mid = xm;
            }
            for (_, u, x, ln) in reads {
                let (rows, lifted, _) = ctx.rows(&mid, &x);
                let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
                let psi: Vec<C64> = to_psi(&x, u).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
                readings.push(Bystander { t: stops[readings.len()], rows, lifted, psi, jumps: state.jumps, log_norm: law_a + ln });
            }
            for a in 0..3 {
                kick_sum[a] += k_part[a];
            }
            if !x_end.iter().all(|c| c.re.is_finite() && c.im.is_finite()) {
                return Err(refuse("the propagated state is not a number".into()));
            }
            match jump {
                None => {
                    law_a += law_part;
                    x_a = x_end;
                    break;
                }
                Some(sj) => {
                    let u = (s_a + sj) / tau - 0.5;
                    let ph: Vec<C64> = (0..slots).map(|k| phase(k, u)).collect();
                    let (channels, w) = channels_at(&ctx.channels, &nodes, &lagrange(true, u), &ph);
                    work += w.0;
                    let (photon, _) = emit(&channels, model.classes(), model.atom().lab_map(), &x_end, &mut stream).map_err(StepError::Failed)?;
                    for a in 0..3 {
                        jump_kick[a] += photon.recoil[a] + photon.absorbed[a];
                    }
                    photons.push(photon.wave_number);
                    work += jump_work;
                    state.jumps += 1;
                    stream = Stream::new(ctx.seed, Purpose::Jump(state.jumps), ctx.trajectory);
                    log_threshold = stream.uniform().ln();
                    x_a = photon.state;
                    law_a = 0.0;
                    s_a += sj;
                    let at_jump: Vec3 = std::array::from_fn(|a| kh[a] + jump_kick[a]);
                    let (loss, _) = model.scene().loss_energy(&ctx.depths, &rh, &at_jump, &ctx.ground_populations(&x_a));
                    if loss.energy > loss.escape {
                        let t = t0 + s_a;
                        *state = State { t, r: rh, kappa: at_jump, psi: to_psi(&x_a, u), jumps: state.jumps, log_norm: 0.0, cut: None, pending: state.pending };
                        let path = Path { reference, t0, tau, r0: state.r, kappa0: state.kappa, drive: [0.0; 3], factor: [[0.0; 3]; 3], increment: [0.0; 3], moment: [0.0; 3], hbar_over_mass: hm };
                        return Ok(Stepped { deviation: deviation(&nodes, tau, kernel_err), unresolved: false, lost: Some(t), readings, photons, fast_account: (0.0, 0.0), walked, hazard: start_hazard, jump_work, path: Some(path), work: Work(work) });
                    }
                    if s_a >= tau * (1.0 - 1e-12) {
                        x_mid.get_or_insert_with(|| x_a.clone());
                        break;
                    }
                    if x_mid.is_none() && s_a >= half {
                        x_mid = Some(x_a.clone());
                    }
                }
            }
        }
        xt(xon, 6, &mut tx);
        if next_stop < stops.len() {
            let (rows, lifted, _) = ctx.rows(&mid, &x_a);
            let norm: f64 = x_a.iter().map(|c| c.norm_sqr()).sum();
            let psi: Vec<C64> = to_psi(&x_a, 0.5).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
            for &t in &stops[next_stop..] {
                readings.push(Bystander { t, rows: rows.clone(), lifted, psi: psi.clone(), jumps: state.jumps, log_norm: law_a });
            }
        }
        let dk: Vec3 = std::array::from_fn(|i| kick_sum[i] + tau * reference_gradient[i]);
        let x_m = x_mid.expect("the middle is passed");
        // the diffusion as the existing step takes it on an explicit model: the channels at the middle, the node's
        // second moment, the fast part (its non-positive part kept pending where `pending_on`)
        let mut t2 = tx;
        let (channels, w) = channels_at(&ctx.channels, &[&mid], &[1.0], &at_middle);
        work += w.0;
        let (gradient, w) = mid.gradient_moment(&at_middle, &x_m);
        work += w.0;
        xt2(xon, 0, &mut t2);
        let beat = nu.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let wk_f = work;
        let (fast_k, fast_account) = explicit_fast_part(nodes, [t0, tm, t0 + tau], &beats, &ctx.blocks, v, &state_doppler, beat, tau, &mut work)?;
        if xon {
            xw(2, work - wk_f);
        }
        xt2(xon, 1, &mut t2);
        let fast = Some((&fast_k.0, &fast_k.1));
        let (mut rate, drift, mut scale, w) = diffusion(&channels, model.classes(), &gradient, fast, &x_m);
        work += w.0;
        xt2(xon, 2, &mut t2);
        let mut pending_end = state.pending;
        if crate::noise::pending_on() {
            let within = crate::noise::LAST_WITHIN.with(|c| c.get());
            let cov: motion_core::Mat3 = std::array::from_fn(|a| std::array::from_fn(|b| state.pending[a][b] + tau * within[a][b]));
            let (drawn, pending) = crate::noise::split3(&cov);
            for a in 0..3 {
                for b in 0..3 {
                    rate[a][b] += drawn[a][b] / tau - within[a][b];
                }
                scale = scale.max(drawn[a][a] / tau);
            }
            if crate::noise::NX_RECORD.load(std::sync::atomic::Ordering::Relaxed) {
                crate::noise::NX_SUMS.with(|c| {
                    let mut x = c.get();
                    x[0] += tau * within[2][2];
                    x[1] += drawn[2][2];
                    x[2] += pending[2][2] - state.pending[2][2];
                    let size = (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).map(|(a, b)| (tau * within[a][b]).abs().max(cov[a][b].abs())).fold(0.0, f64::max);
                    let off = (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).map(|(a, b)| (drawn[a][b] + pending[a][b] - state.pending[a][b] - tau * within[a][b]).abs()).fold(0.0, f64::max);
                    if size > 0.0 {
                        x[3] = x[3].max(off / size);
                    }
                    c.set(x);
                });
            }
            pending_end = pending;
            work += 600.0;
        }
        let (lambda, w) = if crate::noise::pending_on() {
            crate::noise::factor_strict(&rate, scale, 4 * n + 13).map_err(|least| refuse(format!("the diffusion's rate is not positive semidefinite (least eigenvalue {least:.3e})")))?
        } else {
            factor(&rate, scale, 4 * n + 13)
        };
        work += w.0;
        if crate::noise::NX_RECORD.load(std::sync::atomic::Ordering::Relaxed) {
            crate::noise::NX_SUMS.with(|c| {
                let mut x = c.get();
                x[4] += tau * (0..3).map(|k| lambda[2][k] * lambda[2][k]).sum::<f64>();
                x[5] += tau;
                c.set(x);
            });
        }
        let (dw, dz, _) = brownian.increment(t0, t0 + tau);
        let (push, shift) = spreading(&reference, hm, tau, &through(&lambda, &dw), &through(&lambda, &dz));
        let change: Vec3 = std::array::from_fn(|a| dk[a] + jump_kick[a] + tau * drift[a] + push[a]);
        let k_mid: Vec3 = std::array::from_fn(|a| kh[a] + change[a]);
        let r_mid: Vec3 = std::array::from_fn(|a| rh[a] - hm * shift[a]);
        let (r1, k1, _) = reference.flow(&r_mid, &k_mid, half, hm);
        let psi = to_psi(&x_a, 0.5);
        let norm: f64 = psi.iter().map(|c| c.norm_sqr()).sum();
        if !(norm > 0.0 && norm.is_finite()) || !r1.iter().chain(&k1).all(|x| x.is_finite()) {
            return Err(refuse("the step's end is not a number".into()));
        }
        let sc = 1.0 / norm.sqrt();
        let path = Path { reference, t0, tau, r0: state.r, kappa0: state.kappa, drive: change.map(|c| c / tau), factor: lambda, increment: dw, moment: dz, hbar_over_mass: hm };
        *state = State { t: t0 + tau, r: r1, kappa: k1, psi: psi.iter().map(|c| c.scale(sc)).collect(), jumps: state.jumps, log_norm: law_a, cut: None, pending: pending_end };
        work += 6.0 * COMPLEX * elements as f64 + 6.0 * ELEMENTARY + 60.0 + n as f64 * (ELEMENTARY + 2.0 * COMPLEX);
        xt2(xon, 3, &mut t2);
        xt(xon, 7, &mut tx);
        if xon {
            xw(3, work);
        }
        Ok(Stepped { deviation: deviation(&nodes, tau, kernel_err), unresolved: false, lost: None, readings, photons, fast_account, walked, hazard: start_hazard, jump_work, path: Some(path), work: Work(work) })
    }
}

/// LIMIT_S part 5 (diagnostic, `LIMS_JDUMP=<dir>`): a piece whose jump search and run to s* disagree in ln N by more than
/// 1e-3 has its kernel input written to `<dir>/j<k>.txt` (the first `LIMS_JDUMP_N`, default 40) for the RK4 replay
/// (`limit_s_tests::limit_s_replay`). Read once a process (`mstep_init`).
pub(crate) static JDUMP: std::sync::OnceLock<Option<(String, usize)>> = std::sync::OnceLock::new();
static JDUMP_K: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// LIMIT_S part 5 (diagnostic, `LIMS_JSAMPLE=<dir>`): every `LIMS_JSAMPLE_EVERY`-th kernel run of the explicit step (whole
/// pieces and runs to s*) written to `<dir>/s<k>.txt` (at most `LIMS_JSAMPLE_N`) for `limit_s_tests::limit_s_check`.
pub(crate) static JSAMPLE: std::sync::OnceLock<Option<(String, usize, usize)>> = std::sync::OnceLock::new();
static JSAMPLE_K: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn jsample(inp: &crate::limit_f16::StepIn, s_a: f64, tau: f64, kind: f64, k: &crate::limit_f16::Kernel) {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(Some((dir, every, most))) = JSAMPLE.get() {
        let c = JSAMPLE_K.fetch_add(1, Relaxed);
        if c % every.max(&1) == 0 && c / every.max(&1) < *most {
            let mut meta = vec![s_a, tau, 0.0, 0.0, 0.0, 0.0, k.law, k.points as f64, 0.0, crate::limit_f16::WALK_CTL.load(Relaxed) as u8 as f64, crate::limit_f16::AMP_BOUND.load(Relaxed) as u8 as f64, crate::limit_f16::KEEP_ALL.load(Relaxed) as u8 as f64, k.walk_err, 0.0, 0.0, 0.0, f64::NAN];
            meta.push(kind);
            let _ = OwnedIn::of(inp, meta).write(&format!("{dir}/s{:05}.txt", c / every.max(&1)));
        }
    }
}

/// LIMIT_S part 5: an explicit kernel's input owned (written and read back bit for bit, f64 as hex bits), with the
/// step's facts about it (`meta`).
#[derive(Clone, Debug, Default)]
pub(crate) struct OwnedIn {
    pub n: usize,
    pub blocks: Vec<Vec<usize>>,
    pub g0: Vec<C64>,
    pub gk: Vec<([Option<Vec<C64>>; 3], f64, C64)>,
    pub sums: Vec<(f64, C64, Option<usize>)>,
    pub lag: (f64, f64),
    pub grads: Vec<[Vec<C64>; 3]>,
    pub tau: f64,
    pub x0: Vec<C64>,
    pub tol: f64,
    pub cap: Option<f64>,
    pub kick_scale: Option<f64>,
    pub meta: Vec<f64>,
}

impl OwnedIn {
    pub(crate) fn of(inp: &crate::limit_f16::StepIn, meta: Vec<f64>) -> OwnedIn {
        OwnedIn {
            n: inp.n,
            blocks: inp.blocks.to_vec(),
            g0: inp.g0.to_vec(),
            gk: inp.gk.iter().map(|(m, nu, p)| ([m[0].map(|x| x.to_vec()), m[1].map(|x| x.to_vec()), m[2].map(|x| x.to_vec())], *nu, *p)).collect(),
            sums: inp.sums.clone(),
            lag: inp.lag,
            grads: inp.grads.iter().map(|g| [g[0].to_vec(), g[1].to_vec(), g[2].to_vec()]).collect(),
            tau: inp.tau,
            x0: inp.x0.to_vec(),
            tol: inp.tol,
            cap: inp.cap,
            kick_scale: inp.kick_scale,
            meta,
        }
    }

    pub(crate) fn input(&self) -> crate::limit_f16::StepIn<'_> {
        crate::limit_f16::StepIn {
            n: self.n,
            blocks: &self.blocks,
            g0: &self.g0,
            gk: self.gk.iter().map(|(m, nu, p)| ([m[0].as_deref(), m[1].as_deref(), m[2].as_deref()], *nu, *p)).collect(),
            sums: self.sums.clone(),
            lag: self.lag,
            grads: self.grads.iter().map(|g| [g[0].as_slice(), g[1].as_slice(), g[2].as_slice()]).collect(),
            tau: self.tau,
            x0: &self.x0,
            tol: self.tol,
            cap: self.cap,
            kick_scale: self.kick_scale,
        }
    }

    pub(crate) fn write(&self, path: &str) -> std::io::Result<()> {
        let mut o = String::new();
        let f = |o: &mut String, x: f64| o.push_str(&format!("{:016x} ", x.to_bits()));
        let c = |o: &mut String, z: C64| {
            o.push_str(&format!("{:016x} {:016x} ", z.re.to_bits(), z.im.to_bits()));
        };
        let u = |o: &mut String, k: usize| o.push_str(&format!("{k} "));
        u(&mut o, self.n);
        u(&mut o, self.blocks.len());
        for b in &self.blocks {
            u(&mut o, b.len());
            for &p in b {
                u(&mut o, p);
            }
        }
        for z in &self.g0 {
            c(&mut o, *z);
        }
        u(&mut o, self.gk.len());
        for (m, nu, p) in &self.gk {
            for part in m {
                match part {
                    None => u(&mut o, 0),
                    Some(v) => {
                        u(&mut o, 1);
                        for z in v {
                            c(&mut o, *z);
                        }
                    }
                }
            }
            f(&mut o, *nu);
            c(&mut o, *p);
        }
        u(&mut o, self.sums.len());
        for (nu, p, j) in &self.sums {
            f(&mut o, *nu);
            c(&mut o, *p);
            u(&mut o, j.map_or(9, |j| j));
        }
        f(&mut o, self.lag.0);
        f(&mut o, self.lag.1);
        u(&mut o, self.grads.len());
        for g in &self.grads {
            for m in g {
                for z in m {
                    c(&mut o, *z);
                }
            }
        }
        f(&mut o, self.tau);
        for z in &self.x0 {
            c(&mut o, *z);
        }
        f(&mut o, self.tol);
        u(&mut o, self.cap.is_some() as usize);
        f(&mut o, self.cap.unwrap_or(0.0));
        u(&mut o, self.kick_scale.is_some() as usize);
        f(&mut o, self.kick_scale.unwrap_or(0.0));
        u(&mut o, self.meta.len());
        for &m in &self.meta {
            f(&mut o, m);
        }
        std::fs::write(path, o)
    }

    pub(crate) fn read(path: &str) -> OwnedIn {
        let text = std::fs::read_to_string(path).unwrap();
        let toks: Vec<&str> = text.split_whitespace().collect();
        let mut k = 0usize;
        fn next<'a>(t: &[&'a str], k: &mut usize) -> &'a str {
            *k += 1;
            t[*k - 1]
        }
        let ru = |k: &mut usize| -> usize { next(&toks, k).parse().unwrap() };
        let rf = |k: &mut usize| -> f64 { f64::from_bits(u64::from_str_radix(next(&toks, k), 16).unwrap()) };
        let rc = |k: &mut usize| -> C64 {
            let re = rf(k);
            C64::new(re, rf(k))
        };
        let n = ru(&mut k);
        let nb = ru(&mut k);
        let blocks: Vec<Vec<usize>> = (0..nb).map(|_| { let m = ru(&mut k); (0..m).map(|_| ru(&mut k)).collect() }).collect();
        let g0: Vec<C64> = (0..n * n).map(|_| rc(&mut k)).collect();
        let ngk = ru(&mut k);
        let gk = (0..ngk)
            .map(|_| {
                let m: [Option<Vec<C64>>; 3] = std::array::from_fn(|_| if ru(&mut k) == 1 { Some((0..n * n).map(|_| rc(&mut k)).collect()) } else { None });
                let nu = rf(&mut k);
                (m, nu, rc(&mut k))
            })
            .collect();
        let ns = ru(&mut k);
        let sums = (0..ns)
            .map(|_| {
                let nu = rf(&mut k);
                let p = rc(&mut k);
                let j = ru(&mut k);
                (nu, p, if j == 9 { None } else { Some(j) })
            })
            .collect();
        let lag = (rf(&mut k), rf(&mut k));
        let ng = ru(&mut k);
        let grads = (0..ng).map(|_| std::array::from_fn(|_| (0..n * n).map(|_| rc(&mut k)).collect())).collect();
        let tau = rf(&mut k);
        let x0 = (0..n).map(|_| rc(&mut k)).collect();
        let tol = rf(&mut k);
        let cap = if ru(&mut k) == 1 { Some(rf(&mut k)) } else { rf(&mut k); None };
        let kick_scale = if ru(&mut k) == 1 { Some(rf(&mut k)) } else { rf(&mut k); None };
        let nm = ru(&mut k);
        let meta = (0..nm).map(|_| rf(&mut k)).collect();
        OwnedIn { n, blocks, g0, gk, sums, lag, grads, tau, x0, tol, cap, kick_scale, meta }
    }
}

/// LIMIT_S part 6 (`LIMS_X2WORK=1`, default off: the counted work unchanged): the exact Ω₂'s operations (`Kernel::x2_ops`)
/// in the step's counted work.
pub(crate) static X2WORK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 7 (`LIMS_WORK7=1`, default off): the counted work made whole -- GX's pieces by the explicit kernel's own
/// formula, a Filon rerun's discarded run counted.
pub(crate) static WORK7: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 7: the explicit kernel's counted work of one run (n states, its coupling and summed slots).
pub(crate) fn run_work16(k: &crate::limit_f16::Kernel, n: usize, slots: usize, sums: usize) -> f64 {
    let per_point = (3 * slots + 4 * sums) * n * n;
    let mut w = 8.0 * (n * n * n) as f64 * COMPLEX + (k.points.max(1) * per_point) as f64 * COMPLEX;
    if k.walk_gaps > 0 {
        w += (k.walk_terms as f64 - 3.0 * k.walk_gaps as f64).max(0.0) * (n * n) as f64 * COMPLEX;
    }
    if X2WORK.load(std::sync::atomic::Ordering::Relaxed) {
        w += k.x2_ops * COMPLEX;
    }
    if crate::limit_s_fdress::FDRESS.load(std::sync::atomic::Ordering::Relaxed) {
        w += k.fd.ops * COMPLEX;
    }
    if k.fest_discard > 0 {
        w += 8.0 * (n * n * n) as f64 * COMPLEX + (k.fest_discard * per_point) as f64 * COMPLEX;
    }
    w
}
/// LIMIT_S part 6 (`LIMS_GX=1`, default off): a G model's steps with a coupling slot by the explicit kernel (`limit_f16`,
/// each slot's generator its constant part, every sum slot unweighted), its pieces as the explicit step's (the run to s*,
/// the kernel again after a jump; no remainder): one walk, one Ω₂, one pair rule, one booking for both kinds of model.
pub(crate) static GX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
