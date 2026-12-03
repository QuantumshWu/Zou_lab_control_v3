// LIMIT STUDY F (research only, included into step.rs under cfg(test)): the step with the known-frequency kernel in
// place of the picture, the panels and the jump search. Everything else -- the reference, the middle node, the
// prediction, the Doppler frame, the photon, the loss, the kick's reference part, the diffusion, the Brownian increment
// and the second half flow -- is the existing code's, unchanged. G models only (one node).

/// The switch: `Step::attempt` hands G models to `attempt_kernel`.
pub(crate) static KERNEL_STEP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    static KERNELS: std::cell::RefCell<(crate::limit_f::Kernel, crate::limit_f::Kernel)> = std::cell::RefCell::new({
        let mut a = crate::limit_f::Kernel::default();
        a.taylor = 3;
        a.magnus2 = true;
        a.timing = std::env::var("LIMF_KTIME").is_ok();
        a.warm = std::env::var("LIMF_WARM").is_ok();
        a.small_store = std::env::var("LIMF_SMALLSTORE").is_ok();
        a.force_points = std::env::var("LIMF_FPTS").ok().map_or(0, |v| v.parse().unwrap());
        let mut b = crate::limit_f::Kernel::default();
        b.taylor = 3;
        b.magnus2 = true;
        b.warm = std::env::var("LIMF_WARM").is_ok();
        b.small_store = std::env::var("LIMF_SMALLSTORE").is_ok();
        (a, b)
    });
}

thread_local! {
    /// LIMIT_S part 5 (diagnostic): the G step's pair check's own kernel
    static GKCHK_KERNEL: std::cell::RefCell<crate::limit_f::Kernel> = std::cell::RefCell::new({
        let mut a = crate::limit_f::Kernel::default();
        a.taylor = 3;
        a.magnus2 = true;
        a
    });
}

thread_local! {
    /// ns per part: reference, node, prelude, kernel (whole), kernel (before the jump), jumps, diffusion, brownian, end, steps
    pub(crate) static KT: std::cell::Cell<[u64; 10]> = const { std::cell::Cell::new([0; 10]) };
}
thread_local! {
    /// LIMIT F round 27: the jumps-and-readings part split (ns, calls): jump time, readings' x, middle's x, readings'
    /// rows, channels + emit, loss, remainder, end readings, other
    pub(crate) static JT: std::cell::Cell<[u64; 18]> = const { std::cell::Cell::new([0; 18]) };
}
#[inline]
fn jt(i: usize, t: std::time::Instant) {
    let d = t.elapsed().as_nanos() as u64;
    JT.with(|c| {
        let mut a = c.get();
        a[i] += d;
        a[9 + i] += 1;
        c.set(a);
    });
}
fn kt(i: usize, t: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    let d = (now - *t).as_nanos() as u64;
    *t = now;
    KT.with(|c| {
        let mut a = c.get();
        a[i] += d;
        c.set(a);
    });
}

/// The kernel's tolerance for the step (`limit_f::StepIn::tol`).
pub(crate) static KERNEL_TOL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3E45798EE2308C3A); // 1e-8

/// LIMIT_S part 3's designed handover: a walk whose own error is not below the state itself carries no information and
/// the existing step takes this step. It leaves the kernel's nested pieces by an unwind without the panic hook, with
/// this payload alone; `attempt_mstep` takes only it.
pub(crate) struct WalkHandover;

thread_local! {
    /// LIMIT_S: the existing step for this attempt (the walk's handover).
    pub(crate) static KERNEL_STEP_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Step {
    /// LIMIT_S: the prototype's step. CHECK8 §6: a failure inside the kernel (its block decomposition) is the step's
    /// failure, reported with its reason (`StepError::Failed`), the state as it came. The one handover kept is the
    /// designed one (`WalkHandover`: the existing step takes this step, counted in `WALK_UNRESOLVED`); any other unwind
    /// is a defect and goes on (before, every panic was caught here and the step silently redone by the existing step).
    pub(crate) fn attempt_mstep(&self, ctx: &Context, state: &mut State, brownian: &mut Brownian, stops: &[f64]) -> Result<Stepped, StepError> {
        let saved = state.clone();
        let clock = std::time::Instant::now();
        let cyc0 = motion_core::kt::tcyc();
        let start = (state.t, state.r, state.kappa, state.jumps);
        crate::limit_f::take_kernel_failure();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.attempt_kernel(ctx, state, brownian, stops)));
        if let Some(why) = crate::limit_f::take_kernel_failure() {
            *state = saved;
            return Err(StepError::Failed(why));
        }
        let r = match caught {
            Ok(r) => r,
            Err(payload) if payload.is::<WalkHandover>() => {
                *state = saved;
                KERNEL_STEP_OFF.with(|c| c.set(true));
                let r = self.attempt(ctx, state, brownian, stops);
                KERNEL_STEP_OFF.with(|c| c.set(false));
                return r;
            }
            Err(payload) => std::panic::resume_unwind(payload),
        };
        // LIMIT_S diagnosis: a step far slower than any normal one (> 20 ms), with its inputs
        let dt = clock.elapsed().as_secs_f64();
        if dt > 0.02 {
            // part 2: the thread's own cycles in the step (the time it ran, not the wall) and the stops in it
            let cyc = motion_core::kt::tcyc().wrapping_sub(cyc0) as f64;
            eprintln!("LIMS slow step {:.3} s ({:.1} Mcyc own, {} stops): t {} tau {} r {:?} kappa {:?} jumps {} -> {} n {} explicit {} split {} blocks {:?}", dt, cyc / 1e6, stops.len(), start.0, self.tau, start.1, start.2, start.3, state.jumps, state.psi.len(), ctx.explicit, ctx.model.split().split, ctx.blocks);
        }
        r
    }

    pub(crate) fn attempt_kernel(&self, ctx: &Context, state: &mut State, brownian: &mut Brownian, stops: &[f64]) -> Result<Stepped, StepError> {
        if ctx.explicit {
            // LIMIT_S part 2 (`LIMF_X=1`): the explicit models' whole step
            return self.attempt_kernel_explicit(ctx, state, brownian, stops);
        }
        use crate::limit_f::StepIn;
        let _pstep = crate::prof::section(crate::prof::Id::Step);
        let (tau, model, hm) = (self.tau, ctx.model, ctx.hbar_over_mass);
        let (half, t0) = (0.5 * tau, state.t);
        let tm = t0 + half;
        let refuse = |reason: String| StepError::Refused(Refused { t: t0, reason }, Work(0.0));
        let tol = f64::from_bits(KERNEL_TOL.load(std::sync::atomic::Ordering::Relaxed));
        let mut clk = std::time::Instant::now();
        KT.with(|c| { let mut a = c.get(); a[9] += 1; c.set(a); });
        // A: the reference, the middle node, the prediction, the frame (as `attempt`).
        let _pr = crate::prof::section(crate::prof::Id::Reference);
        crate::reference::REF_SCOPE.with(|c| c.set(true));
        let made = Reference::at(&|p| ctx.potential(p), &state.r, &state.kappa, half, hm);
        crate::reference::REF_SCOPE.with(|c| c.set(false));
        let (reference, (rh, kh), w_ref) = made.map_err(|(e, _)| refuse(e))?;
        // LIMIT_S: the counted work (the product's units: `COMPLEX` a complex multiply-add) and the kernel's own error
        // ∫ (relative) ds over the step's pieces, booked as the existing step books its dense output's (`deviation`).
        let mut work = w_ref.0;
        let mut kernel_err = 0.0f64;
        drop(_pr);
        kt(0, &mut clk);
        let mid = {
            struct Scope;
            impl Drop for Scope {
                fn drop(&mut self) {
                    motion_model::limit_a_counters::SCOPE.with(|c| c.set(false));
                }
            }
            motion_model::limit_a_counters::SCOPE.with(|c| c.set(true));
            let _scope = Scope;
            node_at(model, &rh, &kh, tm, Making { lift: !stops.is_empty(), probes: motion_model::Probing::NONE }).map_err(StepError::Failed)?
        };
        // CHECK8 research (default off): the sparse frozen-point estimate on G's own step (a bystander).
        if crate::check8::sparse_on() {
            crate::check8::sparse_hook(&mid, model, ctx.trajectory, t0, tau, stops);
        }
        work += mid.work().0;
        kt(1, &mut clk);
        let (n, slots) = (mid.dimension(), mid.beats().len());
        let beats: Vec<f64> = mid.beats().iter().map(|b| b.value).collect();
        let at_middle: Vec<C64> = beats.iter().map(|b| C64::cis(-b * tm)).collect();
        let norm0: f64 = state.psi.iter().map(|c| c.norm_sqr()).sum();
        let reference_gradient = reference.force_at(&rh);
        // the slots with any number (the rest are empty in the model's structure): taken from the first node of the
        // model and kept (`REUSE`), else found on every node
        let nonzero_ = |m: &[C64]| m.iter().any(|z| *z != C64::ZERO);
        let key = (model as *const Model as usize) ^ (mid.beats().len() << 48) ^ (mid.dimension() << 58);
        // LIMIT_S: the slots found on every node (a cache from one thread's first node would make the step depend on the
        // threads' order where a slot is zero at one node and not at another; `LIMF_SLOTCACHE=1` keeps it)
        let cached = SLOT_CACHE.load(std::sync::atomic::Ordering::Relaxed).then(|| ACTIVE.with(|a| a.borrow().as_ref().filter(|c| c.0 == key).map(|c| c.1.clone()))).flatten();
        let used: Vec<usize> = match cached {
            Some(u) => u,
            None => {
                let u: Vec<usize> = (0..slots).filter(|&k| k == 0 || nonzero_(mid.generator(k)) || nonzero_(mid.decay(k)) || (0..3).any(|i| nonzero_(mid.gradient(i, k)))).collect();
                if SLOT_CACHE.load(std::sync::atomic::Ordering::Relaxed) {
                    ACTIVE.with(|a| *a.borrow_mut() = Some((key, u.clone())));
                }
                u
            }
        };
        let mut predicted = [0.0; 3];
        for (i, p) in predicted.iter_mut().enumerate() {
            let mut f = 0.0;
            for &k in &used {
                f += (at_middle[k] * ctx.pattern.form(mid.gradient(i, k), &state.psi)).re;
            }
            *p = tau * (-f / norm0 + reference_gradient[i]);
        }
        work += 3.0 * used.len() as f64 * COMPLEX * (n * n + n) as f64 + slots as f64 * ELEMENTARY;
        let elements: usize = mid.classes().iter().flat_map(|c| c.components.iter()).map(|c| c.entries.len()).sum();
        let gathered_n = mid.classes().iter().map(|c| c.components.len()).sum::<usize>();
        let jump_work = 4.0 * COMPLEX * elements as f64 + COMPLEX * (n * n) as f64 * gathered_n as f64 * 4.0 + 9.0 * COMPLEX * n as f64 + 2.0 * (3.0 * ELEMENTARY + 30.0) + 12.0 * n as f64 + 2.0 * ELEMENTARY;
        let kp: Vec3 = std::array::from_fn(|a| kh[a] + 0.5 * predicted[a]);
        let v: Vec3 = kp.map(|k| hm * k);
        let state_doppler: Vec<f64> = ctx.waves.iter().map(|k| k[0] * v[0] + k[1] * v[1] + k[2] * v[2]).collect();
        let nu: Vec<f64> = (0..slots).map(|k| beats[k] - ctx.beats.get(k).map_or(0.0, |(c, _)| ctx.doppler(c, &kp))).collect();
        let to_x = |psi: &[C64], s: f64| -> Vec<C64> { psi.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(-d * tau * s)).collect() };
        let to_psi = |x: &[C64], s: f64| -> Vec<C64> { x.iter().zip(&state_doppler).map(|(c, d)| *c * C64::cis(d * tau * s)).collect() };
        let x0 = to_x(&state.psi, -0.5);
        let phase = |k: usize, u: f64| at_middle[k] * C64::cis(-nu[k] * tau * u);
        let nonzero = |m: &[C64]| m.iter().any(|z| *z != C64::ZERO);
        let active: Vec<usize> = used.iter().copied().filter(|&k| k > 0 && (nonzero(mid.generator(k)) || (0..3).any(|i| nonzero(mid.gradient(i, k))))).collect();
        let (intensity, _) = model.scene().light().intensity_share(&rh);
        let mut walked = Walked::default();
        walked.note(&mid.kappa, intensity);
        let split = model.split();
        let certificate = split.split.then(|| (model.reach(), split.kappa_split.as_slice()));
        let start_hazard = {
            let norm: f64 = x0.iter().map(|c| c.norm_sqr()).sum();
            let mut h = 0.0;
            for &k in &used {
                h += (phase(k, -0.5) * ctx.pattern.form(mid.decay(k), &x0)).re;
            }
            h / norm
        };
        if !resolved(ctx.limit, certificate, start_hazard, intensity, &kh) {
            return Ok(Stepped { deviation: (0.0, 0.0), unresolved: true, lost: None, readings: Vec::new(), photons: Vec::new(), fast_account: (0.0, 0.0), walked, hazard: start_hazard, jump_work, path: None, work: Work(work) });
        }
        // B: the kernel on [0, τ] in pieces split at the jumps.
        let mut g0 = mid.generator(0).to_vec();
        for (s, d) in state_doppler.iter().enumerate() {
            g0[s * n + s] += C64::real(*d);
        }
        let mut grads: Vec<[&[C64]; 3]> = vec![[mid.gradient(0, 0), mid.gradient(1, 0), mid.gradient(2, 0)]];
        for &k in &active {
            grads.push([mid.gradient(0, k), mid.gradient(1, k), mid.gradient(2, k)]);
        }
        kt(2, &mut clk);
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
        loop {
            pieces += 1;
            if pieces > 10_000 {
                // LIMIT_S diagnosis: a step that does not end (printed once a thread)
                thread_local! { static SAID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
                if !SAID.with(|c| c.replace(true)) {
                    eprintln!("LIMS stuck step: t0 {t0} tau {tau} s_a {s_a} n {n} blocks {:?} split {} slots {slots} active {} jumps {} law {law_a} threshold {log_threshold} hazard {start_hazard} x {:?}", ctx.blocks, model.split().split, active.len(), state.jumps, x_a.iter().map(|c| c.norm_sqr()).collect::<Vec<_>>());
                }
                return Err(refuse("the prototype's step does not end".into()));
            }
            let len = tau - s_a;
            let u0 = s_a / tau - 0.5;
            let gk: Vec<(&[C64], f64, C64)> = active.iter().map(|&k| (mid.generator(k), nu[k] * 1.0, phase(k, u0))).collect();
            // ν in the kernel's time unit (µs): H_k = e^{−iν_k s}
            let gk: Vec<(&[C64], f64, C64)> = gk.into_iter().map(|(g, nk, p)| (g, nk, p)).collect();
            let x_seg = x_a.clone();
            let inp = StepIn { n, blocks: &ctx.blocks, g0: &g0, gk, grads: grads.clone(), tau: len, x0: &x_seg, tol, cap: None, kick_scale: KICK_SCALED.load(std::sync::atomic::Ordering::Relaxed).then(|| predicted.iter().map(|p| p.abs()).fold(0.0, f64::max).max(1e-6)), harmonic: 0.0 };
            // LIMIT F round 26: no coupling in the step -- the kernel's closed-form limit (`limit_f_closed`)
            let closed_on = CLOSED.load(std::sync::atomic::Ordering::Relaxed) && inp.gk.is_empty();
            let ke0 = kernel_err;
            let outcome = if closed_on { KERNELS.with(|kk| CLOSEDK.with(|cc| {
                let mut kk = kk.borrow_mut();
                let (whole, part) = &mut *kk;
                let mut cl = cc.borrow_mut();
                if s_a == 0.0 {
                    whole.reuse = false;
                    whole.keep_rule = false;
                    whole.decomp_only = true;
                    whole.run(&inp);
                    whole.decomp_only = false;
                    cl.prepare(whole, &inp);
                }
                cl.start(&x_seg);
                let target = log_threshold - law_a;
                let jump = cl.jump(target, len, 1e-12 * tau);
                let end = jump.unwrap_or(len);
                let kick = cl.kick_on(0.0, end, inp.kick_scale.unwrap_or(0.0));
                kernel_err += cl.est.max(tol) * end;
                work += if s_a == 0.0 { 8.0 * (n * n * n) as f64 * COMPLEX } else { 0.0 } + 3.0 * (cl.m * n * n) as f64 * COMPLEX;
                kt(3, &mut clk);
                let mut centre = [0.0f64; 16];
                centre[..n].copy_from_slice(&whole.centre[..n]);
                let back = move |x: &mut Vec<C64>, s: f64| {
                    for (p, c) in x.iter_mut().enumerate() {
                        *c = *c * C64::cis(-centre[p] * s);
                    }
                };
                let mut reads: Vec<(usize, f64, Vec<C64>, f64)> = Vec::new();
                while next_stop < stops.len() {
                    let u = fraction(stops[next_stop]);
                    let s = ((u + 0.5) * tau - s_a).max(0.0);
                    if s > end {
                        break;
                    }
                    let ln = cl.x_at(s, &mut buf);
                    let mut x = buf.clone();
                    back(&mut x, s);
                    reads.push((next_stop, u, x, ln));
                    next_stop += 1;
                }
                let mut xm = None;
                if x_mid.is_none() && half - s_a <= end {
                    let s = half - s_a;
                    cl.x_at(s, &mut buf);
                    let mut x = buf.clone();
                    back(&mut x, s);
                    xm = Some(x);
                }
                let law = cl.x_at(end, &mut buf);
                let mut x = buf.clone();
                back(&mut x, end);
                INTACT.with(|c| c.set(false));
                if CLCHK.load(std::sync::atomic::Ordering::Relaxed) {
                    // against the kernel on the same piece [0, end] (and the jump time against its search), and every
                    // CLRK-th piece RK4 as the third party
                    let inp2 = StepIn { tau: end, gk: inp.gk.clone(), grads: inp.grads.clone(), ..inp };
                    part.reuse = false;
                    part.keep_rule = false;
                    part.run(&inp2);
                    let sc = part.kick.iter().map(|v| v.abs()).fold(1e-300, f64::max);
                    let dk = (0..3).map(|i| (part.kick[i] - kick[i]).abs()).fold(0.0, f64::max);
                    let dl = (part.law - law).abs();
                    let eb = cl.eps_bins(end);
                    let kernel_kick = part.kick;
                    let mut djump = 0.0;
                    if jump.is_some() {
                        part.run(&inp);
                        if let Some(sj2) = part.jump_time(&inp, target, 1e-12 * tau) {
                            djump = (sj2 - end).abs() / tau;
                        } else {
                            djump = f64::INFINITY;
                        }
                    }
                    let mut rk = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
                    let every = CLRK.load(std::sync::atomic::Ordering::Relaxed);
                    let cnt = CLCOUNT.with(|c| { let v = c.get() + 1; c.set(v); v });
                    if every > 0 && cnt % every == 0 {
                        let nref = (CLRKN.load(std::sync::atomic::Ordering::Relaxed) as f64 * end / tau).max(2000.0) as usize;
                        let (kr, lr) = rk4_kick(&inp2, &centre[..n], nref);
                        let (kr2, _) = rk4_kick(&inp2, &centre[..n], 2 * nref);
                        let skr = kr2.iter().map(|v| v.abs()).fold(1e-300, f64::max);
                        let a = (0..3).map(|i| (kr2[i] - kick[i]).abs()).fold(0.0, f64::max) / skr;
                        let b = (0..3).map(|i| (kr2[i] - kernel_kick[i]).abs()).fold(0.0, f64::max) / skr;
                        let c = (0..3).map(|i| (kr2[i] - kr[i]).abs()).fold(0.0, f64::max) / skr;
                        rk = (a, b, (lr - law).abs(), c);
                        // the same piece at fixed m against RK4 (2n): the order the account needs
                        let mut row = [f64::NAN; 12];
                        for (j, &mm) in CLMS.iter().enumerate() {
                            let (km, em) = cl.kick_fixed(0.0, end, mm);
                            row[j] = (0..3).map(|i| (kr2[i] - km[i]).abs()).fold(0.0, f64::max) / skr;
                            row[6 + j] = em / skr;
                        }
                        CLMROWS.with(|c| c.borrow_mut().push((row, eb)));
                    }
                    CLDIFF.with(|c| c.borrow_mut().push([dk / sc, dl, djump, eb[0], eb[1], eb[2], eb[3], cl.est / sc, cl.m as f64, rk.0, rk.1, rk.2, rk.3, end / tau]));
                }
                (jump, kick, law, x, reads, xm)
            })) } else if GX.load(std::sync::atomic::Ordering::Relaxed) { KERNELS16.with(|kk| {
                // LIMIT_S part 6 (`LIMS_GX=1`): the explicit kernel on the G piece, pieces as the explicit step's
                let mut kk = kk.borrow_mut();
                let (whole, part) = &mut *kk;
                let mut sums: Vec<(f64, C64, Option<usize>)> = vec![(0.0, C64::ONE, None)];
                sums.extend(inp.gk.iter().map(|g| (g.1, g.2, None)));
                let inp16 = crate::limit_f16::StepIn { n, blocks: &ctx.blocks, g0: &g0, gk: inp.gk.iter().map(|g| ([Some(g.0), None, None], g.1, g.2)).collect(), sums, lag: (0.0, 1.0), grads: inp.grads.clone(), tau: len, x0: &x_seg, tol, cap: None, kick_scale: inp.kick_scale };
                whole.timing = KT16.load(std::sync::atomic::Ordering::Relaxed);
                whole.run(&inp16);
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
                GX_SUMS.with(|c| {
                    let mut x = c.get();
                    x[0] += 1.0;
                    x[1] += whole.walk_terms as f64;
                    x[2] += whole.walk_gaps as f64;
                    x[3] += whole.x2_ops;
                    x[4] += whole.walk_err;
                    x[7] += whole.x2_small.len() as f64;
                    c.set(x);
                });
                INTACT.with(|c| c.set(false));
                let target = log_threshold - law_a;
                let jump = whole.jump_time(&inp16, target, 1e-12 * tau);
                let mut centre = [0.0f64; 16];
                centre[..n].copy_from_slice(&whole.centre[..n]);
                let back = move |x: &mut Vec<C64>, s: f64| {
                    for (p, c) in x.iter_mut().enumerate() {
                        *c = *c * C64::cis(-centre[p] * s);
                    }
                };
                let end = jump.unwrap_or(len);
                if crate::limit_f16::WALK_CTL.load(std::sync::atomic::Ordering::Relaxed) && !(whole.walk_err < 1.0) {
                    WALK_UNRESOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    std::panic::resume_unwind(Box::new(WalkHandover));
                }
                kernel_err += whole.booked.max(tol) * end;
                if jump.is_none() {
                    kernel_err += whole.walk_err * end;
                }
                let gw = |k: &crate::limit_f16::Kernel| -> f64 {
                    (k.walk_terms as f64 - 3.0 * k.walk_gaps as f64).max(0.0) * (n * n) as f64 * COMPLEX + if X2WORK.load(std::sync::atomic::Ordering::Relaxed) { k.x2_ops * COMPLEX } else { 0.0 }
                };
                work += if WORK7.load(std::sync::atomic::Ordering::Relaxed) {
                    // LIMIT_S part 7: GX's run by the explicit kernel's own count
                    run_work16(&*whole, n, inp16.gk.len(), inp16.sums.len())
                } else {
                    (if s_a == 0.0 { 8.0 * (n * n * n) as f64 * COMPLEX } else { 0.0 }) + (whole.points.max(1) * (inp.gk.len() + 4) * n * n) as f64 * COMPLEX + gw(&*whole)
                };
                let mut reads: Vec<(usize, f64, Vec<C64>, f64)> = Vec::new();
                while next_stop < stops.len() {
                    let u = fraction(stops[next_stop]);
                    let s = ((u + 0.5) * tau - s_a).max(0.0);
                    if s > end {
                        break;
                    }
                    let ln = whole.x_at(&inp16, s, &mut buf);
                    let mut x = buf.clone();
                    back(&mut x, s);
                    reads.push((next_stop, u, x, ln));
                    next_stop += 1;
                }
                let mut xm = None;
                if x_mid.is_none() && half - s_a <= end {
                    let s = (half - s_a).max(0.0);
                    whole.x_at(&inp16, s, &mut buf);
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
                        let inp2 = crate::limit_f16::StepIn { tau: sj, gk: inp16.gk.clone(), sums: inp16.sums.clone(), grads: inp16.grads.clone(), ..inp16 };
                        part.timing = KT16.load(std::sync::atomic::Ordering::Relaxed);
                        part.run(&inp2);
                        GX_SUMS.with(|c| {
                            let mut x = c.get();
                            x[5] += 1.0;
                            x[6] += part.points as f64;
                            c.set(x);
                        });
                        if crate::limit_f16::WALK_CTL.load(std::sync::atomic::Ordering::Relaxed) && !(part.walk_err < 1.0) {
                            WALK_UNRESOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            std::panic::resume_unwind(Box::new(WalkHandover));
                        }
                        kernel_err += part.walk_err * sj + whole.gap_err_at(sj) * sj;
                        work += if WORK7.load(std::sync::atomic::Ordering::Relaxed) {
                            run_work16(&*part, n, inp16.gk.len(), inp16.sums.len())
                        } else {
                            (part.points.max(1) * (inp.gk.len() + 4) * n * n) as f64 * COMPLEX + gw(&*part)
                        };
                        let mut x = part.x_end.clone();
                        let mut c2 = [0.0f64; 16];
                        c2[..n].copy_from_slice(&part.centre[..n]);
                        for (p, c) in x.iter_mut().enumerate() {
                            *c = *c * C64::cis(-c2[p] * sj);
                        }
                        (Some(sj), part.kick, part.law, x, reads, xm)
                    }
                }
            }) } else { KERNELS.with(|kk| {
                let mut kk = kk.borrow_mut();
                let (whole, part) = &mut *kk;
                whole.reuse = REUSE.load(std::sync::atomic::Ordering::Relaxed) && s_a > 0.0;
                whole.keep_rule = KEEPRULE.load(std::sync::atomic::Ordering::Relaxed) && s_a > 0.0;
                whole.run(&inp);
                if KCHK.load(std::sync::atomic::Ordering::Relaxed) && !whole.keep_rule {
                    // LIMIT_S part 5 (diagnostic, LIMS_KCHK=1 on a G model): the piece again with every pair kept,
                    // the kicks compared (`KCHK_SUMS`, the explicit step's format)
                    let dropped = whole.pairs.len().saturating_sub(whole.kept.len() + whole.filon.len());
                    let k_all = GKCHK_KERNEL.with(|c| {
                        let mut c = c.borrow_mut();
                        crate::limit_f16::KEEP_ALL_HERE.with(|h| h.set(true));
                        c.run(&inp);
                        crate::limit_f16::KEEP_ALL_HERE.with(|h| h.set(false));
                        c.kick
                    });
                    let k_drop = whole.kick;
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
                if whole.keep_rule && REMCHK.load(std::sync::atomic::Ordering::Relaxed) {
                    // the light piece (the step's rule kept) against a full kernel on the same piece
                    part.reuse = false;
                    part.keep_rule = false;
                    part.run(&inp);
                    let sc = part.kick.iter().map(|v| v.abs()).fold(1e-300, f64::max);
                    let dk = (0..3).map(|i| (part.kick[i] - whole.kick[i]).abs()).fold(0.0, f64::max) / sc;
                    let nx = part.x_end.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
                    let dx = part.x_end.iter().zip(&whole.x_end).map(|(a, b)| (*a - *b).norm_sqr()).sum::<f64>().sqrt() / nx;
                    let dl = (part.law - whole.law).abs();
                    REMDIFF.with(|c| c.borrow_mut().push((dk, dl, dx, 1 | ((whole.points as u8) << 1) | 0x80, s_a / tau)));
                }
                kt(3, &mut clk);
                let target = log_threshold - law_a;
                let tj = std::time::Instant::now();
                let jump = whole.jump_time(&inp, target, 1e-12 * tau);
                jt(0, tj);
                // the centres' phase back: x (the existing frame) = x̃·e^{−ics}
                let mut centre = [0.0f64; 16];
                centre[..n].copy_from_slice(&whole.centre[..n]);
                let back = move |x: &mut Vec<C64>, s: f64| {
                    for (p, c) in x.iter_mut().enumerate() {
                        *c = *c * C64::cis(-centre[p] * s);
                    }
                };
                let end = jump.unwrap_or(len);
                kernel_err += whole.booked.max(tol) * end;
                // LIMIT_S part 4: the walk's own rests (`LIMS_GWALK`; zero with it off)
                kernel_err += whole.walk_err * end;
                work += if s_a == 0.0 { 8.0 * (n * n * n) as f64 * COMPLEX } else { 0.0 } + (whole.points.max(1) * (inp.gk.len() + 4) * n * n) as f64 * COMPLEX;
                // the readings and the middle inside [s_a, s_a + end]
                let mut reads: Vec<(usize, f64, Vec<C64>, f64)> = Vec::new();
                while next_stop < stops.len() {
                    let u = fraction(stops[next_stop]);
                    let s = ((u + 0.5) * tau - s_a).max(0.0);
                    if s > end {
                        break;
                    }
                    let tj = std::time::Instant::now();
                    let ln = whole.x_at(&inp, s, &mut buf);
                    let mut x = buf.clone();
                    back(&mut x, s);
                    reads.push((next_stop, u, x, ln));
                    jt(1, tj);
                    next_stop += 1;
                }
                let mut xm = None;
                if x_mid.is_none() && half - s_a <= end {
                    let s = half - s_a;
                    let tj = std::time::Instant::now();
                    whole.x_at(&inp, s, &mut buf);
                    let mut x = buf.clone();
                    back(&mut x, s);
                    xm = Some(x);
                    jt(2, tj);
                }
                match jump {
                    None => {
                        let mut x = whole.x_end.clone();
                        back(&mut x, len);
                        (None, whole.kick, whole.law, x, reads, xm)
                    }
                    Some(sj) => {
                        // the sums before the jump: the kernel again on [0, s*]
                        let inp2 = StepIn { tau: sj, gk: inp.gk.clone(), grads: inp.grads.clone(), ..inp };
                        let partial = PARTIAL.load(std::sync::atomic::Ordering::Relaxed) && whole.prefix_sums(&inp, sj);
                        INTACT.with(|c| c.set(partial || !REUSE.load(std::sync::atomic::Ordering::Relaxed)));
                        if partial {
                            let ln = whole.x_at(&inp, sj, &mut buf);
                            if PCHECK.load(std::sync::atomic::Ordering::Relaxed) {
                                let kp = whole.kick;
                                part.run(&inp2);
                                if RK4CHK.load(std::sync::atomic::Ordering::Relaxed) {
                                    rk4_three(0, &inp2, &part.centre.clone(), &kp, &part.kick.clone(), sj / len, whole.filon.len(), whole.points, 40000.0 / tau);
                                }
                                let sc = part.kick.iter().map(|v| v.abs()).fold(1e-300, f64::max);
                                let d = (0..3).map(|i| (part.kick[i] - kp[i]).abs()).fold(0.0, |a: f64, b: f64| if b.is_nan() || a.is_nan() { f64::NAN } else { a.max(b) });
                                PCOUNT.with(|c| c.set(c.get() + 1));
                                if std::env::var("LIMF_PLOG").is_ok() {
                                    eprintln!("PLOG filon {} points {} s*/len {:.3} rel {:.2e}", whole.filon.len(), whole.points, sj / len, d / sc);
                                }
                                PDIFF.with(|c| {
                                    let (a, b) = c.get();
                                    c.set((if d.is_nan() { f64::NAN } else { a.max(d / sc) }, if d.is_nan() { f64::NAN } else { b.max(d) }));
                                });
                            }
                            part.kick = whole.kick;
                            part.law = ln;
                            part.x_end.clone_from(&buf);
                        } else if REUSE.load(std::sync::atomic::Ordering::Relaxed) {
                            whole.reuse = true;
                            whole.keep_rule = KEEPRULE.load(std::sync::atomic::Ordering::Relaxed);
                            whole.run(&inp2);
                            part.kick = whole.kick;
                            part.law = whole.law;
                            part.x_end.clone_from(&whole.x_end);
                        } else {
                            part.run(&inp2);
                        }
                        kt(4, &mut clk);
                        let mut x = part.x_end.clone();
                        back(&mut x, sj);
                        (Some(sj), part.kick, part.law, x, reads, xm)
                    }
                }
            }) };
            let (jump, k_part, law_part, x_end, reads, xm) = outcome;
            // LIMIT_S part 6 (diagnostic, `LIMS_JSAMPLE=<dir>`): this piece's input and what the step took from it
            if let Some(Some(_)) = JSAMPLE.get() {
                let end = jump.unwrap_or(len);
                let gx = !closed_on && GX.load(std::sync::atomic::Ordering::Relaxed);
                let (pts, nf) = if closed_on { CLOSEDK.with(|c| (c.borrow().m as f64, 0.0)) } else if gx { KERNELS16.with(|kk| { let k = kk.borrow(); (k.0.points as f64, k.0.filon.len() as f64) }) } else { KERNELS.with(|kk| { let k = kk.borrow(); (k.0.points as f64, k.0.filon.len() as f64) }) };
                // the centres of the kernel that made x(end) (with a jump under GX the run to s*: its own; else the whole's)
                let centre: Vec<f64> = if gx { KERNELS16.with(|kk| { let k = kk.borrow(); if jump.is_some() { k.1.centre[..n].to_vec() } else { k.0.centre[..n].to_vec() } }) } else { KERNELS.with(|kk| kk.borrow().0.centre[..n].to_vec()) };
                gsample(&inp, vec![s_a, tau, end, (kernel_err - ke0) / end.max(1e-300), law_part, k_part[0], k_part[1], k_part[2], if closed_on { 0.0 } else if gx { 3.0 } else { 1.0 }, jump.is_some() as u8 as f64, pts, nf], &x_end, &centre);
            }
            if xm.is_some() {
                x_mid = xm;
            }
            let tj = std::time::Instant::now();
            let nreads = reads.len();
            for (_, u, x, ln) in reads {
                let (rows, lifted, _) = ctx.rows(&mid, &x);
                let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
                let psi: Vec<C64> = to_psi(&x, u).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
                readings.push(Bystander { t: stops[readings.len()], rows, lifted, psi, jumps: state.jumps, log_norm: law_a + ln });
            }
            if nreads > 0 {
                jt(3, tj);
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
                    kt(5, &mut clk);
                    let tj = std::time::Instant::now();
                    let ph: Vec<C64> = (0..slots).map(|k| phase(k, u)).collect();
                    let efast = crate::photon::EFAST.load(std::sync::atomic::Ordering::Relaxed);
                    let fast = if efast {
                        let mut st2 = stream.clone();
                        let f = crate::photon::emit_fused(&ctx.channels, &mid, &ph, model.classes(), model.atom().lab_map(), &x_end, &mut st2);
                        if f.is_some() && crate::photon::ECHECK.load(std::sync::atomic::Ordering::Relaxed) {
                            let mut st3 = stream.clone();
                            let (channels, _) = channels_at(&ctx.channels, &[&mid], &[1.0], &ph);
                            if let (Ok((p_old, _)), Some(Ok((p_new, _)))) = (emit(&channels, model.classes(), model.atom().lab_map(), &x_end, &mut st3), f.as_ref()) {
                                let rel = |a: &[f64], b: &[f64]| { let s = a.iter().map(|v| v.abs()).fold(1e-300, f64::max); a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / s };
                                let st_o: Vec<f64> = p_old.state.iter().flat_map(|c| [c.re, c.im]).collect();
                                let st_n: Vec<f64> = p_new.state.iter().flat_map(|c| [c.re, c.im]).collect();
                                let d = rel(&p_old.recoil, &p_new.recoil).max(rel(&p_old.absorbed, &p_new.absorbed)).max(rel(&st_o, &st_n));
                                let differ = (p_old.class != p_new.class || p_old.part != p_new.part) as u64;
                                crate::photon::EDIFF.with(|c| { let v = c.get(); c.set((v.0 + 1, v.1.max(d), v.2 + differ, v.3)); });
                            }
                        }
                        if f.is_some() {
                            stream = st2;
                        } else {
                            crate::photon::EDIFF.with(|c| { let v = c.get(); c.set((v.0, v.1, v.2, v.3 + 1)); });
                        }
                        f
                    } else {
                        None
                    };
                    let (photon, _) = match fast {
                        Some(r) => r.map_err(StepError::Failed)?,
                        None => {
                            let (channels, _) = channels_at(&ctx.channels, &[&mid], &[1.0], &ph);
                            emit(&channels, model.classes(), model.atom().lab_map(), &x_end, &mut stream).map_err(StepError::Failed)?
                        }
                    };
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
                    jt(4, tj);
                    let tj = std::time::Instant::now();
                    let at_jump: Vec3 = std::array::from_fn(|a| kh[a] + jump_kick[a]);
                    let (loss, _) = model.scene().loss_energy(&ctx.depths, &rh, &at_jump, &ctx.ground_populations(&x_a));
                    jt(5, tj);
                    if loss.energy > loss.escape {
                        let t = t0 + s_a;
                        *state = State { t, r: rh, kappa: at_jump, psi: to_psi(&x_a, u), jumps: state.jumps, log_norm: 0.0, cut: None, pending: state.pending };
                        let path = Path { reference, t0, tau, r0: state.r, kappa0: state.kappa, drive: [0.0; 3], factor: [[0.0; 3]; 3], increment: [0.0; 3], moment: [0.0; 3], hbar_over_mass: hm };
                        return Ok(Stepped { deviation: deviation(&[&mid], tau, kernel_err), unresolved: false, lost: Some(t), readings, photons, fast_account: (0.0, 0.0), walked, hazard: start_hazard, jump_work, path: Some(path), work: Work(work) });
                    }
                    if s_a >= tau * (1.0 - 1e-12) {
                        x_mid.get_or_insert_with(|| x_a.clone());
                        break;
                    }
                    if x_mid.is_none() && s_a >= half {
                        x_mid = Some(x_a.clone());
                    }
                    // the piece after the jump from the walk's own gaps (`Kernel::remainder`), no second kernel
                    if REMAINDER.load(std::sync::atomic::Ordering::Relaxed) && next_stop >= stops.len() && INTACT.with(|c| c.get()) {
                        let half_rel = half - (s_a - sj);
                        let tj = std::time::Instant::now();
                        let done = KERNELS.with(|kk| {
                            let mut kk = kk.borrow_mut();
                            let (whole, part) = &mut *kk;
                            let xk: Vec<C64> = x_a.iter().enumerate().map(|(p, c)| *c * C64::cis(whole.centre[p] * sj)).collect();
                            if REMOLD.load(std::sync::atomic::Ordering::Relaxed) { whole.remainder_old(&inp, sj, &xk)?; } else { whole.remainder(&inp, sj, &xk)?; }
                            if whole.law <= log_threshold {
                                return None;
                            }
                            let xe: Vec<C64> = whole.x_end.iter().enumerate().map(|(p, c)| *c * C64::cis(-whole.centre[p] * len)).collect();
                            if let Some(Some(_)) = JSAMPLE.get() {
                                // LIMIT_S part 6 (diagnostic): the remainder piece [s*, len] as its own input (no booking)
                                let u0 = s_a / tau - 0.5;
                                let gk: Vec<(&[C64], f64, C64)> = active.iter().map(|&k| (mid.generator(k), nu[k], phase(k, u0))).collect();
                                let inp_r = StepIn { gk, grads: inp.grads.clone(), tau: len - sj, x0: &x_a, ..inp };
                                gsample(&inp_r, vec![s_a, tau, len - sj, if crate::limit_f::GBOOK.load(std::sync::atomic::Ordering::Relaxed) { tol + whole.rem_err } else { 0.0 }, whole.law, whole.kick[0], whole.kick[1], whole.kick[2], 2.0, 0.0, whole.points as f64, whole.filon.len() as f64], &xe, &whole.centre[..n]);
                            }
                            let xm: Option<Vec<C64>> = (half_rel > sj).then(|| whole.x_mid.iter().enumerate().map(|(p, c)| *c * C64::cis(-whole.centre[p] * half_rel)).collect());
                            if REMCHK.load(std::sync::atomic::Ordering::Relaxed) {
                                // the same piece by a second kernel on [s*, len] from the new state (the rerun's inputs)
                                let u0 = s_a / tau - 0.5;
                                let gk: Vec<(&[C64], f64, C64)> = active.iter().map(|&k| (mid.generator(k), nu[k], phase(k, u0))).collect();
                                let inp_r = StepIn { gk, grads: inp.grads.clone(), tau: len - sj, x0: &x_a, ..inp };
                                part.run(&inp_r);
                                if RK4CHK.load(std::sync::atomic::Ordering::Relaxed) {
                                    rk4_three(1, &inp_r, &part.centre.clone(), &whole.kick.clone(), &part.kick.clone(), sj / len, whole.filon.len(), whole.points, 40000.0 / tau);
                                }
                                let xr: Vec<C64> = part.x_end.iter().enumerate().map(|(p, c)| *c * C64::cis(-part.centre[p] * (len - sj))).collect();
                                let sc = part.kick.iter().map(|v| v.abs()).fold(1e-300, f64::max);
                                let dk = (0..3).map(|i| (part.kick[i] - whole.kick[i]).abs()).fold(0.0, f64::max) / sc;
                                let nx = xr.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
                                let dx = xr.iter().zip(&xe).map(|(a, b)| (*a - *b).norm_sqr()).sum::<f64>().sqrt() / nx;
                                let dl = (part.law - whole.law).abs();
                                let tag = (whole.has_coupling as u8) | ((whole.points as u8) << 1);
                                REMDIFF.with(|c| c.borrow_mut().push((dk, dl, dx, tag, sj / len)));
                                // LIMIT F round 24: the same kick difference against the step's kick (so far + this
                                // piece), with the piece's u and its Filon pairs' |κ|/m² range
                                let dka = (0..3).map(|i| (part.kick[i] - whole.kick[i]).abs()).fold(0.0, f64::max);
                                let ks = (0..3).map(|i| (kick_sum[i] + part.kick[i]).abs()).fold(1e-300, f64::max);
                                let mm = whole.points.max(1);
                                let (mut kmin, mut kmax) = (f64::INFINITY, 0.0f64);
                                for &(a, b) in &whole.filon {
                                    let d = (whole.lam[a as usize] - whole.lam[b as usize]).re;
                                    let k = (d * len * 0.5).abs() / (mm * mm) as f64;
                                    kmin = kmin.min(k);
                                    kmax = kmax.max(k);
                                }
                                REMX.with(|c| c.borrow_mut().push((dk, dka / ks, sj / len, whole.filon.len() as u8, kmin, kmax, mm as u8)));
                            }
                            Some((whole.kick, whole.law, xe, xm, whole.rem_err))
                        });
                        jt(6, tj);
                        if let Some((kr, lr, xe, xm, rem_err)) = done {
                            // LIMIT_S part 7 (`LIMS_GBOOK`): the remainder's walk rests over [s*, len] (zero with it off)
                            kernel_err += rem_err * (len - sj);
                            for a in 0..3 {
                                kick_sum[a] += kr[a];
                            }
                            law_a = lr;
                            x_a = xe;
                            if x_mid.is_none() {
                                if let Some(xm) = xm {
                                    x_mid = Some(xm);
                                }
                            }
                            REM_USED.with(|c| c.set(c.get() + 1));
                            break;
                        }
                        REM_FALLBACK.with(|c| c.set(c.get() + 1));
                    }
                }
            }
        }
        if next_stop < stops.len() {
            let tj = std::time::Instant::now();
            let (rows, lifted, _) = ctx.rows(&mid, &x_a);
            let norm: f64 = x_a.iter().map(|c| c.norm_sqr()).sum();
            let psi: Vec<C64> = to_psi(&x_a, 0.5).iter().map(|c| c.scale(1.0 / norm.sqrt())).collect();
            for &t in &stops[next_stop..] {
                readings.push(Bystander { t, rows: rows.clone(), lifted, psi: psi.clone(), jumps: state.jumps, log_norm: law_a });
            }
            jt(7, tj);
        }
        let dk: Vec3 = std::array::from_fn(|i| kick_sum[i] + tau * reference_gradient[i]);
        kt(5, &mut clk);
        let x_m = x_mid.expect("the middle is passed");
        let one = ONE_PASS.load(std::sync::atomic::Ordering::Relaxed);
        let gathered = one == 3;
        let channels = if gathered { Vec::new() } else { channels_at(&ctx.channels, &[&mid], &[1.0], &at_middle).0 };
        let (rate, drift, scale) = if gathered {
            let mut usedm = [false; 64];
            for &k in &used {
                if k < 64 {
                    usedm[k] = true;
                }
            }
            let got = crate::photon::diffusion_gathered(&ctx.channels, &mid, &at_middle, &usedm[..slots.max(1)], model.classes(), &x_m);
            if crate::photon::FUSED.load(std::sync::atomic::Ordering::Relaxed) && crate::photon::GATHER_CHECK.load(std::sync::atomic::Ordering::Relaxed) {
                crate::photon::FUSED.store(false, std::sync::atomic::Ordering::Relaxed);
                let gf = crate::photon::GATHER_FAST.swap(false, std::sync::atomic::Ordering::Relaxed);
                let old = crate::photon::diffusion_gathered(&ctx.channels, &mid, &at_middle, &usedm[..slots.max(1)], model.classes(), &x_m);
                crate::photon::FUSED.store(true, std::sync::atomic::Ordering::Relaxed);
                crate::photon::GATHER_FAST.store(gf, std::sync::atomic::Ordering::Relaxed);
                let cm = old.0.iter().flatten().map(|v| v.abs()).fold(1e-300, f64::max);
                let dm = old.1.iter().map(|v| v.abs()).fold(1e-300, f64::max);
                let ec = (0..9).map(|q| (old.0[q / 3][q % 3] - got.0[q / 3][q % 3]).abs()).fold(0.0, f64::max) / cm;
                let ed = (0..3).map(|i| (old.1[i] - got.1[i]).abs()).fold(0.0, f64::max) / dm.max(cm);
                crate::photon::GATHER_DIFF.with(|c| c.set(c.get().max(ec).max(ed)));
            }
            got
        } else if one == 0 {
            let (gradient, _) = mid.gradient_moment(&at_middle, &x_m);
            let (rate, drift, scale, _) = diffusion(&channels, model.classes(), &gradient, None, &x_m);
            (rate, drift, scale)
        } else {
            let got = diffusion_one(&channels, model.classes(), &x_m);
            if one == 2 {
                let (gradient, _) = mid.gradient_moment(&at_middle, &x_m);
                let (rate, drift, _, _) = diffusion(&channels, model.classes(), &gradient, None, &x_m);
                let cm = rate.iter().flatten().map(|v| v.abs()).fold(1e-300, f64::max);
                let dm = drift.iter().map(|v| v.abs()).fold(1e-300, f64::max);
                let ec = (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| (rate[i][j] - got.0[i][j]).abs()).fold(0.0, f64::max) / cm;
                let ed = (0..3).map(|i| (drift[i] - got.1[i]).abs()).fold(0.0, f64::max) / dm;
                ONE_CHECK.with(|c| {
                    let (a, b) = c.get();
                    c.set((a.max(ec), b.max(ed)));
                });
            }
            got
        };
        let (lambda, _) = factor(&rate, scale, 4 * n + 13);
        kt(6, &mut clk);
        let _pb = crate::prof::section(crate::prof::Id::Brownian);
        let (dw, dz, _) = brownian.increment(t0, t0 + tau);
        drop(_pb);
        kt(7, &mut clk);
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
        kt(8, &mut clk);
        let path = Path { reference, t0, tau, r0: state.r, kappa0: state.kappa, drive: change.map(|c| c / tau), factor: lambda, increment: dw, moment: dz, hbar_over_mass: hm };
        *state = State { t: t0 + tau, r: r1, kappa: k1, psi: psi.iter().map(|c| c.scale(sc)).collect(), jumps: state.jumps, log_norm: law_a, cut: None, pending: state.pending };
        work += 6.0 * COMPLEX * elements as f64 + 6.0 * ELEMENTARY + 60.0 + n as f64 * (ELEMENTARY + 2.0 * COMPLEX);
        Ok(Stepped { deviation: deviation(&[&mid], tau, kernel_err), unresolved: false, lost: None, readings, photons, fast_account: (0.0, 0.0), walked, hazard: start_hazard, jump_work, path: Some(path), work: Work(work) })
    }
}

/// The whole-step kernel's section times (ns, summed) and its runs.
pub(crate) fn kernel_sections() -> [u64; 11] {
    KERNELS.with(|k| k.borrow().0.ns)
}

/// The diffusion in one pass over the channels' elements (LIMIT_A's prototype): per channel u = Lx and ∂_iu in one
/// loop, r, m and the second moment C_ij = Σ Re⟨∂_iu|∂_ju⟩/‖x‖² from the same numbers (no node `gradient_moment`, no
/// `apply` vectors); the rest as `noise::diffusion` (no fast part: G models).
pub(crate) fn diffusion_one(channels: &[crate::photon::ChannelAt], classes: &[motion_model::Class], x: &[C64]) -> (motion_core::Mat3, Vec3, f64) {
    let n = x.len();
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let mut c2 = [[0.0f64; 3]; 3];
    let mut drift = [0.0; 3];
    let mut srcs: [(usize, Option<usize>, f64, [f64; 3]); 16] = [(usize::MAX, None, 0.0, [0.0; 3]); 16];
    let mut ns = 0usize;
    for ch in channels {
        let mut u = [[C64::ZERO; 16]; 4];
        for (&(b, a), v) in ch.at.iter().zip(ch.v.chunks_exact(4)) {
            let xa = x[a as usize];
            for w in 0..4 {
                u[w][b as usize] = u[w][b as usize].mul_add(v[w], xa);
            }
        }
        let (mut r, mut m) = (0.0, [0.0; 3]);
        for p in 0..n {
            r += u[0][p].norm_sqr();
            for i in 0..3 {
                m[i] += (u[0][p].conj() * u[1 + i][p]).im;
                for j in i..3 {
                    c2[i][j] += (u[1 + i][p].conj() * u[1 + j][p]).re / norm;
                }
            }
        }
        let k = (0..ns).position(|q| srcs[q].0 == ch.class && srcs[q].1 == ch.part).unwrap_or_else(|| {
            srcs[ns] = (ch.class, ch.part, 0.0, [0.0; 3]);
            ns += 1;
            ns - 1
        });
        srcs[k].2 += r;
        for i in 0..3 {
            srcs[k].3[i] += m[i];
        }
    }
    for i in 0..3 {
        for j in 0..i {
            c2[i][j] = c2[j][i];
        }
    }
    let mut scale = (0..3).map(|a| c2[a][a].abs()).fold(0.0_f64, f64::max);
    for &(class, _, r, m) in &srcs[..ns] {
        if r == 0.0 {
            continue;
        }
        let (r, m) = (r / norm, m.map(|v| v / norm));
        let mut k = m.map(|v| v / r);
        let size = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
        let cap = classes[class].absorbed;
        if size > cap {
            k = k.map(|v| v * cap / size);
        }
        for i in 0..3 {
            drift[i] += m[i] - r * k[i];
            for j in 0..3 {
                c2[i][j] -= r * k[i] * k[j];
                scale = scale.max(r * k[i] * k[i]);
            }
        }
    }
    (c2, drift, scale)
}

thread_local! {
    /// The one pass against `noise::diffusion` on the same steps: the largest |ΔC|/max|C| and |Δdrift|/max|drift|.
    pub(crate) static ONE_CHECK: std::cell::Cell<(f64, f64)> = const { std::cell::Cell::new((0.0, 0.0)) };
}
/// The kernel step's diffusion: 0 the existing, 1 the one pass, 2 the one pass checked against the existing.
pub(crate) static ONE_PASS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Book the dropped pairs against the predicted kick (`StepIn::kick_scale`).
pub(crate) static KICK_SCALED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The kernels' warm-start rounds (0..7) and fallbacks ([8]).
pub(crate) fn warm_rounds() -> [u64; 9] {
    KERNELS.with(|k| {
        let k = k.borrow();
        let mut r = k.0.warm_rounds;
        for i in 0..9 {
            r[i] += k.1.warm_rounds[i];
        }
        r
    })
}

/// Reuse the step's decomposition and couplings for the piece before a jump and the pieces after it.
pub(crate) static REUSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    static ACTIVE: std::cell::RefCell<Option<(usize, Vec<usize>)>> = const { std::cell::RefCell::new(None) };
}

/// The piece before a jump by the step's own nodes' partial weights (`Kernel::prefix_sums`).
pub(crate) static PARTIAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) static PCHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// the partial weights' kick against a second kernel on [0, s*]: largest relative, absolute difference
    pub(crate) static PDIFF: std::cell::Cell<(f64, f64)> = const { std::cell::Cell::new((0.0, 0.0)) };
}

/// The piece after a jump by `Kernel::remainder` (no second kernel).
pub(crate) static REMAINDER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// The whole piece's kernel still holds its own node store (the prefix was not a second run on it).
    pub(crate) static INTACT: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}
thread_local! {
    pub(crate) static PCOUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
pub(crate) static REMOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The pieces of a step (before and after its jumps) keep the step's first run's pair selection and rule.
pub(crate) static KEEPRULE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Check every piece by `remainder` against a second kernel on [s*, τ] (kick relative, law absolute, x_end relative).
pub(crate) static REMCHK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 24: RK4 on the piece `inp` (x tilde: the kernel's block centres `centre` out), nref steps, the slots'
/// sums by Simpson and the kick from them as `limit_f_kernel`'s reference does. Returns (kick, law).
pub(crate) fn rk4_kick(inp: &crate::limit_f::StepIn, centre: &[f64], nref: usize) -> ([f64; 3], f64) {
    let n = inp.n;
    let nref = nref + nref % 2;
    let dt = inp.tau / nref as f64;
    let (g0, gk) = (inp.g0, &inp.gk);
    let apply = |s: f64, x: &[C64], out: &mut [C64]| {
        for p in 0..n {
            let mut acc = motion_core::C64::ZERO;
            for q in 0..n {
                acc = acc.mul_add(g0[p * n + q], x[q]);
            }
            acc -= x[p].scale(centre[p]);
            for &(gm, nuk, pk) in gk.iter() {
                let ph = pk * motion_core::C64::cis(-nuk * s);
                let mut a2 = motion_core::C64::ZERO;
                for q in 0..n {
                    a2 = a2.mul_add(gm[p * n + q], x[q]);
                }
                acc += ph * a2;
            }
            out[p] = motion_core::C64::new(acc.im, -acc.re);
        }
    };
    let norm0: f64 = inp.x0.iter().map(|c| c.norm_sqr()).sum();
    let mut x = inp.x0.to_vec();
    let (mut k1, mut k2, mut k3, mut k4, mut yv) = (vec![motion_core::C64::ZERO; n], vec![motion_core::C64::ZERO; n], vec![motion_core::C64::ZERO; n], vec![motion_core::C64::ZERO; n], vec![motion_core::C64::ZERO; n]);
    let nslots = inp.grads.len();
    let mut sref = vec![motion_core::C64::ZERO; nslots * n * n];
    for i in 0..=nref {
        let s = i as f64 * dt;
        let wt = if i == 0 || i == nref { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 } * dt / 3.0;
        let nr: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        for si in 0..nslots {
            let hk = if si == 0 { motion_core::C64::ONE } else { gk[si - 1].2 * motion_core::C64::cis(-gk[si - 1].1 * s) };
            let c = hk.scale(wt / nr);
            for qq in 0..n {
                for pp in 0..n {
                    sref[si * n * n + qq * n + pp] += c * x[qq] * x[pp].conj();
                }
            }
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
    let law = (x.iter().map(|c| c.norm_sqr()).sum::<f64>() / norm0).ln();
    let mut kick = [0.0f64; 3];
    for i in 0..3 {
        let mut f = 0.0;
        for si in 0..nslots {
            let gm = inp.grads[si][i];
            for p in 0..n {
                for q in 0..n {
                    f += (gm[p * n + q] * sref[si * n * n + q * n + p]).re;
                }
            }
        }
        kick[i] = -f;
    }
    (kick, law)
}

/// LIMIT F round 24: RK4 as a third party for the partial weights (kind 0) and the piece after a jump (kind 1): the
/// sampled or large cases, (kind, fast vs RK4, rerun vs RK4, fast vs rerun, RK4 n vs 2n, s*/len, Filon pairs, m), each
/// relative to |kick| of RK4 on the piece.
pub(crate) static RK4CHK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    pub(crate) static RK4REC: std::cell::RefCell<(u64, Vec<(u8, f64, f64, f64, f64, f64, u8, u8)>)> = const { std::cell::RefCell::new((0, Vec::new())) };
}
fn rk4_three(kind: u8, inp: &crate::limit_f::StepIn, centre: &[f64], fast: &[f64; 3], rerun: &[f64; 3], frac: f64, nfilon: usize, m: usize, nref_tau: f64) {
    let dfr = {
        let sc = rerun.iter().map(|v| v.abs()).fold(1e-300, f64::max);
        (0..3).map(|i| (fast[i] - rerun[i]).abs()).fold(0.0, f64::max) / sc
    };
    let take = RK4REC.with(|c| {
        let mut c = c.borrow_mut();
        c.0 += 1;
        dfr > 1e-6 || c.0 % 32 == 0
    });
    if !take {
        return;
    }
    let nref = ((nref_tau * inp.tau).ceil() as usize).max(2000);
    let (k1, _) = rk4_kick(inp, centre, nref);
    let (k2, _) = rk4_kick(inp, centre, 2 * nref);
    let sc = k2.iter().map(|v| v.abs()).fold(1e-300, f64::max);
    let d = |a: &[f64; 3]| (0..3).map(|i| (a[i] - k2[i]).abs()).fold(0.0, f64::max) / sc;
    RK4REC.with(|c| c.borrow_mut().1.push((kind, d(fast), d(rerun), dfr, d(&k1), frac, nfilon as u8, m as u8)));
}

thread_local! {
    pub(crate) static REMDIFF: std::cell::RefCell<Vec<(f64, f64, f64, u8, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// LIMIT F round 24: per checked remainder (kick rel to the piece, kick rel to the step, s*/len, Filon pairs, |κ|/m² min, max, m)
    pub(crate) static REMX: std::cell::RefCell<Vec<(f64, f64, f64, u8, f64, f64, u8)>> = const { std::cell::RefCell::new(Vec::new()) };
}
thread_local! {
    pub(crate) static REM_USED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(crate) static REM_FALLBACK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// LIMIT F round 26: the closed-form limit for steps with no coupling slot (`limit_f_closed`), its check against the
/// kernel on the same piece, and every CLRK-th checked piece RK4 as the third party.
pub(crate) static CLOSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static CLCHK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static CLRK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
thread_local! {
    pub(crate) static CLOSEDK: std::cell::RefCell<crate::limit_f_closed::Closed> = std::cell::RefCell::new({
        let mut c = crate::limit_f_closed::Closed::default();
        c.fixed_m = std::env::var("LIMF_CLM").ok().map_or(0, |v| v.parse().unwrap());
        c.no_fast = std::env::var("LIMF_CLNOFAST").is_ok();
        c.timing = std::env::var("LIMF_CLTIME").is_ok();
        c
    });
    /// per checked piece: [kick rel vs kernel, law abs, jump time /τ, ε, κ(ε), max ε/κ, estimate rel, m, kick rel vs
    /// RK4, kernel vs RK4, law vs RK4, piece/τ]
    pub(crate) static CLDIFF: std::cell::RefCell<Vec<[f64; 14]>> = const { std::cell::RefCell::new(Vec::new()) };
    pub(crate) static CLCOUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// per RK4-checked piece: kick rel vs RK4 at m = CLMS[j] (0..6), its estimate (6..12); ε by κ bins
    pub(crate) static CLMROWS: std::cell::RefCell<Vec<([f64; 12], [f64; 4])>> = const { std::cell::RefCell::new(Vec::new()) };
}
pub(crate) static CLRKN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(20000);
pub(crate) const CLMS: [usize; 6] = [6, 10, 14, 20, 28, 38];

/// LIMIT_S (research switch, default off): `ZLC_MSTEP=1` hands a trajectory's step on a G model (not a probe's: its
/// budget is the product step's) to `attempt_kernel`, with the prototype's switch set Y of LIMIT_F §54.3 (the
/// scene-independent part: the closed branch takes every step without a coupling slot, so tilt0's Filon switches never
/// act). Any `LIMF_*` given in the environment overrides its default. Read once a process.
pub(crate) fn mstep_init() {
    static DONE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    DONE.get_or_init(|| {
        use std::sync::atomic::Ordering::Relaxed;
        // The release's one setting: the timing set of CHECK8 (`k8_env.ps1`'s `$K8Step`), every other switch at its default.
        const SET: [(&str, f64); 14] = [
            ("LIMF_LEAN", 1.0), ("LIMF_X", 1.0), ("LIMS_AMP", 1.0), ("LIMS_FD8", 1.0), ("LIMS_FDRESS", 1.0), ("LIMS_FTZ", 1.0), ("LIMS_GBOOK", 1.0),
            ("LIMS_INTERPB", 1.0), ("LIMS_M2X", 1.0), ("LIMS_W8", 1.0), ("LIMS_WALK", 1.0), ("LIMS_WORK7", 1.0), ("LIMS_X2THR", 1.0), ("LIMS_X2WORK", 1.0),
        ];
        let f = |k: &str, d: f64| -> f64 { SET.iter().find(|x| x.0 == k).map_or(d, |x| x.1) };
        let b = |k: &str| f(k, 1.0) > 0.0;
        use motion_model::limit_a_counters as lc;
        // the prototype's lean node only where asked (LIMF_LEAN=1): its J and booked deviation are its thread's first node's in
        // the piece, so a run is not reproducible, and its force differs from the full node by up to its x_T (LIMIT_S §3.3)
        lc::LEAN_NODE.store(f("LIMF_LEAN", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 2: the lean node by piece (its terms the tables', every node's own deviation; LIMF_LEANP=0 the
        // prototype's first-node cache)
        lc::LEAN_PIECE.store(f("LIMF_LEANP", 1.0) > 0.0, Relaxed);
        // LIMIT_S part 2: the explicit models' steps to the prototype's explicit whole step only where asked (LIMF_X=1)
        KERNEL_EXPLICIT.store(f("LIMF_X", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 3: the explicit kernel's walk under error control, its rests booked (LIMS_WALK=1)
        crate::limit_f16::WALK_CTL.store(f("LIMS_WALK", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 4 (diagnostic): the explicit kernel keeps every pair for the kick (LIMS_KEEPALL=1)
        crate::limit_f16::KEEP_ALL.store(f("LIMS_KEEPALL", 0.0) > 0.0, Relaxed);
        KCHK.store(f("LIMS_KCHK", 0.0) > 0.0, Relaxed);
        INTERP_BOOK.store(f("LIMS_INTERPB", 0.0) > 0.0, Relaxed);
        JCHK.store(f("LIMS_JCHK", 0.0) > 0.0, Relaxed);
        JEXACT.store(f("LIMS_JEXACT", 0.0) > 0.0, Relaxed);
        PFRESH.store(f("LIMS_PFRESH", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 5 (diagnostic): the disagreeing jump pieces' inputs to a directory (LIMS_JDUMP=<dir>)
        let _ = JSAMPLE.set(None);
        let _ = JDUMP.set(None);
        crate::limit_f::GWALK.store(f("LIMS_GWALK", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 7: the G walk's own rests booked (LIMS_GBOOK=1)
        crate::limit_f::GBOOK.store(f("LIMS_GBOOK", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 5: the G kernel's pair bound in x (LIMS_GAMP=1)
        crate::limit_f::GAMP.store(f("LIMS_GAMP", 0.0) > 0.0, Relaxed);
        crate::limit_f16::AMP_BOUND.store(f("LIMS_AMP", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 5: the explicit walk's second Magnus term of the regular couplings exactly (LIMS_M2X=1)
        crate::limit_f16::M2X.store(f("LIMS_M2X", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 6: the exact Ω₂'s operations in the counted work (LIMS_X2WORK=1); G's coupled steps by the explicit
        // kernel (LIMS_GX=1)
        X2WORK.store(f("LIMS_X2WORK", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 7: the counted work made whole (LIMS_WORK7=1)
        WORK7.store(f("LIMS_WORK7", 0.0) > 0.0, Relaxed);
        GX.store(f("LIMS_GX", 0.0) > 0.0, Relaxed);
        KT16.store(f("LIMS_KT16", 0.0) > 0.0, Relaxed);
        crate::limit_s_fdress::FDT_ON.store(f("LIMS_KT16", 0.0) > 0.0, Relaxed);
        crate::limit_f16::X2THR.store(f("LIMS_X2THR", 0.0) > 0.0, Relaxed);
        crate::limit_f16::FEST.store(f("LIMS_FEST", 0.0) > 0.0, Relaxed);
        crate::limit_f16::FEST_BOOK_ONLY.store(f("LIMS_FEST", 0.0) == 2.0, Relaxed);
        // LIMIT_S part 7: the kick's sums by the dressed quadrature (LIMS_FDRESS=1)
        crate::limit_s_fdress::FDRESS.store(f("LIMS_FDRESS", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 8: the dressed quadrature at its arithmetic (LIMS_FD8=1; =2 both, compared)
        crate::limit_s_fd8::FD8.store(f("LIMS_FD8", 0.0) as u8, Relaxed);
        // LIMIT_S part 8: the explicit kernel's runs with subnormals flushed (LIMS_FTZ=1)
        crate::limit_f16::FTZ.store(f("LIMS_FTZ", 0.0) > 0.0, Relaxed);
        crate::limit_f16::W8.store(f("LIMS_W8", 0.0) > 0.0, Relaxed);
        // LIMIT_S part 5: the explicit kernel's dressing of the Filon envelopes in the step (LIMF_DRESS9 bits, as limit_f9)
        let d9 = f("LIMF_DRESS9", 0.0) as u64;
        crate::limit_f16::DRESS9.store(d9 & 1 != 0, Relaxed);
        crate::limit_f16::DRESS9_NEG.store(d9 & 2 != 0, Relaxed);
        crate::limit_f16::DRESS9_EXACT.store(d9 & 4 != 0, Relaxed);
        crate::limit_f16::DRESS9_ALL.store(d9 & 8 != 0, Relaxed); crate::limit_f16::DRESS9_EVERY.store(d9 & 16 != 0, Relaxed);
        lc::LEAN_F32.store(b("LIMF_LEANK"), Relaxed);
        lc::F64_KERNEL.store(f("LIMF_KF32", 1.0) == 0.0, Relaxed);
        lc::LEAN_JK.store(b("LIMF_JK"), Relaxed);
        lc::LEAN_M.store(f("LIMF_M", 3.0) as u64, Relaxed);
        lc::NODE_FAST.store(f("LIMF_NFAST", 27.0) as u64, Relaxed);
        lc::DIRECT_FLAT.store(b("LIMF_DFLAT"), Relaxed);
        // the one pass by channels (LIMF_ONE=1); the gathered one (3) is not the model's diffusion on tilt0 (LIMIT_S §3)
        ONE_PASS.store(f("LIMF_ONE", 1.0) as u8, Relaxed);
        REUSE.store(b("LIMF_REUSE"), Relaxed);
        crate::reference::REF_STACK.store(b("LIMF_REFSTACK"), Relaxed);
        PARTIAL.store(b("LIMF_PARTIAL"), Relaxed);
        REMAINDER.store(b("LIMF_REM"), Relaxed);
        crate::limit_f::FAST_ABS.store(b("LIMF_FASTABS"), Relaxed);
        crate::limit_f::FIX35.store(b("LIMF_FIX35"), Relaxed);
        crate::limit_f::FIXN.store(b("LIMF_FIXN"), Relaxed);
        crate::limit_f::EIGF.store(f("LIMF_EIGF", 7.0) as u64, Relaxed);
        crate::limit_f::CEXP2.store(b("LIMF_CEXP2"), Relaxed);
        crate::limit_f::LEGC.store(b("LIMF_LEGC"), Relaxed);
        crate::limit_f::FILON_PARTIAL.store(f("LIMF_FPART", 0.0) > 0.0, Relaxed);
        crate::limit_f::FFAST.store(f("LIMF_FFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::PFAST.store(f("LIMF_PFAST", 0.0) > 0.0, Relaxed);
        crate::limit_f::STORE2.store(f("LIMF_STORE2", 0.0) > 0.0, Relaxed);
        crate::photon::GATHER_FAST.store(f("LIMF_GFAST", 2.0) > 0.0, Relaxed);
        crate::photon::FUSED.store(f("LIMF_GFAST", 2.0) > 1.0, Relaxed);
        CLOSED.store(b("LIMF_CLOSED"), Relaxed);
        SLOT_CACHE.store(f("LIMF_SLOTCACHE", 0.0) > 0.0, Relaxed);
        crate::photon::EFAST.store(b("LIMF_EFAST"), Relaxed);
        crate::limit_f::XAT0.store(b("LIMF_XAT0"), Relaxed);
        crate::limit_f_closed::QFAST.store(b("LIMF_QFAST"), Relaxed);
        crate::limit_f::WVEC.store(b("LIMF_WVEC"), Relaxed);
        crate::limit_f::WFUSE.store(b("LIMF_WFUSE"), Relaxed);
        crate::limit_f::CEXP3.store(b("LIMF_CEXP3"), Relaxed);
        crate::limit_f_closed::CVEC.store(b("LIMF_CVEC"), Relaxed);
        // the Brownian ends snapped to the tree (LIMIT_F) only where asked: off, the same increments as the existing step
        crate::brownian::SNAP.store(f("LIMF_SNAP", 0.0) > 0.0, Relaxed);
        // only on models with bought tables (the pilot's, the product's, the top-up's): the scout's steps and so the
        // selection's inputs stay the existing step's (`ZLC_MSTEP_TABLED=1`)
        MSTEP_TABLED.store(false, Relaxed);
        KERNEL_STEP.store(true, Relaxed);
    });
}

/// LIMIT_S: the used slots cached from a thread's first node of a model (LIMIT_F's `REUSE` did it; off by default).
pub(crate) static SLOT_CACHE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT_S: the prototype only on models with tables (`ZLC_MSTEP_TABLED=1`).
pub(crate) static MSTEP_TABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT_S: the prototype's gate (open by default). With `ZLC_MSTEP_AFTER=select` the solve closes it from its start to
/// the chosen model and opens it for the pilot and the product (`mstep_gate`): the scout's, the top-up's and the
/// selection's own trajectories stay the existing step's, so the selection reads what it read without the prototype.
pub(crate) static MSTEP_GATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// LIMIT_S: open or close the prototype's gate, only where `ZLC_MSTEP_AFTER=select` (else the gate stays open).
pub fn mstep_gate(open: bool) {
    static AFTER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *AFTER.get_or_init(|| std::env::var("ZLC_MSTEP_AFTER").as_deref() == Ok("select")) {
        MSTEP_GATE.store(open, std::sync::atomic::Ordering::Relaxed);
    }
}

/// LIMIT_S part 6 (diagnostic, `LIMS_JSAMPLE=<dir>`): a G step's piece (every `LIMS_JSAMPLE_EVERY`-th, at most
/// `LIMS_JSAMPLE_N`) written as the explicit kernel's input (`OwnedIn`: each slot's generator its constant part, every
/// sum slot without a Lagrange weight) to `<dir>/g<k>.txt`, with what the step took from it in `meta`: [s_a, τ, end,
/// booked a unit time, ln N(end), kick (3), branch (0 closed, 1 kernel, 2 remainder), jumped, points, Filon pairs,
/// then x(end) (re, im) in the step's frame, then the kernel's centres] for `limit_s_tests::limit_s_gcheck`.
fn gsample(inp: &crate::limit_f::StepIn, mut meta: Vec<f64>, x_end: &[C64], centre: &[f64]) {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(Some((dir, every, most))) = JSAMPLE.get() {
        let c = JSAMPLE_K.fetch_add(1, Relaxed);
        if c % every.max(&1) == 0 && c / every.max(&1) < *most {
            for z in x_end {
                meta.push(z.re);
                meta.push(z.im);
            }
            meta.extend_from_slice(centre);
            let mut sums = vec![(0.0, C64::ONE, None)];
            sums.extend(inp.gk.iter().map(|g| (g.1, g.2, None)));
            let own = OwnedIn {
                n: inp.n,
                blocks: inp.blocks.to_vec(),
                g0: inp.g0.to_vec(),
                gk: inp.gk.iter().map(|g| ([Some(g.0.to_vec()), None, None], g.1, g.2)).collect(),
                sums,
                lag: (0.0, 1.0),
                grads: inp.grads.iter().map(|g| [g[0].to_vec(), g[1].to_vec(), g[2].to_vec()]).collect(),
                tau: inp.tau,
                x0: inp.x0.to_vec(),
                tol: inp.tol,
                cap: inp.cap,
                kick_scale: inp.kick_scale,
                meta,
            };
            let _ = own.write(&format!("{dir}/g{:05}.txt", c / every.max(&1)));
        }
    }
}

/// LIMIT_S part 6 (diagnostic, `LIMS_KT16=1`): the explicit kernel's section times under GX (`kt16_ns`).
pub(crate) static KT16: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// LIMIT_S part 6: GX's whole runs, Taylor terms, gaps, Ω₂ ops, walk_err; runs to s*, their points
    pub(crate) static GX_SUMS: std::cell::Cell<[f64; 8]> = const { std::cell::Cell::new([0.0; 8]) };
}
/// LIMIT_S part 6: this thread's explicit kernels' section nanoseconds (whole, part), summed.
pub(crate) fn kt16_ns() -> [u64; 11] {
    KERNELS16.with(|k| {
        let k = k.borrow();
        std::array::from_fn(|i| k.0.ns[i] + k.1.ns[i])
    })
}
