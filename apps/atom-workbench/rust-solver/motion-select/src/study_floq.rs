//! LIMIT-H research only (never committed): the generator's oscillating terms treated by the Floquet fold at
//! sideband order M (M = 0: averaged away; M = 1: the second-order effective generator and more; M = 2), against the
//! brute-force truth that resolves every oscillation, on the full n-state density matrix at one node (position held),
//! and the a-priori bound B_M = T·v·a^(2M+1) of what the truncation leaves.

use motion_core::{Mat, C64};
use motion_model::Node;

/// L(t) on the n×n density matrix (row-major vec, index a·n + b): −i(Gρ − ρG†) + Σ_c L_c ρ L_c†.
fn liouvillian(node: &Node, t: f64) -> Mat {
    let n = node.dimension();
    let d = n * n;
    let (g, _) = motion_model::riccati::generator_at(node, t);
    let phases: Vec<C64> = node.beats().iter().map(|w| C64::cis(-w.value * t)).collect();
    let views = motion_model::riccati::channel_views(node);
    let mut chans: Vec<Mat> = Vec::new();
    let all: Vec<(usize, usize)> = (0..n).flat_map(|a| (0..n).map(move |b| (a, b))).collect();
    for c in &views {
        let mut l = Mat::zeros(n, n);
        for p in &c.parts {
            let ph = phases[p.slot];
            for (e, v) in p.value_on(&all).into_iter().enumerate() {
                l.data[e] = l.data[e].mul_add(v, ph);
            }
        }
        chans.push(l);
    }
    let mi = C64::new(0.0, -1.0);
    let mut big = Mat::zeros(d, d);
    for a in 0..n {
        for b in 0..n {
            let row = a * n + b;
            for k in 0..n {
                // −i G_ak ρ_kb
                big[(row, k * n + b)] = big[(row, k * n + b)] + mi * g[(a, k)];
                // +i ρ_ak conj(G_bk)
                big[(row, a * n + k)] = big[(row, a * n + k)] - mi * g[(b, k)].conj();
            }
        }
    }
    for l in &chans {
        for a in 0..n {
            for b in 0..n {
                let row = a * n + b;
                for i in 0..n {
                    let lai = l[(a, i)];
                    if lai == C64::ZERO {
                        continue;
                    }
                    for j in 0..n {
                        let lbj = l[(b, j)];
                        if lbj == C64::ZERO {
                            continue;
                        }
                        big[(row, i * n + j)] = big[(row, i * n + j)] + lai * lbj.conj();
                    }
                }
            }
        }
    }
    big
}

fn fro(m: &Mat) -> f64 {
    m.data.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

/// ETDRK4 on y' = λ∘y + N(t)y over [0, T], dt, the remainder given as harmonics (k, Ñ_k) at e^{−ikΩt}; reads the
/// ground populations at the listed times through `read`.
fn etd(lambda: &[C64], harm: &[(i32, Mat)], omega: f64, y0: &[C64], dt: f64, total: f64, reads: &[f64], read: &dyn Fn(&[C64], f64) -> Vec<f64>) -> Vec<Vec<f64>> {
    let d = lambda.len();
    let phis = |z: C64| -> (C64, C64, C64, C64) {
        let ez = z.exp();
        if z.norm_sqr() < 1e-2 {
            let mut p = [C64::ZERO; 3];
            for k in 1..=3usize {
                let mut fact = 1.0;
                for i in 1..=k { fact *= i as f64; }
                let (mut s, mut zn) = (C64::ZERO, C64::ONE);
                for nn in 0..14usize { if nn > 0 { fact *= (nn + k) as f64; zn = zn * z; } s = s + zn.scale(1.0 / fact); }
                p[k - 1] = s;
            }
            (ez, p[0], p[1], p[2])
        } else {
            (ez, (ez - C64::ONE) / z, (ez - C64::ONE - z) / (z * z), (ez - C64::ONE - z - (z * z).scale(0.5)) / (z * z * z))
        }
    };
    let co: Vec<_> = lambda.iter().map(|&l| {
        let (e2, p1h, _, _) = phis(l.scale(0.5 * dt));
        let (e, p1, p2, p3) = phis(l.scale(dt));
        (e2, p1h.scale(0.5 * dt), e, (p1 - p2.scale(3.0) + p3.scale(4.0)).scale(dt), (p2 - p3.scale(2.0)).scale(2.0 * dt), (p3.scale(4.0) - p2).scale(dt))
    }).collect();
    let nf = |t: f64, y: &[C64]| -> Vec<C64> {
        let mut out = vec![C64::ZERO; d];
        for (k, m) in harm {
            let ph = C64::cis(-(*k as f64) * omega * t);
            let (v, _) = m.apply(y);
            for (o, x) in out.iter_mut().zip(v) { *o = o.mul_add(ph, x); }
        }
        out
    };
    let steps = (total / dt).ceil() as usize;
    let mut y = y0.to_vec();
    let mut out = Vec::new();
    let mut next = 0;
    for s in 0..=steps {
        let t = s as f64 * dt;
        while next < reads.len() && reads[next] <= t + 1e-12 {
            out.push(read(&y, t));
            next += 1;
        }
        if next >= reads.len() { break; }
        let ny = nf(t, &y);
        let a: Vec<C64> = (0..d).map(|i| co[i].0 * y[i] + co[i].1 * ny[i]).collect();
        let na = nf(t + 0.5 * dt, &a);
        let b: Vec<C64> = (0..d).map(|i| co[i].0 * y[i] + co[i].1 * na[i]).collect();
        let nb = nf(t + 0.5 * dt, &b);
        let c: Vec<C64> = (0..d).map(|i| co[i].0 * a[i] + co[i].1 * (nb[i].scale(2.0) - ny[i])).collect();
        let nc = nf(t + dt, &c);
        y = (0..d).map(|i| co[i].2 * y[i] + co[i].3 * ny[i] + co[i].4 * (na[i] + nb[i]) + co[i].5 * nc[i]).collect();
    }
    out
}

/// The test at one node: prints the harmonics, the truth's and each M's largest ground-population error over the
/// reads, and the bound.
pub(crate) fn floquet_test(node: &Node, ground_states: &[usize]) {
    let n = node.dimension();
    let d = n * n;
    let beats: Vec<f64> = node.beats().iter().map(|b| b.value.abs()).filter(|&v| v > 0.0).collect();
    if beats.is_empty() {
        eprintln!("FLOQ n {n}: no beat at all: the generator is static, every treatment exact");
        return;
    }
    let om = beats.iter().copied().fold(f64::INFINITY, f64::min);
    let t0 = node.t;
    let kk = 8usize;
    let period = 2.0 * std::f64::consts::PI / om;
    let samples: Vec<Mat> = (0..kk).map(|j| liouvillian(node, t0 + period * j as f64 / kk as f64)).collect();
    // Harmonics L(t) = Σ_m L_m e^{−imΩ(t − t0)}, |m| ≤ 3.
    let mut harm: Vec<(i32, Mat)> = Vec::new();
    for m in -3i32..=3 {
        let mut lm = Mat::zeros(d, d);
        for (j, s) in samples.iter().enumerate() {
            let ph = C64::cis(m as f64 * om * period * j as f64 / kk as f64).scale(1.0 / kk as f64);
            for (o, x) in lm.data.iter_mut().zip(&s.data) { *o = o.mul_add(ph, *x); }
        }
        harm.push((m, lm));
    }
    let sizes: Vec<String> = harm.iter().map(|(m, l)| format!("m {m}: {:.3e}", fro(l))).collect();
    // Reconstruction check at a time between the samples.
    let tc = t0 + 0.37 * period;
    let lc = liouvillian(node, tc);
    let mut rec = Mat::zeros(d, d);
    for (m, l) in &harm { let ph = C64::cis(-(*m as f64) * om * (tc - t0)); for (o, x) in rec.data.iter_mut().zip(&l.data) { *o = o.mul_add(ph, *x); } }
    let rec_err = rec.data.iter().zip(&lc.data).map(|(a, b)| (*a - *b).norm_sqr()).sum::<f64>().sqrt() / fro(&lc);
    eprintln!("FLOQ n {n}: beat Ω {om:.4} rad/µs; harmonics' Frobenius norms {sizes:?}; |m|<=3 reconstruction relative error {rec_err:.2e}");
    let l0 = &harm.iter().find(|x| x.0 == 0).unwrap().1;
    let Ok((e, _)) = motion_core::eig(l0) else { eprintln!("FLOQ n {n}: eig(L0) failed"); return };
    let lam = e.values.clone();
    let (r, ri) = (&e.right, &e.left);
    let kappa = fro(r) * fro(ri) / d as f64;
    let tilde: Vec<(i32, Mat)> = harm.iter().filter(|x| x.0 != 0).map(|(m, l)| {
        let (a, _) = Mat::mul(ri, l);
        let (b, _) = Mat::mul(&a, r);
        (*m, b)
    }).collect();
    // First-order micromotion amplitudes a_k and the coupling v.
    let mut amp = 0.0;
    let mut v = 0.0;
    for (m, t) in &tilde {
        v += fro(t);
        let mut s = 0.0;
        for i in 0..d { for j in 0..d {
            let x = t[(i, j)];
            if x == C64::ZERO { continue; }
            let den = lam[i] - lam[j] + C64::new(0.0, *m as f64 * om);
            s += (x / den).norm_sqr();
        } }
        amp += s.sqrt();
    }
    // The initial state: the ground states mixed evenly (trace one).
    let mut rho0 = vec![C64::ZERO; d];
    for &gs in ground_states { rho0[gs * n + gs] = C64::real(1.0 / ground_states.len() as f64); }
    let (y0, _) = ri.apply(&rho0);
    let total = if n > 10 { 6.0 } else { 20.0 };
    let reads: Vec<f64> = (1..=(2.0 * total) as usize).map(|k| 0.5 * k as f64).collect();
    let pops = |y: &[C64]| -> Vec<f64> { let (rho, _) = r.apply(y); ground_states.iter().map(|&gs| rho[gs * n + gs].re).collect() };
    let read_plain = |y: &[C64], _t: f64| pops(y);
    // Steps that land on the reads (every 0.5 µs) exactly.
    let fit = |dt0: f64| 0.5 / (0.5 / dt0).ceil();
    let dt_truth = fit(period / 64.0);
    let truth = etd(&lam, &tilde, om, &y0, dt_truth, total, &reads, &read_plain);
    let truth2 = etd(&lam, &tilde, om, &y0, 0.5 * dt_truth, total, &reads, &read_plain);
    let maxdiff = |a: &[Vec<f64>], b: &[Vec<f64>]| a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max)).fold(0.0f64, f64::max);
    eprintln!("FLOQ n {n}: L0 condition (|R||R^-1|/d) {kappa:.2e}; v = Σ|Ñ_m| {v:.3e} rad/µs; a = Σ|Ñ_m ⊘ (λ_i − λ_j + imΩ)| {amp:.3e}; truth self-check (dt vs dt/2) {:.2e}", maxdiff(&truth, &truth2));
    let mut last: Option<Vec<Vec<f64>>> = None;
    for big_m in 0..=2usize {
        if big_m >= 2 && d * (2 * big_m + 1) > 4000 { continue; }
        // The extended static system: blocks m = −M..M, diagonal λ + imΩ, block (m, m−k) = Ñ_k.
        let nb = 2 * big_m + 1;
        let dd = d * nb;
        let mut lam_f = vec![C64::ZERO; dd];
        for (bi, m) in (-(big_m as i32)..=(big_m as i32)).enumerate() {
            for i in 0..d { lam_f[bi * d + i] = lam[i] + C64::new(0.0, m as f64 * om); }
        }
        let mut nfm = Mat::zeros(dd, dd);
        for (bi, m) in (-(big_m as i32)..=(big_m as i32)).enumerate() {
            for (k, t) in &tilde {
                let src = m - k;
                if src.abs() > big_m as i32 { continue; }
                let bj = (src + big_m as i32) as usize;
                for i in 0..d { for j in 0..d { nfm[(bi * d + i, bj * d + j)] = t[(i, j)]; } }
            }
        }
        let mut y0f = vec![C64::ZERO; dd];
        for i in 0..d { y0f[big_m * d + i] = y0[i]; }
        let readf = |y: &[C64], t: f64| -> Vec<f64> {
            let mut acc = vec![C64::ZERO; d];
            for (bi, m) in (-(big_m as i32)..=(big_m as i32)).enumerate() {
                let ph = C64::cis(-(m as f64) * om * t);
                for i in 0..d { acc[i] = acc[i].mul_add(ph, y[bi * d + i]); }
            }
            pops(&acc)
        };
        let harm_f = vec![(0i32, nfm)];
        let res = etd(&lam_f, &harm_f, 0.0, &y0f, fit((0.05f64).min(0.25 / v.max(1e-12))), total, &reads, &readf);
        let err = maxdiff(&res, &truth);
        if let Some(prev) = &last {
            eprintln!("FLOQ n {n}: M {big_m}: change from M {}: {:.3e} (the two-level estimate of M {}'s truncation)", big_m - 1, maxdiff(&res, prev), big_m - 1);
        }
        last = Some(res.clone());
        let bound = total * v * amp.powi(2 * big_m as i32 + 1);
        eprintln!("FLOQ n {n}: M {big_m}: largest ground-population error over {total} µs {err:.3e}; bound B_M = T·v·a^(2M+1) {bound:.3e}; bound/actual {:.2e}", if err > 0.0 { bound / err } else { f64::INFINITY });
    }
}

// ---------------------------------------------------------------------------------------------------------------
// LIMIT-H round 2: the same comparison along one real path (the walk's nodes in order, position changing), streamed:
// each new node advances the truth and the M = 0, 1, 2 sideband systems from the previous node's time to its own on
// the previous node's generator (piecewise in position, the same for every treatment), all in absolute beat phase.

pub(crate) struct NodeData {
    pub t: f64,
    pub lam: Vec<C64>,
    pub r: Mat,
    pub ri: Mat,
    pub tilde: Vec<(i32, Mat)>,
    pub v: f64,
}

pub(crate) struct PathRun {
    thread: std::thread::ThreadId,
    n: usize,
    om: f64,
    gs: Vec<usize>,
    t_start: f64,
    prev: Option<NodeData>,
    truth: Vec<C64>,
    truth2: Vec<C64>,
    ext: Vec<Vec<C64>>,
    marks: usize,
    maxerr: [f64; 3],
    maxest: [f64; 2],
    maxself: f64,
    nodes: usize,
    done: bool,
    wall: std::time::Instant,
    span: f64,
}

impl PathRun {
    pub(crate) fn done(&self) -> bool {
        self.done
    }
}

pub(crate) static PATH: std::sync::Mutex<Option<PathRun>> = std::sync::Mutex::new(None);

pub(crate) fn node_data(node: &Node, t: f64, om: f64) -> Option<NodeData> {
    let n = node.dimension();
    let d = n * n;
    let period = 2.0 * std::f64::consts::PI / om;
    let kk = 8usize;
    let ts: Vec<f64> = (0..kk).map(|j| t + period * j as f64 / kk as f64).collect();
    let samples: Vec<Mat> = ts.iter().map(|&tj| liouvillian(node, tj)).collect();
    let mut harm: Vec<(i32, Mat)> = Vec::new();
    for m in -2i32..=2 {
        let mut lm = Mat::zeros(d, d);
        for (s, &tj) in samples.iter().zip(&ts) {
            let ph = C64::cis(m as f64 * om * tj).scale(1.0 / kk as f64);
            for (o, x) in lm.data.iter_mut().zip(&s.data) {
                *o = o.mul_add(ph, *x);
            }
        }
        harm.push((m, lm));
    }
    let l0 = &harm.iter().find(|x| x.0 == 0).unwrap().1;
    let (e, _) = motion_core::eig(l0).ok()?;
    let tilde: Vec<(i32, Mat)> = harm
        .iter()
        .filter(|x| x.0 != 0)
        .map(|(m, l)| {
            let (a, _) = Mat::mul(&e.left, l);
            let (b, _) = Mat::mul(&a, &e.right);
            (*m, b)
        })
        .collect();
    let v = tilde.iter().map(|(_, m)| fro(m)).sum();
    Some(NodeData { t, lam: e.values.clone(), r: e.right.clone(), ri: e.left.clone(), tilde, v })
}

/// ETDRK4 from t0 to t1 (absolute times; harmonics at e^{−ikΩt}), steps of at most dt0.
pub(crate) fn etd_span(lambda: &[C64], harm: &[(i32, Mat)], omega: f64, y: &mut Vec<C64>, t0: f64, t1: f64, dt0: f64) {
    let d = lambda.len();
    let steps = ((t1 - t0) / dt0).ceil().max(1.0) as usize;
    let dt = (t1 - t0) / steps as f64;
    let phis = |z: C64| -> (C64, C64, C64, C64) {
        let ez = z.exp();
        if z.norm_sqr() < 1e-2 {
            let mut p = [C64::ZERO; 3];
            for k in 1..=3usize {
                let mut fact = 1.0;
                for i in 1..=k {
                    fact *= i as f64;
                }
                let (mut s, mut zn) = (C64::ZERO, C64::ONE);
                for nn in 0..14usize {
                    if nn > 0 {
                        fact *= (nn + k) as f64;
                        zn = zn * z;
                    }
                    s = s + zn.scale(1.0 / fact);
                }
                p[k - 1] = s;
            }
            (ez, p[0], p[1], p[2])
        } else {
            (ez, (ez - C64::ONE) / z, (ez - C64::ONE - z) / (z * z), (ez - C64::ONE - z - (z * z).scale(0.5)) / (z * z * z))
        }
    };
    let co: Vec<_> = lambda
        .iter()
        .map(|&l| {
            let (e2, p1h, _, _) = phis(l.scale(0.5 * dt));
            let (e, p1, p2, p3) = phis(l.scale(dt));
            (e2, p1h.scale(0.5 * dt), e, (p1 - p2.scale(3.0) + p3.scale(4.0)).scale(dt), (p2 - p3.scale(2.0)).scale(2.0 * dt), (p3.scale(4.0) - p2).scale(dt))
        })
        .collect();
    let nf = |t: f64, y: &[C64]| -> Vec<C64> {
        let mut out = vec![C64::ZERO; d];
        for (k, m) in harm {
            let ph = C64::cis(-(*k as f64) * omega * t);
            let (v, _) = m.apply(y);
            for (o, x) in out.iter_mut().zip(v) {
                *o = o.mul_add(ph, x);
            }
        }
        out
    };
    for s in 0..steps {
        let t = t0 + s as f64 * dt;
        let ny = nf(t, y);
        let a: Vec<C64> = (0..d).map(|i| co[i].0 * y[i] + co[i].1 * ny[i]).collect();
        let na = nf(t + 0.5 * dt, &a);
        let b: Vec<C64> = (0..d).map(|i| co[i].0 * y[i] + co[i].1 * na[i]).collect();
        let nb = nf(t + 0.5 * dt, &b);
        let c: Vec<C64> = (0..d).map(|i| co[i].0 * a[i] + co[i].1 * (nb[i].scale(2.0) - ny[i])).collect();
        let nc = nf(t + dt, &c);
        *y = (0..d).map(|i| co[i].2 * y[i] + co[i].3 * ny[i] + co[i].4 * (na[i] + nb[i]) + co[i].5 * nc[i]).collect();
    }
}

pub(crate) fn ext_system(nd: &NodeData, big_m: usize, om: f64) -> (Vec<C64>, Mat) {
    let d = nd.lam.len();
    let nb = 2 * big_m + 1;
    let dd = d * nb;
    let mut lam_f = vec![C64::ZERO; dd];
    for (bi, m) in (-(big_m as i32)..=(big_m as i32)).enumerate() {
        for i in 0..d {
            lam_f[bi * d + i] = nd.lam[i] + C64::new(0.0, m as f64 * om);
        }
    }
    let mut nfm = Mat::zeros(dd, dd);
    for (bi, m) in (-(big_m as i32)..=(big_m as i32)).enumerate() {
        for (k, t) in &nd.tilde {
            let src = m - k;
            if src.abs() > big_m as i32 {
                continue;
            }
            let bj = (src + big_m as i32) as usize;
            for i in 0..d {
                for j in 0..d {
                    nfm[(bi * d + i, bj * d + j)] = t[(i, j)];
                }
            }
        }
    }
    (lam_f, nfm)
}

fn pops_of(rho: &[C64], n: usize, gs: &[usize]) -> Vec<f64> {
    gs.iter().map(|&g| rho[g * n + g].re).collect()
}

fn ext_rho(ext: &[C64], big_m: usize, d: usize, om: f64, t: f64) -> Vec<C64> {
    let mut acc = vec![C64::ZERO; d];
    for (bi, m) in (-(big_m as i32)..=(big_m as i32)).enumerate() {
        let ph = C64::cis(-(m as f64) * om * t);
        for i in 0..d {
            acc[i] = acc[i].mul_add(ph, ext[bi * d + i]);
        }
    }
    acc
}

/// One node of the walk, on any thread: the first thread to bring an n-state node with a beat owns the run.
pub(crate) fn path_node(node: &Node, t: f64, gs: &[usize]) {
    let span: f64 = std::env::var("ZLC_FLOQPATH").ok().and_then(|v| v.parse().ok()).unwrap_or(1000.0);
    let want_n: usize = std::env::var("ZLC_FLOQPATH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let n = node.dimension();
    if n != want_n {
        return;
    }
    let me = std::thread::current().id();
    let mut g = PATH.lock().unwrap();
    if let Some(run) = g.as_ref() {
        if run.done || run.thread != me {
            return;
        }
    }
    if g.is_none() {
        let beats: Vec<f64> = node.beats().iter().map(|b| b.value.abs()).filter(|&v| v > 0.0).collect();
        if beats.is_empty() {
            return;
        }
        let om = beats.iter().copied().fold(f64::INFINITY, f64::min);
        let d = n * n;
        let mut rho0 = vec![C64::ZERO; d];
        for &s in gs {
            rho0[s * n + s] = C64::real(1.0 / gs.len() as f64);
        }
        let ext = (0..=2usize)
            .map(|m| {
                let mut e = vec![C64::ZERO; d * (2 * m + 1)];
                e[m * d..(m + 1) * d].copy_from_slice(&rho0);
                e
            })
            .collect();
        *g = Some(PathRun { thread: me, n, om, gs: gs.to_vec(), t_start: t, prev: None, truth: rho0.clone(), truth2: rho0, ext, marks: 0, maxerr: [0.0; 3], maxest: [0.0; 2], maxself: 0.0, nodes: 0, done: false, wall: std::time::Instant::now(), span });
        eprintln!("FLOQPATH start: n {n}, beat {om:.4} rad/us, t {t:.4} us, span asked {span} us");
    }
    let run = g.as_mut().unwrap();
    if let Some(p) = &run.prev {
        if t <= p.t + 1e-9 {
            if t < p.t - 0.5 {
                eprintln!("FLOQPATH end: the walk went back from {:.3} to {t:.3} us (a new path) after {:.3} us, {} nodes", p.t, p.t - run.t_start, run.nodes);
                run.done = true;
            }
            return;
        }
    }
    let Some(nd) = node_data(node, t, run.om) else {
        eprintln!("FLOQPATH: eig failed at t {t}");
        run.done = true;
        return;
    };
    let (om, nn, d) = (run.om, run.n, run.n * run.n);
    if let Some(p) = run.prev.take() {
        let period = 2.0 * std::f64::consts::PI / om;
        let dtt = period / 64.0;
        for (rho, dt) in [(&mut run.truth, dtt), (&mut run.truth2, 0.5 * dtt)] {
            let (mut y, _) = p.ri.apply(rho);
            etd_span(&p.lam, &p.tilde, om, &mut y, p.t, t, dt);
            let (r2, _) = p.r.apply(&y);
            *rho = r2;
        }
        for big_m in 0..=2usize {
            let (lam_f, nfm) = ext_system(&p, big_m, om);
            let ext = &mut run.ext[big_m];
            let mut y = vec![C64::ZERO; ext.len()];
            for b in 0..(2 * big_m + 1) {
                let (yb, _) = p.ri.apply(&ext[b * d..(b + 1) * d]);
                y[b * d..(b + 1) * d].copy_from_slice(&yb);
            }
            let harm_f = vec![(0i32, nfm)];
            etd_span(&lam_f, &harm_f, 0.0, &mut y, p.t, t, (0.05f64).min(0.25 / p.v.max(1e-12)));
            for b in 0..(2 * big_m + 1) {
                let (rb, _) = p.r.apply(&y[b * d..(b + 1) * d]);
                ext[b * d..(b + 1) * d].copy_from_slice(&rb);
            }
        }
        let pt = pops_of(&run.truth, nn, &run.gs);
        let pt2 = pops_of(&run.truth2, nn, &run.gs);
        let pm: Vec<Vec<f64>> = (0..=2usize).map(|m| pops_of(&ext_rho(&run.ext[m], m, d, om, t), nn, &run.gs)).collect();
        let md = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        let err = [md(&pm[0], &pt), md(&pm[1], &pt), md(&pm[2], &pt)];
        let est = [md(&pm[1], &pm[0]), md(&pm[2], &pm[1])];
        run.maxself = run.maxself.max(md(&pt, &pt2));
        for i in 0..3 {
            run.maxerr[i] = run.maxerr[i].max(err[i]);
        }
        for i in 0..2 {
            run.maxest[i] = run.maxest[i].max(est[i]);
        }
        run.nodes += 1;
        let el = t - run.t_start;
        let marks = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0, 500.0, 700.0, 1000.0, 1500.0, 2000.0, 3000.0, 5000.0];
        while run.marks < marks.len() && el >= marks[run.marks] {
            let tr: f64 = (0..nn).map(|a| run.truth[a * nn + a].re).sum();
            eprintln!(
                "FLOQPATH t-t0 {el:.2} us ({} nodes, {:.1} s): now err M0 {:.3e} M1 {:.3e} M2 {:.3e}; est M0 {:.3e} (/act {:.3}) M1 {:.3e} (/act {:.3}); running max err {:.3e} {:.3e} {:.3e}, est {:.3e} {:.3e}; truth self-check {:.2e}; truth pops {:?} trace {:.6}",
                run.nodes,
                run.wall.elapsed().as_secs_f64(),
                err[0],
                err[1],
                err[2],
                est[0],
                est[0] / err[0].max(1e-300),
                est[1],
                est[1] / err[1].max(1e-300),
                run.maxerr[0],
                run.maxerr[1],
                run.maxerr[2],
                run.maxest[0],
                run.maxest[1],
                run.maxself,
                pt.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>(),
                tr
            );
            run.marks += 1;
        }
        if el >= run.span {
            eprintln!("FLOQPATH end: span reached");
            run.done = true;
        }
    }
    run.prev = Some(nd);
}

/// The first walk's held readings (t, r, κ) and ħ/m, for the fine path.
pub(crate) static READINGS: std::sync::Mutex<Option<(Vec<(f64, [f64; 3], [f64; 3])>, f64)>> = std::sync::Mutex::new(None);

/// Nodes every ZLC_FLOQPATH_H µs (default 0.0775) over the readings: r by the cubic Hermite on r and v = (ħ/m)κ at the
/// two readings, κ linear.
pub(crate) fn fine_nodes() -> Vec<(f64, [f64; 3], [f64; 3])> {
    let h: f64 = std::env::var("ZLC_FLOQPATH_H").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0775);
    let g = READINGS.lock().unwrap();
    let Some((rd, hm)) = g.as_ref() else { return Vec::new() };
    if rd.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let (t0, t1) = (rd[0].0, rd[rd.len() - 1].0);
    let steps = ((t1 - t0) / h).floor() as usize;
    let mut j = 0;
    for s in 0..=steps {
        let t = t0 + s as f64 * h;
        while j + 2 < rd.len() && rd[j + 1].0 < t {
            j += 1;
        }
        let (ta, ra, ka) = rd[j];
        let (tb, rb, kb) = rd[j + 1];
        let dt = tb - ta;
        let u = ((t - ta) / dt).clamp(0.0, 1.0);
        let (h00, h10, h01, h11) = (2.0 * u * u * u - 3.0 * u * u + 1.0, u * u * u - 2.0 * u * u + u, -2.0 * u * u * u + 3.0 * u * u, u * u * u - u * u);
        let r: [f64; 3] = std::array::from_fn(|i| h00 * ra[i] + h10 * dt * hm * ka[i] + h01 * rb[i] + h11 * dt * hm * kb[i]);
        let k: [f64; 3] = std::array::from_fn(|i| (1.0 - u) * ka[i] + u * kb[i]);
        out.push((t, r, k));
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// LIMIT-H round 2, item 2: the node spacing. A fine truth (position nodes every 1.24/64 µs, every beat resolved) against
// coarse nodes every H (the node at the interval's midpoint, held over the interval), each treated as:
//   F  -- the instant's generator frozen (the beat's phase at the midpoint: today's "every node a static node");
//   M0 -- the beat averaged (L0 alone);
//   E1 -- the second-order effective generator L_eff = Λ + Σ_k Ñ_k K_{−k}, K_{k,lj} = −Ñ_{k,lj}/(λ_l − λ_j + ikΩ),
//         static, the micromotion (1 + Σ_k K_k e^{−ikΩt}) put back at the reads;
//   X1 -- the M = 1 sideband system, exactly exponentiated.

/// r and κ at t by the cubic Hermite between the first walk's readings.
pub(crate) fn interp(t: f64) -> Option<([f64; 3], [f64; 3])> {
    let g = READINGS.lock().unwrap();
    let (rd, hm) = g.as_ref()?;
    if rd.len() < 2 || t < rd[0].0 || t > rd[rd.len() - 1].0 {
        return None;
    }
    let j = rd.partition_point(|x| x.0 <= t).saturating_sub(1).min(rd.len() - 2);
    let (ta, ra, ka) = rd[j];
    let (tb, rb, kb) = rd[j + 1];
    let dt = tb - ta;
    let u = ((t - ta) / dt).clamp(0.0, 1.0);
    let (h00, h10, h01, h11) = (2.0 * u * u * u - 3.0 * u * u + 1.0, u * u * u - 2.0 * u * u + u, -2.0 * u * u * u + 3.0 * u * u, u * u * u - u * u);
    let r: [f64; 3] = std::array::from_fn(|i| h00 * ra[i] + h10 * dt * hm * ka[i] + h01 * rb[i] + h11 * dt * hm * kb[i]);
    let k: [f64; 3] = std::array::from_fn(|i| (1.0 - u) * ka[i] + u * kb[i]);
    Some((r, k))
}

/// x = A⁻¹ b by Gaussian elimination with partial pivoting (small dense).
fn solve(a: &Mat, b: &[C64]) -> Vec<C64> {
    let n = a.rows;
    let mut m = a.clone();
    let mut x = b.to_vec();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| m[(i, c)].norm_sqr().total_cmp(&m[(j, c)].norm_sqr())).unwrap();
        if p != c {
            for j in 0..n {
                let t = m[(c, j)];
                m[(c, j)] = m[(p, j)];
                m[(p, j)] = t;
            }
            x.swap(c, p);
        }
        let piv = m[(c, c)];
        for i in (c + 1)..n {
            let f = m[(i, c)] / piv;
            if f == C64::ZERO {
                continue;
            }
            for j in c..n {
                let v = m[(c, j)];
                m[(i, j)] = m[(i, j)] - f * v;
            }
            let v = x[c];
            x[i] = x[i] - f * v;
        }
    }
    for c in (0..n).rev() {
        let mut s = x[c];
        for j in (c + 1)..n {
            s = s - m[(c, j)] * x[j];
        }
        x[c] = s / m[(c, c)];
    }
    x
}

/// e^{H·A} v for a static A by its eigen-decomposition (values, right, left).
fn expv(vals: &[C64], r: &Mat, ri: &Mat, v: &[C64], h: f64) -> Vec<C64> {
    let (mut y, _) = ri.apply(v);
    for (z, l) in y.iter_mut().zip(vals) {
        *z = *z * l.scale(h).exp();
    }
    r.apply(&y).0
}

struct Eff {
    vals: Vec<C64>,
    r: Mat,
    ri: Mat,
    /// K_k in the node's L0 eigenbasis.
    kick: Vec<(i32, Mat)>,
}

fn effective(nd: &NodeData, om: f64) -> Option<Eff> {
    let d = nd.lam.len();
    let mut kick = Vec::new();
    for (k, t) in &nd.tilde {
        let mut kk = Mat::zeros(d, d);
        for l in 0..d {
            for j in 0..d {
                let x = t[(l, j)];
                if x == C64::ZERO {
                    continue;
                }
                kk[(l, j)] = -(x / (nd.lam[l] - nd.lam[j] + C64::new(0.0, *k as f64 * om)));
            }
        }
        kick.push((*k, kk));
    }
    let mut leff = Mat::zeros(d, d);
    for i in 0..d {
        leff[(i, i)] = nd.lam[i];
    }
    for (k, t) in &nd.tilde {
        let km = &kick.iter().find(|x| x.0 == -k)?.1;
        let (p, _) = Mat::mul(t, km);
        for (o, x) in leff.data.iter_mut().zip(&p.data) {
            *o = *o + *x;
        }
    }
    let (e, _) = motion_core::eig(&leff).ok()?;
    Some(Eff { vals: e.values.clone(), r: e.right.clone(), ri: e.left.clone(), kick })
}

/// (1 + Σ_k K_k e^{−ikΩt}) as a matrix (eigenbasis).
fn dress(eff: &Eff, om: f64, t: f64, d: usize) -> Mat {
    let mut m = Mat::zeros(d, d);
    for i in 0..d {
        m[(i, i)] = C64::ONE;
    }
    for (k, kk) in &eff.kick {
        let ph = C64::cis(-(*k as f64) * om * t);
        for (o, x) in m.data.iter_mut().zip(&kk.data) {
            *o = o.mul_add(*x, ph);
        }
    }
    m
}

/// The harmonics L_m (|m| ≤ 2, absolute phase) in the physical basis.
fn harm_phys(node: &Node, t: f64, om: f64) -> Vec<(i32, Mat)> {
    let n = node.dimension();
    let d = n * n;
    let period = 2.0 * std::f64::consts::PI / om;
    let ts: Vec<f64> = (0..8).map(|j| t + period * j as f64 / 8.0).collect();
    let samples: Vec<Mat> = ts.iter().map(|&tj| liouvillian(node, tj)).collect();
    (-2i32..=2)
        .map(|m| {
            let mut lm = Mat::zeros(d, d);
            for (s, &tj) in samples.iter().zip(&ts) {
                let ph = C64::cis(m as f64 * om * tj).scale(1.0 / 8.0);
                for (o, x) in lm.data.iter_mut().zip(&s.data) {
                    *o = o.mul_add(ph, *x);
                }
            }
            (m, lm)
        })
        .collect()
}

/// The M-sideband system's matrix in the physical basis: blocks (m, m) = L_0 + imΩ, (m, m − k) = L_k.
fn ext_phys(h: &[(i32, Mat)], big_m: usize, om: f64) -> Mat {
    let d = h[0].1.rows;
    let nb = 2 * big_m + 1;
    let mut b = Mat::zeros(d * nb, d * nb);
    for (bi, m) in (-(big_m as i32)..=(big_m as i32)).enumerate() {
        for (k, l) in h {
            let src = m - k;
            if src.abs() > big_m as i32 {
                continue;
            }
            let bj = (src + big_m as i32) as usize;
            for i in 0..d {
                for j in 0..d {
                    b[(bi * d + i, bj * d + j)] = l[(i, j)];
                }
            }
        }
        for i in 0..d {
            b[(bi * d + i, bi * d + i)] = b[(bi * d + i, bi * d + i)] + C64::new(0.0, m as f64 * om);
        }
    }
    b
}

/// e^{Ω} v with Ω = h·B_mid + (h²/12)[B_b − B_a, B_mid] (the fourth-order Magnus of a generator linear over the step;
/// `order1` false: h·B_mid alone).
fn magnus_step(ba: &Mat, bm: &Mat, bb: &Mat, h: f64, v: &[C64], order1: bool) -> Vec<C64> {
    let dim = bm.rows;
    let mut om = bm.clone();
    for x in om.data.iter_mut() {
        *x = x.scale(h);
    }
    if order1 {
        let mut db = bb.clone();
        for (o, x) in db.data.iter_mut().zip(&ba.data) {
            *o = *o - *x;
        }
        let (p, _) = Mat::mul(&db, bm);
        let (q, _) = Mat::mul(bm, &db);
        for i in 0..dim * dim {
            om.data[i] = om.data[i] + (p.data[i] - q.data[i]).scale(h * h / 12.0);
        }
    }
    match motion_core::eig(&om) {
        Ok((e, _)) => expv(&e.values, &e.right, &e.left, v, 1.0),
        Err(_) => v.to_vec(),
    }
}

/// The test along the first walk (the model's nodes from `make`), span µs from the walk's first reading.
pub(crate) fn node_spacing_test(make: &dyn Fn(f64) -> Option<motion_model::NodeRef>, gs: &[usize], span: f64) {
    let wall = std::time::Instant::now();
    let t0 = { READINGS.lock().unwrap().as_ref().map(|x| x.0[0].0) }.unwrap_or(0.0);
    let Some(first) = make(t0) else { eprintln!("FLOQNODE: no node at t0"); return };
    let n = first.dimension();
    let d = n * n;
    let beats: Vec<f64> = first.beats().iter().map(|b| b.value.abs()).filter(|&v| v > 0.0).collect();
    let om = if beats.is_empty() { 13.1868 } else { beats.iter().copied().fold(f64::INFINITY, f64::min) };
    let unit = 1.24;
    let reads = (span / unit).floor() as usize;
    let mut rho0 = vec![C64::ZERO; d];
    for &s in gs {
        rho0[s * n + s] = C64::real(1.0 / gs.len() as f64);
    }
    let pops = |rho: &[C64]| -> Vec<f64> { gs.iter().map(|&g| rho[g * n + g].re).collect() };
    let md = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
    // The kick sizes at the first node: the largest |K_k| element per |k| (resonance check of the perturbative E1).
    if let Some(nd) = node_data(&first, t0, om) {
        for kabs in 1..=2i32 {
            let mut worst = (0.0f64, C64::ZERO, C64::ZERO);
            for (k, tm) in &nd.tilde {
                if k.abs() != kabs { continue; }
                for l in 0..d { for j in 0..d {
                    let x = tm[(l, j)];
                    if x == C64::ZERO { continue; }
                    let den = nd.lam[l] - nd.lam[j] + C64::new(0.0, *k as f64 * om);
                    let v = (x / den).norm_sqr().sqrt();
                    if v > worst.0 { worst = (v, x, den); }
                } }
            }
            eprintln!("FLOQNODE n {n}: |k| {kabs}: largest |K| element {:.3e} (coupling {:.3e}, denominator {:.3e}{:+.3e}i)", worst.0, worst.1.norm_sqr().sqrt(), worst.2.re, worst.2.im);
        }
    }
    // The truth: nodes every unit/64, every beat resolved (ETDRK4, steps of a period/64).
    let hf = unit / 64.0;
    let period = 2.0 * std::f64::consts::PI / om;
    let mut truth: Vec<Vec<f64>> = vec![pops(&rho0)];
    {
        let mut rho = rho0.clone();
        let mut t = t0;
        for _ in 0..(reads * 64) {
            let Some(node) = make(t + 0.5 * hf) else { eprintln!("FLOQNODE: no node at {t}"); return };
            let Some(nd) = node_data(&node, t + 0.5 * hf, om) else { return };
            let (mut y, _) = nd.ri.apply(&rho);
            etd_span(&nd.lam, &nd.tilde, om, &mut y, t, t + hf, period / 64.0);
            rho = nd.r.apply(&y).0;
            t += hf;
            if ((t - t0) / unit - ((t - t0) / unit).round()).abs() < 1e-9 {
                truth.push(pops(&rho));
            }
        }
    }
    eprintln!("FLOQNODE n {n}: truth over {:.2} us, {} reads, {:.1} s", reads as f64 * unit, truth.len() - 1, wall.elapsed().as_secs_f64());
    const NAMES: [&str; 7] = ["frozen instant", "M0", "X1", "M0+D1", "X1+D1", "E1 (k=+-1,+-2)", "E1 (k=+-1 only)"];
    let mut results: Vec<(f64, Vec<Vec<Vec<f64>>>)> = Vec::new();
    for &div in &[16usize, 8, 4, 2, 1] {
        let h = unit / div as f64;
        let mut out: Vec<Vec<Vec<f64>>> = (0..NAMES.len()).map(|_| vec![pops(&rho0)]).collect();
        let mut rf = rho0.clone();
        let mut s0 = rho0.clone();
        let mut s0d = rho0.clone();
        let x_init = { let mut e = vec![C64::ZERO; 3 * d]; e[d..2 * d].copy_from_slice(&rho0); e };
        let mut x1 = x_init.clone();
        let mut x1d = x_init;
        let mut e_slow: [Option<Vec<C64>>; 2] = [None, None];
        let mut t = t0;
        let mut ha: Option<Vec<(i32, Mat)>> = None;
        for s in 0..(reads * div) {
            let tm = t + 0.5 * h;
            let Some(node) = make(tm) else { return };
            let Some(nd) = node_data(&node, tm, om) else { return };
            let hm_ = harm_phys(&node, tm, om);
            let ha_ = match ha.take() { Some(x) => x, None => { let Some(na) = make(t) else { return }; harm_phys(&na, t, om) } };
            let Some(nb) = make(t + h) else { return };
            let hb_ = harm_phys(&nb, t + h, om);
            // F.
            let lf = liouvillian(&node, tm);
            if let Ok((e, _)) = motion_core::eig(&lf) { rf = expv(&e.values, &e.right, &e.left, &rf, h); }
            // M0, M0+D1 (the rest harmonic alone, linear over the step for D1).
            let (b0a, b0m, b0b) = (ext_phys(&ha_, 0, om), ext_phys(&hm_, 0, om), ext_phys(&hb_, 0, om));
            s0 = magnus_step(&b0a, &b0m, &b0b, h, &s0, false);
            s0d = magnus_step(&b0a, &b0m, &b0b, h, &s0d, true);
            // X1, X1+D1.
            let (b1a, b1m, b1b) = (ext_phys(&ha_, 1, om), ext_phys(&hm_, 1, om), ext_phys(&hb_, 1, om));
            x1 = magnus_step(&b1a, &b1m, &b1b, h, &x1, false);
            x1d = magnus_step(&b1a, &b1m, &b1b, h, &x1d, true);
            // E1, two variants.
            let mut reads_e: [Vec<C64>; 2] = [Vec::new(), Vec::new()];
            for (vi, only1) in [false, true].into_iter().enumerate() {
                let nd2 = NodeData { t: nd.t, lam: nd.lam.clone(), r: nd.r.clone(), ri: nd.ri.clone(), tilde: nd.tilde.iter().filter(|x| !only1 || x.0.abs() == 1).cloned().collect(), v: nd.v };
                let Some(eff) = effective(&nd2, om) else { return };
                let slow_phys = match &e_slow[vi] {
                    Some(x) => x.clone(),
                    None => { let (b, _) = nd.ri.apply(&rho0); let y = solve(&dress(&eff, om, t, d), &b); nd.r.apply(&y).0 }
                };
                let (y0, _) = nd.ri.apply(&slow_phys);
                let y1 = expv(&eff.vals, &eff.r, &eff.ri, &y0, h);
                e_slow[vi] = Some(nd.r.apply(&y1).0);
                let (v, _) = dress(&eff, om, t + h, d).apply(&y1);
                reads_e[vi] = nd.r.apply(&v).0;
            }
            ha = Some(hb_);
            t += h;
            if (s + 1) % div == 0 {
                out[0].push(pops(&rf));
                out[1].push(pops(&s0));
                out[2].push(pops(&ext_rho(&x1, 1, d, om, t)));
                out[3].push(pops(&s0d));
                out[4].push(pops(&ext_rho(&x1d, 1, d, om, t)));
                out[5].push(pops(&reads_e[0]));
                out[6].push(pops(&reads_e[1]));
            }
        }
        let errs: Vec<String> = out.iter().zip(NAMES).map(|(o, nm)| format!("{nm} {:.3e}", o.iter().zip(&truth).map(|(a, b)| md(a, b)).fold(0.0f64, f64::max))).collect();
        let pair = |i: usize, j: usize| out[i].iter().zip(&out[j]).map(|(a, b)| md(a, b)).fold(0.0f64, f64::max);
        eprintln!("FLOQNODE n {n} h {h:.4} us (omega h {:.2}): largest pop error over the span: {}; two-level: |X1-M0| {:.3e}, |M0+D1 - M0| {:.3e}, |X1+D1 - X1| {:.3e}, |E1(1) - M0| {:.3e} ({:.1} s)", om * h, errs.join(", "), pair(2, 1), pair(3, 1), pair(4, 2), pair(6, 1), wall.elapsed().as_secs_f64());
        results.push((h, out));
    }
    for w in results.windows(2) {
        let (hs, a) = (&w[0].0, &w[0].1);
        let (hl, b) = (&w[1].0, &w[1].1);
        let est: Vec<String> = (0..NAMES.len()).map(|i| format!("{} {:.3e}", NAMES[i], a[i].iter().zip(&b[i]).map(|(x, y)| md(x, y)).fold(0.0f64, f64::max))).collect();
        eprintln!("FLOQNODE n {n} h {hl:.4} vs {hs:.4}: change: {}", est.join(", "));
    }
    if let Some(node) = make(t0 + 1.0) {
        let reps = 30;
        let time = |f: &dyn Fn()| { let s = std::time::Instant::now(); for _ in 0..reps { f(); } s.elapsed().as_secs_f64() / reps as f64 * 1e3 };
        let nd = node_data(&node, t0 + 1.0, om).unwrap();
        let hh = harm_phys(&node, t0 + 1.0, om);
        let harm_ms = time(&|| { let _ = harm_phys(&node, t0 + 1.0, om); });
        let lf = liouvillian(&node, t0 + 1.0);
        let eig0 = time(&|| { let _ = motion_core::eig(&lf); });
        let e1 = time(&|| { let _ = effective(&nd, om); });
        let x1 = time(&|| { let _ = motion_core::eig(&ext_phys(&hh, 1, om)); });
        let x2 = time(&|| { let _ = motion_core::eig(&ext_phys(&hh, 2, om)); });
        eprintln!("FLOQNODE n {n} cost per node (ms, one thread): harmonics by 8 samples {harm_ms:.3}; eig of the {d}-dim L (M0) {eig0:.3}; E1 (K, L_eff, its eig; on top of M0's eig) {e1:.3}; X1 ({}-dim eig) {x1:.3}; X2 ({}-dim eig) {x2:.3}", 3 * d, 5 * d);
    }
    eprintln!("FLOQNODE took {:.1} s", wall.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------------------------------------------------------
// LIMIT-H round 2, item 6: the trajectory kernel (LIMIT_F §2.1: Magnus's first term solved per gap, tilt2 with the two
// ends' commutator) against the M-sideband fold, on the wavefunction x' = −iĜ(t)x at one node (position held), the
// same steps h: the state and the time integral of the force F_i = −Re⟨x|Σ_k ∂_iH_k e^{−iΩ_k t}|x⟩/‖x‖² per step.

fn gl8() -> ([f64; 8], [f64; 8]) {
    let x = [-0.960_289_856_497_536_3, -0.796_666_477_413_626_7, -0.525_532_409_916_329, -0.183_434_642_495_649_8, 0.183_434_642_495_649_8, 0.525_532_409_916_329, 0.796_666_477_413_626_7, 0.960_289_856_497_536_3];
    let w = [0.101_228_536_290_376_3, 0.222_381_034_453_374_5, 0.313_706_645_877_887_3, 0.362_683_783_378_362, 0.362_683_783_378_362, 0.313_706_645_877_887_3, 0.222_381_034_453_374_5, 0.101_228_536_290_376_3];
    (x, w)
}

pub(crate) fn kernel_compare(node: &Node) {
    let wall = std::time::Instant::now();
    let n = node.dimension();
    let beats: Vec<f64> = node.beats().iter().map(|b| b.value).collect();
    let om = beats.iter().map(|v| v.abs()).filter(|&v| v > 0.0).fold(f64::INFINITY, f64::min);
    if !om.is_finite() {
        eprintln!("KCOMP n {n}: no beat");
        return;
    }
    let period = 2.0 * std::f64::consts::PI / om;
    let t0 = node.t;
    // G's harmonics (absolute phase), |m| ≤ 2, from 8 samples.
    let ts: Vec<f64> = (0..8).map(|j| t0 + period * j as f64 / 8.0).collect();
    let gs: Vec<Mat> = ts.iter().map(|&t| motion_model::riccati::generator_at(node, t).0).collect();
    let harm: Vec<(i32, Mat)> = (-2i32..=2).map(|m| {
        let mut gm = Mat::zeros(n, n);
        for (g, &t) in gs.iter().zip(&ts) { let ph = C64::cis(m as f64 * om * t).scale(0.125); for (o, x) in gm.data.iter_mut().zip(&g.data) { *o = o.mul_add(ph, *x); } }
        (m, gm)
    }).collect();
    let (e, _) = match motion_core::eig(&harm[2].1) { Ok(x) => x, Err(_) => return };
    let lam = e.values.clone();
    let (v, w) = (e.right.clone(), e.left.clone());
    let hat: Vec<(i32, Mat)> = harm.iter().filter(|x| x.0 != 0).map(|(m, g)| { let (a, _) = Mat::mul(&w, g); (*m, Mat::mul(&a, &v).0) }).collect();
    // The force axis: the largest gradient.
    let axis = (0..3).max_by(|&a, &b| {
        let s = |i: usize| (0..node.slots()).map(|k| node.gradient(i, k).iter().map(|c| c.norm_sqr()).sum::<f64>()).sum::<f64>();
        s(a).total_cmp(&s(b))
    }).unwrap();
    let force = |x: &[C64], t: f64| -> f64 {
        let mut q = vec![C64::ZERO; n];
        for k in 0..node.slots() {
            let ph = C64::cis(-beats[k] * t);
            let g = node.gradient(axis, k);
            for a in 0..n { for b in 0..n { q[a] = q[a] + g[a * n + b] * x[b] * ph; } }
        }
        let num: f64 = x.iter().zip(&q).map(|(a, b)| (a.conj() * *b).re).sum();
        let den: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        -num / den
    };
    // −iĜ in the eigenbasis: λ' = −iλ, Ñ_k = −iĜ_k.
    let lam_m: Vec<C64> = lam.iter().map(|l| *l * C64::new(0.0, -1.0)).collect();
    let nk: Vec<(i32, Mat)> = hat.iter().map(|(k, m)| (*k, Mat { rows: n, cols: n, data: m.data.iter().map(|x| *x * C64::new(0.0, -1.0)).collect() })).collect();
    // The initial state: the ground states' even superposition, in the eigenbasis.
    let mut x0 = vec![C64::ZERO; n];
    for (i, z) in x0.iter_mut().enumerate() { *z = C64::cis(0.3 * i as f64).scale(1.0 / (n as f64).sqrt()); }
    let (z0, _) = w.apply(&x0);
    let total = 20.0;
    let unit = 1.24;
    let (gx, gw) = gl8();
    // The truth on a step's Gauss points: ETDRK4 from the step's start, period/256.
    let truth_at = |z: &[C64], ta: f64, s: f64| -> Vec<C64> { let mut y = z.to_vec(); if s > 0.0 { etd_span(&lam_m, &nk, om, &mut y, ta, ta + s, period / 256.0); } y };
    let phys = |z: &[C64]| v.apply(z).0;
    for &div in &[16usize, 8, 4, 2] {
        let h = unit / div as f64;
        let steps = (total / h).round() as usize;
        // Each method's z at the step's start, and its z at s ∈ [0, h] from it.
        let mut zt = z0.clone();
        let mut zf = z0.clone();
        let mut zf1 = z0.clone();
        let mut ext: Vec<Vec<C64>> = (1..=2usize).map(|m| { let mut e = vec![C64::ZERO; n * (2 * m + 1)]; e[m * n..(m + 1) * n].copy_from_slice(&z0); e }).collect();
        let exts: Vec<(Vec<C64>, Mat, Mat)> = (1..=2usize).map(|m| {
            let nb = 2 * m + 1;
            let mut b = Mat::zeros(n * nb, n * nb);
            for (bi, mm) in (-(m as i32)..=(m as i32)).enumerate() {
                for i in 0..n { b[(bi * n + i, bi * n + i)] = lam_m[i] + C64::new(0.0, mm as f64 * om); }
                for (k, t) in &nk { let src = mm - k; if src.abs() > m as i32 { continue; } let bj = (src + m as i32) as usize; for i in 0..n { for j in 0..n { b[(bi * n + i, bj * n + j)] = t[(i, j)]; } } }
            }
            let (e, _) = motion_core::eig(&b).expect("ext eig");
            (e.values.clone(), e.right.clone(), e.left.clone())
        }).collect();
        // F's step from z at ta over s (Magnus 1 exact per gap, + the two ends' commutator where `comm`).
        let fstep = |z: &[C64], ta: f64, s: f64, comm: bool| -> Vec<C64> {
            if s <= 0.0 { return z.to_vec(); }
            let a_at = |u: f64| -> Mat {
                let mut a = Mat::zeros(n, n);
                for (k, t) in &nk { for p in 0..n { for q in 0..n { let x = t[(p, q)]; if x == C64::ZERO { continue; } let wv = (lam_m[q] - lam_m[p]) * C64::new(0.0, -1.0) * C64::new(0.0, -1.0); let _ = wv; a[(p, q)] = a[(p, q)] + x * C64::cis(-(*k as f64) * om * ta) * ((lam_m[q] - lam_m[p]).scale(u) + C64::new(0.0, -(*k as f64) * om * u)).exp(); } } }
                a
            };
            // Ω1 = ∫_0^s A(u) du exactly: A_pq(u) = Ñ_k,pq e^{−ikΩta} e^{(λ'_q − λ'_p − ikΩ)u}.
            let mut o1 = Mat::zeros(n, n);
            for (k, t) in &nk { for p in 0..n { for q in 0..n {
                let x = t[(p, q)]; if x == C64::ZERO { continue; }
                let wq = (lam_m[q] - lam_m[p]) + C64::new(0.0, -(*k as f64) * om);
                let z = wq.scale(s);
                let integ = if z.norm_sqr() < 1e-4 { C64::real(s) * (C64::ONE + z.scale(0.5) + (z * z).scale(1.0 / 6.0)) } else { (z.exp() - C64::ONE) / wq };
                o1[(p, q)] = o1[(p, q)] + x * C64::cis(-(*k as f64) * om * ta) * integ;
            } } }
            // y = e^{−Λ'u} z(ta + u) in the step's own frame: y(0) = z.
            let y = z.to_vec();
            let (a1, _) = o1.apply(&y);
            let (a2, _) = o1.apply(&a1);
            let (a3, _) = o1.apply(&a2);
            let mut yn: Vec<C64> = (0..n).map(|i| y[i] + a1[i] + a2[i].scale(0.5) + a3[i].scale(1.0 / 6.0)).collect();
            if comm {
                let (aa, ab) = (a_at(0.0), a_at(s));
                let (p1, _) = aa.apply(&y); let (p2, _) = ab.apply(&p1);
                let (q1, _) = ab.apply(&y); let (q2, _) = aa.apply(&q1);
                for i in 0..n { yn[i] = yn[i] + (p2[i] - q2[i]).scale(s * s / 12.0); }
            }
            (0..n).map(|i| yn[i] * lam_m[i].scale(s).exp()).collect()
        };
        let ext_at = |m: usize, e: &[C64], s: f64, t_end: f64| -> Vec<C64> {
            let (vals, r, ri) = &exts[m - 1];
            let y = expv(vals, r, ri, e, s);
            let mut acc = vec![C64::ZERO; n];
            for (bi, mm) in (-(m as i32)..=(m as i32)).enumerate() { let ph = C64::cis(-(mm as f64) * om * t_end); for i in 0..n { acc[i] = acc[i].mul_add(ph, y[bi * n + i]); } }
            acc
        };
        let mut err_state = [0.0f64; 4];
        let mut f_err = [0.0f64; 4];
        let mut f_abs = 0.0f64;
        let mut ta = t0;
        let rel = |a: &[C64], b: &[C64]| -> f64 {
            let (pa, pb) = (phys(a), phys(b));
            let na = pa.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
            let nb = pb.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
            pa.iter().zip(&pb).map(|(x, y)| (x.scale(1.0 / na) - y.scale(1.0 / nb)).norm_sqr()).sum::<f64>().sqrt()
        };
        for _ in 0..steps {
            // The force's time integral over the step by 8 Gauss points, each method's state there.
            let mut fi = [0.0f64; 5];
            for (xg, wg) in gx.iter().zip(&gw) {
                let s = 0.5 * h * (xg + 1.0);
                let tq = ta + s;
                let wq = 0.5 * h * wg;
                fi[0] += wq * force(&phys(&truth_at(&zt, ta, s)), tq);
                fi[1] += wq * force(&phys(&fstep(&zf1, ta, s, false)), tq);
                fi[2] += wq * force(&phys(&fstep(&zf, ta, s, true)), tq);
                fi[3] += wq * force(&phys(&ext_at(1, &ext[0], s, tq)), tq);
                fi[4] += wq * force(&phys(&ext_at(2, &ext[1], s, tq)), tq);
            }
            f_abs += fi[0].abs();
            for i in 0..4 { f_err[i] += (fi[i + 1] - fi[0]).abs(); }
            zt = truth_at(&zt, ta, h);
            zf1 = fstep(&zf1, ta, h, false);
            zf = fstep(&zf, ta, h, true);
            for m in 1..=2usize { let (vals, r, ri) = &exts[m - 1]; ext[m - 1] = expv(vals, r, ri, &ext[m - 1], h); }
            ta += h;
            let e1 = ext_at(1, &ext[0], 0.0, ta);
            let e2 = ext_at(2, &ext[1], 0.0, ta);
            err_state[0] = err_state[0].max(rel(&zf1, &zt));
            err_state[1] = err_state[1].max(rel(&zf, &zt));
            err_state[2] = err_state[2].max(rel(&e1, &zt));
            err_state[3] = err_state[3].max(rel(&e2, &zt));
        }
        eprintln!("KCOMP n {n} h {h:.4} us (omega h {:.2}), {steps} steps over {total} us: largest state error (normalized): F Magnus-1 {:.3e}, F Magnus-1 + ends' commutator {:.3e}, sideband M1 {:.3e}, M2 {:.3e}; force-integral error (sum |dF| / sum |F|, sum |F| {f_abs:.3e}): {:.3e}, {:.3e}, {:.3e}, {:.3e} ({:.1} s)",
            om * h, err_state[0], err_state[1], err_state[2], err_state[3], f_err[0] / f_abs, f_err[1] / f_abs, f_err[2] / f_abs, f_err[3] / f_abs, wall.elapsed().as_secs_f64());
    }
}
