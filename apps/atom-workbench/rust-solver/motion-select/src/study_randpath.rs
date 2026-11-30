//! LIMIT-Z research (ZLC_RANDPATH=1): the selection's paths as random polylines in the bound region instead of the
//! scout's trajectories. Everything else (the reference's and the candidates' folds, the walk, the reads, the
//! records) as it is; only the nodes' positions and wave numbers (and each path's start block) are replaced.
//!
//! The polyline (one per path, its own seed):
//! - the bound region {(r, κ): U(r) + (ħ/m)κ²/2 ≤ E_cap}, U the populations-averaged tweezer potential (uniform
//!   ground populations), E_cap = min(escape 0, the scout's highest held reading energy) or ZLC_RP_ECAP (rad/µs);
//! - its first point uniform in the positional region {U < E_cap} (uniform in volume: weighted to the trap's edge);
//! - each segment's speed u·κ_max(r), κ_max(r) = sqrt(2(E_cap − U(r))/(ħ/m)) at the segment's vertex, u stratified
//!   over the segments (8 strata), its direction isotropic; straight, folded back (specular on ∇U) where it would
//!   leave the region (ZLC_RP_MODE=jump: restarted at a fresh interior point instead, no turn);
//! - a new segment every ZLC_RP_SEG µs (default π/ω_max, the fastest trap axis's half period);
//! - ZLC_RP_VSCALE: κ and the displacement scaled, the region's test on the unscaled κ (the same geometric path,
//!   traversed slower or faster);
//! - a static prefix of ZLC_RP_PRE·τ_mem (default 1) at the first point: the internal state relaxes to the local
//!   steady state there; its start block the scout readings' mean ground populations (diagonal).
//! Each path's weight, history and loss time are the drawn scout path's (i mod the drawn count), its weight shared
//! by the paths copying it: the conversions weight by the real walks' energy distribution.
//! ZLC_RP_N the path count (default the drawn count), ZLC_RP_SEED the seed.

use crate::paths::{Path, Paths};
use motion_atom::GROUND;
use motion_core::{Vec3, C64};
use motion_model::Model;
use motion_step::{Outcome, Trajectory};

pub(crate) fn active() -> bool {
    std::env::var("ZLC_RANDPATH").is_ok()
}

fn envf(k: &str) -> Option<f64> {
    std::env::var(k).ok().and_then(|v| v.parse().ok())
}

/// SplitMix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn direction(&mut self) -> Vec3 {
        let z = 2.0 * self.uniform() - 1.0;
        let phi = std::f64::consts::TAU * self.uniform();
        let s = (1.0 - z * z).max(0.0).sqrt();
        [s * phi.cos(), s * phi.sin(), z]
    }
}

struct Region<'a> {
    model: &'a Model,
    cap: f64,
    hm: f64,
    box_: [(f64, f64); 3],
}

impl Region<'_> {
    fn u(&self, r: &Vec3) -> (f64, Vec3) {
        let (w, _) = self.model.scene().trap_potential(&self.model.depths(), r);
        let mut v = 0.0;
        let mut g = [0.0; 3];
        for q in w.iter() {
            v += q.value / GROUND as f64;
            for a in 0..3 {
                g[a] += q.gradient[a] / GROUND as f64;
            }
        }
        (v, g)
    }
    fn kappa_max(&self, r: &Vec3) -> f64 {
        (2.0 * (self.cap - self.u(r).0).max(0.0) / self.hm).sqrt()
    }
    fn interior(&self, rng: &mut Rng) -> Vec3 {
        for _ in 0..100_000 {
            let r = [0, 1, 2].map(|a| self.box_[a].0 + (self.box_[a].1 - self.box_[a].0) * rng.uniform());
            if self.u(&r).0 < self.cap {
                return r;
            }
        }
        [0.0; 3]
    }
}

/// The region's extent along ±axis a from the bottom: the first U ≥ cap, by bisection on [0, 200 µm].
fn extent(reg: &Region<'_>, a: usize, sign: f64) -> f64 {
    let at = |s: f64| {
        let mut r = [0.0; 3];
        r[a] = sign * s;
        reg.u(&r).0
    };
    let (mut lo, mut hi) = (0.0, 0.05);
    while at(hi) < reg.cap && hi < 200.0 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if at(m) < reg.cap {
            lo = m;
        } else {
            hi = m;
        }
    }
    hi
}

/// The paths' nodes, start blocks, walks and groups replaced by the polylines (every path's nodes at the paths' h
/// over [0, L]); the weights, histories and loss times the drawn paths'.
pub(crate) fn replace(paths: &mut Paths, model: &Model, runs: &[(Trajectory, Outcome)]) -> Result<(), String> {
    let drawn: Vec<Path> = paths.set.paths.iter().filter(|p| !p.late).cloned().collect();
    if drawn.is_empty() {
        return Err("ZLC_RANDPATH: no drawn path to copy the weights from".into());
    }
    let n = std::env::var("ZLC_RP_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(drawn.len());
    let seed = std::env::var("ZLC_RP_SEED").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1);
    let vscale = envf("ZLC_RP_VSCALE").unwrap_or(1.0);
    // The prefix fixed at the first call's τ_mem: the extensions resume the kept walks on the same nodes.
    static PRE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let pre = *PRE.get_or_init(|| envf("ZLC_RP_PRE").unwrap_or(1.0) * if paths.memory.is_finite() { paths.memory } else { 0.0 });
    let jump = std::env::var("ZLC_RP_MODE").as_deref() == Ok("jump");
    let hm = model.scene().hbar_over_mass();
    let depths = model.depths();
    // E_cap: the scout's highest held reading energy, at most the escape (0).
    let mut e_max = f64::NEG_INFINITY;
    let mut pops = [0.0; GROUND];
    let mut count: f64 = 0.0;
    for (_, o) in runs {
        for r in o.readings.iter().filter(|r| r.held) {
            let tot: f64 = r.rows.iter().take(GROUND).sum();
            let mut p = [0.0; GROUND];
            for g in 0..GROUND {
                p[g] = if tot > 0.0 { r.rows[g] / tot } else { 1.0 / GROUND as f64 };
                pops[g] += p[g];
            }
            count += 1.0;
            let (loss, _) = model.scene().loss_energy(&depths, &r.r, &r.kappa, &p);
            e_max = e_max.max(loss.energy);
        }
    }
    for p in pops.iter_mut() {
        *p /= count.max(1.0);
    }
    let cap = envf("ZLC_RP_ECAP").unwrap_or_else(|| e_max.min(0.0));
    let mut reg = Region { model, cap, hm, box_: [(0.0, 0.0); 3] };
    let (u0, _) = reg.u(&[0.0; 3]);
    for a in 0..3 {
        reg.box_[a] = (-extent(&reg, a, -1.0), extent(&reg, a, 1.0));
    }
    // ω_max from the bottom's Hessian (finite differences of the gradient).
    let mut omega_max: f64 = 0.0;
    for a in 0..3 {
        let d = 1e-3;
        let mut rp = [0.0; 3];
        rp[a] = d;
        let mut rm = [0.0; 3];
        rm[a] = -d;
        let k = (reg.u(&rp).1[a] - reg.u(&rm).1[a]) / (2.0 * d);
        if k > 0.0 {
            omega_max = omega_max.max((hm * k).sqrt());
        }
    }
    let seg = envf("ZLC_RP_SEG").unwrap_or(if omega_max > 0.0 { std::f64::consts::PI / omega_max } else { f64::INFINITY });
    let h = paths.spacing;
    let length = paths.length.min(paths.run);
    eprintln!(
        "RANDPATH n {n} seed {seed} cap {cap:.4e} rad/us (scout max {e_max:.4e}, bottom {u0:.4e}) box x [{:.3}, {:.3}] y [{:.3}, {:.3}] z [{:.3}, {:.3}] um, omega_max {omega_max:.4e} /us, seg {seg:.3} us, vscale {vscale}, prefix {pre:.2} us, mode {}, h {h:.4} us, L {length:.2} us, kappa_max(0) {:.4e} /um",
        reg.box_[0].0, reg.box_[0].1, reg.box_[1].0, reg.box_[1].1, reg.box_[2].0, reg.box_[2].1, if jump { "jump" } else { "fold" }, reg.kappa_max(&[0.0; 3])
    );
    let mut ground = vec![C64::new(0.0, 0.0); GROUND * GROUND];
    for g in 0..GROUND {
        ground[g * GROUND + g] = C64::new(pops[g], 0.0);
    }
    const STRATA: usize = 8;
    // v2 (default): each segment in its own energy shell E_seg = U_min + (E_cap − U_min)·s², s (the speed at the
    // bottom over the escape speed there) stratified; its speed u·κ_max(r; E_seg), u stratified; folded back at the
    // shell. ZLC_RP_SHELL=0: v1, every segment in the one region up to E_cap.
    // v3 (default, ZLC_RP_SHELL=2): the segment's speed s·v_esc, v_esc = sqrt(2(E_cap − U_min)/(ħ/m))·(ħ/m) the
    // escape speed at the bottom, s stratified, independent of the position; the segment in {U(r) ≤ E_cap − K}.
    let mode: u8 = std::env::var("ZLC_RP_SHELL").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    // v4 (ZLC_RP_SHELL=3): v2's shells with the kinetic share K/(E_seg − U(r)) uniform (not the speed share).
    let shell = mode == 1 || mode == 3 || mode == 4;
    let level = |s: f64| if shell { u0 + (cap - u0) * s * s } else { cap };
    let k_esc = (2.0 * (cap - u0) / hm).sqrt();
    let mut out: Vec<Path> = Vec::with_capacity(n);
    let (mut folds, mut jumps, mut segs, mut forced) = (0usize, 0usize, 0usize, 0usize);
    for i in 0..n {
        let mut rng = Rng(seed.wrapping_mul(0x1000_0000_01B3) ^ (i as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
        let src = &drawn[i % drawn.len()];
        let draw = |j: usize, rng: &mut Rng| -> (f64, f64, Vec3) {
            let s = (((i * 5 + j) % STRATA) as f64 + rng.uniform()) / STRATA as f64;
            let u = (((i + j * 3) % STRATA) as f64 + rng.uniform()) / STRATA as f64;
            (level(s), u, rng.direction())
        };
        let interior = |e: f64, rng: &mut Rng| -> Vec3 {
            let sub = Region { model: reg.model, cap: e, hm, box_: reg.box_ };
            let b = [0, 1, 2].map(|a| (-extent(&sub, a, -1.0), extent(&sub, a, 1.0)));
            let sub = Region { box_: b, ..sub };
            sub.interior(rng)
        };
        let speed = |e: f64, u: f64, r: &Vec3, d: Vec3| -> Vec3 {
            let k = if mode == 2 { u * k_esc } else if mode == 3 { u.sqrt() * (2.0 * (e - reg.u(r).0).max(0.0) / hm).sqrt() } else { u * (2.0 * (e - reg.u(r).0).max(0.0) / hm).sqrt() };
            d.map(|x| x * k)
        };
        // The positional limit of a segment of (e, u): U(r) below it.
        let limit = |e: f64, u: f64| if mode == 2 { e - u * u * (cap - u0) } else { e };
        let mut j = 0usize;
        let (mut e_seg, u_first, d_first) = draw(j, &mut rng);
        let mut r = interior(limit(e_seg, u_first), &mut rng);
        let mut kappa = speed(e_seg, u_first, &r, d_first);
        if mode == 4 {
            // The whole energy above U(r) kinetic: the trap's orbit at E_seg.
            kappa = speed(e_seg, 1.0, &r, d_first);
        }
        let mut pending: Option<(f64, f64, Vec3, f64)> = None;
        let mut nodes = Vec::new();
        let mut t_seg = 0.0;
        let mut t_now = 0.0;
        let sub = 8usize;
        let mut k = 0usize;
        loop {
            let t = (h * k as f64).min(length);
            // Advance the polyline to t (the prefix static).
            while t_now < t - 1e-12 {
                let dt_full = (t - t_now).min(h / sub as f64);
                let move_dt = (t_now + dt_full - pre.max(t_now)).max(0.0);
                t_now += dt_full;
                if move_dt <= 0.0 {
                    continue;
                }
                // v5 (ZLC_RP_SHELL=4): the trap's own conservative motion (dr/dt = (ħ/m)κ, dκ/dt = −∇U, velocity
                // Verlet in the time's scale vscale), its energy E_seg the path's; every segment's end only the
                // direction redrawn (the energy kept): a path with the trap's mean force, no light force, no noise.
                if mode == 4 {
                    let dt = vscale * move_dt;
                    let g0 = reg.u(&r).1;
                    let kh: Vec3 = [0, 1, 2].map(|a| kappa[a] - 0.5 * dt * g0[a]);
                    r = [0, 1, 2].map(|a| r[a] + dt * hm * kh[a]);
                    let g1 = reg.u(&r).1;
                    kappa = [0, 1, 2].map(|a| kh[a] - 0.5 * dt * g1[a]);
                    t_seg += move_dt;
                    if t_seg >= seg {
                        t_seg = 0.0;
                        j += 1;
                        let d = rng.direction();
                        let kn = (kappa[0] * kappa[0] + kappa[1] * kappa[1] + kappa[2] * kappa[2]).sqrt();
                        kappa = d.map(|x| x * kn);
                        segs += 1;
                    }
                    continue;
                }
                let k2 = 0.5 * hm * (kappa[0] * kappa[0] + kappa[1] * kappa[1] + kappa[2] * kappa[2]);
                let step: Vec3 = [0, 1, 2].map(|a| r[a] + vscale * hm * kappa[a] * move_dt);
                let (us, g) = reg.u(&step);
                if us + k2 > e_seg {
                    if jump {
                        j += 1;
                        let (e, u, d) = draw(j, &mut rng);
                        e_seg = e;
                        r = interior(limit(e, u), &mut rng);
                        kappa = speed(e_seg, u, &r, d);
                        pending = None;
                        jumps += 1;
                    } else {
                        let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                        let dot = if gn > 0.0 { (kappa[0] * g[0] + kappa[1] * g[1] + kappa[2] * g[2]) / gn } else { 0.0 };
                        if dot > 0.0 {
                            kappa = [0, 1, 2].map(|a| kappa[a] - 2.0 * dot * g[a] / gn);
                            folds += 1;
                        } else {
                            // Moving inward already (a corner): go on, never stuck.
                            r = step;
                        }
                    }
                } else {
                    r = step;
                }
                t_seg += move_dt;
                if t_seg >= seg && pending.is_none() {
                    j += 1;
                    let (e, u, d) = draw(j, &mut rng);
                    pending = Some((e, u, d, 0.0));
                }
                // The next segment starts where its shell holds the point (continuity), at the latest 4 segment
                // lengths on (then in the shell through the point).
                if let Some((e, u, d, waited)) = pending {
                    let ur = reg.u(&r).0;
                    let waited = waited + move_dt;
                    if ur < limit(e, u) || waited >= 4.0 * seg {
                        let mut u = u;
                        if ur >= limit(e, u) {
                            forced += 1;
                            // In the region through the point: the speed it allows there.
                            if mode == 2 {
                                u = ((cap - ur) / (cap - u0)).max(0.0).sqrt().min(u);
                            }
                        }
                        // Forced in the shell modes: stay in the current shell (it holds the point), the new
                        // kinetic share of it -- never e = U(r), which left the atom at rest for good (LIMIT_Z §1.2).
                        e_seg = if mode == 2 || ur < e { e } else { e_seg.max(ur) };
                        kappa = speed(e_seg, u, &r, d);
                        pending = None;
                        t_seg = 0.0;
                        segs += 1;
                    } else {
                        pending = Some((e, u, d, waited));
                    }
                }
            }
            // The static prefix at rest (ZLC_RP_PREV=1: at the first segment's velocity): a static node at a
            // moving atom's Doppler shift held for τ_mem is no state an atom is in (it grew the reference's P to the
            // whole sector, LIMIT_Z §3).
            let at_rest = t < pre && std::env::var("ZLC_RP_PREV").is_err();
            nodes.push((t, r, if at_rest { [0.0; 3] } else { kappa.map(|x| vscale * x) }));
            if t >= length {
                break;
            }
            k += 1;
        }
        out.push(Path {
            walk: 1_000_000 + i as u64,
            group: i,
            lost: src.lost,
            late: false,
            weight: src.weight * drawn.len() as f64 / n as f64,
            start: 0.0,
            nodes,
            ground: ground.clone(),
            history: src.history.clone(),
            lost_at: src.lost_at,
        });
    }
    eprintln!("RANDPATH made {n} paths, {} nodes; mode {mode}, folds {folds}, jumps {jumps}, new segments {segs} (forced {forced})", out.iter().map(|p| p.nodes.len()).sum::<usize>());
    // ZLC_RP_ONLY=i,j: only these polylines (a failure's reproduction).
    if let Ok(only) = std::env::var("ZLC_RP_ONLY") {
        let keep: Vec<usize> = only.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        out = out.into_iter().enumerate().filter(|(i, _)| keep.contains(i)).map(|(_, p)| p).collect();
    }
    if let Ok(prefix) = std::env::var("ZLC_RPDUMP") {
        use std::io::Write;
        if let Ok(f) = std::fs::File::create(format!("{prefix}_nodes.tsv")) {
            let mut f = std::io::BufWriter::new(f);
            let _ = writeln!(f, "walk	t	rx	ry	rz	kx	ky	kz	U	K");
            for p in &out {
                for (t, r, k) in &p.nodes {
                    let _ = writeln!(f, "{}	{t:.4}	{:.5e}	{:.5e}	{:.5e}	{:.5e}	{:.5e}	{:.5e}	{:.5e}	{:.5e}", p.walk, r[0], r[1], r[2], k[0], k[1], k[2], reg.u(r).0, 0.5 * hm * (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]));
                }
            }
        }
    }
    paths.set.paths = out;
    paths.late = None;
    // LIMIT-Z: the slow generators' decay rates at a sample of nodes (the memory's distribution), reference and G.
    if let Ok(prefix) = std::env::var("ZLC_RPDUMP") {
        RATES_PREFIX.lock().unwrap().replace(prefix);
    }
    Ok(())
}

pub(crate) static RATES_PREFIX: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// The slow generator's decay rates at every `every`-th node of the first paths, for `model`, written once per model
/// name to `{prefix}_rates_{tag}.tsv`.
pub(crate) fn dump_rates(paths: &Paths, model: &Model, tag: &str) {
    let Some(prefix) = std::env::var("ZLC_RPDUMP").ok() else { return };
    use std::io::Write;
    let Ok(mut f) = std::fs::File::create(format!("{prefix}_rates_{tag}.tsv")) else { return };
    let hm = model.scene().hbar_over_mass();
    let depths = model.depths();
    let every = std::env::var("ZLC_RP_RATES_EVERY").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(40);
    let _ = writeln!(f, "path\tt\tE\trates(1/us, slowest first, trace mode out)");
    for (pi, p) in paths.set.paths.iter().enumerate().take(8) {
        for (t, r, kappa) in p.nodes.iter().step_by(every) {
            let rates = crate::paths::decay_rates(model, *t, *r, *kappa);
            let (loss, _) = model.scene().loss_energy(&depths, r, kappa, &[1.0 / GROUND as f64; GROUND]);
            let _ = hm;
            let _ = writeln!(f, "{pi}\t{t:.4}\t{:.5e}\t{}", loss.energy, rates.iter().map(|x| format!("{x:.4e}")).collect::<Vec<_>>().join("\t"));
        }
    }
}
