//! Photons and recoil (spec `14_step.md` §6; owner of "光子、反冲", `20_ownership.md` §1).
//!
//! - The channel values at the jump: three nodes take the Lagrange parabola L(u*) of their three values, one node the
//!   middle's L(0); each beat component on its exact phase at the jump (`Channel::components`). A class's common phase
//!   is not in the photon (it drops out of every ‖·‖²).
//! - The source drawn by its own Σ_a‖L_{c,a}(u*)ψ‖², normalized; a split model's channels are L′_c P_b, each one's
//!   columns in one part, so a source is (class, part) (`sources`).
//! - The channels' axes are the spherical components q (12 §5.5); u_a = Σ_q W_aq L_{c,q}ψ on the lab axes (`Atom::lab_map`).
//! - The direction n̂ drawn from the class's dipole pattern tr G − n̂ᵀ Re(G) n̂ (G_ab = ⟨u_a|u_b⟩ on the lab axes, the
//!   emission axes a), by exact rejection from the uniform sphere; the polarization e ⟂ n̂ of the two by ‖Σ_a e_a u_a‖²;
//!   the landing state f/‖f‖, f = Σ_a e_a u_a.
//! - The recoil −k_c·n̂, k_c `Class::wave_number`; the absorbed momentum the class's conditional mean
//!   Σ_a Im⟨u_a|∇u_a⟩/Σ_a‖u_a‖², as far as one absorbed photon's momentum goes (`Class::absorbed`); the rest of the
//!   absorption's mean and second moment the step carries (`noise.rs`).
//! - The photon's form is computed on the nodes once; no separate exact photon node.

use motion_core::{Stream, Vec3, Work, C64, COMPLEX, DIVISION, ELEMENTARY, MOVED};
use motion_model::{Class, Node, NodeLayout, Split};

/// One jump's photon (spec §6).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Photon {
    /// The class (an index into `Model::classes`) and, split, the part.
    pub class: usize,
    pub part: Option<usize>,
    /// The recoil and the absorbed momentum, as wave numbers (1/µm).
    pub recoil: Vec3,
    pub absorbed: Vec3,
    /// The landing state f/‖f‖ on P.
    pub state: Vec<C64>,
    /// k_c (rad/µm), for the run's mean k² (`Outcome::photon_k2`).
    pub wave_number: f64,
}

/// One channel at a time of the step: its class, its axis, the part its columns lie in (split models: a channel is
/// L′_c P_b, its columns in one part), L and ∇L (spec §6).
///
/// L and its gradients on the channel's entries (b, a), row-major (the layout's, `ChannelLayout`): the channels' own
/// sparsity (AUDIT2_FINAL E14; before, four dense n × n matrices a channel, cleared and applied whole).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ChannelAt<'a> {
    pub class: usize,
    pub axis: usize,
    pub part: Option<usize>,
    /// The states' number n.
    pub n: usize,
    /// The entries (b, a).
    pub at: &'a [(u16, u16)],
    /// Per entry its four values: L, ∂_xL, ∂_yL, ∂_zL (entry-major).
    pub v: Vec<C64>,
}

impl ChannelAt<'_> {
    /// u = Mx, M = L (`which` 0) or ∂_iL (`which` 1 + i). Work: a `COMPLEX` an entry.
    pub fn apply(&self, which: usize, x: &[C64]) -> (Vec<C64>, Work) {
        let mut u = vec![C64::ZERO; self.n];
        for (&(b, a), v) in self.at.iter().zip(self.v.chunks_exact(4)) {
            u[b as usize] = u[b as usize].mul_add(v[which], x[a as usize]);
        }
        (u, Work(COMPLEX * self.at.len() as f64))
    }
}

/// The channels' layout of a model, made once a run (`Context::of`): per (class, spherical axis q, part) its entries,
/// the union of its components' (b, a), row-major; per component its channel and its entries' places there. A split
/// model's component lies in one part (12 §6.1): its part is `Split::part_of` of an element's source a.
#[derive(Clone, Debug)]
pub(crate) struct ChannelLayout {
    n: usize,
    channels: Vec<(usize, usize, Option<usize>, Vec<(u16, u16)>)>,
    /// Per class and component: its channel and its entries' places in the channel's entries.
    places: Vec<Vec<(usize, Vec<u32>)>>,
}

impl ChannelLayout {
    /// The layout of the node layout `layout` on the split `split`. Work: none counted (set-up).
    pub fn of(layout: &NodeLayout, split: &Split) -> ChannelLayout {
        let n = layout.n;
        let mut channels: Vec<(usize, usize, Option<usize>, Vec<(u16, u16)>)> = Vec::new();
        let mut of: Vec<Vec<usize>> = Vec::new();
        for (class, cl) in layout.classes.iter().enumerate() {
            let mut row = Vec::with_capacity(cl.components.len());
            for c in &cl.components {
                let part = if split.split { c.entries.first().and_then(|&(_, a)| split.part_of(a as usize)).map(|p| p as usize) } else { None };
                let axis = c.axis as usize;
                let at = match channels.iter().position(|o| o.0 == class && o.1 == axis && o.2 == part) {
                    Some(i) => i,
                    None => {
                        channels.push((class, axis, part, Vec::new()));
                        channels.len() - 1
                    }
                };
                channels[at].3.extend_from_slice(&c.entries);
                row.push(at);
            }
            of.push(row);
        }
        let mut place = vec![u32::MAX; n * n];
        let mut places: Vec<Vec<(usize, Vec<u32>)>> = of.iter().map(|row| row.iter().map(|&o| (o, Vec::new())).collect()).collect();
        for (o, channel) in channels.iter_mut().enumerate() {
            channel.3.sort_unstable();
            channel.3.dedup();
            for (i, &(b, a)) in channel.3.iter().enumerate() {
                place[b as usize * n + a as usize] = i as u32;
            }
            for (class, cl) in layout.classes.iter().enumerate() {
                for (k, c) in cl.components.iter().enumerate() {
                    if of[class][k] == o {
                        places[class][k].1 = c.entries.iter().map(|&(b, a)| place[b as usize * n + a as usize]).collect();
                    }
                }
            }
            for &(b, a) in &channel.3 {
                place[b as usize * n + a as usize] = u32::MAX;
            }
        }
        ChannelLayout { n, channels, places }
    }
}

/// The channels at the step fraction of `lagrange` and `phases`: Σ_j ℓ_j Σ_k e^{−iΩ_k t}·L_{j,k} over the step's nodes
/// (one or three) and the beat components (`Node::component`, sparse: each element (b, a) of a component on its slot),
/// gathered per (class, spherical axis q, part) on the channel's entries of `layout` (`Sparse`; each entry summed in
/// the order the dense matrices were, so the channels and what they apply are the same bit for bit). Precondition: the
/// nodes of the layout's model; `phases[k]` slot k's phase at the time. Work: per node and element 4 `COMPLEX`, the
/// channels' entries moved.
pub(crate) fn channels_at<'a>(layout: &'a ChannelLayout, nodes: &[&Node], lagrange: &[f64], phases: &[C64]) -> (Vec<ChannelAt<'a>>, Work) {
    let _p = crate::prof::section(crate::prof::Id::Channels);
    let n = layout.n;
    let mut work = 0.0;
    let mut out: Vec<ChannelAt> = layout
        .channels
        .iter()
        .map(|(class, axis, part, at)| {
            work += 4.0 * MOVED * at.len() as f64;
            ChannelAt { class: *class, axis: *axis, part: *part, n, at, v: vec![C64::ZERO; 4 * at.len()] }
        })
        .collect();
    for (node, &l) in nodes.iter().zip(lagrange) {
        if l == 0.0 {
            continue;
        }
        for (class, row) in layout.places.iter().enumerate() {
            for (k, (o, places)) in row.iter().enumerate() {
                let (c, values, gradients) = node.component(class, k);
                let f = phases[c.slot as usize].scale(l);
                let o = &mut out[*o];
                for (e, &i) in places.iter().enumerate() {
                    let v = &mut o.v[4 * i as usize..4 * i as usize + 4];
                    v[0] = v[0].mul_add(f, values[e]);
                    for g in 0..3 {
                        v[1 + g] = v[1 + g].mul_add(f, gradients[e][g]);
                    }
                }
                work += 4.0 * COMPLEX * places.len() as f64;
            }
        }
    }
    (out, Work(work))
}

/// ⟨a|b⟩.
pub(crate) fn inner(a: &[C64], b: &[C64]) -> C64 {
    a.iter().zip(b).fold(C64::ZERO, |s, (x, y)| s.mul_add(x.conj(), *y))
}

/// The jump sources: every distinct (class, part) of the channels, in the channels' order.
pub(crate) fn sources(channels: &[ChannelAt]) -> Vec<(usize, Option<usize>)> {
    let mut out: Vec<(usize, Option<usize>)> = Vec::new();
    for c in channels {
        if !out.contains(&(c.class, c.part)) {
            out.push((c.class, c.part));
        }
    }
    out
}

/// The photon of a jump from the channels at the jump's time (spec §6). Owner: "光子、反冲". Precondition: `stream`
/// the jump's `Jump(j)` stream after its threshold; x the state at u*; some source with a positive weight.
/// Guarantee: the source (class, part) by its weight, the direction by its dipole pattern, the polarization by its
/// weight; Err where no source has a positive finite weight (the model's decay and its photons contradict). Work: per
/// channel its entries' `COMPLEX`, the draws' `ELEMENTARY`s.
pub(crate) fn emit(channels: &[ChannelAt], classes: &[Class], lab: &[[C64; 3]; 3], x: &[C64], stream: &mut Stream) -> Result<(Photon, Work), String> {
    let n = x.len();
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let mut work = 0.0;
    // Per source the amplitudes u_a per axis and their weight.
    let mut options: Vec<(usize, Option<usize>, [Vec<C64>; 3], f64)> = Vec::new();
    for (class, part) in sources(channels) {
        let mut u: [Vec<C64>; 3] = [vec![C64::ZERO; n], vec![C64::ZERO; n], vec![C64::ZERO; n]];
        for c in channels.iter().filter(|c| c.class == class && c.part == part) {
            let (v, w) = c.apply(0, x);
            for (e, f) in u[c.axis].iter_mut().zip(&v) {
                *e += *f;
            }
            work += w.0 + n as f64;
        }
        let weight: f64 = u.iter().map(|ua| ua.iter().map(|c| c.norm_sqr()).sum::<f64>()).sum::<f64>() / norm;
        options.push((class, part, u, weight));
    }
    let total: f64 = options.iter().map(|o| o.3).sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err("a jump with no photon to emit".into());
    }
    let mut pick = stream.uniform() * total;
    let mut chosen = options.len() - 1;
    for (i, o) in options.iter().enumerate() {
        if pick < o.3 {
            chosen = i;
            break;
        }
        pick -= o.3;
    }
    let (class, part, u, _) = options.swap_remove(chosen);
    // The amplitudes on the lab axes: u_a = Σ_q W_aq·u_q (`Atom::lab_map`, the one map; the channels' axes are the
    // spherical components q = −1, 0, +1, 12 §5.5).
    let ul: [Vec<C64>; 3] = std::array::from_fn(|a| (0..n).map(|s| (0..3).fold(C64::ZERO, |acc, q| acc.mul_add(lab[a][q], u[q][s]))).collect());
    work += 9.0 * COMPLEX * n as f64;
    // The pattern: G_ab = ⟨u_a|u_b⟩ on the lab axes.
    let mut g = [[C64::ZERO; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            g[a][b] = inner(&ul[a], &ul[b]);
        }
    }
    work += 9.0 * COMPLEX * n as f64;
    let trace = g[0][0].re + g[1][1].re + g[2][2].re;
    let direction = loop {
        let (c, phi) = (2.0 * stream.uniform() - 1.0, std::f64::consts::TAU * stream.uniform());
        let s = (1.0 - c * c).max(0.0).sqrt();
        let d = [s * phi.cos(), s * phi.sin(), c];
        let mut along = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                along += d[a] * g[a][b].re * d[b];
            }
        }
        work += 3.0 * ELEMENTARY + 30.0;
        if stream.uniform() * trace <= trace - along {
            break d;
        }
    };
    // Two polarizations orthonormal to n̂.
    let helper = if direction[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let cross = |a: &Vec3, b: &Vec3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mut e1 = cross(&direction, &helper);
    let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    e1 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    let e2 = cross(&direction, &e1);
    let field = |e: &Vec3| -> Vec<C64> { (0..n).map(|s| ul[0][s].scale(e[0]) + ul[1][s].scale(e[1]) + ul[2][s].scale(e[2])).collect() };
    let (f1, f2) = (field(&e1), field(&e2));
    let (w1, w2) = (f1.iter().map(|c| c.norm_sqr()).sum::<f64>(), f2.iter().map(|c| c.norm_sqr()).sum::<f64>());
    let f = if stream.uniform() * (w1 + w2) < w1 { (f1, w1) } else { (f2, w2) };
    work += 12.0 * n as f64 + 2.0 * ELEMENTARY + 3.0 * DIVISION;
    let scale = 1.0 / f.1.sqrt();
    let state: Vec<C64> = f.0.iter().map(|c| c.scale(scale)).collect();
    // The absorbed momentum: the class's conditional mean, bounded by one photon's.
    let mut absorbed = [0.0; 3];
    let rate: f64 = u.iter().map(|ua| ua.iter().map(|c| c.norm_sqr()).sum::<f64>()).sum();
    for c in channels.iter().filter(|c| c.class == class && c.part == part) {
        for i in 0..3 {
            let (du, w) = c.apply(1 + i, x);
            absorbed[i] += inner(&u[c.axis], &du).im;
            work += w.0 + COMPLEX * n as f64;
        }
    }
    let bound = classes[class].absorbed;
    absorbed = absorbed.map(|a| a / rate);
    let size = (absorbed[0] * absorbed[0] + absorbed[1] * absorbed[1] + absorbed[2] * absorbed[2]).sqrt();
    if size > bound {
        absorbed = absorbed.map(|a| a * bound / size);
    }
    let k = classes[class].wave_number;
    let recoil = direction.map(|d| -k * d);
    Ok((Photon { class, part, recoil, absorbed, state, wave_number: k }, Work(work)))
}

#[cfg(test)]
mod tests;

/// LIMIT STUDY F: the diffusion's one pass without `channels_at`: per channel its elements gathered from the node's
/// components (only the slots marked in `used`) into a kept buffer, u = Lx and the gradients in the same loop, r, m and
/// the second moment C_ij = Σ Re⟨∂_iu|∂_ju⟩/‖x‖²; the rest as `noise::diffusion` (G models). No allocation after the
/// first call.
/// LIMIT F round 24: the gathered diffusion's flat gather on (`diffusion_gathered`).
pub(crate) static GATHER_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 24: the gather and the channels' u = L·x in one pass (no gathered buffer).
pub(crate) static FUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 25: the fused u pass with x_a·phase made once per (slot, state), u only n long, the list borrowed
/// once, and the second moments summed unnormalized (one 1/‖x‖² at the end, not a division per term); UCHECK: the
/// old pass beside it, the largest difference kept.
pub(crate) static UFAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static UCHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    pub(crate) static UDIFF: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}
thread_local! {
    static FLIST: std::cell::RefCell<(usize, Vec<(u32, u16, u8, u8)>, Vec<u32>)> = const { std::cell::RefCell::new((0, Vec::new(), Vec::new())) };
}
pub(crate) static GATHER_CHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    pub(crate) static GATHER_DIFF: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

/// LIMIT F round 24: buf[b..b+4] += f_slot·(value, ∂₀, ∂₁, ∂₂) of jump element j, per list entry with its slot used.
/// Safety: every j < jv.len() = jg.len(), every b + 4 ≤ buf.len().
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn gather_flat(list: &[(u32, u32, u32)], jv: &[C64], jg: &[[C64; 3]], phases: &[C64], used: &[bool], buf: &mut [C64]) {
    use std::arch::x86_64::*;
    let bp = buf.as_mut_ptr() as *mut f64;
    for &(j, b, sl) in list {
        let sl = sl as usize;
        if sl < used.len() && !*used.get_unchecked(sl) {
            continue;
        }
        let f = *phases.get_unchecked(sl);
        let (fr, fi) = (_mm256_set1_pd(f.re), _mm256_set1_pd(f.im));
        let v = _mm_loadu_pd(jv.as_ptr().add(j as usize) as *const f64);
        let gp = jg.as_ptr().add(j as usize) as *const f64;
        let x0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(v), _mm_loadu_pd(gp), 1);
        let x1 = _mm256_loadu_pd(gp.add(2));
        let o = bp.add(2 * b as usize);
        for (h, x) in [(0usize, x0), (4, x1)] {
            let sw = _mm256_permute_pd(x, 0b0101);
            let p = _mm256_fmaddsub_pd(fr, x, _mm256_mul_pd(fi, sw));
            _mm256_storeu_pd(o.add(h), _mm256_add_pd(_mm256_loadu_pd(o.add(h)), p));
        }
    }
}

pub(crate) fn diffusion_gathered(layout: &ChannelLayout, node: &Node, phases: &[C64], used: &[bool], classes: &[Class], x: &[C64]) -> (motion_core::Mat3, Vec3, f64) {
    thread_local! {
        static BUF: std::cell::RefCell<Vec<C64>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let n = layout.n;
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let t_0 = std::time::Instant::now();
    let out = BUF.with(|b| {
        let mut buf = b.borrow_mut();
        let total: usize = layout.channels.iter().map(|c| 4 * c.3.len()).sum();
        buf.clear();
        buf.resize(if FUSED.load(std::sync::atomic::Ordering::Relaxed) { 0 } else { total }, C64::ZERO);
        let mut start = [0usize; 64];
        let mut acc = 0;
        for (o, c) in layout.channels.iter().enumerate() {
            start[o] = acc;
            acc += 4 * c.3.len();
        }
        let fused = FUSED.load(std::sync::atomic::Ordering::Relaxed);
        if fused {
            FLIST.with(|l| {
                let mut l = l.borrow_mut();
                let key = layout as *const ChannelLayout as usize ^ (node.jumps().0.len() << 48);
                if l.0 != key {
                    DIFF2.with(|c| { let mut v = c.get(); v[0] += 1; c.set(v); });
                    let mut v: Vec<(u32, u32, u16, u8, u8)> = Vec::new();
                    for (class, row) in layout.places.iter().enumerate() {
                        for (k, (o, places)) in row.iter().enumerate() {
                            let (c, _, _) = node.component(class, k);
                            for (e, &i) in places.iter().enumerate() {
                                let (b, a) = layout.channels[*o].3[i as usize];
                                v.push((*o as u32, c.start + e as u32, c.slot as u16, b as u8, a as u8));
                            }
                        }
                    }
                    if UFAST.load(std::sync::atomic::Ordering::Relaxed) {
                        // within a channel by column a, then row b: consecutive entries add to different u[b] (the
                        // complex multiply-add chains on one u[b] no longer back to back)
                        if UROW.load(std::sync::atomic::Ordering::Relaxed) {
                            // round 27: within a channel by row b (stable: each u[b] sums its entries in the old order)
                            v.sort_by_key(|e| (e.0, e.3));
                        } else {
                            v.sort_by_key(|e| e.0);
                        }
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| eprintln!("LIMF   diffusion layout: {} channels, {} entries, n {}", layout.channels.len(), v.len(), n));
                    } else {
                        v.sort_by_key(|e| e.0);
                    }
                    let mut rng = vec![0u32; layout.channels.len() + 1];
                    for e in &v {
                        rng[e.0 as usize + 1] += 1;
                    }
                    for o in 0..layout.channels.len() {
                        rng[o + 1] += rng[o];
                    }
                    assert!(v.iter().all(|e| (e.1 as usize) < node.jumps().0.len() && (e.3 as usize) < 16 && (e.4 as usize) < x.len() && (e.2 as usize) < phases.len()));
                    *l = (key, v.iter().map(|e| (e.1, e.2, e.3, e.4)).collect(), rng);
                }
            });
        }
        let ufast = fused && UFAST.load(std::sync::atomic::Ordering::Relaxed) && n <= 8 && phases.len() <= 64;
        let mut fast_out: Option<(motion_core::Mat3, Vec3, f64)> = None;
        if ufast && UFAST2.load(std::sync::atomic::Ordering::Relaxed) {
            // SAFETY: the list checked at its build, n ≤ 8, phases ≤ 64 (ufast); AVX2 and FMA in the build
            let ta = std::time::Instant::now();
            let r = unsafe { match UBANKS.load(std::sync::atomic::Ordering::Relaxed) { 1 => diff_avx::<1, 0>(layout, node, phases, used, classes, x, norm, n), 2 => diff_avx::<2, 0>(layout, node, phases, used, classes, x, norm, n), _ => diff_avx::<4, 0>(layout, node, phases, used, classes, x, norm, n) } };
            DIFF2.with(|c| { let mut v = c.get(); v[1] += ta.elapsed().as_nanos() as u64; v[2] += 1; v[3] += (ta - t_0).as_nanos() as u64; c.set(v); });
            if UDIAG.load(std::sync::atomic::Ordering::Relaxed) {
                // the same pass again at once (warm) and a pass with nothing but the timer
                let t2 = std::time::Instant::now();
                let r2 = unsafe { diff_avx::<1, 0>(layout, node, phases, used, classes, x, norm, n) };
                let d2 = t2.elapsed().as_nanos() as u64;
                let t3 = std::time::Instant::now();
                let d3 = t3.elapsed().as_nanos() as u64;
                let t4 = std::time::Instant::now();
                std::hint::black_box(unsafe { diff_avx::<1, 1>(layout, node, phases, used, classes, x, norm, n) });
                let d4 = t4.elapsed().as_nanos() as u64;
                let t5 = std::time::Instant::now();
                std::hint::black_box(unsafe { diff_avx::<1, 2>(layout, node, phases, used, classes, x, norm, n) });
                let d5 = t5.elapsed().as_nanos() as u64;
                DIFF4.with(|c| { let mut v = c.get(); v[0] += d4; v[1] += d5; c.set(v); });
                std::hint::black_box(r2);
                DIFF3.with(|c| { let mut v = c.get(); v[0] += d2; v[1] += d3; v[2] += 1; c.set(v); });
            }
            if !UCHECK.load(std::sync::atomic::Ordering::Relaxed) {
                let t_g = std::time::Instant::now();
                DIFF_NS.with(|c| {
                    let mut v = c.get();
                    v[1] += (t_g - t_0).as_nanos() as u64;
                    v[2] += 1;
                    c.set(v);
                });
                return r;
            }
            fast_out = Some(r);
        } else if ufast {
            let inv = 1.0 / norm;
            let mut tx = [C64::ZERO; 512];
            for sl in 0..phases.len() {
                if sl < used.len() && !used[sl] {
                    continue;
                }
                for a in 0..n {
                    tx[sl * 8 + a] = phases[sl] * x[a];
                }
            }
            let (jv, jg) = node.jumps();
            let mut c2 = [[0.0f64; 3]; 3];
            let mut c2l = [[0.0f64; 4]; 6];
            let mut srcs: [(usize, Option<usize>, f64, [f64; 3]); 16] = [(usize::MAX, None, 0.0, [0.0; 3]); 16];
            let mut ns = 0usize;
            FLIST.with(|l| {
                let l = l.borrow();
                for (o, ch) in layout.channels.iter().enumerate() {
                    let mut u = [[C64::ZERO; 8]; 4];
                    let list = &l.1[l.2[o] as usize..l.2[o + 1] as usize];
                    let urow = UROW.load(std::sync::atomic::Ordering::Relaxed);
                    if urow {
                        // round 27: one row b at a time, its four sums in registers, stored once (no store-to-load
                        // chain through u[b] between consecutive entries of one row)
                        let mut q = 0;
                        while q < list.len() {
                            let b = list[q].2 as usize;
                            let (mut a0, mut a1, mut a2, mut a3) = (C64::ZERO, C64::ZERO, C64::ZERO, C64::ZERO);
                            while q < list.len() && list[q].2 as usize == b {
                                let (j, sl, _, a) = list[q];
                                q += 1;
                                let sl = sl as usize;
                                if sl < used.len() && !used[sl] {
                                    continue;
                                }
                                // SAFETY: as below
                                unsafe {
                                    let t = *tx.get_unchecked(sl * 8 + a as usize);
                                    let j = j as usize;
                                    a0 = a0.mul_add(t, *jv.get_unchecked(j));
                                    let g = jg.get_unchecked(j);
                                    a1 = a1.mul_add(t, g[0]);
                                    a2 = a2.mul_add(t, g[1]);
                                    a3 = a3.mul_add(t, g[2]);
                                }
                            }
                            u[0][b] = a0;
                            u[1][b] = a1;
                            u[2][b] = a2;
                            u[3][b] = a3;
                        }
                    }
                    for &(j, sl, b, a) in list.iter().filter(|_| !urow) {
                        let sl = sl as usize;
                        if sl < used.len() && !used[sl] {
                            continue;
                        }
                        // SAFETY: the list's indices checked when it was built for this layout (b, a < 16; n ≤ 8 here
                        // and b, a are states of the model)
                        unsafe {
                            let t = *tx.get_unchecked(sl * 8 + a as usize);
                            let (j, b) = (j as usize, b as usize);
                            let ub = u.get_unchecked_mut(0).get_unchecked_mut(b);
                            *ub = ub.mul_add(t, *jv.get_unchecked(j));
                            let g = jg.get_unchecked(j);
                            for w in 0..3 {
                                let uw = u.get_unchecked_mut(1 + w).get_unchecked_mut(b);
                                *uw = uw.mul_add(t, g[w]);
                            }
                        }
                    }
                    // the moments over p in four lanes (u laid out real/imaginary apart, p padded to 8): r, m_i per
                    // channel reduced at once, the six second moments kept in lanes over all channels
                    let (mut ur, mut ui) = ([[0.0f64; 8]; 4], [[0.0f64; 8]; 4]);
                    for w in 0..4 {
                        for p in 0..n {
                            ur[w][p] = u[w][p].re;
                            ui[w][p] = u[w][p].im;
                        }
                    }
                    let mut rl = [0.0f64; 4];
                    let mut ml = [[0.0f64; 4]; 3];
                    for h in 0..2 {
                        for l in 0..4 {
                            let p = 4 * h + l;
                            rl[l] += ur[0][p] * ur[0][p] + ui[0][p] * ui[0][p];
                            for i in 0..3 {
                                ml[i][l] += ur[0][p] * ui[1 + i][p] - ui[0][p] * ur[1 + i][p];
                            }
                            let mut q = 0;
                            for i in 0..3 {
                                for jj in i..3 {
                                    c2l[q][l] += ur[1 + i][p] * ur[1 + jj][p] + ui[1 + i][p] * ui[1 + jj][p];
                                    q += 1;
                                }
                            }
                        }
                    }
                    let r: f64 = rl.iter().sum();
                    let m: [f64; 3] = std::array::from_fn(|i| ml[i].iter().sum());
                    let key = (ch.0, ch.2);
                    let k = (0..ns).position(|q| (srcs[q].0, srcs[q].1) == key).unwrap_or_else(|| {
                        srcs[ns] = (key.0, key.1, 0.0, [0.0; 3]);
                        ns += 1;
                        ns - 1
                    });
                    srcs[k].2 += r;
                    for i in 0..3 {
                        srcs[k].3[i] += m[i];
                    }
                }
            });
            {
                let mut q = 0;
                for i in 0..3 {
                    for jj in i..3 {
                        c2[i][jj] = c2l[q].iter().sum();
                        q += 1;
                    }
                }
            }
            for i in 0..3 {
                for jj in i..3 {
                    c2[i][jj] *= inv;
                }
                for jj in 0..i {
                    c2[i][jj] = c2[jj][i];
                }
            }
            let mut drift = [0.0; 3];
            let mut scale = (0..3).map(|a| c2[a][a].abs()).fold(0.0_f64, f64::max);
            for &(class, _, r, m) in &srcs[..ns] {
                if r == 0.0 {
                    continue;
                }
                let (r, m) = (r * inv, m.map(|v| v * inv));
                let mut k = m.map(|v| v / r);
                let size = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
                let cap = classes[class].absorbed;
                if size > cap {
                    k = k.map(|v| v * cap / size);
                }
                for i in 0..3 {
                    drift[i] += m[i] - r * k[i];
                    for jj in 0..3 {
                        c2[i][jj] -= r * k[i] * k[jj];
                        scale = scale.max(r * k[i] * k[i]);
                    }
                }
            }
            if !UCHECK.load(std::sync::atomic::Ordering::Relaxed) {
                let t_g = std::time::Instant::now();
                DIFF_NS.with(|c| {
                    let mut v = c.get();
                    v[1] += (t_g - t_0).as_nanos() as u64;
                    v[2] += 1;
                    c.set(v);
                });
                return (c2, drift, scale);
            }
            fast_out = Some((c2, drift, scale));
        }
        if fused {
        } else if GATHER_FAST.load(std::sync::atomic::Ordering::Relaxed) {
            // one flat list a layout: (jump element, buffer place, slot), in the loop's own order below; per entry the
            // value and three gradients by one phase -- two AVX complex products a half, no per-component lookups
            thread_local! {
                static LIST: std::cell::RefCell<(usize, Vec<(u32, u32, u32)>)> = const { std::cell::RefCell::new((0, Vec::new())) };
            }
            LIST.with(|l| {
                let mut l = l.borrow_mut();
                let key = layout as *const ChannelLayout as usize ^ (node.jumps().0.len() << 48);
                if l.0 != key {
                    let mut v = Vec::new();
                    for (class, row) in layout.places.iter().enumerate() {
                        for (k, (o, places)) in row.iter().enumerate() {
                            let (c, _, _) = node.component(class, k);
                            for (e, &i) in places.iter().enumerate() {
                                v.push((c.start + e as u32, (start[*o] + 4 * i as usize) as u32, c.slot));
                            }
                        }
                    }
                    assert!(v.iter().all(|&(j, b, _)| (j as usize) < node.jumps().0.len() && (b as usize) + 4 <= buf.len()));
                    *l = (key, v);
                }
                let (jv, jg) = node.jumps();
                // SAFETY: indices checked above; AVX2 and FMA in the build.
                unsafe { gather_flat(&l.1, jv, jg, phases, used, &mut buf) };
            });
        }
        if !fused && (GATHER_CHECK.load(std::sync::atomic::Ordering::Relaxed) || !GATHER_FAST.load(std::sync::atomic::Ordering::Relaxed)) {
        let fast_buf: Vec<C64> = if GATHER_FAST.load(std::sync::atomic::Ordering::Relaxed) { let v = buf.clone(); buf.iter_mut().for_each(|z| *z = C64::ZERO); v } else { Vec::new() };
        for (class, row) in layout.places.iter().enumerate() {
            for (k, (o, places)) in row.iter().enumerate() {
                let (c, values, gradients) = node.component(class, k);
                let sl = c.slot as usize;
                if sl < used.len() && !used[sl] {
                    continue;
                }
                let f = phases[sl];
                let s0 = start[*o];
                for (e, &i) in places.iter().enumerate() {
                    let at = s0 + 4 * i as usize;
                    buf[at] = buf[at].mul_add(f, values[e]);
                    for g in 0..3 {
                        buf[at + 1 + g] = buf[at + 1 + g].mul_add(f, gradients[e][g]);
                    }
                }
            }
        }
        if !fast_buf.is_empty() {
            let m = buf.iter().map(|z| z.abs()).fold(1e-300, f64::max);
            let d = buf.iter().zip(&fast_buf).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max) / m;
            GATHER_DIFF.with(|c| c.set(c.get().max(d)));
            buf.copy_from_slice(&fast_buf);
        }
        }
        let t_g = std::time::Instant::now();
        let mut c2 = [[0.0f64; 3]; 3];
        let mut drift = [0.0; 3];
        let mut srcs: [(usize, Option<usize>, f64, [f64; 3]); 16] = [(usize::MAX, None, 0.0, [0.0; 3]); 16];
        let mut ns = 0usize;
        for (o, ch) in layout.channels.iter().enumerate() {
            let mut u = [[C64::ZERO; 16]; 4];
            let s0 = start[o];
            if fused {
                // u_w[b] += f_slot·x_a·L_w(e) straight from the node's jump elements (no gathered buffer)
                let (jv, jg) = node.jumps();
                FLIST.with(|l| {
                    let l = l.borrow();
                    for &(j, sl, b, a) in &l.1[l.2[o] as usize..l.2[o + 1] as usize] {
                        let sl = sl as usize;
                        if sl < used.len() && !used[sl] {
                            continue;
                        }
                        // SAFETY: the list's indices checked when it was built for this layout
                        unsafe {
                            let t = *phases.get_unchecked(sl) * *x.get_unchecked(a as usize);
                            let (j, b) = (j as usize, b as usize);
                            u[0][b] = u[0][b].mul_add(t, *jv.get_unchecked(j));
                            let g = jg.get_unchecked(j);
                            for w in 0..3 {
                                u[1 + w][b] = u[1 + w][b].mul_add(t, g[w]);
                            }
                        }
                    }
                });
            }
            for (i, &(b, a)) in ch.3.iter().enumerate().filter(|_| !fused) {
                let xa = x[a as usize];
                for w in 0..4 {
                    u[w][b as usize] = u[w][b as usize].mul_add(buf[s0 + 4 * i + w], xa);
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
            let key = (ch.0, ch.2);
            let k = (0..ns).position(|q| (srcs[q].0, srcs[q].1) == key).unwrap_or_else(|| {
                srcs[ns] = (key.0, key.1, 0.0, [0.0; 3]);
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
        DIFF_NS.with(|c| {
            let mut v = c.get();
            v[0] += (t_g - t_0).as_nanos() as u64;
            v[1] += t_g.elapsed().as_nanos() as u64;
            v[2] += 1;
            v[3] += buf.len() as u64;
            c.set(v);
        });
        if let Some(f) = fast_out {
            let cm = c2.iter().flatten().map(|v| v.abs()).fold(1e-300, f64::max);
            let ec = (0..9).map(|q| (f.0[q / 3][q % 3] - c2[q / 3][q % 3]).abs()).fold(0.0, f64::max) / cm;
            let ed = (0..3).map(|i| (f.1[i] - drift[i]).abs()).fold(0.0, f64::max) / cm;
            UDIFF.with(|c| c.set(c.get().max(ec).max(ed)));
        }
        (c2, drift, scale)
    });
    out
}
thread_local! {
    /// LIMIT F: the gathered diffusion's ns in the gather and in the rest, its calls, the gathered values (4 a place).
    pub(crate) static DIFF_NS: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
}

/// LIMIT F round 26: the fused diffusion pass in AVX2 by hand (`UFAST2`). Per list entry the value and the three
/// gradients of the jump element as one real and one imaginary vector (lanes w = 0, 2, 1, 3 by the unpack), four
/// complex multiply-adds of t = phase·x_a in four FMAs onto u[b] (real and imaginary apart); per channel the moments
/// over p from the same vectors: |u|² (r and the three diagonal second moments), the three cross products by lane
/// permutations, the three m by the broadcast u_0. The rest (sources, drift, scale) as `UFAST`.
/// Safety: the list's indices were checked when it was built for this layout; n ≤ 8; phases.len() ≤ 64.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn diff_avx<const NB: usize, const MODE: u8>(layout: &ChannelLayout, node: &Node, phases: &[C64], used: &[bool], classes: &[Class], x: &[C64], norm: f64, n: usize) -> (motion_core::Mat3, Vec3, f64) {
    use std::arch::x86_64::*;
    let inv = 1.0 / norm;
    let mut txr = [0.0f64; 512];
    let mut txi = [0.0f64; 512];
    for sl in 0..phases.len() {
        if sl < used.len() && !used[sl] {
            continue;
        }
        for a in 0..n {
            let t = phases[sl] * x[a];
            txr[sl * 8 + a] = t.re;
            txi[sl * 8 + a] = t.im;
        }
    }
    let (jv, jg) = node.jumps();
    let jvp = jv.as_ptr() as *const f64;
    let jgp = jg.as_ptr() as *const f64;
    let z = _mm256_setzero_pd();
    let (mut g1, mut g2, mut g3, mut g4) = (z, z, z, z);
    let mut srcs: [(usize, Option<usize>, f64, [f64; 3]); 16] = [(usize::MAX, None, 0.0, [0.0; 3]); 16];
    let mut ns = 0usize;
    FLIST.with(|l| {
        let l = l.borrow();
        for (o, ch) in layout.channels.iter().enumerate() {
            // four accumulator banks by entry (consecutive entries often add to the same u[b]: one bank would make
            // every entry wait for the last one's two FMAs and store)
            let mut ur = [[z; 8]; NB];
            let mut ui = [[z; 8]; NB];
            let mut bank = 0usize;
            for &(j, sl, b, a) in l.1.get_unchecked(*l.2.get_unchecked(o) as usize..*l.2.get_unchecked(o + 1) as usize).iter().filter(|_| MODE != 2) {
                let sl = sl as usize;
                if sl < used.len() && !*used.get_unchecked(sl) {
                    continue;
                }
                let k = sl * 8 + a as usize;
                let (tr, ti) = (_mm256_set1_pd(*txr.get_unchecked(k)), _mm256_set1_pd(*txi.get_unchecked(k)));
                let j = j as usize;
                let av = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(jvp.add(2 * j))), _mm_loadu_pd(jgp.add(6 * j)), 1);
                let bv = _mm256_loadu_pd(jgp.add(6 * j + 2));
                let re = _mm256_unpacklo_pd(av, bv);
                let im = _mm256_unpackhi_pd(av, bv);
                let pr = _mm256_fmsub_pd(tr, re, _mm256_mul_pd(ti, im));
                let pi = _mm256_fmadd_pd(tr, im, _mm256_mul_pd(ti, re));
                let b = b as usize;
                let (rb, ib) = (ur.get_unchecked_mut(bank).get_unchecked_mut(b), ui.get_unchecked_mut(bank).get_unchecked_mut(b));
                *rb = _mm256_add_pd(*rb, pr);
                *ib = _mm256_add_pd(*ib, pi);
                bank = if bank + 1 == NB { 0 } else { bank + 1 };
            }
            let (mut a1, mut a2, mut a3, mut a4, mut mm) = ([z; 2], [z; 2], [z; 2], [z; 2], [z; 2]);
            for p in 0..(if MODE == 1 { 0 } else { n }) {
                let (mut vr, mut vi) = (ur[0][p], ui[0][p]);
                for q in 1..NB {
                    vr = _mm256_add_pd(vr, ur[q][p]);
                    vi = _mm256_add_pd(vi, ui[q][p]);
                }
                let h = p & 1;
                a1[h] = _mm256_fmadd_pd(vr, vr, _mm256_fmadd_pd(vi, vi, a1[h]));
                a2[h] = _mm256_fmadd_pd(vr, _mm256_permute_pd(vr, 0b0101), _mm256_fmadd_pd(vi, _mm256_permute_pd(vi, 0b0101), a2[h]));
                a3[h] = _mm256_fmadd_pd(vr, _mm256_permute2f128_pd(vr, vr, 1), _mm256_fmadd_pd(vi, _mm256_permute2f128_pd(vi, vi, 1), a3[h]));
                a4[h] = _mm256_fmadd_pd(vr, _mm256_permute4x64_pd(vr, 0x1B), _mm256_fmadd_pd(vi, _mm256_permute4x64_pd(vi, 0x1B), a4[h]));
                let (u0r, u0i) = (_mm256_permute4x64_pd(vr, 0), _mm256_permute4x64_pd(vi, 0));
                mm[h] = _mm256_fmadd_pd(u0r, vi, _mm256_fnmadd_pd(u0i, vr, mm[h]));
            }
            let (a1, a2, a3, a4, mm) = (_mm256_add_pd(a1[0], a1[1]), _mm256_add_pd(a2[0], a2[1]), _mm256_add_pd(a3[0], a3[1]), _mm256_add_pd(a4[0], a4[1]), _mm256_add_pd(mm[0], mm[1]));
            g1 = _mm256_add_pd(g1, a1);
            g2 = _mm256_add_pd(g2, a2);
            g3 = _mm256_add_pd(g3, a3);
            g4 = _mm256_add_pd(g4, a4);
            let (mut l1, mut lm) = ([0.0f64; 4], [0.0f64; 4]);
            _mm256_storeu_pd(l1.as_mut_ptr(), a1);
            _mm256_storeu_pd(lm.as_mut_ptr(), mm);
            let r = l1[0];
            let m = [lm[2], lm[1], lm[3]];
            let key = (ch.0, ch.2);
            let k = (0..ns).position(|q| (srcs[q].0, srcs[q].1) == key).unwrap_or_else(|| {
                srcs[ns] = (key.0, key.1, 0.0, [0.0; 3]);
                ns += 1;
                ns - 1
            });
            srcs[k].2 += r;
            for i in 0..3 {
                srcs[k].3[i] += m[i];
            }
        }
    });
    let (mut s1, mut s2, mut s3, mut s4) = ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
    _mm256_storeu_pd(s1.as_mut_ptr(), g1);
    _mm256_storeu_pd(s2.as_mut_ptr(), g2);
    _mm256_storeu_pd(s3.as_mut_ptr(), g3);
    _mm256_storeu_pd(s4.as_mut_ptr(), g4);
    let mut c2 = [[0.0f64; 3]; 3];
    c2[0][0] = s1[2] * inv;
    c2[1][1] = s1[1] * inv;
    c2[2][2] = s1[3] * inv;
    c2[0][1] = s4[1] * inv;
    c2[0][2] = s2[2] * inv;
    c2[1][2] = s3[1] * inv;
    for i in 0..3 {
        for jj in 0..i {
            c2[i][jj] = c2[jj][i];
        }
    }
    let mut drift = [0.0; 3];
    let mut scale = (0..3).map(|a| c2[a][a].abs()).fold(0.0_f64, f64::max);
    for &(class, _, r, m) in &srcs[..ns] {
        if r == 0.0 {
            continue;
        }
        let (r, m) = (r * inv, m.map(|v| v * inv));
        let mut k = m.map(|v| v / r);
        let size = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
        let cap = classes[class].absorbed;
        if size > cap {
            k = k.map(|v| v * cap / size);
        }
        for i in 0..3 {
            drift[i] += m[i] - r * k[i];
            for jj in 0..3 {
                c2[i][jj] -= r * k[i] * k[jj];
                scale = scale.max(r * k[i] * k[i]);
            }
        }
    }
    (c2, drift, scale)
}
pub(crate) static UFAST2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// LIMIT F round 26: [fused list rebuilds, ns inside diff_avx, its calls, ns before it in the call]
    pub(crate) static DIFF2: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
}
pub(crate) static UBANKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(4);
pub(crate) static UDIAG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// LIMIT F round 26: [ns of a second diff_avx at once, ns of an empty timed span, calls]
    pub(crate) static DIFF3: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
}
thread_local! {
    /// LIMIT F round 26: [ns of a pass with the entries only, with the moments only]
    pub(crate) static DIFF4: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// LIMIT F round 27: the photon of a jump without `channels_at` (`EFAST`): u = Lx per channel straight from the node's
/// jump elements by the diffusion's flat list (one complex multiply-add an entry, no channel matrices, no allocation),
/// the gradients ∂_iL x only for the chosen source's channels; the draws and the rest as `emit`. None where the list
/// is not made for this layout yet (the caller then takes `emit`).
pub(crate) fn emit_fused(layout: &ChannelLayout, node: &Node, phases: &[C64], classes: &[Class], lab: &[[C64; 3]; 3], x: &[C64], stream: &mut Stream) -> Option<Result<(Photon, Work), String>> {
    let n = layout.n;
    let nch = layout.channels.len();
    if n > 8 || phases.len() > 64 || nch > 64 {
        return None;
    }
    FLIST.with(|l| {
        let l = l.borrow();
        let key = layout as *const ChannelLayout as usize ^ (node.jumps().0.len() << 48);
        if l.0 != key || l.2.len() != nch + 1 {
            return None;
        }
        let (jv, jg) = node.jumps();
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        // round 27b: sized to the case (n ≤ 8, slots ≤ 16, channels ≤ 24, sources ≤ 8): no large zeroing a call
        // round 27c: up to 64 slots and 64 channels; only the used part written (no zeroing of the rest)
        let mut tx = [C64::ZERO; 64 * 8];
        for (sl, ph) in phases.iter().enumerate() {
            for a in 0..n {
                tx[sl * 8 + a] = *ph * x[a];
            }
        }
        let mut u = [[C64::ZERO; 8]; 64];
        for o in 0..nch {
            let uo = &mut u[o];
            for &(j, sl, b, a) in &l.1[l.2[o] as usize..l.2[o + 1] as usize] {
                // SAFETY: the list's indices checked at its build (j within the jump elements, b, a < 16, slot < 64)
                unsafe {
                    let ub = uo.get_unchecked_mut(b as usize);
                    *ub = ub.mul_add(*tx.get_unchecked(sl as usize * 8 + a as usize), *jv.get_unchecked(j as usize));
                }
            }
        }
        // the sources (class, part) in the channels' order, per source u per spherical axis and its weight
        let mut srcs: [(usize, Option<usize>, f64); 64] = [(usize::MAX, None, 0.0); 64];
        let mut ns = 0usize;
        let mut su = [[[C64::ZERO; 8]; 3]; 16];
        for (o, ch) in layout.channels.iter().enumerate() {
            let k = (0..ns).position(|q| (srcs[q].0, srcs[q].1) == (ch.0, ch.2)).unwrap_or_else(|| {
                srcs[ns] = (ch.0, ch.2, 0.0);
                ns += 1;
                ns - 1
            });
            if k >= 16 {
                return None;
            }
            for b in 0..n {
                su[k][ch.1][b] += u[o][b];
            }
        }
        for k in 0..ns {
            srcs[k].2 = su[k].iter().map(|ua| ua[..n].iter().map(|c| c.norm_sqr()).sum::<f64>()).sum::<f64>() / norm;
        }
        let total: f64 = srcs[..ns].iter().map(|o| o.2).sum();
        if !(total > 0.0 && total.is_finite()) {
            return Some(Err("a jump with no photon to emit".into()));
        }
        let mut pick = stream.uniform() * total;
        let mut chosen = ns - 1;
        for (i, o) in srcs[..ns].iter().enumerate() {
            if pick < o.2 {
                chosen = i;
                break;
            }
            pick -= o.2;
        }
        let (class, part) = (srcs[chosen].0, srcs[chosen].1);
        let uq = &su[chosen];
        let ul: [[C64; 8]; 3] = std::array::from_fn(|a| std::array::from_fn(|s| if s < n { (0..3).fold(C64::ZERO, |acc, q| acc.mul_add(lab[a][q], uq[q][s])) } else { C64::ZERO }));
        let mut g = [[C64::ZERO; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                g[a][b] = inner(&ul[a][..n], &ul[b][..n]);
            }
        }
        let trace = g[0][0].re + g[1][1].re + g[2][2].re;
        let direction = loop {
            let (c, phi) = (2.0 * stream.uniform() - 1.0, std::f64::consts::TAU * stream.uniform());
            let s = (1.0 - c * c).max(0.0).sqrt();
            let d = [s * phi.cos(), s * phi.sin(), c];
            let mut along = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    along += d[a] * g[a][b].re * d[b];
                }
            }
            if stream.uniform() * trace <= trace - along {
                break d;
            }
        };
        let helper = if direction[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let cross = |a: &Vec3, b: &Vec3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let mut e1 = cross(&direction, &helper);
        let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
        e1 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
        let e2 = cross(&direction, &e1);
        let field = |e: &Vec3| -> Vec<C64> { (0..n).map(|s| ul[0][s].scale(e[0]) + ul[1][s].scale(e[1]) + ul[2][s].scale(e[2])).collect() };
        let (f1, f2) = (field(&e1), field(&e2));
        let (w1, w2) = (f1.iter().map(|c| c.norm_sqr()).sum::<f64>(), f2.iter().map(|c| c.norm_sqr()).sum::<f64>());
        let f = if stream.uniform() * (w1 + w2) < w1 { (f1, w1) } else { (f2, w2) };
        let scale = 1.0 / f.1.sqrt();
        let state: Vec<C64> = f.0.iter().map(|c| c.scale(scale)).collect();
        // the absorbed momentum: ∂_iL x only on the chosen source's channels
        let mut absorbed = [0.0; 3];
        let rate: f64 = uq.iter().map(|ua| ua[..n].iter().map(|c| c.norm_sqr()).sum::<f64>()).sum();
        for (o, ch) in layout.channels.iter().enumerate() {
            if ch.0 != class || ch.2 != part {
                continue;
            }
            let mut du = [[C64::ZERO; 8]; 3];
            for &(j, sl, b, a) in &l.1[l.2[o] as usize..l.2[o + 1] as usize] {
                // SAFETY: as above
                unsafe {
                    let t = *tx.get_unchecked(sl as usize * 8 + a as usize);
                    let gj = jg.get_unchecked(j as usize);
                    for i in 0..3 {
                        let d = du.get_unchecked_mut(i).get_unchecked_mut(b as usize);
                        *d = d.mul_add(t, gj[i]);
                    }
                }
            }
            for i in 0..3 {
                absorbed[i] += inner(&uq[ch.1][..n], &du[i][..n]).im;
            }
        }
        let bound = classes[class].absorbed;
        absorbed = absorbed.map(|a| a / rate);
        let size = (absorbed[0] * absorbed[0] + absorbed[1] * absorbed[1] + absorbed[2] * absorbed[2]).sqrt();
        if size > bound {
            absorbed = absorbed.map(|a| a * bound / size);
        }
        let k = classes[class].wave_number;
        let recoil = direction.map(|d| -k * d);
        let entries = l.1.len() as f64;
        Some(Ok((Photon { class, part, recoil, absorbed, state, wave_number: k }, Work(COMPLEX * entries))))
    })
}
pub(crate) static EFAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static ECHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// (checks, largest relative difference of recoil / absorbed / state, choices that differ, fallbacks)
    pub(crate) static EDIFF: std::cell::Cell<(u64, f64, u64, u64)> = const { std::cell::Cell::new((0, 0.0, 0, 0)) };
}

/// LIMIT F round 27: the fused diffusion pass one row b at a time with its sums in registers (the list sorted by
/// channel, then row, stably).
pub(crate) static UROW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
