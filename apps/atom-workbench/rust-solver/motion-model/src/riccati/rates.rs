//! The derivative's raw material of a node (spec `16_refold_paths.md` §9.3 F2; owner of "相邻节点交接的导数原料
//! Rates", `20_ownership.md` §1): what the node's own L̂̇ is made of and what its neighbours' L̂̈ difference. Handed to
//! nodes k − 1 and k + 1; the L̂̇, Fold and Sector are not.
//!
//! At the node's t, ∇_v = v·∇ along the path's velocity, the beats composed as Σ_k e^{−iΩ_k t} (the crate's sign):
//! - Ġ_lab = Σ_k e^{−iΩ_k t}(−iΩ_k Ĝ_k + a_k) − (i/2)Σ_c(∇_vL_c†L_c + L_c†∇_vL_c), a_k = ∇_vH_k (the node's ∂_iH_eff
//!   per slot; the decay's beats are in Ĝ_k's own slots, its motion comes through the channels);
//! - L_c = Σ_k e^{−iΩ_k t}L_c⁽ᵏ⁾, L̇_c = Σ_k e^{−iΩ_k t}(−iΩ_k L_c⁽ᵏ⁾ + ℓ_c⁽ᵏ⁾), ℓ_c⁽ᵏ⁾ = ∇_vL_c⁽ᵏ⁾;
//! - kept per slot without its phase: Ĝ_k, a_k and the decay's Γ_k; per channel component L_c⁽ᵏ⁾ and ℓ_c⁽ᵏ⁾ -- the
//!   amplitudes the neighbours' L̈ differences (`Sector::second_derivative_op`).

use crate::node::Node;
use motion_core::{Mat, Work, COMPLEX, C64, ELEMENTARY, MOVED};

/// One beat component of a channel as the node holds it (`Node::component`): its slot and its elements (row,
/// column) with their values and gradients, in the node's order.
#[derive(Clone, Copy, Debug)]
pub struct PartView<'a> {
    pub slot: usize,
    pub at: &'a [(u16, u16)],
    pub value: &'a [C64],
    pub grad: &'a [[C64; 3]],
}

impl PartView<'_> {
    /// The value at each place of `pattern` (row-major ascending), nought where the component has no element: the
    /// dense matrix's numbers there, read without making it (round 17).
    pub fn value_on(&self, pattern: &[(usize, usize)]) -> Vec<C64> {
        self.on(pattern, |e| self.value[e])
    }

    /// The gradient along axis i at each place of `pattern`, nought where the component has no element.
    pub fn grad_on(&self, pattern: &[(usize, usize)], i: usize) -> Vec<C64> {
        self.on(pattern, |e| self.grad[e][i])
    }

    fn on(&self, pattern: &[(usize, usize)], f: impl Fn(usize) -> C64) -> Vec<C64> {
        let mut out = vec![C64::ZERO; pattern.len()];
        for (e, &(b, a)) in self.at.iter().enumerate() {
            if let Ok(k) = pattern.binary_search(&(b as usize, a as usize)) {
                out[k] = f(e);
            }
        }
        out
    }

    /// The places (row, column) where the value, or the gradient along axis i, is nonzero (`which` none: the value).
    pub fn nonzero(&self, which: Option<usize>) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.at.iter().enumerate().filter(move |&(e, _)| match which {
            None => self.value[e] != C64::ZERO,
            Some(i) => self.grad[e][i] != C64::ZERO,
        }).map(|(_, &(b, a))| (b as usize, a as usize))
    }
}

/// A channel as the node holds it, sparse: per (class, emission axis) its components, in `Node::channels`' order (the
/// classes in order, each class's components in order, a channel opened at its first component) -- the same channels
/// without the n × n matrices `Node::channels` makes on each call (round 17: a reference node's live heap).
#[derive(Clone, Debug)]
pub struct ChannelView<'a> {
    pub class: usize,
    pub axis: usize,
    pub parts: Vec<PartView<'a>>,
}

/// The node's channels, sparse (`ChannelView`). Work: none counted (views).
pub fn channel_views(node: &Node) -> Vec<ChannelView<'_>> {
    let mut out: Vec<ChannelView<'_>> = Vec::new();
    for (ci, class) in node.classes().iter().enumerate() {
        for k in 0..class.components.len() {
            let (c, value, grad) = node.component(ci, k);
            debug_assert!(
                {
                    let mut seen: Vec<(u16, u16)> = c.entries.clone();
                    seen.sort_unstable();
                    seen.windows(2).all(|w| w[0] != w[1])
                },
                "a component's elements at distinct places"
            );
            let at = match out.iter().position(|ch| ch.class == ci && ch.axis == c.axis as usize) {
                Some(i) => i,
                None => {
                    out.push(ChannelView { class: ci, axis: c.axis as usize, parts: Vec::new() });
                    out.len() - 1
                }
            };
            out[at].parts.push(PartView { slot: c.slot as usize, at: &c.entries, value, grad });
        }
    }
    out
}

/// The union of places, row-major ascending.
pub fn union(places: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut at: Vec<(usize, usize)> = places.collect();
    at.sort_unstable();
    at.dedup();
    at
}

/// A channel's L_c and L̇_c at the node's t on one pattern of nonzeros (row, column), row-major ascending: the union of
/// its components' values' and gradients' nonzeros, so that L̇_c = Σ_k e^{−iΩ_k t}(−iΩ_k L_c⁽ᵏ⁾ + v·∇L_c⁽ᵏ⁾) is made on
/// these places alone (the coordinator's ruling, round 14). Rows below `GROUND` (the channels land on the ground
/// states).
#[derive(Clone, Debug)]
pub struct ChannelRates {
    /// The places (i, k) of the nonzeros, row-major ascending.
    pub at: Vec<(usize, usize)>,
    /// L_c and L̇_c on `at`.
    pub l: Vec<C64>,
    pub ldot: Vec<C64>,
}

/// One channel component's amplitude and its derivative along the path, without the phase, on its channel's pattern.
#[derive(Clone, Debug)]
pub(crate) struct Part {
    pub slot: usize,
    pub value: Vec<C64>,
    pub grad: Vec<C64>,
}

impl Rates {
    /// LIMIT-K round 7 (item 1, ZLC_K7WS): the matrices back to this thread's resident storage.
    pub fn give_back(&mut self) {
        motion_core::ws::give(std::mem::take(&mut self.gdot));
        for m in self.g.drain(..).chain(self.a.drain(..)).chain(self.decay.drain(..)) {
            motion_core::ws::give(m);
        }
    }
}

/// A node's derivative raw material (module documentation). n × n matrices, row-major, on the node's states; the
/// channels on their nonzeros.
#[derive(Clone, Debug)]
pub struct Rates {
    /// The node's time (µs) and the path's velocity there (µm/µs).
    pub t: f64,
    pub velocity: [f64; 3],
    /// Ġ_lab (rad/µs²).
    pub gdot: Mat,
    /// Per channel, in the node's channel order, L_c and L̇_c composed at t on its nonzeros.
    pub channels: Vec<ChannelRates>,
    /// Per slot: Ω_k, e^{−iΩ_k t}, Ĝ_k, a_k = ∇_vH_k, Γ_k.
    pub(crate) beats: Vec<f64>,
    pub(crate) phases: Vec<C64>,
    pub(crate) g: Vec<Mat>,
    pub(crate) a: Vec<Mat>,
    pub(crate) decay: Vec<Mat>,
    /// Per channel its components, on the channel's pattern (`ChannelRates::at`).
    pub(crate) parts: Vec<Vec<Part>>,
}

impl Rates {
    /// LIMIT-G round 5 research: the Rates of a frozen node, which reads only t and the velocity (no derivative is
    /// solved): the raw material left empty.
    pub fn bare(t: f64, velocity: [f64; 3]) -> Rates {
        Rates { t, velocity, gdot: Mat::zeros(0, 0), channels: Vec::new(), beats: Vec::new(), phases: Vec::new(), g: Vec::new(), a: Vec::new(), decay: Vec::new(), parts: Vec::new() }
    }
    /// The Rates of a node at (t, v) (spec 16 §9.3 F2). Owner: "相邻节点交接的导数原料 Rates". Precondition: the node
    /// at the path's point of time t; `velocity` the path's v there. Guarantee: the module documentation's
    /// quantities; the channels' on their nonzeros (`ChannelRates`), read off the node's sparse components
    /// (`channel_views`). Work: per slot 5n² `COMPLEX`; per channel the pattern's reads (four per element of its
    /// components) and per component and nonzero
    /// 3·`COMPLEX` + `ELEMENTARY` (v·∇ and the phase products); the decay's −(i/2)(∇_vL†L + L†∇_vL) per row of the
    /// pattern its nonzeros squared, twice -- counted.
    pub fn of(node: &Node, velocity: [f64; 3], t: f64) -> (Rates, Work) {
        if m7rates() {
            return Rates::of_m7(node, velocity, t);
        }
        let n = node.dimension();
        let beats: Vec<f64> = node.beats().iter().map(|b| b.value).collect();
        let phases: Vec<C64> = beats.iter().map(|&w| C64::cis(-w * t)).collect();
        let mut work = Work(ELEMENTARY * phases.len() as f64);
        // LIMIT-K round 7 (item 1): the n × n matrices on the thread's resident storage (ZLC_K7WS; `give_back`).
        let mut gdot = motion_core::ws::zeros(n, n).into_mat();
        let (mut g, mut a, mut decay) = (Vec::new(), Vec::new(), Vec::new());
        let copied = |x: &[C64]| {
            let mut v = motion_core::ws::take_buf(x.len());
            v.extend_from_slice(x);
            Mat { rows: n, cols: n, data: v }
        };
        for (k, ph) in phases.iter().enumerate() {
            let rate = C64::new(0.0, -beats[k]);
            let gk = copied(node.generator(k));
            let mut ak = motion_core::ws::zeros(n, n).into_mat();
            for (i, &vi) in velocity.iter().enumerate() {
                if vi != 0.0 {
                    for (z, x) in ak.data.iter_mut().zip(node.gradient(i, k)) {
                        *z = *z + x.scale(vi);
                    }
                }
            }
            for idx in 0..n * n {
                gdot.data[idx] = gdot.data[idx].mul_add(rate * gk.data[idx] + ak.data[idx], *ph);
            }
            work += Work(5.0 * COMPLEX * (n * n) as f64);
            g.push(gk);
            a.push(ak);
            decay.push(copied(node.decay(k)));
        }
        let (mut channels, mut parts) = (Vec::new(), Vec::new());
        let half = C64::new(0.0, -0.5);
        for c in channel_views(node) {
            // The pattern: every place where a component's value or gradient is nonzero.
            let at = union(c.parts.iter().flat_map(|p| p.nonzero(None).chain((0..3).flat_map(move |i| p.nonzero(Some(i))))));
            work += Work(MOVED * (4 * c.parts.iter().map(|p| p.at.len()).sum::<usize>()) as f64);
            let m = at.len();
            let (mut l, mut ldot, mut grad) = (vec![C64::ZERO; m], vec![C64::ZERO; m], vec![C64::ZERO; m]);
            let mut kept = Vec::with_capacity(c.parts.len());
            for p in &c.parts {
                let ph = phases[p.slot];
                let rate = C64::new(0.0, -beats[p.slot]);
                let value = p.value_on(&at);
                let mut lg = vec![C64::ZERO; m];
                for (i, &vi) in velocity.iter().enumerate() {
                    if vi != 0.0 {
                        for (z, g) in lg.iter_mut().zip(p.grad_on(&at, i)) {
                            *z = *z + g.scale(vi);
                        }
                    }
                }
                for e in 0..m {
                    l[e] = l[e].mul_add(value[e], ph);
                    ldot[e] = ldot[e].mul_add(rate * value[e], ph);
                    grad[e] = grad[e].mul_add(lg[e], ph);
                }
                work += Work((3.0 * COMPLEX + ELEMENTARY) * m as f64);
                kept.push(Part { slot: p.slot, value, grad: lg });
            }
            // −(i/2)·∇_vΓ into Ġ, from the gradients alone: −(i/2)(∇_vL†L + L†∇_vL), row by row of the pattern.
            work += adjoint_product_into(&mut gdot, half, &at, &grad, &l);
            work += adjoint_product_into(&mut gdot, half, &at, &l, &grad);
            for e in 0..m {
                ldot[e] = ldot[e] + grad[e];
            }
            work += Work(2.0 * m as f64);
            channels.push(ChannelRates { at, l, ldot });
            parts.push(kept);
        }
        (Rates { t, velocity, gdot, channels, beats, phases, g, a, decay, parts }, work)
    }

    /// LIMIT-M7 (research, ZLC_M7RATES): `of` with the same numbers bit for bit, made faster -- per slot one pass over
    /// the n² elements (Ĝ_k, a_k and Ġ's sum, each element's operations in `of`'s order), and per channel its pattern
    /// and every component element's place in it kept per thread: checked each node against the components' element
    /// tables and nonzero masks (made again where either changes), so no union, sort or binary search per node.
    /// Work: counted as `of`.
    fn of_m7(node: &Node, velocity: [f64; 3], t: f64) -> (Rates, Work) {
        let n = node.dimension();
        let beats: Vec<f64> = node.beats().iter().map(|b| b.value).collect();
        let phases: Vec<C64> = beats.iter().map(|&w| C64::cis(-w * t)).collect();
        let mut work = Work(ELEMENTARY * phases.len() as f64);
        let mut gdot = motion_core::ws::zeros(n, n).into_mat();
        let (mut g, mut a, mut decay) = (Vec::with_capacity(phases.len()), Vec::with_capacity(phases.len()), Vec::with_capacity(phases.len()));
        let axes: Vec<usize> = (0..3).filter(|&i| velocity[i] != 0.0).collect();
        for (k, ph) in phases.iter().enumerate() {
            let rate = C64::new(0.0, -beats[k]);
            let mut gk = motion_core::ws::take_buf(n * n);
            gk.extend_from_slice(node.generator(k));
            let mut ak = motion_core::ws::take_buf(n * n);
            ak.resize(n * n, C64::ZERO);
            for &i in &axes {
                let vi = velocity[i];
                for (z, x) in ak.iter_mut().zip(node.gradient(i, k)) {
                    *z = *z + x.scale(vi);
                }
            }
            for ((d, x), y) in gdot.data.iter_mut().zip(&gk).zip(&ak) {
                *d = d.mul_add(rate * *x + *y, *ph);
            }
            work += Work(5.0 * COMPLEX * (n * n) as f64);
            g.push(Mat { rows: n, cols: n, data: gk });
            a.push(Mat { rows: n, cols: n, data: ak });
            let mut dk = motion_core::ws::take_buf(n * n);
            dk.extend_from_slice(node.decay(k));
            decay.push(Mat { rows: n, cols: n, data: dk });
        }
        let (mut channels, mut parts) = (Vec::new(), Vec::new());
        let half = C64::new(0.0, -0.5);
        M7PAT.with(|cache| {
            let mut cache = cache.borrow_mut();
            for (ci, c) in channel_views(node).iter().enumerate() {
                if cache.len() <= ci {
                    cache.push(PatCache::default());
                }
                let pc = &mut cache[ci];
                // The masks: per part, per element, bit 0 the value, bits 1-3 the gradients, nonzero.
                pc.check.clear();
                for p in &c.parts {
                    for e in 0..p.at.len() {
                        let mut b = u8::from(p.value[e] != C64::ZERO);
                        for i in 0..3 {
                            b |= u8::from(p.grad[e][i] != C64::ZERO) << (i + 1);
                        }
                        pc.check.push(b);
                    }
                }
                let same = pc.masks == pc.check && pc.tables.len() == c.parts.len() && pc.tables.iter().zip(&c.parts).all(|(t, p)| t.0 == p.slot && t.1.as_slice() == p.at);
                if !same {
                    pc.at = union(c.parts.iter().flat_map(|p| p.nonzero(None).chain((0..3).flat_map(move |i| p.nonzero(Some(i))))));
                    pc.tables = c.parts.iter().map(|p| (p.slot, p.at.to_vec())).collect();
                    let at = &pc.at;
                    pc.pos = c.parts.iter().map(|p| p.at.iter().map(|&(b, a)| at.binary_search(&(b as usize, a as usize)).map_or(u32::MAX, |k| k as u32)).collect()).collect();
                    std::mem::swap(&mut pc.masks, &mut pc.check);
                }
                work += Work(MOVED * (4 * c.parts.iter().map(|p| p.at.len()).sum::<usize>()) as f64);
                let at = pc.at.clone();
                let m = at.len();
                let (mut l, mut ldot, mut grad) = (vec![C64::ZERO; m], vec![C64::ZERO; m], vec![C64::ZERO; m]);
                let mut kept = Vec::with_capacity(c.parts.len());
                let mut on = std::mem::take(&mut pc.scratch);
                for (pi, p) in c.parts.iter().enumerate() {
                    let ph = phases[p.slot];
                    let rate = C64::new(0.0, -beats[p.slot]);
                    let pos = &pc.pos[pi];
                    let mut value = vec![C64::ZERO; m];
                    for (e, &k) in pos.iter().enumerate() {
                        if k != u32::MAX {
                            value[k as usize] = p.value[e];
                        }
                    }
                    let mut lg = vec![C64::ZERO; m];
                    for &i in &axes {
                        let vi = velocity[i];
                        // `grad_on`'s vector at axis i, added as `of` adds it (nought where the part has no element).
                        on.clear();
                        on.resize(m, C64::ZERO);
                        for (e, &k) in pos.iter().enumerate() {
                            if k != u32::MAX {
                                on[k as usize] = p.grad[e][i];
                            }
                        }
                        for (z, g) in lg.iter_mut().zip(&on) {
                            *z = *z + g.scale(vi);
                        }
                    }
                    for e in 0..m {
                        l[e] = l[e].mul_add(value[e], ph);
                        ldot[e] = ldot[e].mul_add(rate * value[e], ph);
                        grad[e] = grad[e].mul_add(lg[e], ph);
                    }
                    work += Work((3.0 * COMPLEX + ELEMENTARY) * m as f64);
                    kept.push(Part { slot: p.slot, value, grad: lg });
                }
                pc.scratch = on;
                work += adjoint_product_into(&mut gdot, half, &at, &grad, &l);
                work += adjoint_product_into(&mut gdot, half, &at, &l, &grad);
                for e in 0..m {
                    ldot[e] = ldot[e] + grad[e];
                }
                work += Work(2.0 * m as f64);
                channels.push(ChannelRates { at, l, ldot });
                parts.push(kept);
            }
        });
        (Rates { t, velocity, gdot, channels, beats, phases, g, a, decay, parts }, work)
    }

    /// 𝓛̇†O in the lab basis (n × n), the adjoint derivative of the generator on an observable O (n × n):
    /// i(Ġ†O − O·Ġ) + Σ_c(L̇_c†·O·L_c + L_c†·O·L̇_c) (the step's K_f⁽¹⁾, `14_step.md` §7). Guarantee:
    /// tr(O·L̇ρ) = tr((𝓛̇†O)·ρ) for every ρ, to round-off. Work: two n³ products for Ġ; per channel and half, P = O·L
    /// (n per nonzero) and L̇†·P (n per nonzero), `COMPLEX`, counted (the coordinator's ruling, round 14).
    pub fn adjoint(&self, o: &Mat) -> (Mat, Work) {
        let n = o.rows;
        let (go, w1) = Mat::adjoint_mul(&self.gdot, o);
        let (og, w2) = Mat::mul(o, &self.gdot);
        let mut work = w1 + w2;
        let mut out = Mat::zeros(n, n);
        work += out.add_scaled(C64::I, &go);
        work += out.add_scaled(-C64::I, &og);
        let mut p = Mat::zeros(n, n);
        for ch in &self.channels {
            for (first, second) in [(&ch.ldot, &ch.l), (&ch.l, &ch.ldot)] {
                // P = O·second: column k += O[:, i]·second_ik.
                p.data.fill(C64::ZERO);
                for (&(i, k), &z) in ch.at.iter().zip(second) {
                    for r in 0..n {
                        p.data[r * n + k] = p.data[r * n + k].mul_add(o.data[r * n + i], z);
                    }
                }
                // out += first†·P: row a += conj(first_ia)·P[i, :].
                for (&(i, a), &z) in ch.at.iter().zip(first) {
                    let zc = z.conj();
                    for b in 0..n {
                        out.data[a * n + b] = out.data[a * n + b].mul_add(zc, p.data[i * n + b]);
                    }
                }
                work += Work(2.0 * COMPLEX * (n * ch.at.len()) as f64);
            }
        }
        (out, work)
    }
}

/// LIMIT-M7 (ZLC_M7RATES): whether `Rates::of` takes its faster form (`of_m7`, the same numbers).
fn m7rates() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7RATES").is_ok())
}

/// LIMIT-M7: a channel's pattern kept per thread (`of_m7`): its components' (slot, element table), their nonzero masks,
/// the pattern, each element's place in it.
#[derive(Default)]
struct PatCache {
    tables: Vec<(usize, Vec<(u16, u16)>)>,
    masks: Vec<u8>,
    check: Vec<u8>,
    at: Vec<(usize, usize)>,
    pos: Vec<Vec<u32>>,
    scratch: Vec<C64>,
}

thread_local! {
    static M7PAT: std::cell::RefCell<Vec<PatCache>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// out += α·A†B of two matrices on one pattern `at` (row-major ascending): out_ab += α·Σ_i conj(A_ia)·B_ib over each
/// row i's nonzeros. Work: per row its nonzeros squared `COMPLEX` and `MOVED`, and α's products.
fn adjoint_product_into(out: &mut Mat, alpha: C64, at: &[(usize, usize)], a: &[C64], b: &[C64]) -> Work {
    let n = out.cols;
    let mut work = 0.0;
    let mut start = 0;
    while start < at.len() {
        let row = at[start].0;
        let mut end = start;
        while end < at.len() && at[end].0 == row {
            end += 1;
        }
        for x in start..end {
            let ax = alpha * a[x].conj();
            for y in start..end {
                let e = at[x].1 * n + at[y].1;
                out.data[e] = out.data[e].mul_add(ax, b[y]);
            }
        }
        let k = (end - start) as f64;
        work += COMPLEX * (k * k + k) + MOVED * k * k;
        start = end;
    }
    Work(work)
}
