//! A node's lab operators at one time, as the selection reads them (spec `16_refold_paths.md` §9; `17_select.md`
//! §2.3). The node gives every operator per beat slot (`motion_model::Node`); this composes the slots at the time t
//! by the crate-wide convention O(t) = Σ_k O⁽ᵏ⁾·e^{−iΩ_k t}:
//!
//! - the force probe F_tot,a = −∂_aH_eff − (i/2)Σ_c(L_c†∂_aL_c − ∂_aL_c†L_c) (1/µm/µs, a κ̇) and the local diffusion
//!   D_loc,aa (1/µm²/µs) are the node's own (`Node::probes`, made with `Making::probes`; mnode's one implementation,
//!   the coordinator's ruling of 2026-11-25), composed here;
//! - the jumps L_c(t), ∂_aL_c(t) from the node's dense channels (`Node::channels`), for the kicks, the J_lin sources
//!   and the landings.
//!
//! Nothing here judges; the operators are the node's, composed. Every product is counted.

use motion_core::{Mat, Work, C64, COMPLEX, MOVED};
use motion_model::Node;

/// One channel composed at the time t, sparse (round 18): L_c(t) and ∂_iL_c(t) on the places its components hold
/// (`riccati::channel_views`), row-major ascending, nought elsewhere.
#[derive(Clone, Debug)]
pub(crate) struct Jump {
    pub n: usize,
    /// The places (row, column).
    pub at: Vec<(usize, usize)>,
    pub value: Vec<C64>,
    pub gradient: [Vec<C64>; 3],
}

/// The one complex multiply-add of motion-core's product kernel (`dense/gemm.rs`) on one element: the real part's
/// and the imaginary part's products of a summed apart, by fused multiply-adds, joined at the end (`join`) -- so a
/// product summed here over a matrix's nonzeros alone is the kernel's bit for bit (a nought term adds a nought, which
/// leaves a sum's bits). The kernel's AVX2/FMA build; its scalar fallback sums otherwise.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sums {
    re: (f64, f64),
    im: (f64, f64),
}

impl Sums {
    #[inline]
    fn add(&mut self, a: C64, b: C64) {
        self.re = (a.re.mul_add(b.re, self.re.0), a.re.mul_add(b.im, self.re.1));
        self.im = (a.im.mul_add(b.re, self.im.0), a.im.mul_add(b.im, self.im.1));
    }
    #[inline]
    fn join(self) -> C64 {
        C64::new(self.re.0 - self.im.1, self.re.1 + self.im.0)
    }
}

impl Jump {
    /// L_c (`None`) or ∂_iL_c (`Some(i)`) on the places.
    fn of(&self, which: Option<usize>) -> &[C64] {
        match which {
            None => &self.value,
            Some(i) => &self.gradient[i],
        }
    }

    /// M·B (B n × m), M = L_c or ∂_iL_c: each element over M's nonzeros in ascending column, as the product kernel
    /// sums it (`Sums`). Work: n·m per place `COMPLEX`.
    pub(crate) fn mul(&self, which: Option<usize>, b: &Mat) -> (Mat, Work) {
        let (n, m) = (self.n, b.cols);
        let vals = self.of(which);
        let mut out = Mat::zeros(n, m);
        let mut sums = vec![Sums::default(); m];
        let mut e = 0;
        while e < self.at.len() {
            let row = self.at[e].0;
            sums.iter_mut().for_each(|s| *s = Sums::default());
            while e < self.at.len() && self.at[e].0 == row {
                let (k, a) = (self.at[e].1, vals[e]);
                for (s, x) in sums.iter_mut().zip(&b.data[k * m..(k + 1) * m]) {
                    s.add(a, *x);
                }
                e += 1;
            }
            for (o, s) in out.data[row * m..(row + 1) * m].iter_mut().zip(&sums) {
                *o = s.join();
            }
        }
        (out, Work(COMPLEX * (self.at.len() * m) as f64))
    }

    /// A·L_c† (A k × n): each element over L_c's nonzeros in ascending column of L_c†, as the product kernel sums
    /// A·(L_c† made dense) (`Sums`). Work: k per place `COMPLEX`.
    pub(crate) fn mul_adjoint(&self, a: &Mat) -> (Mat, Work) {
        let (rows, n) = (a.rows, self.n);
        // L_c† by its rows: row k of L_c† holds conj(L_jk) at column j, k ascending, j ascending.
        let mut by_k: Vec<(usize, usize, C64)> = self.at.iter().zip(&self.value).map(|(&(j, k), v)| (k, j, v.conj())).collect();
        by_k.sort_unstable_by_key(|x| (x.0, x.1));
        let mut out = Mat::zeros(rows, n);
        let mut sums = vec![Sums::default(); n];
        for i in 0..rows {
            sums.iter_mut().for_each(|s| *s = Sums::default());
            for &(k, j, w) in &by_k {
                sums[j].add(a.data[i * a.cols + k], w);
            }
            for (o, s) in out.data[i * n..(i + 1) * n].iter_mut().zip(&sums) {
                *o = s.join();
            }
        }
        (out, Work(COMPLEX * (rows * self.at.len()) as f64))
    }

    /// tr(M†B) = Σ conj(M_ij)·B_ij over M's nonzeros in row-major order (`trace_adjoint`'s order). Work: per place
    /// `COMPLEX`.
    pub(crate) fn trace_adjoint(&self, which: Option<usize>, b: &Mat, work: &mut Work) -> C64 {
        let mut s = C64::ZERO;
        for (&(i, j), x) in self.at.iter().zip(self.of(which)) {
            s = s.mul_add(x.conj(), b.data[i * b.cols + j]);
        }
        *work += Work(COMPLEX * self.at.len() as f64);
        s
    }

    /// tr(M·B) = Σ M_ij·B_ji over M's nonzeros in row-major order. Work: per place `COMPLEX`.
    pub(crate) fn trace_with(&self, which: Option<usize>, b: &Mat, work: &mut Work) -> C64 {
        let mut s = C64::ZERO;
        for (&(i, j), x) in self.at.iter().zip(self.of(which)) {
            s = s.mul_add(*x, b.data[j * b.cols + i]);
        }
        *work += Work(COMPLEX * self.at.len() as f64);
        s
    }

    /// LIMIT-M7 (ZLC_M7SRC): `mul_adjoint`'s rows `rows` alone (the others of a matrix nought there are nought:
    /// their sums stay +0), into `out` (rows.len() × n, row r the row rows[r]) -- each element the same sums.
    pub(crate) fn mul_adjoint_rows(&self, a: &Mat, rows: &[usize], by_k: &mut Vec<(usize, usize, C64)>, sums: &mut Vec<Sums>, out: &mut Vec<C64>) {
        let n = self.n;
        by_k.clear();
        by_k.extend(self.at.iter().zip(&self.value).map(|(&(j, k), v)| (k, j, v.conj())));
        by_k.sort_unstable_by_key(|x| (x.0, x.1));
        out.clear();
        out.resize(rows.len() * n, C64::ZERO);
        sums.clear();
        sums.resize(n, Sums::default());
        for (r, &i) in rows.iter().enumerate() {
            sums.iter_mut().for_each(|s| *s = Sums::default());
            for &(k, j, w) in by_k.iter() {
                sums[j].add(a.data[i * a.cols + k], w);
            }
            for (o, s) in out[r * n..(r + 1) * n].iter_mut().zip(sums.iter()) {
                *o = s.join();
            }
        }
    }

    /// LIMIT-M7 (ZLC_M7SRC): `mul(None, b)`'s elements (u, v) for u, v in `on` alone, b given by its rows `on` (the
    /// others nought: their terms leave the sums as they are), into `out` (on.len()² row-major) -- the same sums.
    /// `pos[k]` the place of row k in `on` (usize::MAX off it).
    pub(crate) fn mul_on(&self, brows: &[C64], on: &[usize], pos: &[usize], sums: &mut Vec<Sums>, out: &mut Vec<C64>) {
        let (n, mm) = (self.n, on.len());
        out.clear();
        out.resize(mm * mm, C64::ZERO);
        sums.clear();
        sums.resize(mm, Sums::default());
        let mut e = 0;
        while e < self.at.len() {
            let row = self.at[e].0;
            let start = e;
            while e < self.at.len() && self.at[e].0 == row {
                e += 1;
            }
            let pu = pos[row];
            if pu == usize::MAX {
                continue;
            }
            sums.iter_mut().for_each(|s| *s = Sums::default());
            for x in start..e {
                let (k, a) = (self.at[x].1, self.value[x]);
                let pk = pos[k];
                if pk == usize::MAX {
                    continue;
                }
                let brow = &brows[pk * n..(pk + 1) * n];
                for (s, &v) in sums.iter_mut().zip(on) {
                    s.add(a, brow[v]);
                }
            }
            for (o, s) in out[pu * mm..(pu + 1) * mm].iter_mut().zip(sums.iter()) {
                *o = s.join();
            }
        }
    }

    /// LIMIT-M7: `trace_with` on a matrix given by its rows `on` (`pos` as `mul_on`), the others nought.
    pub(crate) fn trace_with_rows(&self, which: Option<usize>, brows: &[C64], pos: &[usize]) -> C64 {
        let n = self.n;
        let mut s = C64::ZERO;
        for (&(i, j), x) in self.at.iter().zip(self.of(which)) {
            let pj = pos[j];
            if pj == usize::MAX {
                continue;
            }
            s = s.mul_add(*x, brows[pj * n + i]);
        }
        s
    }

    /// M as a dense n × n matrix (the tests' reference).
    #[cfg(test)]
    pub(crate) fn dense(&self, which: Option<usize>) -> Mat {
        let mut m = Mat::zeros(self.n, self.n);
        for (&(i, j), x) in self.at.iter().zip(self.of(which)) {
            m.data[i * self.n + j] = *x;
        }
        m
    }
}

/// A node's operators at t (n × n each, the node's states).
#[derive(Clone, Debug)]
pub(crate) struct Lab {
    pub n: usize,
    /// The jumps at t.
    pub jumps: Vec<Jump>,
    /// F_tot,i (1/µm/µs) and the local diffusion's operator per axis (1/µm²/µs); none where the node was made without
    /// its probes (no temperature reads it).
    pub force: Option<[Mat; 3]>,
    pub diffusion: Option<[Mat; 3]>,
    /// LIMIT-G round 9 (ZLC_FASTK): the explicit model's K_f per axis (n × n, lab), the step's fast part.
    pub fast: Option<[Mat; 3]>,
    /// Γ(t) = Σ_c L_c†L_c composed (1/µs): the photon rate tr(Γρ).
    pub decay: Mat,
}

/// e^{−iΩt} of a beat value Ω (rad/µs) at t (µs).
/// LIMIT-G round 9's ZLC_DLOC, read once (LIMIT-K round 6: it was read per slot and axis, every node).
fn dloc() -> Option<&'static str> {
    static D: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    D.get_or_init(|| std::env::var("ZLC_DLOC").ok()).as_deref()
}

pub(crate) fn phase(omega: f64, t: f64) -> C64 {
    if omega == 0.0 {
        C64::ONE
    } else {
        C64::cis(-omega * t)
    }
}

/// Σ_k c_k·M_k into one matrix. Work: n² `COMPLEX` per term.
fn compose<'a>(n: usize, terms: impl Iterator<Item = (C64, &'a [C64])>, work: &mut Work) -> Mat {
    // LIMIT-K round 7 (item 1): on the thread's resident storage (ZLC_K7WS; plain `Mat::zeros` otherwise).
    let mut out = motion_core::ws::zeros(n, n).into_mat();
    for (c, m) in terms {
        for (o, x) in out.data.iter_mut().zip(m) {
            *o = o.mul_add(c, *x);
        }
        // A multiply-add and the term's element read.
        *work += Work((COMPLEX + MOVED) * (n * n) as f64);
    }
    out
}

/// The node's operators at t (see the module's text); F_tot and D_loc where the node was made with `Making::probes`.
/// Work: the compositions, counted.
/// LIMIT-K round 8: one channel's places and its components' elements' indices into them (`at`, ZLC_K8LAB).
struct LabChan {
    parts: Vec<Vec<(u16, u16)>>,
    at: Vec<(usize, usize)>,
    idx: Vec<Vec<u32>>,
}

thread_local! {
    static LABC: std::cell::RefCell<Vec<Option<LabChan>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn k8_lab() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_K8LAB").is_ok())
}

pub(crate) fn at(node: &Node, t: f64) -> (Lab, Work) {
    at_on(node, t, None)
}

/// LIMIT-M7 (research, ZLC_M7LAB): whether the selection's prototype composes Γ, F_tot and D_loc on its block alone.
pub(crate) fn m7lab() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7LAB").is_ok())
}

/// `at`, with Γ, F_tot and D_loc composed only at the places (st[a], st[b]) of the block `on` where given (each such
/// element the same sum in the same order, the rest nought): the prototype reads them there alone (`read_ops`, the
/// reads' `rd`, `force_cov`, K_f's functionals). The jumps whole.
pub(crate) fn at_on(node: &Node, t: f64, on: Option<&[usize]>) -> (Lab, Work) {
    let n = node.dimension();
    let mut work = Work::default();
    let phases: Vec<C64> = node.beats().iter().map(|b| phase(b.value, t)).collect();
    // The jumps from the node's sparse components (`riccati::channel_views`), kept sparse on the places they hold
    // (round 18), each element summed over the components in their order as the dense composition sums it (a component
    // without the element adds a nought, which leaves the sum's bits; round 17).
    let mut t8 = std::time::Instant::now();
    let views = motion_model::riccati::channel_views(node);
    let mut jumps = Vec::with_capacity(views.len());
    // LIMIT-K round 8 (item 2, ZLC_K8LAB): a channel's places and each element's place in them depend on its
    // components' element lists alone (the model's), not on t or r: kept per thread, checked by content every node,
    // the same sums in the same order (bitwise the same).
    if k8_lab() {
        LABC.with(|cell| {
            let mut cache = cell.borrow_mut();
            let want = views.len().max(cache.len());
            cache.resize_with(want, || None);
            for (ci, ch) in views.iter().enumerate() {
                let fresh = match &cache[ci] {
                    Some(c) => c.parts.len() != ch.parts.len() || c.parts.iter().zip(&ch.parts).any(|(a, p)| a.as_slice() != p.at),
                    None => true,
                };
                if fresh {
                    let at = motion_model::riccati::union(ch.parts.iter().flat_map(|p| p.at.iter().map(|&(b, a)| (b as usize, a as usize))));
                    let idx = ch.parts.iter().map(|p| p.at.iter().map(|&(b, a)| at.binary_search(&(b as usize, a as usize)).expect("a place of the channel") as u32).collect()).collect();
                    cache[ci] = Some(LabChan { parts: ch.parts.iter().map(|p| p.at.to_vec()).collect(), at, idx });
                }
                let c = cache[ci].as_ref().expect("made");
                let len = c.at.len();
                let mut value = vec![C64::ZERO; len];
                let mut gradient = [vec![C64::ZERO; len], vec![C64::ZERO; len], vec![C64::ZERO; len]];
                for (pi, p) in ch.parts.iter().enumerate() {
                    let ph = phases[p.slot];
                    for (e, &k) in c.idx[pi].iter().enumerate() {
                        let k = k as usize;
                        value[k] = value[k].mul_add(ph, p.value[e]);
                        for (i, g) in gradient.iter_mut().enumerate() {
                            g[k] = g[k].mul_add(ph, p.grad[e][i]);
                        }
                    }
                    work += Work((COMPLEX + MOVED) * (4 * p.at.len()) as f64);
                }
                jumps.push(Jump { n, at: c.at.clone(), value, gradient });
            }
        });
    }
    for ch in views.iter().filter(|_| !k8_lab()) {
        let at = motion_model::riccati::union(ch.parts.iter().flat_map(|p| p.at.iter().map(|&(b, a)| (b as usize, a as usize))));
        let mut value = vec![C64::ZERO; at.len()];
        let mut gradient = [vec![C64::ZERO; at.len()], vec![C64::ZERO; at.len()], vec![C64::ZERO; at.len()]];
        for p in &ch.parts {
            let ph = phases[p.slot];
            for (e, &(b, a)) in p.at.iter().enumerate() {
                let k = at.binary_search(&(b as usize, a as usize)).expect("a place of the channel");
                value[k] = value[k].mul_add(ph, p.value[e]);
                for (i, g) in gradient.iter_mut().enumerate() {
                    g[k] = g[k].mul_add(ph, p.grad[e][i]);
                }
            }
            // A multiply-add and the element's read, per element and matrix.
            work += Work((COMPLEX + MOVED) * (4 * p.at.len()) as f64);
        }
        jumps.push(Jump { n, at, value, gradient });
    }
    crate::selk::kernel::m7t(24, &mut t8);
    if let Some(st) = on {
        // The block's flat places, row-major in the block's order.
        let places: Vec<usize> = st.iter().flat_map(|&a| st.iter().map(move |&b| a * n + b)).collect();
        let on_block = |terms: &mut dyn FnMut(usize, &mut Vec<C64>), work: &mut Work| -> Mat {
            let mut out = motion_core::ws::zeros(n, n).into_mat();
            let mut vals = Vec::with_capacity(places.len());
            for (k, ph) in phases.iter().enumerate() {
                terms(k, &mut vals);
                for (&e, x) in places.iter().zip(&vals) {
                    out.data[e] = out.data[e].mul_add(*ph, *x);
                }
            }
            *work += Work((COMPLEX + MOVED) * (phases.len() * places.len()) as f64);
            out
        };
        let decay = on_block(&mut |k, v| {
            let d = node.decay(k);
            v.clear();
            v.extend(places.iter().map(|&e| d[e]));
        }, &mut work);
        crate::selk::kernel::m7t(25, &mut t8);
        let Some(probes) = node.probes() else { return (Lab { n, jumps, force: None, diffusion: None, fast: None, decay }, work) };
        let n2 = n * n;
        let force = [0, 1, 2].map(|a| on_block(&mut |k, v| {
            let f = &probes.force[a][k * n2..(k + 1) * n2];
            v.clear();
            v.extend(places.iter().map(|&e| f[e]));
        }, &mut work));
        let diffusion = [0, 1, 2].map(|a| on_block(&mut |k, v| {
            // `Probes::diffusion(a, a, k)`'s element: emission + gradient.
            let ti = motion_model::tensor_index(a, a);
            let (em, gr) = (&probes.emission[ti][k * n2..(k + 1) * n2], &probes.gradient[ti][k * n2..(k + 1) * n2]);
            v.clear();
            v.extend(places.iter().map(|&e| em[e] + gr[e]));
        }, &mut work));
        crate::selk::kernel::m7t(26, &mut t8);
        return (Lab { n, jumps, force: Some(force), diffusion: Some(diffusion), fast: None, decay }, work);
    }
    let decay = compose(n, phases.iter().enumerate().map(|(k, ph)| (*ph, node.decay(k))), &mut work);
    let Some(probes) = node.probes() else { return (Lab { n, jumps, force: None, diffusion: None, fast: None, decay }, work) };
    let n2 = n * n;
    let slots = phases.len();
    let force = [0, 1, 2].map(|a| compose(n, (0..slots).map(|k| (phases[k], &probes.force[a][k * n2..(k + 1) * n2])), &mut work));
    let mut buffer = Vec::new();
    let diffusion = [0, 1, 2].map(|a| {
        let mut out = motion_core::ws::zeros(n, n).into_mat();
        for (k, ph) in phases.iter().enumerate() {
            probes.diffusion(a, a, k, n, &mut buffer);
            // LIMIT-G round 9 research (ZLC_DLOC=emission|gradient): one part of D_loc alone, for its split.
            match dloc() {
                Some("emission") => {
                    let r = k * n2..(k + 1) * n2;
                    buffer.clear();
                    buffer.extend_from_slice(&probes.emission[a][r]);
                }
                Some("gradient") => {
                    let r = k * n2..(k + 1) * n2;
                    buffer.clear();
                    buffer.extend_from_slice(&probes.gradient[a][r]);
                }
                _ => {}
            }
            for (o, x) in out.data.iter_mut().zip(&buffer) {
                *o = o.mul_add(*ph, *x);
            }
        }
        // Per slot the emission and gradient parts read and summed into the buffer, then multiplied in.
        work += Work((COMPLEX + 3.0 * MOVED) * (slots * n2) as f64);
        out
    });
    (Lab { n, jumps, force: Some(force), diffusion: Some(diffusion), fast: None, decay }, work)
}

/// The jump's mean kick per jump along each axis on ρ, b_a = Im tr(ρL†∂_aL)/tr(ρL†L) (1/µm), and its rate tr(ρL†L)
/// (1/µs) (`17_select.md` §2.3: b_c fixed per class at the node). Work: the products, counted.
pub(crate) fn kick(jump: &Jump, rho: &Mat) -> ([f64; 3], f64, Work) {
    let mut work = Work::default();
    let (lr, w) = jump.mul(None, rho);
    work += w;
    let rate = jump.trace_adjoint(None, &lr, &mut work).re;
    let mut b = [0.0; 3];
    if rate > 0.0 {
        for i in 0..3 {
            let (gr, w) = jump.mul(Some(i), rho);
            work += w;
            // tr(ρL†∂L) = tr(L†·(∂Lρ)) = Σ_ij conj(L_ij)(∂Lρ)_ij.
            let t = jump.trace_adjoint(None, &gr, &mut work);
            b[i] = t.im / rate;
        }
    }
    (b, rate, work)
}


/// LIMIT-G round 9 research (ZLC_FASTK): the explicit model's K_f on the node (the step's `noise::fast_part`), where
/// the node holds an excited state and its force probes; the all-ground model adds none (its absorbed recoil is in its
/// channels' gradients). The Doppler diagonal is left out (a first test).
pub(crate) fn with_fast(lab: &mut Lab, node: &Node, t: f64, blocks: &[Vec<usize>], explicit: bool, p: &[usize], hbar_over_mass: f64) {
    if !explicit || std::env::var("ZLC_FASTK").is_err() {
        return;
    }
    let Some(force) = lab.force.as_ref() else { return };
    // The path's Doppler diagonal K_s·v, as the step adds it (ZLC_FASTK=nodoppler leaves it out).
    let v = node.kappa.map(|k| hbar_over_mass * k);
    let doppler: Vec<f64> = match (std::env::var("ZLC_FASTK").as_deref(), crate::study::waves_of(p)) {
        (Ok("nodoppler"), _) | (_, None) => vec![0.0; lab.n],
        (_, Some(w)) => w.iter().map(|k| k[0] * v[0] + k[1] * v[1] + k[2] * v[2]).collect(),
    };
    match motion_step::study_fast_k(node, blocks, t, force, &doppler) {
        Ok(k) => lab.fast = Some(k),
        Err(e) => {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
                eprintln!("FASTK failed at t {t}: {e}");
            }
        }
    }
}

/// LIMIT-Y2 research (ZLC_YKF, with ZLC_FASTK): K_f read off the node's own fold (the Site's decomposition, sector and
/// fold on P; the dual made once more where the node holds none), not a second decomposition, sector and fold
/// (`motion_step::study_fast_k`). It is the frozen node's K_f: no Doppler diagonal (the Site's generator holds none).
/// ZLC_YKF=reuse takes it; ZLC_YKF=check keeps the old K_f and compares, element-wise over every node: the reused one
/// against `fast_part` with no Doppler diagonal (the same quantity: to its rounding), and `fast_part` with the
/// diagonal against without (the Doppler's part). Falls back to `with_fast` where P is not every ground-like place
/// (the step's slow set) or the dual does not converge.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_fast_reuse(lab: &mut Lab, node: &Node, t: f64, blocks: &[Vec<usize>], sector: &motion_model::riccati::Sector, fold: &motion_model::riccati::Fold, dual: Option<&motion_model::riccati::Dual>, explicit: bool, p: &[usize], hbar_over_mass: f64) {
    use motion_model::riccati;
    if !explicit || std::env::var("ZLC_FASTK").is_err() {
        return;
    }
    let mode = std::env::var("ZLC_YKF").unwrap_or_default();
    let all_ground = sector.ground_like.iter().filter(|&&g| g).count();
    let fallback = |lab: &mut Lab, why: &str| {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
            eprintln!("YKF fallback at t {t}: {why}");
        }
        crate::study::add("=YKF fallback", 0.0, 0.0);
        with_fast(lab, node, t, blocks, explicit, p, hbar_over_mass);
    };
    if fold.p.len() != all_ground && std::env::var("ZLC_YKF_STRICT").is_ok() {
        return fallback(lab, &format!("P {} of {} ground-like places", fold.p.len(), all_ground));
    }
    let Some(force) = lab.force.clone() else { return };
    let __t = std::time::Instant::now();
    let made;
    let dual = match dual {
        Some(d) => d,
        None => match riccati::dual(fold) {
            Ok((d, _)) => {
                made = d;
                &made
            }
            Err(_) => return fallback(lab, "the dual did not converge"),
        },
    };
    let Ok((solve, _)) = riccati::fast_solve(fold, dual) else { return fallback(lab, "the fast solve is singular") };
    let (k, _) = riccati::fast_noise(fold, dual, &solve, &force);
    let reused: [Mat; 3] = k.map(|h| h.0);
    crate::study::add("=YKF reuse (thread s)", 0.0, __t.elapsed().as_secs_f64());
    if mode == "check" {
        let __t = std::time::Instant::now();
        with_fast(lab, node, t, blocks, explicit, p, hbar_over_mass);
        crate::study::add("=YKF old (thread s)", 0.0, __t.elapsed().as_secs_f64());
        let zero = vec![0.0; lab.n];
        if let (Some(old), Ok(still)) = (lab.fast.as_ref(), motion_step::study_fast_k(node, blocks, t, &force, &zero)) {
            let size = |m: &[Mat; 3]| m.iter().flat_map(|x| x.data.iter()).map(|z| z.abs()).fold(0.0f64, f64::max);
            let diff = |a: &[Mat; 3], b: &[Mat; 3]| a.iter().zip(b).flat_map(|(x, y)| x.data.iter().zip(&y.data)).map(|(u, v)| (*u - *v).abs()).fold(0.0f64, f64::max);
            let scale = size(&still);
            crate::study::check("YKF reuse vs fast_part, no Doppler (abs)", diff(&reused, &still), scale);
            crate::study::check("YKF reuse vs fast_part, no Doppler (rel)", diff(&reused, &still) / scale, 1.0);
            crate::study::check("YKF fast_part Doppler vs none (rel)", diff(old, &still) / scale, 1.0);
            eprintln!("YKFNODE {t:.6} n {} P {} of {} reuse-vs-nodop {:.3e} dop-vs-nodop {:.3e} reuse-vs-old {:.3e} scale {:.3e}", lab.n, fold.p.len(), all_ground, diff(&reused, &still) / scale, diff(old, &still) / scale, diff(&reused, old) / scale, scale);
            // The reading's part, tr(K F ρ) − tr(Kρ)tr(Fρ), on the node's own steady state is the caller's: here the
            // operators' sizes alone.
        }
        return;
    }
    lab.fast = Some(reused);
}
