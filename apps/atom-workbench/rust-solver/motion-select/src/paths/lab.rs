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
struct Sums {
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
    /// Γ(t) = Σ_c L_c†L_c composed (1/µs): the photon rate tr(Γρ).
    pub decay: Mat,
}

/// e^{−iΩt} of a beat value Ω (rad/µs) at t (µs).
fn phase(omega: f64, t: f64) -> C64 {
    if omega == 0.0 {
        C64::ONE
    } else {
        C64::cis(-omega * t)
    }
}

/// Σ_k c_k·M_k into one matrix. Work: n² `COMPLEX` per term.
fn compose<'a>(n: usize, terms: impl Iterator<Item = (C64, &'a [C64])>, work: &mut Work) -> Mat {
    let mut out = Mat::zeros(n, n);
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
pub(crate) fn at(node: &Node, t: f64) -> (Lab, Work) {
    let n = node.dimension();
    let mut work = Work::default();
    let phases: Vec<C64> = node.beats().iter().map(|b| phase(b.value, t)).collect();
    // The jumps from the node's sparse components (`riccati::channel_views`), kept sparse on the places they hold
    // (round 18), each element summed over the components in their order as the dense composition sums it (a component
    // without the element adds a nought, which leaves the sum's bits; round 17).
    let views = motion_model::riccati::channel_views(node);
    let mut jumps = Vec::with_capacity(views.len());
    for ch in &views {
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
    let decay = compose(n, phases.iter().enumerate().map(|(k, ph)| (*ph, node.decay(k))), &mut work);
    let Some(probes) = node.probes() else { return (Lab { n, jumps, force: None, diffusion: None, decay }, work) };
    let n2 = n * n;
    let slots = phases.len();
    let force = [0, 1, 2].map(|a| compose(n, (0..slots).map(|k| (phases[k], &probes.force[a][k * n2..(k + 1) * n2])), &mut work));
    let mut buffer = Vec::new();
    let diffusion = [0, 1, 2].map(|a| {
        let mut out = Mat::zeros(n, n);
        for (k, ph) in phases.iter().enumerate() {
            probes.diffusion(a, a, k, n, &mut buffer);
            for (o, x) in out.data.iter_mut().zip(&buffer) {
                *o = o.mul_add(*ph, *x);
            }
        }
        // Per slot the emission and gradient parts read and summed into the buffer, then multiplied in.
        work += Work((COMPLEX + 3.0 * MOVED) * (slots * n2) as f64);
        out
    });
    (Lab { n, jumps, force: Some(force), diffusion: Some(diffusion), decay }, work)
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

/// tr(A†B) = Σ conj(a)·b. Work: n·m `COMPLEX`.
pub(crate) fn trace_adjoint(a: &Mat, b: &Mat, work: &mut Work) -> C64 {
    let mut s = C64::ZERO;
    for (x, y) in a.data.iter().zip(&b.data) {
        s = s.mul_add(x.conj(), *y);
    }
    *work += Work(COMPLEX * a.data.len() as f64);
    s
}
