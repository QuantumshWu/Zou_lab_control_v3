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

/// One channel composed at the time t: L_c(t), ∂_iL_c(t).
#[derive(Clone, Debug)]
pub(crate) struct Jump {
    pub value: Mat,
    pub gradient: [Mat; 3],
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
    // The jumps from the node's sparse components (`riccati::channel_views`), each element summed over the components
    // in their order as the dense matrices' composition sums it (a component without the element adds a nought, which
    // leaves the sum's bits): no n × n matrix made per component (round 17).
    let views = motion_model::riccati::channel_views(node);
    let mut jumps = Vec::with_capacity(views.len());
    for ch in &views {
        let mut value = Mat::zeros(n, n);
        let mut gradient = [Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n)];
        for p in &ch.parts {
            let ph = phases[p.slot];
            for (e, &(b, a)) in p.at.iter().enumerate() {
                let k = b as usize * n + a as usize;
                value.data[k] = value.data[k].mul_add(ph, p.value[e]);
                for (i, g) in gradient.iter_mut().enumerate() {
                    g.data[k] = g.data[k].mul_add(ph, p.grad[e][i]);
                }
            }
            // A multiply-add and the element's read, per element and matrix.
            work += Work((COMPLEX + MOVED) * (4 * p.at.len()) as f64);
        }
        jumps.push(Jump { value, gradient });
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
    let (lr, w) = Mat::mul(&jump.value, rho);
    work += w;
    let rate = trace_adjoint(&jump.value, &lr, &mut work).re;
    let mut b = [0.0; 3];
    if rate > 0.0 {
        for i in 0..3 {
            let (gr, w) = Mat::mul(&jump.gradient[i], rho);
            work += w;
            // tr(ρL†∂L) = tr(L†·(∂Lρ)) = Σ_ij conj(L_ij)(∂Lρ)_ij.
            let t = trace_adjoint(&jump.value, &gr, &mut work);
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
