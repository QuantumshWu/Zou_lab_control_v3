//! A node's lab operators at one time, as the selection reads them (spec `16_refold_paths.md` §9; `17_select.md`
//! §2.3). The node gives every operator per beat slot (`motion_model::Node`); this composes the slots at the time t
//! by the crate-wide convention O(t) = Σ_k O⁽ᵏ⁾·e^{−iΩ_k t} and forms the readings' operators:
//!
//! - the force probe F_tot,i = −∂_iH_eff − (i/2)Σ_c(L_c†∂_iL_c − ∂_iL_c†L_c) (1/µm/µs, a κ̇), the Ehrenfest force with
//!   the scattered light's absorbed momentum (`17_select.md` §2.3);
//! - the local diffusion D_loc,a (1/µm²/µs, E[(dκ_a)²]/dt = 2D): the channels' second moment ½Σ_c ∂_aL_c†∂_aL_c
//!   (`14_step.md` §7) and the emission recoil ½k_c²·(2 − δ_{a,b})/5·L_c†L_c of a channel on emission axis b (the
//!   dipole pattern's ⟨n_a²⟩, `Class::wave_number` the recoil, `14_step.md` §6);
//! - the shown rows' operators lift†·e_s·e_s†·lift (`Node::lift`).
//!
//! Nothing here judges; the operators are the node's, composed. Every product is counted.

use motion_core::{Mat, Work, C64, COMPLEX};
use motion_model::{Class, Node};

/// One channel composed at the time t: L_c(t), ∂_iL_c(t), its class and emission axis.
#[derive(Clone, Debug)]
pub(crate) struct Jump {
    pub class: usize,
    pub axis: usize,
    pub value: Mat,
    pub gradient: [Mat; 3],
}

/// A node's operators at t (n × n each, the node's states).
#[derive(Clone, Debug)]
pub(crate) struct Lab {
    pub n: usize,
    /// The jumps at t.
    pub jumps: Vec<Jump>,
    /// F_tot,i (1/µm/µs).
    pub force: [Mat; 3],
    /// The local diffusion's operator per axis (1/µm²/µs).
    pub diffusion: [Mat; 3],
}

/// e^{−iΩt} of a beat value Ω (rad/µs) at t (µs).
fn phase(omega: f64, t: f64) -> C64 {
    if omega == 0.0 {
        C64::ONE
    } else {
        C64::cis(-omega * t)
    }
}

/// A flat n × n slice as a `Mat`.
pub(crate) fn mat_of(n: usize, data: &[C64]) -> Mat {
    Mat { rows: n, cols: n, data: data.to_vec() }
}

/// Σ_k c_k·M_k into one matrix. Work: n² `COMPLEX` per term.
fn compose<'a>(n: usize, terms: impl Iterator<Item = (C64, &'a [C64])>, work: &mut Work) -> Mat {
    let mut out = Mat::zeros(n, n);
    for (c, m) in terms {
        for (o, x) in out.data.iter_mut().zip(m) {
            *o = o.mul_add(c, *x);
        }
        *work += Work(COMPLEX * (n * n) as f64);
    }
    out
}

/// The node's operators at t (see the module's text). Work: the compositions and the products, counted.
pub(crate) fn at(node: &Node, classes: &[Class], t: f64) -> (Lab, Work) {
    let n = node.dimension();
    let mut work = Work::default();
    let beats = node.beats();
    let mut jumps = Vec::with_capacity(node.channels().len());
    for ch in node.channels() {
        let value = compose(n, ch.components.iter().map(|p| (phase(beats[p.slot], t), &p.value.data[..])), &mut work);
        let gradient = [0, 1, 2].map(|i| {
            compose(n, ch.components.iter().map(|p| (phase(beats[p.slot], t), &p.gradient[i].data[..])), &mut work)
        });
        jumps.push(Jump { class: ch.class, axis: ch.axis, value, gradient });
    }
    let mut force = [0, 1, 2].map(|i| {
        compose(n, beats.iter().enumerate().map(|(k, &w)| (phase(w, t), node.gradient(i, k))), &mut work)
    });
    for f in force.iter_mut() {
        for x in f.data.iter_mut() {
            *x = -*x;
        }
    }
    let half_i = C64::new(0.0, -0.5);
    let mut diffusion = [Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n)];
    for j in &jumps {
        let k = classes.get(j.class).map(|c| c.wave_number).unwrap_or(0.0);
        let (rate, w) = Mat::adjoint_mul(&j.value, &j.value);
        work += w;
        for i in 0..3 {
            // −(i/2)(L†∂L − ∂L†L): the absorbed momentum.
            let (a, w1) = Mat::adjoint_mul(&j.value, &j.gradient[i]);
            let (b, w2) = Mat::adjoint_mul(&j.gradient[i], &j.value);
            work += w1 + w2;
            for ((f, x), y) in force[i].data.iter_mut().zip(&a.data).zip(&b.data) {
                *f = f.mul_add(half_i, *x - *y);
            }
            // ½∂L†∂L and the emission recoil ½k²(2 − δ)/5·L†L.
            let (s, w3) = Mat::adjoint_mul(&j.gradient[i], &j.gradient[i]);
            work += w3;
            let recoil = 0.5 * k * k * if i == j.axis { 1.0 } else { 2.0 } / 5.0;
            for ((d, x), r) in diffusion[i].data.iter_mut().zip(&s.data).zip(&rate.data) {
                *d = *d + x.scale(0.5) + r.scale(recoil);
            }
            work += Work(4.0 * COMPLEX * (n * n) as f64);
        }
    }
    (Lab { n, jumps, force, diffusion }, work)
}

/// The shown row s's operator lift†·e_s·e_s†·lift (n × n), its reading tr(Oρ) = (lift·ρ·lift†)_ss. Work: n²
/// `COMPLEX`.
pub(crate) fn row(lift: &Mat, s: usize) -> (Mat, Work) {
    let n = lift.cols;
    let mut o = Mat::zeros(n, n);
    for a in 0..n {
        let la = lift[(s, a)].conj();
        for b in 0..n {
            o[(a, b)] = la * lift[(s, b)];
        }
    }
    (o, Work(COMPLEX * (n * n) as f64))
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
