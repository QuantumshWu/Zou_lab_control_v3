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

use super::sector::compose;
use crate::node::Node;
use motion_core::{Mat, Work, COMPLEX, C64, ELEMENTARY};

/// One channel component's amplitude and its derivative along the path, without the phase.
#[derive(Clone, Debug)]
pub(crate) struct Part {
    pub slot: usize,
    pub value: Mat,
    pub grad: Mat,
}

/// A node's derivative raw material (module documentation). n × n matrices, row-major, on the node's states.
#[derive(Clone, Debug)]
pub struct Rates {
    /// The node's time (µs) and the path's velocity there (µm/µs).
    pub t: f64,
    pub velocity: [f64; 3],
    /// Ġ_lab (rad/µs²).
    pub gdot: Mat,
    /// L_c and L̇_c composed at t, in the node's channel order.
    pub l: Vec<Mat>,
    pub ldot: Vec<Mat>,
    /// Per slot: Ω_k, e^{−iΩ_k t}, Ĝ_k, a_k = ∇_vH_k, Γ_k.
    pub(crate) beats: Vec<f64>,
    pub(crate) phases: Vec<C64>,
    pub(crate) g: Vec<Mat>,
    pub(crate) a: Vec<Mat>,
    pub(crate) decay: Vec<Mat>,
    /// Per channel its components.
    pub(crate) parts: Vec<Vec<Part>>,
}

impl Rates {
    /// The Rates of a node at (t, v) (spec 16 §9.3 F2). Owner: "相邻节点交接的导数原料 Rates". Precondition: the node
    /// at the path's point of time t; `velocity` the path's v there. Guarantee: the module documentation's
    /// quantities. Work: per slot and component 3n², per channel two n³ products, counted.
    pub fn of(node: &Node, velocity: [f64; 3], t: f64) -> (Rates, Work) {
        let n = node.dimension();
        let beats: Vec<f64> = node.beats().iter().map(|b| b.value).collect();
        let phases: Vec<C64> = beats.iter().map(|&w| C64::cis(-w * t)).collect();
        let mut work = Work(ELEMENTARY * phases.len() as f64);
        let mut gdot = Mat::zeros(n, n);
        let (mut g, mut a, mut decay) = (Vec::new(), Vec::new(), Vec::new());
        for (k, ph) in phases.iter().enumerate() {
            let rate = C64::new(0.0, -beats[k]);
            let gk = Mat { rows: n, cols: n, data: node.generator(k).to_vec() };
            let mut ak = Mat::zeros(n, n);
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
            decay.push(Mat { rows: n, cols: n, data: node.decay(k).to_vec() });
        }
        let (mut l, mut ldot, mut parts) = (Vec::new(), Vec::new(), Vec::new());
        let half = C64::new(0.0, -0.5);
        for c in &node.channels() {
            let lc = compose(n, c.components.iter().map(|p| (p.slot, &p.value)), &phases, &mut work);
            let mut beat = Mat::zeros(n, n);
            let mut grad = Mat::zeros(n, n);
            let mut kept = Vec::with_capacity(c.components.len());
            for p in &c.components {
                let ph = phases[p.slot];
                let rate = C64::new(0.0, -beats[p.slot]);
                let mut lg = Mat::zeros(n, n);
                for (i, &vi) in velocity.iter().enumerate() {
                    if vi != 0.0 {
                        lg.add_scaled(C64::real(vi), &p.gradient[i]);
                    }
                }
                for idx in 0..n * n {
                    beat.data[idx] = beat.data[idx].mul_add(rate * p.value.data[idx], ph);
                    grad.data[idx] = grad.data[idx].mul_add(lg.data[idx], ph);
                }
                work += Work(5.0 * COMPLEX * (n * n) as f64);
                kept.push(Part { slot: p.slot, value: p.value.clone(), grad: lg });
            }
            // −(i/2)·∇_vΓ into Ġ, from the gradients alone.
            // The channels land on the ground states: their rows below g alone are nonzero.
            let (p1, w1) = ground_adjoint_mul(&grad, &lc);
            let (p2, w2) = ground_adjoint_mul(&lc, &grad);
            work += w1 + w2;
            for idx in 0..n * n {
                gdot.data[idx] = gdot.data[idx].mul_add(half, p1.data[idx] + p2.data[idx]);
            }
            work += beat.add_scaled(C64::ONE, &grad) + Work(COMPLEX * (n * n) as f64);
            l.push(lc);
            ldot.push(beat);
            parts.push(kept);
        }
        (Rates { t, velocity, gdot, l, ldot, beats, phases, g, a, decay, parts }, work)
    }

    /// 𝓛̇†O in the lab basis (n × n), the adjoint derivative of the generator on an observable O (n × n):
    /// i(Ġ†O − O·Ġ) + Σ_c(L̇_c†·O·L_c + L_c†·O·L̇_c) (the step's K_f⁽¹⁾, `14_step.md` §7). Guarantee:
    /// tr(O·L̇ρ) = tr((𝓛̇†O)·ρ) for every ρ, to round-off. Work: 2 + 4 n³ products per channel, counted.
    pub fn adjoint(&self, o: &Mat) -> (Mat, Work) {
        let n = o.rows;
        let (go, w1) = Mat::adjoint_mul(&self.gdot, o);
        let (og, w2) = Mat::mul(o, &self.gdot);
        let mut work = w1 + w2;
        let mut out = Mat::zeros(n, n);
        work += out.add_scaled(C64::I, &go);
        work += out.add_scaled(-C64::I, &og);
        for (l, ld) in self.l.iter().zip(&self.ldot) {
            let (ol, w1) = Mat::mul(o, l);
            let (old, w2) = Mat::mul(o, ld);
            let (a, w3) = Mat::adjoint_mul(ld, &ol);
            let (b, w4) = Mat::adjoint_mul(l, &old);
            work += w1 + w2 + w3 + w4;
            work += out.add_scaled(C64::ONE, &a);
            work += out.add_scaled(C64::ONE, &b);
        }
        (out, work)
    }
}

/// a†·b of two matrices whose rows past the first g = min(`GROUND`, n) are nought (the channels and their derivatives
/// land on the ground states): (n × g)·(g × n). Work: n²·g `COMPLEX`.
fn ground_adjoint_mul(a: &Mat, b: &Mat) -> (Mat, Work) {
    let n = a.rows;
    let g = motion_atom::GROUND.min(n);
    debug_assert!(a.data[g * n..].iter().chain(&b.data[g * n..]).all(|z| *z == C64::ZERO), "rows past the ground states");
    let top = |m: &Mat| Mat { rows: g, cols: n, data: m.data[..g * n].to_vec() };
    Mat::adjoint_mul(&top(a), &top(b))
}
