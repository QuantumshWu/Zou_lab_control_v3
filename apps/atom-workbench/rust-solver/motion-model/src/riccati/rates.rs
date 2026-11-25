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

use super::gemm;
use crate::node::Node;
use motion_core::{Mat, Work, COMPLEX, C64, ELEMENTARY, MOVED};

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
    /// The Rates of a node at (t, v) (spec 16 §9.3 F2). Owner: "相邻节点交接的导数原料 Rates". Precondition: the node
    /// at the path's point of time t; `velocity` the path's v there. Guarantee: the module documentation's
    /// quantities; the channels' on their nonzeros (`ChannelRates`). Work: per slot 5n² `COMPLEX`; per channel the
    /// pattern's reads (one per element of its components' values and gradients) and per component and nonzero
    /// 3·`COMPLEX` + `ELEMENTARY` (v·∇ and the phase products); the decay's −(i/2)(∇_vL†L + L†∇_vL) per row of the
    /// pattern its nonzeros squared, twice -- counted.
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
        let (mut channels, mut parts) = (Vec::new(), Vec::new());
        let half = C64::new(0.0, -0.5);
        for c in node.channels() {
            let mats = c.components.iter().flat_map(|p| std::iter::once(&p.value).chain(p.gradient.iter()));
            let (at, w) = pattern(n, mats);
            work += w;
            let m = at.len();
            let (mut l, mut ldot, mut grad) = (vec![C64::ZERO; m], vec![C64::ZERO; m], vec![C64::ZERO; m]);
            let mut kept = Vec::with_capacity(c.components.len());
            for p in &c.components {
                let ph = phases[p.slot];
                let rate = C64::new(0.0, -beats[p.slot]);
                let value: Vec<C64> = at.iter().map(|&(i, k)| p.value[(i, k)]).collect();
                let mut lg = vec![C64::ZERO; m];
                for (i, &vi) in velocity.iter().enumerate() {
                    if vi != 0.0 && p.gradient[i].rows == n {
                        for (z, &(r, k)) in lg.iter_mut().zip(&at) {
                            *z = *z + p.gradient[i][(r, k)].scale(vi);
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

    /// 𝓛̇†O in the lab basis (n × n), the adjoint derivative of the generator on an observable O (n × n):
    /// i(Ġ†O − O·Ġ) + Σ_c(L̇_c†·O·L_c + L_c†·O·L̇_c) (the step's K_f⁽¹⁾, `14_step.md` §7). Guarantee:
    /// tr(O·L̇ρ) = tr((𝓛̇†O)·ρ) for every ρ, to round-off. Work: two n³ products for Ġ; per channel and half, P = O·L
    /// (n per nonzero) and L̇†·P (n per nonzero), `COMPLEX`, counted (the coordinator's ruling, round 14).
    pub fn adjoint(&self, o: &Mat) -> (Mat, Work) {
        let n = o.rows;
        let (go, w1) = gemm::adjoint_mul(&self.gdot, o);
        let (og, w2) = gemm::mul(o, &self.gdot);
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

/// The nonzero places of the n × n matrices `mats` together (their union), row-major ascending; matrices of another
/// size (an absent gradient) are skipped. Work: one per element read.
pub(crate) fn pattern<'a>(n: usize, mats: impl Iterator<Item = &'a Mat>) -> (Vec<(usize, usize)>, Work) {
    let mut seen = vec![false; n * n];
    let mut read = 0usize;
    for m in mats {
        if m.rows != n || m.cols != n {
            continue;
        }
        for (s, z) in seen.iter_mut().zip(&m.data) {
            *s |= *z != C64::ZERO;
        }
        read += n * n;
    }
    let at = (0..n * n).filter(|&e| seen[e]).map(|e| (e / n, e % n)).collect();
    (at, Work(read as f64))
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
