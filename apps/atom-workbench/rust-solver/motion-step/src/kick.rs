//! The kick (spec `14_step.md` §4; owner of "冲量", `20_ownership.md` §1): the step's momentum change from the
//! Ehrenfest force on the internal state along the step, less the reference force the flow A already carries:
//!
//! Δκ = −Σ_{k,j} Re tr(∇G_k⁽ʲ⁾·S_{k,j}) + τ·∇V_ref(r_h),  S_{k,j} = Σ_points w·τ·ℓ_j(s)·e^{−iΩ_k t_m}e^{−iν_kτs}·ρ(s),
//!
//! ρ = xx†/‖x‖² on the propagation's quadrature points (every segment of the step, jumps included), ∇G_k⁽ʲ⁾ node j's
//! gradient on slot k, ℓ_j the three nodes' Lagrange polynomials (one node: ℓ = 1). The tones are weighted by their exact
//! phases on the points: the spec's split into the mean state's shear −Σ τ·sinc(Ω_kτ/2)·Re tr(G_k ρ̄) and the change
//! Σ_j Re tr(Ĝ(s_j)Q_j) is the same sum regrouped about ρ̄; summed directly it is exact on the quadrature (`Sums`, the
//! tones' cos and sin sums in one complex sum). The path's momentum is predicted from the force on the step's start
//! state at the middle node (`step.rs`).

use motion_core::{Mat, Vec3, Work, C64, COMPLEX, MOVED};

/// The decomposition's blocks as the sums and forms read them (AUDIT2_FINAL E15): per state its block's states,
/// ascending, and the elements q·n + p of the pairs within a block, ascending. Every generator form, its decay and its
/// gradients has no element between the blocks (`Picture::new`'s precondition), so a form or a trace against one is
/// summed on these alone -- in the dense order, each skipped term an exact zero: the same bits.
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Pattern {
    pub n: usize,
    pub members: Vec<Vec<usize>>,
    pub pairs: Vec<usize>,
}

impl Pattern {
    /// The pattern of `blocks`, a partition of the n states. Work: none counted (set-up).
    pub fn of(blocks: &[Vec<usize>], n: usize) -> Pattern {
        let mut members = vec![Vec::new(); n];
        for b in blocks {
            let mut sorted = b.clone();
            sorted.sort_unstable();
            for &p in b {
                members[p] = sorted.clone();
            }
        }
        let pairs = (0..n).flat_map(|q| members[q].iter().map(move |&p| q * n + p).collect::<Vec<_>>()).collect();
        Pattern { n, members, pairs }
    }

    /// x†Mx for an n × n row-major M with no element between the blocks. Work: a `COMPLEX` a pair and n.
    pub fn form(&self, m: &[C64], x: &[C64]) -> C64 {
        let n = x.len();
        let mut s = C64::ZERO;
        for p in 0..n {
            let mut row = C64::ZERO;
            for &q in &self.members[p] {
                row = row.mul_add(m[p * n + q], x[q]);
            }
            s = s.mul_add(x[p].conj(), row);
        }
        s
    }
}

/// The weighted state sums S_{k,j} (spec §4): per (slot, node) one n × n complex matrix, on the pattern's pairs (nought
/// between the blocks).
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Sums {
    pub slots: usize,
    pub nodes: usize,
    /// S_{k,j} at index k·nodes + j, n × n, S_qp = Σ c·x_q x_p*/‖x‖².
    pub sums: Vec<Mat>,
    /// `add`'s scratch for ρ (n × n), reused point after point.
    rho: Vec<C64>,
    /// The pairs within a block (`Pattern::pairs`).
    pairs: Vec<usize>,
}

impl Sums {
    /// Zero sums on the pattern's pairs. Work: `MOVED` per element.
    pub fn new(slots: usize, nodes: usize, pattern: &Pattern) -> (Sums, Work) {
        let n = pattern.n;
        let sums = (0..slots * nodes).map(|_| Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] }).collect();
        (Sums { slots, nodes, sums, rho: vec![C64::ZERO; n * n], pairs: pattern.pairs.clone() }, Work(MOVED * (slots * nodes * n * n) as f64))
    }

    /// The sums back to zero, their storage kept (a panel's sums reused panel after panel). Work: `MOVED` per element.
    pub fn clear(&mut self) -> Work {
        let mut count = 0usize;
        for s in &mut self.sums {
            s.data.fill(C64::ZERO);
            count += s.data.len();
        }
        Work(MOVED * count as f64)
    }

    /// Adds c·a·b† to S_{slot,node} (the cut's pair (g, q): a = x̂_g, b = x̂_q). Work: n² `COMPLEX`.
    pub fn add_outer(&mut self, slot: usize, node: usize, c: C64, a: &[C64], b: &[C64]) -> Work {
        let n = a.len();
        let s = &mut self.sums[slot * self.nodes + node];
        for i in 0..n {
            let ci = c * a[i];
            for j in 0..n {
                s.data[i * n + j] = s.data[i * n + j].mul_add(ci, b[j].conj());
            }
        }
        Work(COMPLEX * (n * n + n) as f64)
    }

    /// Adds another set of sums of the same shape (a panel taken after its law was read). Work: `MOVED` per element.
    pub fn merge(&mut self, other: &Sums) -> Work {
        let mut count = 0usize;
        for (s, o) in self.sums.iter_mut().zip(&other.sums) {
            for (e, x) in s.data.iter_mut().zip(&o.data) {
                *e += *x;
            }
            count += o.data.len();
        }
        Work(MOVED * count as f64)
    }

    /// Adds one quadrature point: the weight w·τ (µs), the Lagrange values ℓ_j(s), the slots' phases at s and x.
    /// Work: a `COMPLEX` a pair for ρ, and one a pair per (slot, node).
    pub fn add(&mut self, weight: f64, lagrange: &[f64], phases: &[C64], x: &[C64]) -> Work {
        let n = x.len();
        let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let scale = weight / norm;
        let rho = &mut self.rho;
        rho.resize(n * n, C64::ZERO);
        for &e in &self.pairs {
            let (q, p) = (e / n, e % n);
            rho[e] = (x[q] * x[p].conj()).scale(scale);
        }
        for k in 0..self.slots {
            for j in 0..self.nodes {
                let c = phases[k].scale(lagrange[j]);
                if c == C64::ZERO {
                    continue;
                }
                let s = &mut self.sums[k * self.nodes + j];
                for &e in &self.pairs {
                    s.data[e] = s.data[e].mul_add(c, rho[e]);
                }
            }
        }
        Work(COMPLEX * ((1 + self.slots * self.nodes) * self.pairs.len()) as f64 + 3.0 * n as f64)
    }
}

/// The step's kick Δκ (1/µm) (spec §4). Owner: "冲量". Precondition: `sums` over the step's quadrature;
/// `gradient(i, k, j)` node j's ∂_i H_eff on slot k (n × n row-major); `reference_gradient` ∇V_ref(r_h); τ the step.
/// Guarantee: −Σ Re tr(∇G·S) + τ∇V_ref, exact on the quadrature. Work: per axis, slot and node n² `COMPLEX`.
pub(crate) fn kick<'a>(sums: &Sums, gradient: &dyn Fn(usize, usize, usize) -> &'a [C64], reference_gradient: &Vec3, tau: f64) -> (Vec3, Work) {
    let mut out = [0.0; 3];
    let mut work = 0.0;
    for (i, o) in out.iter_mut().enumerate() {
        let mut force = 0.0;
        for k in 0..sums.slots {
            for j in 0..sums.nodes {
                let s = &sums.sums[k * sums.nodes + j];
                let n = s.rows;
                let g = gradient(i, k, j);
                // Re tr(G·S) = Re Σ_pq G_pq S_qp.
                let mut tr = 0.0;
                for p in 0..n {
                    for q in 0..n {
                        let (a, b) = (g[p * n + q], s.data[q * n + p]);
                        tr += a.re * b.re - a.im * b.im;
                    }
                }
                force += tr;
                work += 2.0 * (n * n) as f64;
            }
        }
        *o = -force + tau * reference_gradient[i];
    }
    (out, Work(work + 6.0))
}

#[cfg(test)]
mod tests;
