//! The sector, its dressed basis and its change of coordinates (spec `16_refold_paths.md` §2), the one place they are
//! made (the coordinator, 2026-11-24): the selection and the step's fast part read them from here.
//!
//! **Beats** (the crate's convention): a node's generator and channels at time t compose their beat slots as
//! Ĝ(t) = Σ_k Ĝ_k·e^{−iΩ_k t}, L_c(t) = Σ_k L_c⁽ᵏ⁾·e^{−iΩ_k t} (the fold's sign, H⁽ᶜ⁾e^{−if_c t}); ∂ₜ gives −iΩ_k.
//!
//! **The Liouvillian**: Lρ = Aρ + ρA† + Σ_c L_cρL_c†, A = −i(Ĝ − c_g), c_g the real mean of the ground diagonals
//! (`blocks::ground_centre`), which cancels exactly in Aρ + ρA† and in μ. In the dressed coordinate ρ̂ = WρW†:
//! - A's part is diagonal, μ_(ab) = ν_a + ν_b*, ν = −i(λ + shift − c_g), λ the block values of `BlockEig` taken against
//!   its shift (exactly −iλ after `refine_ground`, whose shift is c_g);
//! - the refill lands on the bare ground pairs (i, j), i, j < `GROUND` (r = g² of them, row-major in (i, j)):
//!   C (r × d), C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*, takes ρ̂ to the landed ground block; B (d × r),
//!   B_(ab),(ij) = W_ai·W_bj*, takes it to the dressed places -- a Kronecker form of W's ground columns, stored dense.

use super::{Basis, Sector};
use crate::blocks::{ground_centre, ground_like_of, ground_locals, BlockEig};
use crate::node::Node;
use motion_atom::GROUND;
use motion_core::{Mat, Work, COMPLEX, C64, ELEMENTARY, MOVED};
use std::sync::Arc;

impl Sector {
    /// The sector of a node's states in its dressed basis (spec §2). Precondition: `eig` the node's block
    /// decomposition, refined for the reference. Guarantee: L̂ = diag(μ) + B·C with c_g cancelled exactly. Work: the
    /// basis change of the channels, counted.
    ///
    /// The generator is the node's at time t: the beat slots composed, Ĝ(t) = Σ_k Ĝ_k e^{−iΩ_k t} (Ω_k the node's
    /// `beats()`, the rest slot k = 0 at Ω₀ = 0), its channels likewise (the crate's convention, module
    /// documentation; on scenes with beats the nodes are laid by the beat, each one a static node, spec §9).
    /// Precondition also: every channel lands on the ground states (rows of node states < `GROUND` alone); `Err`
    /// otherwise, and where the blocks do not number the node's n states.
    pub fn of(node: &Node, eig: &BlockEig, t: f64) -> Result<(Sector, Work), String> {
        let n = node.dimension();
        let phases: Vec<C64> = node.beats().iter().map(|&w| C64::cis(-w * t)).collect();
        let mut work = Work(ELEMENTARY * phases.len() as f64);
        let mut g = Mat::zeros(n, n);
        for (k, ph) in phases.iter().enumerate() {
            for (e, x) in g.data.iter_mut().zip(node.generator(k)) {
                *e = e.mul_add(*x, *ph);
            }
        }
        work += Work(COMPLEX * (phases.len() * n * n) as f64);
        let channels: Vec<Mat> = node.channels().iter().map(|c| compose(n, c.components.iter().map(|p| (p.slot, &p.value)), &phases, &mut work)).collect();
        let (sector, w) = Sector::build(&g, &channels, eig, t)?;
        Ok((sector, work + w))
    }

    /// The sector of the generator `g` (n × n, at time t) and the channels' values `channels` on the dressed basis
    /// `eig` (`of`, the composition done). Crate-internal: the tests' entry with hand-made matrices.
    pub(crate) fn build(g: &Mat, channels: &[Mat], eig: &BlockEig, t: f64) -> Result<(Sector, Work), String> {
        let n = g.rows;
        let mut work = Work::default();
        // The dressed states, block after block: label a ↦ (block, local place), and V, W on the node's states.
        let mut labels: Vec<(usize, usize)> = Vec::with_capacity(n);
        for (k, block) in eig.eig.blocks.iter().enumerate() {
            for l in 0..block.len() {
                labels.push((k, l));
            }
        }
        if labels.len() != n {
            return Err(format!("the blocks number {} dressed states, the node {n}", labels.len()));
        }
        let mut v = Mat::zeros(n, n);
        let mut w = Mat::zeros(n, n);
        let mut values = Vec::with_capacity(n);
        let mut like = Vec::with_capacity(n);
        let mut base = 0;
        for (k, block) in eig.eig.blocks.iter().enumerate() {
            let e = &eig.eig.eigs[k];
            for (li, &i) in block.iter().enumerate() {
                if i >= n {
                    return Err(format!("block {k} holds state {i} of a node of {n}"));
                }
                for la in 0..block.len() {
                    v[(i, base + la)] = e.right[(li, la)];
                    w[(base + la, i)] = e.left[(la, li)];
                }
            }
            values.extend_from_slice(&e.values);
            like.extend(ground_like_of(e, &ground_locals(block)));
            base += block.len();
        }
        work += Work(2.0 * MOVED * (n * n) as f64);
        // ν = −i(λ + shift − c_g).
        let moved = eig.shift - ground_centre(g);
        let nu: Vec<C64> = values
            .iter()
            .map(|&l| {
                let z = if moved == 0.0 { l } else { l + C64::real(moved) };
                C64::new(z.im, -z.re)
            })
            .collect();
        let d = n * n;
        let mut pairs = Vec::with_capacity(d);
        let mut mu = Vec::with_capacity(d);
        let mut ground_like = Vec::with_capacity(d);
        for a in 0..n {
            for b in 0..n {
                pairs.push((a, b));
                mu.push(nu[a] + nu[b].conj());
                ground_like.push(like[a] && like[b]);
            }
        }
        work += Work(MOVED * 3.0 * d as f64);
        // Every channel lands on the ground states.
        let ng = GROUND.min(n);
        for (c, l) in channels.iter().enumerate() {
            for i in ng..n {
                if (0..n).any(|j| l[(i, j)] != C64::ZERO) {
                    return Err(format!("channel {c} lands on state {i}, not a ground state"));
                }
            }
        }
        let r = ng * ng;
        // B (d × r): B_(ab),(ij) = W_ai·W_bj*.
        let mut bm = Mat::zeros(d, r);
        for a in 0..n {
            for b in 0..n {
                for i in 0..ng {
                    let wa = w[(a, i)];
                    if wa == C64::ZERO {
                        continue;
                    }
                    for j in 0..ng {
                        bm[(a * n + b, i * ng + j)] = wa * w[(b, j)].conj();
                    }
                }
            }
        }
        work += Work(COMPLEX * (d * r) as f64);
        // C (r × d): C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*.
        let mut cm = Mat::zeros(r, d);
        for l in channels {
            let (m, wk) = Mat::mul(l, &v);
            work += wk;
            for i in 0..ng {
                for j in 0..ng {
                    let row = i * ng + j;
                    for a in 0..n {
                        let ma = m[(i, a)];
                        if ma == C64::ZERO {
                            continue;
                        }
                        for b in 0..n {
                            let at = (row, a * n + b);
                            cm[at] = cm[at].mul_add(ma, m[(j, b)].conj());
                        }
                    }
                }
            }
            work += Work(COMPLEX * (r * d) as f64);
        }
        let basis = Arc::new(Basis { n, v, w, pairs });
        Ok((Sector { dimension: d, mu, b: bm, c: cm, ground_like, basis, t }, work))
    }

    /// The pairs (a, b) of dressed-state indices in place order (row-major: place a·n + b). Work: none.
    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.basis.pairs
    }

    /// The dressed coordinate ρ̂ = WρW† of a lab density ρ (n × n, the node's states), in place order. Guarantee:
    /// `unembed(embed(ρ))` = ρ to n·u·κ₂(V)². Work: two n × n × n products.
    pub fn embed(&self, rho: &Mat) -> (Vec<C64>, Work) {
        let (wr, w1) = Mat::mul(&self.basis.w, rho);
        let (out, w2) = Mat::mul(&wr, &self.basis.w.adjoint());
        (out.data, w1 + w2 + Work(MOVED * (self.basis.n * self.basis.n) as f64))
    }

    /// The lab density ρ = Vρ̂V† (n × n) of a dressed coordinate ρ̂ (d, place order). Work: two n × n × n products.
    pub fn unembed(&self, v: &[C64]) -> (Mat, Work) {
        let n = self.basis.n;
        let sigma = Mat { rows: n, cols: n, data: v.to_vec() };
        let (vs, w1) = Mat::mul(&self.basis.v, &sigma);
        let (out, w2) = Mat::mul(&vs, &self.basis.v.adjoint());
        (out, w1 + w2 + Work(2.0 * MOVED * (n * n) as f64))
    }

    /// The row vector f (d, place order) of the reading tr(Oρ) on the dressed coordinate: tr(Oρ) = Σ_(ab) f_(ab) ρ̂_(ab),
    /// f_(ab) = (V†OV)_ba. The trace is the reading of O = I. Used for the shown rows, the force and the channels'
    /// second moments. Work: two n × n × n products.
    pub fn functional(&self, o: &Mat) -> (Vec<C64>, Work) {
        super::functional_of(&self.basis, o)
    }

    /// The lab operator O (n × n) of a row vector f (d, place order) on the dressed coordinate, the inverse of
    /// `functional`: tr(Oρ) = Σ_(ab) f_(ab)ρ̂_(ab) for every ρ, O = W†·f̃ᵀ·W with f̃_ab = f_(ab). Guarantee:
    /// `functional(operator(f))` = f and `operator(functional(O))` = O to n·u·κ₂(V)². Work: two n × n × n products.
    pub fn operator(&self, f: &[C64]) -> (Mat, Work) {
        super::operator_of(&self.basis, f)
    }

    /// L̂̇ = ∂ₜL̂ + v·∇L̂ at the time t the sector was made at (d × d, place order, dense), in this sector's dressed
    /// basis: ∂ₜ by each beat slot's −iΩ_k (generator and channels), ∇ by the node's gradients ∂_iH_eff (per slot)
    /// and its channels' gradients ∂_iL_c⁽ᵏ⁾ -- the decay's v·∇Γ = Σ_c(v·∇L_c†L_c + L_c†v·∇L_c), the refill's
    /// L̇_cρL_c† + L_cρL̇_c†, L_c and L̇_c composed at t. `velocity` (µm/µs) the path's v. Precondition: the sector made
    /// of this node and `eig` at its t. Guarantee: L̂̇ρ̂ = W(L̇ρ)W† for every ρ, to round-off of the products. Work:
    /// the products, n⁴ `COMPLEX` per channel and two for A's part.
    pub fn derivative(&self, node: &Node, eig: &BlockEig, velocity: [f64; 3]) -> (Mat, Work) {
        let n = self.basis.n;
        debug_assert_eq!(eig.eig.blocks.iter().map(|b| b.len()).sum::<usize>(), n, "the sector's own decomposition");
        let t = self.t;
        let beats = node.beats();
        let phases: Vec<C64> = beats.iter().map(|&w| C64::cis(-w * t)).collect();
        let mut work = Work(ELEMENTARY * phases.len() as f64);
        // Ġ without the decay's gradient: Σ_k e^{−iΩ_k t}(−iΩ_k Ĝ_k + v·∇H_k).
        let mut gdot = Mat::zeros(n, n);
        for (k, ph) in phases.iter().enumerate() {
            let rate = C64::new(0.0, -beats[k]);
            let gk = node.generator(k);
            for idx in 0..n * n {
                let mut x = rate * gk[idx];
                for (i, &vi) in velocity.iter().enumerate() {
                    x = x + node.gradient(i, k)[idx].scale(vi);
                }
                gdot.data[idx] = gdot.data[idx].mul_add(x, *ph);
            }
        }
        work += Work((3.0 * COMPLEX) * (phases.len() * n * n) as f64);
        // The channels and their derivatives at t.
        let mut lc = Vec::new();
        let mut ldot = Vec::new();
        for c in node.channels() {
            lc.push(compose(n, c.components.iter().map(|p| (p.slot, &p.value)), &phases, &mut work));
            let mut d = Mat::zeros(n, n);
            for p in &c.components {
                let ph = phases[p.slot];
                let rate = C64::new(0.0, -beats[p.slot]);
                for idx in 0..n * n {
                    let mut x = rate * p.value.data[idx];
                    for (i, &vi) in velocity.iter().enumerate() {
                        x = x + p.gradient[i].data[idx].scale(vi);
                    }
                    d.data[idx] = d.data[idx].mul_add(x, ph);
                }
            }
            work += Work(3.0 * COMPLEX * (c.components.len() * n * n) as f64);
            ldot.push(d);
        }
        // −(i/2)·v·∇Γ into Ġ.
        let half = C64::new(0.0, -0.5);
        for (l, d) in lc.iter().zip(&ldot) {
            let (p1, w1) = Mat::adjoint_mul(d, l);
            let (p2, w2) = Mat::adjoint_mul(l, d);
            work += w1 + w2;
            for idx in 0..n * n {
                gdot.data[idx] = gdot.data[idx].mul_add(half, p1.data[idx] + p2.data[idx]);
            }
            work += Work(COMPLEX * (n * n) as f64);
        }
        // Â = W(−iĠ)V; N_c = W L_c V, Ṅ_c = W L̇_c V.
        let dress = |m: &Mat, work: &mut Work| -> Mat {
            let (wm, w1) = Mat::mul(&self.basis.w, m);
            let (out, w2) = Mat::mul(&wm, &self.basis.v);
            *work += w1 + w2;
            out
        };
        let mut ahat = dress(&gdot, &mut work);
        for z in ahat.data.iter_mut() {
            *z = C64::new(z.im, -z.re);
        }
        let d = n * n;
        let mut out = Mat::zeros(d, d);
        for a in 0..n {
            for b in 0..n {
                let row = a * n + b;
                for a2 in 0..n {
                    let x = ahat[(a, a2)];
                    out[(row, a2 * n + b)] = out[(row, a2 * n + b)] + x;
                }
                for b2 in 0..n {
                    let x = ahat[(b, b2)].conj();
                    out[(row, a * n + b2)] = out[(row, a * n + b2)] + x;
                }
            }
        }
        work += Work(2.0 * MOVED * (d * n) as f64);
        for (l, ld) in lc.iter().zip(&ldot) {
            let nn = dress(l, &mut work);
            let nd = dress(ld, &mut work);
            for a in 0..n {
                for b in 0..n {
                    let row = a * n + b;
                    for a2 in 0..n {
                        let (x1, x2) = (nd[(a, a2)], nn[(a, a2)]);
                        for b2 in 0..n {
                            let at = (row, a2 * n + b2);
                            out[at] = out[at].mul_add(x1, nn[(b, b2)].conj()).mul_add(x2, nd[(b, b2)].conj());
                        }
                    }
                }
            }
            work += Work(2.0 * COMPLEX * (d * d) as f64);
        }
        (out, work)
    }
}

/// A channel at time t: Σ_k L_c⁽ᵏ⁾e^{−iΩ_k t} of its components (slot, value). Work: n² `COMPLEX` a component.
fn compose<'a>(n: usize, parts: impl Iterator<Item = (usize, &'a Mat)>, phases: &[C64], work: &mut Work) -> Mat {
    let mut m = Mat::zeros(n, n);
    for (slot, value) in parts {
        let ph = phases[slot];
        for (e, x) in m.data.iter_mut().zip(&value.data) {
            *e = e.mul_add(*x, ph);
        }
        *work += Work(COMPLEX * (n * n) as f64);
    }
    m
}
