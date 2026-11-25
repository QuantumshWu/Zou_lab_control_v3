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
//! - the sector is the diagonal pairs (X, X) of the blocks holding a ground state closed under the jumps (the
//!   prototype's, S §11), d = Σ b_X·b_Y over its member block pairs; its places the member pairs in order, each
//!   row-major in its dressed states;
//! - the refill lands on the sector's bare ground pairs (i, j), i, j < `GROUND` (r of them, in (i, j) order):
//!   C (r × d), C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*, takes ρ̂ to the landed ground block, made pair by pair;
//!   B (d × r), B_(ab),(ij) = W_ai·W_bj*, takes it to the dressed places -- the Kronecker form of W's ground columns,
//!   never stored dense (`kron.rs`).

use super::rates::Rates;
use super::{Basis, Sector, Spectrum};
use crate::blocks::{ground_centre, ground_like_of, ground_locals, BlockEig};
use crate::node::Node;
use motion_atom::GROUND;
use motion_core::{Mat, Work, COMPLEX, C64, ELEMENTARY, MOVED};
use std::sync::Arc;

impl Sector {
    /// The sector of a node's states in its dressed basis (spec §2): its μ part (`spectrum`), then C on it.
    /// Precondition: `eig` the node's block decomposition, refined for the reference. Guarantee: L̂ = diag(μ) + B·C
    /// with c_g cancelled exactly; μ, the places and the ground-like places those of `spectrum`, bit for bit. Work:
    /// `spectrum`'s, the channels' composition and C's (`refill`), counted.
    ///
    /// The channels are the node's at time t, Σ_k L_c⁽ᵏ⁾e^{−iΩ_k t} (Ω_k the node's `beats()`, the rest slot k = 0 at
    /// Ω₀ = 0; the crate's convention, module documentation; on scenes with beats the nodes are laid by the beat, each
    /// one a static node, spec §9). `Err` where `spectrum` errs.
    pub fn of(node: &Node, eig: &BlockEig, t: f64) -> Result<(Sector, Work), String> {
        let (spectrum, mut work) = Sector::spectrum(node, eig, t)?;
        let n = node.dimension();
        let phases: Vec<C64> = node.beats().iter().map(|w| C64::cis(-w.value * t)).collect();
        let channels: Vec<Mat> = node.channels().iter().map(|c| compose(n, c.components.iter().map(|p| (p.slot, &p.value)), &phases, &mut work)).collect();
        let (sector, w) = Sector::with_c(spectrum, &channels);
        Ok((sector, work + w))
    }

    /// The μ part of a node's sector (spec §2; the prototype's dressed basis, s:refold.rs l.267–343): the places, μ
    /// and the ground-like places, without C -- what the cut reads (spec §9.2 P0). The one constructor of μ.
    /// Precondition: as `of`. Guarantee: the sector's closure judged on the channels' beat components and their
    /// gradients (the composed channels' entries lie among their components', so the closure is the composed one's
    /// too). Work: the generator's composition, the closure's reads and μ, counted.
    ///
    /// The generator is the node's at time t, Ĝ(t) = Σ_k Ĝ_k e^{−iΩ_k t}. `Err` where a channel's component lands
    /// off the ground states (rows of node states < `GROUND` alone; then so does the composed channel), and where
    /// the blocks do not number the node's n states.
    pub fn spectrum(node: &Node, eig: &BlockEig, t: f64) -> Result<(Spectrum, Work), String> {
        let n = node.dimension();
        let phases: Vec<C64> = node.beats().iter().map(|w| C64::cis(-w.value * t)).collect();
        let mut work = Work(ELEMENTARY * phases.len() as f64);
        let mut g = Mat::zeros(n, n);
        for (k, ph) in phases.iter().enumerate() {
            for (e, x) in g.data.iter_mut().zip(node.generator(k)) {
                *e = e.mul_add(*x, *ph);
            }
        }
        work += Work(COMPLEX * (phases.len() * n * n) as f64);
        let dense = node.channels();
        for (c, ch) in dense.iter().enumerate() {
            for p in &ch.components {
                lands_on_ground(c, &p.value)?;
            }
        }
        let reach: Vec<&Mat> = dense.iter().flat_map(|c| c.components.iter().flat_map(|p| std::iter::once(&p.value).chain(p.gradient.iter()))).collect();
        let (spectrum, w) = spectrum_of(&g, eig, t, &reach)?;
        Ok((spectrum, work + w))
    }

    /// The sector of the generator `g` (n × n, at time t) and the channels' values `channels` on the dressed basis
    /// `eig` (`of`, the composition done); `reach` further matrices whose structure the closure also follows (the
    /// channels' beat components and gradients, so that the derivative's refill stays in the sector). Crate-internal:
    /// the tests' entry with hand-made matrices.
    pub(crate) fn build(g: &Mat, channels: &[Mat], eig: &BlockEig, t: f64, reach: &[&Mat]) -> Result<(Sector, Work), String> {
        for (c, l) in channels.iter().enumerate() {
            lands_on_ground(c, l)?;
        }
        let maps: Vec<&Mat> = channels.iter().chain(reach.iter().copied()).collect();
        let (spectrum, work) = spectrum_of(g, eig, t, &maps)?;
        let (sector, w) = Sector::with_c(spectrum, channels);
        Ok((sector, work + w))
    }

    /// The C part on a sector's μ part: C (r × d), C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*, pair by pair over the
    /// channels (`refill`), not thresholded. Work: `refill`'s.
    fn with_c(spectrum: Spectrum, channels: &[Mat]) -> (Sector, Work) {
        let (c, work) = refill(&spectrum.basis, channels, channels);
        let Spectrum { dimension, mu, ground_like, basis, t } = spectrum;
        (Sector { dimension, mu, c, ground_like, basis, t }, work)
    }
}

/// `Err` where the channel `c`'s matrix `l` has an entry on a row of a node state ≥ `GROUND` (the refill lands on the
/// ground states alone, spec §2).
fn lands_on_ground(c: usize, l: &Mat) -> Result<(), String> {
    for i in GROUND.min(l.rows)..l.rows {
        if (0..l.cols).any(|j| l[(i, j)] != C64::ZERO) {
            return Err(format!("channel {c} lands on state {i}, not a ground state"));
        }
    }
    Ok(())
}

/// The μ part of the generator `g` (n × n, at time t) on the dressed basis `eig`, the closure following `maps`'
/// structure (`Sector::spectrum`, `Sector::build`). Work: counted.
fn spectrum_of(g: &Mat, eig: &BlockEig, t: f64, maps: &[&Mat]) -> Result<(Spectrum, Work), String> {
    let n = g.rows;
    let mut work = Work::default();
    // The dressed states, block after block, and V, W on the node's states.
    let total: usize = eig.eig.blocks.iter().map(|b| b.len()).sum();
    if total != n {
        return Err(format!("the blocks number {total} dressed states, the node {n}"));
    }
    let nb = eig.eig.blocks.len();
    let mut v = Mat::zeros(n, n);
    let mut w = Mat::zeros(n, n);
    let mut values = Vec::with_capacity(n);
    let mut like = Vec::with_capacity(n);
    let mut base = Vec::with_capacity(nb);
    let mut block_of = vec![usize::MAX; n];
    let mut at = 0;
    for (k, block) in eig.eig.blocks.iter().enumerate() {
        let e = &eig.eig.eigs[k];
        base.push(at);
        for (li, &i) in block.iter().enumerate() {
            if i >= n {
                return Err(format!("block {k} holds state {i} of a node of {n}"));
            }
            block_of[i] = k;
            for la in 0..block.len() {
                v[(i, at + la)] = e.right[(li, la)];
                w[(at + la, i)] = e.left[(la, li)];
            }
        }
        values.extend_from_slice(&e.values);
        like.extend(ground_like_of(e, &ground_locals(block)));
        at += block.len();
    }
    work += Work(2.0 * MOVED * (n * n) as f64);
    let ng = GROUND.min(n);
    // The sector: the diagonal pairs (X, X) of the blocks holding a ground state, closed under the jumps -- a
    // channel takes (X, Y) to (blk(i), blk(j)) for every i it reaches from X and j it reaches from Y (spec §2;
    // the prototype's sector, S §11: PGC3D's 32 states 576 places, not 1024).
    let holds: Vec<bool> = eig.eig.blocks.iter().map(|b| b.iter().any(|&i| i < GROUND)).collect();
    let mut member = vec![false; nb * nb];
    let mut queue: Vec<(usize, usize)> = (0..nb).filter(|&x| holds[x]).map(|x| (x, x)).collect();
    for &(x, y) in &queue {
        member[x * nb + y] = true;
    }
    // targets[c][X]: the blocks channel c reaches from block X.
    let targets: Vec<Vec<Vec<usize>>> = maps
        .iter()
        .map(|l| {
            (0..nb)
                .map(|x| {
                    let mut to = vec![false; nb];
                    for &a in &eig.eig.blocks[x] {
                        for i in 0..n {
                            if l[(i, a)] != C64::ZERO {
                                to[block_of[i]] = true;
                            }
                        }
                    }
                    (0..nb).filter(|&k| to[k]).collect()
                })
                .collect()
        })
        .collect();
    work += Work((maps.len() * n * n) as f64);
    while let Some((x, y)) = queue.pop() {
        for t in &targets {
            for &tx in &t[x] {
                for &ty in &t[y] {
                    if !member[tx * nb + ty] {
                        member[tx * nb + ty] = true;
                        queue.push((tx, ty));
                    }
                }
            }
        }
    }
    // The places: the member pairs in order (X, Y), each row-major in its dressed states.
    let mut pairs = Vec::new();
    let mut full = Vec::new();
    for x in 0..nb {
        for y in 0..nb {
            if !member[x * nb + y] {
                continue;
            }
            let (bx, by) = (eig.eig.blocks[x].len(), eig.eig.blocks[y].len());
            for la in 0..bx {
                for lb in 0..by {
                    let (a, b) = (base[x] + la, base[y] + lb);
                    pairs.push((a, b));
                    full.push(a * n + b);
                }
            }
        }
    }
    let d = pairs.len();
    // The ground pairs (i, j) of the sector: i, j < g whose blocks' pair is a member.
    let mut ground = Vec::new();
    let mut ground_at = vec![usize::MAX; ng * ng];
    for i in 0..ng {
        for j in 0..ng {
            if member[block_of[i] * nb + block_of[j]] {
                ground_at[i * ng + j] = ground.len();
                ground.push(i * ng + j);
            }
        }
    }
    // ν = −i(λ + shift − c_g).
    let moved = eig.shift - ground_centre(g);
    let nu: Vec<C64> = values
        .iter()
        .map(|&l| {
            let z = if moved == 0.0 { l } else { l + C64::real(moved) };
            C64::new(z.im, -z.re)
        })
        .collect();
    let mu: Vec<C64> = pairs.iter().map(|&(a, b)| nu[a] + nu[b].conj()).collect();
    let ground_like: Vec<bool> = pairs.iter().map(|&(a, b)| like[a] && like[b]).collect();
    work += Work(MOVED * 3.0 * d as f64);
    // The blocks (dressed labels start, length), their node states, and the member pairs with their offsets.
    let blocks: Vec<(usize, usize)> = eig.eig.blocks.iter().zip(&base).map(|(b, &s)| (s, b.len())).collect();
    let states: Vec<usize> = eig.eig.blocks.iter().flatten().copied().collect();
    let mut pair_blocks = Vec::new();
    let mut offset = 0;
    for x in 0..nb {
        for y in 0..nb {
            if member[x * nb + y] {
                pair_blocks.push((x, y, offset));
                offset += blocks[x].1 * blocks[y].1;
            }
        }
    }
    let mut basis = Basis { n, g: ng, v, w, pairs, full, ground, ground_at, blocks, states, pair_blocks };
    basis.pairs.shrink_to_fit();
    Ok((Spectrum { dimension: d, mu, ground_like, basis: Arc::new(basis), t }, work))
}

impl Sector {
    /// The pairs (a, b) of dressed-state indices in place order: the sector's block pairs (X, Y) in order, each
    /// row-major in its dressed states. Work: none.
    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.basis.pairs
    }

    /// The dressed coordinate ρ̂ = WρW† of a lab density ρ (n × n, the node's states), read on the sector's places.
    /// Guarantee: `unembed(embed(ρ))` = ρ to n·u·κ₂(V)² for ρ in the sector (its blocks' entries on member pairs).
    /// Work: two n × n × n products.
    pub fn embed(&self, rho: &Mat) -> (Vec<C64>, Work) {
        let (wr, w1) = Mat::mul(&self.basis.w, rho);
        let (out, w2) = Mat::mul(&wr, &self.basis.w.adjoint());
        (self.basis.gather(&out.data), w1 + w2 + Work(MOVED * self.dimension as f64))
    }

    /// The lab density ρ = Vρ̂V† (n × n) of a dressed coordinate ρ̂ (d, place order; the places off the sector
    /// nought). Work: two n × n × n products.
    pub fn unembed(&self, v: &[C64]) -> (Mat, Work) {
        let n = self.basis.n;
        let sigma = Mat { rows: n, cols: n, data: self.basis.scatter(v) };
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

    /// The rank-one factors of place j's unit functional (the coordinator's 2026-11-25; spec 16 §9.9's M and K read
    /// with it): E_j = `operator`(e_j) = u_j·v_j†, u_j = W†·e_b (the conjugated row b of W), v_j = W†·e_a (the
    /// conjugated row a), (a, b) = `pairs()[j]`; so tr(E_jρ) = ρ̂_j and E_jρ, its traces, are vector products.
    /// Precondition: j < d. Guarantee: u_j·v_j† = `operator`(e_j) to round-off (exactly the same products). Work: 2n
    /// moves.
    pub fn unit_factors(&self, j: usize) -> (Vec<C64>, Vec<C64>, Work) {
        let n = self.basis.n;
        let (a, b) = self.basis.pairs[j];
        let u = (0..n).map(|i| self.basis.w[(b, i)].conj()).collect();
        let v = (0..n).map(|i| self.basis.w[(a, i)].conj()).collect();
        (u, v, Work(2.0 * MOVED * n as f64))
    }

    /// The lab operator O (n × n) of a row vector f (d, place order) on the dressed coordinate, the inverse of
    /// `functional`: tr(Oρ) = Σ_(ab) f_(ab)ρ̂_(ab) for every ρ, O = W†·f̃ᵀ·W with f̃_ab = f_(ab). Guarantee:
    /// `functional(operator(f))` = f and `operator(functional(O))` = O to n·u·κ₂(V)². Work: two n × n × n products.
    pub fn operator(&self, f: &[C64]) -> (Mat, Work) {
        super::operator_of(&self.basis, f)
    }

    /// L̂̇ = ∂ₜL̂ + v·∇L̂ at the sector's t, made once a node (spec 16 §9.3 F6): Â_X = W_X·(−iĠ_lab|_X)·V_X per block and
    /// Ċ (r × d) = Σ_c [(L̇_cV)⊗conj(L_cV) + (L_cV)⊗conj(L̇_cV)] on the ground rows, from the node's `Rates` (its Ġ_lab,
    /// L_c, L̇_c; the jumps' gradients always in, 16 §7.1). `DerivOp::apply` takes it to columns. Precondition: `rates`
    /// of this sector's node at its t. Work: 2b_X³ per block, the L_cV, L̇_cV, the per-pair refill products, counted.
    pub fn derivative_op(&self, rates: &Rates) -> (DerivOp, Work) {
        let (ahat, mut work) = self.dressed_blocks(&rates.gdot);
        // L̇⊗L̄ + L⊗L̇̄ as one sum over [L̇, L]·[L, L̇]†.
        let left: Vec<Mat> = rates.ldot.iter().chain(&rates.l).cloned().collect();
        let right: Vec<Mat> = rates.l.iter().chain(&rates.ldot).cloned().collect();
        let (c, w) = refill(&self.basis, &left, &right);
        work += w;
        (DerivOp { ahat, c }, work)
    }

    /// L̂̈ at the sector's t, made once a node (spec 16 §9.3 F7), from the Rates of the node and its neighbours (`prev`,
    /// `next`; at a path's end the one there is, one-sided). Per beat slot the phases are differentiated exactly and
    /// the amplitudes by the three nodes' central difference (non-uniform spacing), the decay's slots alike
    /// (the coordinator's ruling of 2026-11-25: Γ's slot amplitudes, never the composed Γ(t), whose phases a
    /// difference would differentiate too):
    /// G̈ = Σ_k e^{−iΩ_k t}[(−iΩ_k)²Ĝ_k + 2(−iΩ_k)·Ġ_k + G̈_k], Ġ_k = a_k − (i/2)Γ′_k, G̈_k = ȧ_k − (i/2)Γ″_k
    /// (a_k = v·∇H_k exact, ȧ_k its difference; Γ′_k, Γ″_k the slot amplitude's first and second differences);
    /// L̈_c = Σ_k e^{−iΩ_k t}[(−iΩ_k)²L_c⁽ᵏ⁾ + 2(−iΩ_k)ℓ_c⁽ᵏ⁾ + ℓ̇_c⁽ᵏ⁾]; the refill's C̈ = Σ_c [L̈⊗L̄ + 2L̇⊗L̇̄ + L⊗L̈̄]
    /// on the ground rows. `Err` where neither neighbour is given, or the neighbours' slots and channels differ from
    /// the node's. Work: the differences n² per slot and component, the dressing, the refill products, counted.
    pub fn second_derivative_op(&self, prev: Option<&Rates>, cur: &Rates, next: Option<&Rates>) -> Result<(DerivOp, Work), String> {
        let n = self.basis.n;
        if prev.is_none() && next.is_none() {
            return Err("the second derivative wants a neighbouring node".into());
        }
        for other in [prev, next].into_iter().flatten() {
            if other.g.len() != cur.g.len() || other.parts.len() != cur.parts.len() || other.parts.iter().zip(&cur.parts).any(|(a, b)| a.len() != b.len()) {
                return Err("the neighbouring node's slots or channels differ".into());
            }
        }
        let mut work = Work::default();
        // The first and second differences of an amplitude f at the three nodes.
        let diff = |f: &dyn Fn(&Rates) -> &Mat, second: bool, work: &mut Work| -> Mat {
            let f0 = f(cur);
            let mut out = Mat::zeros(n, n);
            match (prev, next) {
                (Some(p), Some(q)) => {
                    let (h1, h2) = (cur.t - p.t, q.t - cur.t);
                    let den = h1 * h2 * (h1 + h2);
                    let (fm, fp) = (f(p), f(q));
                    for idx in 0..n * n {
                        let (up, down) = (fp.data[idx] - f0.data[idx], f0.data[idx] - fm.data[idx]);
                        out.data[idx] = if second {
                            (up.scale(h1) - down.scale(h2)).scale(2.0 / den)
                        } else {
                            (up.scale(h1 * h1) + down.scale(h2 * h2)).scale(1.0 / den)
                        };
                    }
                }
                (Some(p), None) if !second => {
                    let h = cur.t - p.t;
                    for idx in 0..n * n {
                        out.data[idx] = (f0.data[idx] - f(p).data[idx]).scale(1.0 / h);
                    }
                }
                (None, Some(q)) if !second => {
                    let h = q.t - cur.t;
                    for idx in 0..n * n {
                        out.data[idx] = (f(q).data[idx] - f0.data[idx]).scale(1.0 / h);
                    }
                }
                _ => {}
            }
            *work += Work(4.0 * COMPLEX * (n * n) as f64);
            out
        };
        let half = C64::new(0.0, -0.5);
        let mut gdd = Mat::zeros(n, n);
        for k in 0..cur.g.len() {
            let rate = C64::new(0.0, -cur.beats[k]);
            let ph = cur.phases[k];
            let a_dot = diff(&|r: &Rates| &r.a[k], false, &mut work);
            let g1 = diff(&|r: &Rates| &r.decay[k], false, &mut work);
            let g2 = diff(&|r: &Rates| &r.decay[k], true, &mut work);
            for idx in 0..n * n {
                let gk_dot = cur.a[k].data[idx] + half * g1.data[idx];
                let gk_ddot = a_dot.data[idx] + half * g2.data[idx];
                let x = rate * rate * cur.g[k].data[idx] + (rate * gk_dot).scale(2.0) + gk_ddot;
                gdd.data[idx] = gdd.data[idx].mul_add(x, ph);
            }
            work += Work(6.0 * COMPLEX * (n * n) as f64);
        }
        let (ahat, w) = self.dressed_blocks(&gdd);
        work += w;
        // L̈_c.
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for (c, comps) in cur.parts.iter().enumerate() {
            let mut ldd = Mat::zeros(n, n);
            for (j, part) in comps.iter().enumerate() {
                let rate = C64::new(0.0, -cur.beats[part.slot]);
                let ph = cur.phases[part.slot];
                let l_dot = diff(&|r: &Rates| &r.parts[c][j].grad, false, &mut work);
                for idx in 0..n * n {
                    let x = rate * rate * part.value.data[idx] + (rate * part.grad.data[idx]).scale(2.0) + l_dot.data[idx];
                    ldd.data[idx] = ldd.data[idx].mul_add(x, ph);
                }
                work += Work(5.0 * COMPLEX * (n * n) as f64);
            }
            // L̈⊗L̄ + 2L̇⊗L̇̄ + L⊗L̈̄ as one sum over [L̈, √2L̇, L]·[L, √2L̇, L̈]†.
            let mut root2 = cur.ldot[c].clone();
            for z in root2.data.iter_mut() {
                *z = z.scale(std::f64::consts::SQRT_2);
            }
            left.extend([ldd.clone(), root2.clone(), cur.l[c].clone()]);
            right.extend([cur.l[c].clone(), root2, ldd]);
        }
        let (c, w) = refill(&self.basis, &left, &right);
        work += w;
        Ok((DerivOp { ahat, c }, work))
    }

    /// Â_X = W_X·(−i·M|_X)·V_X per block of a lab generator derivative M (n × n). Work: 2b_X³ per block.
    fn dressed_blocks(&self, m: &Mat) -> (Vec<Mat>, Work) {
        let mut work = Work::default();
        let mut out = Vec::with_capacity(self.basis.blocks.len());
        for &(start, len) in &self.basis.blocks {
            let take = |src: &Mat, rows: bool| {
                // V_X: node rows of the block's states, the block's dressed columns; W_X the other way.
                let mut x = Mat::zeros(len, len);
                for i in 0..len {
                    for j in 0..len {
                        x[(i, j)] = if rows { src[(self.basis.states[start + i], start + j)] } else { src[(start + i, self.basis.states[start + j])] };
                    }
                }
                x
            };
            let (vx, wx) = (take(&self.basis.v, true), take(&self.basis.w, false));
            let mut mx = Mat::zeros(len, len);
            for i in 0..len {
                for j in 0..len {
                    let z = m[(self.basis.states[start + i], self.basis.states[start + j])];
                    mx[(i, j)] = C64::new(z.im, -z.re);
                }
            }
            let (wm, w1) = Mat::mul(&wx, &mx);
            let (a, w2) = Mat::mul(&wm, &vx);
            work += w1 + w2 + Work(3.0 * MOVED * (len * len) as f64);
            out.push(a);
        }
        (out, work)
    }
}

/// A derivative of the dressed generator, L̂̇ or L̂̈ (spec 16 §9.3 F6, F7): its block part Â_X (one per block, b_X × b_X,
/// acting as Â_X·m_XY + m_XY·Â_Y† on a pair's places) and its refill's rows (r × d) landed by B. Made once a node,
/// applied many times; dropped after F8.
#[derive(Clone, Debug)]
pub struct DerivOp {
    ahat: Vec<Mat>,
    c: Mat,
}

impl DerivOp {
    /// The operator on the columns m (d × k, the sector's places): per member pair (X, Y) of the sector
    /// Â_X·m_XY + m_XY·Â_Y† on all k columns at once, plus B·(Ċ·m). Precondition: made of this sector. Work:
    /// Σ_pairs (b_X²·b_Y + b_X·b_Y²)·k, r·d·k and the landing, counted.
    pub fn apply(&self, sector: &Sector, m: &Mat) -> (Mat, Work) {
        let basis = &sector.basis;
        let d = sector.dimension;
        let k = m.cols;
        debug_assert_eq!(m.rows, d, "columns on the sector's places");
        let mut out = Mat::zeros(d, k);
        let mut work = Work::default();
        for &(x, y, offset) in &basis.pair_blocks {
            let (bx, by) = (basis.blocks[x].1, basis.blocks[y].1);
            let mut wide = Mat::zeros(bx, by * k);
            let mut tall = Mat::zeros(bx * k, by);
            for a in 0..bx {
                for b in 0..by {
                    for j in 0..k {
                        let z = m[(offset + a * by + b, j)];
                        wide[(a, j * by + b)] = z;
                        tall[(j * bx + a, b)] = z;
                    }
                }
            }
            let (left, w1) = Mat::mul(&self.ahat[x], &wide);
            let (right, w2) = Mat::mul(&tall, &self.ahat[y].adjoint());
            work += w1 + w2 + Work(3.0 * MOVED * (bx * by * k) as f64);
            for a in 0..bx {
                for b in 0..by {
                    for j in 0..k {
                        out[(offset + a * by + b, j)] = left[(a, j * by + b)] + right[(j * bx + a, b)];
                    }
                }
            }
        }
        let (cm, w) = Mat::mul(&self.c, m);
        work += w;
        let every: Vec<usize> = (0..d).collect();
        let (landed, w) = basis.land(&cm, &every);
        work += w;
        work += out.add_scaled(C64::ONE, &landed);
        (out, work)
    }
}

/// R_(ij),(ab) = Σ_c (left_cV)_ia·(right_cV)_jb* on the sector's ground pairs (i, j) and places (a, b), of lab
/// matrices landing on the ground states (rows i < g alone): the refill's C (left = right = L_c) and its derivatives
/// (spec 16 §2, by block, not by the whole n). Of the two ways the one of fewer counts:
/// - by the outer product: the ground rows times V, g·n² a matrix, then per member pair (X, Y) one product
///   A_X·B_Y† of A_X[(i, a), c] = (left_cV)_ia, B_Y[(j, b), c] = (right_cV)_jb: Σ_pairs g²·b_X·b_Y = g²·d a matrix;
/// - by the bare rows: R_(ij),(kl) = Σ_c left_c[i][k]·right_c[j][l]* from the nonzero entries (the channels are
///   sparse: a dipole's few), then per row and pair V_Xᵀ·R_XY·V̄_Y: Σ nnz_l·nnz_r + r·T_blk, T_blk = Σ_pairs
///   (b_X²·b_Y + b_X·b_Y²).
/// Work: the chosen way's, counted.
fn refill(basis: &Basis, left: &[Mat], right: &[Mat]) -> (Mat, Work) {
    refill_by(basis, left, right, None)
}

/// `refill` by the way of fewer counts, or by the outer product (`Some(true)`) or the bare rows (`Some(false)`) where
/// told (the tests', which check one against the other).
pub(super) fn refill_by(basis: &Basis, left: &[Mat], right: &[Mat], outer_way: Option<bool>) -> (Mat, Work) {
    let (n, g) = (basis.n, basis.g);
    let d = basis.full.len();
    let r = basis.ground.len();
    let nc = left.len();
    let nonzero = |m: &Mat| -> Vec<(usize, usize, C64)> {
        let mut out = Vec::new();
        for i in 0..g {
            for k in 0..n {
                let z = m[(i, k)];
                if z != C64::ZERO {
                    out.push((i, k, z));
                }
            }
        }
        out
    };
    let nz_l: Vec<Vec<(usize, usize, C64)>> = left.iter().map(nonzero).collect();
    let nz_r: Vec<Vec<(usize, usize, C64)>> = right.iter().map(nonzero).collect();
    let mut work = Work((2 * nc * g * n) as f64);
    let t_blk: usize = basis.pair_blocks.iter().map(|&(x, y, _)| {
        let (bx, by) = (basis.blocks[x].1, basis.blocks[y].1);
        bx * bx * by + bx * by * by
    }).sum();
    let pairs_nz: usize = nz_l.iter().zip(&nz_r).map(|(a, b)| a.len() * b.len()).sum();
    let outer = 2 * nc * g * n * n + g * g * d * nc;
    let bare = pairs_nz + r * t_blk;
    let mut out = Mat::zeros(r, d);
    if outer_way.unwrap_or(outer <= bare) {
        // The ground rows times V.
        let rows = |src: &[Mat], work: &mut Work| -> Vec<Mat> {
            src.iter().map(|l| {
                let top = Mat { rows: g, cols: n, data: l.data[..g * n].to_vec() };
                let (m, w) = Mat::mul(&top, &basis.v);
                *work += w;
                m
            }).collect()
        };
        let (lv, rv) = (rows(left, &mut work), rows(right, &mut work));
        let gather = |src: &[Mat], x: usize| {
            let (start, len) = basis.blocks[x];
            let mut m = Mat::zeros(g * len, nc);
            for (c, l) in src.iter().enumerate() {
                for i in 0..g {
                    for a in 0..len {
                        m[(i * len + a, c)] = l[(i, start + a)];
                    }
                }
            }
            m
        };
        for &(x, y, offset) in &basis.pair_blocks {
            let (bx, by) = (basis.blocks[x].1, basis.blocks[y].1);
            let a = gather(&lv, x);
            let b = gather(&rv, y);
            let (prod, w) = Mat::mul(&a, &b.adjoint());
            work += w + Work(MOVED * (g * (bx + by) * nc) as f64);
            for (gi, &fg) in basis.ground.iter().enumerate() {
                let (i, j) = (fg / g, fg % g);
                for la in 0..bx {
                    for lb in 0..by {
                        out[(gi, offset + la * by + lb)] = prod[(i * bx + la, j * by + lb)];
                    }
                }
            }
            work += Work(MOVED * (r * bx * by) as f64);
        }
        return (out, work);
    }
    // The bare rows from the nonzero entries.
    let mut bare_rows = vec![C64::ZERO; r * n * n];
    for (a, b) in nz_l.iter().zip(&nz_r) {
        for &(i, k, x) in a {
            for &(j, l, y) in b {
                let gi = basis.ground_at[i * g + j];
                if gi == usize::MAX {
                    continue;
                }
                let at = gi * n * n + k * n + l;
                bare_rows[at] = bare_rows[at].mul_add(x, y.conj());
            }
        }
    }
    work += Work(COMPLEX * pairs_nz as f64);
    // Per pair the blocks' V (node states × the block's labels), then per row V_Xᵀ·R_XY·V̄_Y.
    for &(x, y, offset) in &basis.pair_blocks {
        let ((sx, bx), (sy, by)) = (basis.blocks[x], basis.blocks[y]);
        let block_v = |start: usize, len: usize| {
            let mut m = Mat::zeros(len, len);
            for u in 0..len {
                for a in 0..len {
                    m[(u, a)] = basis.v[(basis.states[start + u], start + a)];
                }
            }
            m
        };
        let (vx, vy) = (block_v(sx, bx), block_v(sy, by));
        let vxt = super::transpose(&vx);
        let mut vyc = vy.clone();
        for z in vyc.data.iter_mut() {
            *z = z.conj();
        }
        for gi in 0..r {
            let mut rxy = Mat::zeros(bx, by);
            let row = &bare_rows[gi * n * n..(gi + 1) * n * n];
            for u in 0..bx {
                for w in 0..by {
                    rxy[(u, w)] = row[basis.states[sx + u] * n + basis.states[sy + w]];
                }
            }
            let (t, w1) = Mat::mul(&vxt, &rxy);
            let (cxy, w2) = Mat::mul(&t, &vyc);
            work += w1 + w2 + Work(MOVED * (bx * by) as f64);
            out.data[gi * d + offset..gi * d + offset + bx * by].copy_from_slice(&cxy.data);
        }
    }
    (out, work)
}

/// A channel at time t: Σ_k L_c⁽ᵏ⁾e^{−iΩ_k t} of its components (slot, value). Work: n² `COMPLEX` a component.
pub(super) fn compose<'a>(n: usize, parts: impl Iterator<Item = (usize, &'a Mat)>, phases: &[C64], work: &mut Work) -> Mat {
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
