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
//!   C (r × d), C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*, takes ρ̂ to the landed ground block; B (d × r),
//!   B_(ab),(ij) = W_ai·W_bj*, takes it to the dressed places -- a Kronecker form of W's ground columns, stored dense.

use super::{Basis, Sector};
use crate::blocks::{ground_centre, ground_like_of, ground_locals, BlockEig};
use crate::node::Node;
use motion_atom::GROUND;
use motion_core::{units, Mat, Work, COMPLEX, C64, ELEMENTARY, MOVED};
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
        let reach: Vec<&Mat> = node.channels().iter().flat_map(|c| c.components.iter().flat_map(|p| std::iter::once(&p.value).chain(p.gradient.iter()))).collect();
        let (sector, w) = Sector::build(&g, &channels, eig, t, &reach)?;
        Ok((sector, work + w))
    }

    /// The sector of the generator `g` (n × n, at time t) and the channels' values `channels` on the dressed basis
    /// `eig` (`of`, the composition done); `reach` further matrices whose structure the closure also follows (the
    /// channels' beat components and gradients, so that the derivative's refill stays in the sector). Crate-internal:
    /// the tests' entry with hand-made matrices.
    pub(crate) fn build(g: &Mat, channels: &[Mat], eig: &BlockEig, t: f64, reach: &[&Mat]) -> Result<(Sector, Work), String> {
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
        // Every channel lands on the ground states.
        let ng = GROUND.min(n);
        for (c, l) in channels.iter().enumerate() {
            for i in ng..n {
                if (0..n).any(|j| l[(i, j)] != C64::ZERO) {
                    return Err(format!("channel {c} lands on state {i}, not a ground state"));
                }
            }
        }
        // The sector: the diagonal pairs (X, X) of the blocks holding a ground state, closed under the jumps -- a
        // channel takes (X, Y) to (blk(i), blk(j)) for every i it reaches from X and j it reaches from Y (spec §2;
        // the prototype's sector, S §11: PGC3D's 32 states 576 places, not 1024).
        let holds: Vec<bool> = eig.eig.blocks.iter().map(|b| b.iter().any(|&i| i < GROUND)).collect();
        let mut member = vec![false; nb * nb];
        let mut queue: Vec<(usize, usize)> = (0..nb).filter(|&x| holds[x]).map(|x| (x, x)).collect();
        for &(x, y) in &queue {
            member[x * nb + y] = true;
        }
        let maps: Vec<&Mat> = channels.iter().chain(reach.iter().copied()).collect();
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
        let r = ground.len();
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
        // B (d × r): B_(ab),(ij) = W_ai·W_bj*.
        let mut bm = Mat::zeros(d, r);
        for (place, &(a, b)) in pairs.iter().enumerate() {
            for (gi, &fg) in ground.iter().enumerate() {
                let (i, j) = (fg / ng, fg % ng);
                bm[(place, gi)] = w[(a, i)] * w[(b, j)].conj();
            }
        }
        work += Work(COMPLEX * (d * r) as f64);
        // The channels by their Kraus rank (`kraus`): K_k = Σ_c L_c·T_ck, Σ_k K_kρK_k† = Σ_c L_cρL_c† to the dropped part.
        let (kraus, kraus_dropped, wk) = kraus(channels, n);
        work += wk;
        let (compressed, wk) = mix(channels, &kraus, n);
        work += wk;
        // C (r × d): C_(ij),(ab) = Σ_k (K_kV)_ia·(K_kV)_jb*, one product over the channels (`refill`), read on the sector.
        let mut lv = Vec::with_capacity(compressed.len());
        for l in &compressed {
            let (m, wk) = Mat::mul(l, &v);
            work += wk;
            lv.push(m);
        }
        let (all, wk) = refill(&lv, &lv, n, ng);
        work += wk;
        let mut cm = Mat::zeros(r, d);
        for (gi, &fg) in ground.iter().enumerate() {
            for (place, &fp) in full.iter().enumerate() {
                cm[(gi, place)] = all[(fg, fp)];
            }
        }
        work += Work(MOVED * (r * d) as f64);
        let basis = Arc::new(Basis { n, g: ng, v, w, pairs, full, ground, ground_at, kraus });
        Ok((Sector { dimension: d, mu, b: bm, c: cm, ground_like, kraus_dropped, basis, t }, work))
    }

    /// The Kraus compression's numbers: the channels, the rank kept and the dropped part's bound (the tests' print).
    pub fn kraus_report(&self) -> String {
        format!("Kraus: {} channels kept {}, dropped ≤ {:.3e} /µs", self.basis.kraus.rows, self.basis.kraus.cols, self.kraus_dropped)
    }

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

    /// The lab operator O (n × n) of a row vector f (d, place order) on the dressed coordinate, the inverse of
    /// `functional`: tr(Oρ) = Σ_(ab) f_(ab)ρ̂_(ab) for every ρ, O = W†·f̃ᵀ·W with f̃_ab = f_(ab). Guarantee:
    /// `functional(operator(f))` = f and `operator(functional(O))` = O to n·u·κ₂(V)². Work: two n × n × n products.
    pub fn operator(&self, f: &[C64]) -> (Mat, Work) {
        super::operator_of(&self.basis, f)
    }

    /// L̂̇·m, L̂̇ = ∂ₜL̂ + v·∇L̂ at the time t the sector was made at, on the caller's columns m (d × k, place order) in
    /// this sector's dressed basis (`16_refold_paths.md` §7.1: L̇ = ∂ₜL + v·∇L). ∂ₜ by each beat slot's −iΩ_k (generator
    /// and channels), ∇ by the node's gradients ∂_iH_eff (per slot) and its channels' gradients ∂_iL_c⁽ᵏ⁾ -- the
    /// decay's v·∇Γ = Σ_c(v·∇L_c†L_c + L_c†v·∇L_c), the refill's L̇_cρL_c† + L_cρL̇_c†, L_c and L̇_c composed at t
    /// (`rates`, shared with `derivative_adjoint`). L̂̇ keeps L̂'s form: Â ⊕ Â* (Â = W(−iĠ)V) plus the refill's
    /// rank r, B·Ċ, Ċ_(ij),(ab) = Σ_c[(L̇_cV)_ia(L_cV)_jb* + (L_cV)_ia(L̇_cV)_jb*], B by its Kronecker form; the d × d
    /// matrix is never made. `velocity` (µm/µs) the path's v. Precondition: the sector made of this node and `eig` at
    /// its t. Guarantee: column j of the result is W(L̇ρ_j)W† of ρ_j = unembed(m_j), to round-off of the products.
    /// Work: the construction of the rates and the dressing (n³ per operator), Ċ's r·d per channel, per column
    /// 2n³ + r·d and the landing, counted.
    pub fn derivative(&self, node: &Node, eig: &BlockEig, velocity: [f64; 3], m: &Mat) -> (Mat, Work) {
        self.derivative_with(node, eig, velocity, m, true)
    }

    /// `derivative` without the jumps' gradients ∇L_c (their beats' part kept): L̂̇_rest·m, the X¹ the prototype made
    /// (S §12.2), the rest bounded by `jump_bound` and taken where that bound decides (the coordinator's ruling of
    /// 2026-11-25). Precondition, guarantee: as `derivative` with ∇L_c = 0. Work: as `derivative` less the jumps'
    /// gradient products.
    pub fn derivative_rest(&self, node: &Node, eig: &BlockEig, velocity: [f64; 3], m: &Mat) -> (Mat, Work) {
        self.derivative_with(node, eig, velocity, m, false)
    }

    /// `derivative` and `derivative_rest`.
    fn derivative_with(&self, node: &Node, eig: &BlockEig, velocity: [f64; 3], m: &Mat, jumps: bool) -> (Mat, Work) {
        let n = self.basis.n;
        let nn = n * n;
        let d = self.dimension;
        let g = self.basis.g;
        debug_assert_eq!(eig.eig.blocks.iter().map(|b| b.len()).sum::<usize>(), n, "the sector's own decomposition");
        debug_assert_eq!(m.rows, d, "columns on the sector's places");
        let (gdot, lc, ldot, mut work) = self.rates(node, velocity, jumps);
        // Â = W(−iĠ)V.
        let (wg, w1) = Mat::mul(&self.basis.w, &gdot);
        let (mut ahat, w2) = Mat::mul(&wg, &self.basis.v);
        work += w1 + w2;
        for z in ahat.data.iter_mut() {
            *z = C64::new(z.im, -z.re);
        }
        let ahat_adj = ahat.adjoint();
        // Ċ (r × d): Σ_c [(L̇_cV)_ia(L_cV)_jb* + (L_cV)_ia(L̇_cV)_jb*], one product over both halves (`refill`).
        let (mut left, mut right) = (Vec::with_capacity(2 * lc.len()), Vec::with_capacity(2 * lc.len()));
        for (l, ld) in lc.iter().zip(&ldot) {
            // A channel with no L̇ (no beat, its gradient left out) adds nothing to Ċ.
            if ld.data.iter().all(|z| *z == C64::ZERO) {
                continue;
            }
            let (lv, w1) = Mat::mul(l, &self.basis.v);
            let (ldv, w2) = Mat::mul(ld, &self.basis.v);
            work += w1 + w2;
            left.push(ldv.clone());
            right.push(lv.clone());
            left.push(lv);
            right.push(ldv);
        }
        let full = &self.basis.full;
        let mut cdot = Mat::zeros(self.basis.ground.len(), d);
        let refilled = !left.is_empty();
        if refilled {
            let (all, w) = refill(&left, &right, n, g);
            work += w;
            for (gi, &fg) in self.basis.ground.iter().enumerate() {
                for (place, &fp) in full.iter().enumerate() {
                    cdot[(gi, place)] = all[(fg, fp)];
                }
            }
        }
        // Â·σ + σ·Â† on every column at once: Â·[σ_1 … σ_k] (n × n·k) and [σ_1; …; σ_k]·Â† (n·k × n), plus B·(Ċ·m).
        let k = m.cols;
        let mut wide = Mat::zeros(n, n * k);
        let mut tall = Mat::zeros(n * k, n);
        for (place, &fp) in full.iter().enumerate() {
            let (a, b) = (fp / n, fp % n);
            for j in 0..k {
                let x = m[(place, j)];
                wide[(a, j * n + b)] = x;
                tall[(j * n + a, b)] = x;
            }
        }
        let (left, w1) = Mat::mul(&ahat, &wide);
        let (right, w2) = Mat::mul(&tall, &ahat_adj);
        work += w1 + w2 + Work(2.0 * MOVED * (d * k) as f64);
        let mut out = Mat::zeros(d, k);
        for (place, &fp) in full.iter().enumerate() {
            let (a, b) = (fp / n, fp % n);
            for j in 0..k {
                out[(place, j)] = left[(a, j * n + b)] + right[(j * n + a, b)];
            }
        }
        let _ = nn;
        if refilled {
            let (cm, w) = Mat::mul(&cdot, m);
            work += w;
            let every: Vec<usize> = (0..d).collect();
            let (landed, w) = self.basis.land(&cm, &every);
            work += w;
            work += out.add_scaled(C64::ONE, &landed);
        }
        work += Work(3.0 * MOVED * (d * k) as f64);
        (out, work)
    }

    /// 𝓛̇†O in the lab basis (n × n): the adjoint derivative of the generator on an observable O (n × n),
    /// 𝓛̇†O = i(Ġ†O − O·Ġ) + Σ_c(L̇_c†·O·L_c + L_c†·O·L̇_c), Ġ and L̇_c at the sector's t as in `derivative` (`rates`, the
    /// one construction). Precondition: as `derivative`. Guarantee: tr(O·L̇ρ) = tr((𝓛̇†O)·ρ) for every ρ, to round-off
    /// of the products. Work: the rates' construction, 2 + 4 n³ products per channel, counted.
    pub fn derivative_adjoint(&self, node: &Node, eig: &BlockEig, velocity: [f64; 3], o: &Mat) -> (Mat, Work) {
        let n = self.basis.n;
        debug_assert_eq!(eig.eig.blocks.iter().map(|b| b.len()).sum::<usize>(), n, "the sector's own decomposition");
        let (gdot, lc, ldot, mut work) = self.rates(node, velocity, true);
        let (go, w1) = Mat::adjoint_mul(&gdot, o);
        let (og, w2) = Mat::mul(o, &gdot);
        work += w1 + w2;
        let mut out = Mat::zeros(n, n);
        work += out.add_scaled(C64::I, &go);
        work += out.add_scaled(-C64::I, &og);
        for (l, ld) in lc.iter().zip(&ldot) {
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

    /// Ġ, L_c and L̇_c at the sector's t in the lab (n × n each): Ġ = Σ_k e^{−iΩ_k t}(−iΩ_k Ĝ_k + v·∇H_k) − (i/2)Σ_c
    /// (∇_vL_c†L_c + L_c†∇_vL_c), L_c = Σ_k L_c⁽ᵏ⁾e^{−iΩ_k t}, L̇_c = Σ_k e^{−iΩ_k t}(−iΩ_k L_c⁽ᵏ⁾ + ∇_vL_c⁽ᵏ⁾),
    /// ∇_v = v·∇. The decay's beats are in Ĝ_k's own slots (−(i/2)Γ_k), so only its v·∇ comes from the channels. With
    /// `jumps` false the jumps' gradients ∇_vL_c are left out (L̇_c its beats' part alone, no v·∇ of the decay): the
    /// ∇J term the prototype booked rather than made (S §12.2), taken where its bound decides (`jump_bound`). The one
    /// construction `derivative`, `derivative_rest` and `derivative_adjoint` share. Work: per slot and component 3n²,
    /// per channel two n³ products where the jumps are in, counted.
    fn rates(&self, node: &Node, velocity: [f64; 3], jumps: bool) -> (Mat, Vec<Mat>, Vec<Mat>, Work) {
        let n = self.basis.n;
        let t = self.t;
        let beats = node.beats();
        let phases: Vec<C64> = beats.iter().map(|&w| C64::cis(-w * t)).collect();
        let mut work = Work(ELEMENTARY * phases.len() as f64);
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
        let (mut ls, mut beats_c, mut grads) = (Vec::new(), Vec::new(), Vec::new());
        for c in node.channels() {
            let l = compose(n, c.components.iter().map(|p| (p.slot, &p.value)), &phases, &mut work);
            let mut beat = Mat::zeros(n, n);
            let mut grad = Mat::zeros(n, n);
            for p in &c.components {
                let ph = phases[p.slot];
                let rate = C64::new(0.0, -beats[p.slot]);
                for idx in 0..n * n {
                    if rate != C64::ZERO {
                        beat.data[idx] = beat.data[idx].mul_add(rate * p.value.data[idx], ph);
                    }
                    if jumps {
                        let mut x = C64::ZERO;
                        for (i, &vi) in velocity.iter().enumerate() {
                            x = x + p.gradient[i].data[idx].scale(vi);
                        }
                        grad.data[idx] = grad.data[idx].mul_add(x, ph);
                    }
                }
            }
            work += Work(3.0 * COMPLEX * (c.components.len() * n * n) as f64);
            ls.push(l);
            beats_c.push(beat);
            grads.push(grad);
        }
        // The sector's Kraus mixing (`kraus`, made at its t): exact on the channels, their beats and gradients alike.
        let (lc, w1) = mix(&ls, &self.basis.kraus, n);
        let (mut ldot, w2) = mix(&beats_c, &self.basis.kraus, n);
        work += w1 + w2;
        if jumps {
            let (gs, w) = mix(&grads, &self.basis.kraus, n);
            work += w;
            let half = C64::new(0.0, -0.5);
            for ((l, grad), d) in lc.iter().zip(&gs).zip(ldot.iter_mut()) {
                let (p1, w1) = Mat::adjoint_mul(grad, l);
                let (p2, w2) = Mat::adjoint_mul(l, grad);
                work += w1 + w2;
                for idx in 0..n * n {
                    gdot.data[idx] = gdot.data[idx].mul_add(half, p1.data[idx] + p2.data[idx]);
                }
                work += d.add_scaled(C64::ONE, grad) + Work(COMPLEX * (n * n) as f64);
            }
        }
        (gdot, lc, ldot, work)
    }

    /// The bound of what the jumps' gradients add to L̂̇ (spec 16 §7.1; the coordinator's ruling of 2026-11-25, the
    /// ∇J term by the decision it makes, `01_principles.md` §3.7): in the lab the decay's and the refill's parts
    /// together act on ρ by at most Σ_c 4‖L_c‖₂‖v·∇L_c‖₂ (each a product of one L and one ∇L on either side, the 2-norms
    /// by √(‖·‖₁‖·‖∞)), in the dressed basis times κ₂(V)² (V and W by the same bound): ‖L̂̇ − L̂̇_rest‖ ≤ this (1/µs²).
    /// Precondition: as `derivative`. Work: the channels' norms and V's, W's, counted.
    pub fn jump_bound(&self, node: &Node, velocity: [f64; 3]) -> (f64, Work) {
        let n = self.basis.n;
        let t = self.t;
        let phases: Vec<C64> = node.beats().iter().map(|&w| C64::cis(-w * t)).collect();
        let mut work = Work(ELEMENTARY * phases.len() as f64);
        let (mut ls, mut grads) = (Vec::new(), Vec::new());
        for c in node.channels() {
            ls.push(compose(n, c.components.iter().map(|p| (p.slot, &p.value)), &phases, &mut work));
            let mut grad = Mat::zeros(n, n);
            for p in &c.components {
                let ph = phases[p.slot];
                for idx in 0..n * n {
                    let mut x = C64::ZERO;
                    for (i, &vi) in velocity.iter().enumerate() {
                        x = x + p.gradient[i].data[idx].scale(vi);
                    }
                    grad.data[idx] = grad.data[idx].mul_add(x, ph);
                }
            }
            work += Work(3.0 * COMPLEX * (c.components.len() * n * n) as f64);
            grads.push(grad);
        }
        let (lc, w1) = mix(&ls, &self.basis.kraus, n);
        let (gs, w2) = mix(&grads, &self.basis.kraus, n);
        work += w1 + w2;
        let mut sum = 0.0;
        for (l, grad) in lc.iter().zip(&gs) {
            let (nl, w1) = l.norm2_bound();
            let (ng, w2) = grad.norm2_bound();
            work += w1 + w2;
            sum += 4.0 * nl * ng;
        }
        let (nv, w1) = self.basis.v.norm2_bound();
        let (nw, w2) = self.basis.w.norm2_bound();
        work += w1 + w2;
        let kappa = nv * nw;
        (sum * kappa * kappa, work)
    }
}

/// R_(ij),(ab) = Σ_c left_c[i][a]·right_c[j][b]* on the ground rows i, j < g (r × d, r = g²): one product
/// A·B† of A_(ia),c = left_c[i][a] and B_(jb),c = right_c[j][b] ((g·n) × channels each), read at ((i, j), (a, b)).
/// The refill's C (left = right = L_cV) and its derivative Ċ. Work: (g·n)²·channels `COMPLEX` and the moves.
fn refill(left: &[Mat], right: &[Mat], n: usize, g: usize) -> (Mat, Work) {
    let nc = left.len();
    let mut a = Mat::zeros(g * n, nc);
    let mut b = Mat::zeros(g * n, nc);
    for c in 0..nc {
        for i in 0..g {
            for x in 0..n {
                a[(i * n + x, c)] = left[c][(i, x)];
                b[(i * n + x, c)] = right[c][(i, x)];
            }
        }
    }
    let (prod, work) = Mat::mul(&a, &b.adjoint());
    let mut out = Mat::zeros(g * g, n * n);
    for i in 0..g {
        for j in 0..g {
            for x in 0..n {
                for y in 0..n {
                    out[(i * g + j, x * n + y)] = prod[(i * n + x, j * n + y)];
                }
            }
        }
    }
    (out, work + Work(MOVED * (3 * g * n * nc + g * g * n * n) as f64))
}

/// The channels' Kraus mixing T (channels × m) by their numerical rank (the coordinator's ruling of 2026-11-25; the
/// prototype's Gram–Schmidt, S §12.2, without its picked 1e-6): T an orthonormal basis of the span of u_j, u_j the
/// conjugated j-th entries of the channels side by side (the rows of A†, A's columns the vectorized channels), by
/// pivoted Gram–Schmidt twice over (CGS2); a remaining residual of norm ≤ γ_n·σ₁ (σ₁ the first pivot's norm, no
/// more than A's largest singular value) ends it. Then K = A·T keeps K·K† = A·A†, the refill Σ_c L_cρL_c†, exactly
/// on A·T·T† = A, and every product of one channel with another's beat or gradient alike. The dropped part: the
/// residuals' Σ‖r_j‖² = ‖A(I − TT†)‖_F², which bounds the dropped refill's trace norm on a unit-trace state (1/µs).
/// Work: per pivot two passes over the nonzero u_j, counted.
fn kraus(channels: &[Mat], n: usize) -> (Mat, f64, Work) {
    let nc = channels.len();
    let mut work = Work::default();
    let mut cols: Vec<Vec<C64>> = Vec::new();
    for j in 0..n * n {
        let u: Vec<C64> = channels.iter().map(|l| l.data[j].conj()).collect();
        if u.iter().any(|z| *z != C64::ZERO) {
            cols.push(u);
        }
    }
    work += Work(MOVED * (n * n * nc) as f64);
    let norm = |u: &[C64]| u.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let mut basis: Vec<Vec<C64>> = Vec::new();
    let mut first = 0.0;
    let tol = units::rounding(n.max(1));
    while basis.len() < nc {
        let (mut best, mut at) = (0.0, usize::MAX);
        for (j, u) in cols.iter().enumerate() {
            let x = norm(u);
            if x > best {
                (best, at) = (x, j);
            }
        }
        work += Work(3.0 * (cols.len() * nc) as f64);
        if basis.is_empty() {
            first = best;
        }
        if at == usize::MAX || best <= tol * first {
            break;
        }
        let q: Vec<C64> = cols[at].iter().map(|z| z.scale(1.0 / best)).collect();
        // Two passes: every residual less its part along q.
        for _ in 0..2 {
            for u in cols.iter_mut() {
                let mut dot = C64::ZERO;
                for (a, b) in q.iter().zip(u.iter()) {
                    dot = dot.mul_add(a.conj(), *b);
                }
                for (b, a) in u.iter_mut().zip(&q) {
                    *b = *b - *a * dot;
                }
            }
        }
        work += Work(4.0 * COMPLEX * (cols.len() * nc) as f64);
        // q itself against the basis (its rounding), and normalized.
        let mut q = q;
        for _ in 0..2 {
            for e in &basis {
                let mut dot = C64::ZERO;
                for (a, b) in e.iter().zip(q.iter()) {
                    dot = dot.mul_add(a.conj(), *b);
                }
                for (b, a) in q.iter_mut().zip(e) {
                    *b = *b - *a * dot;
                }
            }
        }
        let x = norm(&q);
        basis.push(q.into_iter().map(|z| z.scale(1.0 / x)).collect());
    }
    let dropped: f64 = cols.iter().map(|u| u.iter().map(|z| z.norm_sqr()).sum::<f64>()).sum();
    let m = basis.len();
    let mut t = Mat::zeros(nc, m);
    for (k, e) in basis.iter().enumerate() {
        for c in 0..nc {
            t[(c, k)] = e[c];
        }
    }
    (t, dropped, work)
}

/// K_k = Σ_c X_c·T_ck of matrices X_c (n × n each) by the Kraus mixing T (`kraus`). Work: n²·channels·m `COMPLEX`.
fn mix(xs: &[Mat], t: &Mat, n: usize) -> (Vec<Mat>, Work) {
    let m = t.cols;
    let mut out = vec![Mat::zeros(n, n); m];
    for (c, x) in xs.iter().enumerate() {
        for (k, o) in out.iter_mut().enumerate() {
            let w = t[(c, k)];
            if w == C64::ZERO {
                continue;
            }
            for (a, b) in o.data.iter_mut().zip(&x.data) {
                *a = a.mul_add(*b, w);
            }
        }
    }
    (out, Work(COMPLEX * (n * n * xs.len() * m) as f64))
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
