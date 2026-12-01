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
use super::rates::{channel_views, union, Part};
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
        let (g, work) = generator_at(node, t);
        let (sector, w) = Sector::of_generator(node, &g, eig, t)?;
        Ok((sector, work + w))
    }

    /// The sector of a node's channels on the generator `g` (n × n at time t) in place of the node's own: `of` with
    /// the generator given -- the step's K_f on the rest generator with the path's Doppler diagonal (AUDIT2_FINAL D13,
    /// `14_step.md` §7 steps 1–2). Precondition: `eig` the block decomposition of g's rest part, as `of`'s. Guarantee:
    /// as `of`'s, μ from g. Work: the closure's reads, μ and C (`refill`), counted.
    pub fn of_generator(node: &Node, g: &Mat, eig: &BlockEig, t: f64) -> Result<(Sector, Work), String> {
        let __t0 = std::time::Instant::now();
        let (spectrum, mut work) = spectrum_with(node, g, eig, t)?;
        super::piece(4, __t0);
        let __t0 = std::time::Instant::now();
        let n = node.dimension();
        let phases: Vec<C64> = node.beats().iter().map(|w| C64::cis(-w.value * t)).collect();
        // Each channel on its values' nonzeros, composed there, read off the node's sparse components.
        let _ = n;
        let views = channel_views(node);
        let mut sparse = Vec::with_capacity(views.len());
        for c in &views {
            let at = union(c.parts.iter().flat_map(|p| p.nonzero(None)));
            work += Work(MOVED * c.parts.iter().map(|p| p.at.len()).sum::<usize>() as f64);
            let mut l = vec![C64::ZERO; at.len()];
            for p in &c.parts {
                let ph = phases[p.slot];
                for (z, v) in l.iter_mut().zip(p.value_on(&at)) {
                    *z = z.mul_add(v, ph);
                }
            }
            if let Some(om) = frame_of(node) {
                for (z, &(a, b)) in l.iter_mut().zip(at.iter()) {
                    *z = *z * C64::cis((om[a as usize] - om[b as usize]) * t);
                }
            }
            work += Work(COMPLEX * (c.parts.len() * at.len()) as f64);
            sparse.push((at, l));
        }
        let terms: Vec<Refill<'_>> = sparse.iter().map(|(at, l)| Refill { at, mats: vec![l.as_slice()], pairs: vec![(0, 0, 1.0)] }).collect();
        super::piece(5, __t0);
        let __t0 = std::time::Instant::now();
        let (sector, w) = Sector::with_c(spectrum, &terms);
        super::piece(6, __t0);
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
        let (g, work) = generator_at(node, t);
        let (spectrum, w) = spectrum_with(node, &g, eig, t)?;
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
        let places = |m: &Mat| -> Vec<(usize, usize)> { (0..m.rows * m.cols).filter(|&e| m.data[e] != C64::ZERO).map(|e| (e / m.cols, e % m.cols)).collect() };
        let maps: Vec<Vec<(usize, usize)>> = channels.iter().chain(reach.iter().copied()).map(places).collect();
        let (spectrum, work) = spectrum_of(g, eig, t, &maps)?;
        let sparse: Vec<(Vec<(usize, usize)>, Vec<C64>)> = channels.iter().map(|l| sparse_of(l)).collect();
        let terms: Vec<Refill<'_>> = sparse.iter().map(|(at, l)| Refill { at, mats: vec![l.as_slice()], pairs: vec![(0, 0, 1.0)] }).collect();
        let (sector, w) = Sector::with_c(spectrum, &terms);
        Ok((sector, work + w))
    }

    /// The C part on a sector's μ part: C (r × d), C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*, channel by channel on its
    /// nonzeros (`refill`), not thresholded. Work: `refill`'s.
    fn with_c(spectrum: Spectrum, channels: &[Refill<'_>]) -> (Sector, Work) {
        let (c, work) = refill(&spectrum.basis, channels);
        static KRANK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *KRANK.get_or_init(|| std::env::var("ZLC_KRANK").is_ok()) {
            static K: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if K.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 300 == 0 {
                let b = &spectrum.basis;
                let (n, g) = (b.n, b.g);
                let dim = g * n;
                let mut m = Mat::zeros(dim, dim);
                for (row, &ij) in b.ground.iter().enumerate() {
                    if ij == usize::MAX { continue; }
                    let (i, j) = (ij / g, ij % g);
                    for (col, &(aa, bb)) in b.pairs.iter().enumerate() {
                        m[(i * n + aa, j * n + bb)] = c[(row, col)];
                    }
                }
                // Hermitian part (C = Σ ℓ⊗ℓ̄ makes M Hermitian PSD where every (i,a),(j,b) is a place).
                let mut h = Mat::zeros(dim, dim);
                for x in 0..dim { for y in 0..dim { h[(x, y)] = (m[(x, y)] + m[(y, x)].conj()).scale(0.5); } }
                if let Ok((e, _)) = motion_core::eigh(&h) {
                    let top = e.values.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                    let count = |tol: f64| e.values.iter().filter(|v| v.abs() > tol * top).count();
                    let herm_err = (0..dim * dim).map(|k| (m.data[k] - h.data[k]).norm_sqr()).sum::<f64>().sqrt();
                    eprintln!("KRANK channels {} r {} d {}: Kronecker rank of C (eigenvalues above 1e-3, 1e-6, 1e-10, 1e-14 of the top {:.3e}): {} {} {} {}; anti-Hermitian part {:.2e}", channels.len(), c.rows, c.cols, top, count(1e-3), count(1e-6), count(1e-10), count(1e-14), herm_err);
                }
            }
        }
        let Spectrum { dimension, mu, ground_like, basis, t } = spectrum;
        (Sector { dimension, mu, c, ground_like, basis, t }, work)
    }
}

/// The node's generator at time t, Ĝ(t) = Σ_k Ĝ_k e^{−iΩ_k t} (`Sector::of`, `Sector::spectrum`; the step's K_f
/// composes it here too). Work: S·n² `COMPLEX`.
pub fn generator_at(node: &Node, t: f64) -> (Mat, Work) {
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
    if let Some(om) = frame_of(node) {
        for a in 0..n {
            for c in 0..n {
                g.data[a * n + c] = g.data[a * n + c] * C64::cis((om[a] - om[c]) * t);
            }
            g.data[a * n + a] = g.data[a * n + a] - C64::real(om[a]);
        }
    }
    (g, work)
}

/// The μ part of a node's channels on the generator g (`Sector::spectrum`, `Sector::of_generator`). Work: counted.
fn spectrum_with(node: &Node, g: &Mat, eig: &BlockEig, t: f64) -> Result<(Spectrum, Work), String> {
    let n = node.dimension();
    // The channels' components, sparse: their values on the ground rows alone; the closure follows each value's
    // and each gradient's nonzero places apart, as the dense matrices' structure.
    let views = channel_views(node);
    let mut maps: Vec<Vec<(usize, usize)>> = Vec::new();
    for (c, ch) in views.iter().enumerate() {
        for p in &ch.parts {
            if let Some((i, _)) = p.nonzero(None).find(|&(i, _)| i >= GROUND.min(n)) {
                return Err(format!("channel {c} lands on state {i}, not a ground state"));
            }
            maps.push(p.nonzero(None).collect());
            for i in 0..3 {
                maps.push(p.nonzero(Some(i)).collect());
            }
        }
    }
    spectrum_of(g, eig, t, &maps)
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

/// The μ part of the generator `g` (n × n, at time t) on the dressed basis `eig`, the closure following `maps`' (each
/// a matrix's nonzero places (row, column)) structure (`Sector::spectrum`, `Sector::build`). Work: counted.
fn spectrum_of(g: &Mat, eig: &BlockEig, t: f64, maps: &[Vec<(usize, usize)>]) -> Result<(Spectrum, Work), String> {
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
    // targets[c][X]: the blocks channel c reaches from block X (a nonzero (i, a), a in X, reaches blk(i)).
    let targets: Vec<Vec<Vec<usize>>> = maps
        .iter()
        .map(|l| {
            let mut to = vec![false; nb * nb];
            for &(i, a) in l {
                to[block_of[a] * nb + block_of[i]] = true;
            }
            (0..nb).map(|x| (0..nb).filter(|&k| to[x * nb + k]).collect()).collect()
        })
        .collect();
    work += Work(maps.iter().map(|l| l.len() + nb * nb).sum::<usize>() as f64);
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

    /// LIMIT-G round 9 (ZLC_REC2): `embed` on the places `at` (indices into the sector's places) alone: (WρW†)_ij =
    /// Σ_l (Wρ)_il·conj(W_jl), the rows of Wρ made only for the places' distinct i. Guarantee: `take(embed(ρ).0, at)`
    /// to the rounding of the products' order. Work: |I|·n² + |at|·n complex multiply-adds, counted.
    pub fn embed_at(&self, rho: &Mat, at: &[usize]) -> (Vec<C64>, Work) {
        let n = self.basis.n;
        let w = &self.basis.w;
        let mut row_of = vec![usize::MAX; n];
        let mut rows: Vec<Vec<C64>> = Vec::new();
        let mut out = Vec::with_capacity(at.len());
        for &p in at {
            let k = self.basis.full[p];
            let (i, j) = (k / n, k % n);
            if row_of[i] == usize::MAX {
                row_of[i] = rows.len();
                let mut r = vec![C64::ZERO; n];
                for kk in 0..n {
                    let wik = w.data[i * n + kk];
                    if wik == C64::ZERO {
                        continue;
                    }
                    let rr = &rho.data[kk * n..(kk + 1) * n];
                    for (x, y) in r.iter_mut().zip(rr) {
                        *x = x.mul_add(wik, *y);
                    }
                }
                rows.push(r);
            }
            let r = &rows[row_of[i]];
            let wj = &w.data[j * n..(j + 1) * n];
            let mut z = C64::ZERO;
            for (x, y) in r.iter().zip(wj) {
                z = z.mul_add(*x, y.conj());
            }
            out.push(z);
        }
        (out, Work(COMPLEX * (rows.len() * n * n + at.len() * n) as f64))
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

    /// L̂̇ = ∂ₜL̂ + v·∇L̂ at the sector's t, made once a node (spec 16 §9.3 F6): Â_X = W_X·(−iĠ_lab|_X)·V_X per block and
    /// Ċ (r × d) = Σ_c [(L̇_cV)⊗conj(L_cV) + (L_cV)⊗conj(L̇_cV)] on the ground rows, from the node's `Rates` (its Ġ_lab,
    /// L_c, L̇_c; the jumps' gradients always in, 16 §7.1). `DerivOp::apply` takes it to columns. Precondition: `rates`
    /// of this sector's node at its t. Work: 2b_X³ per block, the L_cV, L̇_cV, the per-pair refill products, counted.
    pub fn derivative_op(&self, rates: &Rates) -> (DerivOp, Work) {
        let (ahat, mut work) = self.dressed_blocks(&rates.gdot);
        // L̇⊗L̄ + L⊗L̇̄ per channel on its nonzeros (L and L̇ on one pattern).
        let terms: Vec<Refill<'_>> = rates.channels.iter().map(|ch| Refill { at: &ch.at, mats: vec![&ch.l, &ch.ldot], pairs: vec![(1, 0, 1.0), (0, 1, 1.0)] }).collect();
        let (c, w) = refill(&self.basis, &terms);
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
        let (gdd, sparse, mut work) = second_parts(self.basis.n, prev, cur, next)?;
        let (ahat, w) = self.dressed_blocks(&gdd);
        work += w;
        // L̈⊗L̄ + 2L̇⊗L̇̄ + L⊗L̈̄ per channel.
        let terms: Vec<Refill<'_>> = sparse.iter().map(|(at, [ldd, ldot, l])| Refill { at, mats: vec![ldd, ldot, l], pairs: vec![(0, 2, 1.0), (1, 1, 2.0), (2, 0, 1.0)] }).collect();
        let (c, w) = refill(&self.basis, &terms);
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
    pub(super) c: Mat,
}

/// `DerivOp::apply`'s buffers on this thread (its pairs' gathers, products and Â_Y†): sized by the largest pair met,
/// never shrunk; written before read. `apply` makes no nested call for the same thread.
#[derive(Default)]
struct ApplyScratch {
    wide: Mat,
    tall: Mat,
    left: Mat,
    right: Mat,
    adjoint: Mat,
}

thread_local! {
    static APPLY: std::cell::RefCell<ApplyScratch> = std::cell::RefCell::new(ApplyScratch::default());
}

/// `m` shaped rows × cols on its own buffer (its entries as they were: every one is written before it is read).
fn shape(m: &mut Mat, rows: usize, cols: usize) {
    m.rows = rows;
    m.cols = cols;
    m.data.resize(rows * cols, C64::ZERO);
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
        // The pairs' gathers, products and Â_Y† on this thread's buffers, reused from pair to pair and node to node
        // (every entry written before it is read): no allocation once they hold the largest pair.
        APPLY.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let ApplyScratch { wide, tall, left, right, adjoint } = &mut *scratch;
            for &(x, y, offset) in &basis.pair_blocks {
                let (bx, by) = (basis.blocks[x].1, basis.blocks[y].1);
                shape(wide, bx, by * k);
                shape(tall, bx * k, by);
                for a in 0..bx {
                    for b in 0..by {
                        for j in 0..k {
                            let z = m[(offset + a * by + b, j)];
                            wide[(a, j * by + b)] = z;
                            tall[(j * bx + a, b)] = z;
                        }
                    }
                }
                let ay = &self.ahat[y];
                shape(adjoint, ay.cols, ay.rows);
                for i in 0..ay.rows {
                    for j in 0..ay.cols {
                        adjoint.data[j * ay.rows + i] = ay.data[i * ay.cols + j].conj();
                    }
                }
                let w1 = Mat::mul_into(&self.ahat[x], wide, left);
                let w2 = Mat::mul_into(tall, adjoint, right);
                work += w1 + w2 + Work(3.0 * MOVED * (bx * by * k) as f64);
                for a in 0..bx {
                    for b in 0..by {
                        for j in 0..k {
                            out[(offset + a * by + b, j)] = left[(a, j * by + b)] + right[(j * bx + a, b)];
                        }
                    }
                }
            }
        });
        let (cm, w) = Mat::mul(&self.c, m);
        work += w;
        let every: Vec<usize> = (0..d).collect();
        let (landed, w) = basis.land(&cm, &every);
        work += w;
        work += out.add_scaled(C64::ONE, &landed);
        (out, work)
    }
}

/// One channel's part of a refill (`refill`): its pattern of nonzeros (row, column), row-major ascending, rows below
/// g; its matrices on that pattern; and the weighted pairs (left, right, w) of matrices whose
/// w·(left·V)⊗conj(right·V) it adds.
pub(super) struct Refill<'a> {
    pub at: &'a [(usize, usize)],
    pub mats: Vec<&'a [C64]>,
    pub pairs: Vec<(usize, usize, f64)>,
}

/// R_(ij),(ab) = Σ_c Σ_pairs w·(left_cV)_ia·(right_cV)_jb* on the sector's ground pairs (i, j) and places (a, b): the
/// refill's C (left = right = L_c) and its derivatives (spec 16 §2), channel by channel on its nonzeros (the
/// coordinator's ruling, round 14): each matrix's rows R_c times V from its nonzeros (n per nonzero), then a pair
/// adds only on the ground pairs (i, j) with i, j ∈ R_c, d places each -- per ground pair and member block pair one
/// matrix product over the pairs that reach it (round 16). Work: Σ_c (nnz_c·n per matrix + |R_c|²·d per
/// pair) `COMPLEX` and the gathers' moves, the ground pairs off the sector skipped uncounted.
fn refill(basis: &Basis, terms: &[Refill<'_>]) -> (Mat, Work) {
    let (n, g) = (basis.n, basis.g);
    let d = basis.full.len();
    let r = basis.ground.len();
    let mut out = Mat::zeros(r, d);
    let mut work = 0.0;
    // Per term: the slot of each ground row in R_c (usize::MAX off it) and each matrix's rows R_c times V,
    // m[x, a] = Σ_k M_(R_x)k V_ka.
    let mut slots: Vec<Vec<usize>> = Vec::with_capacity(terms.len());
    let mut products: Vec<Vec<Vec<C64>>> = Vec::with_capacity(terms.len());
    for term in terms {
        let mut slot = vec![usize::MAX; g];
        let mut nr = 0;
        for &(i, _) in term.at {
            debug_assert!(i < g, "a channel's row past the ground states");
            if slot[i] == usize::MAX {
                slot[i] = nr;
                nr += 1;
            }
        }
        products.push(
            term.mats
                .iter()
                .map(|vals| {
                    let mut m = vec![C64::ZERO; nr * n];
                    for (&(i, k), &z) in term.at.iter().zip(vals.iter()) {
                        let (row, v) = (&mut m[slot[i] * n..(slot[i] + 1) * n], &basis.v.data[k * n..(k + 1) * n]);
                        for (e, x) in row.iter_mut().zip(v) {
                            *e = e.mul_add(z, *x);
                        }
                    }
                    m
                })
                .collect(),
        );
        work += COMPLEX * (term.mats.len() * term.at.len() * n) as f64;
        slots.push(slot);
    }
    // Per sector ground pair (i, j): the terms' pairs with i, j ∈ R_c, then per member block pair one product
    // A·B, A[a, c] = w·(left_cV)_ia (b_X × the pairs), B[c, b] = (right_cV)_jb* (the pairs × b_Y).
    let mut picked: Vec<(&[C64], &[C64], f64)> = Vec::new();
    let (mut a, mut b, mut prod) = (Mat::default(), Mat::default(), Mat::default());
    for (gi, &fg) in basis.ground.iter().enumerate() {
        let (i, j) = (fg / g, fg % g);
        picked.clear();
        for (t, term) in terms.iter().enumerate() {
            let (x, y) = (slots[t][i], slots[t][j]);
            if x == usize::MAX || y == usize::MAX {
                continue;
            }
            for &(left, right, w) in &term.pairs {
                picked.push((&products[t][left][x * n..(x + 1) * n], &products[t][right][y * n..(y + 1) * n], w));
            }
        }
        if picked.is_empty() {
            continue;
        }
        let k = picked.len();
        let row = &mut out.data[gi * d..(gi + 1) * d];
        for &(bx_, by_, offset) in &basis.pair_blocks {
            let ((sx, lx), (sy, ly)) = (basis.blocks[bx_], basis.blocks[by_]);
            (a.rows, a.cols, b.rows, b.cols) = (lx, k, k, ly);
            a.data.resize(lx * k, C64::ZERO);
            b.data.resize(k * ly, C64::ZERO);
            for (c, &(lrow, rrow, w)) in picked.iter().enumerate() {
                for la in 0..lx {
                    a.data[la * k + c] = if w == 1.0 { lrow[sx + la] } else { lrow[sx + la].scale(w) };
                }
                for lb in 0..ly {
                    b.data[c * ly + lb] = rrow[sy + lb].conj();
                }
            }
            Mat::mul_into(&a, &b, &mut prod);
            row[offset..offset + lx * ly].copy_from_slice(&prod.data);
        }
        work += (COMPLEX * d as f64 + MOVED * (2 * n) as f64) * k as f64;
    }
    (out, Work(work))
}

/// A dense matrix's nonzeros (`refill`'s form): the pattern row-major and the values.
fn sparse_of(m: &Mat) -> (Vec<(usize, usize)>, Vec<C64>) {
    let n = m.cols;
    m.data.iter().enumerate().filter(|(_, z)| **z != C64::ZERO).map(|(e, z)| ((e / n, e % n), *z)).unzip()
}

/// Values on the pattern `from` (row-major ascending) spread onto the larger pattern `to` (ascending, holding
/// `from`), nought elsewhere.
fn spread(from: &[(usize, usize)], vals: &[C64], to: &[(usize, usize)]) -> Vec<C64> {
    let mut out = vec![C64::ZERO; to.len()];
    let mut k = 0;
    for (place, z) in from.iter().zip(vals) {
        while to[k] != *place {
            k += 1;
        }
        out[k] = *z;
    }
    out
}

/// The first difference at the middle node of three values on one pattern (`second_derivative_op`'s, non-uniform
/// spacing; one-sided at a path's end), the times [prev, cur, next].
fn sparse_diff(prev: Option<Vec<C64>>, cur: &[C64], next: Option<Vec<C64>>, t: [Option<f64>; 3]) -> Vec<C64> {
    let t0 = t[1].expect("the node's time");
    match (prev, next) {
        (Some(fm), Some(fp)) => {
            let (h1, h2) = (t0 - t[0].unwrap(), t[2].unwrap() - t0);
            let den = h1 * h2 * (h1 + h2);
            (0..cur.len()).map(|e| ((fp[e] - cur[e]).scale(h1 * h1) + (cur[e] - fm[e]).scale(h2 * h2)).scale(1.0 / den)).collect()
        }
        (Some(fm), None) => {
            let h = t0 - t[0].unwrap();
            (0..cur.len()).map(|e| (cur[e] - fm[e]).scale(1.0 / h)).collect()
        }
        (None, Some(fp)) => {
            let h = t[2].unwrap() - t0;
            (0..cur.len()).map(|e| (fp[e] - cur[e]).scale(1.0 / h)).collect()
        }
        (None, None) => vec![C64::ZERO; cur.len()],
    }
}

/// R_(ij),(ab) = Σ_c (left_cV)_ia·(right_cV)_jb* on the sector's ground pairs (i, j) and places (a, b), of lab
/// matrices landing on the ground states (rows i < g alone), dense: the tests' reference of `refill`. Of the two
/// ways the one of fewer counts:
/// - by the outer product: the ground rows times V, g·n² a matrix, then per member pair (X, Y) one product
///   A_X·B_Y† of A_X[(i, a), c] = (left_cV)_ia, B_Y[(j, b), c] = (right_cV)_jb: Σ_pairs g²·b_X·b_Y = g²·d a matrix;
/// - by the bare rows: R_(ij),(kl) = Σ_c left_c[i][k]·right_c[j][l]* from the nonzero entries (the channels are
///   sparse: a dipole's few), then per row and pair V_Xᵀ·R_XY·V̄_Y: Σ nnz_l·nnz_r + r·T_blk, T_blk = Σ_pairs
///   (b_X²·b_Y + b_X·b_Y²).
/// Work: the chosen way's, counted.
#[cfg(test)]
pub(super) fn refill_dense(basis: &Basis, left: &[Mat], right: &[Mat]) -> (Mat, Work) {
    refill_by(basis, left, right, None)
}

/// `refill_dense` by the way of fewer counts, or by the outer product (`Some(true)`) or the bare rows (`Some(false)`)
/// where told (the tests' dense reference of `refill`, the one before the channels were taken on their nonzeros).
#[cfg(test)]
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

/// A channel at time t, dense (the tests' reference): Σ_k L_c⁽ᵏ⁾e^{−iΩ_k t} of its components (slot, value). Work: n² `COMPLEX` a component.
#[cfg(test)]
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

/// LIMIT-G: the rotating frame ω_s (rad/µs, one per node state) in which the generator's beats are as static as can
/// be (weighted least squares over the slots' off-diagonal elements, ω_a − ω_b = Ω_k), fixed per state count for the
/// run; none unless ZLC_ROTFRAME is set or the node has no beat.
pub fn frame_of(node: &Node) -> Option<std::sync::Arc<Vec<f64>>> {
    static ROT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ROT.get_or_init(|| std::env::var("ZLC_ROTFRAME").is_ok()) {
        return None;
    }
    let beats = node.beats();
    if beats.iter().all(|b| b.value == 0.0) {
        return None;
    }
    static CACHE: std::sync::Mutex<Vec<(usize, std::sync::Arc<Vec<f64>>)>> = std::sync::Mutex::new(Vec::new());
    let n = node.dimension();
    if let Some(f) = CACHE.lock().unwrap().iter().find(|(m, _)| *m == n).map(|x| x.1.clone()) {
        return Some(f);
    }
    let mut nm = vec![0.0f64; n * n];
    let mut rhs = vec![0.0f64; n];
    let mut top = 0.0f64;
    for k in 0..beats.len() {
        for x in node.generator(k) {
            top = top.max(x.norm_sqr());
        }
    }
    for (k, b) in beats.iter().enumerate() {
        let gk = node.generator(k);
        for a in 0..n {
            for c in 0..n {
                if a == c {
                    continue;
                }
                let w = gk[a * n + c].norm_sqr();
                if w <= 1e-24 * top {
                    continue;
                }
                nm[a * n + a] += w;
                nm[c * n + c] += w;
                nm[a * n + c] -= w;
                nm[c * n + a] -= w;
                rhs[a] += w * b.value;
                rhs[c] -= w * b.value;
            }
        }
    }
    let tr: f64 = (0..n).map(|a| nm[a * n + a]).sum::<f64>() / n as f64;
    for a in 0..n {
        nm[a * n + a] += 1e-9 * tr.max(1e-300);
    }
    // Gaussian elimination.
    let mut m = nm;
    let mut y = rhs;
    for col in 0..n {
        let p = (col..n).max_by(|&i, &j| m[i * n + col].abs().total_cmp(&m[j * n + col].abs())).unwrap();
        if p != col {
            for k in 0..n {
                m.swap(col * n + k, p * n + k);
            }
            y.swap(col, p);
        }
        let piv = m[col * n + col];
        if piv == 0.0 {
            continue;
        }
        for r in 0..n {
            if r != col {
                let f = m[r * n + col] / piv;
                if f != 0.0 {
                    for k in 0..n {
                        m[r * n + k] -= f * m[col * n + k];
                    }
                    y[r] -= f * y[col];
                }
            }
        }
    }
    let omega: Vec<f64> = (0..n).map(|a| if m[a * n + a] != 0.0 { y[a] / m[a * n + a] } else { 0.0 }).collect();
    // The residual: per slot the largest |Ω_k − (ω_a − ω_b)| over elements above 1e-6 of the largest, with its size.
    let mut report = Vec::new();
    for (k, b) in beats.iter().enumerate() {
        let gk = node.generator(k);
        let (mut worst, mut amp) = (0.0f64, 0.0f64);
        let mut diag_amp = 0.0f64;
        for a in 0..n {
            for c in 0..n {
                let v = gk[a * n + c].norm_sqr().sqrt();
                if a == c {
                    if b.value != 0.0 { diag_amp = diag_amp.max(v); }
                    continue;
                }
                if v * v <= 1e-12 * top {
                    continue;
                }
                let r = (b.value - (omega[a] - omega[c])).abs();
                if r * v > worst * amp.max(1e-300) || worst == 0.0 {
                    if r > 1e-9 { worst = r; amp = v; }
                }
            }
        }
        report.push(format!("slot {k} Ω {:.3}: worst residual {:.3e} rad/µs on |G| {:.2e}, diagonal |G| {:.2e}", b.value, worst, amp, diag_amp));
    }
    eprintln!("ROTFRAME n {n}: ω = {:?}; {}", omega.iter().map(|w| format!("{w:.3}")).collect::<Vec<_>>(), report.join("; "));
    let f = std::sync::Arc::new(omega);
    CACHE.lock().unwrap().push((n, f.clone()));
    Some(f)
}

/// LIMIT-M3 (item 2): `second_parts`' G̈ at the flat places `places` (row·n + column) alone, into `out` -- the same
/// arithmetic element by element, no n × n matrix made (the prototype reads G̈ on its touched blocks only). `Err` as
/// `second_parts`.
pub fn second_gdd_at(prev: Option<&Rates>, cur: &Rates, next: Option<&Rates>, places: &[usize], out: &mut [C64]) -> Result<(), String> {
    if prev.is_none() && next.is_none() {
        return Err("the second derivative wants a neighbouring node".into());
    }
    for other in [prev, next].into_iter().flatten() {
        if other.g.len() != cur.g.len() || other.parts.len() != cur.parts.len() || other.parts.iter().zip(&cur.parts).any(|(a, b)| a.len() != b.len()) {
            return Err("the neighbouring node's slots or channels differ".into());
        }
    }
    for z in out.iter_mut() {
        *z = C64::ZERO;
    }
    let half = C64::new(0.0, -0.5);
    // `second_parts`' `diff`, one element: first (second = false) or second difference of f at the three nodes.
    let w = match (prev, next) {
        (Some(p), Some(q)) => {
            let (h1, h2) = (cur.t - p.t, q.t - cur.t);
            (h1, h2, h1 * h2 * (h1 + h2))
        }
        (Some(p), None) => (cur.t - p.t, 0.0, 0.0),
        (None, Some(q)) => (0.0, q.t - cur.t, 0.0),
        (None, None) => unreachable!(),
    };
    let diff = |fm: Option<C64>, f0: C64, fp: Option<C64>, second: bool| -> C64 {
        match (fm, fp) {
            (Some(fm), Some(fp)) => {
                let (h1, h2, den) = w;
                let (up, down) = (fp - f0, f0 - fm);
                if second {
                    (up.scale(h1) - down.scale(h2)).scale(2.0 / den)
                } else {
                    (up.scale(h1 * h1) + down.scale(h2 * h2)).scale(1.0 / den)
                }
            }
            (Some(fm), None) if !second => (f0 - fm).scale(1.0 / w.0),
            (None, Some(fp)) if !second => (fp - f0).scale(1.0 / w.1),
            _ => C64::ZERO,
        }
    };
    for k in 0..cur.g.len() {
        let rate = C64::new(0.0, -cur.beats[k]);
        let ph = cur.phases[k];
        for (o, &idx) in out.iter_mut().zip(places) {
            let a_dot = diff(prev.map(|r| r.a[k].data[idx]), cur.a[k].data[idx], next.map(|r| r.a[k].data[idx]), false);
            let (dm, d0, dp) = (prev.map(|r| r.decay[k].data[idx]), cur.decay[k].data[idx], next.map(|r| r.decay[k].data[idx]));
            let g1 = diff(dm, d0, dp, false);
            let g2 = diff(dm, d0, dp, true);
            let gk_dot = cur.a[k].data[idx] + half * g1;
            let gk_ddot = a_dot + half * g2;
            let x = rate * rate * cur.g[k].data[idx] + (rate * gk_dot).scale(2.0) + gk_ddot;
            *o = o.mul_add(x, ph);
        }
    }
    Ok(())
}

/// LIMIT-M3 (item 2): `second_parts`' L̈_c of channel `c` where the neighbours' patterns are the node's own (the
/// common case; their union is then the node's pattern, and L̇_c, L_c there are the node's `ChannelRates`): into
/// `ldd` on the node's pattern, the same arithmetic element by element, no vector made. False (nothing written)
/// where a neighbour's pattern differs -- the caller takes `second_parts`. Precondition: `second_gdd_at`'s checks
/// passed.
pub fn second_ldd_same(prev: Option<&Rates>, cur: &Rates, next: Option<&Rates>, c: usize, ldd: &mut Vec<C64>) -> bool {
    let at = &cur.channels[c].at;
    for o in [prev, next].into_iter().flatten() {
        if o.channels[c].at != *at {
            return false;
        }
    }
    let m = at.len();
    ldd.clear();
    ldd.resize(m, C64::ZERO);
    let t0 = cur.t;
    for (j, part) in cur.parts[c].iter().enumerate() {
        let rate = C64::new(0.0, -cur.beats[part.slot]);
        let ph = cur.phases[part.slot];
        let (value, grad) = (&part.value, &part.grad);
        let gm = prev.map(|r| &r.parts[c][j].grad);
        let gp = next.map(|r| &r.parts[c][j].grad);
        for e in 0..m {
            // `sparse_diff` at e.
            let l_dot = match (gm, gp) {
                (Some(fm), Some(fp)) => {
                    let (h1, h2) = (t0 - prev.unwrap().t, next.unwrap().t - t0);
                    let den = h1 * h2 * (h1 + h2);
                    ((fp[e] - grad[e]).scale(h1 * h1) + (grad[e] - fm[e]).scale(h2 * h2)).scale(1.0 / den)
                }
                (Some(fm), None) => (grad[e] - fm[e]).scale(1.0 / (t0 - prev.unwrap().t)),
                (None, Some(fp)) => (fp[e] - grad[e]).scale(1.0 / (next.unwrap().t - t0)),
                (None, None) => C64::ZERO,
            };
            let x = rate * rate * value[e] + (rate * grad[e]).scale(2.0) + l_dot;
            ldd[e] = ldd[e].mul_add(x, ph);
        }
    }
    true
}

/// LIMIT-M2 (research; the selection's prototype reads it too): L̂̈'s raw parts at a node from its Rates and its
/// neighbours' (`Sector::second_derivative_op`'s first half, moved here unchanged): G̈_lab (n × n) and per channel its
/// union pattern with L̈_c, L̇_c, L_c there. `Err` as `second_derivative_op`. Work: counted as there.
#[allow(clippy::type_complexity)]
pub fn second_parts(n: usize, prev: Option<&Rates>, cur: &Rates, next: Option<&Rates>) -> Result<(Mat, Vec<(Vec<(usize, usize)>, [Vec<C64>; 3])>, Work), String> {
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
    // L̈_c per channel on the union of the three nodes' patterns (a neighbour's nonzeros may differ), its
    // components' gradients differenced there.
    let mut sparse: Vec<(Vec<(usize, usize)>, [Vec<C64>; 3])> = Vec::with_capacity(cur.parts.len());
    for (c, comps) in cur.parts.iter().enumerate() {
        let mut at: Vec<(usize, usize)> = [prev, Some(cur), next].into_iter().flatten().flat_map(|r| r.channels[c].at.iter().copied()).collect();
        at.sort_unstable();
        at.dedup();
        let m = at.len();
        let mut ldd = vec![C64::ZERO; m];
        for (j, part) in comps.iter().enumerate() {
            let rate = C64::new(0.0, -cur.beats[part.slot]);
            let ph = cur.phases[part.slot];
            let on = |r: &Rates, f: &dyn Fn(&Part) -> &Vec<C64>| spread(&r.channels[c].at, f(&r.parts[c][j]), &at);
            let (value, grad) = (on(cur, &|p| &p.value), on(cur, &|p| &p.grad));
            let l_dot = sparse_diff(prev.map(|r| on(r, &|p| &p.grad)), &grad, next.map(|r| on(r, &|p| &p.grad)), [prev.map(|r| r.t), Some(cur.t), next.map(|r| r.t)]);
            for e in 0..m {
                let x = rate * rate * value[e] + (rate * grad[e]).scale(2.0) + l_dot[e];
                ldd[e] = ldd[e].mul_add(x, ph);
            }
            work += Work((9.0 * COMPLEX + 3.0 * MOVED) * m as f64);
        }
        let l = spread(&cur.channels[c].at, &cur.channels[c].l, &at);
        let ldot = spread(&cur.channels[c].at, &cur.channels[c].ldot, &at);
        work += Work(2.0 * MOVED * m as f64);
        sparse.push((at, [ldd, ldot, l]));
    }
    Ok((gdd, sparse, work))
}
