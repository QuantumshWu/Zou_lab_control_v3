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

use super::rates::{channel_views, union};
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
        let (spectrum, mut work) = spectrum_with(node, g, eig, t)?;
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
            work += Work(COMPLEX * (c.parts.len() * at.len()) as f64);
            sparse.push((at, l));
        }
        let terms: Vec<Refill<'_>> = sparse.iter().map(|(at, l)| Refill { at, mats: vec![l.as_slice()], pairs: vec![(0, 0, 1.0)] }).collect();
        let (sector, w) = Sector::with_c(spectrum, &terms);
        Ok((sector, work + w))
    }

    /// The C part on a sector's μ part: C (r × d), C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*, channel by channel on its
    /// nonzeros (`refill`), not thresholded. Work: `refill`'s.
    fn with_c(spectrum: Spectrum, channels: &[Refill<'_>]) -> (Sector, Work) {
        let (c, work) = refill(&spectrum.basis, channels);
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





