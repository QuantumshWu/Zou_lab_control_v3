//! The exact fold's solver (spec `16_refold_paths.md` §2–§3, §5, §6, §8), shared by the selection and the force
//! noise's fast part. Owner (`20_ownership.md` §1–§2) of the sector, C and B's landing (`Sector::of`), "精确折叠 X、Y、Λ、
//! 𝒮 的求解" (`fold_slow`, `solve_s`, `dual`), L̂̇, L̂̈ (`Sector::derivative_op`, `second_derivative_op`), the Rates
//! (`Rates::of`), "分得开" (`separated`), τ_mem (`memory`) and "力噪声的快部分 K_f" (`fast_noise`).
//!
//! **The frame** (§2): on a sector ρ̇ = Lρ, L = L₀ + R (no-jump evolution and refill), the sector the ground blocks'
//! diagonal pairs closed under the jumps. In the dressed basis (the node's block decomposition, `blocks.rs`)
//! L̂ = diag(μ) + B·C, B the Kronecker form of W's ground columns (never dense, `kron.rs`), C from the model's jump
//! operators pair by pair (`sector.rs`). The generator A = −i(Ĝ − c_g), c_g the real mean of all ground diagonals,
//! cancelling exactly in Aρ + ρA† and in μ = ν_a + ν_b*.
//!
//! **The slow invariant subspace** (§3.1): the graph {[ρ_P; Xρ_P]}, X (q × s) solving L_QP + L_QQ·X = X·(L_PP + L_PQ·X);
//! Λ = L_PP + L_PQ·X (Stewart 1973). With L_PP = diag(μ_S) + B_S·C_S, L_PQ = B_S·C_F, L_QP = B_F·C_S,
//! L_QQ = diag(μ_F) + B_F·C_F: diag(μ_F)·X − X·diag(μ_S) = (X·B_S − B_F)·W, W = C_S + C_F·X (r × s).
//!
//! **The map** (§3.2, `fold_slow`): X₁ = −(B_F·C_S) ⊘ (μ_f − μ_s) in closed form; W = C_S + C_F·X_k, Z = B·W (Kronecker),
//! X*_{k+1} = (X_k·Z_S − Z_F) ⊘ (μ_f − μ_s); the second plain, Anderson(5) from the third; stopped where the ratio of
//! successive changes falls below `MAP_AGAIN` or at round-off (`iterate.rs`). The value X̃ = X_k, Λ_k = diag(μ_S) +
//! Z_S(X_k) from the map's own product; ΔX̃ = X_{k+1} − X_k only for the caller's sufficiency reading (§7.4). The trace
//! is exact at the fixed point alone (ℓ_kᵀ·Λ_k = −1_Qᵀ·Ric(X_k)); the readings normalize by the lifted trace and the
//! memory time removes the trace mode.
//!
//! **𝒮** (§3.3, `solve_s`): 𝒮(Y) = (L_QQ − X·L_PQ)·Y − Y·Λ = diag(μ_F)·Y − Y·diag(μ_S) + N(Y),
//! N(Y) = (B·C_F·Y)_F − X̃·(B·C_F·Y)_S − Y·Z_S, inverted by every later solve by Y ← (G − N(Y)) ⊘ (μ_f − μ_s) from
//! Y₁ = G ⊘ (μ_f − μ_s), stopped from the second step on by the module's rule: the value the last iterate Y_{k+1} (the
//! second step's on, so it holds the refill N(Y)), r_s = (B·C_F·Y_{k+1})_S by one refill product of its own, error its
//! own last change |D|·max(1, c/(1 − c)) (`iterate::after_last`); sep ‖G‖/‖Y_{k+1}‖ where ‖G‖ > γ_d·scale. The
//! prototype's rule (impl-s refold.rs l.933–977, l.1069–1080): one N where the first ratio is below `MAP_AGAIN`.
//!
//! **The dual** (§3.4, `dual`, at the start and landing nodes): Y₁ = (B_S·C_F) ⊘ (μ_f − μ_s)ᵀ, V = C_F + C_S·Y_k,
//! Y*_{k+1} = [(B_S − Y_k·B_F)·V] ⊘ (μ_f − μ_s)ᵀ by the same rule, the value Y_k; Λ_F = diag(μ_F) + B_F·V kept at rank r
//! (`FastBlock`); sep ‖B_S·V‖/‖Y‖.
//!
//! **Separated** (§5), the one judgement: the map and every solve converged (else no Fold or Solved exists), and P's
//! displacement max_j min_s |λ_j − μ_s| < sep_node, the least of the node's sep readings (no reading: Λ's eigenvalues'
//! least distance to μ_F); its eig(Λ_k) handed to τ_mem and ν_min.
//!
//! **K_f** (§8): `fast_noise` from (X, Y, Λ_F) in closed form (`14_step.md` §7 step 5), the fast coordinate's factor
//! made once a fold (`fast_solve`), the smaller of the q- and the s-dimensional forms.

pub mod iterate;
mod kron;
mod rates;
mod sector;

pub use kron::FastBlock;
pub use rates::{channel_views, union, ChannelRates, ChannelView, PartView, Rates};
pub use sector::{generator_at, second_gdd_at, second_ldd_same, second_parts, DerivOp};

use iterate::{after_last, before_last, fixed_point, frobenius};
use motion_core::{eig, units, Eig, Herm, Lu, Mat, Work, COMPLEX, C64, DIVISION, MOVED};
use std::sync::Arc;

/// A Liouville sector in the dressed basis: L̂ = diag(μ) + B·C (spec §2), borrowed from a node and its block
/// decomposition, owning what it hands out.
///
/// **The basis and the change of coordinates are owned here alone**, shared by the selection and the step's fast
/// part. The sector is the closure of the ground blocks' diagonal pairs under the jumps: a place (a, b) is a pair of
/// dressed-state indices, the dressed states numbered block after block in `BlockEig`'s block order (within a block in
/// its `Eig`'s order); the places are the member block pairs (X, Y) in order, each row-major (`pairs()`). The dressed
/// coordinate of a lab density ρ is ρ̂ = WρW† (W = V⁻¹, block-diagonal), ρ = Vρ̂V†. Beats compose as
/// Σ_k X_k·e^{−iΩ_k t}, ∂ₜ giving −iΩ_k.
#[derive(Clone, Debug)]
pub struct Sector {
    /// d, the sector's dimension: Σ b_X·b_Y over its member block pairs.
    pub dimension: usize,
    /// μ = ν_a + ν_b* per place (1/µs).
    pub mu: Vec<C64>,
    /// C (r × d, row-major), from the model's jump operators: C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*, r the sector's
    /// bare ground pairs (i, j), i, j < g = min(`GROUND`, n), in (i, j) order.
    pub c: Mat,
    /// Per place whether it is ground-like (both dressed states ground-like).
    pub ground_like: Vec<bool>,
    /// The dressed basis (shared with the folds made of this sector).
    basis: Arc<Basis>,
    /// The node's time the generator was composed at (µs).
    t: f64,
}

/// A sector's μ part (`Sector::spectrum`, spec §2): its places, μ and the ground-like places on the dressed basis,
/// without C -- what the cut reads (the selection's pre-scan, spec §9.2 P0), as the prototype's dressed basis
/// (s:refold.rs l.267–343). `Sector::of` makes this first and C on it; μ is made nowhere else.
#[derive(Clone, Debug)]
pub struct Spectrum {
    /// d, the sector's dimension: Σ b_X·b_Y over its member block pairs.
    pub dimension: usize,
    /// μ = ν_a + ν_b* per place (1/µs).
    pub mu: Vec<C64>,
    /// Per place whether it is ground-like (both dressed states ground-like).
    pub ground_like: Vec<bool>,
    /// The dressed basis (the sector's, once C is made on it).
    basis: Arc<Basis>,
    /// The node's time the generator was composed at (µs).
    t: f64,
}

impl Spectrum {
    /// The places (a, b) in order, as `Sector::pairs`. Work: none.
    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.basis.pairs
    }
}

/// The dressed basis of a sector (private): n the node's states; V (n × n, row i a node state, column a a dressed
/// state) and W = V⁻¹ (row a a dressed state, column i a node state), both block-diagonal up to the numbering.
#[derive(Clone, Debug)]
struct Basis {
    n: usize,
    /// g = min(`GROUND`, n), the ground states; W's first g columns are B's Kronecker factor U (`kron.rs`).
    g: usize,
    v: Mat,
    w: Mat,
    /// The places (a, b) in order.
    pairs: Vec<(usize, usize)>,
    /// Per place its index a·n + b in the full n × n dressed matrix.
    full: Vec<usize>,
    /// Per sector ground pair its index i·g + j among the g² bare ground pairs; and back (usize::MAX off the sector).
    ground: Vec<usize>,
    ground_at: Vec<usize>,
    /// Per block its first dressed label and its size; the dressed labels' node states; the member pairs (X, Y) with
    /// their first place.
    blocks: Vec<(usize, usize)>,
    states: Vec<usize>,
    pair_blocks: Vec<(usize, usize, usize)>,
}

impl Sector {
    /// LIMIT-Y2 research: bytes held -- (C, the dressed basis with its index vectors, μ and the rest).
    pub fn study_bytes(&self) -> (usize, usize, usize) {
        let b = &self.basis;
        let basis = 16 * (b.v.data.len() + b.w.data.len()) + 16 * b.pairs.len() + 8 * (b.full.len() + b.ground.len() + b.ground_at.len() + b.states.len()) + 16 * b.blocks.len() + 24 * b.pair_blocks.len();
        (16 * self.c.data.len(), basis, 16 * self.mu.len() + self.ground_like.len())
    }
}

impl Sector {
    /// LIMIT-Y2 research (ZLC_YSMALL): the row vectors f (one per u, d places) of the readings tr(Oρ) with O = u·u†
    /// (rank one), f_(ab) = (V†OV)_ba = y_b·conj(y_a), y = V†u -- `functional`'s on a rank-one O at n² a row.
    pub fn study_rank1_rows(&self, us: &[Vec<C64>]) -> Mat {
        let b = &self.basis;
        let n = b.n;
        let d = self.dimension;
        let mut out = Mat::zeros(us.len(), d);
        for (r, u) in us.iter().enumerate() {
            // y = V†u: y_a = Σ_i conj(V_ia)·u_i.
            let y: Vec<C64> = (0..n).map(|a| (0..n).fold(C64::ZERO, |acc, i| acc.mul_add(b.v[(i, a)].conj(), u[i]))).collect();
            for (k, &full) in b.full.iter().enumerate() {
                let (a, bb) = (full / n, full % n);
                out[(r, k)] = y[bb] * y[a].conj();
            }
        }
        out
    }
}

impl Fold {
    /// LIMIT-Y2 research: bytes held -- (X̃, ΔX̃, B_S + C_S + C_F, Λ and the rest).
    pub fn study_bytes(&self) -> (usize, usize, usize, usize) {
        (16 * self.x.data.len(), 16 * self.dx.data.len(), 16 * (self.b_s.data.len() + self.c_s.data.len() + self.c_f.data.len()), 16 * (self.lambda.data.len() + self.den.len() + self.z_s.data.len() + self.mu_s.len() + self.mu_f.len()) + 8 * (self.p.len() + self.f.len()))
    }
}

impl Basis {
    /// The sector's places of a full n × n dressed matrix (row-major). Work: none counted (the callers').
    fn gather(&self, full: &[C64]) -> Vec<C64> {
        self.full.iter().map(|&k| full[k]).collect()
    }

    /// The full n × n dressed matrix (row-major) of the sector's places, nought off the sector.
    fn scatter(&self, v: &[C64]) -> Vec<C64> {
        let mut out = vec![C64::ZERO; self.n * self.n];
        for (&k, x) in self.full.iter().zip(v) {
            out[k] = *x;
        }
        out
    }
}

/// The ratio of successive changes past which a node maps again (`motion_core::units::MAP_AGAIN`, spec 10 §1); its
/// callers read `Fold::c` against it.
pub use motion_core::units::MAP_AGAIN;

/// The exact fold of a sector on the slow set P (spec §3.2), with what the node's solves, its sufficiency reading,
/// a dual made later and its landing need.
#[derive(Clone, Debug)]
pub struct Fold {
    /// X̃ = X_k (q × s, row-major): row i the fast place `fast()[i]`, column j the slow place p[j].
    pub x: Mat,
    /// Λ_k = diag(μ_S) + Z_S(X_k) (s × s).
    pub lambda: Mat,
    /// ΔX̃ = X_{k+1} − X_k (q × s), for the sufficiency reading alone (§7.4).
    pub dx: Mat,
    /// c_k, the last ratio of successive changes (for k = 1 it is q̂ = ‖X₂ − X₁‖/‖X₁‖).
    pub c: f64,
    /// q̂ = ‖X₂ − X₁‖/‖X₁‖ (§7.4).
    pub q_hat: f64,
    /// The map's k/k+1 error of X̃ = X_k, relative to it: |D_k|/(1 − max(c_k, MAP_AGAIN)), |D_k| = ‖ΔX̃‖/‖X̃‖ (§3.2,
    /// the one place it is computed; the step's K_f reads it).
    pub err: f64,
    /// B_S (s × r), the landing's slow rows (dense: s·r).
    pub b_s: Mat,
    /// C_S (r × s), C_F (r × q): C's slow and fast columns.
    pub c_s: Mat,
    pub c_f: Mat,
    /// 1/(μ_f − μ_s) (q × s, row-major) and Z_S = Λ_k − diag(μ_S): for the node's solves alone (`slim` drops them).
    pub den: Vec<C64>,
    pub z_s: Mat,
    /// The slow set P (places, ascending).
    pub p: Vec<usize>,
    /// The fast places Q, ascending; μ_S, μ_F; the sector's dimension and basis.
    f: Vec<usize>,
    mu_s: Vec<C64>,
    mu_f: Vec<C64>,
    dimension: usize,
    basis: Arc<Basis>,
}

/// A solve of 𝒮 (spec §3.3).
#[derive(Clone, Debug)]
pub struct Solved {
    /// Y = Y_{k+1}, the last iterate (q × s).
    pub y: Mat,
    /// r_s = (B·C_F·Y_{k+1})_S (s × s), by its own refill product.
    pub r_s: Mat,
    /// Its last change relative to it, times max(1, c/(1 − c)) (`iterate::after_last`).
    pub err: f64,
    /// ‖G‖/‖Y_{k+1}‖ where ‖G‖ > γ_d·scale; none else.
    pub sep: Option<f64>,
}

/// The dual of a fold (spec §3.4): the fast fibre [Y; I] and the fast block.
#[derive(Clone, Debug)]
pub struct Dual {
    /// Y = Y_k (s × q).
    pub y: Mat,
    /// Λ_F = L_QQ + L_QP·Y = diag(μ_F) + B_F·V, kept at rank r (`FastBlock`).
    pub fast: FastBlock,
    /// Its k/k+1 error |D_k|/(1 − max(c, MAP_AGAIN)), relative to Y_k (the landing's Q and e_fibre).
    pub err: f64,
    /// ‖B_S·V‖/‖Y‖ where the input is above its rounding; none else (a sep reading of the node).
    pub sep: Option<f64>,
}

/// A node the map or a solve finds unseparated (spec §3.2–§3.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unseparated {
    /// Which iteration did not converge.
    pub what: Stage,
}

/// The iteration that failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Map,
    Solve,
    Dual,
}

impl Fold {
    /// The fast places Q (sector places, ascending), the rows of X.
    pub fn fast(&self) -> &[usize] {
        &self.f
    }

    /// Drops what lives only to the end of the node's solves (spec §3.2, §9.7: `den`, `z_s`). Work: none.
    pub fn slim(&mut self) {
        self.den = Vec::new();
        self.z_s = Mat::default();
    }
}

/// The map part of the exact fold on the slow set p (spec §3.2). Owner: "精确折叠 X、Λ" and the judgement "一个节点再
/// 不再映射". Precondition: p the sector's places of P, ascending, distinct, holding the zero mode. Guarantee: the
/// module's rule, X̃ = X_k and Λ_k, ΔX̃, c_k, q̂, err; `Unseparated` where the map does not converge or a fast place's μ
/// equals a slow one's. Work: closed form L_B(s) + q·s, per map r·q·s + L_B(s) + q·s², the extraction, counted.
pub fn fold_slow(sector: &Sector, p: &[usize]) -> Result<(Fold, Work), Unseparated> {
    let d = sector.dimension;
    debug_assert!(!p.is_empty() && p.windows(2).all(|w| w[0] < w[1]) && p.iter().all(|&k| k < d), "a slow set within the sector");
    let basis = &sector.basis;
    let __t0 = std::time::Instant::now();
    let mut in_p = vec![false; d];
    for &k in p {
        in_p[k] = true;
    }
    let f: Vec<usize> = (0..d).filter(|&k| !in_p[k]).collect();
    let (s, q) = (p.len(), f.len());
    let r = basis.ground.len();
    let mut work = Work(MOVED * d as f64);
    // B_S (s × r) from the Kronecker form: B_(ab),(ij) = W_ai·W_bj*.
    let mut b_s = Mat::zeros(s, r);
    for (row, &place) in p.iter().enumerate() {
        let (a, b) = basis.pairs[place];
        for (gi, &fg) in basis.ground.iter().enumerate() {
            let (i, j) = (fg / basis.g, fg % basis.g);
            b_s[(row, gi)] = basis.w[(a, i)] * basis.w[(b, j)].conj();
        }
    }
    let c_s = cols_of(&sector.c, p);
    let c_f = cols_of(&sector.c, &f);
    work += Work(COMPLEX * (s * r) as f64 + MOVED * (d * r) as f64);
    let mu_s: Vec<C64> = p.iter().map(|&k| sector.mu[k]).collect();
    let mu_f: Vec<C64> = f.iter().map(|&k| sector.mu[k]).collect();
    let mut den = Vec::with_capacity(q * s);
    for a in 0..q {
        for b in 0..s {
            let gap = mu_f[a] - mu_s[b];
            if gap == C64::ZERO {
                return Err(Unseparated { what: Stage::Map });
            }
            den.push(C64::ONE / gap);
        }
    }
    work += Work((DIVISION + 2.0 * COMPLEX) * (q * s) as f64);
    piece(0, __t0);
    let __t0 = std::time::Instant::now();
    let (bc, w) = basis.land(&c_s, &f);
    work += w;
    let first: Vec<C64> = bc.data.iter().zip(&den).map(|(a, r)| -(*a * *r)).collect();
    work += Work(COMPLEX * (q * s) as f64);
    piece(1, __t0);
    let __t0 = std::time::Instant::now();
    // The map's buffers on this thread, reused over its steps and from fold to fold (the products written in place,
    // round 16; every entry written before it is read). Z_S the last step's, as the fixed point hands back.
    let (mapped, z_s) = SLOW.with(|cell| -> Result<_, Unseparated> {
        let mut scratch = cell.borrow_mut();
        let SlowScratch { xm, wm, zs, zf, xz } = &mut *scratch;
        xm.rows = q;
        xm.cols = s;
        xm.data.resize(q * s, C64::ZERO);
        let lim_g = std::env::var("ZLC_XCHECK").is_ok();
        let map = |x: &[C64]| -> (Vec<C64>, Mat, Work) {
            xm.data.copy_from_slice(x);
            let mut w = Mat::mul_into(&c_f, xm, wm);
            w += wm.add_scaled(C64::ONE, &c_s);
            let w1 = basis.land_parts_into(wm, p, &f, zs, zf);
            let w2 = Mat::mul_into(xm, zs, xz);
            let next = xz.data.iter().zip(&zf.data).zip(&den).map(|((a, b), r)| (*a - *b) * *r).collect();
            (next, if lim_g { zs.clone() } else { Mat::default() }, w + w1 + w2 + Work(2.0 * COMPLEX * (q * s) as f64))
        };
        static LEAST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let least = *LEAST.get_or_init(|| std::env::var("ZLC_MAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2));
        static LEVEL: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let level = *LEVEL.get_or_init(|| std::env::var("ZLC_XLEVEL").ok().and_then(|v| v.parse().ok()));
        let mut map = map;
        let xcheck = std::env::var("ZLC_XCHECK").is_ok();
        let (zs0, zs1) = if xcheck {
            let (_, z0, _) = map(&vec![C64::ZERO; first.len()]);
            let (_, z1, _) = map(&first);
            (Some(z0), Some(z1))
        } else {
            (None, None)
        };
        let mapped = match level {
            Some(l) => {
                // LIMIT-G: X = 0 (level 0) or the closed-form first map X1 (level 1), one map for Z_S and the change.
                let x0 = if l == 0 { vec![C64::ZERO; first.len()] } else { first };
                let (gx, aux, w) = map(&x0);
                work += w;
                let size = iterate::frobenius(&x0).max(iterate::frobenius(&gx)).max(f64::MIN_POSITIVE);
                let change = gx.iter().zip(&x0).map(|(a, b)| (*a - *b).norm_sqr()).sum::<f64>().sqrt();
                iterate::Iterated { x: x0, next: gx, aux, relative: change / size, ratio: 0.0, first_ratio: change / size, steps: 1 }
            }
            None => fixed_point(first, d, least, &mut work, map).ok_or(Unseparated { what: Stage::Map })?,
        };
        if let (Some(z0), Some(z1)) = (&zs0, &zs1) {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k % 97 == 0 {
                let nz = |a: &Mat, b: &Mat| a.data.iter().zip(&b.data).map(|(x, y)| (*x - *y).norm_sqr()).sum::<f64>().sqrt();
                let norm_l = zs.data.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt() + mu_s.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
                let maxel = |a: &Mat, b: &Mat| a.data.iter().zip(&b.data).map(|(x, y)| (*x - *y).norm_sqr().sqrt()).fold(0.0f64, f64::max);
                let maxz = zs.data.iter().map(|x| x.norm_sqr().sqrt()).fold(0.0f64, f64::max);
                eprintln!("XCHECK fold {k} s {s} q {q}: |Z(X=0) - Z(conv)| {:.3e} |Z(X1) - Z(conv)| {:.3e} (|Lambda| {:.3e}; max element diff X1 {:.3e}, X=0 {:.3e}, max |Z| {:.3e}; steps {})", nz(z0, zs), nz(z1, zs), norm_l, maxel(z1, zs), maxel(z0, zs), maxz, mapped.steps);
            }
        }
        Ok((mapped, zs.clone()))
    })?;
    piece(2, __t0);
    let __t0 = std::time::Instant::now();
    let dx = Mat { rows: q, cols: s, data: mapped.next.iter().zip(&mapped.x).map(|(a, b)| *a - *b).collect() };
    let x = Mat { rows: q, cols: s, data: mapped.x };
    let mut lambda = z_s.clone();
    for (i, m) in mu_s.iter().enumerate() {
        lambda[(i, i)] = lambda[(i, i)] + *m;
    }
    work += Work(MOVED * (2 * q * s + s * s) as f64);
    piece(3, __t0);
    let fold = Fold {
        x,
        lambda,
        dx,
        c: mapped.ratio,
        q_hat: mapped.first_ratio,
        err: before_last(mapped.relative, mapped.ratio),
        b_s,
        c_s,
        c_f,
        den,
        z_s,
        p: p.to_vec(),
        f,
        mu_s,
        mu_f,
        dimension: d,
        basis: basis.clone(),
    };
    Ok((fold, work))
}

/// Y with 𝒮(Y) = rhs (spec §3.3). Owner: "𝒮 的求解". Precondition: rhs q × s; the fold not slimmed; `scale` the size
/// of the terms the caller formed rhs of (the sep reading's rounding). Guarantee: the module's rule, the value
/// Y_{k+1} (k ≥ 1: one N at least), r_s by its own refill product, err and sep as documented; `Unseparated` where it
/// does not converge. Work: per step r·q·s + L_B(s) + 2q·s², the refill product r·q·s + L_B(s), counted.
pub fn solve_s(fold: &Fold, rhs: &Mat, scale: f64) -> Result<(Solved, Work), Unseparated> {
    let (q, s) = (fold.x.rows, fold.x.cols);
    debug_assert!(rhs.rows == q && rhs.cols == s, "a right-hand side q × s");
    debug_assert!(!fold.den.is_empty() || q * s == 0, "a fold not slimmed");
    let mut work = Work::default();
    // N(Y) = (B·C_F·Y)_F − X·(B·C_F·Y)_S − Y·Z_S. The step's buffers on this thread, reused over its steps and from
    // solve to solve (the products written in place, round 16; every entry written before it is read).
    SOLVE.with(|cell| -> Result<(Solved, Work), Unseparated> {
        let mut scratch = cell.borrow_mut();
        let SolveScratch { ym, u, ns, nf, xn, yz } = &mut *scratch;
        ym.rows = q;
        ym.cols = s;
        ym.data.resize(q * s, C64::ZERO);
        let jacobi = |y: &[C64]| -> (Vec<C64>, (), Work) {
            ym.data.copy_from_slice(y);
            let mut w = Mat::mul_into(&fold.c_f, ym, u);
            let w1 = fold.basis.land_parts_into(u, &fold.p, &fold.f, ns, nf);
            let w3 = Mat::mul_into(&fold.x, ns, xn);
            let w4 = Mat::mul_into(ym, &fold.z_s, yz);
            w += w1 + w3 + w4;
            let next = (0..q * s).map(|k| (rhs.data[k] - (nf.data[k] - xn.data[k] - yz.data[k])) * fold.den[k]).collect();
            (next, (), w + Work((COMPLEX + 3.0 * MOVED) * (q * s) as f64))
        };
        let first: Vec<C64> = rhs.data.iter().zip(&fold.den).map(|(a, r)| *a * *r).collect();
        work += Work(COMPLEX * (q * s) as f64);
        let solved = fixed_point(first, fold.dimension, 2, &mut work, jacobi).ok_or(Unseparated { what: Stage::Solve })?;
        // The value Y_{k+1} and its refill's slow part (B·C_F·Y_{k+1})_S.
        let y = Mat { rows: q, cols: s, data: solved.next };
        work += Mat::mul_into(&fold.c_f, &y, u);
        let (r_s, w) = fold.basis.land(u, &fold.p);
        work += w;
        let input = frobenius(&rhs.data);
        let size = frobenius(&y.data);
        let change = solved.relative * frobenius(&solved.x);
        work += Work(9.0 * (q * s) as f64);
        let sep = (input > units::rounding(fold.dimension.max(1)) * scale && size > 0.0).then(|| input / size);
        let err = if size > 0.0 { after_last(change / size, solved.ratio) } else { 0.0 };
        Ok((Solved { y, r_s, err, sep }, work))
    })
}

/// `fold_slow`'s buffers on this thread (the map's products and parts): sized by the largest fold met, never shrunk;
/// written before read. `fold_slow` makes no nested call for the same thread.
#[derive(Default)]
struct SlowScratch {
    xm: Mat,
    wm: Mat,
    zs: Mat,
    zf: Mat,
    xz: Mat,
}

thread_local! {
    static SLOW: std::cell::RefCell<SlowScratch> = std::cell::RefCell::new(SlowScratch::default());
}

/// `solve_s`'s buffers on this thread (the fixed point's products and parts): sized by the largest solve met, never
/// shrunk; written before read. `solve_s` makes no nested call for the same thread.
#[derive(Default)]
struct SolveScratch {
    ym: Mat,
    u: Mat,
    ns: Mat,
    nf: Mat,
    xn: Mat,
    yz: Mat,
}

thread_local! {
    static SOLVE: std::cell::RefCell<SolveScratch> = std::cell::RefCell::new(SolveScratch::default());
}

/// The dual of a fold (spec §3.4), at the start and landing nodes. Owner: "精确折叠 Y". Precondition: the fold (its
/// B_S, C_S, C_F, μ_F and basis; den is recomputed where slimmed). Guarantee: the module's rule, the value Y_k with V
/// at Y_k, Λ_F kept at rank r, err, sep; `Unseparated` (`Stage::Dual`) where it does not converge or Λ_F's factor is
/// singular. Work: closed form s·r·q, per map 2·s·r·q + L_Bᵀ, the reading's s·r·q, K's r·q·r, counted.
pub fn dual(fold: &Fold) -> Result<(Dual, Work), Unseparated> {
    let mut work = Work::default();
    let (s, q, d) = (fold.p.len(), fold.f.len(), fold.dimension);
    let basis = &fold.basis;
    // 1/(μ_f − μ_s), again where the fold was slimmed.
    let den: Vec<C64> = if fold.den.len() == q * s {
        fold.den.clone()
    } else {
        let mut out = Vec::with_capacity(q * s);
        for a in 0..q {
            for b in 0..s {
                out.push(C64::ONE / (fold.mu_f[a] - fold.mu_s[b]));
            }
        }
        work += Work((DIVISION + 2.0 * COMPLEX) * (q * s) as f64);
        out
    };
    let (b_s, c_s, c_f, f) = (&fold.b_s, &fold.c_s, &fold.c_f, &fold.f);
    let fibre = |y: &Mat, work: &mut Work| -> Mat {
        let (mut vm, w) = Mat::mul(c_s, y);
        *work += w;
        *work += vm.add_scaled(C64::ONE, c_f);
        vm
    };
    let map = |y: &[C64]| -> (Vec<C64>, Mat, Work) {
        let mut w = Work::default();
        let ym = Mat { rows: s, cols: q, data: y.to_vec() };
        let vm = fibre(&ym, &mut w);
        let (yb, w1) = basis.land_t(&ym, f);
        let mut lead = b_s.clone();
        let w2 = lead.add_scaled(-C64::ONE, &yb);
        let (top, w3) = Mat::mul(&lead, &vm);
        let next = (0..s * q).map(|k| top.data[k] * den[(k % q) * s + k / q]).collect();
        (next, vm, w + w1 + w2 + w3 + Work(COMPLEX * (q * s) as f64))
    };
    let (top, w) = Mat::mul(b_s, c_f);
    work += w;
    let first: Vec<C64> = (0..s * q).map(|k| top.data[k] * den[(k % q) * s + k / q]).collect();
    work += Work(COMPLEX * (q * s) as f64);
    let dualled = fixed_point(first, d, 2, &mut work, map).ok_or(Unseparated { what: Stage::Dual })?;
    let y = Mat { rows: s, cols: q, data: dualled.x };
    let vm = dualled.aux;
    let (bsv, w) = Mat::mul(b_s, &vm);
    work += w;
    let (input, made) = (frobenius(&bsv.data), frobenius(&y.data));
    let scale = frobenius(&b_s.data) * frobenius(&vm.data);
    work += Work(3.0 * (bsv.data.len() + y.data.len() + b_s.data.len() + vm.data.len()) as f64);
    let sep = (input > units::rounding(d.max(1)) * scale && made > 0.0).then(|| input / made);
    let (fast, w) = FastBlock::new(basis.clone(), f.clone(), &fold.mu_f, vm).ok_or(Unseparated { what: Stage::Dual })?;
    work += w;
    Ok((Dual { y, fast, err: before_last(dualled.relative, dualled.ratio), sep }, work))
}

/// Whether the node is separated (spec §5): P's displacement max_j min_s |λ_j − μ_s| below sep_node. Owner and
/// judgement "分得开", the one implementation. Precondition: the fold exists (its map converged) and every solve of
/// the node converged (a solve that did not returned `Unseparated`); `seps` the node's sep readings (its solves' and
/// its dual's). Guarantee: (separated, eig(Λ_k)), sep_node the least reading, none read: Λ's eigenvalues' least
/// distance to μ_F; the eig is the one decomposition τ_mem (`memory`), ν_min and the selection's N cell read (its
/// κ₂ the cell's rounding: the coordinator's ruling of 2026-11-25, round 12, one decomposition in one place); false
/// (and no eig) where Λ does not decompose. Work: one s × s `eig` and s·d comparisons.
pub fn separated(fold: &Fold, seps: &[Option<f64>]) -> (bool, Option<Eig>, Work) {
    let Ok((e, mut work)) = eig(&fold.lambda) else { return (false, None, Work::default()) };
    let s = fold.p.len();
    let mu_s = &fold.mu_s;
    let near = |v: C64, of: &[C64]| of.iter().map(|m| (*m - v).abs()).fold(f64::INFINITY, f64::min);
    let moved = e.values.iter().map(|&v| near(v, mu_s)).fold(0.0, f64::max);
    let read = seps.iter().flatten().copied().fold(f64::INFINITY, f64::min);
    let sep = if read.is_finite() { read } else { e.values.iter().map(|&v| near(v, &fold.mu_f)).fold(f64::INFINITY, f64::min) };
    work += Work((s * fold.dimension) as f64);
    (moved < sep, Some(e), work)
}

/// τ_mem (spec §6), the one implementation: 1/(the slowest nonzero decay rate of Λ), read on Λ's eigenvalues with the
/// trace mode (the one of least modulus) taken out. Precondition: `eigenvalues` eig(Λ_k)'s (`separated`'s). Guarantee:
/// τ_mem (µs), +∞ where no other mode decays. Work: s comparisons.
pub fn memory(eigenvalues: &[C64]) -> f64 {
    if eigenvalues.len() <= 1 {
        return f64::INFINITY;
    }
    let trace = (0..eigenvalues.len()).min_by(|&a, &b| eigenvalues[a].abs().total_cmp(&eigenvalues[b].abs())).unwrap();
    let slowest = eigenvalues.iter().enumerate().filter(|&(i, _)| i != trace).map(|(_, v)| -v.re).filter(|&r| r > 0.0).fold(f64::INFINITY, f64::min);
    if slowest.is_finite() {
        1.0 / slowest
    } else {
        f64::INFINITY
    }
}

/// The fast coordinate's factor of a fold and its dual (spec §8; `14_step.md` §7 step 5), made once for every closed
/// form on them (`fast_noise_places`): (I − XY)ᵀ, q × q, where q ≤ s, else (I − YX)ᵀ, s × s -- the smaller of the two
/// (AUDIT2_FINAL E12: on S2, q = 17 against s = 64, the s-dimensional form's products and factor were 225–250 µs of a
/// step's three closed forms). The two are one: (I − XY)⁻¹ = I + X(I − YX)⁻¹Y.
#[derive(Clone, Debug)]
pub struct FastSolve {
    /// The LU factors of the smaller transposed form.
    lu: Lu,
    /// Whether it is (I − XY)ᵀ (q × q).
    by_q: bool,
}

/// The fast coordinate's factor (`FastSolve`) of a fold and its dual. `Unseparated` (`Stage::Solve`) where the form is
/// singular. Work: the product XY or YX and the factor, counted.
pub fn fast_solve(fold: &Fold, dual: &Dual) -> Result<(FastSolve, Work), Unseparated> {
    fast_solve_by(fold, dual, fold.x.rows <= fold.x.cols)
}

/// `fast_solve` by the q-dimensional form (`by_q`) or the s-dimensional one.
fn fast_solve_by(fold: &Fold, dual: &Dual, by_q: bool) -> Result<(FastSolve, Work), Unseparated> {
    let (product, mut work) = if by_q { Mat::mul(&fold.x, &dual.y) } else { Mat::mul(&dual.y, &fold.x) };
    let mut small = Mat::identity(product.rows);
    work += small.add_scaled(-C64::ONE, &product);
    let small = transpose(&small);
    let (lu, w) = Lu::factor(&small).map_err(|_| Unseparated { what: Stage::Solve })?;
    work += w;
    work += Work(MOVED * (product.rows * product.rows) as f64);
    Ok((FastSolve { lu, by_q }, work))
}

/// K_f from (X, Y, Λ_F) -- the fold and its dual -- for the three force probes f_a (spec §8; `14_step.md` §7 step 5). Owner: "力噪声的快部分
/// K_f". Precondition: `probes` the F_tot axes as lab operators on the node's states (n × n each), the fold made of
/// the sector whose basis they are read in, `solve` the fold's and dual's (`fast_solve`). Guarantee: K_a with
/// tr(K_aρ) = f_a·[Y; I](−Λ_F)⁻¹·b(ρ̂) for every ρ, b the fast coordinate (I − XY)⁻¹(ρ̂_Q − Xρ̂_P): the fast part of
/// ∫₀^∞ ⟨F_a(t)⟩ dt, Hermitian (taken (K + K†)/2, its anti-Hermitian rest round-off). Work: (−Λ_F)⁻ᵀ on three
/// right-hand sides by Woodbury through r, the fast coordinate's solve and the basis changes, counted.
pub fn fast_noise(fold: &Fold, dual: &Dual, solve: &FastSolve, probes: &[Mat; 3]) -> ([Herm; 3], Work) {
    let mut work = Work::default();
    let mut f: [Vec<C64>; 3] = Default::default();
    for (slot, probe) in f.iter_mut().zip(probes) {
        let (v, w) = functional(fold, probe);
        work += w;
        *slot = v;
    }
    let (k, w) = fast_noise_places(fold, dual, solve, &f);
    work += w;
    let mut out: [Herm; 3] = Default::default();
    for (slot, kv) in out.iter_mut().zip(&k) {
        let (h, w) = operator(fold, kv);
        work += w;
        *slot = h;
    }
    (out, work)
}

/// The functional of a lab operator O (n × n) on a fold's dressed places: f_(ab) with tr(Oρ) = Σ f_(ab)ρ̂_(ab), ρ̂
/// = WρW† (`Sector::functional` on the fold's sector; `fast_noise`'s first part, public for the step's callers that
/// keep the probes on the places, the coordinator's ruling, round 14). Work: two n × n × n products.
pub fn functional(fold: &Fold, o: &Mat) -> (Vec<C64>, Work) {
    functional_of(&fold.basis, o)
}

/// K_f on the places (`fast_noise`'s middle, the coordinator's ruling, round 14): from the probes' functionals f_a on
/// the fold's places (`functional`), k_a on the places with tr(K_aρ) = Σ k_(ab)ρ̂_(ab) -- k_Q = (I − XY)⁻ᵀw where
/// q ≤ s, else w + Yᵀ(I − YX)⁻ᵀXᵀw, w = (−Λ_F)⁻ᵀ(f_Q + Yᵀf_P), k_P = −Xᵀk_Q. Precondition: f of the fold's dimension,
/// `solve` the fold's and dual's (`fast_solve`). Guarantee: as `fast_noise` before the operator and its Hermitian
/// part. Work: the Woodbury solve on three right-hand sides, the fast coordinate's solve and the products, counted.
pub fn fast_noise_places(fold: &Fold, dual: &Dual, solve: &FastSolve, f: &[Vec<C64>; 3]) -> ([Vec<C64>; 3], Work) {
    let (q, s) = (fold.x.rows, fold.x.cols);
    let mut work = Work::default();
    // The probes' P and Q parts: rhs = f_Q + Yᵀf_P (q × 3), f_P kept (s × 3).
    let mut fp = Mat::zeros(s, 3);
    let mut fq = Mat::zeros(q, 3);
    for (a, f) in f.iter().enumerate() {
        for (i, &k) in fold.p.iter().enumerate() {
            fp[(i, a)] = f[k];
        }
        for (i, &k) in fold.f.iter().enumerate() {
            fq[(i, a)] = f[k];
        }
    }
    let yt = transpose(&dual.y);
    let (ytf, w) = Mat::mul(&yt, &fp);
    work += w;
    work += fq.add_scaled(C64::ONE, &ytf);
    // w = (−Λ_F)⁻ᵀ·rhs = −Λ_F⁻ᵀ·rhs.
    let (mut wv, w) = dual.fast.solve_transposed(&fq);
    work += w;
    for z in wv.data.iter_mut() {
        *z = -*z;
    }
    // k_Q = (I − XY)⁻ᵀw, or w + Yᵀ(I − YX)⁻ᵀXᵀw; k_P = −Xᵀk_Q.
    let xt = transpose(&fold.x);
    let kq = if solve.by_q {
        let (kq, w) = solve.lu.solve(&wv);
        work += w;
        kq
    } else {
        let (xtw, w) = Mat::mul(&xt, &wv);
        work += w;
        let (z, w) = solve.lu.solve(&xtw);
        work += w;
        let (ytz, w) = Mat::mul(&yt, &z);
        work += w;
        let mut kq = wv;
        work += kq.add_scaled(C64::ONE, &ytz);
        kq
    };
    let (mut kp, w) = Mat::mul(&xt, &kq);
    work += w;
    for v in kp.data.iter_mut() {
        *v = -*v;
    }
    work += Work(MOVED * 2.0 * (q * s) as f64);
    let mut out: [Vec<C64>; 3] = Default::default();
    for (a, kv) in out.iter_mut().enumerate() {
        *kv = vec![C64::ZERO; fold.dimension];
        for (i, &k) in fold.p.iter().enumerate() {
            kv[k] = kp[(i, a)];
        }
        for (i, &k) in fold.f.iter().enumerate() {
            kv[k] = kq[(i, a)];
        }
    }
    (out, work)
}

/// The lab operator of a functional f on a fold's places, its Hermitian part (K + K†)/2: tr(Kρ) = Σ f_(ab)ρ̂_(ab), K =
/// W†·f̃ᵀ·W (`Sector::operator` on the fold's sector; `fast_noise`'s last part, the coordinator's ruling, round 14).
/// Work: two n × n × n products and the Hermitian part.
pub fn operator(fold: &Fold, f: &[C64]) -> (Herm, Work) {
    let n = fold.basis.n;
    let (k, mut work) = operator_of(&fold.basis, f);
    let mut h = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            h[(i, j)] = (k[(i, j)] + k[(j, i)].conj()).scale(0.5);
        }
    }
    work += Work((MOVED + 2.0) * (n * n) as f64);
    (Herm(h), work)
}

/// The columns `idx` of m.
fn cols_of(m: &Mat, idx: &[usize]) -> Mat {
    let mut out = Mat::zeros(m.rows, idx.len());
    if idx.is_empty() {
        return out;
    }
    for (row, dst) in m.data.chunks_exact(m.cols).zip(out.data.chunks_exact_mut(idx.len())) {
        for (o, &k) in dst.iter_mut().zip(idx) {
            *o = row[k];
        }
    }
    out
}

/// mᵀ (the plain transpose).
fn transpose(m: &Mat) -> Mat {
    let mut out = Mat::zeros(m.cols, m.rows);
    for i in 0..m.rows {
        for j in 0..m.cols {
            out[(j, i)] = m[(i, j)];
        }
    }
    out
}

/// The reading's row vector f_(ab) = (V†OV)_ba on a basis (`Sector::functional`'s body, shared with `fast_noise`).
fn functional_of(basis: &Basis, o: &Mat) -> (Vec<C64>, Work) {
    let n = basis.n;
    let (vo, w1) = Mat::adjoint_mul(&basis.v, o);
    let (m, w2) = Mat::mul(&vo, &basis.v);
    let f = basis.full.iter().map(|&k| m[(k % n, k / n)]).collect();
    (f, w1 + w2 + Work(MOVED * basis.full.len() as f64))
}

/// The lab operator O of a row vector f on the dressed coordinate: tr(Oρ) = Σ_(ab) f_(ab)ρ̂_(ab), ρ̂ = WρW†, so
/// O = W†·f̃ᵀ·W, f̃_ab = f_(ab) -- the inverse of `functional_of` (`Sector::operator`'s body, shared with
/// `fast_noise`).
fn operator_of(basis: &Basis, f: &[C64]) -> (Mat, Work) {
    let n = basis.n;
    debug_assert_eq!(f.len(), basis.full.len(), "a row on the sector's places");
    let mut ft = Mat::zeros(n, n);
    for (&k, x) in basis.full.iter().zip(f) {
        ft[(k % n, k / n)] = *x;
    }
    let (wf, w1) = Mat::adjoint_mul(&basis.w, &ft);
    let (o, w2) = Mat::mul(&wf, &basis.w);
    (o, w1 + w2 + Work(MOVED * (n * n) as f64))
}

#[cfg(test)]
mod tests;

/// LIMIT-G: per-piece thread time of the fold and the sector (ns, calls), printed and cleared by `limit_pieces`.
pub static PIECES: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
pub(crate) fn piece(i: usize, t0: std::time::Instant) {
    PIECES[i].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}
/// The pieces' totals (ms) as a line, cleared.
pub fn limit_pieces() -> String {
    let names = ["fold: B_S, C_S/C_F copies, mu, den", "fold: land B_F C_S, X1", "fold: the map (C_F X, land, X Z_S)", "fold: dx, lambda, struct", "sector: generator + spectrum", "sector: channels composed", "sector: refill C", "", "", "", "", "", "", "", "", ""];
    let mut out = String::from("PIECES");
    for (i, n) in names.iter().enumerate() {
        if n.is_empty() { continue; }
        let v = PIECES[i].swap(0, std::sync::atomic::Ordering::Relaxed);
        out += &format!(" | {n}: {:.3} ms", v as f64 * 1e-6);
    }
    out
}
