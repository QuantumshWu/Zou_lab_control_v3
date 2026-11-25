//! The exact fold's solver (spec `16_refold_paths.md` §2–§3, §5, §8), shared by the selection and the force noise's
//! fast part. Owner (`20_ownership.md` §1–§2) of "精确折叠 X、Y、Λ、𝒮 的求解", "分得开" (`separated`, also the
//! judgement) and "力噪声的快部分 K_f" (`fast_noise`); also of the sector's dressed basis and its change of
//! coordinates (`sector.rs`; the coordinator, 2026-11-24).
//!
//! **The frame** (§2): on a sector ρ̇ = Lρ, L = L₀ + R (no-jump evolution and refill). In the dressed basis (the
//! node's block decomposition, `blocks.rs`) L̂ = diag(μ) + B·C, B the Kronecker form of W's ground columns, C from
//! the model's jump operators (`sector.rs`). The generator A = −i(Ĝ − c_g), c_g the real mean of all ground
//! diagonals, cancelling exactly in Aρ + ρA† and in μ = ν_a + ν_b*. Each block refined once on the ground-like
//! invariant subspace (`refine_ground`).
//!
//! **The slow invariant subspace** (§3.1): the graph {[ρ_P; Xρ_P]}, X (q × s) solving L_QP + L_QQ·X = X·(L_PP + L_PQ·X);
//! Λ = L_PP + L_PQ·X. It exists and is unique where the spectra are apart in the complex plane (Stewart 1973). With
//! L_PP = diag(μ_S) + B_S·C_S, L_PQ = B_S·C_F, L_QP = B_F·C_S, L_QQ = diag(μ_F) + B_F·C_F the equation reads
//! diag(μ_F)·X − X·diag(μ_S) = (X·B_S − B_F)·W, W = C_S + C_F·X (r × s).
//!
//! **The map** (§3.2): X ← [(X·B_S − B_F)·W] ⊘ (μ_f − μ_s) from X = 0, made as Z_S = B_S·W, Z_F = B_F·W,
//! X ← (X·Z_S − Z_F) ⊘ (μ_f − μ_s) -- C_F·X (r·q·s), B by its Kronecker form (`kron.rs`), X·Z_S (q·s²); Λ = diag(μ_S)
//! + Z_S. The first map is the second-order fold in closed form, X₁ = (−B_F·C_S) ⊘ (μ_f − μ_s); the second plain
//! (q̂ = ‖X₂ − X₁‖/‖X₁‖); Anderson(5) from the third; on while the ratio of successive changes is 0.4 or more
//! (`iterate.rs`, the one rule of the map, the solves and the dual; PLAN_FINAL §3.7); the value X̃_k and Λ_k, X̃_{k+1}
//! only for the k against k+1 error booked in `FoldErrors::map` (PLAN_FINAL l.364); `fold_maps` caps the count (the step's explicit-model K_f,
//! `14_step.md` §7 step 4). The trace is exact at the fixed point alone (ℓ_kᵀ·Λ_k = −1_Qᵀ·Ric(X_k)); the readings
//! normalize by the lifted trace and the memory time removes the trace mode (the callers', `paths`).
//!
//! **𝒮** (§3.3): 𝒮(Y) = (L_QQ − X·L_PQ)·Y − Y·Λ = diag(μ_F)·Y − Y·diag(μ_S) + N(Y),
//! N(Y) = B_F·C_F·Y − X·B_S·C_F·Y − Y·Z_S, inverted by every later solve (Ẋ, X¹, Ẍ, Z², the dual's kin) by the Jacobi
//! iteration Y ← (G − N(Y)) ⊘ (μ_f − μ_s) from Y = 0 under the same rule: the first step G ⊘ (μ_f − μ_s), the second
//! the first to hold N(Y), Anderson's from the third, by the map's rule; not converging is failure (the node
//! unseparated).
//! Each solve gives its last relative change and the ratio c of adjacent changes; its error = last change ×
//! max(1, c/(1 − c)) (`SolveError::error`), the node's largest kept in `FoldErrors::solves` (`Fold::read_separation`).
//!
//! **The dual Y** (§3.4, s × q): the fast fibre [Y; I], T = [[I, Y], [X, I]]: L̂·[Y; I] = [Y; I]·Λ_F,
//! Λ_F = L_QQ + L_QP·Y = diag(μ_F) + B_F·V, V = C_F + C_S·Y (r × q), so Y ← [(B_S − Y·B_F)·V] ⊘ (μ_f − μ_s)ᵀ from
//! Y₁ = (B_S·C_F) ⊘ (μ_f − μ_s)ᵀ by the same rule (its own count, not the map's); not converging is unseparated; its
//! k against k+1 error in `FoldErrors::dual`, read by the landing Q and e_fibre. Λ_F is kept at rank r and solved by
//! Woodbury (`FastBlock`); no q × q matrix is made.
//!
//! **Separated** (§5), the one judgement: the map converged, and P's displacement max_j min_s |λ_j − μ_s| < sep_node,
//! sep_node the least ‖input‖/‖solution‖ of the node's converged 𝒮 solves (the dual's ‖B_S·V‖/‖Y‖ included; a solve
//! whose input is within round-off does not count) -- homogeneous of degree zero in the input, regular at turning
//! points; with no such solve (no motion at all) the least distance of Λ's eigenvalues to μ_F. The caller hands every
//! later solve's reading in by `Fold::read_separation`, which alone applies the round-off rule.
//!
//! **K_f** (§8): the force noise from the resolvent 𝓡 split on 𝓛's fast and slow invariant subspaces given by
//! (X, Y): 𝓡 = Π_f𝓡Π_f + Π_s𝓡Π_s exactly. `fast_noise` gives K_f in closed form from (X, Y, Λ_F)
//! (`14_step.md` §7 step 5): w = (−Λ_F)⁻ᵀ(f_Q + Yᵀf_P) on three right-hand sides by Woodbury through r, k_Q = (I − XY)⁻ᵀw (by push-through, I + Yᵀ(I − YX)⁻ᵀXᵀ: one s-dimensional factorization), k_P = −Xᵀk_Q,
//! back to the lab basis. One function, two callers: the selection's 32-state reference on the path nodes (P by the
//! cut, `16_refold_paths.md` §4) and the trajectory's explicit cluster at the step's middle (P all ground-like pairs).

mod iterate;
mod kron;
mod sector;

pub use kron::FastBlock;

use iterate::{before_last, fixed_point, frobenius, grown};
use motion_core::{eig, units, Herm, Lu, Mat, Work, COMPLEX, C64, DIVISION, MOVED};
use std::sync::Arc;

/// A Liouville sector in the dressed basis: L̂ = diag(μ) + B·C (spec §2). Skeleton-added type (the spec names the
/// argument "sector").
///
/// **The basis and the change of coordinates are owned here alone** (the coordinator, 2026-11-24), shared by the
/// selection and the step's fast part. The sector is the closure of the ground blocks' diagonal pairs under the
/// jumps (`sector.rs`): a pair (a, b) is a pair of dressed-state indices, the dressed states numbered block after
/// block in `BlockEig`'s block order (within a block in its `Eig`'s order); `pairs()` gives the places' order. The dressed
/// coordinate of a lab density ρ is ρ̂ = WρW† (W = V⁻¹, block-diagonal), ρ = Vρ̂V†. Beats compose as
/// Σ_k X_k·e^{−iΩ_k t}, ∂ₜ giving −iΩ_k (the crate's convention, `sector.rs`).
#[derive(Clone, Debug)]
pub struct Sector {
    /// d, the sector's dimension (pairs of dressed states): Σ b_X·b_Y over its member block pairs.
    pub dimension: usize,
    /// μ = ν_a + ν_b* per pair (1/µs).
    pub mu: Vec<C64>,
    /// B (d × r), the refill's landing on the dressed places: B_(ab),(ij) = W_ai·W_bj*, r the sector's bare ground
    /// pairs (i, j), i, j < g = min(`GROUND`, n), in (i, j) order. Stored dense.
    pub b: Mat,
    /// C (r × d), from the model's jump operators: C_(ij),(ab) = Σ_c (L_cV)_ia·(L_cV)_jb*.
    pub c: Mat,
    /// Per pair whether it is ground-like (both dressed states ground-like).
    pub ground_like: Vec<bool>,
    /// The bound of the refill the Kraus compression drops (1/µs): the trace norm of Σ_c L_cρL_c† − Σ_k K_kρK_k† on a
    /// unit-trace ρ is no more (`sector.rs` `kraus`); the caller books it with the fold's errors. Nought where the
    /// channels' rank is full at round-off.
    pub kraus_dropped: f64,
    /// The dressed basis: n, V, W, the pairs (shared with the folds made of this sector).
    basis: Arc<Basis>,
    /// The node's time the generator was composed at (µs), read again by `derivative`.
    t: f64,
}

/// The dressed basis of a sector (private): n the node's states; V (n × n, row i a node state, column a a dressed
/// state) and W = V⁻¹ (row a a dressed state, column i a node state), both block-diagonal up to the numbering; the
/// pairs (a, b) in place order.
#[derive(Clone, Debug)]
struct Basis {
    n: usize,
    /// g = min(`GROUND`, n), the ground states; W's first g columns are B's Kronecker factor U (`kron.rs`).
    g: usize,
    v: Mat,
    w: Mat,
    pairs: Vec<(usize, usize)>,
    /// Per place its index a·n + b in the full n × n dressed matrix.
    full: Vec<usize>,
    /// Per sector ground pair its index i·g + j among the g² bare ground pairs; and back (usize::MAX off the sector).
    ground: Vec<usize>,
    ground_at: Vec<usize>,
    /// The channels' Kraus mixing T (channels × m, `sector.rs` `kraus`): the compressed channels K_k = Σ_c L_c·T_ck.
    kraus: Mat,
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

/// The errors a fold carries (spec §3.2–§3.4), each relative to the iterate's own size.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct FoldErrors {
    /// The map's k against k+1 error of its value X̃_k: |D_k|/(1 − max(c, `MAP_AGAIN`)), |D_k| = ‖X̃_{k+1} − X̃_k‖/‖X̃_k‖,
    /// c the last ratio of successive changes (the change and the geometric tail beyond it, at the stop's bound on the
    /// tail's ratio).
    pub map: f64,
    /// The dual's k against k+1 error of its value Y_k, the same way; NaN until the dual is made (`fold_slow`).
    pub dual: f64,
    /// q̂ = ‖X̃₂ − X̃₁‖/‖X̃₁‖, the map's ratio at its second step (spec §7.4: the caller maps again where it is
    /// `MAP_AGAIN` or more).
    pub q_hat: f64,
    /// The map's last ratio of successive changes, c (|D_k|/|D_{k−1}|; for k = 1 it is q̂).
    pub map_ratio: f64,
    /// The largest 𝒮 solve error at this node (last change × max(1, c/(1 − c))), as handed in by
    /// `Fold::read_separation`; 0 until then.
    pub solves: f64,
    /// sep_node (1/µs): the least ‖input‖/‖solution‖ read so far (the dual's at `fold`, the later solves' by
    /// `Fold::read_separation`); +∞ where none is read yet (`separated` then takes Λ's distance to μ_F).
    pub separation: f64,
}

/// The ratio of successive changes past which the maps go on (PLAN_FINAL §3.7: "≥ 0.4 就再映射一次"); the callers
/// of `fold_maps` read `FoldErrors::q_hat` and `map_ratio` against it.
pub const MAP_AGAIN: f64 = iterate::MAP_AGAIN;

/// The exact fold of a sector on the slow set P (spec §3.5).
#[derive(Clone, Debug)]
pub struct Fold {
    /// X (q × s): the slow subspace's graph, q = d − s; row i the fast place `fast()[i]`, column j the slow place p[j].
    pub x: Mat,
    /// Λ = L_PP + L_PQ·X (s × s).
    pub lambda: Mat,
    /// The dual (the fast fibre Y and the fast block Λ_F), where made (`fold`, `fold_maps`, `dual`); none from
    /// `fold_slow` until `dual` adds it.
    pub dual: Option<Dual>,
    pub errors: FoldErrors,
    /// The slow set P (indices into the sector's pairs, ascending).
    pub p: Vec<usize>,
    /// The fast places Q, ascending; μ_F; 1/(μ_f − μ_s) (q × s row-major); B_S, C_S, C_F; Z_S = Λ − diag(μ_S); the
    /// cap on the iterations' count (`fold_maps`); X̃_{k+1} − X̃_k (q × s); the sector's basis.
    f: Vec<usize>,
    mu_f: Vec<C64>,
    den: Vec<C64>,
    b_s: Mat,
    c_s: Mat,
    c_f: Mat,
    z_s: Mat,
    steps: Option<usize>,
    step: Mat,
    dimension: usize,
    basis: Arc<Basis>,
}

/// The dual of a fold (spec §3.4): the fast fibre [Y; I] and the fast block.
#[derive(Clone, Debug)]
pub struct Dual {
    /// Y (s × q).
    pub y: Mat,
    /// Λ_F = L_QQ + L_QP·Y = diag(μ_F) + B_F·V, kept at rank r and solved by Woodbury (`FastBlock`).
    pub lambda_f: FastBlock,
}

/// A node the map or a solve finds unseparated (spec §3.3–§3.5).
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

/// A solve's convergence (spec §3.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveError {
    /// The last step's relative change.
    pub last_change: f64,
    /// The ratio c of adjacent changes.
    pub ratio: f64,
    /// ‖rhs‖_F, the solve's input.
    pub input: f64,
    /// ‖Y‖_F, its solution.
    pub solution: f64,
}

impl SolveError {
    /// The solve's error relative to its solution: last change × max(1, c/(1 − c)) (spec §3.3). Work: none.
    pub fn error(&self) -> f64 {
        grown(self.last_change, self.ratio)
    }
}

impl Fold {
    /// The fast places Q (indices into the sector's pairs, ascending), the rows of X.
    pub fn fast(&self) -> &[usize] {
        &self.f
    }

    /// X̃_{k+1} − X̃_k (q × s), the map's last step, read k against k + 1 (PLAN_FINAL §3.7 判够: the instantaneous
    /// change of a reading is its value on [0; (X̃_{k+1} − X̃_k)ρ_P]). Work: none.
    pub fn x_step(&self) -> &Mat {
        &self.step
    }

    /// (Λ_{k+1} − Λ_k)·ρ_P = B_S·C_F·(X̃_{k+1} − X̃_k)·ρ_P on a slow state ρ_P (s): the state term's rate of the
    /// k/k+1 reading (PLAN_FINAL §3.7 判够: "行的估计 = 瞬时变化 + |(Λ₂ − Λ₁)ρ|·min(t, 1/ν_min)"), three
    /// matrix-vector products, Λ_{k+1} never made. Work: q·s + r·q + s·r `COMPLEX`.
    pub fn lambda_step(&self, rho_p: &[C64]) -> (Vec<C64>, Work) {
        let (a, w1) = self.step.apply(rho_p);
        let (b, w2) = self.c_f.apply(&a);
        let (c, w3) = self.b_s.apply(&b);
        (c, w1 + w2 + w3)
    }

    /// The bound of what the jumps' gradients move X¹ by (the coordinator's ruling of 2026-11-25): X¹ = 𝒮⁻²·(−Ric(L̇)),
    /// so ‖δX¹‖ ≤ ‖𝒮⁻¹‖²·(1 + ‖X‖)²·‖δL̂̇‖, ‖Ric(M)‖ ≤ (1 + ‖X‖)²‖M‖, `jump` = ‖δL̂̇‖'s bound (`Sector::jump_bound`), and
    /// each ‖𝒮⁻¹‖ from that solve's own denominators and contraction, max|1/(μ_f − μ_s)|/(1 − max(c, `MAP_AGAIN`)) (the
    /// Jacobi splitting 𝒮 = D(I + D⁻¹N), its contraction read by the solve). `first`, `second` the solves of Ẋ and X¹.
    /// Work: q·s comparisons and X's norm.
    pub fn adiabatic_jump_bound(&self, first: &SolveError, second: &SolveError, jump: f64) -> f64 {
        let largest = self.den.iter().map(|z| z.abs()).fold(0.0, f64::max);
        let inverse = |e: &SolveError| if e.ratio >= 1.0 { f64::INFINITY } else { largest / (1.0 - e.ratio.max(MAP_AGAIN)) };
        let x = 1.0 + frobenius(&self.x.data);
        inverse(first) * inverse(second) * x * x * jump
    }

    /// Hands a later 𝒮 solve of this node to the fold (spec §3.3, §5): its error into `errors.solves` (the
    /// largest), and its quotient ‖input‖/‖solution‖ into `errors.separation` (the least) unless the input is within
    /// round-off, ‖input‖ ≤ γ_d·`scale`, `scale` the size of the terms the caller formed the input of (only the caller
    /// knows them), or the solution is nought. The one place the round-off rule of sep_node is applied. Work: none
    /// counted.
    pub fn read_separation(&mut self, solved: &SolveError, scale: f64) {
        self.errors.solves = self.errors.solves.max(solved.error());
        if solved.input > units::rounding(self.dimension.max(1)) * scale && solved.solution > 0.0 {
            self.errors.separation = self.errors.separation.min(solved.input / solved.solution);
        }
    }
}

/// The exact fold of the sector on the slow set p (spec §3.1–§3.2, §3.4). Owner: "精确折叠 X、Y、Λ". Precondition: p
/// holds the zero mode; p ascending, distinct, within the sector, not empty. Guarantee: X and Y by the one rule
/// (`iterate.rs`: closed first map, the second plain, Anderson(5) from the third, on while the ratio of successive
/// changes is `MAP_AGAIN` or more), the value the iterate X̃_k before the last, Λ_k from the map's own Z_S at it,
/// X̃_{k+1} kept only for the k/k+1 reading (`x_step`, `lambda_step`; PLAN_FINAL l.364), its error
/// |D_k|/(1 − max(c, `MAP_AGAIN`)) booked; the dual (Y_k, Λ_F at Y_k) made; `errors.separation` the dual's reading (or +∞); `Unseparated`
/// where the map or the dual does not converge, or a fast place's μ equals a slow one's or is zero. Work: `fold_slow`'s
/// and `dual`'s.
pub fn fold(sector: &Sector, p: &[usize]) -> Result<(Fold, Work), Unseparated> {
    let (mut f, w1) = folded(sector, p, None)?;
    let w2 = dual(&mut f)?;
    Ok((f, w1 + w2))
}

/// The fold of the sector on p without its dual (`Fold::dual` none): X, Λ and the map's errors alone, for the nodes
/// where no landing, start or K_f reads the fast fibre (PLAN_FINAL §3.7: sep_node takes the dual's reading only "节点上
/// 做了对偶的"; the prototype made the dual at the landings alone). `dual` adds it later. Owner: "精确折叠 X、Λ".
/// Precondition, guarantee: as `fold` for X and Λ; `errors.dual` NaN and `errors.separation` +∞ until the dual is
/// made. Work: per map r·q·s + q·s² `COMPLEX` and the Kronecker landing, Λ's C_F·X, counted.
pub fn fold_slow(sector: &Sector, p: &[usize]) -> Result<(Fold, Work), Unseparated> {
    folded(sector, p, None)
}

/// The fold of the sector on p made with at most `maps` maps past the first, the dual with as many (`14_step.md` §7
/// step 4: the step's explicit-model K_f makes the first map and books its k against k+1 difference, mapping again
/// only where that account decides a judgement). Owner: "精确折叠 X、Y、Λ", the same iteration as `fold` with the
/// caller's count. Precondition: as `fold`; maps ≥ 1. Guarantee: X = X̃_k, k = maps at most (fewer where the ratio
/// falls below `MAP_AGAIN` or round-off comes first), Y likewise, X̃_{k+1} only for the reading; `errors.map`,
/// `errors.dual` read k against k+1, |D_k|/(1 − max(c, `MAP_AGAIN`)) (for k = 1 c = q̂, spec 16 §7.4); `errors.q_hat`
/// and `errors.map_ratio` for the caller's "≥ 0.4 maps again"; Λ at X̃_k, Λ_F at Y_k; `fast_noise` takes it as it
/// takes `fold`'s. Work: as `fold`'s per map made.
pub fn fold_maps(sector: &Sector, p: &[usize], maps: usize) -> Result<(Fold, Work), Unseparated> {
    let (mut f, w1) = folded(sector, p, Some(maps.max(1) + 1))?;
    let w2 = dual(&mut f)?;
    Ok((f, w1 + w2))
}

/// The dual of a fold (spec §3.4), made where it is not yet: Y ← [(B_S − Y·B_F)·V] ⊘ (μ_f − μ_s)ᵀ from
/// Y₁ = (B_S·C_F) ⊘ (μ_f − μ_s)ᵀ by the one rule (the fold's cap on the count where it has one), V = C_F + C_S·Y,
/// Λ_F = diag(μ_F) + B_F·V kept at rank r; `errors.dual` its k/k+1 error, `errors.separation` lowered by its reading
/// ‖B_S·V‖/‖Y‖ (an input within round-off not read). Owner: "精确折叠 Y". Guarantee: `fold.dual` some; nothing done
/// where it is already. `Unseparated` (`Stage::Dual`) where it does not converge or Λ_F's Woodbury factor is
/// singular. Work: Y₁'s s·r·q, per map 2·s·r·q and the Kronecker landing, V's and the reading's s·r·q, K's, counted.
pub fn dual(fold: &mut Fold) -> Result<Work, Unseparated> {
    if fold.dual.is_some() {
        return Ok(Work::default());
    }
    let mut work = Work::default();
    let (s, q, d) = (fold.p.len(), fold.f.len(), fold.dimension);
    let (b_s, c_s, c_f, den, f, basis) = (&fold.b_s, &fold.c_s, &fold.c_f, &fold.den, &fold.f, &fold.basis);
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
    let dualled = fixed_point(first, d, fold.steps, &mut work, map).ok_or(Unseparated { what: Stage::Dual })?;
    // The value Y_k with its V from the map's own V at Y_k.
    let y = Mat { rows: s, cols: q, data: dualled.x };
    let vm = dualled.aux;
    let (bsv, w) = Mat::mul(b_s, &vm);
    work += w;
    let (input, made) = (frobenius(&bsv.data), frobenius(&y.data));
    let scale = frobenius(&b_s.data) * frobenius(&vm.data);
    work += Work(3.0 * (bsv.data.len() + y.data.len() + b_s.data.len() + vm.data.len()) as f64);
    let mu_f: Vec<C64> = fold.mu_f.clone();
    let (lambda_f, w) = FastBlock::new(basis.clone(), f.clone(), &mu_f, vm).ok_or(Unseparated { what: Stage::Dual })?;
    work += w;
    if input > units::rounding(d.max(1)) * scale && made > 0.0 {
        fold.errors.separation = fold.errors.separation.min(input / made);
    }
    fold.errors.dual = before_last(dualled.relative, dualled.ratio);
    fold.dual = Some(Dual { y, lambda_f });
    Ok(work)
}

/// The map part of `fold`, `fold_slow` and `fold_maps`: the one iteration, with at most `steps` steps (the first
/// map counted) where given; no dual.
fn folded(sector: &Sector, p: &[usize], steps: Option<usize>) -> Result<(Fold, Work), Unseparated> {
    let d = sector.dimension;
    debug_assert!(!p.is_empty() && p.windows(2).all(|w| w[0] < w[1]) && p.iter().all(|&k| k < d), "a slow set within the sector");
    let basis = &sector.basis;
    let mut in_p = vec![false; d];
    for &k in p {
        in_p[k] = true;
    }
    let f: Vec<usize> = (0..d).filter(|&k| !in_p[k]).collect();
    let (s, q) = (p.len(), f.len());
    let mut work = Work(MOVED * d as f64);
    let b_s = rows_of(&sector.b, p);
    let c_s = cols_of(&sector.c, p);
    let c_f = cols_of(&sector.c, &f);
    work += Work(MOVED * (s * sector.b.cols + d * sector.c.rows) as f64);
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
    // The map: W = C_S + C_F·X; Z = B·W by Kronecker on S and F; X ← (X·Z_S − Z_F) ⊘ (μ_f − μ_s).
    let flux = |x: &Mat, work: &mut Work| -> Mat {
        let (mut wm, w) = Mat::mul(&c_f, x);
        *work += w;
        *work += wm.add_scaled(C64::ONE, &c_s);
        wm
    };
    let map = |x: &[C64]| -> (Vec<C64>, Mat, Work) {
        let mut w = Work::default();
        let xm = Mat { rows: q, cols: s, data: x.to_vec() };
        let wm = flux(&xm, &mut w);
        let (zs, zf, w1) = basis.land_parts(&wm, p, &f);
        let (xz, w3) = Mat::mul(&xm, &zs);
        let next = xz.data.iter().zip(&zf.data).zip(&den).map(|((a, b), r)| (*a - *b) * *r).collect();
        (next, zs, w + w1 + w3 + Work(2.0 * COMPLEX * (q * s) as f64))
    };
    // X₁ = (−B_F·C_S) ⊘ (μ_f − μ_s).
    let (bc, w) = basis.land(&c_s, &f);
    work += w;
    let first: Vec<C64> = bc.data.iter().zip(&den).map(|(a, r)| -(*a * *r)).collect();
    work += Work(COMPLEX * (q * s) as f64);
    let mapped = fixed_point(first, d, steps, &mut work, map).ok_or(Unseparated { what: Stage::Map })?;
    // The value X̃_k with its Λ_k from the map's own Z_S at X̃_k; X̃_{k+1} only for the k/k+1 reading (PLAN_FINAL
    // l.364: X̃₂ "不是完整映射", no Λ₂).
    let step = Mat { rows: q, cols: s, data: mapped.next.iter().zip(&mapped.x).map(|(a, b)| *a - *b).collect() };
    let x = Mat { rows: q, cols: s, data: mapped.x };
    let z_s = mapped.aux;
    work += Work(MOVED * (q * s) as f64);
    let mut lambda = z_s.clone();
    for (i, m) in mu_s.iter().enumerate() {
        lambda[(i, i)] = lambda[(i, i)] + *m;
    }
    let errors = FoldErrors {
        map: before_last(mapped.relative, mapped.ratio),
        dual: f64::NAN,
        q_hat: mapped.first_ratio,
        map_ratio: mapped.ratio,
        solves: 0.0,
        separation: f64::INFINITY,
    };
    let fold = Fold {
        x,
        lambda,
        dual: None,
        errors,
        p: p.to_vec(),
        f,
        mu_f,
        den,
        b_s,
        c_s,
        c_f,
        z_s,
        steps,
        step,
        dimension: d,
        basis: basis.clone(),
    };
    Ok((fold, work))
}

/// Y with 𝒮(Y) = rhs (spec §3.3). Owner: "𝒮 的求解". Precondition: rhs q × s. Guarantee: by the module's one rule
/// (the first step rhs ⊘ (μ_f − μ_s), the second the first with the refill N(Y), Anderson from the third, on while
/// the ratio of successive changes is `MAP_AGAIN` or more), its last change, ratio and the norms of input and solution
/// in `SolveError` (hand it to `Fold::read_separation`); `Unseparated` where it does not converge. Work: per step
/// r·q·s + 2·q·s² `COMPLEX` and the Kronecker landing, counted.
pub fn solve_s(fold: &Fold, rhs: &Mat) -> Result<(Mat, SolveError, Work), Unseparated> {
    let (q, s) = (fold.x.rows, fold.x.cols);
    debug_assert!(rhs.rows == q && rhs.cols == s, "a right-hand side q × s");
    let mut work = Work::default();
    // N(Y) = (B·C_F·Y)_F − X·(B·C_F·Y)_S − Y·Z_S.
    let jacobi = |y: &[C64]| -> (Vec<C64>, (), Work) {
        let ym = Mat { rows: q, cols: s, data: y.to_vec() };
        let (u, mut w) = Mat::mul(&fold.c_f, &ym);
        let (ns, nf, w1) = fold.basis.land_parts(&u, &fold.p, &fold.f);
        let w2 = Work::default();
        let (xn, w3) = Mat::mul(&fold.x, &ns);
        let (yz, w4) = Mat::mul(&ym, &fold.z_s);
        w += w1 + w2 + w3 + w4;
        let next = (0..q * s).map(|k| (rhs.data[k] - (nf.data[k] - xn.data[k] - yz.data[k])) * fold.den[k]).collect();
        (next, (), w + Work((COMPLEX + 3.0 * MOVED) * (q * s) as f64))
    };
    let first: Vec<C64> = rhs.data.iter().zip(&fold.den).map(|(a, r)| *a * *r).collect();
    work += Work(COMPLEX * (q * s) as f64);
    let solved = fixed_point(first, fold.dimension, None, &mut work, jacobi).ok_or(Unseparated { what: Stage::Solve })?;
    let input = frobenius(&rhs.data);
    let solution = frobenius(&solved.next);
    work += Work(6.0 * (q * s) as f64);
    let err = SolveError { last_change: solved.relative, ratio: solved.ratio, input, solution };
    Ok((Mat { rows: q, cols: s, data: solved.next }, err, work))
}

/// Whether the node is separated (spec §5): the map converged and P's displacement below sep_node. Owner and
/// judgement "分得开", the one implementation. Precondition: `mu_slow` the slow pairs' μ before the fold; the
/// fold's later solves handed in by `Fold::read_separation`. Guarantee: true iff max_j min_s |λ_j − μ_s| <
/// sep_node, λ_j Λ's eigenvalues, sep_node `errors.separation` where read and else min_j min_f |λ_j − μ_f|; false
/// where Λ does not decompose. (A fold exists only where its map converged.) Work: Λ's `eig` and s·d comparisons.
pub fn separated(fold: &Fold, mu_slow: &[C64]) -> bool {
    let Ok((e, _)) = eig(&fold.lambda) else { return false };
    let near = |v: C64, of: &[C64]| of.iter().map(|m| (*m - v).abs()).fold(f64::INFINITY, f64::min);
    let moved = e.values.iter().map(|&v| near(v, mu_slow)).fold(0.0, f64::max);
    let sep = if fold.errors.separation.is_finite() {
        fold.errors.separation
    } else {
        e.values.iter().map(|&v| near(v, &fold.mu_f)).fold(f64::INFINITY, f64::min)
    };
    moved < sep
}

/// K_f from (X, Y, Λ_F) for the three force probes f_a (spec §8; `14_step.md` §7 step 5). Owner: "力噪声的快部分
/// K_f". Precondition: `probes` the F_tot axes as lab operators on the node's states (n × n each), the fold made of
/// the sector whose basis they are read in. Guarantee: K_a with tr(K_aρ) = f_a·[Y; I](−Λ_F)⁻¹·b(ρ̂) for every ρ, b the
/// fast coordinate (I − XY)⁻¹(ρ̂_Q − Xρ̂_P): the fast part of ∫₀^∞ ⟨F_a(t)⟩ dt, Hermitian (taken (K + K†)/2, its
/// anti-Hermitian rest round-off); `Unseparated` (`Stage::Solve`) where I − YX is singular, (`Stage::Dual`) where the
/// fold has no dual (`fold_slow` without `dual`). Work: (−Λ_F)⁻ᵀ on three
/// right-hand sides by Woodbury through r, the s-dimensional (I − YX) solve and the basis changes, counted.
pub fn fast_noise(fold: &Fold, probes: &[Mat; 3]) -> Result<([Herm; 3], Work), Unseparated> {
    let (q, s) = (fold.x.rows, fold.x.cols);
    let n = fold.basis.n;
    let mut work = Work::default();
    let Some(dual) = fold.dual.as_ref() else { return Err(Unseparated { what: Stage::Dual }) };
    // The probes on the dressed places, their P and Q parts: rhs = f_Q + Yᵀf_P (q × 3), f_P kept (s × 3).
    let mut fp = Mat::zeros(s, 3);
    let mut fq = Mat::zeros(q, 3);
    for (a, probe) in probes.iter().enumerate() {
        let (f, w) = functional_of(&fold.basis, probe);
        work += w;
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
    let (mut wv, w) = dual.lambda_f.solve_transposed(&fq);
    work += w;
    for z in wv.data.iter_mut() {
        *z = -*z;
    }
    // k_Q = w + Yᵀ(I − YX)⁻ᵀXᵀw; k_P = −Xᵀk_Q.
    let xt = transpose(&fold.x);
    let (yx, w) = Mat::mul(&dual.y, &fold.x);
    work += w;
    let mut small = Mat::identity(s);
    work += small.add_scaled(-C64::ONE, &yx);
    let small = transpose(&small);
    let (lu_s, w) = Lu::factor(&small).map_err(|_| Unseparated { what: Stage::Solve })?;
    work += w;
    let (xtw, w) = Mat::mul(&xt, &wv);
    work += w;
    let (z, w) = lu_s.solve(&xtw);
    work += w;
    let (ytz, w) = Mat::mul(&yt, &z);
    work += w;
    let mut kq = wv;
    work += kq.add_scaled(C64::ONE, &ytz);
    let (mut kp, w) = Mat::mul(&xt, &kq);
    work += w;
    for v in kp.data.iter_mut() {
        *v = -*v;
    }
    work += Work(MOVED * 2.0 * (q * s + s * s) as f64);
    // Back to the lab: tr(Kρ) = Σ k_(ab)ρ̂_(ab), ρ̂ = WρW†, so K = W†·k̃ᵀ·W, k̃_ab = k_(ab).
    let mut out: [Herm; 3] = Default::default();
    for (a, slot) in out.iter_mut().enumerate() {
        let mut kv = vec![C64::ZERO; fold.dimension];
        for (i, &k) in fold.p.iter().enumerate() {
            kv[k] = kp[(i, a)];
        }
        for (i, &k) in fold.f.iter().enumerate() {
            kv[k] = kq[(i, a)];
        }
        let (k, w) = operator_of(&fold.basis, &kv);
        work += w;
        let mut h = Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                h[(i, j)] = (k[(i, j)] + k[(j, i)].conj()).scale(0.5);
            }
        }
        work += Work((MOVED + 2.0) * (n * n) as f64);
        *slot = Herm(h);
    }
    Ok((out, work))
}

/// The rows `idx` of m.
fn rows_of(m: &Mat, idx: &[usize]) -> Mat {
    let mut out = Mat::zeros(idx.len(), m.cols);
    for (i, &k) in idx.iter().enumerate() {
        out.data[i * m.cols..(i + 1) * m.cols].copy_from_slice(&m.data[k * m.cols..(k + 1) * m.cols]);
    }
    out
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
