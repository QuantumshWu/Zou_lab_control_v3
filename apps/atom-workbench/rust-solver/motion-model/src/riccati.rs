//! The exact fold's solver (spec `16_refold_paths.md` §2–§3, §5, §8), shared by the selection and the force noise's
//! fast part. Owner (`20_ownership.md` §1–§2) of "精确折叠 X、Y、Λ、𝒮 的求解", "分得开" (`separated`, also the
//! judgement) and "力噪声的快部分 K_f" (`fast_noise`).
//!
//! **The frame** (§2): on a sector ρ̇ = Lρ, L = L₀ + R (no-jump evolution and refill). In the dressed basis (the
//! node's block decomposition, `blocks.rs`) L̂ = diag(μ) + B·C, B a rank-one Kronecker form, C from the model's jump
//! operators. The generator A = −i(H − c_g), c_g the real mean of all ground diagonals, cancelling exactly in
//! Aρ + ρA† and in μ = ν_a + ν_b*. Each block refined once on the ground-like invariant subspace (`refine_ground`).
//!
//! **The slow invariant subspace** (§3.1): the graph {[ρ_P; Xρ_P]}, X solving L_QP + L_QQ·X = X·(L_PP + L_PQ·X);
//! Λ = L_PP + L_PQ·X. It exists and is unique where the spectra are apart in the complex plane (Stewart 1973).
//!
//! **The map** (§3.2): X̃ ← [(X̃·B_S − B_F)·(C_S + C_F·X̃)] ⊘ (μ_f − μ_s) from X = 0; the first map is the second-order
//! fold, the fixed point the exact fold; Anderson(5) from the second on; stopped by `richardson`'s k against k+1, at
//! round-off or with its error booked (e_fold). The trace is exact at the fixed point alone:
//! ℓ_kᵀ·Λ_k = −1_Qᵀ·Ric(X_k); readings are normalized by the lifted trace; the trace mode is removed before reading
//! the memory time.
//!
//! **𝒮** (§3.3): 𝒮(Y) = (L_QQ − X·L_PQ)·Y − Y·Λ, inverted by every later solve (Ẋ, X¹, Ẍ, Z², the dual): at least two
//! Jacobi steps, the refill N(Y) from the second, then the map's own rule to convergence; not converging is failure
//! (the node unseparated). Each solve gives its last relative change and the ratio c of adjacent changes; its error =
//! last change × max(1, c/(1 − c)), the nodes' largest times a₁ into e_fold.
//!
//! **The dual Y** (§3.4): the dual Riccati equation gives the fast fibre, T = [[I, Y], [X, I]]; iterated by the map's
//! own rule (not the original map's count); not converging is unseparated; its k against k+1 error into the landing
//! Q and e_fibre.
//!
//! **Separated** (§5), the one judgement: the map converged, and P's displacement max_j min_s |λ_j − μ_s| < sep_node,
//! sep_node the least ‖input‖/‖solution‖ of the node's converged 𝒮 solves (the dual included; a solve whose input is
//! within round-off does not count) -- homogeneous of degree zero in the input, regular at turning points; with no
//! such solve (no motion at all) the least distance of Λ's eigenvalues to μ_F.
//!
//! **K_f** (§8): the force noise from the resolvent 𝓡 split on 𝓛's fast and slow invariant subspaces given by
//! (X, Y): 𝓡 = Π_f𝓡Π_f + Π_s𝓡Π_s exactly. `fast_noise` gives K_f in closed form from (X, Y, Λ_F)
//! (`14_step.md` §7 step 5): w = (−Λ_F)⁻ᵀ(f_Q + Yᵀf_P) with one q-dimensional factorization and three right-hand
//! sides, k_Q = (I − XY)⁻ᵀw, k_P = −Xᵀk_Q, back to the lab basis. One function, two callers: the selection's 32-state
//! reference on the path nodes (P by the cut, `16_refold_paths.md` §4) and the trajectory's explicit cluster at the
//! step's middle (P all ground-like pairs).

use crate::blocks::BlockEig;
use crate::node::Node;
use motion_core::{Herm, Mat, Work, C64};

/// A Liouville sector in the dressed basis: L̂ = diag(μ) + B·C (spec §2). Skeleton-added type (the spec names the
/// argument "sector").
///
/// **The basis and the change of coordinates are owned here alone** (the coordinator, 2026-11-24), shared by the
/// selection and the step's fast part. The sector holds every one of the n² pairs of dressed states: a pair (a, b)
/// is a pair of dressed-state indices, the dressed states numbered block after block in `BlockEig`'s block order
/// (within a block in its `Eig`'s order); `pairs()` gives the order, row-major in (a, b): place a·n + b. The dressed
/// coordinate of a lab density ρ is ρ̂ = WρW† (W = V⁻¹, block-diagonal), ρ = Vρ̂V†.
#[derive(Clone, Debug)]
pub struct Sector {
    /// d, the sector's dimension (pairs of dressed states): n².
    pub dimension: usize,
    /// μ = ν_a + ν_b* per pair (1/µs).
    pub mu: Vec<C64>,
    /// B (d × r), the refill's rank-r Kronecker factor.
    pub b: Mat,
    /// C (r × d), from the model's jump operators.
    pub c: Mat,
    /// Per pair whether it is ground-like (both dressed states ground-like).
    pub ground_like: Vec<bool>,
    /// The dressed basis: n, V, W, the pairs (shared with the folds made of this sector).
    basis: std::sync::Arc<Basis>,
    /// The node's time the generator was composed at (µs), read again by `derivative`.
    t: f64,
}

/// The dressed basis of a sector (private): n the node's states; V (n × n, row i a node state, column a a dressed
/// state) and W = V⁻¹ (row a a dressed state, column i a node state), both block-diagonal up to the numbering; the
/// pairs (a, b) in place order.
#[derive(Clone, Debug)]
struct Basis {
    n: usize,
    v: Mat,
    w: Mat,
    pairs: Vec<(usize, usize)>,
}

/// The errors a fold carries (spec §3.2–§3.4).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct FoldErrors {
    /// The map's k against k+1 error (`richardson`).
    pub map: f64,
    /// The dual's k against k+1 error.
    pub dual: f64,
    /// The largest 𝒮 solve error at this node (last change × max(1, c/(1 − c))).
    pub solves: f64,
    /// sep_node (1/µs).
    pub separation: f64,
}

/// The exact fold of a sector on the slow set P (spec §3.5).
#[derive(Clone, Debug)]
pub struct Fold {
    /// X (q × s): the slow subspace's graph, q = d − s.
    pub x: Mat,
    /// Y (s × q): the dual, the fast fibre.
    pub y: Mat,
    /// Λ = L_PP + L_PQ·X (s × s).
    pub lambda: Mat,
    /// Λ_F, the fast block (q × q).
    pub lambda_f: Mat,
    pub errors: FoldErrors,
    /// The slow set P (indices into the sector's pairs).
    pub p: Vec<usize>,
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
}

impl Sector {
    /// The sector of a node's states in its dressed basis (spec §2). Precondition: `eig` the node's block
    /// decomposition, refined for the reference. Guarantee: L̂ = diag(μ) + B·C with c_g cancelled exactly. Work: the
    /// basis change of the channels, counted.
    ///
    /// The generator is the node's at time t: the beat slots composed, Ĝ(t) = Σ_k Ĝ_k e^{iΩ_k t} (Ω_k the node's
    /// `beats()`, the rest slot k = 0 at Ω₀ = 0), with every channel L_c (the coordinator, 2026-11-24: on scenes with
    /// beats the nodes are laid by the beat, each one a static node, spec §9). Precondition also: every channel lands
    /// on the ground states (rows of node states < `GROUND` alone); `Err` otherwise.
    pub fn of(node: &Node, eig: &BlockEig, t: f64) -> Result<(Sector, Work), String> {
        todo!()
    }

    /// The pairs (a, b) of dressed-state indices in place order (row-major: place a·n + b). Work: none.
    pub fn pairs(&self) -> &[(usize, usize)] {
        todo!()
    }

    /// The dressed coordinate ρ̂ = WρW† of a lab density ρ (n × n, the node's states), in place order. Guarantee:
    /// `unembed(embed(ρ))` = ρ to n·u·κ₂(V)². Work: two n × n × n products.
    pub fn embed(&self, rho: &Mat) -> (Vec<C64>, Work) {
        todo!()
    }

    /// The lab density ρ = Vρ̂V† (n × n) of a dressed coordinate ρ̂ (d, place order). Work: two n × n × n products.
    pub fn unembed(&self, v: &[C64]) -> (Mat, Work) {
        todo!()
    }

    /// The row vector f (d, place order) of the reading tr(Oρ) on the dressed coordinate: tr(Oρ) = Σ_(ab) f_(ab) ρ̂_(ab),
    /// f_(ab) = (V†OV)_ba. The trace is the reading of O = I. Used for the shown rows, the force and the channels'
    /// second moments. Work: two n × n × n products.
    pub fn functional(&self, o: &Mat) -> (Vec<C64>, Work) {
        todo!()
    }

    /// L̂̇ = ∂ₜL̂ + v·∇L̂ at the time t the sector was made at (d × d, place order, dense), in this sector's dressed basis: ∂ₜ by each
    /// beat slot's iΩ_k, ∇ by the node's gradients ∂_iH_eff (per slot) and its channels' gradients ∂_iL_c (the
    /// decay's ∇Γ = Σ(∇L†L + L†∇L), the refill's ∇L ρ L† + L ρ ∇L†). `velocity` (µm/µs) the path's v. Precondition:
    /// the sector made of this node and `eig` at this t. Work: the products, counted.
    pub fn derivative(&self, node: &Node, eig: &BlockEig, velocity: [f64; 3]) -> (Mat, Work) {
        todo!()
    }
}

/// The exact fold of the sector on the slow set p (spec §3.1–§3.2, §3.4). Owner: "精确折叠 X、Y、Λ". Precondition: p
/// holds the zero mode. Guarantee: X and Y at their fixed points to round-off or with their k/k+1 errors booked;
/// `Unseparated` where the map or the dual does not converge. Work: per map d·s·r `COMPLEX`, counted.
pub fn fold(sector: &Sector, p: &[usize]) -> Result<(Fold, Work), Unseparated> {
    todo!()
}

/// Y with 𝒮(Y) = rhs (spec §3.3). Owner: "𝒮 的求解". Precondition: rhs q × s. Guarantee: converged with its error
/// read as above; `Unseparated` where it does not converge. Work: per sweep the products, counted.
pub fn solve_s(fold: &Fold, rhs: &Mat) -> Result<(Mat, SolveError, Work), Unseparated> {
    todo!()
}

/// Whether the node is separated (spec §5): the map converged and P's displacement below sep_node. Owner and
/// judgement "分得开", the one implementation. Precondition: `mu_slow` the slow pairs' μ before the fold. Guarantee:
/// as stated. Work: s·d comparisons.
pub fn separated(fold: &Fold, mu_slow: &[C64]) -> bool {
    todo!()
}

/// K_f from (X, Y, Λ_F) for the three force probes f_a (spec §8; `14_step.md` §7 step 5). Owner: "力噪声的快部分
/// K_f". Precondition: `probes` the F_tot axes on the sector. Guarantee: the closed form above. Work: one q-dimensional
/// LU, three right-hand sides, the (I − XY) solve and the basis change, counted.
pub fn fast_noise(fold: &Fold, probes: &[Mat; 3]) -> Result<([Herm; 3], Work), Unseparated> {
    todo!()
}
