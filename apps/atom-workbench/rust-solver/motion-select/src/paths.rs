//! The reference and the candidates advanced along the paths (spec `16_refold_paths.md` §1, §4, §6, §7, §9–§11).
//! Owner (`20_ownership.md` §1–§2) of "τ_mem" (`memory`), "X¹、Ẍ、Z²、e_ad、q̂" (through `riccati::solve_s`),
//! "格子推进、e_nodes、e_steps、e_fold、e_fibre", and of the judgement "节点间距要不要减半". The slow set is in
//! `paths/slow_set.rs`, the start in `paths/start.rs`.
//!
//! **What** (§1): a candidate's model error A = |E_cand[O] − E_ref[O]|, the reference the 32-state model. At the dual
//! expansion's first order A is the difference of "the internal state's action on the motion, given the path": along a
//! frozen path a linear functional of ρ, deterministic; the statistics come from between paths alone. 【U §4.1】 The
//! reference and the candidates walk the same paths, the same nodes, and read the same readings.
//!
//! **τ_mem** (§6, `memory`, the one implementation): 1/(Λ's slowest nonzero decay rate), the trace mode removed. At the
//! selection's start estimated on the scout start's node, the path length L = min(T, 5τ_mem); after the paths, the
//! longest τ_mem over the reference's and every candidate's Λ on the path nodes; where 5 times it exceeds L the paths
//! are extended along their walks with new windows, nothing computed is computed again. The split's prior calls the
//! same function at the structure point (`12_structure_fold.md` §6.4).
//!
//! **The adiabatic order** (§7): X¹ = −𝒮⁻²·Ric(L̇), L̇ = ∂ₜL + v·∇L; advanced by Λ_lag = Λ + L_PQ·X¹, read lifted by
//! X + X¹; X¹ taken as a₁ against its share says. Between nodes the manifold to second-order time Taylor, X + (t −
//! tₙ)Ẋ + ½(t − tₙ)²Ẍ + X¹, Ẍ by one more 𝒮 solve. Z²: 𝒮(Z²) = Ż¹ + Z¹·L_PQ·Z¹ (with beats the time derivative holds
//! ∂ₜL), at every node; e_ad = |A(X + Z¹ + Z²) − A(X + Z¹)|, a₁ = |A(X + Z¹) − A(X)|. q̂ per window from its own e_ad
//! and a₁ (not read where both are within the window lattice's round-off); booked e_ad·max(1, q̂/(1 − q̂)); a window
//! with q̂ ≥ 1 grows P on the stretch of the paths where theirs is, else the whole sector, then judged again. e_fold
//! likewise |D_k|·max(1, q̂/(1 − q̂)), at k = 1 q̂ the paths' largest ‖X̃₂ − X̃₁‖/‖X̃₁‖ per window; the first map's
//! check from Λ₁ and one more product X̃₂ on the node's own state: rows instantaneous change + |(Λ₂ − Λ₁)ρ|·min(t,
//! 1/ν_min), rates instantaneous × (1 + N_mem), N_mem = λ·min(t, 1/ν_min).
//!
//! **Advancing** (§9): the scout's trajectories split by dwell in two strata (held to the end, lost), half each,
//! weighted by their stratum's share, cut to L; nodes every h along a path, with beats several static nodes per beat
//! period by h/2h, ∂ₜL from the node's beats. The lattice step, one way for the slow block and the whole sector:
//! the eigen-decomposition of the generator frozen at the cell's middle (slow s-dimensional, whole d), its frozen part
//! exact; the rest δ·first + ½δ²·second in its eigenbasis's interaction picture by Magnus's first term, the
//! oscillatory integrals elementwise in closed form; the sub-steps per cell by h/2h. Advanced and read on P by Λ_lag,
//! lifted by X + X¹. Parallel between paths and models; the whole sector's decomposition shared by the variants at
//! one node.
//!
//! **Errors** (§11): e_nodes -- A at h and 2h, one more advance at 4h (nodes at hand), `order_check`: asymptotic |ΔA|/3,
//! otherwise |ΔA|; h halved and recomputed only where it decides a verdict; e_steps the lattice's sub-steps, h/2h
//! alike; e_fold §3.2, §7.4; e_ad §7.4; e_fibre §10. Each per window, the paths' weighted mean; A's statistics from
//! between paths.

mod slow_set;
mod start;

use motion_core::{Vec3, Work};
use motion_model::riccati::Fold;
use motion_model::Model;

/// One path: a scout trajectory cut to the length L (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// The walk (the scout trajectory's number).
    pub walk: u64,
    /// Whether its stratum is the lost one.
    pub lost: bool,
    /// Its weight (its stratum's share over the stratum's paths).
    pub weight: f64,
    /// The path's start time on its walk (µs).
    pub start: f64,
    /// Its nodes (t µs, r µm, κ 1/µm), every h.
    pub nodes: Vec<(f64, Vec3, Vec3)>,
    /// The scout trajectory's ground block at the start (8 × 8 row-major).
    pub ground: Vec<motion_core::C64>,
}

/// The paths drawn from the scout (spec §9).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PathSet {
    pub paths: Vec<Path>,
}

/// What `run` takes: the paths, their node spacing h, their length L and the windows (spec §9, §6).
#[derive(Clone, Debug, PartialEq)]
pub struct Paths {
    pub set: PathSet,
    /// h (µs).
    pub spacing: f64,
    /// L = min(T, 5τ_mem) (µs).
    pub length: f64,
    /// The windows (start, end) (µs).
    pub windows: Vec<(f64, f64)>,
}

/// One model's account on the paths (spec §13): the shown rows' A and its parts, per window.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Account {
    /// A, the paths' weighted mean (row units), per window.
    pub a: Vec<f64>,
    pub e_nodes: Vec<f64>,
    pub e_steps: Vec<f64>,
    pub e_fold: Vec<f64>,
    pub e_ad: Vec<f64>,
    pub e_fibre: Vec<f64>,
    /// Per window, per path the path's own A (for the statistics between paths).
    pub per_window: Vec<Vec<f64>>,
}

/// Per path, model and window the quantities the conversions read (skeleton-added: `17_select.md` §2 reads them
/// from `run`'s output).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct WalkWindow {
    pub path: usize,
    pub model: usize,
    pub window: usize,
    /// The loss energy (rad/µs) by `Scene::loss_energy`.
    pub energy: f64,
    /// H_a = (ħ²/m·k_B)·(D_loc,a + J_lin,a) (µK/µs), W_a (µK/µs), the J_M bound per axis.
    pub heating: Vec3,
    pub power: Vec3,
    pub memory_bound: Vec3,
    /// The mean force F̄ (1/µm/µs) and velocity (µm/µs).
    pub force: Vec3,
    pub velocity: Vec3,
    /// The shown rows (32).
    pub rows: Vec<f64>,
}

/// `run`'s output (spec §13): per model its account, and the per-window quantities.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Accounts {
    /// Per model, in the order given: the reference first.
    pub models: Vec<Account>,
    pub walks: Vec<WalkWindow>,
}

/// The reference and every candidate advanced along the paths (spec §9–§11, §13). Owner: "格子推进、e_nodes、
/// e_steps、e_fold、e_fibre"; judgement "节点间距要不要减半". Precondition: `models[0]` the 32-state reference.
/// Guarantee: every model on the same paths, nodes and readings; the parts booked per window; bit-for-bit
/// reproducible (parallel between paths, reduced in path order). Work: the lattices', folds' and solves' counted work.
pub fn run(paths: &Paths, models: &[&Model]) -> (Accounts, Work) {
    todo!()
}

/// τ_mem = 1/(Λ's slowest nonzero decay rate), the trace mode removed (spec §6). Owner: "τ_mem", the one
/// implementation. Precondition: `fold` a node's exact fold. Guarantee: finite and > 0 where Λ has a nonzero decay,
/// else infinite. Work: one s-dimensional eigen-decomposition.
pub fn memory(fold: &Fold) -> (f64, Work) {
    todo!()
}
