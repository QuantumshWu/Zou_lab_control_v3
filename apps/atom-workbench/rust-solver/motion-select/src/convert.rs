//! The model difference converted to every reading's A (spec `17_select.md` §2). Owner (`20_ownership.md` §1) of
//! "丢失的对偶式（μ、D 的池化，后向方程 u）" (`loss`), "温度的 D_loc、J_lin、W，J_M 的上界，切线 α̃"
//! (`temperature`), "推力与速度的换算" (`motion`), "二阶项 x·|δ|、e_path" (`second_order`). Each reading's A per
//! time and window (`Choice::at`); the statistics always the delete-a-group jackknife over G's trajectories, the
//! whole conversion redone for each group left out.
//!
//! **Shown rows** (§2.1): read on the paths, the weighted mean + q_t·se + e_fold + e_nodes + e_ad + e_fibre.
//!
//! **Loss, the first-order dual** (§2.2) 【R6 C.2】: the orbit-averaged energy a one-dimensional Markov process,
//! 𝒜 = μ(E)∂_E + D(E)∂²_E; u(E, τ) = P_E(lost within τ) by the backward equation ∂_τu = 𝒜u, u(E_esc) = 1,
//! u(·, 0) = 0, ∂_Eu = 0 at the bottom; the candidate's 𝒜 + δ𝒜, so at first order
//! δL(t) = E_paths ∫₀^{min(t, T_L)} [δμ(E_s)·∂_Eu(E_s, t − s) + δD(E_s)·∂²_Eu(E_s, t − s)] ds, heating and cooling
//! alike; at δμ/μ = δD/D it is the "other clock" result exactly. Per reading: E by `Scene::loss_energy`; μ_ref =
//! Σ_a H_a + v·(F̄ − F_trap), F_trap = −∇V_loss; D_E = Σ_a m·v_a²·H_a; δμ = δP = Σ_a (δH_a + δF_a·v_a); δD_E =
//! Σ_a m·v_a²·δH_a. Algorithm: equal-count energy bins (equal path time), ⌈√(paths × readings per path)⌉ bins, four
//! time-weighted conditional means each; a tridiagonal 𝒜 on the bin centres (non-uniform second differences, reflecting
//! bottom, an absorbing node at E_esc); u by Crank–Nicolson on the readings' time lattice to the run's length; summed
//! along each path, the strata's weights; the jackknife redoing all. The self-check: |ΔL| between the pooled model's
//! reference loss L_model(t) and the scout G's loss mapped to the reference books |ΔL|/L·|δL| into A beside §2.5.
//!
//! **Temperature** (§2.3) 【R1】: per axis Ṫ_a = (ħ²/m·k_B)·(D_loc,a + J_lin,a + J_M,a) + W_a, the trajectory's own
//! energy equation. D_loc, J_lin and W read deterministically on the reference's and the candidate's exact folds: two
//! backward sweeps per axis give y_a(u) = ∫_u^L R_a(s, u)·F_tot,a(s)ᵀ·𝒰(s, u) ds; J_lin's source
//! Σ_c b_c·L_cρL_c† − (the kick's mean)·ρ; F_tot = F − (i/2)Σ(L†∇L − ∇L†L); about 10–20 % more per node. J_M by its
//! deterministic bound |J_M| ≤ ∫ √(Var_ρ(F_a)·Var_ρ(y_a)) du (zero by structure where F_a is proportional to the
//! identity on the slow block, per node). The difference δP_a = (ħ²/m·k_B)·(δD_loc + δJ_lin) + δW_a, the two J_M
//! bounds added into A; dδT_a/dt = δP_a − α̃_a·δT_a, α̃_a = −∂(H_a + W_a)/∂E_a by a weighted least-squares slope on
//! the paths' windows (the loss's energy bins), δT_a(t) = ∫₀ᵗ e^{−α̃_a(t−s)}·δP_a(s) ds, windows from τ_mem; each path
//! before its loss only; degenerate coupled axes read together; only the total T has a target.
//!
//! **Push and mean velocity** (§2.4): the paths' force differences regressed on the reference force, by time scaling;
//! integrated to a velocity difference over min(t, 1/ω), ω the walks' measured velocity sign changes, the longest per
//! axis.
//!
//! **Second order** (§2.5): each A gains x·|δ| (loss |δL|/L, temperature |δT/T|). The paths come from G: e_path
//! 【R2 §3.2】 -- instantaneous readings e_clock(t) = |R_c(t) − R_c(t/(1 + x̄_G(t)))|; integral readings
//! A_c(t) = ∫₀ᵗ ḡ_c, e_clock(t) = x̄_G(t)·|t·ḡ_c(t) − A_c(t)|, the value at t/(1 + x̄_G) linear between windows;
//! x̄_G(t) G's relative scattering difference to the reference averaged over every path to t; the stationary part
//! e_stat(t) = (|A_T,G(t)|/T_ref(t))·|A_c(t)|; e_path = max(e_clock, e_stat), added beside x·|δ|.
//!
//! **Node deviation** (§2.6): the table nodes' ∫x dt converted as `13_node.md` §4, beside A.

use crate::paths::Accounts;
use motion_core::Work;
use motion_stats::Quantity;

/// Every reading's model error A at one time (skeleton-added type: `Choice::at(t)` returns it; the spec calls it
/// "Accounts", the name `paths::run`'s output also has).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ModelErrors {
    pub t: f64,
    /// Per quantity its A, with e_path (the part from G's paths) apart for the recheck.
    pub entries: Vec<(Quantity, f64, f64)>,
}

/// The loss's A per output time by the first-order dual (spec §2.2). Owner: "丢失的对偶式". Precondition: `accounts`
/// of the reference and one candidate; `times` the outputs. Guarantee: δL(t) per output with its jackknife SE and
/// the self-check's term. Work: bins × time points × a constant, counted.
pub fn loss(accounts: &Accounts, candidate: usize, times: &[f64]) -> (Vec<(f64, f64)>, Work) {
    todo!()
}

/// The total temperature's A per output time (spec §2.3). Owner: "温度的 D_loc、J_lin、W，J_M 的上界，切线 α̃".
/// Guarantee: δT(t) by the general form with the J_M bounds added. Work: the sweeps' counted work.
pub fn temperature(accounts: &Accounts, candidate: usize, times: &[f64]) -> (Vec<(f64, f64)>, Work) {
    todo!()
}

/// The push's and the mean velocity's A per axis and output time (spec §2.4). Owner: "推力与速度的换算". Work:
/// the regressions', counted.
pub fn motion(accounts: &Accounts, candidate: usize, times: &[f64]) -> (Vec<[(f64, f64); 6]>, Work) {
    todo!()
}

/// The second-order terms x·|δ| and e_path of one reading's first-order A (spec §2.5). Owner: "二阶项 x·|δ|、
/// e_path". Inputs: the measured x, δ, the reading's kind (instantaneous or integral), x̄_G(t), A_T,G/T_ref and the
/// reading's windows. Work: negligible, a few per window.
pub fn second_order(x: f64, delta: f64, integral: bool, x_g: f64, relative_t_error: f64, windows: &[(f64, f64)]) -> (f64, f64) {
    todo!()
}
