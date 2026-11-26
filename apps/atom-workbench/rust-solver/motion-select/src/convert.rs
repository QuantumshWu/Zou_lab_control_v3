//! The model difference converted to every reading's A (spec `17_select.md` §2). Owner (`20_ownership.md` §1) of
//! "丢失的对偶式（μ、D 的池化，后向方程 u）" (`loss`), "温度的 D_loc、W，弛豫率 α"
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
//! **Temperature** (§2.3): per axis Ṫ_a = (ħ²/m·k_B)·D_loc,a + W_a, D_loc the scattered light's momentum diffusion
//! (with the landings' white part) and W the mean force's power, read deterministically on the reference's and the
//! candidate's exact folds. The jumps' dipole-force fluctuation is neither read nor booked: the prototype's and V3's
//! (impl-s select.rs l.139–152, V3 select.rs l.185–198 "What the account leaves out ... It is not read"), the user's
//! decision of 2026-11-26 (AUDIT2_FINAL §5 item 1 (a)). The difference δP_a = (ħ²/m·k_B)·δD_loc + δW_a, the landings'
//! errors on H_a added into A; dδT_a/dt = δP_a − α̃_a·δT_a, α̃_a = −∂(H_a + W_a)/∂E_a by a weighted least-squares slope on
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

mod dual;
mod pool;
mod relax;

use crate::paths::Accounts;
use dual::Walk;
use motion_core::units::KT_PER_UK;
use motion_core::Work;
use motion_stats::{jackknife, Quantity};
use motion_step::{Outcome, Trajectory};

/// The pilot model's trajectories' course (V3's `Course`, select.rs l.1379–1460): per output its kinetic temperature
/// per lab axis (µK), the held trajectories' velocity variance k_BT_a = m·Var v_a, none where fewer than two are held.
/// The selection's course is the scout's, the recheck's the pilot's (spec 17 §6).
#[derive(Clone, Debug, Default)]
pub(crate) struct Course {
    pub times: Vec<f64>,
    pub temperature: Vec<Option<[f64; 3]>>,
}

impl Course {
    /// The course of `runs` at the output times (each run's readings in the outputs' order). Work: negligible.
    pub(crate) fn of(runs: &[(Trajectory, Outcome)], times: &[f64], hbar_over_mass: f64) -> Course {
        let temperature = (0..times.len())
            .map(|k| {
                let v: Vec<[f64; 3]> = runs.iter().filter_map(|(_, o)| o.readings.get(k).filter(|r| r.held).map(|r| r.kappa.map(|x| hbar_over_mass * x))).collect();
                if v.len() < 2 || hbar_over_mass <= 0.0 {
                    return None;
                }
                let n = v.len() as f64;
                Some([0, 1, 2].map(|a| {
                    let m = v.iter().map(|x| x[a]).sum::<f64>() / n;
                    v.iter().map(|x| (x[a] - m).powi(2)).sum::<f64>() / n / (hbar_over_mass * KT_PER_UK)
                }))
            })
            .collect();
        Course { times: times.to_vec(), temperature }
    }

    /// The temperature's slope on axis a at output k (µK/µs): the central difference of the neighbours read, one-sided
    /// at an end (V3's `Course::slope`, select.rs l.1453–1470); nought of fewer than two.
    pub(crate) fn slope(&self, k: usize, a: usize) -> f64 {
        let value = |i: usize| self.temperature.get(i).copied().flatten().map(|x| x[a]);
        let n = self.times.len();
        let lo = (0..k).rev().find(|&i| value(i).is_some()).or_else(|| value(k).map(|_| k));
        let hi = (k + 1..n).find(|&i| value(i).is_some()).or_else(|| value(k).map(|_| k));
        match (lo, hi) {
            (Some(i), Some(j)) if j > i => (value(j).unwrap_or(0.0) - value(i).unwrap_or(0.0)) / (self.times[j] - self.times[i]),
            _ => 0.0,
        }
    }
}

/// Every reading's model error A at one time (skeleton-added type: `Choice::at(t)` returns it; the spec calls it
/// "Accounts", the name `paths::run`'s output also has).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ModelErrors {
    pub t: f64,
    /// Per quantity its A (without e_path) and e_path (the part from G's paths) apart, for the recheck.
    pub entries: Vec<(Quantity, f64, f64)>,
}

/// The groups of the paths (the jackknife's units), ascending.
fn groups(accounts: &Accounts) -> Vec<usize> {
    let mut g: Vec<usize> = accounts.paths.as_ref().map(|p| p.set.paths.iter().map(|x| x.group).collect()).unwrap_or_default();
    g.sort_unstable();
    g.dedup();
    g
}

/// The walks of the paths kept.
fn walks<'a>(accounts: &'a Accounts, keep: &dyn Fn(usize) -> bool) -> Vec<Walk<'a>> {
    let Some(paths) = accounts.paths.as_ref() else { return Vec::new() };
    paths
        .set
        .paths
        .iter()
        .enumerate()
        .filter(|(i, _)| keep(*i))
        .map(|(_, p)| Walk { weight: p.weight, history: &p.history, lost_at: p.lost_at })
        .collect()
}

/// The whole conversion `once` and its delete-a-group jackknife: per output its value and SE (infinite with fewer
/// than two groups). Each group left out redoes `once` on the other paths (spec §2: the statistics always so).
fn with_jackknife<const K: usize>(
    accounts: &Accounts,
    times: &[f64],
    once: &dyn Fn(&dyn Fn(usize) -> bool) -> Vec<[f64; K]>,
) -> Vec<[(f64, f64); K]> {
    let all = once(&|_| true);
    let g = groups(accounts);
    let group_of = |i: usize| accounts.paths.as_ref().map(|p| p.set.paths[i].group).unwrap_or(0);
    let loo: Vec<Vec<[f64; K]>> =
        if g.len() >= 2 { g.iter().map(|&out| once(&|i| group_of(i) != out)).collect() } else { Vec::new() };
    (0..times.len())
        .map(|k| {
            std::array::from_fn(|j| {
                let se = if loo.is_empty() {
                    f64::INFINITY
                } else {
                    jackknife(&loo.iter().map(|v| v[k][j]).collect::<Vec<f64>>())
                };
                (all[k][j], se)
            })
        })
        .collect()
}

/// The readings' time lattice: the walks' reading spacing, else the outputs'.
fn lattice(accounts: &Accounts, times: &[f64]) -> f64 {
    let from_walks = accounts
        .paths
        .as_ref()
        .and_then(|p| p.set.paths.iter().find(|x| x.history.len() >= 2).map(|x| x.history[1].0 - x.history[0].0));
    from_walks.or_else(|| times.windows(2).next().map(|w| w[1] - w[0])).filter(|&s| s > 0.0).unwrap_or(1.0)
}

/// The loss's A per output time by the first-order dual (spec §2.2). Owner: "丢失的对偶式". Precondition:
/// `accounts` of the reference (model 0), the scouted model G (model 1) and the candidate; `times` the outputs.
/// Guarantee: per output (|δL| + the self-check's |ΔL|/L·|δL|, its jackknife SE), and the signed δL. Work: bins ×
/// time points × a constant (negligible, not counted).
pub fn loss(accounts: &Accounts, candidate: usize, times: &[f64]) -> (Vec<(f64, f64)>, Vec<f64>, Work) {
    let length = accounts.paths.as_ref().map(|p| p.run).unwrap_or(0.0).max(times.iter().copied().fold(0.0, f64::max));
    let step = lattice(accounts, times);
    let once = |keep: &dyn Fn(usize) -> bool| -> Vec<[f64; 2]> {
        let w = walks(accounts, keep);
        let s = pool::samples(accounts, candidate, keep);
        let b = pool::bins(&s);
        let Ok(back) = dual::backward(&b, accounts.escape, length, step) else { return vec![[0.0, 0.0]; times.len()] };
        let dl = dual::delta_loss(&b, &back, &w, times);
        // The self-check: the pooled model's L against the scout's curve on G mapped to the reference.
        let bg = pool::bins(&pool::samples(accounts, 1, keep));
        let dl_g = dual::delta_loss(&bg, &back, &w, times);
        let l_model = dual::model_loss(&back, &w, times);
        let l_walk = dual::walked_loss(&w, times);
        (0..times.len())
            .map(|k| {
                // |ΔL|/L·|δL| (spec 17 §2.2 l.47) while the gap is below the model's own loss; past it the model's
                // loss is unknown to its own size and δL is booked once more whole, never over a vanishing L.
                let gap = (l_model[k] - (l_walk[k] - dl_g[k])).abs();
                let check = if gap > 0.0 { gap / l_model[k].max(gap) * dl[k].abs() } else { 0.0 };
                [dl[k].abs() + check, dl[k]]
            })
            .collect()
    };
    let out = with_jackknife(accounts, times, &once);
    (out.iter().map(|v| v[0]).collect(), out.iter().map(|v| v[1].0).collect(), Work::default())
}

/// The total temperature's A per output time (spec §2.3). Owner: "温度的 D_loc、W，弛豫率 α".
/// Guarantee: per output (|δT| + the landings' heating errors converted alike (µK), its jackknife SE), and the signed
/// δT. Work: the regressions' (negligible, not counted).
pub(crate) fn temperature(accounts: &Accounts, candidate: usize, times: &[f64], course: &Course) -> (Vec<(f64, f64)>, Vec<f64>, Work) {
    // The relaxation at each output (V3's): the pilot model's own heating, its windows' weighted mean (model 1, the
    // reference alone where no other walked), against the course's temperature and slope there.
    let own = if accounts.models.len() > 1 { 1 } else { 0 };
    let (mut heating, mut weight) = ([0.0; 3], 0.0);
    if let Some(paths) = accounts.paths.as_ref() {
        for w in accounts.walks.iter().filter(|w| w.model == own) {
            let (w0, w1) = paths.windows[w.window];
            let wgt = paths.set.paths[w.path].weight * (w1 - w0);
            weight += wgt;
            for a in 0..3 {
                heating[a] += wgt * w.heating[a];
            }
        }
    }
    let heating = heating.map(|h| if weight > 0.0 { h / weight } else { 0.0 });
    let alpha: Vec<[f64; 3]> = (0..times.len())
        .map(|k| match course.temperature.get(k).copied().flatten() {
            Some(t) => relax::relaxation(heating, t, [0, 1, 2].map(|a| course.slope(k, a))),
            None => [0.0; 3],
        })
        .collect();
    let once = |keep: &dyn Fn(usize) -> bool| -> Vec<[f64; 2]> {
        let w = walks(accounts, keep);
        let s = pool::samples(accounts, candidate, keep);
        let b = pool::bins(&s);
        relax::temperature(&b, &w, times, &alpha).into_iter().map(|(dt, bound)| [dt.abs() + bound, dt]).collect()
    };
    let out = with_jackknife(accounts, times, &once);
    (out.iter().map(|v| v[0]).collect(), out.iter().map(|v| v[1].0).collect(), Work::default())
}

/// The push's and the mean velocity's A per axis and output time (spec §2.4): [push x, y, z, velocity x, y, z], each
/// (A, SE). Owner: "推力与速度的换算". Work: the regressions' (negligible, not counted).
pub fn motion(accounts: &Accounts, candidate: usize, times: &[f64]) -> (Vec<[(f64, f64); 6]>, Work) {
    let once = |keep: &dyn Fn(usize) -> bool| -> Vec<[f64; 6]> {
        let w = walks(accounts, keep);
        let s = pool::samples(accounts, candidate, keep);
        relax::motion(&s, &w, times, accounts.hbar_over_mass)
    };
    (with_jackknife(accounts, times, &once), Work::default())
}

/// The second-order terms of one reading's first-order A at time t (spec §2.5): x·|δ|, and e_path =
/// max(e_clock, e_stat). `series` the reading's signed first-order values per output time (t, value), ascending:
/// instantaneous R_c(t), or integral A_c(t) = ∫₀ᵗ ḡ_c. e_clock: instantaneous |R_c(t) − R_c(t/(1 + x̄_G))|; integral
/// x̄_G·|t·ḡ_c(t) − A_c(t)|, ḡ_c(t) the series' slope on the stretch holding t; the value at t/(1 + x̄_G) linear
/// between the outputs. e_stat = (|A_T,G|/T_ref)·|A_c(t)|. Owner: "二阶项 x·|δ|、e_path". Work: negligible, a few.
pub fn second_order(x: f64, delta: f64, series: &[(f64, f64)], t: f64, integral: bool, x_g: f64, relative_t_error: f64) -> (f64, f64) {
    let value = |s: f64| -> f64 {
        match series.iter().position(|p| p.0 >= s) {
            None => series.last().map_or(0.0, |p| p.1),
            Some(0) => series[0].1,
            Some(i) => {
                let (a, b) = (series[i - 1], series[i]);
                a.1 + (s - a.0) / (b.0 - a.0) * (b.1 - a.1)
            }
        }
    };
    let here = value(t);
    let e_clock = if integral {
        let n = series.len();
        let slope = if n < 2 {
            0.0
        } else {
            let i = series.iter().position(|p| p.0 >= t).unwrap_or(n - 1).clamp(1, n - 1);
            (series[i].1 - series[i - 1].1) / (series[i].0 - series[i - 1].0)
        };
        x_g * (t * slope - here).abs()
    } else {
        (here - value(t / (1.0 + x_g))).abs()
    };
    let e_stat = relative_t_error * here.abs();
    (x * delta.abs(), e_clock.max(e_stat))
}

#[cfg(test)]
mod tests;
