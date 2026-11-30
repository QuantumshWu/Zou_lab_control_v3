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
mod flux;
mod pool;
mod relax;
pub(crate) mod response;

use crate::paths::Accounts;
use dual::Walk;
use motion_core::units::KT_PER_UK;
use motion_core::Work;
use motion_stats::{jackknife, Quantity};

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
    once: &(dyn Fn(&(dyn Fn(usize) -> bool + Sync)) -> Vec<[f64; K]> + Sync),
) -> Vec<[(f64, f64); K]> {
    let g = groups(accounts);
    let group_of = |i: usize| accounts.paths.as_ref().map(|p| p.set.paths[i].group).unwrap_or(0);
    // research/merge: LIMIT-Y3 (ZLC_Y3PAR) made the same side-by-side jackknife; either switch takes this one path
    // LIMIT-K round 8 (ZLC_K8JACK): the whole set and every group left out are independent conversions -- made side
    // by side on the pool, each the same arithmetic as one by one (bitwise the same).
    let (all, loo): (Vec<[f64; K]>, Vec<Vec<[f64; K]>>) = if k8_jack() || std::env::var("ZLC_Y3PAR").is_ok() {
        use rayon::prelude::*;
        let mut outs: Vec<Vec<[f64; K]>> = (0..=if g.len() >= 2 { g.len() } else { 0 })
            .into_par_iter()
            .map(|j| if j == 0 { once(&|_| true) } else { let out = g[j - 1]; once(&|i| group_of(i) != out) })
            .collect();
        let all = outs.remove(0);
        (all, outs)
    } else {
        let all = once(&|_| true);
        (all, if g.len() >= 2 { g.iter().map(|&out| once(&|i| group_of(i) != out)).collect() } else { Vec::new() })
    };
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

/// LIMIT-K round 8: the jackknife's conversions side by side (ZLC_K8JACK), read once.
pub(crate) fn k8_jack() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_K8JACK").is_ok())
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
    let once = |keep: &(dyn Fn(usize) -> bool + Sync)| -> Vec<[f64; 2]> { loss_once(accounts, candidate, times, keep, 1) };
    if std::env::var("ZLC_Y4LDIAG").is_ok() {
        // LIMIT-Y4 research: what the loss's delete-a-group reads differ by -- the bins' top and the largest |δL|.
        let g = groups(accounts);
        let group_of = |i: usize| accounts.paths.as_ref().map(|p| p.set.paths[i].group).unwrap_or(0);
        for j in 0..=g.len() {
            let keep = |i: usize| j == 0 || group_of(i) != g[j - 1];
            let s = pool::samples(accounts, candidate, &keep);
            let b = pool::bins(&s);
            let v = loss_once(accounts, candidate, times, &keep, 1);
            let (k, x) = v.iter().enumerate().fold((0, 0.0f64), |m, (k, x)| if x[1].abs() > m.1.abs() { (k, x[1]) } else { m });
            let top: Vec<String> = b.iter().rev().take(3).map(|x| format!("{:.3}(mu {:.2e} D {:.2e} dmu {:.2e} dD {:.2e})", x.energy, x.mu, x.diffusion, x.d_mu, x.d_diffusion)).collect();
            eprintln!("Y4LDIAG model {candidate} {}: samples {} bins {} escape {:.3} top {:?}; largest dL {:.4e} at {:.1}; at the end {:.4e}", if j == 0 { "all".to_string() } else { format!("without group {}", g[j - 1]) }, s.len(), b.len(), accounts.escape, top, x, times[k], v.last().map_or(0.0, |x| x[1]));
        }
    }
    let out = with_jackknife(accounts, times, &once);
    if let Ok(prefix) = std::env::var("ZLC_Y6DUMP").map_err(|_| ()).and_then(|p| if candidate <= 2 { Ok(p) } else { Err(()) }) {
        y6_dump(&prefix, accounts, candidate, times, &out);
    }
    (out.iter().map(|v| v[0]).collect(), out.iter().map(|v| v[1].0).collect(), Work::default())
}

/// LIMIT-Y6 research (ZLC_Y6DUMP=prefix): the loss conversion's inputs and outputs, one file a call.
fn y6_dump(prefix: &str, accounts: &Accounts, candidate: usize, times: &[f64], out: &[[(f64, f64); 2]]) {
    use std::fmt::Write as _;
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let Some(paths) = accounts.paths.as_ref() else { return };
    let mut s = String::new();
    let _ = writeln!(s, "H	{}	{:.17e}	{:.17e}	{:.17e}	{:.17e}	{}", candidate, accounts.escape, lattice(accounts, times), paths.run, paths.spacing, paths.late.map_or(-1.0, |x| x));
    for (k, t) in times.iter().enumerate() {
        let _ = writeln!(s, "T	{}	{:.17e}	{:.17e}	{:.17e}	{:.17e}", k, t, out[k][0].0, out[k][0].1, out[k][1].0);
    }
    for (i, p) in paths.set.paths.iter().enumerate() {
        let _ = writeln!(s, "P	{}	{}	{}	{}	{}	{:.17e}	{:.17e}	{}", i, p.walk, p.group, p.lost as u8, p.late as u8, p.weight, p.lost_at.unwrap_or(-1.0), p.history.len());
        for h in &p.history {
            let _ = writeln!(s, "Y	{}	{:.17e}	{:.17e}	{:.6e}	{:.6e}	{:.6e}", i, h.0, h.1, h.2[0], h.2[1], h.2[2]);
        }
    }
    for (m, tag) in [(candidate, "S"), (1, "G")] {
        for stride in [1usize, 2, 4] {
            for x in pool::samples_strided(accounts, m, &|_| true, stride) {
                let _ = writeln!(s, "{}	{}	{}	{:.17e}	{:.17e}	{:.17e}	{:.17e}	{:.17e}	{:.17e}", tag, stride, x.path, x.weight, x.energy, x.mu, x.diffusion, x.d_mu, x.d_diffusion);
            }
        }
    }
    let _ = std::fs::write(format!("{prefix}_c{candidate}_{n}.tsv"), s);
}

/// LIMIT-Y3 research (ZLC_Y3LOSSN): the loss look's node error, as the rows' e_nodes (paths.rs `combine`, spec 16
/// §11) -- the read at h (every node), 2h (every second) and 4h (every fourth) on the same paths, by `order_check`:
/// asymptotic |Δ|/3, otherwise |Δ| whole; per output (error, asymptotic), over the booked read and the signed δL both.
pub(crate) fn loss_nodes(accounts: &Accounts, candidate: usize, times: &[f64]) -> Vec<(f64, bool)> {
    let at = |s: usize| loss_once(accounts, candidate, times, &|_| true, s);
    let (a, b, c) = (at(1), at(2), at(4));
    if std::env::var("ZLC_YT").is_ok() {
        let n = |st: usize| pool::samples_strided(accounts, candidate, &|_| true, st).len();
        eprintln!("Y3LOSSN model {candidate}: samples at h, 2h, 4h {} {} {}", n(1), n(2), n(4));
    }
    (0..times.len())
        .map(|k| {
            (0..2).fold((0.0f64, true), |(e, all), j| {
                let (x, asymptotic) = crate::study::node_error(a[k][j], b[k][j], c[k][j]);
                (e.max(x), all && asymptotic)
            })
        })
        .collect()
}

/// The loss read on the paths `keep`, the samples on every `stride`-th node (`loss`'s, stride 1).
fn loss_once(accounts: &Accounts, candidate: usize, times: &[f64], keep: &dyn Fn(usize) -> bool, stride: usize) -> Vec<[f64; 2]> {
    loss_once_f(accounts, candidate, times, keep, stride, 1.0)
}

/// LIMIT-Y4 research (ZLC_Y4=bins): the loss conversion's own resolution, done twice -- the bins at their count and at
/// half of it; per output the larger change of the booked read and of the signed dL, booked whole (no order known).
pub(crate) fn loss_bins(accounts: &Accounts, candidate: usize, times: &[f64]) -> Vec<f64> {
    let (a, b) = rayon::join(|| loss_once_f(accounts, candidate, times, &|_| true, 1, 1.0), || loss_once_f(accounts, candidate, times, &|_| true, 1, 0.5));
    // LIMIT-Y6 (ZLC_Y6=loss): the tail's continuation done twice too (the fit over the upper half and the upper
    // quarter of the walks' time), its change booked beside the resolution's.
    let tail: Vec<[f64; 2]> = if crate::study::y6("loss") { flux::loss_once(accounts, candidate, times, &|_| true, 1, 1.0, 0.25) } else { a.clone() };
    (0..times.len()).map(|k| (0..2).map(|j| (a[k][j] - b[k][j]).abs()).fold(0.0, f64::max) + (0..2).map(|j| (a[k][j] - tail[k][j]).abs()).fold(0.0, f64::max)).collect()
}

/// LIMIT-Y4 research (ZLC_Y4=motion): the push's and the mean velocity's node error, as the loss's (`loss_nodes`):
/// the reads on the variants' own node samples at h, 2h, 4h, by `node_error`; per output and component.
pub(crate) fn motion_nodes(accounts: &Accounts, candidate: usize, times: &[f64]) -> Vec<[(f64, bool); 6]> {
    let at = |stride: usize| {
        let w = walks(accounts, &|_| true);
        let s = pool::samples_strided(accounts, candidate, &|_| true, stride);
        relax::motion(&s, &w, times, accounts.hbar_over_mass)
    };
    let (a, b, c) = (at(1), at(2), at(4));
    (0..times.len()).map(|k| std::array::from_fn(|j| crate::study::node_error(a[k][j], b[k][j], c[k][j]))).collect()
}

/// LIMIT-Y4 research (ZLC_Y4=late): the rows' change from the start segment to the run's end, as the temperature's
/// leg of `end_change`: G's row differences on the start segment's nodes (past tau_mem) binned by energy (equal count),
/// read along each scout walk on [tau_mem, L] and on [T - L, T]; per row the walks' mean change, its se, and the share
/// of the late readings outside the sampled energies times the bins' largest |dR| (the end held). Returns per row
/// |mean| + q*se + outside.
pub(crate) fn end_change_rows(accounts: &Accounts, histories: &[Vec<(f64, f64, motion_core::Vec3)>], memory: f64, length: f64, run_length: f64, q: f64) -> Vec<f64> {
    let Some(paths) = accounts.paths.as_ref() else { return Vec::new() };
    let g: std::collections::HashMap<(usize, usize), &crate::paths::WalkWindow> = accounts.nodes.iter().filter(|x| x.model == 1).map(|x| ((x.path, x.window), x)).collect();
    let mut s: Vec<(f64, f64, Vec<f64>)> = Vec::new();
    for r in accounts.nodes.iter().filter(|w| w.model == 0) {
        let p = &paths.set.paths[r.path];
        if p.late || !p.nodes.get(r.window).is_some_and(|n| n.0 >= memory.min(length)) {
            continue;
        }
        let Some(c) = g.get(&(r.path, r.window)) else { continue };
        s.push((r.energy, p.weight, c.rows.iter().zip(&r.rows).map(|(a, b)| a - b).collect()));
    }
    if s.len() < 2 {
        return Vec::new();
    }
    let rows = s[0].2.len();
    s.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nb = ((s.len() as f64).sqrt().ceil() as usize).clamp(1, s.len());
    let total: f64 = s.iter().map(|x| x.1).sum();
    let mut bins: Vec<(f64, f64, Vec<f64>)> = vec![(0.0, 0.0, vec![0.0; rows]); nb];
    let mut acc = 0.0;
    for x in &s {
        let k = ((nb as f64 * (acc + 0.5 * x.1) / total) as usize).min(nb - 1);
        acc += x.1;
        bins[k].0 += x.1 * x.0;
        bins[k].1 += x.1;
        for (a, d) in bins[k].2.iter_mut().zip(&x.2) {
            *a += x.1 * d;
        }
    }
    let bins: Vec<(f64, Vec<f64>)> = bins.into_iter().filter(|b| b.1 > 0.0).map(|b| (b.0 / b.1, b.2.iter().map(|x| x / b.1).collect())).collect();
    let (lo, hi) = (bins.first().map_or(0.0, |b| b.0), bins.last().map_or(0.0, |b| b.0));
    let at = |e: f64, j: usize| -> f64 {
        match bins.iter().position(|b| b.0 >= e) {
            None => bins.last().map_or(0.0, |b| b.1[j]),
            Some(0) => bins[0].1[j],
            Some(i) => {
                let (a, b) = (&bins[i - 1], &bins[i]);
                a.1[j] + (e - a.0) / (b.0 - a.0) * (b.1[j] - a.1[j])
            }
        }
    };
    let largest: Vec<f64> = (0..rows).map(|j| bins.iter().map(|b| b.1[j].abs()).fold(0.0, f64::max)).collect();
    let mut d: Vec<Vec<f64>> = Vec::new();
    let (mut outside, mut count) = (0.0, 0.0);
    for h in histories {
        let mean = |a: f64, z: f64, j: usize| -> Option<f64> {
            let v: Vec<f64> = h.iter().filter(|x| x.0 >= a && x.0 <= z).map(|x| at(x.1, j)).collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        };
        let row: Option<Vec<f64>> = (0..rows).map(|j| Some(mean(run_length - length, run_length, j)? - mean(memory.min(length), length, j)?)).collect();
        if let Some(r) = row {
            d.push(r);
        }
        for x in h.iter().filter(|x| x.0 >= run_length - length) {
            count += 1.0;
            if x.1 < lo || x.1 > hi {
                outside += 1.0;
            }
        }
    }
    let n = d.len() as f64;
    if n < 2.0 {
        return vec![f64::INFINITY; rows];
    }
    let share = if count > 0.0 { outside / count } else { 0.0 };
    (0..rows)
        .map(|j| {
            let m = d.iter().map(|r| r[j]).sum::<f64>() / n;
            let se = (d.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt();
            m.abs() + q * se + share * largest[j]
        })
        .collect()
}

fn loss_once_f(accounts: &Accounts, candidate: usize, times: &[f64], keep: &dyn Fn(usize) -> bool, stride: usize, factor: f64) -> Vec<[f64; 2]> {
    // LIMIT-Y6 research (ZLC_Y6=loss): the walks' occupation and the exact difference (`flux`), the tail fit over the
    // upper half of the walks' time.
    if crate::study::y6("loss") {
        return flux::loss_once(accounts, candidate, times, keep, stride, factor, 0.5);
    }
    let length = accounts.paths.as_ref().map(|p| p.run).unwrap_or(0.0).max(times.iter().copied().fold(0.0, f64::max));
    let step = lattice(accounts, times);
    {
        let w = walks(accounts, keep);
        let s = pool::samples_strided(accounts, candidate, keep, stride);
        let b = pool::bins_f(&s, factor);
        let Ok(back) = dual::backward(&b, accounts.escape, length, step) else { return vec![[0.0, 0.0]; times.len()] };
        let dl = dual::delta_loss(&b, &back, &w, times);
        // The self-check: the pooled model's L against the scout's curve on G mapped to the reference.
        let bg = pool::bins_f(&pool::samples_strided(accounts, 1, keep, stride), factor);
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
    }
}

/// The total temperature's A per output time (spec §2.3). Owner: "温度的 D_loc、W，弛豫率 α".
/// Guarantee: per output (|δT| + the landings' heating errors converted alike (µK), its jackknife SE), and the signed
/// δT. Work: the regressions' (negligible, not counted).
pub fn temperature(accounts: &Accounts, candidate: usize, times: &[f64]) -> (Vec<(f64, f64)>, Vec<f64>, Work) {
    let alpha = relaxation_of(accounts);
    // LIMIT-G round 6 (ZLC_TSAMP=prefix): the candidate's samples against the reference, every node, for the offline readings.
    if let (Ok(prefix), Some(paths)) = (std::env::var("ZLC_TSAMP"), accounts.paths.as_ref()) {
        use std::io::Write;
        if let Ok(mut f) = std::fs::File::create(match *crate::study::TAG.lock().unwrap() { 0 => format!("{prefix}_m{candidate}.tsv"), n => format!("{prefix}_m{candidate}_s{n}.tsv") }) {
            let _ = writeln!(f, "# alpha {} {} {} memory {} late {:?} spacing {}", alpha[0], alpha[1], alpha[2], paths.memory, paths.late, paths.spacing);
            let _ = writeln!(f, "path	walk	group	late	pweight	t	E	weight	dP0	dP1	dP2	P0	P1	P2	b0	b1	b2	H0	H1	H2	dH0	dH1	dH2");
            let at: std::collections::HashMap<(usize, usize), &crate::paths::WalkWindow> = accounts.nodes.iter().filter(|x| x.model == candidate).map(|x| ((x.path, x.window), x)).collect();
            for r in accounts.nodes.iter().filter(|w| w.model == 0) {
                let Some(c) = at.get(&(r.path, r.window)) else { continue };
                let p = &paths.set.paths[r.path];
                let t = p.nodes.get(r.window).map_or(f64::NAN, |n| n.0);
                let s = pool::sample(r, c, p.weight * paths.spacing, accounts.hbar_over_mass);
                let _ = writeln!(f, "{}	{}	{}	{}	{}	{}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}	{:e}", r.path, p.walk, p.group, p.late as u8, p.weight, t, s.energy, s.weight, s.d_power[0], s.d_power[1], s.d_power[2], s.power[0], s.power[1], s.power[2], s.bound[0], s.bound[1], s.bound[2], r.heating[0], r.heating[1], r.heating[2], c.heating[0] - r.heating[0], c.heating[1] - r.heating[1], c.heating[2] - r.heating[2]);
            }
        }
    }
    // LIMIT-Z research (ZLC_RPDUMP=prefix): every node's place, velocity, energy and raw quantities, reference and
    // candidate -- the photon rate, F̄, H_a, W_a and the shown rows.
    if let (Ok(prefix), Some(paths)) = (std::env::var("ZLC_RPDUMP"), accounts.paths.as_ref()) {
        use std::io::Write;
        let name = match *crate::study::TAG.lock().unwrap() { 0 => format!("{prefix}_m{candidate}.tsv"), n => format!("{prefix}_m{candidate}_s{n}.tsv") };
        if let Ok(f) = std::fs::File::create(name) {
            let mut f = std::io::BufWriter::new(f);
            let _ = writeln!(f, "# memory {} spacing {} length {} late {:?} paths {}", paths.memory, paths.spacing, paths.length, paths.late, paths.set.paths.len());
            let mut head = String::from("path	walk	group	late	pweight	t	rx	ry	rz	vx	vy	vz	E	rate	drate	F0	F1	F2	dF0	dF1	dF2	H0	H1	H2	dH0	dH1	dH2	W0	W1	W2	dW0	dW1	dW2");
            let nrows = accounts.nodes.iter().find(|x| x.model == 0).map_or(0, |x| x.rows.len());
            for k in 0..nrows {
                head += &format!("	R{k}");
            }
            for k in 0..nrows {
                head += &format!("	dR{k}");
            }
            head += "	JL0	JL1	JL2	JF0	JF1	JF2	cJL0	cJL1	cJL2	cJF0	cJF1	cJF2	JLc0	JLc1	JLc2	cJLc0	cJLc1	cJLc2";
            let _ = writeln!(f, "{head}");
            let at: std::collections::HashMap<(usize, usize), &crate::paths::WalkWindow> = accounts.nodes.iter().filter(|x| x.model == candidate).map(|x| ((x.path, x.window), x)).collect();
            for r in accounts.nodes.iter().filter(|w| w.model == 0) {
                let Some(c) = at.get(&(r.path, r.window)) else { continue };
                let p = &paths.set.paths[r.path];
                let Some(nd) = p.nodes.get(r.window) else { continue };
                let mut line = format!("{}	{}	{}	{}	{:e}	{:.5}	{:.5e}	{:.5e}	{:.5e}	{:.5e}	{:.5e}	{:.5e}	{:.6e}	{:.6e}	{:.4e}", r.path, p.walk, p.group, p.late as u8, p.weight, nd.0, nd.1[0], nd.1[1], nd.1[2], r.velocity[0], r.velocity[1], r.velocity[2], r.energy, r.rate, c.rate - r.rate);
                for a in 0..3 { line += &format!("	{:.5e}", r.force[a]); }
                for a in 0..3 { line += &format!("	{:.4e}", c.force[a] - r.force[a]); }
                for a in 0..3 { line += &format!("	{:.5e}", r.heating[a]); }
                for a in 0..3 { line += &format!("	{:.4e}", c.heating[a] - r.heating[a]); }
                for a in 0..3 { line += &format!("	{:.5e}", r.power[a]); }
                for a in 0..3 { line += &format!("	{:.4e}", c.power[a] - r.power[a]); }
                for k in 0..nrows { line += &format!("	{:.4e}", r.rows.get(k).copied().unwrap_or(f64::NAN)); }
                for k in 0..nrows { line += &format!("	{:.3e}", c.rows.get(k).copied().unwrap_or(f64::NAN) - r.rows.get(k).copied().unwrap_or(f64::NAN)); }
                for v in [r.jlin, r.jf, c.jlin, c.jf, r.jlc, c.jlc] { for a in 0..3 { line += &format!("	{:.5e}", v[a]); } }
                let _ = writeln!(f, "{line}");
            }
        }
    }
    // LIMIT-G round 11 (ZLC_TRESP): the response read on the scout ensemble (`response`), no α.
    if let Some(k) = response::active().then(|| response::kernel(times)).flatten() {
        return temperature_by_response(accounts, candidate, times, &k);
    }
    let once = |keep: &(dyn Fn(usize) -> bool + Sync)| -> Vec<[f64; 2]> {
        let w = walks(accounts, keep);
        let s = pool::samples(accounts, candidate, keep);
        let b = pool::bins(&s);
        relax::temperature(&b, &w, times, alpha, None).into_iter().map(|(dt, bound)| [dt.abs() + bound, dt]).collect()
    };
    let mut out = with_jackknife(accounts, times, &once);
    // LIMIT-G round 7 (ZLC_UNIFIED): the read's unsampled energies booked as the run's-end rule books them -- on all
    // the walks, beside the read, no jackknife (a range's end is no smooth statistic: its delete-one spread is no
    // standard error).
    if crate::select::unified() && std::env::var("ZLC_NOEXTRAP").is_err() {
        let w = walks(accounts, &|_| true);
        let s = pool::samples(accounts, candidate, &|_| true);
        let b = pool::bins(&s);
        let range = s.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, x| (m.0.min(x.energy), m.1.max(x.energy)));
        let with = relax::temperature(&b, &w, times, alpha, Some(range));
        let without = relax::temperature(&b, &w, times, alpha, None);
        for (o, (a, z)) in out.iter_mut().zip(with.iter().zip(&without)) {
            o[0].0 += a.1 - z.1;
        }
    }
    (out.iter().map(|v| v[0]).collect(), out.iter().map(|v| v[1].0).collect(), Work::default())
}

/// LIMIT-G round 11 (ZLC_TRESP): the total temperature's A by the scout ensemble's response kernel. δP̄_b(s) the scout
/// walks' mean of the bins' δP_b at their energy; δT(t) = Σ_b ∫ c_b(s, t)·δP̄_b(s) ds; the landings' bounds and the
/// unsampled energies' term converted alike (absolute); the SE the paths' jackknife (bins, kernel held) and the
/// kernel's (the scout's groups, bins held) together.
fn temperature_by_response(accounts: &Accounts, candidate: usize, times: &[f64], k: &response::Kernel) -> (Vec<(f64, f64)>, Vec<f64>, Work) {
    let read = |b: &[pool::Bin], set: usize| -> Vec<(f64, f64)> {
        let dp = k.along(&|e| [0, 1, 2].map(|a| pool::at(b, e, &|x| x.d_power[a])));
        let bd = k.along(&|e| [0, 1, 2].map(|a| pool::at(b, e, &|x| x.bound[a])));
        (0..times.len()).map(|j| (k.total(set, &dp, j, 0.0), k.total(set, &bd, j, 0.0).abs())).collect()
    };
    let once = |keep: &(dyn Fn(usize) -> bool + Sync)| -> Vec<[f64; 2]> {
        let b = pool::bins(&pool::samples(accounts, candidate, keep));
        read(&b, 0).into_iter().map(|(dt, bound)| [dt.abs() + bound, dt]).collect()
    };
    let mut out = with_jackknife(accounts, times, &once);
    let s_all = pool::samples(accounts, candidate, &|_| true);
    let b_all = pool::bins(&s_all);
    let nsets = k.sets.len();
    let mut parts: Vec<[f64; 6]> = out.iter().map(|o| [o[1].0, o[0].0 - o[1].0.abs(), 0.0, o[0].1, 0.0, 0.0]).collect();
    if nsets > 2 {
        let loo: Vec<Vec<(f64, f64)>> = (1..nsets).map(|set| read(&b_all, set)).collect();
        for (j, o) in out.iter_mut().enumerate() {
            let se_k = jackknife(&loo.iter().map(|v| v[j].0.abs() + v[j].1).collect::<Vec<f64>>());
            parts[j][4] = se_k;
            o[0].1 = if o[0].1.is_finite() { o[0].1.hypot(se_k) } else { o[0].1 };
            o[1].1 = if o[1].1.is_finite() { o[1].1.hypot(se_k) } else { o[1].1 };
        }
    }
    if crate::select::unified() && std::env::var("ZLC_NOEXTRAP").is_err() && !b_all.is_empty() {
        let (lo, hi) = s_all.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, x| (m.0.min(x.energy), m.1.max(x.energy)));
        let big: [f64; 3] = [0, 1, 2].map(|a| b_all.iter().map(|b| b.d_power[a].abs()).fold(0.0, f64::max));
        let outside = k.along(&|e| if e < lo || e > hi { big } else { [0.0; 3] });
        for (j, o) in out.iter_mut().enumerate() {
            let x = k.total(0, &outside, j, 0.0).abs();
            parts[j][2] = x;
            o[0].0 += x;
        }
    }
    if let (true, Ok(prefix)) = (crate::study::diag(), std::env::var("ZLC_TSAMP")) {
        let mut text = String::from("t	dT	bound	outside	se_paths	se_kernel
");
        for (j, p) in parts.iter().enumerate() {
            text += &format!("{:.3}	{:.4e}	{:.4e}	{:.4e}	{:.4e}	{:.4e}
", times[j], p[0], p[1], p[2], p[3], p[4]);
        }
        let _ = std::fs::write(format!("{prefix}_tr_m{candidate}.tsv"), text);
    }
    if crate::study::diag() {
        let dp = k.along(&|e| [0, 1, 2].map(|a| pool::at(&b_all, e, &|x| x.d_power[a])));
        let n = times.len();
        for &j in &[n / 8, n / 4, n / 2, 3 * n / 4, n.saturating_sub(1)] {
            if j < n {
                let ax = k.per_axis(&dp, j);
                let m: Vec<f64> = (0..3).map(|a| dp.iter().zip(&k.s).filter(|(_, s)| s.0 <= times[j]).map(|(d, _)| d[a]).sum::<f64>() / dp.len().max(1) as f64).collect();
                eprintln!("DIAGTR m{candidate} t {:.1} dT per axis {:.3?} total {:.3} ± {:.3} (A {:.3}) mean dP {:?}", times[j], ax, out[j][1].0, out[j][1].1, out[j][0].0, m);
            }
        }
    }
    (out.iter().map(|v| v[0]).collect(), out.iter().map(|v| v[1].0).collect(), Work::default())
}

/// LIMIT-G round 6 research (ZLC_AUTOLATE=read): what leaving the run's end unwalked would put into G's temperature
/// read. G's δP_a(E) from its start-segment samples (the bins the read uses), along every scout walk's energies; per
/// walk its mean over the run's end [(L+T)/2, T] less its mean over the start segment's read part [τ_mem, L]; the
/// walks' mean and se; relaxed to T as the read relaxes it (each axis × min(1/α_a, T − L), the axes' mean). Beside it
/// the share of the end's readings outside the samples' energies times the bins' largest |δP| alike (held there, not
/// known). Returns (ΔT, se, outside bound) in µK.
pub(crate) fn end_change(accounts: &Accounts, histories: &[Vec<(f64, f64, motion_core::Vec3)>], memory: f64, length: f64, run_length: f64) -> (f64, f64, f64) {
    let s = pool::samples(accounts, 1, &|_| true);
    let b = pool::bins(&s);
    if b.is_empty() {
        return (f64::INFINITY, 0.0, 0.0);
    }
    let alpha = relaxation_of(accounts);
    // LIMIT-G round 11 (ZLC_TRESP): the same conversion as the read -- the response at T of the total temperature to a
    // unit power on axis b held over [L, T], ×3 (the sum below divides by 3).
    let gain: Option<[f64; 3]> = response::active().then(|| response::kernel(&[run_length])).flatten().map(|k| {
        [0, 1, 2].map(|b| {
            let unit: Vec<[f64; 3]> = k.s.iter().map(|_| { let mut u = [0.0; 3]; u[b] = 1.0; u }).collect();
            3.0 * k.total(0, &unit, 0, length)
        })
    });
    let span = |a: usize| if let Some(g) = gain { g[a] } else if alpha[a] > 0.0 { (1.0 / alpha[a]).min(run_length - length) } else { run_length - length };
    let (lo, hi) = s.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, x| (m.0.min(x.energy), m.1.max(x.energy)));
    let big = (0..3).map(|a| b.iter().map(|x| x.d_power[a].abs()).fold(0.0, f64::max) * span(a)).sum::<f64>() / 3.0;
    let mid = 0.5 * (length + run_length);
    let mut d = Vec::new();
    let (mut outside, mut count) = (0.0, 0.0);
    for h in histories {
        let mean = |a: f64, z: f64| -> Option<f64> {
            let v: Vec<f64> = h.iter().filter(|x| x.0 >= a && x.0 <= z).map(|x| (0..3).map(|k| pool::at(&b, x.1, &|y| y.d_power[k]) * span(k)).sum::<f64>() / 3.0).collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        };
        if let (Some(x0), Some(x1)) = (mean(memory.min(length), length), mean(mid, run_length)) {
            d.push(x1 - x0);
        }
        for x in h.iter().filter(|x| x.0 >= mid) {
            count += 1.0;
            if x.1 < lo || x.1 > hi {
                outside += 1.0;
            }
        }
    }
    let n = d.len() as f64;
    if n < 2.0 {
        return (f64::INFINITY, 0.0, 0.0);
    }
    let m = d.iter().sum::<f64>() / n;
    let se = (d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt();
    (m, se, if count > 0.0 { outside / count * big } else { 0.0 })
}

/// The temperature's relaxation rate per lab axis over the run (`relax::relaxation`): H_a the reference's heating, its
/// windows' weighted mean (the prototype's "the reference's heating less the pilot's own Ė_a, none below nought",
/// impl-s select.rs l.130); T_a and Ṫ_a the mean and the least-squares slope over the run of the selection's own walks'
/// kinetic temperature at their readings (`relax::trend`; the held walks' weighted velocity variance, k_BT = m·Var v).
/// One number an axis, where V3 reads one at each output (select.rs l.1564–1570) on its pilot's course (88 pairs): the
/// selection runs before the pilot (PLAN §3.8) on the scout's few walks, whose slope at one output is noise larger
/// than the heating (PGC3D: ±0.1–0.25 against 0.04–0.065 µK/µs), and held at nought there it is biased (half the
/// outputs cut). Coarse where T changes much along the paths; the recheck on the pilot's trajectories reads the same
/// rule on its own walks (`recheck`). Work: negligible.
pub(crate) fn relaxation_of(accounts: &Accounts) -> [f64; 3] {
    let Some(paths) = accounts.paths.as_ref() else { return [0.0; 3] };
    if matches!(std::env::var("ZLC_ALPHA").as_deref(), Ok("slope") | Ok("friction")) || (crate::study::diag() && std::env::var("ZLC_ALPHA_BOTH").is_ok()) {
        // LIMIT-G round 9: α_a = −∂P_a/∂T_a, the reference's own power P_a = H_a + W_a against the samples' own
        // kinetic temperature on the axis (a weighted least-squares slope) -- the model's relaxation, not the scout
        // walks' temperature trend (the scout runs at its first, coarse rung).
        let s = pool::samples(accounts, 1, &|_| true);
        let alpha = [0, 1, 2].map(|a| {
            let w: f64 = s.iter().map(|x| x.weight).sum();
            let (tm, pm) = (s.iter().map(|x| x.weight * x.kin[a]).sum::<f64>() / w, s.iter().map(|x| x.weight * x.power[a]).sum::<f64>() / w);
            let var: f64 = s.iter().map(|x| x.weight * (x.kin[a] - tm).powi(2)).sum();
            let cov: f64 = s.iter().map(|x| x.weight * (x.kin[a] - tm) * (x.power[a] - pm)).sum();
            if var > 0.0 { (-cov / var).max(0.0) } else { 0.0 }
        });
        // ZLC_ALPHA_TOTAL: the axes read together -- one α of the summed power against the summed kinetic temperature
        // (axes that exchange energy within the run relax as one).
        let alpha = if std::env::var("ZLC_ALPHA_TOTAL").is_ok() {
            let w: f64 = s.iter().map(|x| x.weight).sum();
            let tk = |x: &pool::Sample| x.kin.iter().sum::<f64>();
            let pk = |x: &pool::Sample| x.power.iter().sum::<f64>();
            let (tm, pm) = (s.iter().map(|x| x.weight * tk(x)).sum::<f64>() / w, s.iter().map(|x| x.weight * pk(x)).sum::<f64>() / w);
            let var: f64 = s.iter().map(|x| x.weight * (tk(x) - tm).powi(2)).sum();
            let cov: f64 = s.iter().map(|x| x.weight * (tk(x) - tm) * (pk(x) - pm)).sum();
            let one = if var > 0.0 { (-cov / var).max(0.0) } else { 0.0 };
            [one; 3]
        } else {
            alpha
        };
        if crate::study::diag() {
            eprintln!("DIAGALPHA slope -> alpha {alpha:?}");
        }
        // ZLC_ALPHA=friction: the friction alone -- the reference's mean force against the sample's velocity on the
        // axis (dv/dt = (ħ/m)·F̄, γ_a = −(ħ/m)·∂F̄_a/∂v_a by the weighted least-squares slope; the conservative force,
        // odd in place and even in velocity, falls out of the covariance), α_a = 2γ_a (the kinetic energy's rate).
        let fr = [0, 1, 2].map(|a| {
            let w: f64 = s.iter().map(|x| x.weight).sum();
            let (vm, fm) = (s.iter().map(|x| x.weight * x.vel[a]).sum::<f64>() / w, s.iter().map(|x| x.weight * x.force[a]).sum::<f64>() / w);
            let var: f64 = s.iter().map(|x| x.weight * (x.vel[a] - vm).powi(2)).sum();
            let cov: f64 = s.iter().map(|x| x.weight * (x.vel[a] - vm) * (x.force[a] - fm)).sum();
            if var > 0.0 { (-2.0 * accounts.hbar_over_mass * cov / var).max(0.0) } else { 0.0 }
        });
        if crate::study::diag() {
            eprintln!("DIAGALPHA friction -> alpha {fr:?}");
        }
        if std::env::var("ZLC_ALPHA").as_deref() == Ok("friction") {
            return fr;
        }
        if std::env::var("ZLC_ALPHA").as_deref() == Ok("slope") {
            return alpha;
        }
    }
    {
    }
    let (mut heating, mut weight) = ([0.0; 3], 0.0);
    for w in accounts.walks.iter().filter(|w| w.model == 0) {
        let (w0, w1) = paths.windows[w.window];
        let wgt = paths.set.paths[w.path].weight * (w1 - w0);
        weight += wgt;
        for a in 0..3 {
            heating[a] += wgt * w.heating[a];
        }
    }
    let heating = heating.map(|h| if weight > 0.0 { h / weight } else { 0.0 });
    let hm = accounts.hbar_over_mass;
    let readings: Vec<f64> = paths.set.paths.iter().map(|p| &p.history).max_by_key(|h| h.len()).map(|h| h.iter().map(|x| x.0).collect()).unwrap_or_default();
    let mut temperature = [0.0; 3];
    let mut warming = [0.0; 3];
    for a in 0..3 {
        let points: Vec<(f64, f64)> = readings
            .iter()
            .filter_map(|&t| {
                let (mut w, mut m1, mut m2) = (0.0, 0.0, 0.0);
                for p in &paths.set.paths {
                    if p.lost_at.is_some_and(|l| l <= t) {
                        continue;
                    }
                    if let Some(&(_, _, v)) = p.history[..p.history.partition_point(|x| x.0 <= t)].last() {
                        w += p.weight;
                        m1 += p.weight * v[a];
                        m2 += p.weight * v[a] * v[a];
                    }
                }
                (w > 0.0 && hm > 0.0).then(|| (t, (m2 / w - (m1 / w).powi(2)).max(0.0) / (hm * KT_PER_UK)))
            })
            .collect();
        (temperature[a], warming[a]) = relax::trend(&points);
    }
    if crate::study::diag() {
        eprintln!("DIAGALPHA heating {heating:?} T {temperature:?} Tdot {warming:?} -> alpha {:?}", relax::relaxation(heating, temperature, warming));
    }
    relax::relaxation(heating, temperature, warming)
}

/// The push's and the mean velocity's A per axis and output time (spec §2.4): [push x, y, z, velocity x, y, z], each
/// (A, SE). Owner: "推力与速度的换算". Work: the regressions' (negligible, not counted).
pub fn motion(accounts: &Accounts, candidate: usize, times: &[f64]) -> (Vec<[(f64, f64); 6]>, Work) {
    let once = |keep: &(dyn Fn(usize) -> bool + Sync)| -> Vec<[f64; 6]> {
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
            // LIMIT-G round 11: the slope over a stretch of at least the series' median spacing -- outputs that
            // nearly coincide (PGC3D: 0.001 µs apart) carry no derivative finer than the readings' own lattice.
            let mut gaps: Vec<f64> = series.windows(2).map(|w| w[1].0 - w[0].0).filter(|g| *g > 0.0).collect();
            gaps.sort_by(f64::total_cmp);
            // The clock's shift is t − t/(1 + x̄_G): the finite difference over that span is what e_clock estimates
            // (the derivative is its small-x limit), and it does not amplify a read's scatter between outputs.
            let least = gaps.get(gaps.len() / 2).copied().unwrap_or(0.0).max(t - t / (1.0 + x_g.abs()));
            let j = (0..i).rev().find(|&j| series[i].0 - series[j].0 >= least).unwrap_or(i - 1);
            if series[i].0 > series[j].0 { (series[i].1 - series[j].1) / (series[i].0 - series[j].0) } else { 0.0 }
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
