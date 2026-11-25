//! The result (spec `18_solve.md` §7; owner of "`Solution`、运行记录", `20_ownership.md` §1).
//!
//! - `Solution`'s fields as the contract (`..\contract.md` §2.2). Row 0 is the request's initial diagonal exactly; the
//!   rows are the held atom's p = P/(1 − L); where every atom is lost from some output on, the rows, T and the
//!   distributions keep the last held values and `classical` reads false (contract §2.2). The loss is the estimate,
//!   carried non-decreasing (the true L never decreases, so the running maximum is no further from it).
//! - **The result's notes** (`notes`): the model's range of validity (`01_principles.md` §1 item 4) and the run
//!   record's items for the user (`20_ownership.md` §3). The range of validity, PLAN §4.2's table, belongs to the
//!   notes' documentation and is not read, computed or reported at run time: the notes say it in one sentence.
//! - **The run record** (`20_ownership.md` §3), one per run: the dipole fit's residual; the drop tier's prefix, Y, D;
//!   the split; the scout's top-ups; the recheck; the tables' shares, (J_r*, J_f*) and refusals; the photon classes'
//!   wave-number spread; the slow set and the clusters; the selection's candidates with their accounts, work and
//!   outcome, and every stage's time. Journal events (written when they happen, `events`): the model choice changed
//!   (the recheck); the failed trajectories' count and start times. ("A node fell back to the whole sector" is the
//!   node's own event and reaches the run as the model's.) The adapter maps the record and the events to the
//!   protocol's homes (`src/motion_adapter.rs`, registered in `record_fields.json` there).
//! - **The distributions** (contract §2.2): at most `DISTRIBUTION_TIMES` outputs, t = 0 and the last among them, evenly
//!   spread; per lab axis one grid symmetric about 0 holding every held atom of those outputs, its bins' centres,
//!   ⌊√n⌋ bins made odd and three at least (n the fullest listed output's held atoms) -- for the display alone, no
//!   estimate reads them. A listed output with no held atom carries the one before.

use crate::looks::{relative_target, Scales, UNMEASURED};
use crate::observe::{photon_k2, reading_at, Schedule};
use crate::setup::Setup;
use motion_core::units::{CLASSICAL, KT_PER_UK, MOST_TRAJECTORIES, POPULATION_TARGET, TEMPERATURE_TARGET};
use motion_core::Vec3;
use motion_stats::{Distributions, Ledger, Outputs, Quantity, Total};
use motion_step::{Outcome, Trajectory};
use std::f64::consts::TAU;

/// The outputs the distributions are given at, at most (contract §3.4: 21, t = 0 and the last among them).
pub(crate) const DISTRIBUTION_TIMES: usize = 21;

/// A solve's result at every output time, per lab axis x, y, z (contract §2.2). Everything but the loss describes the
/// atom still held.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The held atom's populations p = P/(1 − L) per output (32 per row), before the simplex projection.
    pub populations: Vec<Vec<f64>>,
    /// Per output the total estimated error of what is shown.
    pub estimated_errors: Vec<f64>,
    /// T per lab axis (µK) and its error, none with fewer than two held atoms; the total T and its error.
    pub temperature_uk: Vec<[f64; 3]>,
    pub temperature_errors_uk: Vec<[Option<f64>; 3]>,
    pub temperature_total_uk: Vec<f64>,
    pub temperature_total_errors_uk: Vec<Option<f64>>,
    /// The mean velocity (m/s), its error and target, per lab axis.
    pub mean_velocity_mps: Vec<[f64; 3]>,
    pub mean_velocity_errors_mps: Vec<[Option<f64>; 3]>,
    pub mean_velocity_targets_mps: Vec<[Option<f64>; 3]>,
    /// The push (µm/µs²), its error and target, none at t = 0.
    pub push: Vec<[Option<f64>; 3]>,
    pub push_errors: Vec<[Option<f64>; 3]>,
    pub push_targets: Vec<[Option<f64>; 3]>,
    /// n̄ per lab axis.
    pub mean_occupation: Vec<[f64; 3]>,
    /// The reported trap's ω/2π (kHz) per lab axis.
    pub trap_frequency_khz: [f64; 3],
    /// The loss probability per output, never decreasing.
    pub loss_probability: Vec<f64>,
    /// Velocities (m/s) and positions (µm) per lab axis on the contract's bins.
    pub velocity: [Distributions; 3],
    pub position: [Distributions; 3],
    /// Per output and axis k_BT ≥ `CLASSICAL`·ħω; reported only.
    pub classical: Vec<[bool; 3]>,
    pub trajectories: u64,
    /// τ (µs).
    pub time_step_us: f64,
    pub method: String,
    /// The worst output's reason (Chinese) where it is beyond the target.
    pub reason: Option<String>,
    /// The outputs the evidence puts beyond the target (`Ledger::beyond`).
    pub beyond: Vec<usize>,
    pub approximations: Ledger,
    /// The ledger's totals in the contract's meaning (`Totals`).
    pub totals: Totals,
    /// The result's notes (Chinese, for the user): the range of validity and the run record's items (spec intro).
    pub notes: Vec<String>,
    /// The run record (the adapter's to persist, `20_ownership.md` §3).
    pub record: RunRecord,
}

/// The run record (`20_ownership.md` §3), one per run (skeleton-added: its items' types are the owners').
#[derive(Clone, Debug, Default)]
pub struct RunRecord {
    /// The dipole fit's residual (reader: the result's notes).
    pub dipole_residual: f64,
    /// The drop tier: prefix, Y and D (readers: the ledger, the result's notes).
    pub dropped: Option<(Vec<usize>, f64, f64)>,
    /// The split (reader: the result's notes).
    pub split: Option<motion_model::SplitRecord>,
    /// The scout's top-ups (reader: the result's notes).
    pub top_ups: usize,
    /// Whether the recheck ran, and the A before and after (reader: the result's notes).
    pub recheck: Option<(Vec<motion_select::ModelErrors>, Vec<motion_select::ModelErrors>)>,
    /// The tables (reader: the result's notes).
    pub tables: Option<motion_model::TableRecord>,
    /// The photon classes' wave-number spreads (rad/µm) (reader: the result's notes).
    pub class_spreads: Vec<f64>,
    /// The slow set P (model states) and the clusters (reader: the result's notes).
    pub slow_set: Vec<usize>,
    pub clusters: Vec<Vec<usize>>,
    /// The selection's candidates: their explicit clusters, verdict and work; a candidate whose model could not be
    /// built carries why in its verdict (reader: the result's notes).
    pub candidates: Vec<(Vec<usize>, String, f64)>,
    /// Every stage's time (ms) (reader: the result's notes).
    pub stage_times_ms: Vec<(String, f64)>,
    /// Every stage's counted work (`10_core.md` §5; the model builds' own not included) (reader: the result's notes).
    pub stage_work: Vec<(String, f64)>,
    /// The journal events, written when they happened (readers: the result's notes, the progress display).
    pub events: Vec<String>,
}

/// The ledger's totals in the contract's meaning (contract §2.2 `approximations.totals`, the old engine's units, which
/// the app reads): per kind the look whose a-priori part √(A² + c²) takes the most of its target, with that target --
/// the population absolute; the total T relative to T at that output (√(A² + c²)/T against δT/T); the mean velocity
/// in m/s and the push in µm/µs² (the adapter writes m/s²), absolute. None looked at: zero error, the population at
/// `POPULATION_TARGET`, T at `TEMPERATURE_TARGET`, the velocity and the push at zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Totals {
    pub population: Total,
    pub temperature: Total,
    pub velocity: Total,
    pub push: Total,
}

/// The totals of the looks (`Totals`); `temperature_uk` the total T per output, by which T's is made relative.
pub(crate) fn totals(looks: &[motion_stats::Look], temperature_uk: &[f64]) -> Totals {
    let worst = |of: &dyn Fn(Quantity) -> bool| {
        looks
            .iter()
            .filter(|l| of(l.quantity))
            .map(|l| (l.output, l.account.model.hypot(l.account.step), l.account.target))
            .max_by(|a, b| (a.1 / a.2).total_cmp(&(b.1 / b.2)))
    };
    let absolute = |w: Option<(usize, f64, f64)>, none: f64| w.map_or(Total { error: 0.0, target: none }, |(_, e, t)| Total { error: e, target: t });
    let temperature = match worst(&|q| q == Quantity::Temperature) {
        Some((k, e, t)) if temperature_uk.get(k).is_some_and(|&x| x > 0.0) => Total { error: e / temperature_uk[k], target: t / temperature_uk[k] },
        _ => Total { error: 0.0, target: TEMPERATURE_TARGET },
    };
    Totals {
        population: absolute(worst(&|q| matches!(q, Quantity::Row(_) | Quantity::Loss)), POPULATION_TARGET),
        temperature,
        velocity: absolute(worst(&|q| matches!(q, Quantity::Velocity(_))), 0.0),
        push: absolute(worst(&|q| matches!(q, Quantity::Push(_))), 0.0),
    }
}

/// What the assembly takes beside the estimates (skeleton-added).
#[derive(Clone, Debug, Default)]
pub(crate) struct Assembly {
    /// The method's description (Chinese).
    pub method: String,
    pub notes: Vec<String>,
    pub record: RunRecord,
}

/// The listed outputs of the distributions (spec intro).
pub(crate) fn listed(outputs: usize) -> Vec<usize> {
    let last = outputs - 1;
    let count = outputs.min(DISTRIBUTION_TIMES);
    let mut l: Vec<usize> = (0..count).map(|i| ((i * last) as f64 / (count - 1).max(1) as f64).round() as usize).collect();
    l.dedup();
    l
}

/// The histograms of one coordinate (spec intro). `samples` per listed output the held atoms' values.
pub(crate) fn histograms(samples: &[Vec<f64>], outputs: &[usize]) -> Distributions {
    let reach = samples.iter().flatten().map(|x| x.abs()).fold(f64::MIN_POSITIVE, f64::max);
    let most = samples.iter().map(Vec::len).max().unwrap_or(0);
    let bins = ((most as f64).sqrt() as usize | 1).max(3);
    let width = 2.0 * reach / bins as f64;
    let middle = (bins / 2) as isize;
    let grid: Vec<f64> = (0..bins).map(|i| (i as isize - middle) as f64 * width).collect();
    let mut last: Vec<f64> = (0..bins).map(|i| if i as isize == middle { 1.0 } else { 0.0 }).collect();
    let probabilities = samples
        .iter()
        .map(|s| {
            if !s.is_empty() {
                let mut counts = vec![0usize; bins];
                for x in s {
                    counts[((x / width).round() as isize + middle).clamp(0, bins as isize - 1) as usize] += 1;
                }
                last = counts.iter().map(|&c| c as f64 / s.len() as f64).collect();
            }
            last.clone()
        })
        .collect();
    Distributions { grid, samples: outputs.to_vec(), probabilities }
}

/// The result of the runs (spec §7). Precondition: `outputs` the runs' at every output time; `ledger` their accounts.
/// Guarantee: the contract's shapes; row 0 the request's diagonal; the loss non-decreasing. Work: none counted (the
/// estimates are paid for).
pub(crate) fn assemble(
    setup: &Setup,
    schedule: &Schedule,
    assembly: &Assembly,
    runs: &[(Trajectory, Outcome)],
    outputs: &[Outputs],
    ledger: &Ledger,
    tau: f64,
) -> Solution {
    let n = outputs.len();
    let omega = schedule.context.trap_frequencies;
    let scales = Scales::of(photon_k2(runs), omega, setup.hbar_over_mass);
    let initial = setup.initial();
    let mut s = Solution {
        populations: Vec::with_capacity(n),
        estimated_errors: vec![0.0; n],
        temperature_uk: Vec::with_capacity(n),
        temperature_errors_uk: Vec::with_capacity(n),
        temperature_total_uk: Vec::with_capacity(n),
        temperature_total_errors_uk: Vec::with_capacity(n),
        mean_velocity_mps: Vec::with_capacity(n),
        mean_velocity_errors_mps: Vec::with_capacity(n),
        mean_velocity_targets_mps: Vec::with_capacity(n),
        push: Vec::with_capacity(n),
        push_errors: Vec::with_capacity(n),
        push_targets: Vec::with_capacity(n),
        mean_occupation: Vec::with_capacity(n),
        trap_frequency_khz: omega.map(|w| w * 1e3 / TAU),
        loss_probability: Vec::with_capacity(n),
        velocity: Default::default(),
        position: Default::default(),
        classical: Vec::with_capacity(n),
        trajectories: runs.len() as u64,
        time_step_us: tau,
        method: assembly.method.clone(),
        reason: None,
        beyond: ledger.beyond(),
        approximations: ledger.clone(),
        totals: Totals { population: Total { error: 0.0, target: POPULATION_TARGET }, temperature: Total { error: 0.0, target: TEMPERATURE_TARGET }, velocity: Total { error: 0.0, target: 0.0 }, push: Total { error: 0.0, target: 0.0 } },
        notes: assembly.notes.clone(),
        record: assembly.record.clone(),
    };
    let (mut rows, mut t_axes, mut t_total, mut occupation, mut loss) = (initial.clone(), [0.0; 3], 0.0, [0.0; 3], 0.0_f64);
    for (k, o) in outputs.iter().enumerate() {
        let held = 1.0 - o.loss.value;
        let any_held = held > 0.0 && o.temperature_total.is_some() || k == 0;
        if k == 0 {
            rows = initial.clone();
        } else if held > 0.0 {
            rows = o.rows.iter().map(|e| e.value / held).collect();
        }
        s.populations.push(rows.clone());
        for a in 0..3 {
            if let Some(e) = o.temperature[a] {
                t_axes[a] = e.value;
            }
            if let Some(x) = o.occupation[a] {
                occupation[a] = x;
            }
        }
        if let Some(e) = o.temperature_total {
            t_total = e.value;
        }
        s.temperature_uk.push(t_axes);
        s.temperature_errors_uk.push(o.temperature.map(|e| e.and_then(|e| e.se)));
        s.temperature_total_uk.push(t_total);
        s.temperature_total_errors_uk.push(o.temperature_total.and_then(|e| e.se));
        s.mean_velocity_mps.push(o.velocity.map(|e| e.map_or(0.0, |e| e.value)));
        s.mean_velocity_errors_mps.push(o.velocity.map(|e| e.and_then(|e| e.se)));
        s.mean_velocity_targets_mps.push(o.velocity.map(|e| e.map(|e| relative_target(e.value, scales.v_sc))));
        s.push.push(o.push.map(|e| e.map(|e| e.value)));
        s.push_errors.push(o.push.map(|e| e.and_then(|e| e.se)));
        let h = schedule.halves[k];
        s.push_targets.push([0, 1, 2].map(|a| o.push[a].map(|e| relative_target(e.value, scales.v_sc / h[a]))));
        s.mean_occupation.push(occupation);
        loss = loss.max(o.loss.value);
        s.loss_probability.push(loss);
        s.classical.push([0, 1, 2].map(|a| any_held && t_axes[a] * KT_PER_UK >= CLASSICAL * omega[a]));
    }
    for look in ledger.looks() {
        if matches!(look.quantity, Quantity::Row(_) | Quantity::Loss) && look.output < n {
            s.estimated_errors[look.output] = s.estimated_errors[look.output].max(look.account.total());
        }
    }
    s.totals = totals(ledger.looks(), &s.temperature_total_uk);
    s.reason = reason(ledger, &s.beyond, schedule, runs.len() as u64);
    if let Some(flag) = ledger.flagged.as_deref().and_then(|f| f.split('；').find(|x| x.starts_with(UNMEASURED))) {
        s.notes.push(format!("{flag}：这些量的估计误差只含步长与统计两项。"));
    }

    // The distributions at the listed outputs.
    let list = listed(n);
    let mut velocity: [Vec<Vec<f64>>; 3] = Default::default();
    let mut position: [Vec<Vec<f64>>; 3] = Default::default();
    for &k in &list {
        let t = schedule.times[k];
        let held: Vec<(Vec3, Vec3)> = runs
            .iter()
            .filter_map(|(tr, o)| {
                if t == 0.0 {
                    Some((tr.start.r, tr.start.kappa))
                } else {
                    reading_at(o, t).filter(|r| r.held).map(|r| (r.r, r.kappa))
                }
            })
            .collect();
        for a in 0..3 {
            velocity[a].push(held.iter().map(|(_, kappa)| setup.hbar_over_mass * kappa[a]).collect());
            position[a].push(held.iter().map(|(r, _)| r[a]).collect());
        }
    }
    s.velocity = [0, 1, 2].map(|a| histograms(&velocity[a], &list));
    s.position = [0, 1, 2].map(|a| histograms(&position[a], &list));
    s
}

/// The worst output's reason (Chinese) where the evidence puts an output beyond the target (contract §2.3).
fn reason(ledger: &Ledger, beyond: &[usize], schedule: &Schedule, trajectories: u64) -> Option<String> {
    if beyond.is_empty() {
        return None;
    }
    let worst = ledger.looks().iter().filter(|l| beyond.contains(&l.output)).max_by(|a, b| {
        (a.account.total() / a.account.target).total_cmp(&(b.account.total() / b.account.target))
    })?;
    let ratio = worst.account.total() / worst.account.target;
    let t = schedule.times[worst.output];
    if trajectories >= MOST_TRAJECTORIES {
        Some(format!("统计误差为目标的 {ratio:.2} 倍：轨迹数已达上限 {MOST_TRAJECTORIES}（最坏在 t = {t} µs）"))
    } else {
        let what = match worst.quantity {
            Quantity::Row(_) | Quantity::Loss => format!("布居误差为目标（{POPULATION_TARGET}）的 {ratio:.2} 倍"),
            Quantity::Temperature => format!("温度误差为目标的 {ratio:.2} 倍"),
            Quantity::Push(_) => format!("推力误差为目标的 {ratio:.2} 倍"),
            Quantity::Velocity(_) => format!("平均速度误差为目标的 {ratio:.2} 倍"),
        };
        Some(format!("t = {t} µs 估计误差超出目标：{what}"))
    }
}

/// The result's notes (spec intro): the range of validity, then the run record's items for the user.
pub(crate) fn notes(record: &RunRecord) -> Vec<String> {
    let mut notes = vec!["点粒子模型：在冷却方向上温度会偏低（量级见文档的适用范围表）。t = 0 显示的是初始系综的动能温度。".to_string()];
    notes.push(format!("偶极基拟合残差 {:.1e}", record.dipole_residual));
    if let Some((prefix, y, d)) = &record.dropped {
        notes.push(format!("删去的拍：{} 个，Y = {y:.3e}，界 D = {d:.3e}", prefix.len()));
    }
    if let Some(split) = &record.split {
        notes.push(format!("拆块：最小 κ_split/κ_max = {:.3}，折叠后结构点的三阶余项 η = {:.2e}", split.least_ratio, split.remainder));
    }
    if record.top_ups > 0 {
        notes.push(format!("侦察补跑 {} 条轨迹", record.top_ups));
    }
    if record.recheck.is_some() {
        notes.push("做了复判：在先导的轨迹上重算了模型误差".to_string());
    }
    if let Some(t) = &record.tables {
        notes.push(format!(
            "节点表：份额 ({:.2e}, {:.2e})，项数 ({}, {})，表拒 {} 次，超份额或项数不够照实记账 {} 次",
            t.shares.0, t.shares.1, t.terms.0, t.terms.1, t.refused, t.beyond
        ));
    }
    notes.push(format!("慢集 {} 个态，{} 个能级簇", record.slow_set.len(), record.clusters.len()));
    for (clusters, verdict, _) in &record.candidates {
        if verdict.contains("模型建不成") {
            notes.push(format!("候选（显式簇 {clusters:?}）判为不完整：{verdict}"));
        }
    }
    for e in &record.events {
        notes.push(e.clone());
    }
    notes
}

#[cfg(test)]
mod tests;
