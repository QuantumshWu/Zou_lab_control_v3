//! The result (spec `18_solve.md` §7; owner of "`Solution`、运行记录", `20_ownership.md` §1).
//!
//! - `Solution`'s fields as the contract (`..\contract.md` §2.2). Row 0 is the request's initial diagonal exactly; the
//!   rows are P_s = E[held·ρ_s], the probability of being held and in state s (FINAL §2.6: what is shown, booked,
//!   chased and judged; Σ_s P_s + L = 1, the rows 0 where every atom is lost). The loss is the estimate, carried
//!   non-decreasing (the true L never decreases, so the running maximum is no further from it).
//! - **What has no number is none, never zero, never the value before** (FINAL §2.8, B3): the held atoms' quantities
//!   -- T (fewer than two atoms held) and n̄ (none held) -- are none at an
//!   output where they have no estimate, their errors none with them; the ledger says those outputs in a hint of its
//!   own (`Ledger::flag`) and `classical` reads false there. The ledger's totals are none for a kind no look of which
//!   has a number.
//! - **What its range alone gives is not given** (the user, 2026-12-09: "快丢光的时候没必要给温度"): where T's look is
//!   given by its range alone (`motion_stats::Look::range_only`: so few atoms held that T is known only to lie between
//!   zero and two thirds of the trap's depth), T, its error, each axis's T and n̄ are none there as well (`withheld`),
//!   the ledger's hint naming those outputs; `classical` reads false there.
//! - **The result's notes** (`notes`): the model's range of validity (`01_principles.md` §1 item 4) and the run
//!   record's items for the user (`20_ownership.md` §3). The range of validity, PLAN §4.2's table, belongs to the
//!   notes' documentation and is not read, computed or reported at run time: the notes say it in one sentence.
//! - **The run record** (`20_ownership.md` §3), one per run: the dipole fit's residual; the drop tier's prefix, Y, D;
//!   the split; the tables' shares, (J_r*, J_f*) and refusals; the photon classes' wave-number spread; the clusters;
//!   every stage's time and work. Journal events (written when they happen, `events`): the failed trajectories' count
//!   and start times. ("A node fell back to the whole sector" is the
//!   node's own event and reaches the run as the model's.) The adapter maps the record and the events to the
//!   protocol's homes (`src/adapter.rs`, registered in `record_fields.json` there).
//! - **The distributions** (contract §2.2): at most `DISTRIBUTION_TIMES` outputs, t = 0 and the last among them, evenly
//!   spread; per lab axis one grid symmetric about 0 holding every held atom of those outputs, its bins' centres,
//!   ⌊√n⌋ bins made odd and three at least (n the fullest listed output's held atoms) -- for the display alone, no
//!   estimate reads them. A listed output with no held atom has no distribution and is left out of `samples`.

use motion_core::larger;
use crate::observe::Schedule;
use crate::setup::Setup;
use crate::tally::Tally;
use motion_core::units::{CLASSICAL, KT_PER_UK};
use motion_stats::{Distributions, Ledger, Outputs, Quantity, Total};
use std::f64::consts::TAU;

/// The outputs the distributions are given at, at most (contract §3.4: 21, t = 0 and the last among them).
pub(crate) const DISTRIBUTION_TIMES: usize = 21;

/// A solve's result at every output time, per lab axis x, y, z (contract §2.2). Everything but the loss and the rows
/// describes the atom still held.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The rows P_s = E[held·ρ_s] per output (32 per row): the probability of being held and in state s, summing with
    /// the loss to one; before the adapter's projection.
    pub populations: Vec<Vec<f64>>,
    /// Per output the total estimated error of the populations shown: the largest whole account of their looks there
    /// (FINAL §2.8); none where one of them is unread (`Look::unread`). The loss is reported, not judged: its account is
    /// the ledger's `reported` look's.
    pub estimated_errors: Vec<Option<f64>>,
    /// T per lab axis (µK), none with fewer than two atoms held -- under no target, so with no account and no error;
    /// the total T, none as T, and its total error -- its look's whole account √(A² + c² + S²), none where it has no
    /// look or the look is unread. All three none where T's range alone gives it (`withheld`).
    pub temperature_uk: Vec<[Option<f64>; 3]>,
    pub temperature_total_uk: Vec<Option<f64>>,
    pub temperature_total_errors_uk: Vec<Option<f64>>,
    /// n̄ per lab axis, none where no atom is held or T's range alone gives T (`withheld`).
    pub mean_occupation: Vec<[Option<f64>; 3]>,
    /// The reported trap's ω/2π (kHz) per lab axis.
    pub trap_frequency_khz: [f64; 3],
    /// The loss probability per output, never decreasing.
    pub loss_probability: Vec<f64>,
    /// Per output the photons emitted per atom since t = 0 on each line (`motion_step::LINES`: 780 nm, then 795 nm),
    /// over every atom counted there, a lost one with what it emitted until its loss (`Tally::photons`); none where no
    /// trajectory is counted. Reader: the adapter's `photonsPerAtom`, the app's photon panel.
    pub photons_per_atom: Vec<Option<[f64; motion_step::LINES]>>,
    /// Velocities (m/s) and positions (µm) per lab axis on the contract's bins.
    pub velocity: [Distributions; 3],
    pub position: [Distributions; 3],
    /// Per output and axis k_BT ≥ `CLASSICAL`·ħω, false where T is none; reported only.
    pub classical: Vec<[bool; 3]>,
    pub trajectories: u64,
    /// τ (µs).
    pub time_step_us: f64,
    pub method: String,
    /// The outputs with a look beyond its target (`Ledger::beyond`), every quantity's.
    pub beyond: Vec<usize>,
    pub approximations: Ledger,
    /// The ledger's totals in the contract's meaning (`Totals`).
    pub totals: Totals,
    /// The result's notes (Chinese, for the user): the range of validity and the run record's items (spec intro).
    pub notes: Vec<String>,
    /// The run record (the adapter's to persist, `20_ownership.md` §3).
    pub record: RunRecord,
    /// The long-time means asked, of an atom held at the focus (`held.rs`); none of a moving atom.
    pub means: Vec<LongMean>,
    /// The slowest relaxation time (µs) among the modes the populations hold, of an atom held at the focus where
    /// one decays (reader: the app's details).
    pub slowest_relaxation_us: Option<f64>,
}

/// A long-time mean p̄(T) of an atom held at the focus (`held.rs`; contract §2.2 `meanHorizons`).
#[derive(Clone, Debug)]
pub struct LongMean {
    /// T (µs).
    pub time_us: f64,
    /// p̄_s(T), before the adapter's projection.
    pub populations: Vec<f64>,
    /// The state at T without the laboratory frame's oscillations (32 × 32).
    pub density: motion_core::Mat,
    /// The populations' total estimated error.
    pub error: f64,
}

/// The run record (`20_ownership.md` §3), one per run (its items' types are the owners').
#[derive(Clone, Debug, Default)]
pub struct RunRecord {
    /// The dipole fit's residual (reader: the result's notes).
    pub dipole_residual: f64,
    /// The drop tier: prefix, Y and D (reader: the result's notes).
    pub dropped: Option<(Vec<usize>, f64, f64)>,
    /// The split (reader: the result's notes).
    pub split: Option<motion_model::SplitRecord>,
    /// Every table bought, the order a node reads them in (reader: the result's notes).
    pub tables: Vec<motion_model::TableRecord>,
    /// The photon classes' wave-number spreads (rad/µm) (readers: the run record in the lane's log, the measurement
    /// entry's table).
    pub class_spreads: Vec<f64>,
    /// The atom's clusters (reader: the result's notes).
    pub clusters: Vec<Vec<usize>>,
    /// Every stage's time (ms) (readers: the run record in the lane's log, the measurement entry's table).
    pub stage_times_ms: Vec<(String, f64)>,
    /// Every stage's counted work (`10_core.md` §5; the model builds' own not included) (readers: the run record in the
    /// lane's log, the measurement entry's table).
    pub stage_work: Vec<(String, f64)>,
    /// The journal events, written when they happened (reader: the result's notes).
    pub events: Vec<String>,
}

/// The ledger's totals in the contract's meaning (contract §2.2 `approximations.totals`, the old engine's units, which
/// the app reads): per kind the look whose a-priori part √(A² + c²) takes the most of its target, with that target --
/// the population absolute; the total T relative to T at that output (√(A² + c²)/T against δT/T). A look its range
/// settles (`motion_stats::Look::settled`) takes no part, as in the items: it is within its target whatever its parts
/// (and where its range alone gives it, no T is given at all, `withheld`). None for a kind no look of which has a
/// number (none looked at, or every one without an estimate): no stand-in error or target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Totals {
    pub population: Option<Total>,
    pub temperature: Option<Total>,
}

/// The totals of the looks (`Totals`); `temperature_uk` the total T per output, by which T's is made relative.
pub(crate) fn totals(looks: &[motion_stats::Look], temperature_uk: &[Option<f64>]) -> Totals {
    let worst = |of: &dyn Fn(&motion_stats::Look) -> bool| {
        looks
            .iter()
            .filter(|l| of(l) && !l.settled())
            .map(|l| (l.output, l.account.model.hypot(l.account.step), l.account.target))
            .filter(|(_, e, t)| (e / t).is_finite())
            .max_by(|a, b| (a.1 / a.2).total_cmp(&(b.1 / b.2)))
    };
    let absolute = |w: Option<(usize, f64, f64)>| w.map(|(_, e, t)| Total { error: e, target: t });
    let held_t = |k: usize| temperature_uk.get(k).copied().flatten().filter(|&x| x > 0.0);
    let temperature = worst(&|l| l.quantity == Quantity::Temperature && held_t(l.output).is_some()).map(|(k, e, t)| {
        let x = held_t(k).expect("the look's T, filtered");
        Total { error: e / x, target: t / x }
    });
    Totals {
        population: absolute(worst(&|l| matches!(l.quantity, Quantity::Row(_)))),
        temperature,
    }
}

/// Per output of `n`, whether its T is withheld (spec intro): its look is given by its range alone
/// (`motion_stats::Look::range_only`), the estimate saying nothing the trap's depth does not. Work: one per look.
pub(crate) fn withheld(looks: &[motion_stats::Look], n: usize) -> Vec<bool> {
    let mut out = vec![false; n];
    for l in looks.iter().filter(|l| l.quantity == Quantity::Temperature && l.range_only() && l.output < n) {
        out[l.output] = true;
    }
    out
}

/// What the assembly takes beside the estimates.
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

/// The histograms of one coordinate (spec intro). `samples` per listed output the held atoms' values; an output with
/// none is left out.
pub(crate) fn histograms(samples: &[Vec<f64>], outputs: &[usize]) -> Distributions {
    let reach = samples.iter().flatten().map(|x| x.abs()).fold(f64::MIN_POSITIVE, larger);
    let most = samples.iter().map(Vec::len).max().unwrap_or(0);
    let bins = ((most as f64).sqrt() as usize | 1).max(3);
    let width = 2.0 * reach / bins as f64;
    let middle = (bins / 2) as isize;
    let grid: Vec<f64> = (0..bins).map(|i| (i as isize - middle) as f64 * width).collect();
    let (kept, probabilities) = samples
        .iter()
        .zip(outputs)
        .filter(|(s, _)| !s.is_empty())
        .map(|(s, &k)| {
            let mut counts = vec![0usize; bins];
            for x in s {
                counts[((x / width).round() as isize + middle).clamp(0, bins as isize - 1) as usize] += 1;
            }
            (k, counts.iter().map(|&c| c as f64 / s.len() as f64).collect::<Vec<f64>>())
        })
        .unzip();
    Distributions { grid, samples: kept, probabilities }
}

/// The result of the runs (spec §7). Precondition: `outputs` the runs' at every output time; `ledger` their accounts.
/// Guarantee: the contract's shapes; row 0 the request's diagonal; the loss non-decreasing. Work: none counted (the
/// estimates are paid for).
pub(crate) fn assemble(
    setup: &Setup,
    schedule: &Schedule,
    assembly: &Assembly,
    tally: &Tally,
    outputs: &[Outputs],
    ledger: &Ledger,
    tau: f64,
) -> Solution {
    let runs = &tally.runs;
    let n = outputs.len();
    let omega = schedule.context.trap_frequencies;
    let initial = setup.initial();
    let mut s = Solution {
        populations: Vec::with_capacity(n),
        estimated_errors: vec![Some(0.0); n],
        temperature_uk: Vec::with_capacity(n),
        temperature_total_uk: Vec::with_capacity(n),
        temperature_total_errors_uk: Vec::with_capacity(n),
        mean_occupation: Vec::with_capacity(n),
        trap_frequency_khz: omega.map(|w| w * 1e3 / TAU),
        loss_probability: Vec::with_capacity(n),
        photons_per_atom: schedule.times.iter().map(|&t| tally.photons(t)).collect(),
        velocity: Default::default(),
        position: Default::default(),
        classical: Vec::with_capacity(n),
        trajectories: runs.len() as u64,
        time_step_us: tau,
        method: assembly.method.clone(),
        beyond: ledger.beyond(),
        approximations: ledger.clone(),
        totals: totals(&[], &[]),
        notes: assembly.notes.clone(),
        record: assembly.record.clone(),
        means: Vec::new(),
        slowest_relaxation_us: None,
    };
    // A look's whole account at an output, none where it has no look or the look is unread (the result's error bars:
    // the one number the stop and the flags take, FINAL §2.8).
    let total_of = |k: usize, q: Quantity| ledger.looks().iter().find(|l| l.output == k && l.quantity == q).map(|l| l.account.total()).filter(|e| e.is_finite());
    let withheld_at = withheld(ledger.looks(), n);
    let mut loss = 0.0_f64;
    for (k, o) in outputs.iter().enumerate() {
        s.populations.push(if k == 0 { initial.clone() } else { o.rows.iter().map(|e| e.value).collect() });
        let given = !withheld_at[k];
        let t_axes = o.temperature.map(|e| e.map(|e| e.value).filter(|_| given));
        s.temperature_uk.push(t_axes);
        s.temperature_total_uk.push(o.temperature_total.map(|e| e.value).filter(|_| given));
        s.temperature_total_errors_uk.push(total_of(k, Quantity::Temperature).filter(|_| given));
        s.mean_occupation.push(o.occupation.map(|x| x.filter(|_| given)));
        loss = loss.max(o.loss.value);
        s.loss_probability.push(loss);
        s.classical.push([0, 1, 2].map(|a| t_axes[a].is_some_and(|t| t * KT_PER_UK >= CLASSICAL * omega[a])));
    }
    for look in ledger.looks() {
        if matches!(look.quantity, Quantity::Row(_)) && look.output < n {
            let e = &mut s.estimated_errors[look.output];
            *e = if look.unread() { None } else { e.map(|x| x.max(look.account.total())) };
        }
    }
    s.totals = totals(ledger.looks(), &s.temperature_total_uk);
    let refused = crate::pilot::refused_steps(runs);
    if refused > 0 {
        s.notes.push(format!("τ = {tau:.4} µs：{refused} 步数值失效，对半分重走"));
    }

    // The distributions at the listed outputs.
    let list = listed(n);
    let mut velocity: [Vec<Vec<f64>>; 3] = Default::default();
    let mut position: [Vec<Vec<f64>>; 3] = Default::default();
    for &k in &list {
        let held = tally.samples(schedule.times[k]);
        for a in 0..3 {
            velocity[a].push(held.iter().map(|(_, kappa)| setup.hbar_over_mass * kappa[a]).collect());
            position[a].push(held.iter().map(|(r, _)| r[a]).collect());
        }
    }
    s.velocity = [0, 1, 2].map(|a| histograms(&velocity[a], &list));
    s.position = [0, 1, 2].map(|a| histograms(&position[a], &list));
    s
}

/// The result's notes (spec intro): the range of validity, then the run record's items for the user.
pub(crate) fn notes(record: &RunRecord) -> Vec<String> {
    let mut notes = vec![
        "点粒子模型：冷却方向上温度偏低".to_string(),
        "其余光按旋转波近似，反转项未记账".to_string(),
        "总温度、丢失的误差不含 8 态模型对更大模型的差；各轴温度不带误差".to_string(),
        "布居的模型误差读不到内态与运动的关联，快原子上少读约 8–9 %".to_string(),
        "丢失的误差不含步进容差一项（未记账）".to_string(),
    ];
    notes.push(format!("偶极基拟合残差 {:.1e}", record.dipole_residual));
    if let Some((prefix, y, d)) = &record.dropped {
        notes.push(format!("删去的拍：{} 个，Y = {y:.3e}，界 D = {d:.3e}", prefix.len()));
    }
    if let Some(split) = &record.split {
        notes.push(match &split.refused {
            Some(why) => format!("不拆块：{why}"),
            None => format!("拆块：{} 组，最小 κ_split/κ_max = {:.3}，折 {} 个拍（组内 {} 个）{}", split.groups, split.least_ratio, split.folded, split.within, if split.diffusion_share > 0.0 { format!("；扩散的折叠修正记进温度偏差 {:.2e}", split.diffusion_share) } else { String::new() }),
        });
    }
    if !record.tables.is_empty() {
        let each: Vec<String> = record
            .tables
            .iter()
            .map(|t| format!("s ≥ {:.3}：份额 ({:.2e}, {:.2e})，项数 ({}, {})，拒 {} 次，超份额 {} 次", t.low, t.shares.0, t.shares.1, t.terms.0, t.terms.1, t.refused, t.beyond))
            .collect();
        notes.push(format!("节点表：{}", each.join("；")));
    }
    notes.push(format!("{} 个能级簇", record.clusters.len()));
    for e in &record.events {
        notes.push(e.clone());
    }
    notes
}

/// The errors of the result, said in the notes for the user: per kind of quantity under a target (the populations,
/// the total T) the look farthest from its target -- the whole account √(A² + c² + S²) and its parts, each over the
/// target -- and the populations' model error in its two lines (`ModelAccount::lines`).
pub(crate) fn account_notes(ledger: &motion_stats::Ledger, errors: &crate::looks::ModelAccount) -> Vec<String> {
    use motion_stats::Quantity;
    let mut notes = Vec::new();
    let kinds: [(&str, fn(Quantity) -> bool); 2] = [("布居", |q| matches!(q, Quantity::Row(_))), ("总温度", |q| q == Quantity::Temperature)];
    let mut said = Vec::new();
    for (name, of) in kinds {
        let farthest = ledger.looks().iter().filter(|l| of(l.quantity)).map(|l| (l, l.account.total() / l.account.target)).filter(|(_, w)| w.is_finite()).max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((l, whole)) = farthest {
            let a = l.account;
            said.push(format!("{name} {whole:.2}（第 {} 个输出：模型 {:.2}、步长 {:.2}、统计 {:.2}）", l.output, a.model / a.target, a.step / a.target, a.statistics / a.target));
        }
    }
    if !said.is_empty() {
        notes.push(format!("误差占目标的份额：{}", said.join("；")));
    }
    if let Some((structure, fold)) = errors.lines {
        notes.push(format!("布居的模型误差：8 态结构 {structure:.2}，矩阵元折叠 {fold:.1e}"));
    }
    notes
}

#[cfg(test)]
mod tests;
