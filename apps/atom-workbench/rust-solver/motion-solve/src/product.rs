//! The product run (spec `18_solve.md` §4; owner of "批次与停", `20_ownership.md` §1).
//!
//! - Whole groups in batches at the settled τ, one level, every trajectory to the run's end; the pilot's run-level
//!   trajectories are the first groups.
//! - After each batch: read at the analysis and output times (the new runs read the analysis times as they run,
//!   `Runner::run` with the analysis times asked; the pilot's come from its read); the stop by `15_stats.md` §6 (`Ledger::stop`).
//! - **A batch's size**: the trajectories each look needs, n·(S/√(ε² − A² − c²))², at most doubling the total a batch;
//!   on the shown quantities no fewer than the unseen share gives (`pilot::unseen_count`). Where the needs are met and
//!   the evidence still undecided, one group.
//! - **Stop**: every quantity under a target within it; or `MOST_TRAJECTORIES`. A look with A² + c² ≥ ε², which no
//!   trajectory count lowers, is not chased; the ledger flags it.

use crate::looks::{analysis_quantities, evidence, kind, model_error, need_of, own_interval, quantities, Scales, Strict, UNMEASURED};
use crate::messages::{Outbox, Stage};
use crate::observe::{observation_at, outputs, photon_k2, reading_at, Schedule};
use crate::pilot::{unseen_count, Settled};
use crate::result::{assemble, Assembly};
use crate::runs::{numbers_of_groups, Ask, Runner};
use crate::checkpoint::Progress;
use motion_core::units::{GROUP, MOST_TRAJECTORIES};
use motion_core::Work;
use motion_model::Model;
use motion_select::Choice;
use motion_stats::{estimate, Account, Item, Ledger, Look, Observation, Outputs, Quantity, Verdict};
use motion_step::{Fate, Outcome, Trajectory};
use std::time::Instant;

/// The product's trajectories and its ledger (skeleton-added).
#[derive(Clone, Debug)]
pub(crate) struct Run {
    pub runs: Vec<(Trajectory, Outcome)>,
    pub ledger: Ledger,
    /// The outputs on every trajectory.
    pub outputs: Vec<Outputs>,
}

/// The next batch's size from the looks' needs (spec §4). Guarantee: at most the current total; whole groups; within
/// `MOST_TRAJECTORIES`; one group at least while below the cap. Work: a few per look.
pub(crate) fn batch_size(current: usize, needs: &[f64]) -> usize {
    let room = (MOST_TRAJECTORIES as usize).saturating_sub(current);
    let need = needs.iter().copied().fold(0.0_f64, f64::max).ceil();
    let want = if need > current as f64 { (need - current as f64).min(current as f64) as usize } else { GROUP };
    let whole = want.div_ceil(GROUP) * GROUP;
    let capped = whole.min(current.max(GROUP)).min(room);
    capped / GROUP * GROUP
}

/// LIMIT-P (`ZLC_PILOT`; `LIMIT_P_pilot_spread.md` §4.2 item 2): the trajectories the product stops at on these
/// accounts, its own stop (`Ledger::stop`) and its own batches (`batch_size` on `need_of`, the unseen share's count
/// beside), each look's statistics carried from the `read_on` trajectories it was read on as N^{−1/2}, its groups
/// as N/`GROUP`; from `start` trajectories. None where some look the model leaves room in (A < ε) has none left
/// (A² + c² ≥ ε²: not standable, spec item 3), or the stop is not reached by `MOST_TRAJECTORIES`. A look with A ≥ ε
/// is not chased, as the product's. Work: a few per look per batch, none counted.
pub(crate) fn stop_count(looks: &[Look], read_on: usize, start: usize) -> Option<usize> {
    if looks.iter().any(|l| l.account.model < l.account.target && !(room_of(l) > 0.0)) {
        return None;
    }
    drawn_count(looks, None, read_on, start)
}

/// A look's room ε² − A² − c².
fn room_of(l: &Look) -> f64 {
    l.account.target * l.account.target - l.account.model * l.account.model - l.account.step * l.account.step
}

/// LIMIT-P part 3 (`LIMIT_P_pilot_spread.md` §11): how a look's target moves with its estimate -- the rows and the
/// loss not; the total T by `temperature_target`; the velocity and the push by `relative_target` on their floors.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Aim {
    Fixed,
    Temperature(f64),
    Relative(f64),
}

/// A look's estimate and how its target follows it (§11), in the ledger's order of looks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Drift {
    pub value: f64,
    pub aim: Aim,
}

/// The count on one draw (z, w) of the reads' own distribution (§11.1 item 3), or on the read itself (none): at N,
/// with f = n/N, the estimate x̂ + z·(se/√w)·√(1 − f), the target by its aim there, the SE se·√(f·(f + (1 − f)/w)).
/// None where a chased look's room is gone at some N read, or the stop is not reached by `MOST_TRAJECTORIES`.
fn drawn_count(looks: &[Look], draw: Option<(&[Drift], f64, f64)>, read_on: usize, start: usize) -> Option<usize> {
    let chased: Vec<(usize, &Look)> = looks.iter().enumerate().filter(|(_, l)| room_of(l) > 0.0).collect();
    let at = |n: usize| -> Option<(Verdict, Vec<f64>)> {
        let f = read_on as f64 / n as f64;
        let mut needs = vec![unseen_count()];
        let mut scaled = Vec::with_capacity(chased.len());
        for &(i, l) in &chased {
            let (spread, target) = match draw {
                None => (f.sqrt(), l.account.target),
                Some((drifts, z, w)) => {
                    let d = drifts[i];
                    let shift = if l.read.se.is_finite() { z * l.read.se / w.sqrt() * (1.0 - f).max(0.0).sqrt() } else { 0.0 };
                    let target = match d.aim {
                        Aim::Fixed => l.account.target,
                        Aim::Temperature(t_sc) => crate::looks::temperature_target(d.value + shift, t_sc),
                        Aim::Relative(floor) => crate::looks::relative_target(d.value + shift, floor),
                    };
                    ((f * (f + (1.0 - f) / w)).sqrt(), target)
                }
            };
            let account = Account { target, ..l.account };
            let room = target * target - account.model * account.model - account.step * account.step;
            if !(room > 0.0) {
                return None;
            }
            let se = if l.read.se.is_finite() && l.read.nu.is_finite() { Some(l.read.se * spread) } else { None };
            let e = motion_stats::Estimate { value: 0.0, se, groups: n / GROUP };
            if let Some(need) = need_of(n, &e, room).filter(|x| x.is_finite()) {
                needs.push(need);
            }
            scaled.push(Look { account: Account { statistics: own_interval(&e), ..account }, read: evidence(account.model, account.step, &e), ..*l });
        }
        Some((Ledger::new(scaled).stop(), needs))
    };
    let mut n = start;
    loop {
        let (stop, needs) = at(n)?;
        if stop == Verdict::Within {
            return Some(n);
        }
        if n as u64 >= MOST_TRAJECTORIES {
            return None;
        }
        let size = batch_size(n, &needs);
        if size == 0 {
            return None;
        }
        if size == GROUP && needs.iter().copied().fold(0.0_f64, f64::max) <= n as f64 {
            // From here one group a batch: the stop is monotone in N, so the least within by halving.
            let top = MOST_TRAJECTORIES as usize;
            if at(top).map(|x| x.0) != Some(Verdict::Within) {
                return None;
            }
            let (mut lo, mut hi) = (n / GROUP, top / GROUP);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if at(mid * GROUP).map(|x| x.0) == Some(Verdict::Within) { hi = mid } else { lo = mid }
            }
            return Some(hi * GROUP);
        }
        n += size;
    }
}

/// LIMIT-P part 3 (`LIMIT_P_pilot_spread.md` §11.4): the count standing here costs in expectation -- E[min(N, cap)]
/// over the estimates' drift, one z ~ N(0, 1) for every look on a grid of step 1/4 over |z| ≤ 5, moving each estimate
/// and so its target; the SE carried as read (w = 1: each look's se² is unbiased for σ²/n and the count linear in it,
/// while a draw of σ shared by the looks overpriced the measured counts by 44 %, the binding look's se being the
/// family's extreme already). A draw whose room is gone or whose stop is beyond the cap counts the cap. None where the
/// read itself is not standable (`stop_count`'s none). Also the count on the read itself. Research: `ZLC_PILOT_SE=draw`
/// adds the shared w ~ χ²_ν/ν draw (8 equal-probability bins), as first written. Work: 41 counts (·8 with the draw), in
/// parallel; none counted.
pub(crate) fn expected_count(looks: &[Look], drifts: &[Drift], read_on: usize, start: usize) -> Option<(f64, usize)> {
    let draw = std::env::var("ZLC_PILOT_SE").is_ok_and(|v| v == "draw");
    expected_count_of(looks, drifts, read_on, start, true, draw)
}

/// `expected_count` with either part of the draw held at its middle (research, §11.3: which part carries the
/// expectation): `shift` false holds z = 0 (no target drift), `spread` false holds w = 1 (the SE as read).
pub(crate) fn expected_count_of(looks: &[Look], drifts: &[Drift], read_on: usize, start: usize, shift: bool, spread: bool) -> Option<(f64, usize)> {
    use rayon::prelude::*;
    assert_eq!(looks.len(), drifts.len(), "one drift per look");
    let point = stop_count(looks, read_on, start)?;
    let nu = (read_on / GROUP).saturating_sub(1).max(1) as f64;
    const BINS: usize = 8;
    let bins = if spread { BINS } else { 1 };
    let ws: Vec<f64> = if !spread { vec![1.0] } else { (0..BINS).map(|k| motion_stats::chi_square_quantile(nu, 1.0 - (k as f64 + 0.5) / BINS as f64) / nu).collect() };
    let zs: Vec<(f64, f64)> = (if shift { -20..=20 } else { 0..=0 }).map(|k| {
        let z = k as f64 / 4.0;
        (z, (-0.5 * z * z).exp())
    }).collect();
    let norm: f64 = zs.iter().map(|x| x.1).sum::<f64>() * bins as f64;
    let cap = MOST_TRAJECTORIES as f64;
    let nodes: Vec<(f64, f64, f64)> = ws.iter().flat_map(|&w| zs.iter().map(move |&(z, p)| (z, w, p))).collect();
    let counts: Vec<f64> = nodes.par_iter().map(|&(z, w, _)| drawn_count(looks, Some((drifts, z, w)), read_on, start).map_or(cap, |c| (c as f64).min(cap))).collect();
    let mean = nodes.iter().zip(&counts).map(|(x, c)| x.2 * c).sum::<f64>() / norm;
    Some((mean, point))
}

/// What the accounts read besides the outputs (skeleton-added): the model for its strict bounds, the selection's
/// A, the pilot's c.
pub(crate) struct Accounting<'a> {
    pub model: &'a Model,
    pub choice: Option<&'a Choice>,
    pub settled: Option<&'a Settled>,
}

/// The c of a look in the pilot's reading (zero before the pilot).
fn step_of(list: Option<&Vec<(Quantity, f64)>>, q: Quantity) -> f64 {
    list.and_then(|l| l.iter().find(|(x, _)| *x == q)).map_or(0.0, |(_, c)| *c)
}

/// The ledger of the outputs (and the analysis times' outputs) and every look's need of trajectories (spec §4,
/// `15_stats.md` §6), and the stop's verdict over the looks a trajectory count can bring within (room > 0). A quantity whose model error the selection did not measure is flagged `UNMEASURED`, never
/// booked as zero. Work: none counted beyond the estimates already paid for.
pub(crate) fn ledger(
    schedule: &Schedule,
    accounting: &Accounting,
    runs: &[(Trajectory, Outcome)],
    outputs: &[Outputs],
    analysis: &[Outputs],
    hbar_over_mass: f64,
) -> (Ledger, Vec<f64>, Verdict, Option<String>) {
    let scales = Scales::of(photon_k2(runs), schedule.context.trap_frequencies, hbar_over_mass);
    let n = runs.len().max(1);
    // The rates x̄ = X̄/end of the whole run (T and the push, `13_node.md` §4); X̄(t) per time below (`held_deviation`).
    let whole = runs.iter().fold((0.0, 0.0), |a, (_, o)| (a.0 + o.deviation.0, a.1 + o.deviation.1));
    let rate = (whole.0 / n as f64 / schedule.end, whole.1 / n as f64 / schedule.end);
    let fast_sum = runs.iter().fold((0.0, 0.0), |a, (_, o)| (a.0 + o.fast_account.0, a.1 + o.fast_account.1));
    let fast_parts = (fast_sum.0 / n as f64 / schedule.end, fast_sum.1 / n as f64 / schedule.end);
    let fast = fast_parts.0 + fast_parts.1;
    let kinetic = 0.5 * hbar_over_mass * accounting.model.reach().kappa_escape.powi(2);
    let dropped = &accounting.model.structure().dropped_bound;

    // Every (time, output?, quantity, estimate, target, slope, push, speed, uncounted) first.
    struct Pending {
        output: usize,
        t: f64,
        quantity: Quantity,
        estimate: motion_stats::Estimate,
        target: f64,
        strict: f64,
        parts: [(&'static str, f64); 4],
        step: f64,
    }
    let mut pending = Vec::new();
    for (k, o) in outputs.iter().enumerate() {
        if o.t == 0.0 {
            continue;
        }
        let push = o.push.map(|p| p.map_or(0.0, |e| e.value.abs()));
        let path = o.path.map(|p| p.unwrap_or(0.0));
        let strict = Strict { uncounted: o.uncounted, dropped: dropped.distance(o.t), deviation: held_deviation(runs, o.t), rate, lifted: held_lift(runs, o.t), kinetic, fast };
        for (q, e, target) in quantities(o, schedule.halves[k], &scales) {
            let slope = slope(outputs, k, q);
            let step = step_of(accounting.settled.and_then(|s| s.step_errors.get(k)), q);
            let parts = strict.parts(q, e.value, slope, push, path);
            pending.push(Pending { output: k, t: o.t, quantity: q, estimate: e, target, strict: strict.bound(q, e.value, slope, push, path), parts, step });
        }
    }
    for (i, o) in analysis.iter().enumerate() {
        let k = schedule.times.partition_point(|&t| t < o.t).min(schedule.times.len() - 1);
        let strict = Strict { uncounted: o.uncounted, dropped: dropped.distance(o.t), deviation: held_deviation(runs, o.t), rate, lifted: held_lift(runs, o.t), kinetic, fast };
        let path = o.path.map(|p| p.unwrap_or(0.0));
        for (q, e, target) in analysis_quantities(o, &scales) {
            let step = step_of(accounting.settled.and_then(|s| s.analysis_errors.get(i)), q);
            let parts = strict.parts(q, e.value, 0.0, [0.0; 3], path);
            pending.push(Pending { output: k, t: o.t, quantity: q, estimate: e, target, strict: strict.bound(q, e.value, 0.0, [0.0; 3], path), parts, step });
        }
    }
    let mut looks = Vec::with_capacity(pending.len());
    let mut chased = Vec::with_capacity(pending.len());
    let mut needs = vec![unseen_count()];
    let mut unmeasured: Vec<&'static str> = Vec::new();
    // The stage log's parts of the chased looks (only while it is on): (t, the model error measured, the strict terms, the need).
    let mut detail: Vec<(f64, Option<f64>, [(&'static str, f64); 4], Option<f64>)> = Vec::new();
    for p in pending {
        let measured = accounting.choice.and_then(|c| model_error(&c.at(p.t), p.quantity));
        if measured.is_none() && !unmeasured.contains(&kind(p.quantity)) {
            unmeasured.push(kind(p.quantity));
        }
        let a = measured.unwrap_or(0.0) + p.strict;
        let s = own_interval(&p.estimate);
        let room = p.target * p.target - a * a - p.step * p.step;
        if let Some(need) = need_of(n, &p.estimate, room).filter(|x| x.is_finite()) {
            needs.push(need);
        }
        let look = Look {
            output: p.output,
            quantity: p.quantity,
            account: Account { model: a, step: p.step, statistics: s, target: p.target },
            read: evidence(a, p.step, &p.estimate),
        };
        if room > 0.0 {
            chased.push(look);
            if motion_core::trace::on() {
                detail.push((p.t, measured, p.parts, need_of(n, &p.estimate, room)));
            }
        }
        looks.push(look);
    }
    // The stop's family: the looks trajectories can bring within (spec §4); one with A² + c² ≥ ε² is not chased, the
    // full ledger flags it.
    let family = Ledger::new(chased);
    let stop = family.stop();
    let tight = motion_core::trace::on().then(|| {
        let say = |i: usize, ratio: f64, least: f64| {
            let (l, (t, measured, parts, need)) = (&family.looks()[i], &detail[i]);
            let strict: Vec<String> = parts.iter().filter(|(name, _)| !name.is_empty()).map(|(name, x)| format!("{name} {x:.2e}")).collect();
            format!(
                "{:?} at {t} µs: {ratio:.3} of its target {:.2e} by the evidence (A {:.2e} = model {} + {}; c {:.2e}; S {:.2e}, at its least {least:.2e}; needs {})",
                l.quantity,
                l.account.target,
                l.account.model,
                measured.map_or("unmeasured".to_string(), |m| format!("{m:.2e}")),
                strict.join(" + "),
                l.account.step,
                l.account.statistics,
                need.map_or("none".to_string(), |x| format!("{x:.0}"))
            )
        };
        let worst_need = (0..detail.len()).filter(|&i| detail[i].3.is_some_and(f64::is_finite)).max_by(|&a, &b| detail[a].3.unwrap().total_cmp(&detail[b].3.unwrap()));
        let tight: Vec<String> = family.tightest(3).into_iter().map(|(i, r, s)| say(i, r, s)).collect();
        format!(
            "{} looks, {} chased: {:?}; tightest {}; the largest need {}",
            looks.len(),
            family.looks().len(),
            stop,
            tight.join("; "),
            worst_need.map_or("none".to_string(), |i| {
                format!("{:.0} trajectories, {:?} at {} µs", detail[i].3.unwrap(), family.looks()[i].quantity, detail[i].0)
            })
        )
    });
    let mut ledger = Ledger::new(looks);
    ledger.items = items(ledger.looks());
    ledger.items.extend(fast_items(fast_parts));
    if !unmeasured.is_empty() {
        // The quantities whose model error the selection did not measure (before the selection, every one): flagged,
        // their accounts without it (`18_solve.md` §7; the old engine's # The model).
        let flag = format!("{UNMEASURED}：{}（账里不含它们的模型误差）", unmeasured.join("、"));
        ledger.flagged = Some(match ledger.flagged.take() {
            Some(f) => format!("{f}；{flag}"),
            None => flag,
        });
    }
    (ledger, needs, stop, tight)
}

/// X̄(t) (`13_node.md` §4: the shown quantities move by X̄_pop(t)·|dO/dt|, the velocity by (X̄_pop + X̄_T)·|ā|; the
/// old engine's `deviation_at`, "X̄ the held atoms' mean ∫x dt to the time"): the mean of the runs' ∫x dt to t
/// (`Reading::deviation`) over the atoms held at t; zero where none is.
pub(crate) fn held_deviation(runs: &[(Trajectory, Outcome)], t: f64) -> (f64, f64) {
    let (mut sum, mut held) = ((0.0, 0.0), 0usize);
    for (_, o) in runs {
        if let Some(r) = reading_at(o, t).filter(|r| r.held) {
            sum = (sum.0 + r.deviation.0, sum.1 + r.deviation.1);
            held += 1;
        }
    }
    if held == 0 {
        (0.0, 0.0)
    } else {
        (sum.0 / held as f64, sum.1 / held as f64)
    }
}

/// The lift's tail on the shown rows at t (`Strict::lifted`): the held readings' `Reading::lifted` summed over the
/// counted trajectories -- those read at t, and those lost before it --, as the rows' estimator sums and counts them
/// (`observe::observation_at`); zero where none is counted.
pub(crate) fn held_lift(runs: &[(Trajectory, Outcome)], t: f64) -> f64 {
    let (mut sum, mut counted) = (0.0, 0usize);
    for (_, o) in runs {
        match reading_at(o, t) {
            Some(r) => {
                counted += 1;
                if r.held {
                    sum += r.lifted;
                }
            }
            None => counted += matches!(o.fate, Fate::Lost { t: lost } if lost <= t) as usize,
        }
    }
    if counted == 0 { 0.0 } else { sum / counted as f64 }
}

/// The fast part's items (the old engine's "optical" items, `Outcome::fast_account`): each T's relative error, only
/// on a model whose trajectories drew a fast part.
pub(crate) fn fast_items(parts: (f64, f64)) -> Vec<Item> {
    let mut v = Vec::new();
    if parts.0 > 0.0 {
        v.push(Item { label: "显式模型力噪声快部分：K_f 映射误差".into(), estimate: parts.0, action: "每步按映射 k 对 k+1 的相对差乘步长累计，对时间平均后按 x·T 计入温度的模型误差".into() });
    }
    if parts.1 > 0.0 {
        v.push(Item { label: "显式模型力噪声快部分：白噪声近似".into(), estimate: parts.1, action: "每步按 (ν/κ_F,min)² 乘步长累计，对时间平均后按 x·T 计入温度的模型误差".into() });
    }
    v
}

/// The ledger's items (the contract's `items`, shown as a table: 近似 | 估计误差 | 处理): each part of the accounts at
/// its largest share of its target over the looks.
pub(crate) fn items(looks: &[Look]) -> Vec<Item> {
    let most = |part: &dyn Fn(&Account) -> f64| looks.iter().map(|l| part(&l.account) / l.account.target).fold(0.0_f64, f64::max);
    vec![
        Item { label: "模型误差（选态实测，含严格界）".into(), estimate: most(&|a| a.model), action: "在路径上与精确折叠比较实测，换算到各读数，与严格界相加记账".into() },
        Item { label: "时间步长误差".into(), estimate: most(&|a| a.step), action: "先导以 τ 与 2τ 成对运行，两级差分读出，取远端".into() },
        Item { label: "统计误差".into(), estimate: most(&|a| a.statistics), action: "删一组刀切，按证据加轨迹直到在目标内或到上限".into() },
    ]
}

/// |dO/dt| of a quantity at the output k (`13_node.md` §4; the old engine's `deviation_at`, solve.rs l.5502–5511):
/// the difference of its neighbours' estimates over their span, one-sided at the last output. Not the larger of the
/// two one-sided differences: each takes the whole noise of two estimates over one interval, and the larger of two
/// such reads the noise, not the slope -- PGC3D's rows at 176 trajectories booked X̄_pop·|dO/dt| up to 0.036 of a
/// 0.05 target on it, and the product doubled to 352 where the old engine stopped at 176 (AUDIT2_FINAL).
fn slope(outputs: &[Outputs], k: usize, q: Quantity) -> f64 {
    let value = |o: &Outputs| match q {
        Quantity::Row(s) => o.rows.get(s).map(|e| e.value),
        Quantity::Loss => Some(o.loss.value),
        _ => None,
    };
    let (a, b) = (k.saturating_sub(1), (k + 1).min(outputs.len().saturating_sub(1)));
    match (outputs.get(a), outputs.get(b)) {
        (Some(x), Some(y)) if y.t > x.t => match (value(x), value(y)) {
            (Some(u), Some(v)) => ((v - u) / (y.t - x.t)).abs(),
            _ => 0.0,
        },
        _ => 0.0,
    }
}

/// A checkpoint in a stage that runs trajectories (spec §6, `checkpoint.rs`): where one falls due, the result of the
/// runs so far -- the model's A and the pilot's c where known -- through `Progress`. Work: the estimators', not
/// counted into any decision.
pub(crate) fn interim(
    runner: &Runner,
    accounting: &Accounting,
    assembly: &Assembly,
    runs: &[(Trajectory, Outcome)],
    tau: f64,
    progress: &mut Progress,
    outbox: &mut Outbox,
) {
    if !outbox.due() || runs.is_empty() {
        return;
    }
    let (outs, _) = outputs(runner.setup, runner.schedule, runs);
    let (ledger, _, _, _) = ledger(runner.schedule, accounting, runs, &outs, &[], runner.setup.hbar_over_mass);
    let solution = assemble(runner.setup, runner.schedule, assembly, runs, &outs, &ledger, tau);
    if let Some(s) = progress.next(solution, crate::observe::groups_of(runs)) {
        outbox.checkpoint(s, None);
    }
}

/// The product run to the stop (spec §4). Owner: "批次与停". Precondition: `settled` the pilot's, its run-level
/// trajectories counted first. Guarantee: stopped by the evidence or at `MOST_TRAJECTORIES`; a checkpoint between
/// batches. Work: the trajectories', counted.
pub(crate) fn product(
    runner: &Runner,
    model: &Model,
    settled: &Settled,
    choice: &Choice,
    assembly: &Assembly,
    outbox: &mut Outbox,
) -> Result<(Run, Work), String> {
    let setup = runner.setup;
    let schedule = runner.schedule;
    outbox.stage(Stage::Product { rung: settled.rung, tau: settled.tau });
    let tau = settled.tau;
    let accounting = Accounting { model, choice: Some(choice), settled: Some(settled) };
    let mut work = Work::default();
    let mut runs = settled.runs.clone();
    // `[time][run]`: the pilot's from its analysis, each new run's read at the analysis times as it runs.
    let mut at_analysis: Vec<Vec<Observation>> = settled.analysis_observations.clone();
    let mut next_group = settled.groups;
    let mut progress = Progress::default();
    let started = Instant::now();
    let pilot_n = runs.len();
    loop {
        let groups = crate::observe::groups_of(&runs);
        let (outs, w) = outputs(setup, schedule, &runs);
        work += w;
        let mut analysis = Vec::with_capacity(settled.analysis.len());
        for (i, &t) in settled.analysis.iter().enumerate() {
            let (o, w) = estimate(t, &at_analysis[i], groups, &schedule.context);
            work += w;
            analysis.push(o);
        }
        let (ledger, needs, stop, tight) = ledger(schedule, &accounting, &runs, &outs, &analysis, setup.hbar_over_mass);
        let stopped = stop == Verdict::Within || runs.len() as u64 >= MOST_TRAJECTORIES;
        let size = if stopped { 0 } else { batch_size(runs.len(), &needs) };
        motion_core::trace::line("product", || {
            let next = if size == 0 { "stopped".to_string() } else { format!("{size} more") };
            format!("{} trajectories ({} new): {next}; {}", runs.len(), runs.len() - pilot_n, tight.unwrap_or_default())
        });
        if size == 0 {
            return Ok((Run { runs, ledger, outputs: outs }, work));
        }
        // The checkpoint between two batches (spec §6), with the remaining time at the product's pace so far.
        let done = runs.len() - pilot_n;
        // The trajectories still to run: the largest need, no more than the cap.
        let need = needs.iter().copied().fold(0.0_f64, f64::max).min(MOST_TRAJECTORIES as f64);
        let remaining = (done > 0).then(|| started.elapsed().as_secs_f64() * 1e3 / done as f64 * (need - runs.len() as f64).max(size as f64));
        let solution = assemble(setup, schedule, assembly, &runs, &outs, &ledger, tau);
        if let Some(s) = progress.next(solution, groups) {
            outbox.checkpoint(s, remaining);
        }
        let numbers = numbers_of_groups(next_group, next_group + size / GROUP);
        next_group += size / GROUP;
        let start = runs.len();
        // Read at the analysis times; no state of a product trajectory is read later.
        work += runner.run_chunked(model, &numbers, tau, Ask { points: &settled.analysis, states: false }, &mut runs, &mut |done| {
            interim(runner, &accounting, assembly, done, tau, &mut progress, outbox)
        });
        for (i, &t) in settled.analysis.iter().enumerate() {
            at_analysis[i].extend(runs[start..].iter().map(|run| observation_at(run, t)));
        }
    }
}

#[cfg(test)]
mod tests;
