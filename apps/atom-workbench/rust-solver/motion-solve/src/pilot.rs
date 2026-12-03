//! The pilot and the step (FINAL_8state_pipeline §2.4; spec `18_solve.md` §3; owner of "步长 τ、c" and of the
//! judgement "步长", `20_ownership.md` §1–§2).
//!
//! - **The first level** (plan l.418, K:230–233, K:264; AUDIT2_FINAL D8): where the scout's 11 pairs read clearly
//!   (beyond or within, `step_verdict`), predicted τ* = τ_top·(c_allowed/ĉ_top)^{1/2} taken onto the ladder -- a read is
//!   of c², so τ* = τ_top·ρ^{−1/4}, ρ the worst look's estimate --; where they do not, the ladder's first (`first_rung`).
//! - **Pairs**: τ and 2τ, the same trajectory, the same Brownian path, both read at the outputs alone (FINAL §2.5: a
//!   reading is a bystander on the step's path, so an output inside a step reads the same trajectory; the pair reads
//!   the step error of what is shown). The analysis times among the outputs (`analysis_times`: those between which
//!   the readings lie on a line within their noise are skipped); per window between two neighbouring analysis
//!   times and per quantity (the loss, each shown row, the total T, each axis's velocity and push) the read of the step
//!   error's mean square over the window (`pair`; the old engine's `between`, AUDIT2_FINAL D7),
//!   e = `richardson`(θ_τ − θ_2τ, 2, `ORDER`) over its target, relative to `STEP_SHARE`². A third level 4τ, where it
//!   has been run, refutes the order on a look whose three levels disagree with it (`refuted`).
//! - **One decision a read** (`decide`): stand, double this level's pairs, or read the next level, each priced as the
//!   work from now on plus the product's after it; the booking's far end F = max(x, 0) + t·se at one look's tail
//!   (`PairRead::far`). Among the levels that may stand, the least price stands.
//! - **No refusal** (FINAL §2.6): where no level read may stand -- the ladder's bottom or the trajectory cap reached
//!   first --, the level read whose largest step error is the least is taken, flagged (`Settled::short`).
//! - **The held share**: T's, the velocity's and the push's step errors are read against their targets over the held
//!   share 1 − L of the run level (`looks::target`), as the ledger books them.
//! - **The model error** (FINAL §2.6–§2.7; `model_error.rs`): read on the first level's own trajectories (their
//!   paths kept by its tally), its first group before any decision; every price after it books the rows' A; more
//!   groups where the first level's ledger, then the stood level's, prices them worth their work.
//! - **`Settled`**: τ, c per output and quantity (the window's far end at the output's time), the run level's tally;
//!   the pilot's run-level trajectories stay in the result.

use motion_core::larger;
use motion_core::smaller;
use crate::looks::{estimate_of, quantile, quantities, target, two_sided_tail, ModelAccount, Scales};
use crate::checkpoint::Progress;
use crate::messages::{Outbox, Stage};
use crate::model_error::Reading;
use crate::product::{interim, Accounting};
use crate::result::Assembly;
use crate::observe::{photon_k2, Schedule};
use crate::runs::{numbers_of_groups, Runner};
use crate::tally::Tally;
use crate::scout::{work_per_us, Ladder, Scouted, SCOUT_GROUPS};
use motion_core::units::{CONFIDENCE, MOST_TRAJECTORIES, ORDER, POPULATION_TARGET, STEP_SHARE};
use motion_core::units::rounding;
use motion_core::{trace, Work};
use motion_model::Model;
use motion_stats::{analysis_times, jackknife, richardson, sidak, student_t_quantile, unseen, AnalysisReading, Estimate, Outputs, Quantity, Read, Verdict};
use motion_step::{Outcome, Trajectory};
use rayon::prelude::*;
use std::collections::HashMap;

/// The settled step (spec §3).
#[derive(Clone, Debug)]
pub struct Settled {
    /// τ (µs) and its rung.
    pub tau: f64,
    pub rung: usize,
    /// Per output its looks' step errors c (the quantity's unit; the far end of the reading), empty at t = 0.
    pub step_errors: Vec<Vec<(Quantity, f64)>>,
    /// The run level's tally (its trajectories kept in the result).
    pub(crate) tally: Tally,
    /// The groups the pilot ran.
    pub groups: usize,
    /// No level read may stand: this one has the least step error, not within its targets (flagged in the ledger).
    pub short: bool,
}

/// One look of a pair (spec intro): a quantity on a window between two neighbouring analysis times.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PairLook {
    pub window: [f64; 2],
    pub quantity: Quantity,
}

/// What a pair read (spec intro).
#[derive(Clone, Debug, Default)]
pub(crate) struct PairRead {
    pub looks: Vec<PairLook>,
    /// Per look its read of the step error's mean square over its window, relative to its share's square
    /// (`STEP_SHARE`·target)² -- each time's error over its own target there.
    pub reads: Vec<Read>,
    /// Per look whether a third level read it not asymptotic at a time of its window.
    pub not_asymptotic: Vec<bool>,
    /// The analysis times the windows lie between.
    pub times: Vec<f64>,
    pub work: Work,
    /// Per look the pair above's read (2τ against 4τ, uncarried) where a third level was held.
    pub upper: Vec<Option<Read>>,
}

impl PairRead {
    /// The family's verdict (`step_verdict`); within, but some look's three levels not asymptotic: unclear. Work: per
    /// look a `judge`.
    pub fn verdict(&self) -> Verdict {
        let v = step_verdict(&self.reads);
        if v == Verdict::Within && self.not_asymptotic.iter().any(|&b| b) {
            Verdict::Unclear
        } else {
            v
        }
    }
    /// The far end of a look's step error as a share of its target: √F·STEP_SHARE (what the ledger books as c).
    pub fn step_share(&self, i: usize) -> f64 {
        self.far(i).max(0.0).sqrt() * STEP_SHARE
    }
    /// A look's booked far end F = max(x, 0) + t(ν)·se at one look's two-sided tail, relative to the share's square.
    pub fn far(&self, i: usize) -> f64 {
        let r = &self.reads[i];
        r.x.max(0.0) + quantile(r.nu, 1) * r.se
    }
    /// `share_at` with each look's far end given (`far`, relative to the share's square): what a level would book on
    /// other reads of the same looks.
    pub fn share_with(&self, t: f64, q: Quantity, far: &[f64]) -> Option<f64> {
        let (first, last) = (self.times.first().copied()?, self.times.last().copied()?);
        let t = t.clamp(first, last);
        (0..self.looks.len())
            .filter(|&i| self.looks[i].quantity == q && self.looks[i].window[0] <= t && t <= self.looks[i].window[1])
            .map(|i| far[i].max(0.0).sqrt() * STEP_SHARE)
            .reduce(larger)
    }
    /// A quantity's step error at the time t as a share of its target there: the window holding t -- the larger of
    /// the two at an analysis time, the first window before the first time, the last after the last --; none where
    /// no window reads the quantity.
    pub fn share_at(&self, t: f64, q: Quantity) -> Option<f64> {
        let (first, last) = (self.times.first().copied()?, self.times.last().copied()?);
        let t = t.clamp(first, last);
        (0..self.looks.len()).filter(|&i| self.looks[i].quantity == q && self.looks[i].window[0] <= t && t <= self.looks[i].window[1]).map(|i| self.step_share(i)).reduce(larger)
    }
}

/// The step's verdict on a family of reads (the old engine's, solve.rs l.1474–1476 `within`, l.1394–1397 `screen`,
/// l.1530–1546 `verdict`; AUDIT2_FINAL D7): beyond where some read is clearly beyond its bound among the family's
/// looks (its near end at the Šidák tail of the m reads above it); within where every read's estimate is within its
/// bound, as an adaptive integrator's local control takes its error estimate; else unclear. No read at all is
/// unclear: nothing seen.
pub(crate) fn step_verdict(reads: &[Read]) -> Verdict {
    if reads.is_empty() {
        return Verdict::Unclear;
    }
    let among = sidak(two_sided_tail(), reads.len());
    if reads.iter().any(|r| r.judge(1.0, student_t_quantile(r.nu, 0.5 * among)) == Verdict::Beyond) {
        Verdict::Beyond
    } else if reads.iter().all(|r| r.x <= 1.0) {
        Verdict::Within
    } else {
        Verdict::Unclear
    }
}

/// A level's step attempts its scheme refused (`Outcome::refused`; each such step halved and taken again). Counted and
/// reported, never judged: no rule free of a constant ties them to the τ/2τ reading (the coordinator's ruling of
/// 2026-12-03), and the 8-state kernel refused none on the five scenes.
pub(crate) fn refused_steps(runs: &[(Trajectory, Outcome)]) -> u64 {
    runs.iter().map(|(_, o)| o.refused).sum()
}

/// The stage log's account of a level's runs by their fate -- held, lost, unresolved, failed -- with the median
/// and the latest end time of each that ended early.
fn fates(runs: &[(Trajectory, Outcome)]) -> String {
    use motion_step::Fate;
    let (mut held, mut ends) = (0usize, [Vec::new(), Vec::new(), Vec::new()]);
    for (_, o) in runs {
        match &o.fate {
            Fate::Held => held += 1,
            Fate::Lost { t } => ends[0].push(*t),
            Fate::Unresolved { t } => ends[1].push(*t),
            Fate::Failed { t, .. } => ends[2].push(*t),
        }
    }
    let of = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        if v.is_empty() { "0".to_string() } else { format!("{} (median {:.2}, latest {:.2} µs)", v.len(), v[v.len() / 2], v[v.len() - 1]) }
    };
    let [l, u, f] = &mut ends;
    format!("fates: held {held}, lost {}, unresolved {}, failed {}", of(l), of(u), of(f))
}

/// The stage log's account of a pair's read (`motion_core::trace`): the looks, those whose estimate is above the bound
/// and those whose near end at one look is, the refuted orders, and the worst three looks -- quantity, window,
/// estimate, SE, ν, and the near ends at the family's tail and at one look.
pub(crate) fn worst_looks(read: &PairRead) -> String {
    let m = read.reads.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| read.reads[b].x.total_cmp(&read.reads[a].x));
    let above = read.reads.iter().filter(|r| !(r.x <= 1.0)).count();
    let one = read.reads.iter().filter(|r| r.x - quantile(r.nu, 1) * r.se >= 1.0).count();
    let worst: Vec<String> = order
        .iter()
        .take(3)
        .map(|&i| {
            let (l, r) = (&read.looks[i], &read.reads[i]);
            format!(
                "{:?} [{:.1}, {:.1}] x {:.3} se {:.3} ν {} near {:.3} (family) {:.3} (one look)",
                l.quantity, l.window[0], l.window[1], r.x, r.se, r.nu, r.x - quantile(r.nu, m) * r.se, r.x - quantile(r.nu, 1) * r.se
            )
        })
        .collect();
    format!(
        "{m} looks, {above} above the bound, {one} beyond at one look, {} orders refuted; worst {}",
        read.not_asymptotic.iter().filter(|&&b| b).count(),
        worst.join("; ")
    )
}

/// What an analysis time reads of the outputs, in one fixed order (`15_stats.md` §5): the loss, the shown rows, each
/// lab axis's T.
pub(crate) fn analysed(o: &Outputs) -> Vec<Option<Estimate>> {
    let mut v: Vec<Option<Estimate>> = vec![Some(o.loss)];
    v.extend(o.rows.iter().map(|e| Some(*e)));
    v.extend(o.temperature.iter().copied());
    v
}

/// The estimate of a quantity in the outputs.
fn value_of(o: &Outputs, q: Quantity) -> Option<f64> {
    estimate_of(o, q).map(|e| e.value)
}

/// The quantities a pair reads the step error of, in one order (the old engine's `STEPPED`): the loss, every shown
/// row, the total T, and per lab axis the mean velocity and the push.
fn stepped(rows: usize) -> Vec<Quantity> {
    let mut q = vec![Quantity::Loss];
    q.extend((0..rows).map(Quantity::Row));
    q.push(Quantity::Temperature);
    q.extend((0..3).map(Quantity::Velocity));
    q.extend((0..3).map(Quantity::Push));
    q
}

/// The half widths of an output's windows.
fn halves_at(schedule: &Schedule, t: f64) -> [f64; 3] {
    schedule.halves[schedule.times.iter().position(|&x| x == t).expect("a reading time is an output")]
}

/// One time's levels: the run level's outputs and their leave-one-group-out values, the companion's alike.
struct Levels {
    fine: (Outputs, Vec<Outputs>),
    coarse: (Outputs, Vec<Outputs>),
}

/// The pair's read (spec intro; the old engine's `read_step`, solve.rs l.2239–2253, and estimate.rs `between`): both
/// levels read at every output after t = 0 (the candidates); the analysis times among them (`analysis_times`); per window between two neighbouring analysis times and per quantity (`stepped`) the
/// mean square of the step error e = `richardson`(Q(τ) − Q(2τ), 2, `ORDER`), each time's over its target there, by
/// the trapezoid over the window's two times: the groups' own values x_g = g·e − (g − 1)·e_(−g), the mean of their
/// products two by two (unbiased: no noise floor), its spread the jackknife of the same without each group; zero
/// where within its own rounding. A read x of that relative to STEP_SHARE², ν the groups less one. `coarsest` the
/// same trajectories at 4τ where run: a look whose three levels refute the order (`refuted`: the old engine's
/// statistical test, on the looks the order bears on) is not within. The levels read through their tallies (`Tally`,
/// the same groups). Work: the estimators'.
pub(crate) fn pair(hbar_over_mass: f64, schedule: &Schedule, fine: &Tally, coarse: &Tally, coarsest: Option<&Tally>) -> PairRead {
    let candidates = &schedule.stops;
    let g = fine.groups();
    let scales = Scales::of(photon_k2(&fine.runs), schedule.context.trap_frequencies, hbar_over_mass);
    let context = &schedule.context;
    let fl = |_: usize, t: f64| fine.leaves(t, context);
    let cl = |_: usize, t: f64| coarse.leaves(t, context);
    let ccl = |_: usize, t: f64| coarsest.expect("held").leaves(t, context);
    pair_core(schedule, candidates, g, &scales, &fl, &cl, coarsest.map(|_| &ccl as &(dyn Fn(usize, f64) -> (Outputs, Vec<Outputs>, Work) + Sync)))
}

/// `pair` with each level read through `leaves(candidate index, t)`.
pub(crate) fn pair_core(
    schedule: &Schedule,
    candidates: &[f64],
    g: usize,
    scales: &Scales,
    fine_leaves: &(dyn Fn(usize, f64) -> (Outputs, Vec<Outputs>, Work) + Sync),
    coarse_leaves: &(dyn Fn(usize, f64) -> (Outputs, Vec<Outputs>, Work) + Sync),
    coarsest: Option<&(dyn Fn(usize, f64) -> (Outputs, Vec<Outputs>, Work) + Sync)>,
) -> PairRead {
    let scales = scales;
    let mut work = Work::default();
    // Every candidate's levels, and its reading for the analysis times: the run level's loss, shown rows and each
    // axis's T, then each one's level error with its jackknife (`15_stats.md` §5).
    let unread = Estimate { value: 0.0, se: None, groups: 0 };
    // Each candidate by itself (its runs' observations, its two levels' estimates and leave-outs, its reading), on the
    // pool; gathered in the candidates' order and their work summed in it, as one thread would.
    let per: Vec<(Levels, AnalysisReading, Work)> = candidates
        .par_iter()
        .enumerate()
        .map(|(ci, &t)| {
            let (f, fl, w1) = fine_leaves(ci, t);
            let (c, cl, w2) = coarse_leaves(ci, t);
            let read_of = |o: &Outputs, i: usize| -> Option<f64> { analysed(o).get(i).copied().flatten().map(|e| e.value) };
            let mut values: Vec<Estimate> = analysed(&f).into_iter().map(|e| e.unwrap_or(unread)).collect();
            for i in 0..values.len() {
                let level = |a: &Outputs, b: &Outputs| Some(richardson(read_of(a, i)? - read_of(b, i)?, 2.0, ORDER as f64));
                let leave: Option<Vec<f64>> = fl.iter().zip(&cl).map(|(a, b)| level(a, b)).collect();
                values.push(match (level(&f, &c), leave) {
                    (Some(e), Some(leave)) if leave.len() >= 2 => Estimate { value: e, se: Some(jackknife(&leave)), groups: g },
                    _ => unread,
                });
            }
            (Levels { fine: (f, fl), coarse: (c, cl) }, AnalysisReading { t, values }, w1 + w2)
        })
        .collect();
    let mut levels: Vec<Levels> = Vec::with_capacity(candidates.len());
    let mut readings: Vec<AnalysisReading> = Vec::with_capacity(candidates.len());
    for (l, r, w) in per {
        work += w;
        readings.push(r);
        levels.push(l);
    }
    let times = analysis_times(&readings, schedule.window);
    let at: Vec<usize> = times.iter().map(|t| candidates.iter().position(|c| c == t).expect("an analysis time is a candidate")).collect();
    // The third level at the analysis times, with its leave-outs (the order's reads are of the same estimator).
    let third: Option<Vec<(Outputs, Vec<Outputs>)>> = coarsest.map(|leaves| {
        times
            .iter()
            .zip(&at)
            .map(|(&t, &ci)| {
                let (o, l, w) = leaves(ci, t);
                work += w;
                (o, l)
            })
            .collect()
    });
    let rows = levels.first().map_or(0, |l| l.fine.0.rows.len());
    let bound = STEP_SHARE * STEP_SHARE;
    let lift = 2_f64.powi(ORDER);
    let mut read = PairRead { times: times.clone(), ..PairRead::default() };
    // Per look its own read, and with a third level the pair above's (uncarried) and the two estimates' difference.
    let mut orders: Vec<Option<(Read, Read)>> = Vec::new();
    for wi in 1..times.len() {
        let (a, b) = (wi - 1, wi);
        for q in stepped(rows) {
            let unit = |k: usize| target(&levels[at[k]].fine.0, q, halves_at(schedule, times[k]), scales).filter(|u| *u > 0.0);
            let level = |x: &Outputs, y: &Outputs| -> Option<f64> { Some(richardson(value_of(x, q)? - value_of(y, q)?, 2.0, ORDER as f64)) };
            // e₁ of the pair (τ, 2τ); e(2τ) of the pair above (2τ, 4τ), uncarried; e₁ − e(2τ)/2^p, the order's.
            let own = window_read(&times, [a, b], g, &mut work, &|k: usize, leave: Option<usize>| {
                let l = &levels[at[k]];
                let (f, c) = match leave { None => (&l.fine.0, &l.coarse.0), Some(i) => (&l.fine.1[i], &l.coarse.1[i]) };
                Some(level(f, c)? / unit(k)?)
            });
            let Some(own) = own else { continue };
            let order = third.as_ref().and_then(|third| {
                let upper = window_read(&times, [a, b], g, &mut work, &|k: usize, leave: Option<usize>| {
                    let l = &levels[at[k]];
                    let (c, cc) = match leave { None => (&l.coarse.0, &third[k].0), Some(i) => (&l.coarse.1[i], &third[k].1[i]) };
                    Some(level(c, cc)? / unit(k)?)
                })?;
                let apart = window_read(&times, [a, b], g, &mut work, &|k: usize, leave: Option<usize>| {
                    let l = &levels[at[k]];
                    let (f, c, cc) = match leave { None => (&l.fine.0, &l.coarse.0, &third[k].0), Some(i) => (&l.fine.1[i], &l.coarse.1[i], &third[k].1[i]) };
                    Some((level(f, c)? - level(c, cc)? / lift) / unit(k)?)
                })?;
                Some((upper, apart))
            });
            read.looks.push(PairLook { window: [times[a], times[b]], quantity: q });
            read.reads.push(Read { x: own.x / bound, se: own.se / bound, nu: own.nu });
            orders.push(order.map(|(u, d)| (Read { x: u.x / bound, se: u.se / bound, nu: u.nu }, Read { x: d.x / bound, se: d.se / bound, nu: d.nu })));
        }
    }
    read.not_asymptotic = refuted(&read.reads, &orders);
    read.upper = orders.iter().map(|o| o.map(|(u, _)| u)).collect();
    read.work = work;
    read
}

/// A window's read of the mean square of a per-time value (the old engine's `mean_squares`, estimate.rs l.1500–1545):
/// `value(k, leave)` the value at the window's time k on all the groups (`leave` none) or without group i; by the
/// trapezoid over the window's two times, the groups' own values x_g = g·v − (g − 1)·v_(−g), the mean of their products
/// two by two (unbiased), its spread the jackknife of the same without each group; zero where within its own
/// rounding. None where no time reads it at every leave-out, or on fewer than two groups. Work: counted into `work`.
fn window_read(times: &[f64], [a, b]: [usize; 2], g: usize, work: &mut Work, value: &dyn Fn(usize, Option<usize>) -> Option<f64>) -> Option<Read> {
    let gf = g as f64;
    let (mut whole, mut without, mut weight, mut cancelled, mut read_times) = (0.0, vec![0.0; g], 0.0, 0.0, 0usize);
    for k in [a, b] {
        let Some(full) = value(k, None) else { continue };
        let Some(leave): Option<Vec<f64>> = (0..g).map(|i| value(k, Some(i))).collect() else { continue };
        let w = 0.5 * (times[b] - times[a]);
        let own: Vec<f64> = leave.iter().map(|x| gf * full - (gf - 1.0) * x).collect();
        let magnitude: f64 = leave.iter().map(|x| gf * full.abs() + (gf - 1.0) * x.abs()).sum();
        let (sum, squares) = own.iter().fold((0.0, 0.0), |(s, q2), x| (s + x, q2 + x * x));
        whole += w * (sum * sum - squares);
        for (o, x) in without.iter_mut().zip(&own) {
            *o += w * ((sum - x).powi(2) - (squares - x * x));
        }
        weight += w;
        cancelled += w * magnitude * magnitude;
        read_times += 1;
    }
    *work += Work((read_times * (4 * g + 20)) as f64);
    if weight == 0.0 || g < 2 {
        return None;
    }
    // An estimate within its own rounding is none: zero, as one whose values are all zero reads.
    let floor = 3.0 * rounding(g + read_times + 6) * cancelled;
    let rounded = |x: f64| if x.abs() <= floor { 0.0 } else { x };
    let value = rounded(whole) / (weight * gf * (gf - 1.0));
    let se = if g >= 3 {
        let left: Vec<f64> = without.iter().map(|w| rounded(*w) / (weight * (gf - 1.0) * (gf - 2.0))).collect();
        jackknife(&left)
    } else {
        f64::INFINITY
    };
    Some(Read { x: value, se, nu: (g - 1) as f64 })
}

/// Per look whether its three levels refute the order (the old engine's `ordered` and `bears`, estimate.rs
/// l.1442–1478, solve.rs l.1530–1546; AUDIT2_FINAL): the difference e₁ − e(2τ)/2^p of the rung's two estimates of its
/// own error read clearly above the estimate itself -- its near end above the own read's far end, both at the Šidák
/// tail of the looks that read --, on a look the order bears on: some pair's change d = (2^p − 1)·e not within the
/// step's share at one look's far end (where every change is within it, the rung's error is within it whatever the
/// order). `orders` per look the pair above's read and the difference's (none without a third level). Reads relative
/// to the share's square.
fn refuted(own: &[Read], orders: &[Option<(Read, Read)>]) -> Vec<bool> {
    let count = orders.iter().filter(|o| o.is_some()).count().max(1);
    let changes = (2_f64.powi(ORDER) - 1.0).powi(2);
    // The old engine's ends: the far end max(x, 0) + t·SE, the near end x − t·SE.
    let far = |r: &Read, looks: usize| r.x.max(0.0) + quantile(r.nu, looks) * r.se;
    let near = |r: &Read, looks: usize| r.x - quantile(r.nu, looks) * r.se;
    own.iter()
        .zip(orders)
        .map(|(own, order)| match order {
            Some((upper, apart)) => near(apart, count) > far(own, count) && [own, upper].iter().any(|r| !(changes * far(r, 1) <= 1.0)),
            None => false,
        })
        .collect()
}

/// τ* from a pair's reads (plan l.418, K:230–233): τ·ρ^{−1/4}, ρ the worst look's estimate of c²/c_allowed² (a read
/// is of c², c ∝ τ²); infinite where no look reads a step error.
pub(crate) fn predicted(tau: f64, reads: &[Read]) -> f64 {
    let worst = reads.iter().map(|r| r.x).fold(0.0_f64, larger);
    if worst > 0.0 {
        tau * worst.powf(-0.25)
    } else {
        f64::INFINITY
    }
}

/// The pilot's first rung from the scout's reads at τ (plan l.418 with K:232, K:264, AUDIT2_FINAL D8): where they
/// read clearly -- beyond or within (`step_verdict`) -- the rung τ* lands on (`predicted`); where they do not, the
/// ladder's first, from which the pilot reads its way down as the old engine does (solve.rs l.1299–1309).
pub(crate) fn first_rung(ladder: &Ladder, tau: f64, reads: &[Read]) -> usize {
    match step_verdict(reads) {
        Verdict::Unclear => ladder.first,
        _ => ladder.onto(predicted(tau, reads)).unwrap_or(ladder.first),
    }
}

/// The step errors c of the outputs (the quantity's unit; the far end of the reading), per output: each output's
/// quantities under a target at their share there (`PairRead::share_at`) times their target; empty at t = 0.
pub(crate) fn step_errors_at(read: &PairRead, schedule: &Schedule, outputs: &[Outputs], scales: &Scales) -> Vec<Vec<(Quantity, f64)>> {
    outputs
        .iter()
        .enumerate()
        .map(|(k, o)| {
            if o.t == 0.0 {
                return Vec::new();
            }
            quantities(o, schedule.halves[k], scales).into_iter().filter_map(|(q, _, target)| read.share_at(o.t, q).map(|c| (q, c * target))).collect()
        })
        .collect()
}

/// The trajectories no fewer than which the unseen share of a shown quantity is within its target: the least N with
/// z²/(N + z²) ≤ ε (`motion_stats::unseen` at n = 0).
pub(crate) fn unseen_count() -> f64 {
    let z2 = CONFIDENCE * CONFIDENCE;
    let mut n = (z2 * (1.0 - POPULATION_TARGET) / POPULATION_TARGET).ceil();
    while unseen(0, n as u64, CONFIDENCE) > POPULATION_TARGET {
        n += 1.0;
    }
    n
}

/// The pilot on G (spec §3). Owner: "步长 τ、c"; judgement "步长". Precondition: `model` the bought G; `scouted` the
/// scout's readings and trajectories (they ran on G before the purchase: reused where no tables were bought).
/// Guarantee: the stood level the least price among those read (`decide`); c per look; the rows' model error read on
/// the first level's trajectories (`model_error::read`), every later decision priced with it. Work: the pairs'
/// trajectories and the model error's reading, counted.
pub(crate) fn pilot(runner: &Runner, model: &Model, ladder: &Ladder, scouted: &Scouted, outbox: &mut Outbox) -> Result<(Settled, ModelAccount, Work), String> {
    let setup = runner.setup;
    let schedule = runner.schedule;
    let mut work = Work::default();
    // The rows' model error, read after the first level (FINAL §2.6, §2.7; `model_error::read`); unmeasured before.
    let errors = std::cell::RefCell::new(ModelAccount::default());
    // The scout's runs, reused where they are this model's own: they ran on G before the purchase, on the point fold,
    // so only where no tables were bought. (τ bits, number) -> run.
    let mut reusable: HashMap<(u64, u64), (Trajectory, Outcome)> = HashMap::new();
    if model.tables().is_none() {
        for run in &scouted.runs {
            reusable.insert((scouted.tau.to_bits(), run.0.start.trajectory), run.clone());
        }
        for (run, o) in scouted.runs.iter().zip(&scouted.companions) {
            reusable.insert(((2.0 * scouted.tau).to_bits(), run.0.start.trajectory), (run.0.clone(), o.clone()));
        }
    }
    let assembly = Assembly { method: "先导中".into(), ..Assembly::default() };
    let mut progress = Progress::default();
    // Each level's tally, by τ: its runs from the first group on, read as they end (`Tally::add`).
    let mut levels: HashMap<u64, Tally> = HashMap::new();
    let mut level_runs = |tau: f64, groups: usize, work: &mut Work, levels: &mut HashMap<u64, Tally>, outbox: &mut Outbox| {
        let tally = levels.entry(tau.to_bits()).or_insert_with(|| Tally::of_schedule(schedule, setup.initial()));
        let numbers: Vec<u64> = numbers_of_groups(0, groups).into_iter().skip(tally.runs.len()).collect();
        let (mut reused, mut missing) = (Vec::new(), Vec::new());
        for n in numbers {
            match reusable.remove(&(tau.to_bits(), n)) {
                Some(run) => reused.push(run),
                None => missing.push(n),
            }
        }
        // Each chunk with the reused runs before its last, in the numbers' order.
        let mut reused = reused.into_iter().peekable();
        *work += runner.run_chunked(model, &missing, tau, &mut |chunk| {
            let last = chunk.last().map_or(u64::MAX, |r| r.0.start.trajectory);
            let mut runs: Vec<(Trajectory, Outcome)> = std::iter::from_fn(|| reused.next_if(|r| r.0.start.trajectory < last)).collect();
            runs.extend(chunk);
            runs.sort_by_key(|r| r.0.start.trajectory);
            tally.add(runs);
            let account = errors.borrow();
            interim(runner, &Accounting { model, errors: Some(&account), settled: None }, &assembly, tally, tau, &mut progress, outbox)
        });
        tally.add(reused.collect());
    };

    let mut rung = first_rung(ladder, scouted.tau, &scouted.step_reads);
    let mut groups = SCOUT_GROUPS;
    // The first level's paths, for the model error's reading (FINAL §2.7: the trajectories the pilot runs anyway).
    levels.entry(ladder.rungs[rung].to_bits()).or_insert_with(|| Tally::of_schedule(schedule, setup.initial())).keep_paths();
    let mut unread = true;
    let mut reading: Option<Reading> = None;
    // The levels that may stand, each with its price (N − n)⁺·w.
    let mut settled: Vec<(f64, Settled)> = Vec::new();
    let mut read_at: HashMap<u64, PairRead> = HashMap::new();
    let mut expect: Option<(decide::Way, Vec<(PairLook, f64)>)> = None;
    let mut counted: Vec<(f64, f64, usize, usize, usize)> = Vec::new();
    // Before any level may stand, the level read with the least largest step error (the fallback, FINAL §2.6).
    let mut least_step: Option<(f64, Settled)> = None;
    loop {
        outbox.stage(Stage::Pilot { rung, tau: ladder.rungs[rung] });
        let tau = ladder.rungs[rung];
        let clock = trace::on().then(std::time::Instant::now);
        level_runs(tau, groups, &mut work, &mut levels, outbox);
        level_runs(2.0 * tau, groups, &mut work, &mut levels, outbox);
        let paths = if unread { levels.get_mut(&tau.to_bits()).map(Tally::take_paths) } else { None };
        let ran = clock.map(|c| c.elapsed().as_secs_f64());
        let n = groups * motion_core::units::GROUP;
        let (fine, coarse) = (&levels[&tau.to_bits()], &levels[&(2.0 * tau).to_bits()]);
        // The third level where it holds the same trajectories (a level above read on as many groups).
        let coarsest = levels.get(&(4.0 * tau).to_bits()).filter(|t| t.runs.len() == n);
        let read_from = clock.map(|c| c.elapsed().as_secs_f64());
        let read = pair(setup.hbar_over_mass, schedule, fine, coarse, coarsest);
        trace::line("pilot", || {
            let since = |x: Option<f64>| clock.map_or(0.0, |c| c.elapsed().as_secs_f64()) - x.unwrap_or(0.0);
            let steps = |runs: &[(Trajectory, Outcome)]| runs.iter().map(|(_, o)| o.steps).sum::<u64>();
            format!(
                "rung {rung} τ {tau} µs, {} pairs ({} groups), steps τ {} + 2τ {}{}: {:?}; {}; {}; {:.2} s (the runs {:.2} s, the read {:.2} s)",
                fine.runs.len(),
                groups,
                steps(&fine.runs),
                steps(&coarse.runs),
                if coarsest.is_some() { ", 4τ held" } else { "" },
                read.verdict(),
                fates(&fine.runs),
                worst_looks(&read),
                clock.map_or(0.0, |c| c.elapsed().as_secs_f64()),
                ran.unwrap_or(0.0),
                since(read_from)
            )
        });
        work += read.work;
        let per_us = work_per_us(&fine.runs);
        let scales = Scales::of(photon_k2(&fine.runs), schedule.context.trap_frequencies, setup.hbar_over_mass);
        let (outputs, w) = fine.outputs(schedule);
        work += w;
        // What the way taken last said this read would be, against what it is (the prediction's reader).
        if let Some((way, said)) = expect.take() {
            trace::line("pilot", || {
                let mut pairs: Vec<(f64, f64, &PairLook)> = said.iter().filter_map(|(l, p)| read.looks.iter().position(|x| x == l).map(|i| (*p, read.far(i), l))).collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
                let said_most = pairs.iter().map(|p| p.0).fold(0.0_f64, larger);
                let read_most = pairs.iter().map(|p| p.1).fold(0.0_f64, larger);
                let mut ratios: Vec<f64> = pairs.iter().filter(|p| p.0 >= 1.0).map(|p| p.1 / p.0).collect();
                ratios.sort_by(f64::total_cmp);
                let median = ratios.get(ratios.len() / 2).copied().unwrap_or(f64::NAN);
                let top: Vec<String> = pairs.iter().take(3).map(|(p, r, l)| format!("{:?} [{:.1}, {:.1}] {p:.3} -> {r:.3}", l.quantity, l.window[0], l.window[1])).collect();
                format!(
                    "rung {rung}: after {way:?}, the far end said against read: the largest {said_most:.3} -> {read_most:.3}; median read/said {median:.3} over {} looks said >= 1; {}",
                    ratios.len(),
                    top.join("; ")
                )
            });
        }
        // The ledger this level would book with each look's far end and the model's account given
        // (`PairRead::share_with`).
        let ledger_on = |far: &[f64], errors: &ModelAccount| -> motion_stats::Ledger {
            let step_errors = outputs
                .iter()
                .enumerate()
                .map(|(k, o)| {
                    if o.t == 0.0 {
                        return Vec::new();
                    }
                    quantities(o, schedule.halves[k], &scales).into_iter().filter_map(|(q, _, target)| read.share_with(o.t, q, far).map(|c| (q, c * target))).collect()
                })
                .collect();
            let held = Settled { tau, rung, step_errors, tally: Tally::default(), groups, short: false };
            let accounting = Accounting { model, errors: Some(errors), settled: Some(&held) };
            crate::product::ledger(schedule, &accounting, fine, &outputs, setup.hbar_over_mass).0
        };
        let count = |far: &[f64], start: usize| -> Option<usize> { crate::product::stop_count(ledger_on(far, &errors.borrow()).looks(), n, start) };
        // Standing's count in expectation over the reads' own distribution: each look's estimate and how its target
        // follows it, in the ledger's order (the outputs after t = 0).
        let drifts: Vec<crate::product::Drift> = {
            use crate::product::{Aim, Drift};
            let aim = |q: Quantity, k: Option<usize>| match q {
                Quantity::Temperature => Aim::Temperature(scales.t_sc),
                Quantity::Velocity(_) => Aim::Relative(scales.v_sc),
                Quantity::Push(a) => Aim::Relative(scales.v_sc / k.map_or(1.0, |k| schedule.halves[k][a])),
                _ => Aim::Fixed,
            };
            let mut all = Vec::new();
            for (k, o) in outputs.iter().enumerate() {
                if o.t == 0.0 {
                    continue;
                }
                all.extend(quantities(o, schedule.halves[k], &scales).into_iter().map(|(q, e, _)| Drift { value: e.value, aim: aim(q, Some(k)), held: 1.0 - o.loss.value }));
            }
            all
        };
        let point = std::cell::Cell::new(None);
        let stand = |far: &[f64], start: usize| -> Option<f64> {
            let e = crate::product::expected_count(ledger_on(far, &errors.borrow()).looks(), &drifts, n, start);
            point.set(e.map(|x| x.1));
            e.map(|x| x.0)
        };
        let above: Vec<Option<Read>> = (0..read.reads.len())
            .map(|i| read.upper.get(i).copied().flatten().or_else(|| read_at.get(&(2.0 * tau).to_bits()).and_then(|r| r.looks.iter().position(|l| *l == read.looks[i]).map(|j| r.reads[j]))))
            .collect();
        let ahead = decide::ahead(&read, &above);
        let w_t = per_us * schedule.end;
        let w_2t = work_per_us(&coarse.runs) * schedule.end;
        let w_h = if w_2t > 0.0 { w_t * w_t / w_2t } else { 2.0 * w_t };
        // After the first level: the rows' model error (FINAL §2.6), its groups priced on this level's ledger.
        if let Some(paths) = paths {
            unread = false;
            let clock = std::time::Instant::now();
            let duration = *setup.request.times_us.last().expect("a request's outputs");
            let (mut started, w) = Reading::start(setup, duration, model, paths, &schedule.times);
            work += w;
            let price = |account: &ModelAccount| crate::product::stop_count(ledger_on(&ahead.now, account).looks(), n, n);
            work += started.more(model, &price, w_t);
            let account = started.account();
            trace_reading("the first level", &started, &account, clock);
            *errors.borrow_mut() = account;
            reading = Some(started);
        }
        let next = ladder.below(rung);
        let doubled =(2 * groups * motion_core::units::GROUP) as u64 <= MOST_TRAJECTORIES;
        let stood = settled.iter().map(|s| s.0).fold(f64::INFINITY, smaller);
        let refused = read.not_asymptotic.iter().any(|&b| b);
        let refusals = refused_steps(&fine.runs);
        let standable = !refused;
        let priced = decide::price(&ahead, n, [w_t, w_2t, w_h], stood, standable, doubled, next.is_some(), &count, &stand);
        trace::line("pilot", || {
            let worst = (0..ahead.now.len()).max_by(|&a, &b| ahead.now[a].total_cmp(&ahead.now[b]));
            let look = worst.map_or("none".to_string(), |i| {
                let (l, r) = (&read.looks[i], &read.reads[i]);
                let up = above[i].map_or("none".to_string(), |u| format!("{:.3} se {:.3}", u.x, u.se));
                format!(
                    "{:?} [{:.1}, {:.1}] x {:.3} se {:.3} nu {} above {up} mu {:.3}: F {:.3}, F_D {:.3}, F_F {:.3}",
                    l.quantity,
                    l.window[0],
                    l.window[1],
                    r.x,
                    r.se,
                    r.nu,
                    decide::signal(r, above[i].as_ref().filter(|_| !read.not_asymptotic[i])),
                    ahead.now[i],
                    ahead.double[i],
                    ahead.finer[i]
                )
            });
            let most = |v: &[f64]| v.iter().copied().fold(0.0_f64, larger);
            let c = |x: Option<f64>| x.map_or("none".to_string(), |x| format!("{x:.0}"));
            // Where standing has no count: the look whose room is gone (A < ε, A² + c² ≥ ε²), else the cap.
            let blocked = if priced.counts[0].is_none() {
                let ledger = ledger_on(&ahead.now, &errors.borrow());
                let gone = ledger.looks().iter().filter(|l| l.account.model < l.account.target && !(crate::product::room_of(l) > 0.0)).max_by(|a, b| (a.account.step / a.account.target).total_cmp(&(b.account.step / b.account.target)));
                gone.map_or("; standing: no room-less look, the stop beyond the cap".to_string(), |l| {
                    format!("; standing: no room at {:?} output {} (A {:.3e}, c {:.3e}, ε {:.3e})", l.quantity, l.output, l.account.model, l.account.step, l.account.target)
                })
            } else {
                String::new()
            };
            format!(
                "rung {rung}: {n} pairs{}{}: R_S {:.3e} (here N {}, on the read {}), R_D {:.3e} (N {}), R_F {:.3e} (N {}); w tau {w_t:.3e} 2tau {w_2t:.3e} tau/2 {w_h:.3e}; the largest F {:.3} F_D {:.3} F_F {:.3}; the worst look {look}: {}",
                if refused { ", order refuted" } else { "" },
                if refusals > 0 { format!(", {refusals} steps refused and halved") } else { String::new() },
                priced.prices[0],
                c(priced.counts[0]),
                point.get().map_or("none".to_string(), |x: usize| x.to_string()),
                priced.prices[1],
                c(priced.counts[1]),
                priced.prices[2],
                c(priced.counts[2]),
                most(&ahead.now),
                most(&ahead.double),
                most(&ahead.finer),
                priced.way.map_or("the end".to_string(), |w| format!("{w:?}"))
            ) + &blocked
        });
        // The level's largest step error as a share of its target: what the fallback takes the least of.
        let largest = (0..read.reads.len()).map(|i| read.step_share(i)).fold(0.0, larger);
        if let Some(c) = priced.counts[0] {
            let here = (c - n as f64).max(0.0) * w_t;
            let step_errors = step_errors_at(&read, schedule, &outputs, &scales);
            counted.push((here, c, point.get().unwrap_or(0), rung, n));
            settled.push((here, Settled { tau, rung, step_errors, tally: fine.clone(), groups, short: false }));
        } else if settled.is_empty() && least_step.as_ref().is_none_or(|(l, _): &(f64, Settled)| largest.total_cmp(l).is_lt()) {
            let step_errors = step_errors_at(&read, schedule, &outputs, &scales);
            least_step = Some((largest, Settled { tau, rung, step_errors, tally: fine.clone(), groups, short: true }));
        }
        match priced.way {
            Some(decide::Way::Double) => {
                expect = Some((decide::Way::Double, read.looks.iter().cloned().zip(ahead.double.iter().copied()).collect()));
                read_at.insert(tau.to_bits(), read);
                groups *= 2;
            }
            Some(decide::Way::Finer) => {
                expect = Some((decide::Way::Finer, read.looks.iter().cloned().zip(ahead.finer.iter().copied()).collect()));
                read_at.insert(tau.to_bits(), read);
                rung = next.expect("a rung below");
            }
            Some(decide::Way::Stand) | None => break,
        }
    }
    let least = counted.iter().min_by(|a, b| a.0.total_cmp(&b.0)).copied();
    let best = settled.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).map(|s| s.1);
    let (chosen, largest) = match (best, least_step) {
        (Some(s), _) => (s, None),
        (None, Some((largest, s))) => (s, Some(largest)),
        (None, None) => unreachable!("the pilot reads one level at least"),
    };
    // Stood: the model error's reading goes on where the stood level's ledger prices another group (`Reading::more`).
    if let Some(mut more) = reading {
        let clock = std::time::Instant::now();
        let (outputs, w) = chosen.tally.outputs(schedule);
        work += w;
        let stood = chosen.tally.runs.len();
        let price = |account: &ModelAccount| {
            let accounting = Accounting { model, errors: Some(account), settled: Some(&chosen) };
            crate::product::stop_count(crate::product::ledger(schedule, &accounting, &chosen.tally, &outputs, setup.hbar_over_mass).0.looks(), stood, stood)
        };
        let groups = more.done().groups;
        work += more.more(model, &price, work_per_us(&chosen.tally.runs) * schedule.end);
        if more.done().groups > groups {
            let account = more.account();
            trace_reading("the stood level", &more, &account, clock);
            *errors.borrow_mut() = account;
        }
    }
    trace::line("pilot", || match (least, largest) {
        (Some((r, c, p, at, n)), _) => format!("stood at rung {at} on {n} pairs: R {r:.3e}, the product's count {c:.0} in expectation ({p} on the read)"),
        (None, largest) => format!("no level read may stand: rung {} on {} groups taken, its largest step error {:.3} of its target", chosen.rung, chosen.groups, largest.unwrap_or(f64::NAN)),
    });
    Ok((chosen, errors.into_inner(), work))
}

/// The model error's reading in the run's trace: where it stands after `at`.
fn trace_reading(at: &str, reading: &Reading, account: &ModelAccount, clock: std::time::Instant) {
    trace::line("model error", || {
        let done = reading.done();
        format!(
            "after {at}: {} groups, {} trajectories read ({} failed), {} points, the largest A {:.3} of its target; {:.2} s (F built in {:.2} s); flags: {}",
            done.groups,
            done.trajectories,
            done.failed,
            done.points,
            done.largest,
            clock.elapsed().as_secs_f64(),
            done.build_s,
            if account.flags.is_empty() { "none".to_string() } else { account.flags.join(" | ") }
        )
    });
}

mod decide;

#[cfg(test)]
mod tests;
