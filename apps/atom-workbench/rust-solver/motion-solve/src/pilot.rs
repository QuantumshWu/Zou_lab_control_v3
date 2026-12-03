//! The pilot and the step (spec `18_solve.md` §3; owner of "步长 τ、c" and of the judgement "步长",
//! `20_ownership.md` §1–§2).
//!
//! - **The first level** (plan l.418, K:230–233, K:264; AUDIT2_FINAL D8): where the scout's 11 pairs read clearly
//!   (beyond or within, `step_verdict`), predicted τ* = τ_top·(c_allowed/ĉ_top)^{1/2} taken onto the ladder -- a read is
//!   of c², so τ* = τ_top·ρ^{−1/4}, ρ the worst look's estimate --; where they do not, the ladder's first, from which
//!   the pilot reads its way down on 88 pairs as the old engine does (`first_rung`).
//! - **Pairs**: τ and 2τ, the same trajectory, the same Brownian path, the same thresholds, both read in the runs
//!   themselves at every candidate m·2τ₀ (`Runner::candidates`; `15_stats.md` §5) -- the readings are bystanders, so
//!   nothing is run again. The analysis times of the candidates' readings (`analysis_times`); per window between two
//!   neighbouring analysis times and per quantity (the loss, each shown row, the total T, each axis's velocity and
//!   push) the read of the step error's mean square over the window (`pair`; the old engine's `between`, AUDIT2_FINAL
//!   D7), e = `richardson`(θ_τ − θ_2τ, 2, `ORDER`) over its target, relative to `STEP_SHARE`².
//! - **The verdict** (`step_verdict`, the old engine's): beyond where some read is clearly beyond among the family;
//!   within where every read's estimate is within; else unclear. A third level 4τ, where it has been run, counts only
//!   where its own level is asymptotic: a look whose three levels refute the order statistically, on a look the order
//!   bears on (`refuted`, the old engine's `ordered` and `bears`), is not within.
//!   Beyond -- the next level; within -- settled; unclear -- the next level where some look's estimate lies clearly
//!   above its bound at one look (`unseeing`, the old engine's remedy: no pairs bring that look within), else by W,
//!   more trajectories (the groups doubled, at τ and 2τ) where that work is less than the next level's pair, else the
//!   next level.
//! - **The step by W ∝ N(τ)·w_µs(τ)**: N = max over the looks of n·(S/√(ε² − A² − c²))², S the look's interval at one look (`need_of`), A the
//!   selection's model error with its strict part, c the far end of the step error; a look with A² + c² ≥ ε² is not
//!   chased and sets no N; never below the unseen share's count on the shown quantities. w_µs read from the pilot's
//!   own τ runs. Among the levels read within, the least W; a finer level is read only where its W's lower end (c = 0,
//!   w_µs doubled) lies below the least W found.
//! - **`Settled`**: τ, c per output and quantity (the window's far end at the output's time), the analysis times and
//!   their c, the pilot trajectories; the pilot's run-level trajectories stay in the result, their readings at the
//!   outputs and the analysis times kept.
//! - **The recheck** (`lib.rs`): after the pilot, where `17_select.md` §6's condition holds, `recheck` on the pilot's
//!   run-level trajectories; failing, back to the selection with that P excluded, the stage Select sent.

use crate::looks::{analysis_quantities, model_error, need_of, quantile, quantities, relative_target, temperature_target, two_sided_tail, Scales};
use crate::checkpoint::Progress;
use crate::messages::{Outbox, Stage};
use crate::product::{interim, Accounting};
use crate::result::Assembly;
use crate::observe::{group_of, observation_at, outputs_of, photon_k2, Schedule};
use crate::runs::{numbers_of_groups, Ask, Runner};
use crate::scout::{work_per_us, Ladder, SCOUT_GROUPS};
use motion_core::units::{CONFIDENCE, MOST_TRAJECTORIES, ORDER, POPULATION_TARGET, STEP_SHARE};
use motion_core::units::rounding;
use motion_core::{trace, Work};
use motion_model::Model;
use motion_select::{Choice, Scouted};
use motion_stats::{
    analysis_times, estimate, estimate_leaves, jackknife, richardson, sidak, student_t_quantile, unseen, AnalysisReading, Estimate,
    Observation, Outputs, Quantity, Read, Verdict,
};
use motion_step::{Outcome, Trajectory};
use rayon::prelude::*;
use std::borrow::Borrow;
use std::collections::HashMap;
use std::f64::consts::PI;

/// The settled step (spec §3).
#[derive(Clone, Debug)]
pub struct Settled {
    /// τ (µs) and its rung.
    pub tau: f64,
    pub rung: usize,
    /// Per output its looks' step errors c (the quantity's unit; the far end of the reading), empty at t = 0.
    pub step_errors: Vec<Vec<(Quantity, f64)>>,
    /// The analysis times (µs) and their looks' c (the loss and the shown rows).
    pub analysis: Vec<f64>,
    pub analysis_errors: Vec<Vec<(Quantity, f64)>>,
    /// The run-level trajectories' observations at the analysis times, `[time][run]`.
    pub analysis_observations: Vec<Vec<Observation>>,
    /// The pilot's run-level trajectories and outcomes, kept in the result.
    pub runs: Vec<(Trajectory, Outcome)>,
    /// The groups the pilot ran.
    pub groups: usize,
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
    /// LIMIT-P (`ZLC_PILOT`): per look the pair above's read (2τ against 4τ, uncarried) where a third level was held.
    pub upper: Vec<Option<Read>>,
    /// LIMIT-P (`ZLC_PILOT`): the booking's far end F = max(x, 0) + t_b·se at the tail `Booking`; none: the
    /// product's far end at the family's Šidák tail, √max(x + t·se, 0) (bit for bit as before).
    pub booking: Option<Booking>,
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
    /// The far end of a look's step error as a share of its target: √(most(c²/b))·STEP_SHARE, at the family's
    /// Šidák tail (what the ledger books as c).
    pub fn step_share(&self, i: usize) -> f64 {
        let r = &self.reads[i];
        match self.booking {
            None => r.most(quantile(r.nu, self.reads.len())).max(0.0).sqrt() * STEP_SHARE,
            Some(_) => self.far(i).max(0.0).sqrt() * STEP_SHARE,
        }
    }
    /// LIMIT-P: a look's booked far end F = max(x, 0) + t_b(ν, m)·se, relative to the share's square (spec 4.2 item 1).
    pub fn far(&self, i: usize) -> f64 {
        let r = &self.reads[i];
        r.x.max(0.0) + self.booking.unwrap_or(Booking::Family).tail(r.nu, self.reads.len()) * r.se
    }
    /// LIMIT-P: `share_at` with each look's far end given (`far`, relative to the share's square): what a level would
    /// book on other reads of the same looks.
    pub fn share_with(&self, t: f64, q: Quantity, far: &[f64]) -> Option<f64> {
        let (first, last) = (self.times.first().copied()?, self.times.last().copied()?);
        let t = t.clamp(first, last);
        (0..self.looks.len())
            .filter(|&i| self.looks[i].quantity == q && self.looks[i].window[0] <= t && t <= self.looks[i].window[1])
            .map(|i| far[i].max(0.0).sqrt() * STEP_SHARE)
            .reduce(f64::max)
    }
    /// A quantity's step error at the time t as a share of its target there: the window holding t -- the larger of
    /// the two at an analysis time, the first window before the first time, the last after the last --; none where
    /// no window reads the quantity.
    pub fn share_at(&self, t: f64, q: Quantity) -> Option<f64> {
        let (first, last) = (self.times.first().copied()?, self.times.last().copied()?);
        let t = t.clamp(first, last);
        (0..self.looks.len()).filter(|&i| self.looks[i].quantity == q && self.looks[i].window[0] <= t && t <= self.looks[i].window[1]).map(|i| self.step_share(i)).reduce(f64::max)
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

/// CHECK8 §7 (the stage log's only): a level's runs by their fate -- held, lost, unresolved, failed -- with the median
/// and the latest end time of each that ended early.
fn fates(runs: &[&(Trajectory, Outcome)]) -> String {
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

/// What an unclear level does next (`step_verdict` unclear).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Course {
    /// More pairs: the groups doubled at τ and 2τ.
    Double,
    /// The next level down.
    Below,
    /// Neither: the ladder's foot and no room to double.
    End,
}

/// Whether some look's estimate lies clearly above its bound by itself (the old engine's `blind` and `asks`,
/// solve.rs l.1568–1594, its `Verdict::Unseeing` remedy l.3892–3897): its near end x − t·SE at one look at or above
/// the bound 1. Pairs make that look's far end fall towards its near end and no lower, so no number of them brings
/// it within and the level cannot settle; leaving it is the safe side -- the next level only costs time, it books no
/// less error -- so this is a choice of cost on each look's own interval, not a claim on the family (the family's
/// Šidák tail stays the verdict's, `step_verdict`).
pub(crate) fn unseeing(reads: &[Read]) -> bool {
    reads.iter().any(|r| r.x - quantile(r.nu, 1) * r.se >= 1.0)
}

/// The course of an unclear level (spec intro): the next level where some look is `unseeing`; else more pairs where
/// room is left to double them and their work `more` is less than the next level's pair `finer` (or there is no next
/// level); else the next level; else the end.
pub(crate) fn unclear_course(reads: &[Read], doubled: bool, more: f64, finer: f64, below: bool) -> Course {
    if below && unseeing(reads) {
        Course::Below
    } else if doubled && (more < finer || !below) {
        Course::Double
    } else if below {
        Course::Below
    } else {
        Course::End
    }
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
    match q {
        Quantity::Row(s) => o.rows.get(s).map(|e| e.value),
        Quantity::Loss => Some(o.loss.value),
        Quantity::Temperature => o.temperature_total.map(|e| e.value),
        Quantity::Push(a) => o.push[a].map(|e| e.value),
        Quantity::Velocity(a) => o.velocity[a].map(|e| e.value),
    }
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

/// A quantity's target at a time, of the run level's outputs `o` there (spec intro; `looks`): the population target
/// on the loss and the rows; T's δT, the velocity's and the push's relative targets with their floors -- the push's
/// over its window's half width `halves` there; none where the outputs do not read it.
fn target_of(o: &Outputs, q: Quantity, halves: [f64; 3], scales: &Scales) -> Option<f64> {
    match q {
        Quantity::Loss | Quantity::Row(_) => Some(POPULATION_TARGET),
        Quantity::Temperature => o.temperature_total.map(|t| temperature_target(t.value, scales.t_sc)),
        Quantity::Velocity(a) => o.velocity[a].map(|v| relative_target(v.value, scales.v_sc)),
        Quantity::Push(a) => o.push[a].map(|p| relative_target(p.value, scales.v_sc / halves[a])),
    }
}

/// The half widths of the windows a reading time takes (`Schedule::with_points`): an output's own, an analysis time's
/// (`analysis_windows`).
fn halves_at(schedule: &Schedule, t: f64) -> [f64; 3] {
    match schedule.times.iter().position(|&x| x == t) {
        Some(k) => schedule.halves[k],
        None => schedule.context.trap_frequencies.map(|w| (PI / w).min(t).min(schedule.end - t)),
    }
}

/// One time's levels: the run level's outputs and their leave-one-group-out values, the companion's alike.
struct Levels {
    fine: (Outputs, Vec<Outputs>),
    coarse: (Outputs, Vec<Outputs>),
}

/// The pair's read (spec intro; the old engine's `read_step`, solve.rs l.2239–2253, and estimate.rs `between`): both
/// levels read at every candidate (`Runner::candidates`, in the runs themselves); the analysis times of the candidates'
/// readings (`analysis_times`); per window between two neighbouring analysis times and per quantity (`stepped`) the
/// mean square of the step error e = `richardson`(Q(τ) − Q(2τ), 2, `ORDER`), each time's over its target there, by
/// the trapezoid over the window's two times: the groups' own values x_g = g·e − (g − 1)·e_(−g), the mean of their
/// products two by two (unbiased: no noise floor), its spread the jackknife of the same without each group; zero
/// where within its own rounding. A read x of that relative to STEP_SHARE², ν the groups less one. `coarsest` the
/// same trajectories at 4τ where run: a look whose three levels refute the order (`refuted`: the old engine's
/// statistical test, on the looks the order bears on) is not within. Returns the read and the run level's observations at the analysis times (`[time][run]`).
/// Work: the estimators'.
pub(crate) fn pair<R: Borrow<(Trajectory, Outcome)> + Sync>(
    hbar_over_mass: f64,
    schedule: &Schedule,
    candidates: &[f64],
    fine: &[R],
    coarse: &[R],
    coarsest: Option<&[R]>,
) -> (PairRead, Vec<Vec<Observation>>) {
    let mut labels: Vec<usize> = fine.iter().map(|run| group_of(run.borrow().0.start.trajectory)).collect();
    labels.sort_unstable();
    labels.dedup();
    let g = labels.len();
    let observe = |runs: &[R], t: f64| -> Vec<Observation> {
        runs.iter().map(|run| observation_at(run.borrow(), t)).map(|o| Observation { group: labels.binary_search(&o.group).expect("a run's group"), ..o }).collect()
    };
    let scales = Scales::of(photon_k2(fine), schedule.context.trap_frequencies, hbar_over_mass);
    let context = &schedule.context;
    let fl = |_: usize, t: f64| estimate_leaves(t, &observe(fine, t), g, context);
    let cl = |_: usize, t: f64| estimate_leaves(t, &observe(coarse, t), g, context);
    let ccl = |_: usize, t: f64| estimate_leaves(t, &observe(coarsest.expect("held"), t), g, context);
    let read = pair_core(schedule, candidates, g, &scales, &fl, &cl, coarsest.map(|_| &ccl as &(dyn Fn(usize, f64) -> (Outputs, Vec<Outputs>, Work) + Sync)));
    let observed = read.times.iter().map(|&t| observe(fine, t)).collect();
    (read, observed)
}

/// LIMIT-G round 9 (ZLC_STREAM): `pair` with each level read through `leaves(candidate index, t)` -- the runs'
/// observations or the groups' streamed sums alike.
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
            let unit = |k: usize| target_of(&levels[at[k]].fine.0, q, halves_at(schedule, times[k]), &scales).filter(|u| *u > 0.0);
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
    let worst = reads.iter().map(|r| r.x).fold(0.0_f64, f64::max);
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

/// W of a level read (spec intro): N(τ)·w_µs(τ)·L, N the largest of the outputs' looks' needs (`need_of`) within the
/// room the selection's A and the read's c leave (c = 0 for a finer level's lower end, `finer_bound`). Work: none
/// counted (a few per look).
#[allow(clippy::too_many_arguments)]
pub(crate) fn level_work(read: &PairRead, schedule: &Schedule, outputs: &[Outputs], scales: &Scales, choice: &Choice, n: usize, per_us: f64, finer_bound: bool) -> f64 {
    let mut need = unseen_count();
    for (k, o) in outputs.iter().enumerate().filter(|(_, o)| o.t > 0.0) {
        for (q, e, target) in quantities(o, schedule.halves[k], scales) {
            // W prices with the model error measured; a quantity the selection did not measure the ledger flags.
            let a = model_error(&choice.at(o.t), q).unwrap_or(0.0);
            let c = if finer_bound { 0.0 } else { read.share_at(o.t, q).unwrap_or(0.0) * target };
            if let Some(x) = need_of(n, &e, target * target - a * a - c * c) {
                need = need.max(x);
            }
        }
    }
    need * per_us * schedule.end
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

/// CHECK8 research: runs made before the pilot on its model, (τ's bits, run) (`ZLC_K8_SPA`; empty unless set).
pub(crate) static PREMADE: std::sync::Mutex<Vec<(u64, (Trajectory, Outcome))>> = std::sync::Mutex::new(Vec::new());

/// The pilot on the chosen model (spec §3). Owner: "步长 τ、c"; judgement "步长". Precondition: `choice` the
/// selection's; `scouted` the scout's readings (and, with P = G -- `is_g`, `model` the bought G --, its trajectories
/// that ran on this model, reused where they are at the same step). Guarantee: τ the least W among the clearly read levels; c per look. Work: the pairs' trajectories, counted.
pub(crate) fn pilot(runner: &Runner, model: &Model, is_g: bool, ladder: &Ladder, scouted: &Scouted, choice: &Choice, outbox: &mut Outbox) -> Result<(Settled, Work), String> {
    if std::env::var("ZLC_STREAM").is_ok() {
        return crate::study_stream::pilot_streamed(runner, model, is_g, ladder, scouted, choice, outbox);
    }
    let setup = runner.setup;
    let schedule = runner.schedule;
    let mut work = Work::default();
    // Runs already made on this model: (τ bits, number) -> run.
    let mut made: HashMap<(u64, u64), (Trajectory, Outcome)> = HashMap::new();
    // With P = G (`is_g`, `model` the bought G): the top-ups ran on it and are its own; the scout's ran before the
    // purchase, on the point fold, and are its own only where no tables were bought.
    if is_g {
        let scouted_n = scouted.companions.len();
        let scout_own = model.tables().is_none();
        for (i, run) in scouted.runs.iter().enumerate() {
            if i >= scouted_n {
                made.insert((scouted.tau_star.to_bits(), run.0.start.trajectory), run.clone());
            } else if scout_own {
                made.insert((scouted.tau.to_bits(), run.0.start.trajectory), run.clone());
            }
        }
        if scout_own {
            for (run, o) in scouted.runs.iter().zip(&scouted.companions) {
                made.insert(((2.0 * scouted.tau).to_bits(), run.0.start.trajectory), (run.0.clone(), o.clone()));
            }
        }
    }
    // CHECK8 research (`ZLC_K8_SPA` in the measurement entry, default empty): runs made before on this model at a
    // level's step, the same runs bit for bit as the level's own, taken as made.
    for (tb, run) in PREMADE.lock().unwrap().drain(..) {
        made.insert((tb, run.0.start.trajectory), run);
    }
    let assembly = Assembly { method: "先导中".into(), ..Assembly::default() };
    let accounting = Accounting { model, choice: Some(choice), settled: None };
    let mut progress = Progress::default();
    // Every level read at every candidate in its runs; the run level's states kept (the recheck's and the pricing's
    // readers), the companion's not.
    let candidates = runner.candidates();
    // A level's runs made where missing; the level read by reference into `made` below, never copied.
    let mut level_runs = |tau: f64, groups: usize, states: bool, work: &mut Work, made: &mut HashMap<(u64, u64), (Trajectory, Outcome)>, outbox: &mut Outbox| {
        let numbers = numbers_of_groups(0, groups);
        let missing: Vec<u64> = numbers.iter().copied().filter(|n| !made.contains_key(&(tau.to_bits(), *n))).collect();
        if !missing.is_empty() {
            let mut runs = Vec::new();
            *work += runner.run_chunked(model, &missing, tau, Ask { points: &candidates, states }, &mut runs, &mut |done| {
                interim(runner, &accounting, &assembly, done, tau, &mut progress, outbox)
            });
            for run in runs {
                made.insert((tau.to_bits(), run.0.start.trajectory), run);
            }
        }
    };

    let mut rung = first_rung(ladder, scouted.tau, &scouted.step_reads);
    let mut groups = SCOUT_GROUPS;
    let mut settled: Vec<(f64, Settled)> = Vec::new();
    // LIMIT-P (`ZLC_PILOT`, `decide`): the one decision; off, none of the below is read.
    let rule = decide::rule();
    let mut read_at: HashMap<u64, PairRead> = HashMap::new();
    let mut expect: Option<(decide::Way, Vec<(PairLook, f64)>)> = None;
    let mut counted: Vec<(f64, f64, usize, usize, usize)> = Vec::new();
    let mut stood_reads: Vec<PairRead> = Vec::new();
    loop {
        outbox.stage(Stage::Pilot { rung, tau: ladder.rungs[rung] });
        let tau = ladder.rungs[rung];
        let clock = trace::on().then(std::time::Instant::now);
        level_runs(tau, groups, true, &mut work, &mut made, outbox);
        level_runs(2.0 * tau, groups, false, &mut work, &mut made, outbox);
        let ran = clock.map(|c| c.elapsed().as_secs_f64());
        let numbers = numbers_of_groups(0, groups);
        let level = |tau: f64| -> Option<Vec<&(Trajectory, Outcome)>> { numbers.iter().map(|n| made.get(&(tau.to_bits(), *n))).collect() };
        let (fine, coarse) = (level(tau).expect("the level's runs"), level(2.0 * tau).expect("the companion's runs"));
        let coarsest = level(4.0 * tau);
        let read_from = clock.map(|c| c.elapsed().as_secs_f64());
        let (mut read, observed) = pair(setup.hbar_over_mass, schedule, &candidates, &fine, &coarse, coarsest.as_deref());
        read.booking = rule;
        // LIMIT-P part 3 (§12's check, research only: `ZLC_PILOT_DUMP=reads`): every look of every read, with the level
        // above's read of it from the same runs (2τ against 4τ), into the stage log; no result reads it.
        if std::env::var("ZLC_PILOT_DUMP").is_ok_and(|v| v.contains("reads")) {
            for (i, (l, r)) in read.looks.iter().zip(&read.reads).enumerate() {
                let up = read.upper.get(i).copied().flatten();
                trace::line("pilot", || {
                    format!(
                        "LIMITPR {rung} {groups} {:?} {} {} x {:e} se {:e} nu {} up {:e} {:e} {} refuted {}",
                        l.quantity,
                        l.window[0],
                        l.window[1],
                        r.x,
                        r.se,
                        r.nu,
                        up.map_or(f64::NAN, |u| u.x),
                        up.map_or(f64::NAN, |u| u.se),
                        up.map_or(f64::NAN, |u| u.nu),
                        read.not_asymptotic.get(i).copied().unwrap_or(false) as u8
                    )
                });
            }
        }
        trace::line("pilot", || {
            let since = |x: Option<f64>| clock.map_or(0.0, |c| c.elapsed().as_secs_f64()) - x.unwrap_or(0.0);
            let steps = |runs: &[&(Trajectory, Outcome)]| runs.iter().map(|(_, o)| o.steps).sum::<u64>();
            format!(
                "rung {rung} τ {tau} µs, {} pairs ({} groups), steps τ {} + 2τ {}{}: {:?}; {}; {}; {:.2} s (the runs {:.2} s, the read {:.2} s)",
                fine.len(),
                groups,
                steps(&fine),
                steps(&coarse),
                if coarsest.is_some() { ", 4τ held" } else { "" },
                read.verdict(),
                fates(&fine),
                worst_looks(&read),
                clock.map_or(0.0, |c| c.elapsed().as_secs_f64()),
                ran.unwrap_or(0.0),
                since(read_from)
            )
        });
        work += read.work;
        let per_us = work_per_us(&fine);
        let n = fine.len();
        if let Some(booking) = rule {
            let scales = Scales::of(photon_k2(&fine), schedule.context.trap_frequencies, setup.hbar_over_mass);
            let (outputs, w) = outputs_of(&setup.initial(), schedule, &fine);
            work += w;
            let analysis = read.times.clone();
            let analysis_outputs: Vec<Outputs> = analysis.iter().zip(&observed).map(|(&t, obs)| estimate(t, obs, groups, &schedule.context).0).collect();
            let kept = |t: f64| schedule.times.contains(&t) || analysis.contains(&t);
            let runs: Vec<(Trajectory, Outcome)> = fine
                .iter()
                .map(|&(t, o)| {
                    let readings = o.readings.iter().filter(|r| kept(r.t)).cloned().collect();
                    (t.clone(), Outcome { readings, checkpoints: o.checkpoints.clone(), fate: o.fate.clone(), walked: o.walked.clone(), ..*o })
                })
                .collect();
            // What the way taken last said this read would be, against what it is (the prediction's reader).
            if let Some((way, said)) = expect.take() {
                trace::line("pilot", || {
                    let mut pairs: Vec<(f64, f64, &PairLook)> =
                        said.iter().filter_map(|(l, p)| read.looks.iter().position(|x| x == l).map(|i| (*p, read.far(i), l))).collect();
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let said_most = pairs.iter().map(|p| p.0).fold(0.0_f64, f64::max);
                    let read_most = pairs.iter().map(|p| p.1).fold(0.0_f64, f64::max);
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
            let ledger_on = |far: &[f64]| -> motion_stats::Ledger {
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
                let analysis_errors = analysis_outputs
                    .iter()
                    .map(|o| analysis_quantities(o, &scales).into_iter().filter_map(|(q, _, target)| read.share_with(o.t, q, far).map(|c| (q, c * target))).collect())
                    .collect();
                let held = Settled { tau, rung, step_errors, analysis: Vec::new(), analysis_errors, analysis_observations: Vec::new(), runs: Vec::new(), groups };
                let accounting = Accounting { model, choice: Some(choice), settled: Some(&held) };
                crate::product::ledger(schedule, &accounting, &runs, &outputs, &analysis_outputs, setup.hbar_over_mass).0
            };
            let count = |far: &[f64], start: usize| -> Option<usize> { crate::product::stop_count(ledger_on(far).looks(), n, start) };
            // LIMIT-P part 3 (§11): standing's count in expectation over the reads' own distribution; each look's
            // estimate and how its target follows it, in the ledger's order (outputs after t = 0, then the analysis times).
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
                    all.extend(quantities(o, schedule.halves[k], &scales).into_iter().map(|(q, e, _)| Drift { value: e.value, aim: aim(q, Some(k)) }));
                }
                for o in &analysis_outputs {
                    all.extend(analysis_quantities(o, &scales).into_iter().map(|(q, e, _)| Drift { value: e.value, aim: aim(q, None) }));
                }
                all
            };
            let point = std::cell::Cell::new(None);
            // Research (§11.3, only with `ZLC_PILOT_DUMP`): the expectation with only the target's drift (the SE as
            // read) and with only the SE's spread (no drift), beside the whole; the stage log's, no decision reads them.
            let parts = std::cell::Cell::new(None);
            let dump = std::env::var("ZLC_PILOT_DUMP").is_ok();
            let stand = |far: &[f64], start: usize| -> Option<f64> {
                let ledger = ledger_on(far);
                let e = crate::product::expected_count(ledger.looks(), &drifts, n, start);
                point.set(e.map(|x| x.1));
                if dump {
                    let of = |shift, spread| crate::product::expected_count_of(ledger.looks(), &drifts, n, start, shift, spread).map_or(f64::NAN, |x| x.0);
                    parts.set(Some((of(true, false), of(false, true))));
                }
                e.map(|x| x.0)
            };
            let above: Vec<Option<Read>> = (0..read.reads.len())
                .map(|i| {
                    read.upper.get(i).copied().flatten().or_else(|| {
                        read_at.get(&(2.0 * tau).to_bits()).and_then(|r| r.looks.iter().position(|l| *l == read.looks[i]).map(|j| r.reads[j]))
                    })
                })
                .collect();
            let ahead = decide::ahead(&read, &above);
            let w_t = per_us * schedule.end;
            let w_2t = work_per_us(&coarse) * schedule.end;
            let w_h = if w_2t > 0.0 { w_t * w_t / w_2t } else { 2.0 * w_t };
            let next = ladder.below(rung);
            let doubled = (2 * groups * motion_core::units::GROUP) as u64 <= MOST_TRAJECTORIES;
            let stood = settled.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
            let refused = read.not_asymptotic.iter().any(|&b| b);
            let priced = decide::price(&ahead, n, [w_t, w_2t, w_h], stood, !refused, doubled, next.is_some(), &count, &stand);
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
                let most = |v: &[f64]| v.iter().copied().fold(0.0_f64, f64::max);
                let c = |x: Option<f64>| x.map_or("none".to_string(), |x| format!("{x:.0}"));
                format!(
                    "rung {rung}: {booking:?} tail, {n} pairs{}: R_S {:.3e} (here N {}, on the read {}), R_D {:.3e} (N {}), R_F {:.3e} (N {}); w tau {w_t:.3e} 2tau {w_2t:.3e} tau/2 {w_h:.3e}; the largest F {:.3} F_D {:.3} F_F {:.3}; the worst look {look}: {}",
                    if refused { ", order refuted" } else { "" },
                    priced.prices[0],
                    c(priced.counts[0]),
                    point.get().map_or("none".to_string(), |x: usize| x.to_string())
                        + &parts.get().map_or(String::new(), |(a, b): (f64, f64)| format!(", drift only {a:.0}, spread only {b:.0}")),
                    priced.prices[1],
                    c(priced.counts[1]),
                    priced.prices[2],
                    c(priced.counts[2]),
                    most(&ahead.now),
                    most(&ahead.double),
                    most(&ahead.finer),
                    priced.way.map_or("the end".to_string(), |w| format!("{w:?}"))
                )
            });
            if let Some(c) = priced.counts[0] {
                let here = (c - n as f64).max(0.0) * w_t;
                let step_errors = step_errors_at(&read, schedule, &outputs, &scales);
                let analysis_errors = analysis_outputs
                    .iter()
                    .map(|o| analysis_quantities(o, &scales).into_iter().filter_map(|(q, _, target)| read.share_at(o.t, q).map(|c| (q, c * target))).collect())
                    .collect();
                counted.push((here, c, point.get().unwrap_or(0), rung, n));
                stood_reads.push(read.clone());
                settled.push((here, Settled { tau, rung, step_errors, analysis, analysis_errors, analysis_observations: observed, runs, groups }));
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
            continue;
        }
        match read.verdict() {
            Verdict::Beyond => match ladder.below(rung) {
                Some(next) => {
                    trace::line("pilot", || format!("rung {rung}: beyond, the next level {next}"));
                    rung = next
                }
                None => {
                    trace::line("pilot", || format!("rung {rung}: beyond at the ladder's foot, no level settled below"));
                    break;
                }
            },
            Verdict::Unclear => {
                let next = ladder.below(rung);
                let doubled = (2 * groups * motion_core::units::GROUP) as u64 <= MOST_TRAJECTORIES;
                let more = n as f64 * (per_us + work_per_us(&coarse)) * schedule.end;
                let finer = n as f64 * 2.0 * per_us * schedule.end;
                let course = unclear_course(&read.reads, doubled, more, finer, next.is_some());
                trace::line("pilot", || match course {
                    Course::Double => format!("rung {rung}: unclear, pairs doubled to {} (their work {more:.3e} against the next level's pair {finer:.3e})", 2 * n),
                    Course::Below if unseeing(&read.reads) => format!("rung {rung}: unclear, a look beyond at one look -- no pairs bring it within: the next level"),
                    Course::Below => format!("rung {rung}: unclear, the next level (pairs' work {more:.3e} not less than its pair {finer:.3e}, or no room to double)"),
                    Course::End => format!("rung {rung}: unclear at the ladder's foot, no room to double"),
                });
                match course {
                    Course::Double => groups *= 2,
                    Course::Below => rung = next.expect("a rung below"),
                    Course::End => break,
                }
            }
            Verdict::Within => {
                let scales = Scales::of(photon_k2(&fine), schedule.context.trap_frequencies, setup.hbar_over_mass);
                let (outputs, w) = outputs_of(&setup.initial(), schedule, &fine);
                work += w;
                let w = level_work(&read, schedule, &outputs, &scales, choice, n, per_us, false);
                let step_errors = step_errors_at(&read, schedule, &outputs, &scales);
                let analysis = read.times.clone();
                let analysis_errors = analysis
                    .iter()
                    .zip(&observed)
                    .map(|(&t, obs)| {
                        let (o, _) = estimate(t, obs, groups, &schedule.context);
                        analysis_quantities(&o, &scales).into_iter().filter_map(|(q, _, target)| read.share_at(t, q).map(|c| (q, c * target))).collect()
                    })
                    .collect();
                // The run level's readings the result and the product read: the outputs' and the analysis times'.
                let kept = |t: f64| schedule.times.contains(&t) || analysis.contains(&t);
                let runs = fine
                    .iter()
                    .map(|&(t, o)| {
                        let readings = o.readings.iter().filter(|r| kept(r.t)).cloned().collect();
                        (t.clone(), Outcome { readings, checkpoints: o.checkpoints.clone(), fate: o.fate.clone(), walked: o.walked.clone(), ..*o })
                    })
                    .collect();
                settled.push((w, Settled { tau, rung, step_errors, analysis, analysis_errors, analysis_observations: observed, runs, groups }));
                let least = settled.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
                let finer_lower = level_work(&read, schedule, &outputs, &scales, choice, n, 2.0 * per_us, true);
                let below = ladder.below(rung).filter(|_| finer_lower < least);
                trace::line("pilot", || match below {
                    Some(next) => format!("rung {rung}: within, W {w:.3e}; the next level {next}'s W at the least {finer_lower:.3e} below the least W {least:.3e}: read it"),
                    None => format!("rung {rung}: within, W {w:.3e}; the least W {least:.3e}, the next level's at the least {finer_lower:.3e}: settled"),
                });
                match below {
                    Some(next) => rung = next,
                    None => break,
                }
            }
        }
    }
    if rule.is_some() {
        let least = counted.iter().min_by(|a, b| a.0.total_cmp(&b.0)).copied();
        trace::line("pilot", || match least {
            Some((r, c, p, at, n)) => format!("stood at rung {at} on {n} pairs: R {r:.3e}, the product's count {c:.0} in expectation ({p} on the read)"),
            None => "no level read may stand".to_string(),
        });
        // LIMIT-P's coverage check (`ZLC_PILOT_DUMP`, research only): the stood level's looks, each far end at both tails.
        let least = (0..counted.len()).min_by(|&a, &b| counted[a].0.total_cmp(&counted[b].0));
        if let (Some(i), true) = (least, std::env::var("ZLC_PILOT_DUMP").is_ok()) {
            let read = &stood_reads[i];
            let m = read.reads.len();
            // LIMIT-P part 3 (§13, the velocity's and the push's coverage): their targets and estimates per output time.
            let runs = &settled[i].1.runs;
            let scales = Scales::of(photon_k2(runs), schedule.context.trap_frequencies, setup.hbar_over_mass);
            let (outputs, _) = outputs_of(&setup.initial(), schedule, runs);
            for (k, o) in outputs.iter().enumerate() {
                for (q, e, target) in quantities(o, schedule.halves[k], &scales) {
                    if matches!(q, Quantity::Velocity(_) | Quantity::Push(_)) {
                        trace::line("pilot", || format!("LIMITPT {} {q:?} target {target:e} value {:e}", o.t, e.value));
                    }
                }
            }
            for (l, r) in read.looks.iter().zip(&read.reads) {
                trace::line("pilot", || {
                    format!(
                        "LIMITPD {:?} {} {} x {:e} se {:e} nu {} fam {:e} one {:e}",
                        l.quantity,
                        l.window[0],
                        l.window[1],
                        r.x,
                        r.se,
                        r.nu,
                        r.x.max(0.0) + Booking::Family.tail(r.nu, m) * r.se,
                        r.x.max(0.0) + Booking::One.tail(r.nu, m) * r.se
                    )
                });
            }
        }
    }
    let best = settled.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).map(|s| s.1);
    match best {
        Some(s) => Ok((s, work)),
        None => Err(format!("先导在梯子底（{} 步）仍读不出在目标内的步长误差", motion_core::units::MOST_STEPS)),
    }
}

mod decide;
pub(crate) use decide::Booking;

#[cfg(test)]
mod tests;
