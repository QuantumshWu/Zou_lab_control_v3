//! The pilot and the step (FINAL_8state_pipeline §2.4; spec `18_solve.md` §3; owner of "步长 τ、c" and of the
//! judgement "步长", `20_ownership.md` §1–§2).
//!
//! - **The first level** (plan l.418, K:230–233, K:264; AUDIT2_FINAL D8): where the scout's 11 pairs read clearly
//!   (beyond or within, `step_verdict`), predicted τ* = τ_top·(c_allowed/ĉ_top)^{1/2} taken onto the ladder -- a read is
//!   of c², so τ* = τ_top·ρ^{−1/4}, ρ the worst look's estimate --; where they do not, the ladder's first (`first_rung`).
//! - **A pair outside the asymptotic range** (`outside`): a read is a size only where τ and 2τ both lie in the range
//!   where the error goes as τ^p. Two levels show one thing about that: the pair's own extrapolate of the loss,
//!   L_τ − (L_2τ − L_τ)/(2^p − 1), which is the loss itself in the range and so never below zero. Where it is below
//!   zero beyond the pairs' noise the companion lost atoms the expansion cannot hold: the companion is not a level of
//!   this run, and every read against it -- the held atoms' quantities are then read on another ensemble -- is
//!   unknown, not a size: the level may not stand on it, more pairs against the same companion change nothing, the
//!   next level is read (`decide::price`), and the read is not the next level's "level above". The scout's 11 pairs
//!   are read the same way: where they show it, the pilot's first level is the rung below the scout's, whose
//!   companion is the scout's own level. Where the loss is large the extrapolate cannot fall below zero (L_2τ > 4·L_τ
//!   is past every loss above a quarter), and a level's looks show it instead: a quantity under a target the level
//!   reads and the companion has no value of, the companion holding fewer atoms beyond the noise
//!   (`companion_lacks`; the 10 ms detuning scan at −22.7 MHz: the 2τ twins lost their atoms in about a millisecond
//!   and T stood unread at 2.49 µs) -- the same, no size. The pilot's levels only: the scout stands on nothing.
//! - **Pairs**: τ and 2τ, the same trajectory, the same Brownian path, both read at the outputs alone (FINAL §2.5: a
//!   reading is a bystander on the step's path, so an output inside a step reads the same trajectory; the pair reads
//!   the step error of what is shown). Per output after t = 0 and per quantity under a target (each shown row, the
//!   total T) one look (FINAL §2.6: "每个量、每个输出时刻"); the reported quantities (`looks::reported`: the loss,
//!   the groups' sums at the last output) read the same way beside them, for their accounts alone: the read of the step error's square
//!   at that output (`pair`), e = `richardson`(θ_τ − θ_2τ, 2, `ORDER`) over its target, relative to `STEP_SHARE`². A
//!   look the pair cannot read (a level without the quantity there, a value no number) has no c: the ledger shows it
//!   unread, never as zero. Where a level 4τ is held, its pair (2τ, 4τ) is read beside, for the prediction alone.
//! - **One decision a read** (`decide`): stand, double this level's pairs, or read the next level, each priced as the
//!   work from now on plus the product's after it; the booking's far end F = max(x, 0) + t·se at one look's tail
//!   (`PairRead::far`). Among the levels that may stand, the least price stands.
//! - **No refusal** (FINAL §2.6): where no level read may stand -- the ladder's bottom or the trajectory cap reached
//!   first --, the level read whose largest step error is the least is taken, flagged (`Settled::short`).
//! - **The held share**: T's step errors are read against its target over the held
//!   share 1 − L of the run level (`looks::target`), as the ledger books them.
//! - **T's range** (`looks::settled`): a T look the trap's depth settles at the run level -- nearly every atom lost,
//!   T's whole error bounded by max(T̂, T_max − T̂) within its target -- is read beside the reported quantities, for
//!   its account alone: no step is chosen on it, and a companion that lost its atoms lacks nothing the level needs.
//! - **The model error** (FINAL §2.6–§2.7; `model_error.rs`): booked only as read on trajectories of the result. F
//!   and the early signal are made before the first level, on the first group's starts; each level read gives the
//!   reading its own trajectories (their paths kept by its tally; another level's readings let go), its first group
//!   before the level's decision, which books the rows' A; more groups, and the rung of outputs read, as that level's
//!   ledger prices them worth their work. Once the pilot stands, the reading is on the stood level's trajectories (the product reuses them), and more
//!   groups where its ledger prices them.
//! - **`Settled`**: τ, c per output and quantity (the window's far end at the output's time), the run level's tally;
//!   the pilot's run-level trajectories stay in the result.

use motion_core::larger;
use motion_core::smaller;
use crate::looks::{estimate_of, group_value, quantile, quantities, target, two_sided_tail, ModelAccount, Scales};
use crate::checkpoint::Progress;
use crate::messages::{Outbox, Stage};
use crate::model_error::Reading;
use crate::product::{interim, Accounting};
use crate::result::Assembly;
use crate::observe::Schedule;
use crate::runs::{numbers_of_groups, Runner};
use crate::tally::Tally;
use crate::scout::{scout_groups, work_per_us, Ladder, Scouted};
use motion_core::units::{CONFIDENCE, MOST_TRAJECTORIES, ORDER, POPULATION_TARGET, STEP_SHARE};
use motion_core::units::rounding;
use motion_core::{trace, Work};
use motion_model::Model;
use motion_stats::{jackknife, richardson, sidak, student_t_quantile, unseen, Outputs, Quantity, Read, Verdict};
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

/// One look of a pair (spec intro): a quantity at an output.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PairLook {
    /// The output's time (µs).
    pub at: f64,
    pub quantity: Quantity,
}

/// What a pair read (spec intro).
#[derive(Clone, Debug, Default)]
pub(crate) struct PairRead {
    pub looks: Vec<PairLook>,
    /// Per look its read of the step error's square at its output, relative to its share's square
    /// (`STEP_SHARE`·target)².
    pub reads: Vec<Read>,
    pub work: Work,
    /// Per look the pair above's read (2τ against 4τ, uncarried) where a third level was held.
    pub upper: Vec<Option<Read>>,
    /// Per reported quantity at each output (`looks::reported`: the loss at every output, each group of rows' sum at
    /// the last), and per look its range settles at the level (`looks::settled`), in the outputs' order, its look and
    /// its read as a look's (relative to its share's square): in no verdict, price or count. Reader: `step_errors_at`.
    pub reported: Vec<(PairLook, Read)>,
    /// The looks under a target the companion lacks (`companion_lacks`): the run level reads them, the companion lost
    /// the atoms they stand on. Any makes the read no size (`sized`).
    pub lacking: usize,
    /// Each look's place by its (output time, quantity), made once on the first `position` (the looks are set when
    /// the read is made and never change after): a look found in a constant time, not by a search over every look --
    /// the ledgers the pilot prices find each of their looks here, and at 1001 outputs (40 000 looks) a search each
    /// cost a second per ledger.
    index: std::sync::OnceLock<HashMap<(u64, Quantity), usize>>,
}

impl PairRead {
    /// The family's verdict (`step_verdict`). Work: per look a `judge`.
    pub fn verdict(&self) -> Verdict {
        step_verdict(&self.reads)
    }
    /// The far end of a look's step error as a share of its target: √F·STEP_SHARE (what the ledger books as c); no
    /// number where the read is none.
    pub fn step_share(&self, i: usize) -> f64 {
        self.far(i).sqrt() * STEP_SHARE
    }
    /// A look's booked far end F = max(x, 0) + t(ν)·se at one look's two-sided tail, relative to the share's square; no
    /// number where x or se is none (never zero for it).
    pub fn far(&self, i: usize) -> f64 {
        far_of(&self.reads[i])
    }
    /// `share_at` with each look's far end given (`far`, relative to the share's square): what a level would book on
    /// other reads of the same looks.
    pub fn share_with(&self, t: f64, q: Quantity, far: &[f64]) -> Option<f64> {
        self.position(t, q).map(|i| far[i].sqrt() * STEP_SHARE)
    }
    /// A quantity's step error at the output t as a share of its target there; none where the pair has no look of it
    /// there (the ledger shows such a look unread).
    pub fn share_at(&self, t: f64, q: Quantity) -> Option<f64> {
        self.position(t, q).map(|i| self.step_share(i))
    }
    /// The place of the look of `q` at the output time t among `looks`, the first where two are alike; none where the
    /// pair has no such look.
    pub fn position(&self, t: f64, q: Quantity) -> Option<usize> {
        let index = self.index.get_or_init(|| {
            let mut index = HashMap::with_capacity(self.looks.len());
            for (i, l) in self.looks.iter().enumerate() {
                index.entry((l.at.to_bits(), l.quantity)).or_insert(i);
            }
            index
        });
        index.get(&(t.to_bits(), q)).copied()
    }
}

/// `PairRead::far` of a read.
fn far_of(r: &Read) -> f64 {
    if r.x.is_nan() || r.se.is_nan() {
        return f64::NAN;
    }
    r.x.max(0.0) + quantile(r.nu, 1) * r.se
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
/// and those whose near end at one look is, and the worst three looks -- quantity, output time, estimate, SE, ν, and
/// the near ends at the family's tail and at one look.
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
                "{:?} at {:.1} x {:.3} se {:.3} ν {} near {:.3} (family) {:.3} (one look)",
                l.quantity, l.at, r.x, r.se, r.nu, r.x - quantile(r.nu, m) * r.se, r.x - quantile(r.nu, 1) * r.se
            )
        })
        .collect();
    format!("{m} looks, {above} above the bound, {one} beyond at one look; worst {}", worst.join("; "))
}

/// The estimate of a quantity in the outputs; a group's (the g-th of `groups`) its rows' sum (`looks::group_value`).
fn value_of(o: &Outputs, q: Quantity, groups: &[Vec<usize>]) -> Option<f64> {
    match q {
        Quantity::Group(g) => group_value(o, groups.get(g)?),
        _ => estimate_of(o, q).map(|e| e.value),
    }
}

/// The quantities a pair reads the step error of for the step's choice, in one order (the old engine's `STEPPED`):
/// every shown row and the total T -- the quantities under a target (`looks::quantities`).
fn stepped(rows: usize) -> Vec<Quantity> {
    let mut q: Vec<Quantity> = (0..rows).map(Quantity::Row).collect();
    q.push(Quantity::Temperature);
    q
}

/// The pair's read (spec intro; the old engine's `read_step`, solve.rs l.2239–2253, and estimate.rs `between` at one
/// time): both levels read at every output after t = 0; per output and per quantity (`stepped`) the square of the
/// step error e = `richardson`(Q(τ) − Q(2τ), 2, `ORDER`) over its target there: the groups' own values
/// x_g = g·e − (g − 1)·e_(−g), the mean of their products two by two (unbiased: no noise floor), its spread the
/// jackknife of the same without each group; zero where within its own rounding. A read x of that relative to
/// STEP_SHARE², ν the groups less one. `coarsest` the same trajectories at 4τ where run: the pair above's read of the
/// same look, for the prediction (`decide::ahead`). The levels read through their tallies (`Tally`, the same groups).
/// Work: the estimators'.
pub(crate) fn pair(schedule: &Schedule, fine: &Tally, coarse: &Tally, coarsest: Option<&Tally>) -> PairRead {
    let g = fine.groups();
    let scales = schedule.scales;
    let context = &schedule.context;
    let fl = |t: f64| fine.leaves(t, context);
    let cl = |t: f64| coarse.leaves(t, context);
    let ccl = |t: f64| coarsest.expect("held").leaves(t, context);
    pair_core(schedule, g, &scales, &fl, &cl, coarsest.map(|_| &ccl as &(dyn Fn(f64) -> (Outputs, Vec<Outputs>, Work) + Sync)))
}

/// One output's levels and their leave-one-group-out values: the run level's, the companion's, the third's where held.
struct Levels {
    fine: (Outputs, Vec<Outputs>),
    coarse: (Outputs, Vec<Outputs>),
    coarsest: Option<(Outputs, Vec<Outputs>)>,
}

/// `pair` with each level read through `leaves(t)` at every output after t = 0 (`Schedule::stops`).
pub(crate) fn pair_core(
    schedule: &Schedule,
    g: usize,
    scales: &Scales,
    fine_leaves: &(dyn Fn(f64) -> (Outputs, Vec<Outputs>, Work) + Sync),
    coarse_leaves: &(dyn Fn(f64) -> (Outputs, Vec<Outputs>, Work) + Sync),
    coarsest: Option<&(dyn Fn(f64) -> (Outputs, Vec<Outputs>, Work) + Sync)>,
) -> PairRead {
    let stops = &schedule.stops;
    // Each output by itself (its runs' observations, its levels' estimates and leave-outs), on the pool; gathered in
    // the outputs' order and their work summed in it, as one thread would.
    let per: Vec<(Levels, Work)> = crate::threads::par(|| {
        stops
            .par_iter()
            .map(|&t| {
                let (f, fl, w1) = fine_leaves(t);
                let (c, cl, w2) = coarse_leaves(t);
                let (cc, w3) = match coarsest {
                    Some(leaves) => {
                        let (o, l, w) = leaves(t);
                        (Some((o, l)), w)
                    }
                    None => (None, Work::default()),
                };
                (Levels { fine: (f, fl), coarse: (c, cl), coarsest: cc }, w1 + w2 + w3)
            })
            .collect()
    });
    let mut work = Work::default();
    let mut levels: Vec<Levels> = Vec::with_capacity(stops.len());
    for (l, w) in per {
        work += w;
        levels.push(l);
    }
    let rows = levels.first().map_or(0, |l| l.fine.0.rows.len());
    let bound = STEP_SHARE * STEP_SHARE;
    let mut read = PairRead::default();
    // The reported quantities' reads (`looks::reported`) are not counted: they are none of the solve's own work,
    // which is the same whoever reads them.
    let mut uncounted = Work::default();
    let last = stops.len().checked_sub(1);
    for (k, &t) in stops.iter().enumerate() {
        let l = &levels[k];
        debug_assert!(schedule.times.contains(&t), "a stop is an output");
        let controlled = stepped(rows).into_iter().map(|q| (q, true));
        let reported = crate::looks::reported(Some(k) == last, schedule.groups.len()).into_iter().map(|q| (q, false));
        for (q, chosen_on) in controlled.chain(reported) {
            let Some(unit) = target(&l.fine.0, q, scales).filter(|u| *u > 0.0) else { continue };
            // A look its range settles at this level (`looks::settled`) is read as a reported one: for its account
            // alone, in no verdict, price or count, never a companion's lack.
            let chosen_on = chosen_on && crate::looks::settled(&l.fine.0, q, scales).is_none();
            let level = |x: &Outputs, y: &Outputs| -> Option<f64> { Some(richardson(value_of(x, q, &schedule.groups)? - value_of(y, q, &schedule.groups)?, 2.0, ORDER as f64) / unit) };
            // The look exists where the run level reads the quantity there; a pair that cannot read its error is a
            // read of no number, never zero.
            let own = time_read(g, if chosen_on { &mut work } else { &mut uncounted }, &|leave: Option<usize>| match leave {
                None => level(&l.fine.0, &l.coarse.0),
                Some(i) => level(&l.fine.1[i], &l.coarse.1[i]),
            });
            if own.is_none() && chosen_on && companion_lacks(g, l, q, &schedule.groups) {
                read.lacking += 1;
            }
            let own = own.unwrap_or(Read { x: f64::NAN, se: f64::NAN, nu: (g.max(1) - 1) as f64 });
            let own = Read { x: own.x / bound, se: own.se / bound, nu: own.nu };
            if !chosen_on {
                read.reported.push((PairLook { at: t, quantity: q }, own));
                continue;
            }
            let upper = l.coarsest.as_ref().and_then(|third| {
                time_read(g, &mut work, &|leave: Option<usize>| match leave {
                    None => level(&l.coarse.0, &third.0),
                    Some(i) => level(&l.coarse.1[i], &third.1[i]),
                })
            });
            read.looks.push(PairLook { at: t, quantity: q });
            read.reads.push(own);
            read.upper.push(upper.map(|u| Read { x: u.x / bound, se: u.se / bound, nu: u.nu }));
        }
    }
    read.work = work;
    read
}

/// Whether the companion lacks a quantity under a target at one output (module documentation, "A pair outside the
/// asymptotic range"): the run level reads it on all its groups and without each, the pair cannot, and the companion
/// holds fewer atoms than the level beyond the pairs' noise -- the groups' own values of L_2τ − L_τ
/// (x_g = g·v − (g − 1)·v_(−g), as `time_read`'s), their mean less one look's t(g − 1) standard errors above zero, as
/// `outside` reads its extrapolate. Not where the level cannot read the quantity itself (a finer level would not
/// either), nor where the companion is short of it by chance (the last few atoms of a run that loses nearly all).
fn companion_lacks(g: usize, l: &Levels, q: Quantity, groups: &[Vec<usize>]) -> bool {
    if g < 2 || value_of(&l.fine.0, q, groups).is_none() || (0..g).any(|i| value_of(&l.fine.1[i], q, groups).is_none()) {
        return false;
    }
    let gf = g as f64;
    let gap = |companion: &Outputs, level: &Outputs| companion.loss.value - level.loss.value;
    let full = gap(&l.coarse.0, &l.fine.0);
    let own: Vec<f64> = (0..g).map(|i| gf * full - (gf - 1.0) * gap(&l.coarse.1[i], &l.fine.1[i])).collect();
    let mean = own.iter().sum::<f64>() / gf;
    let variance = own.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (gf - 1.0);
    mean - quantile(gf - 1.0, 1) * (variance / gf).sqrt() > 0.0
}

/// A read of the square of a per-group value at one output (the old engine's `mean_squares`, estimate.rs
/// l.1500–1545, at one time): `value(leave)` the value on all the groups (`leave` none) or without group i; the groups'
/// own values x_g = g·v − (g − 1)·v_(−g), the mean of their products two by two (unbiased), its spread the jackknife of
/// the same without each group; zero where within its own rounding. None where some leave-out does not read it, or on
/// fewer than two groups. Work: counted into `work`.
fn time_read(g: usize, work: &mut Work, value: &dyn Fn(Option<usize>) -> Option<f64>) -> Option<Read> {
    *work += Work((4 * g + 20) as f64);
    if g < 2 {
        return None;
    }
    let gf = g as f64;
    let full = value(None)?;
    let leave: Vec<f64> = (0..g).map(|i| value(Some(i))).collect::<Option<_>>()?;
    let own: Vec<f64> = leave.iter().map(|x| gf * full - (gf - 1.0) * x).collect();
    let magnitude: f64 = leave.iter().map(|x| gf * full.abs() + (gf - 1.0) * x.abs()).sum();
    let (sum, squares) = own.iter().fold((0.0, 0.0), |(s, q2), x| (s + x, q2 + x * x));
    // An estimate within its own rounding is none: zero, as one whose values are all zero reads. The rounding of the
    // products' sums (`units::rounding`, γ_k = ku/(1 − ku), γ_a + γ_b ≤ γ_{a+b}), M = Σ m_i ≥ Σ|own_i|: each own_i
    // two products and a subtraction, γ_3·m_i; `sum` g − 1 additions more, γ_{g+2}·M, so sum² within
    // (2γ_{g+2} + γ_1)·M²; `squares` each own_i² within (2γ_3 + γ_1)·m_i², summed γ_{g+6}·M²; their difference γ_1 of
    // 2M². In all γ_{3g+13}·M² ≤ 3γ_{g+7}·M², the floor.
    let floor = 3.0 * rounding(g + 7) * magnitude * magnitude;
    let rounded = |x: f64| if x.abs() <= floor { 0.0 } else { x };
    let x = rounded(sum * sum - squares) / (gf * (gf - 1.0));
    let se = if g >= 3 {
        let left: Vec<f64> = own.iter().map(|o| rounded((sum - o).powi(2) - (squares - o * o)) / ((gf - 1.0) * (gf - 2.0))).collect();
        jackknife(&left)
    } else {
        f64::INFINITY
    };
    Some(Read { x, se, nu: (g - 1) as f64 })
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

/// Whether a pair of levels is outside the asymptotic range by its own fates (module documentation): per run its
/// number, whether the level lost it and whether the companion (2τ) did. By groups (`GROUP` numbers a group, as every
/// read of the pilot; the scout's runs each a group of one) the extrapolate of the loss
/// E_g = L_τ − (L_2τ − L_τ)/(2^p − 1); true where its far end, the mean plus one look's t(g − 1) standard errors
/// (`quantile`, the reads' own), is below zero. In the range E is the loss at τ → 0, never negative, whatever the
/// loss and however many pairs: a scene that truly loses atoms, more of them at the larger step, reads E ≥ 0 and
/// stays a size. Fewer than two groups show nothing.
pub(crate) fn outside(fates: &[(u64, bool, bool)]) -> bool {
    let mut groups: Vec<(u64, f64, f64, f64)> = Vec::new();
    let mut sorted = fates.to_vec();
    sorted.sort_by_key(|f| f.0);
    for (number, level, companion) in sorted {
        let g = number / motion_core::units::GROUP as u64;
        if groups.last().is_none_or(|l| l.0 != g) {
            groups.push((g, 0.0, 0.0, 0.0));
        }
        let last = groups.last_mut().expect("pushed");
        last.1 += 1.0;
        last.2 += f64::from(u8::from(level));
        last.3 += f64::from(u8::from(companion));
    }
    let g = groups.len() as f64;
    if groups.len() < 2 {
        return false;
    }
    let carry = 2_f64.powi(ORDER) - 1.0;
    let values: Vec<f64> = groups.iter().map(|(_, n, level, companion)| (level - (companion - level) / carry) / n).collect();
    let mean = values.iter().sum::<f64>() / g;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (g - 1.0);
    mean + quantile(g - 1.0, 1) * (variance / g).sqrt() < 0.0
}

/// The fates `outside` reads, of a level's runs and its companion's (the same numbers; a number only one has is left out).
pub(crate) fn fates_of<'a>(level: impl Iterator<Item = (u64, &'a Outcome)>, companion: impl Iterator<Item = (u64, &'a Outcome)>) -> Vec<(u64, bool, bool)> {
    let lost = |o: &Outcome| matches!(o.fate, motion_step::Fate::Lost { .. });
    let other: HashMap<u64, bool> = companion.map(|(n, o)| (n, lost(o))).collect();
    level.filter_map(|(n, o)| other.get(&n).map(|c| (n, lost(o), *c))).collect()
}

/// The pilot's first rung from the scout's reads at τ (plan l.418 with K:232, K:264, AUDIT2_FINAL D8): where they
/// read clearly -- beyond or within (`step_verdict`) -- the rung τ* lands on (`predicted`); where they do not, the
/// ladder's first, from which the pilot reads its way down as the old engine does (solve.rs l.1299–1309). `sized`
/// whether the scout's pairs are in the range by their fates (`outside`): where they are not, their reads are no
/// sizes and the first level is the rung below the scout's (its companion the scout's own level), the scout's where
/// the ladder has none below.
pub(crate) fn first_rung(ladder: &Ladder, tau: f64, reads: &[Read], sized: bool) -> usize {
    if !sized {
        return ladder.onto(tau).and_then(|r| ladder.below(r)).unwrap_or(ladder.first);
    }
    match step_verdict(reads) {
        Verdict::Unclear => ladder.first,
        _ => ladder.onto(predicted(tau, reads)).unwrap_or(ladder.first),
    }
}

/// The step errors c of the outputs (the quantity's unit; the far end of the reading), per output: each output's
/// quantities under a target at their share there (`PairRead::share_at`) times their target; empty at t = 0. After
/// them the reported quantities read there (`PairRead::reported`), booked the same way.
pub(crate) fn step_errors_at(read: &PairRead, outputs: &[Outputs], scales: &Scales) -> Vec<Vec<(Quantity, f64)>> {
    let mut reported = read.reported.iter().peekable();
    outputs
        .iter()
        .map(|o| {
            if o.t == 0.0 {
                return Vec::new();
            }
            let mut errors: Vec<(Quantity, f64)> = quantities(o, scales).into_iter().filter_map(|(q, _, target)| read.share_at(o.t, q).map(|c| (q, c * target))).collect();
            while let Some((look, r)) = reported.next_if(|(look, _)| look.at == o.t) {
                if let Some(unit) = target(o, look.quantity, scales) {
                    errors.push((look.quantity, far_of(r).sqrt() * STEP_SHARE * unit));
                }
            }
            errors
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
/// scout's readings and trajectories (they ran on G's wide tables before the purchase: reused at their τ and number).
/// Guarantee: the stood level the least price among those read (`decide`); c per look; the rows' model error read on
/// the stood level's trajectories (`model_error::Reading::on`), each level's decision priced with that level's; the
/// stood level's outputs and looks as made (`Looked`, the product's first ledger).
/// `f`: F and U as built beside the purchase (`model_error::build_compared`). Work: the pairs' trajectories and the model
/// error's reading, counted.
pub(crate) fn pilot(runner: &Runner, model: &Model, ladder: &Ladder, scouted: &Scouted, f: crate::model_error::Compared, outbox: &mut Outbox) -> Result<(Settled, ModelAccount, crate::product::Looked, Work), String> {
    let setup = runner.setup;
    let schedule = runner.schedule;
    let mut work = Work::default();
    // The rows' model error, read on each level after its runs (FINAL §2.6, §2.7; `model_error::Reading`); unmeasured
    // before the first. F and the early signal on the first group's starts, before any level runs.
    let errors = std::cell::RefCell::new(ModelAccount::default());
    let mut reading = {
        let clock = trace::on().then(std::time::Instant::now);
        let (first, w) = runner.trajectories(&numbers_of_groups(0, 1));
        work += w;
        let starts: Vec<_> = first.iter().map(|t| (t.start.r, t.start.kappa)).collect();
        let (reading, w) = Reading::start(setup, f, model, &starts, &schedule.times);
        work += w;
        outbox.beat();
        trace::line("model error", || {
            let done = reading.done();
            format!(
                "{} starts made; {:.2} s (F built in {:.2} s); flags: {}",
                done.points,
                clock.map_or(0.0, |c| c.elapsed().as_secs_f64()),
                done.build_s,
                if reading.account().flags.is_empty() { "none".to_string() } else { reading.account().flags.join(" | ") }
            )
        });
        *errors.borrow_mut() = ModelAccount { flags: reading.account().flags, ..ModelAccount::default() };
        reading
    };
    // The scout's runs, reused at their τ and number: they ran on G's wide tables (or the point fold), the same
    // trajectories on nodes within their own booked deviations, each run booking its own. (τ bits, number) -> run.
    let mut reusable: HashMap<(u64, u64), (Trajectory, Outcome)> = HashMap::new();
    for run in &scouted.runs {
        reusable.insert((scouted.tau.to_bits(), run.0.start.trajectory), run.clone());
    }
    for (run, o) in scouted.runs.iter().zip(&scouted.companions) {
        reusable.insert(((2.0 * scouted.tau).to_bits(), run.0.start.trajectory), (run.0.clone(), o.clone()));
    }
    let assembly = Assembly { method: "先导中".into(), ..Assembly::default() };
    let mut progress = Progress::default();
    // The stage log's time in the chunks' folds (`tally.add` and the interim result), read only while it is on.
    let folded = std::cell::Cell::new(0.0_f64);
    // Each level's tally, by τ: its runs from the first group on, read as they end (`Tally::add`).
    let mut levels: HashMap<u64, Tally> = HashMap::new();
    // The levels' runs to `groups` groups, run together (`Runner::run_levels`), each run's predicted work its number's
    // at the nearest level held (`predicted_work`).
    let mut level_runs = |taus: &[f64], groups: usize, work: &mut Work, levels: &mut HashMap<u64, Tally>, outbox: &mut Outbox| {
        let (mut reused, mut missing) = (Vec::new(), Vec::new());
        for &tau in taus {
            let tally = levels.entry(tau.to_bits()).or_insert_with(|| Tally::of_schedule(schedule, setup.initial()));
            let (mut r, mut m) = (Vec::new(), Vec::new());
            for n in numbers_of_groups(0, groups).into_iter().skip(tally.runs.len()) {
                match reusable.remove(&(tau.to_bits(), n)) {
                    Some(run) => r.push(run),
                    None => m.push(n),
                }
            }
            reused.push(r.into_iter().peekable());
            missing.push(m);
        }
        let costs: Vec<Vec<f64>> = taus.iter().zip(&missing).map(|(&tau, numbers)| predicted_work(levels, tau, numbers)).collect();
        let specs: Vec<(&[u64], f64, &[f64])> = (0..taus.len()).map(|l| (&missing[l][..], taus[l], &costs[l][..])).collect();
        // Each chunk with the reused runs before its last, in the numbers' order.
        let works = runner.run_levels(model, &specs, &mut |chunks| {
            let clock = trace::on().then(std::time::Instant::now);
            // Per level its chunk with the reused runs before its last, in the numbers' order
            let added: Vec<(usize, Vec<(Trajectory, Outcome)>)> = chunks
                .into_iter()
                .map(|(l, chunk)| {
                    let last = chunk.last().map_or(u64::MAX, |r| r.0.start.trajectory);
                    let mut runs: Vec<(Trajectory, Outcome)> = std::iter::from_fn(|| reused[l].next_if(|r| r.0.start.trajectory < last)).collect();
                    runs.extend(chunk);
                    runs.sort_by_key(|r| r.0.start.trajectory);
                    (l, runs)
                })
                .collect();
            // each into its level's tally, the levels' tallies side by side (each its own: at most one chunk a level)
            let levels_in: Vec<usize> = added.iter().map(|(l, _)| *l).collect();
            let mut tallies: Vec<(usize, &mut Tally)> = levels.iter_mut().filter_map(|(key, t)| levels_in.iter().position(|&l| taus[l].to_bits() == *key).map(|i| (i, t))).collect();
            tallies.sort_by_key(|(i, _)| *i);
            assert_eq!(tallies.len(), added.len(), "a tally a level");
            crate::threads::par(|| tallies.into_par_iter().zip(added.into_par_iter()).for_each(|((_, tally), (_, runs))| tally.add(runs)));
            // then each level's interim result, in the levels' order
            let account = errors.borrow();
            for l in levels_in {
                let tally = levels.get(&taus[l].to_bits()).expect("made above");
                interim(runner, &Accounting { model, errors: Some(&account), settled: None }, &assembly, tally, taus[l], &mut progress, outbox);
            }
            if let Some(c) = clock {
                folded.set(folded.get() + c.elapsed().as_secs_f64());
            }
        });
        for (l, w) in works.into_iter().enumerate() {
            *work += w;
            levels.get_mut(&taus[l].to_bits()).expect("made above").add(reused[l].by_ref().collect());
        }
    };

    let scout_sized = !outside(&fates_of(scouted.runs.iter().map(|r| (r.0.start.trajectory, &r.1)), scouted.runs.iter().zip(&scouted.companions).map(|(r, o)| (r.0.start.trajectory, o))));
    let mut rung = first_rung(ladder, scouted.tau, &scouted.step_reads, scout_sized);
    // The levels whose read against their companion was no size (`outside`), by τ.
    let mut unsized_at: Vec<u64> = Vec::new();
    let mut groups = scout_groups();
    // The level that may stand with the least price (N − n)⁺·w so far, the first of equals: the only one the pilot can
    // still stand on (a price never changes once read). Its tally the level's own in `levels` until that level is run
    // on (`snapshot`), so a level standing where it was read last is never copied.
    let mut settled: Option<(f64, Settled)> = None;
    let mut read_at: HashMap<u64, PairRead> = HashMap::new();
    let mut expect: Option<(decide::Way, Vec<(PairLook, f64)>)> = None;
    let mut counted: Vec<(f64, f64, usize, usize, usize)> = Vec::new();
    // Before any level may stand, the level read with the least largest step error (the fallback, FINAL §2.6).
    let mut least_step: Option<(f64, Settled)> = None;
    // The last level read, (τ, groups), with its outputs and its looks: the stood level's own where it is that one.
    let mut last: Option<((f64, usize), Vec<Outputs>, crate::product::Pendings)>;
    // A kept level's tally copied before its level runs on to more groups (`levels` then no longer holds it as read).
    let snapshot = |kept: &mut Option<(f64, Settled)>, levels: &HashMap<u64, Tally>, taus: &[f64], groups: usize| {
        if let Some((_, s)) = kept.as_mut() {
            if s.tally.runs.is_empty() && s.groups < groups && taus.contains(&s.tau) {
                s.tally = levels[&s.tau.to_bits()].clone();
            }
        }
    };
    loop {
        outbox.stage(Stage::Pilot { rung, tau: ladder.rungs[rung] });
        let tau = ladder.rungs[rung];
        let clock = trace::on().then(std::time::Instant::now);
        // The level's paths, for the model error's reading on its trajectories (FINAL §2.7, step 13).
        levels.entry(tau.to_bits()).or_insert_with(|| Tally::of_schedule(schedule, setup.initial())).keep_paths();
        let folded_before = folded.get();
        snapshot(&mut settled, &levels, &[tau, 2.0 * tau], groups);
        snapshot(&mut least_step, &levels, &[tau, 2.0 * tau], groups);
        level_runs(&[tau, 2.0 * tau], groups, &mut work, &mut levels, outbox);
        let ran = clock.map(|c| c.elapsed().as_secs_f64());
        let fold_s = folded.get() - folded_before;
        let n = groups * motion_core::units::GROUP;
        let (fine, coarse) = (&levels[&tau.to_bits()], &levels[&(2.0 * tau).to_bits()]);
        // The third level where it holds the same trajectories (a level above read on as many groups): the prediction's.
        let coarsest = levels.get(&(4.0 * tau).to_bits()).filter(|t| t.runs.len() == n);
        let read_from = clock.map(|c| c.elapsed().as_secs_f64());
        let read = pair(schedule, fine, coarse, coarsest);
        // Whether the read is a size: the pair in the range by its own fates (`outside`) and by its looks -- none the
        // companion lacks (`PairRead::lacking`).
        let sized = read.lacking == 0 && !outside(&fates_of(fine.runs.iter().map(|r| (r.0.start.trajectory, &r.1)), coarse.runs.iter().map(|r| (r.0.start.trajectory, &r.1))));
        trace::line("pilot", || {
            let since = |x: Option<f64>| clock.map_or(0.0, |c| c.elapsed().as_secs_f64()) - x.unwrap_or(0.0);
            let steps = |runs: &[(Trajectory, Outcome)]| runs.iter().map(|(_, o)| o.steps).sum::<u64>();
            format!(
                "rung {rung} τ {tau} µs, {} pairs ({} groups), steps τ {} + 2τ {}{}{}: {:?}; {}; {}; {:.2} s (the runs {:.2} s, of them the chunks' folds {fold_s:.2} s; the read {:.2} s)",
                fine.runs.len(),
                groups,
                steps(&fine.runs),
                steps(&coarse.runs),
                if coarsest.is_some() { ", 4τ held" } else { "" },
                match (sized, read.lacking) {
                    (true, _) => String::new(),
                    (false, 0) => ", the companion outside the range: the read no size".to_string(),
                    (false, k) => format!(", the companion lacks {k} looks the level reads: the read no size"),
                },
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
        let scales = schedule.scales;
        let (outputs, w) = fine.outputs(schedule);
        work += w;
        // What the way taken last said this read would be, against what it is (the prediction's reader).
        if let Some((way, said)) = expect.take() {
            trace::line("pilot", || {
                let mut pairs: Vec<(f64, f64, &PairLook)> = said.iter().filter_map(|(l, p)| read.position(l.at, l.quantity).map(|i| (*p, read.far(i), l))).collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
                // Over the looks read (an unread look's no number would make the largest none).
                let said_most = pairs.iter().map(|p| p.0).filter(|x| !x.is_nan()).fold(0.0_f64, larger);
                let read_most = pairs.iter().map(|p| p.1).filter(|x| !x.is_nan()).fold(0.0_f64, larger);
                let mut ratios: Vec<f64> = pairs.iter().filter(|p| p.0 >= 1.0).map(|p| p.1 / p.0).collect();
                ratios.sort_by(f64::total_cmp);
                let median = ratios.get(ratios.len() / 2).copied().unwrap_or(f64::NAN);
                let top: Vec<String> = pairs.iter().take(3).map(|(p, r, l)| format!("{:?} at {:.1} {p:.3} -> {r:.3}", l.quantity, l.at)).collect();
                format!(
                    "rung {rung}: after {way:?}, the far end said against read: the largest {said_most:.3} -> {read_most:.3}; median read/said {median:.3} over {} looks said >= 1; {}",
                    ratios.len(),
                    top.join("; ")
                )
            });
        }
        // The ledger this level would book with each look's far end and the model's account given
        // (`PairRead::share_with`).
        let held_on = |far: &[f64]| -> Settled {
            let step_errors = outputs
                .iter()
                .map(|o| {
                    if o.t == 0.0 {
                        return Vec::new();
                    }
                    quantities(o, &scales).into_iter().filter_map(|(q, _, target)| read.share_with(o.t, q, far).map(|c| (q, c * target))).collect()
                })
                .collect();
            Settled { tau, rung, step_errors, tally: Tally::default(), groups, short: false }
        };
        // The level's looks made once (`Pendings`): each ledger below sets its step errors alone.
        let pendings = crate::product::Pendings::new(schedule, model, fine, &outputs, setup.hbar_over_mass);
        let ledger_on = |far: &[f64], errors: &ModelAccount| -> Vec<motion_stats::Look> {
            let held = held_on(far);
            let accounting = Accounting { model, errors: Some(errors), settled: Some(&held) };
            pendings.ledger(&accounting, fine, &outputs).4
        };
        // Standing's count in expectation over the reads' own distribution: each look's estimate and how its target
        // follows it, in the ledger's order (the outputs after t = 0).
        let drifts: Vec<crate::product::Drift> = {
            use crate::product::{Aim, Drift};
            let aim = |q: Quantity| match q {
                Quantity::Temperature => Aim::Temperature(scales.t_sc),
                _ => Aim::Fixed,
            };
            let mut all = Vec::new();
            for o in &outputs {
                if o.t == 0.0 {
                    continue;
                }
                all.extend(quantities(o, &scales).into_iter().map(|(q, e, _)| Drift { value: e.value, aim: aim(q), held: 1.0 - o.loss.value }));
            }
            all
        };
        // Per look the level above's read (each found by itself, on the pool, gathered in the looks' order); none
        // where that read was no size.
        let above_sized = !unsized_at.contains(&(2.0 * tau).to_bits());
        let above: Vec<Option<Read>> = crate::threads::par(|| {
            (0..read.reads.len())
                .into_par_iter()
                .map(|i| read.upper.get(i).copied().flatten().or_else(|| read_at.get(&(2.0 * tau).to_bits()).and_then(|r| r.position(read.looks[i].at, read.looks[i].quantity).map(|j| r.reads[j]))).filter(|_| above_sized))
                .collect()
        });
        let ahead = decide::ahead(&read, &above);
        let w_t = per_us * schedule.end;
        let w_2t = work_per_us(&coarse.runs) * schedule.end;
        let w_h = if w_2t > 0.0 { w_t * w_t / w_2t } else { 2.0 * w_t };
        // The rows' model error (FINAL §2.6, §2.7) on this level's trajectories, its groups priced on this level's
        // ledger; what this level's decision books.
        {
            let clock = std::time::Instant::now();
            let paths = fine.paths().expect("each level keeps its paths");
            work += reading.on(model, tau, paths, &mut || outbox.beat());
            let r = &mut reading;
            // One ledger for every account priced (`Rebook`): only the rows' A differs between them.
            let held = held_on(&ahead.now);
            let rebook = pendings.rebook(&Accounting { model, errors: None, settled: Some(&held) }, fine);
            let price = |account: &ModelAccount| crate::product::stop_count(&rebook.with(account), n, n);
            work += r.more(model, &price, w_t, &mut || outbox.beat());
            let account = r.account();
            trace_reading(&format!("rung {rung} on {n} pairs"), r, &account, clock);
            *errors.borrow_mut() = account;
        }
        let next = ladder.below(rung);
        let doubled =(2 * groups * motion_core::units::GROUP) as u64 <= MOST_TRAJECTORIES;
        let stood = settled.iter().map(|s| s.0).fold(f64::INFINITY, smaller);
        let refusals = refused_steps(&fine.runs);
        let pricing = trace::on().then(std::time::Instant::now);
        // The three ways' counts on the pool at once (`decide::price`), on the model account this level booked; the
        // pricing beats before and after (`Outbox::beat`): no long silence (S10).
        let booked = errors.borrow();
        let booked: &ModelAccount = &booked;
        let count = |far: &[f64], start: usize| -> Option<usize> { crate::product::stop_count(&ledger_on(far, booked), n, start) };
        let point = std::sync::Mutex::new(None);
        let stand = |far: &[f64], start: usize| -> Option<f64> {
            let e = crate::product::expected_count(&ledger_on(far, booked), &drifts, n, start);
            *point.lock().expect("the point's lock") = e.map(|x| x.1);
            e.map(|x| x.0)
        };
        outbox.beat();
        let priced = decide::price(&ahead, n, [w_t, w_2t, w_h], stood, sized, doubled, next.is_some(), &count, &stand);
        outbox.beat();
        let point = point.into_inner().expect("the point's lock");
        let priced_s = pricing.map_or(0.0, |c| c.elapsed().as_secs_f64());
        trace::line("pilot", || {
            // Over the looks read: an unread look (no number) is never the worst, the largest or the room-less one --
            // standing, the count and the fallback skip it alike (`product::stop_count`, `decide::price`).
            let worst = (0..ahead.now.len()).filter(|&i| !ahead.now[i].is_nan()).max_by(|&a, &b| ahead.now[a].total_cmp(&ahead.now[b]));
            let look = worst.map_or("none".to_string(), |i| {
                let (l, r) = (&read.looks[i], &read.reads[i]);
                let up = above[i].map_or("none".to_string(), |u| format!("{:.3} se {:.3}", u.x, u.se));
                format!(
                    "{:?} at {:.1} x {:.3} se {:.3} nu {} above {up} mu {:.3}: F {:.3}, F_D {:.3}, F_F {:.3}",
                    l.quantity,
                    l.at,
                    r.x,
                    r.se,
                    r.nu,
                    decide::signal(r),
                    ahead.now[i],
                    ahead.double[i],
                    ahead.finer[i]
                )
            });
            let most = |v: &[f64]| v.iter().copied().filter(|x| !x.is_nan()).fold(0.0_f64, larger);
            let unread = ahead.now.iter().filter(|x| x.is_nan()).count();
            let c = |x: Option<f64>| x.map_or("none".to_string(), |x| format!("{x:.0}"));
            // Where standing has no count: the look whose room is gone (A < ε, A² + c² ≥ ε²; as `product::stop_count`
            // reads it, an unread look's no-number room never), else the cap.
            let blocked = if priced.counts[0].is_none() {
                let ledger = ledger_on(&ahead.now, booked);
                let gone = ledger.iter().filter(|l| crate::product::roomless(l)).max_by(|a, b| (a.account.step / a.account.target).total_cmp(&(b.account.step / b.account.target)));
                gone.map_or("; standing: no room-less look, the stop beyond the cap".to_string(), |l| {
                    format!("; standing: no room at {:?} output {} (A {:.3e}, c {:.3e}, ε {:.3e})", l.quantity, l.output, l.account.model, l.account.step, l.account.target)
                })
            } else {
                String::new()
            };
            format!(
                "rung {rung}: {n} pairs{}: priced in {priced_s:.2} s: R_S {:.3e} (here N {}, on the read {}), R_D {:.3e} (N {}), R_F {:.3e} (N {}); w tau {w_t:.3e} 2tau {w_2t:.3e} tau/2 {w_h:.3e}; the largest F {:.3} F_D {:.3} F_F {:.3} over the looks read ({unread} unread); the worst look {look}: {}",
                if refusals > 0 { format!(", {refusals} steps refused and halved") } else { String::new() },
                priced.prices[0],
                c(priced.counts[0]),
                point.map_or("none".to_string(), |x: usize| x.to_string()),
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
        // The level's largest step error read as a share of its target: what the fallback takes the least of.
        let largest = (0..read.reads.len()).map(|i| read.step_share(i)).filter(|x| !x.is_nan()).fold(0.0, larger);
        if let Some(c) = priced.counts[0] {
            let here = (c - n as f64).max(0.0) * w_t;
            let step_errors = step_errors_at(&read, &outputs, &scales);
            counted.push((here, c, point.unwrap_or(0), rung, n));
            if settled.as_ref().is_none_or(|(least, _)| here.total_cmp(least).is_lt()) {
                settled = Some((here, Settled { tau, rung, step_errors, tally: Tally::default(), groups, short: false }));
            }
        } else if settled.is_none() {
            // A read that is no size has no largest step error: it is the fallback only until a level is read whose
            // read is one, or a finer level's is no size either.
            let largest = if sized { largest } else { f64::INFINITY };
            if least_step.as_ref().is_none_or(|(l, _): &(f64, Settled)| largest.total_cmp(l).is_lt() || !sized && *l == f64::INFINITY) {
                let step_errors = step_errors_at(&read, &outputs, &scales);
                least_step = Some((largest, Settled { tau, rung, step_errors, tally: Tally::default(), groups, short: true }));
            }
        }
        if !sized {
            unsized_at.push(tau.to_bits());
        }
        last = Some(((tau, groups), outputs, pendings));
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
    let (mut chosen, largest) = match (settled.take(), least_step.take()) {
        (Some((_, s)), _) => (s, None),
        (None, Some((largest, s))) => (s, Some(largest)),
        (None, None) => unreachable!("the pilot reads one level at least"),
    };
    // Its tally: the level's as read, still in `levels` where it was not run on (else copied before, `snapshot`).
    if chosen.tally.runs.is_empty() {
        chosen.tally = levels.remove(&chosen.tau.to_bits()).expect("the stood level's tally");
    }
    // Stood: the model error is read on the stood level's trajectories, the result's (`Reading::on`: it keeps what is
    // read among them, else reads them anew), and goes on where the stood level's ledger prices another group
    // (`Reading::more`).
    let looked = {
        let more = &mut reading;
        let clock = std::time::Instant::now();
        work += more.on(model, chosen.tau, chosen.tally.paths().expect("each level keeps its paths"), &mut || outbox.beat());
        let stood = chosen.tally.runs.len();
        let accounting = Accounting { model, errors: None, settled: Some(&chosen) };
        // The stood level's outputs and looks: the last level's made already where it is that one (its tally the same
        // runs); handed to the product's first ledger.
        let looked = match last.take() {
            Some((at, outputs, pendings)) if at == (chosen.tau, chosen.groups) => crate::product::Looked { outputs, pendings },
            _ => {
                let (outputs, w) = chosen.tally.outputs(schedule);
                work += w;
                let pendings = crate::product::Pendings::new(schedule, model, &chosen.tally, &outputs, setup.hbar_over_mass);
                crate::product::Looked { outputs, pendings }
            }
        };
        let rebook = looked.pendings.rebook(&accounting, &chosen.tally);
        let price = |account: &ModelAccount| crate::product::stop_count(&rebook.with(account), stood, stood);
        work += more.more(model, &price, work_per_us(&chosen.tally.runs) * schedule.end, &mut || outbox.beat());
        let account = more.account();
        trace_reading("the stood level", more, &account, clock);
        *errors.borrow_mut() = account;
        looked
    };
    trace::line("pilot", || match (least, largest) {
        (Some((r, c, p, at, n)), _) => format!("stood at rung {at} on {n} pairs: R {r:.3e}, the product's count {c:.0} in expectation ({p} on the read)"),
        (None, largest) => format!("no level read may stand: rung {} on {} groups taken, its largest step error {:.3} of its target", chosen.rung, chosen.groups, largest.unwrap_or(f64::NAN)),
    });
    // What the pilot read and does not hand on -- the levels' tallies and paths, the levels that did not stand, the
    // reads, the reading -- let go on a thread of its own: its memory freed beside the product's first batch, not
    // before it. Nothing reads it again.
    std::thread::spawn(move || drop((levels, settled, read_at, reading, reusable)));
    Ok((chosen, errors.into_inner(), looked, work))
}

/// Each number's predicted work at τ, only the order the runs are taken in (`Runner::run_levels`; no result reads
/// it): its counted work at the nearest level held that ran it, times that level's τ' over τ (a run's steps go as
/// 1/τ); where none ran it, the held runs' mean of the same; where none is held, 1/τ.
fn predicted_work(levels: &HashMap<u64, Tally>, tau: f64, numbers: &[u64]) -> Vec<f64> {
    let mut held: Vec<(f64, &Tally)> = levels.iter().map(|(bits, t)| (f64::from_bits(*bits), t)).filter(|(_, t)| !t.runs.is_empty()).collect();
    held.sort_by(|a, b| (a.0 / tau).ln().abs().total_cmp(&(b.0 / tau).ln().abs()).then(a.0.total_cmp(&b.0)));
    let (sum, count) = held.iter().flat_map(|(t, tally)| tally.runs.iter().map(move |(_, o)| o.work.0 * t)).fold((0.0, 0usize), |(s, c), x| (s + x, c + 1));
    let mean = if count > 0 { sum / count as f64 } else { 1.0 };
    numbers
        .iter()
        .map(|&n| {
            let at = |(t, tally): &(f64, &Tally)| tally.runs.get(n as usize).filter(|r| r.0.start.trajectory == n).map(|r| r.1.work.0 * t);
            held.iter().find_map(at).unwrap_or(mean) / tau
        })
        .collect()
}

/// The model error's reading in the run's trace: where it stands after `at`.
fn trace_reading(at: &str, reading: &Reading, account: &ModelAccount, clock: std::time::Instant) {
    trace::line("model error", || {
        let done = reading.done();
        format!(
            "after {at}: {} groups, {} trajectories read ({} failed), {} points made in all (every level); rung {} of {} booked (every {} outputs); the largest A {:.3} (the fold's {:.2e}), half width {:.3} and thinning's error {:.3} of its target; {:.2} s (the pricing {:.2} s in all); flags: {}",
            done.groups,
            done.trajectories,
            done.failed,
            done.points,
            done.booked,
            done.rungs,
            1usize << done.booked,
            done.largest,
            done.fold,
            done.half,
            done.thin,
            clock.elapsed().as_secs_f64(),
            done.priced_s,
            if account.flags.is_empty() { "none".to_string() } else { account.flags.join(" | ") }
        )
    });
}

mod decide;

#[cfg(test)]
mod tests;
