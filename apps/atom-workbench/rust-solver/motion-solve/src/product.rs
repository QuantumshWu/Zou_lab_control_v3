//! The product run (spec `18_solve.md` §4; owner of "批次与停", `20_ownership.md` §1).
//!
//! - Whole groups in batches at the settled τ, one level, every trajectory to the run's end; the pilot's run-level
//!   trajectories are the first groups.
//! - After each batch: read at the outputs (the runs reduced as they end, `Tally::add`); the stop by `15_stats.md` §6
//!   (`Ledger::stop`).
//! - **A batch's size**: the trajectories each look needs, n·(S/√(ε² − A² − c²))², at most doubling the total a batch;
//!   on the shown quantities no fewer than the unseen share gives (`pilot::unseen_count`). Where the needs are met and
//!   the stop not yet reached (a need read at N, the look read again at more), one group.
//! - **Stop** (FINAL §2.8): every chased look's whole account √(A² + c² + S²) within its target -- the error the
//!   result shows; or `MOST_TRAJECTORIES`. A look with A² + c² ≥ ε², which no
//!   trajectory count lowers, is not chased; nor is an unread one (fewer than two groups read it: a held atoms'
//!   quantity where almost none is held); the ledger flags both. Nor is one its range settles (`looks::settled`):
//!   within its target whatever the count, booked no more than its range.

use motion_core::larger;
use crate::looks::{held_target, read_of, interval, kind, need_on, own_interval, quantities, temperature_target, ModelAccount, Strict, MODEL_INVALID, UNMEASURED};
use crate::messages::{Outbox, Stage};
use crate::observe::Schedule;
use crate::pilot::{unseen_count, Settled};
use crate::result::{assemble, Assembly};
use crate::runs::{numbers_of_groups, Runner};
use crate::checkpoint::Progress;
use crate::slope::Slopes;
use crate::tally::Tally;
use motion_core::units::{GROUP, MOST_TRAJECTORIES};
use motion_core::Work;
use motion_model::Model;
use motion_stats::{Account, Item, Ledger, Look, Outputs, Quantity, Verdict};
use std::time::Instant;

/// The product's trajectories and its ledger.
#[derive(Clone, Debug)]
pub(crate) struct Run {
    /// The run level's tally: every trajectory, read at the outputs.
    pub tally: Tally,
    pub ledger: Ledger,
    /// The outputs on every trajectory.
    pub outputs: Vec<Outputs>,
}

/// The next batch's size from the looks' needs (spec §4). Guarantee: at most the current total; whole groups; within
/// `MOST_TRAJECTORIES`; one group at least while below the cap. Work: a few per look.
pub(crate) fn batch_size(current: usize, needs: &[f64]) -> usize {
    let room = (MOST_TRAJECTORIES as usize).saturating_sub(current);
    let need = needs.iter().copied().fold(0.0_f64, larger).ceil();
    let want = if need > current as f64 { (need - current as f64).min(current as f64) as usize } else { GROUP };
    let whole = want.div_ceil(GROUP) * GROUP;
    let capped = whole.min(current.max(GROUP)).min(room);
    capped / GROUP * GROUP
}

/// The trajectories the product stops at (`LIMIT_P_pilot_spread.md` §4.2 item 2) on these
/// accounts, its own stop (`Ledger::stop`) and its own batches (`batch_size` on `need_on`, the unseen share's count
/// beside), each look's statistics carried from the `read_on` trajectories it was read on as N^{−1/2}, its groups
/// as N/`GROUP`; from `start` trajectories. None where some look the model leaves room in (A < ε) has none left
/// (A² + c² ≥ ε²: not standable, spec item 3; `roomless`), or the stop is not reached by `MOST_TRAJECTORIES`. A look
/// with A ≥ ε is not chased, as the product's, nor one its range settles. Work: a few per look per batch, none counted.
pub(crate) fn stop_count(looks: &[Look], read_on: usize, start: usize) -> Option<usize> {
    if looks.iter().any(roomless) {
        return None;
    }
    let fixed: Vec<_> = looks.iter().filter(|l| chaseable(l)).collect();
    drawn_count(&fixed, &[], 0.0, read_on, start, &[])
}

/// A look's room ε² − A² − c².
pub(crate) fn room_of(l: &Look) -> f64 {
    l.account.target * l.account.target - l.account.model * l.account.model - l.account.step * l.account.step
}

/// A look no count brings within and no part of the model's keeps beyond: A < ε, A² + c² ≥ ε² (not standable, spec
/// item 3) -- never one its range settles (`Look::settled`, within whatever its step), nor an unread one (its room no
/// number). Readers: `stop_count` and the pilot's stage log.
pub(crate) fn roomless(l: &Look) -> bool {
    !l.settled() && l.account.model < l.account.target && room_of(l) <= 0.0
}

/// A look a trajectory count can bring within (spec §4): room left, read (two groups at least: an SE to carry), and
/// not settled by its range (`Look::settled`: within whatever the count). Readers: the ledger's stop family
/// (`ledger`) and the count on a draw (`drawn_count`).
pub(crate) fn chaseable(l: &Look) -> bool {
    !l.settled() && room_of(l) > 0.0 && l.read.se.is_finite()
}

/// How a look's target moves (`LIMIT_P_pilot_spread.md` §11) with its estimate -- the rows and the
/// loss not; the total T by `temperature_target` over its held share (`looks::held_target`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Aim {
    Fixed,
    Temperature(f64),
}

/// A look's estimate and how its target follows it (§11), in the ledger's order of looks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Drift {
    pub value: f64,
    pub aim: Aim,
    /// The held share 1 − L at the look's output.
    pub held: f64,
}

/// A projected product batch needs only the maximum requested count and the
/// conjunction of the ledger's per-account tests. No projected observations
/// are ever booked in the result.
#[derive(Clone, Copy)]
struct Demand {
    within: bool,
    need: f64,
}

impl Demand {
    fn add(&mut self, l: &Look, target: f64, n: usize, spread: f64, unit: f64) -> Option<()> {
        let mut account = Account { target, ..l.account };
        let room = target * target - account.model * account.model - account.step * account.step;
        if !(room > 0.0) {
            return None;
        }
        let se = l.read.se * spread;
        account.statistics = if n / GROUP < 2 || !l.read.nu.is_finite() {
            f64::INFINITY
        } else if se == 0.0 {
            0.0
        } else {
            unit * se
        };
        if let Some(need) = need_on(n, account.statistics, room).filter(|x| x.is_finite()) {
            self.need = larger(self.need, need);
        }
        self.within &= account.within();
        Some(())
    }
}

/// Project a product run from the same observations. All 41 draws use w=1,
/// so at a given count only the temperature target varies with the drift z.
/// A cached entry lives for this pricing decision only.
fn drawn_count(fixed: &[&Look], moving: &[(&Look, Drift)], z: f64, read_on: usize, start: usize,
               cache: &[std::sync::OnceLock<Option<Demand>>]) -> Option<usize> {
    let at = |n: usize| -> Option<Demand> {
        let f = read_on as f64 / n as f64;
        let groups = n / GROUP;
        let unit = own_interval(&motion_stats::Estimate { value: 0.0, se: Some(1.0), groups });
        // Keep the original evaluation order for the z grid (w = 1).
        let spread = if cache.is_empty() { f.sqrt() } else { (f * (f + (1.0 - f))).sqrt() };
        let common = || {
            let mut d = Demand { within: true, need: unseen_count() };
            for l in fixed {
                d.add(l, l.account.target, n, spread, unit)?;
            }
            Some(d)
        };
        let mut d = match cache.get(groups).filter(|_| n % GROUP == 0) {
            Some(cell) => *cell.get_or_init(common),
            None => common(),
        }?;
        let shift = (1.0 - f).max(0.0).sqrt();
        for &(l, drift) in moving {
            let target = match drift.aim {
                Aim::Fixed => l.account.target,
                Aim::Temperature(t_sc) => {
                    let value = drift.value + z * l.read.se * shift;
                    held_target(temperature_target(value, t_sc), drift.held).unwrap_or(l.account.target)
                }
            };
            d.add(l, target, n, spread, unit)?;
        }
        Some(d)
    };
    let mut n = start;
    loop {
        let demand = at(n)?;
        if demand.within {
            return Some(n);
        }
        if n as u64 >= MOST_TRAJECTORIES {
            return None;
        }
        let size = batch_size(n, &[demand.need]);
        if size == 0 {
            return None;
        }
        if size == GROUP && demand.need <= n as f64 {
            // From here one group a batch: the stop is monotone in N, so the least within by halving.
            let top = MOST_TRAJECTORIES as usize;
            if !at(top).is_some_and(|d| d.within) {
                return None;
            }
            let (mut lo, mut hi) = (n / GROUP, top / GROUP);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if at(mid * GROUP).is_some_and(|d| d.within) { hi = mid } else { lo = mid }
            }
            return Some(hi * GROUP);
        }
        n += size;
    }
}

/// The count standing here costs in expectation (`LIMIT_P_pilot_spread.md` §11.4): E[min(N, cap)] over the
/// estimates' drift, one z ~ N(0, 1) for every look on a grid of step 1/4 over |z| ≤ 5, moving each estimate and so
/// its target; the SE carried as read (each look's se² is unbiased for σ²/n and the count linear in it; a draw of σ
/// shared by the looks overpriced the measured counts by 44 %, the binding look's se being the family's extreme
/// already). A draw whose room is gone or whose stop is beyond the cap counts the cap. None where the read itself is
/// not standable (`stop_count`'s none). Also the count on the read itself. The grid's basis: the mean is a price (it
/// prices the pilot's levels against each other), never a booked error, so its error moves speed alone; the trapezoid
/// on the normal weight is exact to e^{−2π²/h²} (h = 1/4: below round-off) for a smooth count, the tail |z| > 5
/// weighs 5.7·10⁻⁷, and a count's integer steps cost at most h/2 of the change across one step of the grid. Work: 41
/// counts, in parallel; none counted.
pub(crate) fn expected_count(looks: &[Look], drifts: &[Drift], read_on: usize, start: usize) -> Option<(f64, usize)> {
    use rayon::prelude::*;
    assert_eq!(looks.len(), drifts.len(), "one drift per look");
    let point = stop_count(looks, read_on, start)?;
    let zs: Vec<(f64, f64)> = (-20..=20)
        .map(|k| {
            let z = k as f64 / 4.0;
            (z, (-0.5 * z * z).exp())
        })
        .collect();
    let norm: f64 = zs.iter().map(|x| x.1).sum::<f64>();
    let cap = MOST_TRAJECTORIES as f64;
    let mut fixed = Vec::new();
    let mut moving = Vec::new();
    for (l, &drift) in looks.iter().zip(drifts) {
        if chaseable(l) {
            match drift.aim {
                Aim::Fixed => fixed.push(l),
                Aim::Temperature(_) => moving.push((l, drift)),
            }
        }
    }
    let cache: Vec<_> = (0..=MOST_TRAJECTORIES as usize / GROUP).map(|_| std::sync::OnceLock::new()).collect();
    let counts: Vec<f64> = crate::threads::par(|| zs.par_iter().map(|&(z, _)| {
        drawn_count(&fixed, &moving, z, read_on, start, &cache).map_or(cap, |c| (c as f64).min(cap))
    }).collect());
    let mean = zs.iter().zip(&counts).map(|(x, c)| x.1 * c).sum::<f64>() / norm;
    Some((mean, point))
}

/// What the accounts read besides the outputs: the model for its strict bounds, the model error A, the pilot's c.
pub(crate) struct Accounting<'a> {
    pub model: &'a Model,
    pub errors: Option<&'a ModelAccount>,
    pub settled: Option<&'a Settled>,
}

/// The c of a look at the output k in the pilot's reading: no number where the pilot has no read of it (the ledger
/// shows the look unread, never as zero); before the pilot has settled (the scout, an interim checkpoint) zero for the
/// chase's price alone -- the shown look is unread then (`ledger`), hinted `STEP_UNREAD`.
fn step_of(settled: Option<&Settled>, k: usize, q: Quantity) -> f64 {
    match settled {
        None => 0.0,
        Some(s) => s.step_errors.get(k).and_then(|l| l.iter().find(|(x, _)| *x == q)).map_or(f64::NAN, |(_, c)| *c),
    }
}

/// The hint of an interim checkpoint before the pilot has settled: the step error not yet read.
pub(crate) const STEP_UNREAD: &str = "步长误差尚未读出（先导进行中）";

/// One look of a ledger before its model error (`ledger`): its output, time and quantity, its estimate and target,
/// its strict bound and its parts, its step error, the bound its range settles it at (infinite where none does).
#[derive(Clone)]
struct Pending {
    output: usize,
    t: f64,
    quantity: Quantity,
    estimate: motion_stats::Estimate,
    target: f64,
    strict: f64,
    parts: [(&'static str, f64); 4],
    step: f64,
    range: f64,
}

/// Every look of a ledger before its model error, in the ledger's order (`ledger`, `Rebook`): what no model account
/// changes. Work: none counted.
fn pending(schedule: &Schedule, accounting: &Accounting, tally: &Tally, outputs: &[Outputs], hbar_over_mass: f64) -> Vec<Pending> {
    let runs = &tally.runs;
    let scales = schedule.scales;
    let n = runs.len().max(1);
    // T's rate x̄_T = X̄_T/end of the whole run (`13_node.md` §4); the rows' X̄_pop(t) per time below
    // (`Tally::held_deviation`).
    let rate = runs.iter().map(|(_, o)| o.deviation.1).sum::<f64>() / n as f64 / schedule.end;
    let kinetic = 0.5 * hbar_over_mass * accounting.model.reach().kappa_escape.powi(2);
    let dropped = &accounting.model.structure().dropped_bound;
    let slopes = Slopes::of(tally, outputs);
    let mut pending = Vec::new();
    for (k, o) in outputs.iter().enumerate() {
        if o.t == 0.0 {
            continue;
        }
        // No number where the outputs have none (fewer than two atoms held; no atom held): the bounds that read them
        // are then no number either, never zero.
        let path = o.path.map(|p| p.unwrap_or(f64::NAN));
        let strict = Strict { uncounted: o.uncounted, dropped: dropped.distance(o.t), deviation: tally.held_deviation(o.t), rate, lifted: tally.held_lift(o.t), kinetic };
        for (q, e, target) in quantities(o, &scales) {
            // |dO/dt| enters the rows' strict part alone among these (`Strict::parts`): read for them alone, its
            // own error X̄·√MSE in the look's statistics with the estimate's SE (`slope::Slopes`).
            let (slope, error) = match q {
                Quantity::Row(s) => slopes.row(s, k),
                _ => (f64::NAN, 0.0),
            };
            let e = match q {
                Quantity::Row(_) if strict.deviation > 0.0 => motion_stats::Estimate { se: e.se.map(|se| se.hypot(strict.deviation * error)), ..e },
                _ => e,
            };
            let step = step_of(accounting.settled, k, q);
            let parts = strict.parts(q, e.value, slope, path);
            let range = crate::looks::settled(o, q, &scales).unwrap_or(f64::INFINITY);
            pending.push(Pending { output: k, t: o.t, quantity: q, estimate: e, target, strict: strict.bound(q, e.value, slope, path), parts, step, range });
        }
    }
    pending
}

/// The reported quantities' looks (`looks::reported`, `Ledger::reported`): at every output after t = 0 the loss, at
/// the last each group of rows' (`Schedule::groups`) sum, each with its own account from the evidence the rows' are
/// booked on -- the statistics from the estimate's jackknife (a group's, of the sum itself, `slope::group_reads`) and
/// its slope's error (`slope::Slopes`), the loss's interval no narrower than Wilson's (`looks::interval`); the step
/// error from the pilot's paired reading (`pilot::PairRead::reported`); the model error a group's formed for the sum
/// as for a row (`ModelAccount::group`), the loss with none read (FINAL §2.9: its strict bounds alone); the strict
/// bounds a probability takes (`Strict`). No target of its own (the rows' is the unit), in no stop, count, step
/// choice, flag or total. Unread parts are no number, as a row's. Readers: the adapter's `endErrors.loss` and
/// `endErrors.groups`. Work: none counted.
pub(crate) fn reported(schedule: &Schedule, accounting: &Accounting, tally: &Tally, outputs: &[Outputs], hbar_over_mass: f64) -> Vec<Look> {
    let runs = &tally.runs;
    let n = runs.len().max(1);
    let rate = runs.iter().map(|(_, o)| o.deviation.1).sum::<f64>() / n as f64 / schedule.end;
    let kinetic = 0.5 * hbar_over_mass * accounting.model.reach().kappa_escape.powi(2);
    let dropped = &accounting.model.structure().dropped_bound;
    let slopes = Slopes::of(tally, outputs);
    let last = outputs.len().checked_sub(1);
    let groups = match last {
        Some(k) if !schedule.groups.is_empty() => crate::slope::group_reads(tally, outputs, &schedule.groups, k),
        _ => Vec::new(),
    };
    let mut looks = Vec::new();
    for (k, o) in outputs.iter().enumerate() {
        if o.t == 0.0 {
            continue;
        }
        let path = o.path.map(|p| p.unwrap_or(f64::NAN));
        let strict = Strict { uncounted: o.uncounted, dropped: dropped.distance(o.t), deviation: tally.held_deviation(o.t), rate, lifted: tally.held_lift(o.t), kinetic };
        for quantity in crate::looks::reported(Some(k) == last, schedule.groups.len()) {
            // Its slope with the slope's error, its estimate and its model error read (none of the loss).
            let ((slope, error), e, model) = match quantity {
                Quantity::Group(g) => (groups[g].0, groups[g].1, accounting.errors.and_then(|a| a.group(o.t, &schedule.groups[g]))),
                _ => (slopes.loss(k), o.loss, Some(0.0)),
            };
            let e = if strict.deviation > 0.0 { motion_stats::Estimate { se: e.se.map(|se| se.hypot(strict.deviation * error)), ..e } } else { e };
            let model = model.unwrap_or(f64::NAN) + strict.bound(quantity, e.value, slope, path);
            let step = step_of(accounting.settled, k, quantity);
            let target = crate::looks::target(o, quantity, &schedule.scales).unwrap_or(f64::NAN);
            looks.push(Look { output: k, quantity, account: Account { model, step, statistics: interval(quantity, &e, n), target, range: f64::INFINITY }, read: read_of(model, step, &e) });
        }
    }
    looks
}

/// A ledger's booked looks (`ledger`'s fifth part) for any model account: built once, a model account's own made by
/// setting the rows' A alone (`with`) -- the rest of a look (its estimate, step error, strict bound, interval, target)
/// is none of the model account's. Reader: the model error's pricing (`pilot`), which asks the count of many accounts
/// of one level: one ledger built, not one per account. Guarantee: `with(errors)` is `ledger(…, errors, …).4` bit for
/// bit (the same operations on the same numbers).
pub(crate) struct Rebook {
    pub(super) looks: Vec<Look>,
    /// Per row look: its index, its output's time and its strict bound.
    rows: Vec<(usize, f64, f64)>,
}

impl Rebook {
    /// The looks of `ledger(schedule, accounting, tally, outputs, hbar_over_mass)` but the rows' A (`accounting.errors`
    /// not read), on its looks made (`pending`, `Pendings::rebook`). Work: none counted.
    fn of(pending: Vec<Pending>, tally: &Tally) -> Rebook {
        let n = tally.runs.len().max(1);
        let mut looks = Vec::new();
        let mut rows = Vec::new();
        for p in pending {
            if matches!(p.quantity, Quantity::Row(_)) {
                rows.push((looks.len(), p.t, p.strict));
            }
            let a = 0.0 + p.strict;
            let s = interval(p.quantity, &p.estimate, n);
            looks.push(Look { output: p.output, quantity: p.quantity, account: Account { model: a, step: p.step, statistics: s, target: p.target, range: p.range }, read: read_of(a, p.step, &p.estimate) });
        }
        Rebook { looks, rows }
    }

    /// The booked looks on the model account `errors` (`ledger`: a row's A as booked, none read there no number).
    pub(crate) fn with(&self, errors: &ModelAccount) -> Vec<Look> {
        let mut looks = self.looks.clone();
        for &(i, t, strict) in &self.rows {
            let l = &mut looks[i];
            let a = errors.error(t, l.quantity).unwrap_or(f64::NAN) + strict;
            l.account.model = a;
            l.read.x = a.hypot(l.account.step);
        }
        looks
    }
}

/// The ledger of the outputs and every look's need of trajectories (spec §4, `15_stats.md` §6), the stop's verdict
/// over the looks a trajectory count can bring within (room > 0), and the looks as booked -- the rows' model error at
/// its cap, as the chase reads them: the counts the pilot and the model error's reading price (`stop_count`).
/// The ledger shows the true A (FINAL §2.7) and flags what is beyond its target (`Ledger::flag`). Hints: a population
/// whose model error is not measured (`UNMEASURED`, never booked as zero; T and the loss book
/// the strict bounds alone, FINAL §2.9), the model error's reading's own, a pilot that took its level short of the
/// targets (`Settled::short`), the step error not yet read, the looks unread, the share of the trajectories judged
/// unresolved (FINAL §2.2: the 8-state model not holding where every one is), and the first output every atom is lost
/// by.
/// Work: none counted beyond the estimates already paid for.
pub(crate) fn ledger(
    schedule: &Schedule,
    accounting: &Accounting,
    tally: &Tally,
    outputs: &[Outputs],
    hbar_over_mass: f64,
) -> (Ledger, Vec<f64>, Verdict, Option<String>, Vec<Look>, Option<f64>) {
    ledger_of(accounting, tally, outputs, pending(schedule, accounting, tally, outputs, hbar_over_mass))
}

/// A level's looks before their step error and model error (`pending`), made once: every ledger of the level on any
/// step errors and model account (`Pendings::ledger`) sets the step errors alone. Reader: the pilot's pricing, which
/// books one level's ledger on three ways' far ends and the model error's (`pilot`): the estimates, the slopes and
/// the strict bounds read once, not once per ledger. Guarantee: `ledger(…)` bit for bit (the same operations on the
/// same numbers; a look's step error is all the settled level changes in `pending`).
pub(crate) struct Pendings(Vec<Pending>);

/// The stood level's outputs and its looks (`Pendings`) as the pilot made them (their work counted there): the
/// product's first ledger is booked on them, not made again (its tally the same runs, taken). Reader: `product`.
pub(crate) struct Looked {
    pub(crate) outputs: Vec<Outputs>,
    pub(crate) pendings: Pendings,
}

impl Pendings {
    /// The level's looks (`pending` on `tally` and `outputs`; the step errors and the model account not read).
    pub(crate) fn new(schedule: &Schedule, model: &Model, tally: &Tally, outputs: &[Outputs], hbar_over_mass: f64) -> Pendings {
        Pendings(pending(schedule, &Accounting { model, errors: None, settled: None }, tally, outputs, hbar_over_mass))
    }

    /// `ledger(…, accounting, tally, outputs, …)` on these looks, each its step error from `accounting.settled`.
    /// Precondition: `tally`, `outputs` and `accounting.model` the ones the looks were made of.
    pub(crate) fn ledger(&self, accounting: &Accounting, tally: &Tally, outputs: &[Outputs]) -> (Ledger, Vec<f64>, Verdict, Option<String>, Vec<Look>, Option<f64>) {
        ledger_of(accounting, tally, outputs, self.stepped(accounting.settled))
    }

    /// The rebook (`Rebook`) of `ledger(schedule, accounting, tally, …)` on these looks, each its step error from
    /// `accounting.settled`.
    /// Precondition: as `ledger`'s.
    pub(crate) fn rebook(&self, accounting: &Accounting, tally: &Tally) -> Rebook {
        Rebook::of(self.stepped(accounting.settled), tally)
    }

    /// The looks, each its step error as `pending` sets it on `settled`.
    fn stepped(&self, settled: Option<&Settled>) -> Vec<Pending> {
        let mut pending = self.0.clone();
        for p in pending.iter_mut() {
            p.step = step_of(settled, p.output, p.quantity);
        }
        pending
    }
}

/// `ledger` on its looks made (`pending`).
fn ledger_of(accounting: &Accounting, tally: &Tally, outputs: &[Outputs], pending: Vec<Pending>) -> (Ledger, Vec<f64>, Verdict, Option<String>, Vec<Look>, Option<f64>) {
    let runs = &tally.runs;
    let n = runs.len().max(1);
    let mut looks = Vec::with_capacity(pending.len());
    let mut booked = Vec::with_capacity(pending.len());
    let mut chased = Vec::with_capacity(pending.len());
    let mut needs = vec![unseen_count()];
    let mut unmeasured: Vec<&'static str> = Vec::new();
    // The stage log's parts of the chased looks (only while it is on): (t, the model error measured, the strict terms, the need).
    let mut detail: Vec<(f64, Option<f64>, [(&'static str, f64); 4], Option<f64>)> = Vec::new();
    for p in pending {
        // The model error A: read on the rows alone (T and the loss book the strict bounds
        // alone, FINAL §2.9). A row whose A is not read is unread -- no number, never zero, never within (B9) --; before
        // any reading exists (the scout) the chase prices it at zero, the shown look still unread.
        let row = matches!(p.quantity, Quantity::Row(_));
        let measured = accounting.errors.and_then(|e| e.error(p.t, p.quantity));
        if row && measured.is_none() && !unmeasured.contains(&kind(p.quantity)) {
            unmeasured.push(kind(p.quantity));
        }
        let unread = if accounting.errors.is_none() { 0.0 } else { f64::NAN };
        let a = if row { measured.unwrap_or(unread) } else { 0.0 } + p.strict;
        // The shown account takes the true A (FINAL §2.7), the chase the booked one: a row past the cap is not chased
        // past the room it leaves, and shows -- and is flagged by -- its whole error.
        let shown = if row { accounting.errors.and_then(|e| e.reported(p.t, p.quantity)).or(measured).unwrap_or(f64::NAN) } else { 0.0 } + p.strict;
        // The step error before the pilot has settled (an interim checkpoint): priced at zero, shown unread.
        let shown_step = if accounting.settled.is_none() { f64::NAN } else { p.step };
        let s = interval(p.quantity, &p.estimate, n);
        let room = p.target * p.target - a * a - p.step * p.step;
        let look = Look {
            output: p.output,
            quantity: p.quantity,
            account: Account { model: a, step: p.step, statistics: s, target: p.target, range: p.range },
            read: read_of(a, p.step, &p.estimate),
        };
        // A look its range settles needs no trajectory (`chaseable`).
        if let Some(need) = need_on(n, s, room).filter(|x| x.is_finite() && !look.settled()) {
            needs.push(need);
        }
        // Chased (`chaseable`): room left, and read (two groups at least: an SE to carry), and not settled by its
        // range. An unread look -- a held atoms' quantity where fewer than two groups still hold one -- is not brought
        // within by a count anyone can price; it stays in the full ledger, flagged as no number.
        if chaseable(&look) {
            chased.push(look);
            if motion_core::trace::on() {
                detail.push((p.t, measured, p.parts, need_on(n, s, room)));
            }
        }
        booked.push(look);
        looks.push(Look { account: Account { model: shown, step: shown_step, ..look.account }, ..look });
    }
    // The stop's family: the looks trajectories can bring within (spec §4); one with A² + c² ≥ ε² is not chased, the
    // full ledger flags it.
    let family = Ledger::new(chased);
    let stop = family.stop();
    // The stop's own number, for the course of a running solve alone (`Pace`): the chased looks' largest total over
    // target; none where none has one.
    let over = family.tightest(1).first().map(|&(_, ratio)| ratio);
    let tight = motion_core::trace::on().then(|| trace_family(&family, &detail, looks.len(), stop));
    let mut ledger = Ledger::new(looks);
    ledger.items = items(ledger.looks());
    ledger.flag(&kind);
    let mut flag = |words: String| ledger.hints.push(words);
    if accounting.settled.is_none() {
        flag(STEP_UNREAD.to_string());
    }
    if !unmeasured.is_empty() {
        // The populations whose model error is not measured: their looks unread (above), said here why (`18_solve.md`
        // §7; the old engine's # The model).
        flag(format!("{UNMEASURED}：{}", unmeasured.join("、")));
    }
    // What the model error's reading said besides its numbers (`ModelAccount::flags`).
    for words in accounting.errors.map_or(&[][..], |e| &e.flags[..]) {
        flag(words.clone());
    }
    // The trajectories judged unresolved (the 8-state scattering rate above the physical limit, FINAL §2.2): uncounted
    // after they ended, their share booked whole in the strict bounds (`Strict::uncounted`); every one unresolved, the
    // 8-state model does not hold here -- the result is delivered all the same, flagged.
    let unresolved = runs.iter().filter(|(_, o)| matches!(o.fate, motion_step::Fate::Unresolved { .. })).count();
    if unresolved == runs.len() && unresolved > 0 {
        flag(format!("{MODEL_INVALID}：全部 {unresolved} 条轨迹的散射率超过物理上限"));
    } else if unresolved > 0 {
        flag(format!("{unresolved} 条轨迹（{:.1} %）的散射率超过物理上限，此后不计数", 100.0 * unresolved as f64 / runs.len() as f64));
    }
    if let Some(s) = accounting.settled.filter(|s| s.short) {
        let why = if s.step_errors.is_empty() { "没有可用的粗细步长对照，误差未知" } else { "取误差最小的一级" };
        flag(format!("{STEP_SHORT}：{why}（τ = {} µs）", s.tau));
    }
    // Every atom lost from some output on: said once, from the first such output. The rows (the held share times a row) are 0 there,
    // a number; the held atoms' quantities have no estimate (their looks unread, `Ledger::flag`).
    if let Some(o) = outputs.iter().find(|o| o.t > 0.0 && o.loss.value >= 1.0) {
        flag(format!("t = {} µs 起原子全部丢失", o.t));
    }
    (ledger, needs, stop, tight, booked, over)
}

/// The words of the flag of a pilot that took its level short of the targets (`Settled::short`).
pub(crate) const STEP_SHORT: &str = "步长误差未达到目标";

/// The ledger's items (the contract's `items`, shown as a table: 近似 | 估计误差 | 处理): each part of the accounts at
/// its largest share of its target over the looks that have an estimate (`Look::estimated`); none where one of them
/// has no number for that part -- unread: what has no number is none, never zero. A look with nothing to estimate (a
/// held atoms' quantity with fewer than two atoms held) is no part of an item, nor is one its range settles
/// (`Look::settled`: within its target whatever its parts, in no decision; where its range alone gives it, no value is
/// given at all, result.rs `withheld`, and the ledger's hint says it). Reader: the app's
/// table alone (adapter.rs `approximations`); no stop and no account reads it.
pub(crate) fn items(looks: &[Look]) -> Vec<Item> {
    // A part unread at one look is unread: the largest of the others would be taken for the item's (before the pilot
    // had settled, the step's share was sent as 0 and read as a true zero).
    let most = |part: &dyn Fn(&Account) -> f64| {
        looks.iter().filter(|l| l.estimated() && !l.settled()).map(|l| part(&l.account) / l.account.target).try_fold(0.0_f64, |m, x| x.is_finite().then(|| larger(m, x)))
    };
    vec![
        Item { label: "模型误差".into(), estimate: most(&|a| a.model), action: "布居实测加严格界；温度只记严格界".into() },
        Item { label: "时间步长误差".into(), estimate: most(&|a| a.step), action: "τ 与 2τ 之差".into() },
        Item { label: "统计误差".into(), estimate: most(&|a| a.statistics), action: "分组刀切".into() },
    ]
}

/// A checkpoint in a stage that runs trajectories (spec §6, `checkpoint.rs`): where one falls due, the result of the
/// runs so far -- the model's A and the pilot's c where known -- through `Progress`. Work: the estimators', not
/// counted into any decision.
pub(crate) fn interim(
    runner: &Runner,
    accounting: &Accounting,
    assembly: &Assembly,
    tally: &Tally,
    tau: f64,
    progress: &mut Progress,
    outbox: &mut Outbox,
) {
    if !outbox.due() || tally.runs.is_empty() {
        return;
    }
    let (outs, _) = tally.outputs(runner.schedule);
    let (ledger, _, _, _, _, over) = ledger(runner.schedule, accounting, tally, &outs, runner.setup.hbar_over_mass);
    outbox.read(over);
    let solution = assemble(runner.setup, runner.schedule, assembly, tally, &outs, &ledger, tau);
    if let Some(s) = progress.next(solution, tally.groups()) {
        outbox.checkpoint(s, None);
    }
}

/// The product run to the stop (spec §4). Owner: "批次与停". Precondition: `settled` the pilot's, its run-level
/// trajectories counted first (its tally taken into the run's, left empty). Guarantee: stopped with every chased look within its target, or at `MOST_TRAJECTORIES`; a checkpoint between
/// batches. Work: the trajectories', counted.
pub(crate) fn product(
    runner: &Runner,
    model: &Model,
    settled: &mut Settled,
    looked: Looked,
    errors: &ModelAccount,
    assembly: &Assembly,
    outbox: &mut Outbox,
) -> Result<(Run, Work), String> {
    let setup = runner.setup;
    let schedule = runner.schedule;
    // The pilot's run level, each new batch added as it runs: its tally taken, not copied.
    let mut tally = std::mem::take(&mut settled.tally);
    let settled: &Settled = settled;
    outbox.stage(Stage::Product { rung: settled.rung, tau: settled.tau });
    let tau = settled.tau;
    let accounting = Accounting { model, errors: Some(errors), settled: Some(settled) };
    let mut work = Work::default();
    let mut progress = Progress::default();
    let started = Instant::now();
    let pilot_n = tally.runs.len();
    outbox.pace().start_at(pilot_n);
    // The first ledger on the stood level's outputs and looks as the pilot made them (the same runs): its outputs' work
    // counted once, in the pilot.
    let mut first = Some(looked);
    loop {
        let groups = tally.groups();
        let n = tally.runs.len();
        let (outs, (ledger, needs, stop, tight, _, over)) = match first.take() {
            Some(Looked { outputs, pendings }) => {
                let booked = pendings.ledger(&accounting, &tally, &outputs);
                (outputs, booked)
            }
            None => {
                let (outs, w) = tally.outputs(schedule);
                work += w;
                let booked = ledger(schedule, &accounting, &tally, &outs, setup.hbar_over_mass);
                (outs, booked)
            }
        };
        outbox.read(over);
        let stopped = stop == Verdict::Within || n as u64 >= MOST_TRAJECTORIES;
        let size = if stopped { 0 } else { batch_size(n, &needs) };
        motion_core::trace::line("product", || {
            let next = if size == 0 { "stopped".to_string() } else { format!("{size} more") };
            format!("{n} trajectories ({} new): {next}; {}", n - pilot_n, tight.unwrap_or_default())
        });
        if size == 0 {
            return Ok((Run { tally, ledger, outputs: outs }, work));
        }
        // The checkpoint between two batches (spec §6), with the remaining time at the product's pace so far.
        let done = n - pilot_n;
        // The trajectories still to run: the largest need, no more than the cap.
        let need = needs.iter().copied().fold(0.0_f64, larger).min(MOST_TRAJECTORIES as f64);
        let remaining = (done > 0).then(|| started.elapsed().as_secs_f64() * 1e3 / done as f64 * (need - n as f64).max(size as f64));
        let solution = assemble(setup, schedule, assembly, &tally, &outs, &ledger, tau);
        if let Some(s) = progress.next(solution, groups) {
            outbox.checkpoint(s, remaining);
        }
        // A level may have run beyond its paired sample as another
        // level's companion. Continue after the complete ordered prefix.
        let numbers = numbers_of_groups(groups, groups + size / GROUP);
        // Read at the outputs as they run (`Tally::add`).
        work += runner.run_chunked(model, &numbers, tau, &mut |chunk| {
            tally.add(chunk);
            interim(runner, &accounting, assembly, &tally, tau, &mut progress, outbox)
        });
    }
}


/// The stage log's account of the stop's family (`motion_core::trace`, read only while it is on): the looks, the chased,
/// the verdict, the three tightest with their accounts, and the largest need.
fn trace_family(family: &Ledger, detail: &[(f64, Option<f64>, [(&'static str, f64); 4], Option<f64>)], looks: usize, stop: Verdict) -> String {
    let say = |i: usize, ratio: f64| {
        let (l, (t, measured, parts, need)) = (&family.looks()[i], &detail[i]);
        let strict: Vec<String> = parts.iter().filter(|(name, _)| !name.is_empty()).map(|(name, x)| format!("{name} {x:.2e}")).collect();
        format!(
            "{:?} at {t} µs: {ratio:.3} of its target {:.2e} (A {:.2e} = model {} + {}; c {:.2e}; S {:.2e}; needs {})",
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
    let tight: Vec<String> = family.tightest(3).into_iter().map(|(i, r)| say(i, r)).collect();
    format!(
        "{} looks, {} chased: {:?}; tightest {}; the largest need {}",
        looks,
        family.looks().len(),
        stop,
        tight.join("; "),
        worst_need.map_or("none".to_string(), |i| {
            format!("{:.0} trajectories, {:?} at {} µs", detail[i].3.unwrap(), family.looks()[i].quantity, detail[i].0)
        })
    )
}

#[cfg(test)]
mod tests;
