//! The quantities under a target, their targets and their accounts (`01_principles.md` §2,
//! `15_stats.md` §6; the stop itself is `motion_stats::Ledger`'s, the looks are assembled here from their owners'
//! numbers).
//!
//! - **Targets** (`01_principles.md` §2; `target`, the one place): the rows -- P = h·(the held ensemble's row), what is shown
//!   (FINAL §2.6) -- `POPULATION_TARGET` absolute; the total T δT = √((`TEMPERATURE_TARGET`·T)² +
//!   T_sc²). Nothing else is under a target (the user, 2026-12-04: the mean velocity and the push are no controlled
//!   output); per-axis T is shown, not judged. The loss and the groups' sums are reported (`reported`): booked as a
//!   row is, against the rows' target as their unit, judged by nothing.
//! - **The held share** (FINAL_8state_pipeline §2.6, §2.9; the old engine's `step_error` and `temperature_account`):
//!   T describes the atoms still held, so its error counts at the held share 1 − L --
//!   E·(1 − L) within ε, written once as the target ε/(1 − L). Every term of their accounts (A, c, S) and the pilot's
//!   step reads are taken against it. The rows need no weight: a shown row is the held share h times the held
//!   ensemble's row (`motion_stats::estimate`), the held share already in it.
//! - **The held atoms' quantity** (`held_atoms`): T has no estimate with fewer than two atoms held; its looks are
//!   there all the same, unread (`quantities`).
//! - **T's range** (`settled`; the user, 2026-12-09: no temperature is owed where nearly every atom is lost): the exact
//!   total T lies in [0, T_max], T_max the held atoms' ceiling (`motion_core::units::held_ceiling`: a held atom's
//!   kinetic energy is at most the trap's depth, that being what lost means), and the estimate is never below zero; so
//!   T's whole error is at most R = max(T̂, T_max − T̂), whatever the step, the count and the model. Where R is within
//!   T's target -- h·R ≤ δT, the held share h small -- the look is settled by its range: booked no more than R
//!   (`motion_stats::Account::range`), read by the pilot for its account alone and in none of its decisions, chased by
//!   no count. Every quantity's error is bounded by its range so; only T's can be within its target, its target
//!   growing as 1/h while the rows' and the loss's stay at `POPULATION_TARGET` against a range of at least 1/2.
//! - **T_sc** = max(`SUB_DOPPLER_RECOILS`·T_rec, ħω̄/2k_B) (`motion_core::units::temperature_floor`), k_B·T_rec =
//!   (ħk)²/m at the atom's D2 photon (`Atom::recoil_wave_number`), ω̄ the reported trap's lab-axis mean: the atom's
//!   number, read off no batch (FINAL §2.9: the floor does not hang on what a batch happened to emit; the user,
//!   2026-12-09: T changes only where the light scatters, so a run that scatters nothing has no T error to floor). One
//!   number a run (`Schedule::scales`), the drop's choice priced against its recoil part (motion-model
//!   `TemperatureScale`).
//! - **An account** E² = A² + c² + S² (`15_stats.md` §6): A the model error (`ModelAccount`) plus the strict
//!   bounds -- the uncounted share u on the probabilities, booked whole (`15_stats.md` §2.3); the dropped tier's
//!   distance D (`DropBound::distance`); T's share move (`Estimate::moved`, w = u + D/(1 − D)); the table nodes'
//!   deviation (`13_node.md` §4: the rows by X̄_pop·|dO/dt|, T by x̄_T·T, X̄(t) the held atoms' mean ∫x dt to the time
//!   and x̄ = X̄/end of the whole run); the lift's tail on
//!   the rows (`Reading::lifted`, the held readings' bounds over the counted trajectories). c the step error the pilot read
//!   for the look, S the look's own interval, at one look (`own_interval`; the old engine's `shown_statistics` and
//!   `interval`): the account is each look's own statement of its error, the error the result shows, and the stop
//!   judges it against the target (FINAL §2.8).
//! - **The reading** of a look (`Look::read`, `read_of`): x = √(A² + c²), its SE the estimate's, ν the groups read
//!   less one -- what the product's chased looks and the pilot's count carry to another N.

use motion_core::units::{CONFIDENCE, POPULATION_TARGET, TEMPERATURE_TARGET};
use motion_core::{gamma_upper, Vec3};
use motion_core::larger;
use motion_stats::{sidak, student_t_quantile, wilson, Estimate, Outputs, Quantity, Read};

/// T's floor and ceiling of a run (spec intro).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Scales {
    /// T_sc (µK).
    pub t_sc: f64,
    /// T_max (µK), the held atoms' ceiling (`motion_core::units::held_ceiling`, T's range): infinite until the
    /// model's depth sets it (the solve, on its model's escape momentum).
    pub ceiling: f64,
}

impl Scales {
    /// The scales from the atom's D2 photon's wave number (rad/µm), the reported trap's lab-axis frequencies (rad/µs)
    /// and ħ/m (µm²/µs); no ceiling yet.
    pub fn of(wave_number: f64, frequencies: Vec3, hbar_over_mass: f64) -> Scales {
        Scales { t_sc: motion_core::units::temperature_floor(wave_number, frequencies, hbar_over_mass), ceiling: f64::INFINITY }
    }
}

/// The two-sided normal tail at the confidence z, P(|N| > z) = Q(1/2, z²/2).
/// A group's value in the outputs: its rows' sum.
pub(crate) fn group_value(o: &Outputs, members: &[usize]) -> Option<f64> {
    members.iter().map(|&s| o.rows.get(s).map(|e| e.value)).sum()
}

pub(crate) fn two_sided_tail() -> f64 {
    gamma_upper(0.5, 0.5 * CONFIDENCE * CONFIDENCE).0
}

/// The t quantile of one look among m at ν degrees of freedom: Student t at the upper half of the Šidák tail.
pub(crate) fn quantile(nu: f64, looks: usize) -> f64 {
    student_t_quantile(nu, 0.5 * sidak(two_sided_tail(), looks.max(1)))
}

/// Every quantity under a target at an output after t = 0: its estimate and its target (`target`), in one order --
/// the rows, the total T. A held atoms' quantity the outputs have no estimate of (fewer than two atoms held, `motion_stats::estimate`)
/// is among them all the same, as `UNESTIMATED` with no target (NaN): a look with neither value nor error, unread
/// (`Look::estimated`), never left out of the ledger and never read as zero.
pub(crate) fn quantities(o: &Outputs, scales: &Scales) -> Vec<(Quantity, Estimate, f64)> {
    let mut order: Vec<Quantity> = (0..o.rows.len()).map(Quantity::Row).collect();
    order.push(Quantity::Temperature);
    order
        .into_iter()
        .filter_map(|q| match (estimate_of(o, q), target(o, q, scales)) {
            (Some(e), Some(t)) => Some((q, e, t)),
            (None, _) if held_atoms(q) => Some((q, UNESTIMATED, f64::NAN)),
            _ => None,
        })
        .collect()
}

/// The quantities reported but under no target at an output after t = 0 (spec intro), in one order: the loss, then
/// at the `last` output each of the `groups` groups of rows' sum. Read and booked as a controlled quantity is -- the
/// pilot's paired step reading, the strict bounds, the own interval -- in no stop, count, step choice, flag or total
/// (`Ledger::reported`).
pub(crate) fn reported(last: bool, groups: usize) -> Vec<Quantity> {
    let mut order = vec![Quantity::Loss];
    if last {
        order.extend((0..groups).map(Quantity::Group));
    }
    order
}

/// The estimate of a held atoms' quantity where the outputs have none: no value, no SE, no group.
pub(crate) const UNESTIMATED: Estimate = Estimate { value: f64::NAN, se: None, groups: 0 };

/// A quantity of the held atoms alone (T: none with fewer than two atoms held), as against
/// the rows and the loss (over every counted trajectory).
pub(crate) fn held_atoms(q: Quantity) -> bool {
    !matches!(q, Quantity::Row(_) | Quantity::Loss)
}

/// A quantity's estimate in the outputs; none where they do not read it.
pub(crate) fn estimate_of(o: &Outputs, q: Quantity) -> Option<Estimate> {
    match q {
        Quantity::Row(s) => o.rows.get(s).copied(),
        Quantity::Loss => Some(o.loss),
        Quantity::Temperature => o.temperature_total,
        // Not the outputs' own: its value is `group_value`, its statistics `slope::group_reads`'.
        Quantity::Group(_) => None,
    }
}

/// A quantity's target at an output, of the outputs `o` there (spec intro): the population target on the rows and
/// the loss; T's δT over the held share 1 − L. None where the outputs do not read the quantity or nothing is held.
/// The one place a target is written: the pilot, the ledger and the result take it here.
pub(crate) fn target(o: &Outputs, q: Quantity, scales: &Scales) -> Option<f64> {
    let held = |x: f64| held_target(x, 1.0 - o.loss.value);
    match q {
        Quantity::Row(s) => o.rows.get(s).map(|_| POPULATION_TARGET),
        Quantity::Loss | Quantity::Group(_) => Some(POPULATION_TARGET),
        Quantity::Temperature => o.temperature_total.and_then(|t| held(temperature_target(t.value, scales.t_sc))),
    }
}

/// A held atoms' quantity's target ε over the held share h (spec intro): ε/h; none where nothing is held.
pub(crate) fn held_target(target: f64, held: f64) -> Option<f64> {
    (held > 0.0).then(|| target / held)
}

/// The bound R a look's range puts on its whole error where it settles the look (spec intro, "T's range"): for the
/// total T, R = max(T̂, T_max − T̂) where R is within T's target at the outputs `o`; none elsewhere, and for every other
/// quantity. Readers: the pilot (a settled look in no decision) and the ledger (`motion_stats::Account::range`).
pub(crate) fn settled(o: &Outputs, q: Quantity, scales: &Scales) -> Option<f64> {
    let Quantity::Temperature = q else { return None };
    let t = o.temperature_total?.value;
    let range = t.max(scales.ceiling - t);
    target(o, q, scales).filter(|&unit| range <= unit).map(|_| range)
}

/// δT = √((ε_T·T)² + T_sc²) (µK).
pub(crate) fn temperature_target(t: f64, t_sc: f64) -> f64 {
    (TEMPERATURE_TARGET * t).hypot(t_sc)
}

/// A look's own interval S, at one look (spec intro): Student t at the two-sided tail times the SE; unbounded where
/// unread (fewer than two groups).
pub(crate) fn own_interval(estimate: &Estimate) -> f64 {
    estimate.interval(two_sided_tail(), 1).unwrap_or(f64::INFINITY)
}

/// The trajectories a look needs (`18_solve.md` §4; the old engine's `Look::need`, solve.rs l.5358–5367): its interval
/// S at one look (`interval`) -- falling as N^{−1/2} -- within its room ε² − A² − c², from the n trajectories it is
/// read on: n·S²/room. None where no room is left (the look is not chased); unbounded where the interval is unread.
/// (One look's interval, as the account's and the stop's: AUDIT2_FINAL D9.)
pub(crate) fn need_on(n: usize, s: f64, room: f64) -> Option<f64> {
    (room > 0.0).then(|| n as f64 * s * s / room)
}

/// A look's interval S on n trajectories (spec intro): its own (`own_interval`); the loss's no narrower than
/// Wilson's on its events (FINAL §5 item 7; LIMIT_F5 §2.2): the farther end of `motion_stats::wilson` at the rate
/// p̂·n hits from p̂. Few events read a jackknife too narrow (none at p̂ = 0); many events, the jackknife rules.
pub(crate) fn interval(q: Quantity, estimate: &Estimate, n: usize) -> f64 {
    let own = own_interval(estimate);
    if q != Quantity::Loss || n == 0 {
        return own;
    }
    let p = estimate.value;
    let (low, high) = wilson(p * n as f64, n as f64, CONFIDENCE);
    own.max(larger(high - p, p - low))
}

/// The model error A of the populations at the output times (FINAL §2.7, the reading of one more order,
/// `model_error.rs`). The rows' A unread makes the look unread (`product::ledger`: no number, never booked as zero,
/// never within) and is said in a hint (`UNMEASURED`).
/// T and the loss have no model reading (FINAL §2.9): their A is the strict bounds alone,
/// unflagged.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ModelAccount {
    /// Per output time (µs, ascending) each quantity's A as booked (min(A, ε/√2)) and as read (the true A), in one
    /// order at every time: the booked one prices the pilot and the product's chase (the room the step error and the
    /// statistics keep), the read one is the shown error's and the flags' (FINAL §2.7: the true A is reported).
    pub times: Vec<(f64, Vec<(Quantity, f64, f64)>)>,
    /// Per time of `times`, per row in the rows' order: the structure's reading and the fold's, each with its sign,
    /// and the rest of the row's A (the intervals' half widths, the next order's change, the thinning's errors).
    /// Reader: `group`.
    pub parts: Vec<Vec<(f64, f64, f64)>>,
    /// What the reading says besides its numbers (`MODEL_INVALID`, `MODEL_READ_FAILED`): the ledger
    /// flags each (reader: `product::ledger`, then the result's notes).
    pub flags: Vec<String>,
    /// The rows' two lines (`model_error.rs`): the largest true A of the 8-state structure's and of the fold's, each
    /// over the population target; none where nothing is read. Reader: the result's notes (`result::account_notes`).
    pub lines: Option<(f64, f64)>,
}

impl ModelAccount {
    /// A quantity's A as booked at output time t (the schedule's own number); none where it is not read there -- an
    /// output where fewer than two trajectories were counted borrows no neighbour's value (`UNMEASURED`). Work: none
    /// counted.
    pub fn error(&self, t: f64, quantity: Quantity) -> Option<f64> {
        self.at(t, quantity, |(_, booked, _)| booked)
    }
    /// A quantity's A as read (uncapped) at output time t, as `error` reads it. Work: none counted.
    pub fn reported(&self, t: f64, quantity: Quantity) -> Option<f64> {
        self.at(t, quantity, |(_, _, read)| read)
    }
    /// The true A of the sum of the rows `members` at output time t, formed as a row's: the readings are linear in
    /// the rows, so the sum's reading is the readings' sum with their signs (the structure's and the fold's each),
    /// its size taken after; the rest of each row's A -- half widths and changes, each a size already -- is added
    /// whole, a bound. None where the rows are not read there. Work: none counted.
    pub fn group(&self, t: f64, members: &[usize]) -> Option<f64> {
        let parts = self.parts.get(self.times.binary_search_by(|e| e.0.total_cmp(&t)).ok()?)?;
        let (mut structure, mut fold, mut rest) = (0.0, 0.0, 0.0);
        for &s in members {
            let p = parts.get(s)?;
            structure += p.0;
            fold += p.1;
            rest += p.2;
        }
        Some(structure.abs() + fold.abs() + rest)
    }
    fn at(&self, t: f64, quantity: Quantity, pick: fn((Quantity, f64, f64)) -> f64) -> Option<f64> {
        // The times ascend: found by halving, not by a search over every output (each ledger asks once per row look).
        let (_, entries) = &self.times[self.times.binary_search_by(|e| e.0.total_cmp(&t)).ok()?];
        entries.iter().find(|e| e.0 == quantity).map(|e| pick(*e))
    }
}

/// The words of the flag and the notes for the populations whose model error is not measured (the old engine's
/// "模型误差尚未测得", solve.rs # The model).
pub(crate) const UNMEASURED: &str = "模型误差尚未测得";

/// The flag of the early signal (FINAL §2.7): the 8-state expansion does not converge on the first group's starts.
pub(crate) const MODEL_INVALID: &str = "8 态模型在这里不成立";

/// The flag of a model error reading that failed in part or whole (F not built, a point not made).
pub(crate) const MODEL_READ_FAILED: &str = "模型误差读法失败";

/// A quantity's kind in words, for the flag.
pub(crate) fn kind(q: Quantity) -> &'static str {
    match q {
        Quantity::Row(_) => "布居",
        Quantity::Loss => "丢失",
        Quantity::Temperature => "温度",
        Quantity::Group(_) => "布居之和",
    }
}

/// The strict bounds besides A at one output (spec intro).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Strict {
    /// The uncounted share u.
    pub uncounted: f64,
    /// The dropped tier's distance D at the output.
    pub dropped: f64,
    /// X̄_pop(t) (µs) at the output (the rows' and the loss's), and x̄_T (T's).
    pub deviation: f64,
    pub rate: f64,
    /// The lift's tail on the shown rows at the output: Σ over the held readings of `Reading::lifted` over the counted
    /// trajectories (the rows' estimator's own sum and count).
    pub lifted: f64,
    /// K_max (rad/µs) of the share move.
    pub kinetic: f64,
}

impl Strict {
    /// The strict part of a quantity's account. `estimate` its estimate; `slope` |dO/dt| of the quantity at the
    /// output (`slope::Slopes`: the local line at its window of least error); `path` the cloud's path ‖x̄_P‖ per axis (`Outputs::path`, √(rad/µs)).
    pub fn bound(&self, quantity: Quantity, estimate: f64, slope: f64, path: [f64; 3]) -> f64 {
        self.parts(quantity, estimate, slope, path).iter().fold(0.0, |sum, (_, x)| sum + x)
    }
    /// The strict part's terms, named, in the order `bound` sums them (unused terms zero): the stage log shows them.
    pub fn parts(&self, quantity: Quantity, estimate: f64, slope: f64, path: [f64; 3]) -> [(&'static str, f64); 4] {
        const NONE: (&str, f64) = ("", 0.0);
        match quantity {
            // A group's sum is a probability as a row is: the same bounds, each whole.
            Quantity::Row(_) | Quantity::Group(_) => [("uncounted", self.uncounted), ("dropped", self.dropped), ("X̄·|dO/dt|", self.deviation * slope), ("lift", self.lifted)],
            Quantity::Loss => [("uncounted", self.uncounted), ("dropped", self.dropped), ("X̄·|dO/dt|", self.deviation * slope), NONE],
            Quantity::Temperature => {
                let w = self.uncounted + self.dropped / (1.0 - self.dropped).max(f64::MIN_POSITIVE);
                let moved: f64 = path.iter().map(|&x| Estimate::moved(w.min(1.0), self.kinetic, x)).sum::<f64>() / 3.0;
                [("share move", moved), ("x̄_T·T", self.rate * estimate.abs()), NONE, NONE]
            }
        }
    }
}

/// The reading of a look (spec intro). A look without an SE (fewer than two groups read it) carries an infinite SE,
/// its degrees of freedom infinite too: not chased, and its S no number, so the ledger flags it.
pub(crate) fn read_of(model: f64, step: f64, estimate: &Estimate) -> Read {
    match estimate.se {
        Some(se) if estimate.groups >= 2 => Read { x: model.hypot(step), se, nu: (estimate.groups - 1) as f64 },
        _ => Read { x: model.hypot(step), se: f64::INFINITY, nu: f64::INFINITY },
    }
}

#[cfg(test)]
mod tests;
