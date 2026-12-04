//! The quantities under a target, their targets and their accounts (`01_principles.md` §2,
//! `15_stats.md` §6; the stop itself is `motion_stats::Ledger`'s, the looks are assembled here from their owners'
//! numbers).
//!
//! - **Targets** (`01_principles.md` §2; `target`, the one place): the rows -- the held atom's populations p, what
//!   is shown (FINAL §2.6) -- and the loss `POPULATION_TARGET` absolute; the total T δT = √((`TEMPERATURE_TARGET`·T)² +
//!   T_sc²); per axis the push and the mean velocity `TEMPERATURE_TARGET` relative, with the floors v_sc = √(k_B·T_sc/m)
//!   and v_sc/h, h the axis's window half width.
//! - **The held share** (FINAL_8state_pipeline §2.6, §2.9; the old engine's `step_error` and `temperature_account`):
//!   T, the velocity and the push describe the atoms still held, so their error counts at the held share 1 − L --
//!   E·(1 − L) within ε, written once as the target ε/(1 − L). Every term of their accounts (A, c, S) and the pilot's
//!   step reads are taken against it. The rows are judged as shown: p's own error against ε, unweighted (the app and
//!   the population accuracy judge the shown p's error against ε).
//! - **The held atoms' quantities** (`held_atoms`): the rows, T, the velocity and the push have no estimate with fewer
//!   than two atoms held; their looks are there all the same, unread (`quantities`).
//! - **T_sc** = max(`SUB_DOPPLER_RECOILS`·T_rec, ħω̄/2k_B), k_B·T_rec = (ħk)²/m at the mean k² of the photons the
//!   trajectories' jumps emitted (`Outcome::photon_k2`/`Outcome::jumps`), ω̄ the reported trap's lab-axis mean; where
//!   the trajectories emit no photon, T_rec has no reading and T_sc = ħω̄/2k_B, the floor that needs none (FINAL §2.9:
//!   the floor does not hang on what a batch happened to emit).
//! - **An account** E² = A² + c² + S² (`15_stats.md` §6): A the model error (`ModelAccount`) plus the strict
//!   bounds -- the uncounted share u on the loss and u/(h + u) on the rows, h the held share, booked whole
//!   (`15_stats.md` §2.3); the dropped tier's
//!   distance D (`DropBound::distance`); T's share move (`Estimate::moved`, w = u + D/(1 − D)); the table nodes'
//!   deviation (`13_node.md` §4: the rows by X̄_pop·|dO/dt|, T by x̄_T·T, the push by (x̄_pop + x̄_T)·|ā|, the velocity by
//!   (X̄_pop + X̄_T)·|ā|, X̄(t) the held atoms' mean ∫x dt to the time and x̄ = X̄/end of the whole run); the lift's tail on
//!   the rows (`Reading::lifted`, the held readings' mean bound). c the step error the pilot read
//!   for the look, S the look's own interval, at one look (`own_interval`; the old engine's `shown_statistics` and
//!   `interval`): the account is each look's own statement of its error, the error the result shows, and the stop
//!   judges it against the target (FINAL §2.8).
//! - **The reading** of a look (`Look::read`, `read_of`): x = √(A² + c²), its SE the estimate's, ν the groups read
//!   less one -- what the product's chased looks and the pilot's count carry to another N.

use motion_core::units::{
    CONFIDENCE, KT_PER_UK, POPULATION_TARGET, SUB_DOPPLER_RECOILS, TEMPERATURE_TARGET,
};
use motion_core::{gamma_upper, Vec3};
use motion_core::larger;
use motion_stats::{sidak, student_t_quantile, wilson, Estimate, Outputs, Quantity, Read};

/// T's and the velocity's floors of a run (spec intro).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Scales {
    /// T_sc (µK).
    pub t_sc: f64,
    /// v_sc = √(k_B·T_sc/m) (µm/µs = m/s).
    pub v_sc: f64,
}

impl Scales {
    /// The scales from the mean emitted k² (none without a photon), the reported trap's lab-axis frequencies
    /// (rad/µs) and ħ/m (µm²/µs).
    pub fn of(photon_k2: Option<f64>, frequencies: Vec3, hbar_over_mass: f64) -> Scales {
        let trap = (frequencies[0] + frequencies[1] + frequencies[2]) / 3.0 / (2.0 * KT_PER_UK);
        let t_sc = match photon_k2 {
            None => trap,
            Some(k2) => (SUB_DOPPLER_RECOILS * hbar_over_mass * k2 / KT_PER_UK).max(trap),
        };
        Scales { t_sc, v_sc: (KT_PER_UK * t_sc * hbar_over_mass).sqrt() }
    }
}

/// The two-sided normal tail at the confidence z, P(|N| > z) = Q(1/2, z²/2).
pub(crate) fn two_sided_tail() -> f64 {
    gamma_upper(0.5, 0.5 * CONFIDENCE * CONFIDENCE).0
}

/// The t quantile of one look among m at ν degrees of freedom: Student t at the upper half of the Šidák tail.
pub(crate) fn quantile(nu: f64, looks: usize) -> f64 {
    student_t_quantile(nu, 0.5 * sidak(two_sided_tail(), looks.max(1)))
}

/// Every quantity under a target at an output after t = 0: its estimate and its target (`target`), in one order --
/// the rows, the loss, the total T, per axis the velocity and the push. `halves` the output's window half widths per
/// axis. A held atoms' quantity the outputs have no estimate of (fewer than two atoms held, `motion_stats::estimate`)
/// is among them all the same, as `UNESTIMATED` with no target (NaN): a look with neither value nor error, unread
/// (`Look::estimated`), never left out of the ledger and never read as zero.
pub(crate) fn quantities(o: &Outputs, halves: [f64; 3], scales: &Scales) -> Vec<(Quantity, Estimate, f64)> {
    let mut order: Vec<Quantity> = (0..o.rows.len()).map(Quantity::Row).collect();
    order.push(Quantity::Loss);
    order.push(Quantity::Temperature);
    for a in 0..3 {
        order.push(Quantity::Velocity(a));
        order.push(Quantity::Push(a));
    }
    order
        .into_iter()
        .filter_map(|q| match (estimate_of(o, q), target(o, q, halves, scales)) {
            (Some(e), Some(t)) => Some((q, e, t)),
            (None, _) if held_atoms(q) => Some((q, UNESTIMATED, f64::NAN)),
            _ => None,
        })
        .collect()
}

/// The estimate of a held atoms' quantity where the outputs have none: no value, no SE, no group.
pub(crate) const UNESTIMATED: Estimate = Estimate { value: f64::NAN, se: None, groups: 0 };

/// A quantity of the held atoms alone (the rows, T, the velocity, the push: none with fewer than two atoms held), as
/// against the loss (over every counted trajectory).
pub(crate) fn held_atoms(q: Quantity) -> bool {
    !matches!(q, Quantity::Loss)
}

/// A quantity's estimate in the outputs; none where they do not read it.
pub(crate) fn estimate_of(o: &Outputs, q: Quantity) -> Option<Estimate> {
    match q {
        Quantity::Row(s) => o.rows.get(s).copied().flatten(),
        Quantity::Loss => Some(o.loss),
        Quantity::Temperature => o.temperature_total,
        Quantity::Velocity(a) => o.velocity[a],
        Quantity::Push(a) => o.push[a],
    }
}

/// A quantity's target at an output, of the outputs `o` there (spec intro): the population target on the rows and
/// the loss; T's δT, the velocity's and the push's relative targets with their floors -- the push's over the axis's
/// window half width `halves` there --, each over the held share 1 − L. None where the outputs do not read the
/// quantity or nothing is held. The one place a target is written: the pilot, the ledger and the result take it here.
pub(crate) fn target(o: &Outputs, q: Quantity, halves: [f64; 3], scales: &Scales) -> Option<f64> {
    let held = |x: f64| held_target(x, 1.0 - o.loss.value);
    match q {
        Quantity::Row(s) => o.rows.get(s).copied().flatten().map(|_| POPULATION_TARGET),
        Quantity::Loss => Some(POPULATION_TARGET),
        Quantity::Temperature => o.temperature_total.and_then(|t| held(temperature_target(t.value, scales.t_sc))),
        Quantity::Velocity(a) => o.velocity[a].and_then(|v| held(relative_target(v.value, scales.v_sc))),
        Quantity::Push(a) => o.push[a].and_then(|p| held(relative_target(p.value, scales.v_sc / halves[a]))),
    }
}

/// A held atoms' quantity's target ε over the held share h (spec intro): ε/h; none where nothing is held.
pub(crate) fn held_target(target: f64, held: f64) -> Option<f64> {
    (held > 0.0).then(|| target / held)
}

/// δT = √((ε_T·T)² + T_sc²) (µK).
pub(crate) fn temperature_target(t: f64, t_sc: f64) -> f64 {
    (TEMPERATURE_TARGET * t).hypot(t_sc)
}

/// max(ε_T·|x|, floor).
pub(crate) fn relative_target(x: f64, floor: f64) -> f64 {
    (TEMPERATURE_TARGET * x.abs()).max(floor)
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
/// T, the loss, the velocity and the push have no model reading (FINAL §2.9): their A is the strict bounds alone,
/// unflagged.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ModelAccount {
    /// Per output time (µs, ascending) each quantity's A as booked (min(A, ε/√2)) and as read (the true A), in one
    /// order at every time: the booked one prices the pilot and the product's chase (the room the step error and the
    /// statistics keep), the read one is the shown error's and the flags' (FINAL §2.7: the true A is reported).
    pub times: Vec<(f64, Vec<(Quantity, f64, f64)>)>,
    /// What the reading says besides its numbers (`MODEL_INVALID`, `MODEL_CAPPED`, `MODEL_READ_FAILED`): the ledger
    /// flags each (reader: `product::ledger`, then the result's notes).
    pub flags: Vec<String>,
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
    fn at(&self, t: f64, quantity: Quantity, pick: fn((Quantity, f64, f64)) -> f64) -> Option<f64> {
        let (_, entries) = self.times.iter().find(|e| e.0 == t)?;
        entries.iter().find(|e| e.0 == quantity).map(|e| pick(*e))
    }
}

/// The words of the flag and the notes for the populations whose model error is not measured (the old engine's
/// "模型误差尚未测得", solve.rs # The model).
pub(crate) const UNMEASURED: &str = "模型误差尚未测得";

/// The flag of the early signal (FINAL §2.7): the 8-state expansion does not converge on the first group's starts.
pub(crate) const MODEL_INVALID: &str = "8 态模型在这里不成立";

/// The flag of the rows whose model error passes the cap ε/√2 (FINAL §2.7): booked at the cap, the target not reached
/// for the model's reason.
pub(crate) const MODEL_CAPPED: &str = "目标未达到，原因是模型误差";

/// The flag of a model error reading that failed in part or whole (F not built, a point not made).
pub(crate) const MODEL_READ_FAILED: &str = "模型误差读法失败";

/// A quantity's kind in words, for the flag.
pub(crate) fn kind(q: Quantity) -> &'static str {
    match q {
        Quantity::Row(_) => "布居",
        Quantity::Loss => "丢失",
        Quantity::Temperature => "温度",
        Quantity::Push(_) => "推力",
        Quantity::Velocity(_) => "平均速度",
    }
}

/// The strict bounds besides A at one output (spec intro).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Strict {
    /// The uncounted share u.
    pub uncounted: f64,
    /// The held share of all trajectories h = (1 − L)(1 − u): the rows' uncounted bound is u/(h + u) (they could all
    /// be held, at any ρ: p moves by at most their share of the held).
    pub held: f64,
    /// The dropped tier's distance D at the output.
    pub dropped: f64,
    /// X̄_pop(t), X̄_T(t) (µs) at the output, and x̄_pop, x̄_T.
    pub deviation: (f64, f64),
    pub rate: (f64, f64),
    /// The lift's tail on the rows at the output: the held readings' mean `Reading::lifted` (the rows' estimator's own
    /// sum and count, over the held atoms).
    pub lifted: f64,
    /// K_max (rad/µs) of the share move.
    pub kinetic: f64,
}

impl Strict {
    /// The strict part of a quantity's account. `estimate` its estimate; `slope` |dO/dt| of the quantity at the
    /// output; `push` |ā| per axis; `path` the cloud's path ‖x̄_P‖ per axis (`Outputs::path`, √(rad/µs)).
    pub fn bound(&self, quantity: Quantity, estimate: f64, slope: f64, push: [f64; 3], path: [f64; 3]) -> f64 {
        self.parts(quantity, estimate, slope, push, path).iter().fold(0.0, |sum, (_, x)| sum + x)
    }
    /// The strict part's terms, named, in the order `bound` sums them (unused terms zero): the stage log shows them.
    pub fn parts(&self, quantity: Quantity, estimate: f64, slope: f64, push: [f64; 3], path: [f64; 3]) -> [(&'static str, f64); 4] {
        const NONE: (&str, f64) = ("", 0.0);
        match quantity {
            Quantity::Row(_) => {
                let uncounted = if self.uncounted > 0.0 { self.uncounted / (self.held + self.uncounted) } else { 0.0 };
                [("uncounted", uncounted), ("dropped", self.dropped), ("X̄·|dO/dt|", self.deviation.0 * slope), ("lift", self.lifted)]
            }
            Quantity::Loss => [("uncounted", self.uncounted), ("dropped", self.dropped), ("X̄·|dO/dt|", self.deviation.0 * slope), NONE],
            Quantity::Temperature => {
                let w = self.uncounted + self.dropped / (1.0 - self.dropped).max(f64::MIN_POSITIVE);
                let moved: f64 = path.iter().map(|&x| Estimate::moved(w.min(1.0), self.kinetic, x)).sum::<f64>() / 3.0;
                [("share move", moved), ("x̄_T·T", self.rate.1 * estimate.abs()), NONE, NONE]
            }
            Quantity::Push(a) => [("x̄·|ā|", (self.rate.0 + self.rate.1) * push[a]), NONE, NONE, NONE],
            Quantity::Velocity(a) => [("X̄·|ā|", (self.deviation.0 + self.deviation.1) * push[a]), NONE, NONE, NONE],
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
