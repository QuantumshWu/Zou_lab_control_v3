//! The quantities under a target, their targets and their accounts (skeleton-added file: `01_principles.md` §2,
//! `15_stats.md` §6; the stop itself is `motion_stats::Ledger`'s, the looks are assembled here from their owners'
//! numbers).
//!
//! - **Targets** (`01_principles.md` §2): the shown rows and the loss `POPULATION_TARGET` absolute; the total T
//!   δT = √((`TEMPERATURE_TARGET`·T)² + T_sc²); per axis the push and the mean velocity `TEMPERATURE_TARGET` relative,
//!   with the floors v_sc = √(k_B·T_sc/m) and v_sc/h, h the axis's window half width.
//! - **T_sc** = max(`SUB_DOPPLER_RECOILS`·T_rec, ħω̄/2k_B), k_B·T_rec = (ħk)²/m at the mean k² of the photons the
//!   trajectories' jumps emitted (`Outcome::photon_k2`/`Outcome::jumps`), ω̄ the reported trap's lab-axis mean; zero in a
//!   scene whose trajectories emit no photon.
//! - **An account** E² = A² + c² + S² (`15_stats.md` §6): A the model error (`ModelAccount`) plus the strict
//!   bounds -- the uncounted share u on the probabilities, booked whole (`15_stats.md` §2.3); the dropped tier's
//!   distance D (`DropBound::distance`); T's share move (`Estimate::moved`, w = u + D/(1 − D)); the table nodes'
//!   deviation (`13_node.md` §4: the rows by X̄_pop·|dO/dt|, T by x̄_T·T, the push by (x̄_pop + x̄_T)·|ā|, the velocity by
//!   (X̄_pop + X̄_T)·|ā|, X̄(t) the held atoms' mean ∫x dt to the time and x̄ = X̄/end of the whole run); the lift's tail on
//!   the rows (`Reading::lifted`, the held readings' bounds over the counted trajectories); the explicit model's fast
//!   part of the force noise (`Outcome::fast_account`, the K_f map's error and the white-noise approximation's, ∫x dt
//!   alike) on T by x̄·T, beside the node deviation -- the old engine's "optical" item, now a model error in A. c the step error the pilot read
//!   for the look, S the look's own interval, at one look (`own_interval`; the old engine's `shown_statistics` and
//!   `interval`): the account is each look's own statement of its error; the family's Šidák tail is the evidence's.
//! - **The evidence** of a look (`Look::read`): x = √(A² + c²), its SE the estimate's, ν the groups read less one; the
//!   ledger judges it against the target.

use motion_core::units::{
    CONFIDENCE, KT_PER_UK, POPULATION_TARGET, SUB_DOPPLER_RECOILS, TEMPERATURE_TARGET,
};
use motion_core::{gamma_upper, Vec3};
use motion_stats::{sidak, student_t_quantile, Estimate, Outputs, Quantity, Read};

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
        let t_sc = match photon_k2 {
            None => 0.0,
            Some(k2) => {
                let recoil = hbar_over_mass * k2 / KT_PER_UK;
                let mean = (frequencies[0] + frequencies[1] + frequencies[2]) / 3.0;
                (SUB_DOPPLER_RECOILS * recoil).max(mean / (2.0 * KT_PER_UK))
            }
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

/// Every quantity under a target at an output after t = 0: its estimate and its target (spec intro). `halves` the
/// output's window half widths per axis.
pub(crate) fn quantities(o: &Outputs, halves: [f64; 3], scales: &Scales) -> Vec<(Quantity, Estimate, f64)> {
    let mut all = Vec::with_capacity(o.rows.len() + 8);
    for (s, e) in o.rows.iter().enumerate() {
        all.push((Quantity::Row(s), *e, POPULATION_TARGET));
    }
    all.push((Quantity::Loss, o.loss, POPULATION_TARGET));
    if let Some(t) = o.temperature_total {
        all.push((Quantity::Temperature, t, temperature_target(t.value, scales.t_sc)));
    }
    for a in 0..3 {
        if let Some(v) = o.velocity[a] {
            all.push((Quantity::Velocity(a), v, relative_target(v.value, scales.v_sc)));
        }
        if let Some(p) = o.push[a] {
            all.push((Quantity::Push(a), p, relative_target(p.value, scales.v_sc / halves[a])));
        }
    }
    all
}

/// The quantities under a target an analysis time looks at (`15_stats.md` §5–§6): the shown rows, the loss and the
/// total T (its axes are read there too; only the total has a target).
pub(crate) fn analysis_quantities(o: &Outputs, scales: &Scales) -> Vec<(Quantity, Estimate, f64)> {
    let mut all: Vec<(Quantity, Estimate, f64)> = o.rows.iter().enumerate().map(|(s, e)| (Quantity::Row(s), *e, POPULATION_TARGET)).collect();
    all.push((Quantity::Loss, o.loss, POPULATION_TARGET));
    if let Some(t) = o.temperature_total {
        all.push((Quantity::Temperature, t, temperature_target(t.value, scales.t_sc)));
    }
    all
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
/// at one look -- falling as N^{−1/2} -- within its room ε² − A² − c², from the n trajectories it is read on:
/// n·S₁²/room. None where no room is left (the look is not chased); unbounded where the interval is unread.
/// (The family's Šidák tail is the evidence's, `Look::read`, not the need's: AUDIT2_FINAL D9.)
pub(crate) fn need_of(n: usize, estimate: &Estimate, room: f64) -> Option<f64> {
    (room > 0.0).then(|| {
        let s = own_interval(estimate);
        n as f64 * s * s / room
    })
}

/// The model error A of the quantities at the output times (FINAL §2.7, the reading of one more order); none read: every
/// quantity's model error unmeasured -- the ledger flags it (`UNMEASURED`) and the notes say so; it is never booked as
/// zero.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ModelAccount {
    /// Per output time (µs, ascending) each quantity's A, in one order at every time.
    pub times: Vec<(f64, Vec<(Quantity, f64)>)>,
}

impl ModelAccount {
    /// A quantity's A at time t, linear between the output times, held beyond the first and the last; none where it
    /// is not read. Work: none counted.
    pub fn error(&self, t: f64, quantity: Quantity) -> Option<f64> {
        let a = &self.times;
        if a.is_empty() {
            return None;
        }
        let (lo, hi, s) = match a.iter().position(|e| e.0 >= t) {
            None => (a.len() - 1, a.len() - 1, 0.0),
            Some(0) => (0, 0, 0.0),
            Some(i) => (i - 1, i, (t - a[i - 1].0) / (a[i].0 - a[i - 1].0)),
        };
        let of = |k: usize| a[k].1.iter().find(|(q, _)| *q == quantity).map(|(_, x)| *x);
        let (x, y) = (of(lo)?, of(hi)?);
        Some(x + s * (y - x))
    }
}

/// The words of the flag and the notes for the quantities whose model error is not measured (the old engine's
/// "模型误差尚未测得", solve.rs # The model).
pub(crate) const UNMEASURED: &str = "模型误差尚未测得";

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
    /// The dropped tier's distance D at the output.
    pub dropped: f64,
    /// X̄_pop(t), X̄_T(t) (µs) at the output, and x̄_pop, x̄_T.
    pub deviation: (f64, f64),
    pub rate: (f64, f64),
    /// The lift's tail on the shown rows at the output: Σ over the held readings of `Reading::lifted` over the counted
    /// trajectories (the rows' estimator's own sum and count).
    pub lifted: f64,
    /// K_max (rad/µs) of the share move.
    pub kinetic: f64,
    /// The explicit model's fast-part account (`Outcome::fast_account`), T's relative error: the trajectories' mean
    /// ∫x dt of the K_f map's error and of the white-noise approximation's (ν/κ_F,min)², over the run's end.
    pub fast: f64,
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
            Quantity::Row(_) => [("uncounted", self.uncounted), ("dropped", self.dropped), ("X̄·|dO/dt|", self.deviation.0 * slope), ("lift", self.lifted)],
            Quantity::Loss => [("uncounted", self.uncounted), ("dropped", self.dropped), ("X̄·|dO/dt|", self.deviation.0 * slope), NONE],
            Quantity::Temperature => {
                let w = self.uncounted + self.dropped / (1.0 - self.dropped).max(f64::MIN_POSITIVE);
                let moved: f64 = path.iter().map(|&x| Estimate::moved(w.min(1.0), self.kinetic, x)).sum::<f64>() / 3.0;
                [("share move", moved), ("(x̄_T + fast)·T", (self.rate.1 + self.fast) * estimate.abs()), NONE, NONE]
            }
            Quantity::Push(a) => [("x̄·|ā|", (self.rate.0 + self.rate.1) * push[a]), NONE, NONE, NONE],
            Quantity::Velocity(a) => [("X̄·|ā|", (self.deviation.0 + self.deviation.1) * push[a]), NONE, NONE, NONE],
        }
    }
}

/// The evidence of a look (spec intro).
/// A look without an SE (fewer than two groups read it) carries no evidence: an infinite SE, its degrees of freedom
/// infinite too, so the ledger reads it as no number and flags it, never as a χ² quantile at ν = 0.
pub(crate) fn evidence(model: f64, step: f64, estimate: &Estimate) -> Read {
    match estimate.se {
        Some(se) if estimate.groups >= 2 => Read { x: model.hypot(step), se, nu: (estimate.groups - 1) as f64 },
        _ => Read { x: model.hypot(step), se: f64::INFINITY, nu: f64::INFINITY },
    }
}

#[cfg(test)]
mod tests;
