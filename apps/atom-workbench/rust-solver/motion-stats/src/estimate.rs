//! The outputs, their estimators and errors (spec `15_stats.md` §2–§3). Owner (`20_ownership.md` §1) of "各输出的
//! 估计、刀切、区间、证据、Wilson" and "份额移动界" (`Estimate::moved`).
//!
//! **Outputs are expectations** (§2.1), A_k = 1{held at t_k}:
//! - the loss L_k = E[1 − A_k], never decreasing;
//! - the shown rows P_{s,k} = E[A_k·ρ_s(t_k)]; the held atom's populations p = P/(1 − L);
//! - per axis T_a = (ħ²/m·k_B)·⟨Var κ_a⟩, the held atoms' variance about the cloud's own motion: the window one trap
//!   period of the axis wide, cut at t = 0; the cloud's motion taken out by the window's Legendre polynomials
//!   (Parseval), ⟨κ̄²⟩ = Σ_ℓ (2ℓ + 1)·c̄_ℓ², the degree p fixed by the external contract (`21_open.md` item 3);
//! - total T, the three axes' mean;
//! - v̄ = (ħ/m)·E[A⟨κ⟩]/E[A]; the push ā = (ħ/m)·E[A⟨dκ/dt⟩]/E[A], ⟨dκ/dt⟩ read from the window's two ends on the
//!   Legendre coefficients, 2Σ_{ℓ odd}(2ℓ + 1)c_ℓ/2h; no push at t = 0;
//! - n̄_a = E_a/ħω_a − ½; the velocity and position distributions on the contract's bins.
//!
//! **Estimators** (§2.2): rows and loss the counted trajectories' sample mean; T's mean-square term the U statistic
//! ((Σx)² − Σx²)/(n(n − 1)), unbiased, T ≥ 0.
//!
//! **Counting** (§2.3): a trajectory counts at an output when it has a result there (held or lost); a failed one does
//! not after it ended. An uncounted share u moves a probability by at most u, booked whole. T's bound ("份额移动"):
//! k_B|T_Q − T_P| ≤ w·(a + max(‖x̄_P‖, min(a, ‖x̄_P‖ + 2aw)))², a = √(2K_max), w the unresolved, uncounted and dropped
//! D/(n − D) shares summed; the total T the three axes' mean.
//!
//! **Errors** (§3): the delete-a-group jackknife SE² = ((g − 1)/g)·Σ_i(θ_(−i) − θ̄)², each quantity its own; Student
//! t intervals with the groups read minus one degrees of freedom at the normal's two-sided tail z; Šidák tails
//! 1 − (1 − p)^{1/m} for m looks; evidence by the SE's lower end s·√(ν/q), q the χ²_ν quantile at the Šidák tail
//! (`Spread::interval_low`); the unseen share by Wilson's far end, z²/(N + z²) at n = 0 -- the one way it is written.

use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{Vec3, Work};

/// Whether a trajectory has a result at an output (spec §2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Held,
    Lost,
    /// Unresolved or failed before this output: not counted.
    Uncounted,
}

/// One axis's temperature window as one trajectory's window table gives it (spec §2.1): the window's values, the
/// integrals of 1, κ and κ² over it and of κ times the powers of the time about the window's origin, to the degree p
/// (`shape_degree`). The estimators take the window's Legendre coefficients from them.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisWindow {
    /// The window's lower end (µs), after the cut at t = 0.
    pub lower: f64,
    /// The origin o of the time powers (µs).
    pub origin: f64,
    /// ∫1 dt over the window (µs): its length 2h.
    pub one: f64,
    /// ∫κ dt (µs/µm).
    pub kappa: f64,
    /// ∫κ² dt (µs/µm²).
    pub kappa2: f64,
    /// ∫κ·(t − o)^j dt, j = 0..=p (µs^{j+1}/µm).
    pub moments: Vec<f64>,
}

/// The degree p of a window's Legendre series at the phase ν = ωh, ω the highest frequency the window resolves (its
/// axis's) and h its half width (spec §2.1; `21_open.md` item 3; the rule of the old `motion/src/estimate.rs`
/// `shape_degree`). Owner: "温度窗 Legendre 次数 p". The least p ≥ 1 at which the Legendre series of e^{iνx} on
/// [−1, 1], Σ_ℓ (2ℓ + 1)·i^ℓ·j_ℓ(ν)·P_ℓ(x), leaves no more than the unit round-off of its mean square:
/// Σ_{ℓ > p} (2ℓ + 1)·j_ℓ(ν)² ≤ u, through |j_ℓ(ν)| ≤ ν^ℓ/(2ℓ + 1)!! (Poisson's integral of j_ℓ with |cos| ≤ 1).
/// Past ℓ ≥ ν the terms fall by ν²/((2ℓ + 1)(2ℓ + 3)) < 1/4 a degree, so the terms are summed until one is below u²
/// (the rest, at most 4/3 of it, below the round-off of u) beyond ν. Precondition: ν ≥ 0 finite. Guarantee: p = 13
/// at ν = π, a whole period over the window. Work: none counted (a constant of the window, a few dozen operations).
pub fn shape_degree(phase: f64) -> usize {
    let u = UNIT_ROUNDOFF;
    // terms[ℓ] = (2ℓ + 1)·(ν^ℓ/(2ℓ + 1)!!)².
    let (mut bound, mut terms) = (1.0_f64, vec![1.0_f64]);
    let mut l = 0usize;
    loop {
        l += 1;
        bound *= phase / (2 * l + 1) as f64;
        let term = (2 * l + 1) as f64 * bound * bound;
        terms.push(term);
        if (l as f64) >= phase && term <= u * u {
            break;
        }
    }
    // The tails Σ_{ℓ > p} from the far end (the last term counted 4/3 for what lies beyond it).
    let last = terms.len() - 1;
    let mut tail = terms[last] / 3.0;
    let mut degree = last;
    for p in (1..last).rev() {
        tail += terms[p + 1];
        if tail > u {
            break;
        }
        degree = p;
    }
    degree
}

/// One trajectory's reading at one output time, as the estimators take it (skeleton-added: motion-step's `Reading`
/// carries one; this crate cannot depend on motion-step).
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    /// The trajectory's group.
    pub group: usize,
    pub status: Status,
    /// ρ_s/tr ρ (the lifted shown rows, 32), meaningful when held.
    pub rows: Vec<f64>,
    /// Position (µm) and wave number (1/µm) at the reading.
    pub r: Vec3,
    pub kappa: Vec3,
    /// Per lab axis its window, none where the window is empty.
    pub windows: [Option<AxisWindow>; 3],
}

/// What the estimators need beside the observations (skeleton-added).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Context {
    /// ħ/m (µm²/µs).
    pub hbar_over_mass: f64,
    /// The reported trap's lab-axis frequencies (rad/µs), for n̄.
    pub trap_frequencies: Vec3,
}

/// An estimate and its statistics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    pub value: f64,
    /// The jackknife standard error; none with fewer than two groups read.
    pub se: Option<f64>,
    /// The groups that read it.
    pub groups: usize,
}

/// A standard error with its degrees of freedom, for the evidence's lower end (spec §3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    pub se: f64,
    pub nu: f64,
}

/// A distribution on the contract's bins (contract §2.2): `grid` strictly increasing, the samples' output indices
/// increasing, each row summing to 1.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Distributions {
    pub grid: Vec<f64>,
    pub samples: Vec<usize>,
    pub probabilities: Vec<Vec<f64>>,
}

/// Every output at one time (spec §2.1).
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs {
    pub t: f64,
    pub loss: Estimate,
    /// The shown rows P_s (32).
    pub rows: Vec<Estimate>,
    /// T_a (µK) per lab axis, none with fewer than two held atoms.
    pub temperature: [Option<Estimate>; 3],
    pub temperature_total: Option<Estimate>,
    /// v̄_a (µm/µs = m/s).
    pub velocity: [Option<Estimate>; 3],
    /// ā_a (µm/µs²), none at t = 0.
    pub push: [Option<Estimate>; 3],
    /// n̄_a.
    pub occupation: [Option<f64>; 3],
    /// The uncounted share u (booked whole on the probabilities).
    pub uncounted: f64,
}

/// Every output at one time from the observations (spec §2.1–§2.2). Owner: "各输出的估计". Precondition: one
/// observation per trajectory, `groups` the groups read. Guarantee: the estimators above, jackknifed per quantity;
/// T ≥ 0 by the U statistic. Work: per observation a fixed count per row and per Legendre degree, and the jackknife's
/// g passes.
pub fn estimate(t: f64, observations: &[Observation], groups: usize, context: &Context) -> (Outputs, Work) {
    todo!()
}

/// The delete-a-group jackknife's SE from the g leave-one-group-out estimates θ_(−i) (spec §3). Precondition: g ≥ 2.
/// Guarantee: SE² = ((g − 1)/g)·Σ(θ_(−i) − θ̄)². Work: 3g.
pub fn jackknife(leave_one_out: &[f64]) -> f64 {
    todo!()
}

/// The U statistic ((Σx)² − Σx²)/(n(n − 1)) of (E x)² (spec §2.2). Precondition: n ≥ 2. Guarantee: unbiased.
/// Work: 4 + `DIVISION`.
pub fn u_statistic(sum: f64, sum_of_squares: f64, n: usize) -> f64 {
    todo!()
}

/// Student t's quantile at the upper tail `tail` with ν degrees of freedom (spec §3). Guarantee: to a few u (by the
/// incomplete beta through `motion_core::gamma_*` and Newton). Work: counted per iteration.
pub fn student_t_quantile(nu: f64, tail: f64) -> f64 {
    todo!()
}

/// The χ²_ν quantile at the lower tail `tail` (spec §3), by Newton on `motion_core::gamma_lower`. Work: per iteration.
pub fn chi_square_quantile(nu: f64, tail: f64) -> f64 {
    todo!()
}

/// Šidák's per-look tail 1 − (1 − p)^{1/m} for m looks at the family tail p (spec §3). Work: 2 `ELEMENTARY`.
pub fn sidak(p: f64, m: usize) -> f64 {
    todo!()
}

/// The unseen share (spec §3): Wilson's far end of n hits in N independent draws at z; z²/(N + z²) at n = 0. The one
/// way it is written. Work: a few + `DIVISION`.
pub fn unseen(hits: u64, draws: u64, z: f64) -> f64 {
    todo!()
}

impl Estimate {
    /// The half width of its interval at the two-sided tail `tail` with m looks (Student t, Šidák), none without an
    /// SE (spec §3). Work: `student_t_quantile` + 1.
    pub fn interval(&self, tail: f64, looks: usize) -> Option<f64> {
        todo!()
    }

    /// The share-move bound on T (spec §2.3; owner "份额移动界", its one implementation): a share w of the held
    /// atoms moved anywhere in the bound set moves k_B·T by at most w·(a + max(‖x̄_P‖, min(a, ‖x̄_P‖ + 2aw)))²,
    /// a = √(2K_max). Inputs: w; K_max the bound set's largest kinetic energy (rad/µs) per axis; ‖x̄_P‖ the held mean's
    /// norm in the same units as a. Returns the bound in µK. Precondition: 0 ≤ w ≤ 1. Work: 12.
    pub fn moved(share: f64, kinetic_max: f64, mean_norm: f64) -> f64 {
        todo!()
    }
}

impl Spread {
    /// The SE's lower end s·√(ν/q), q the χ²_ν quantile at the Šidák tail of m looks (spec §3). Work:
    /// `chi_square_quantile` + `DIVISION`.
    pub fn interval_low(&self, tail: f64, looks: usize) -> f64 {
        todo!()
    }
}
