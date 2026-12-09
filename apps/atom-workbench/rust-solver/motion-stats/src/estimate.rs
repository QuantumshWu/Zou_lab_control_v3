//! The outputs, their estimators and errors (spec `15_stats.md` §2–§3). Owner (`20_ownership.md` §1) of "各输出的
//! 估计、刀切、区间、证据、Wilson" and "份额移动界" (`Estimate::moved`).
//!
//! **Outputs are expectations** (§2.1), A_k = 1{held at t_k}:
//! - the loss L_k = E[1 − A_k], never decreasing;
//! - the rows P_{s,k} = E[A_k]·E[A_k·ρ̃_s(t_k)]/E[A_k·w(t_k)] (FINAL §2.6: the probability of being held and in
//!   state s, what is shown, booked, chased and judged; Σ_s P_s + L = 1, 0 where every atom is lost): ρ̃_s a
//!   trajectory's reading over its own norm, the diagonal of M·yy†·M† (y = x/‖x‖ on the retained states, M = [1; L]
//!   the lift), w = Σ_s ρ̃_s = T/‖x‖² its weight. The held ensemble's density matrix is σ = E[yy† | held], the same
//!   whatever unravelling drew the trajectories (the photons' polarization basis among them: Σ_e J_e σ J_e† does not
//!   depend on the basis of e ⟂ n̂); its shown rows are those of MσM† over its trace -- linear in σ, so a ratio of
//!   means, not the mean of each trajectory's ρ̃_s/w (that one depends on how the trajectories spread, by about
//!   −Cov(ρ̃_s/w, w)). Without a lift (w = 1) both are the plain mean E[A·ρ_s]. The held atom's populations
//!   p = P/(1 − L) follow from both;
//! - per axis T_a = (ħ²/m·k_B)·⟨Var κ_a⟩, the held atoms' variance about the cloud's own motion: the window one trap
//!   period of the axis wide, cut at t = 0; the cloud's motion taken out by the window's Legendre polynomials
//!   (Parseval), ⟨κ̄²⟩ = Σ_ℓ (2ℓ + 1)·c̄_ℓ², the degree p fixed by the external contract (`21_open.md` item 3);
//! - total T, the three axes' mean;
//! - n̄_a = E_a/ħω_a − ½; the velocity and position distributions on the contract's bins.
//!
//! **Estimators** (§2.2): the loss the counted trajectories' sample mean; the rows the held share times the held
//! readings' Σρ̃_s/Σw (a lost trajectory adds to neither sum), its error the group jackknife of that ratio (the
//! delta method's, to first order); T's
//! mean-square term the U statistic
//! ((Σx)² − Σx²)/(n(n − 1)), unbiased, T ≥ 0.
//!
//! **Counting** (§2.3): a trajectory counts at an output when it has a result there (held or lost); a failed one does
//! not after it ended. An uncounted share u moves a probability by at most u, booked whole. T's bound ("份额移动"):
//! k_B|T_Q − T_P| ≤ w·(a + max(‖x̄_P‖, min(a, ‖x̄_P‖ + 2aw)))², a = √(2K_max), w the unresolved, uncounted and dropped
//! D/(n − D) shares summed; the total T the three axes' mean.
//!
//! **Errors** (§3): the delete-a-group jackknife SE² = ((g − 1)/g)·Σ_i(θ_(−i) − θ̄)², each quantity its own; Student
//! t intervals with the groups read minus one degrees of freedom at the normal's two-sided tail z; Šidák tails
//! 1 − (1 − p)^{1/m} for m looks; the unseen share by Wilson's far end, z²/(N + z²) at n = 0 -- the one way it is
//! written.

use motion_core::units::{KT_PER_UK, UNIT_ROUNDOFF};
use motion_core::{gamma_upper, Vec3, Work, DIVISION};
use std::f64::consts::PI;

/// Whether a trajectory has a result at an output (spec §2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Held,
    Lost,
    /// Unresolved or failed before this output: not counted.
    Uncounted,
}

/// One axis's temperature window as one trajectory's window table gives it (spec §1, §2.1): the window's values, the
/// integrals of 1, κ and κ² over it and of κ times the powers of y = (t − o)/s, o the origin and s the scale its
/// running sums are kept about, to the degree p (`shape_degree`). The estimators take the window's Legendre
/// coefficients from them.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisWindow {
    /// The window's lower end (µs), after the cut at t = 0.
    pub lower: f64,
    /// The origin o and the scale s (µs) of the powers' time y = (t − o)/s.
    pub origin: f64,
    pub scale: f64,
    /// ∫1 dt over the window (µs): its length 2h.
    pub one: f64,
    /// ∫κ dt (µs/µm).
    pub kappa: f64,
    /// ∫κ² dt (µs/µm²).
    pub kappa2: f64,
    /// ∫κ·y^j dt, j = 0..=p (µs/µm).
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

/// One trajectory's reading at one output time, as the estimators take it (motion-step's `Reading`
/// carries one; this crate cannot depend on motion-step).
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    /// The trajectory's group.
    pub group: usize,
    pub status: Status,
    /// The 32 shown rows over the trajectory's own norm (ρ̃_s; their sum its weight w ≥ 1), meaningful when held.
    pub rows: Vec<f64>,
    /// Position (µm) and wave number (1/µm) at the reading.
    pub r: Vec3,
    pub kappa: Vec3,
    /// Per lab axis its window, none where the window is empty.
    pub windows: [Option<AxisWindow>; 3],
}

/// What the estimators need beside the observations.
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

/// A distribution on the contract's bins (contract §2.2): `grid` strictly increasing, the samples' output indices
/// increasing, each row summing to 1.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Distributions {
    pub grid: Vec<f64>,
    pub samples: Vec<usize>,
    pub probabilities: Vec<Vec<f64>>,
}

//// Every output at one time (spec §2.1).
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs {
    pub t: f64,
    /// The loss L; where no trajectory is counted, 0 with no SE and no group (the uncounted share is then 1).
    pub loss: Estimate,
    /// The shown rows P_s (32), as the loss where none is counted.
    pub rows: Vec<Estimate>,
    /// T_a (µK) per lab axis, none with fewer than two held atoms.
    pub temperature: [Option<Estimate>; 3],
    pub temperature_total: Option<Estimate>,
    /// n̄_a, none without a held atom.
    pub occupation: [Option<f64>; 3],
    /// The cloud's path on each axis's window, √((ħ/m)·Σ_ℓ (2ℓ + 1)·c̄_ℓ²) (√(rad/µs)), c̄_ℓ the held atoms' mean
    /// Legendre coefficients (c̄₀ the mean ⟨κ⟩): the ‖x̄_P‖ that `Estimate::moved` takes; none without a held atom.
    pub path: [Option<f64>; 3],
    /// The uncounted share u (booked whole on the probabilities).
    pub uncounted: f64,
}

/// One axis's sums over held atoms: Σ⟨κ²⟩, per degree ℓ Σc_ℓ and Σc_ℓ².
#[derive(Clone, Debug, PartialEq, Default)]
struct AxisSum {
    mean_square: f64,
    c: Vec<f64>,
    c_squared: Vec<f64>,
}

/// One group's (or the whole run's, or the run less a group's) sums at one output.
#[derive(Clone, Debug, PartialEq)]
struct Sums {
    counted: f64,
    held: f64,
    uncounted: f64,
    /// Σρ̃_s and Σw over the held.
    rows: Vec<f64>,
    weight: f64,
    axes: [AxisSum; 3],
}

/// A window's Legendre coefficients c_ℓ = (1/2h)∫κ·P_ℓ((t − c)/h) dt, ℓ = 0..=p, from its values (spec §2.1): with
/// y = (t − o)/s, P_ℓ((t − c)/h) = P_ℓ(αy + β), α = s/h, β = (o − c)/h, its coefficients T_ℓj in y by Bonnet's
/// recurrence P_{ℓ+1} = ((2ℓ + 1)(αy + β)P_ℓ − ℓP_{ℓ−1})/(ℓ + 1), so c_ℓ = Σ_j T_ℓj·M_j/2h. With its work.
fn legendre(w: &AxisWindow) -> (Vec<f64>, f64) {
    let p = w.moments.len().saturating_sub(1);
    let h = 0.5 * w.one;
    let (alpha, beta) = (w.scale / h, (w.origin - (w.lower + h)) / h);
    let mut c = Vec::with_capacity(p + 1);
    let (mut before, mut now) = (vec![0.0; p + 2], vec![0.0; p + 2]);
    now[0] = 1.0;
    let mut work = 2.0 * DIVISION + 3.0;
    for l in 0..=p {
        c.push((0..=l).map(|j| now[j] * w.moments[j]).sum::<f64>() / w.one);
        // P_{ℓ+1} is written over P_{ℓ−1}, no new list a degree: each entry j is read before it is written, and the
        // entries past ℓ + 1 are still zero (P_{ℓ−1} reaches ℓ − 1). The same operations as a fresh list's.
        for j in 0..=(l + 1).min(p + 1) {
            let times = beta * now[j] + if j > 0 { alpha * now[j - 1] } else { 0.0 };
            before[j] = ((2 * l + 1) as f64 * times - l as f64 * before[j]) / (l + 1) as f64;
        }
        work += (l + 1) as f64 + DIVISION + 5.0 * (l + 2) as f64;
        std::mem::swap(&mut before, &mut now);
    }
    (c, work)
}

impl Sums {
    fn zero(rows: usize) -> Sums {
        Sums { counted: 0.0, held: 0.0, uncounted: 0.0, rows: vec![0.0; rows], weight: 0.0, axes: Default::default() }
    }
    /// One observation added; its work.
    fn add(&mut self, o: &Observation) -> f64 {
        match o.status {
            Status::Uncounted => {
                self.uncounted += 1.0;
                return 1.0;
            }
            Status::Lost => {
                self.counted += 1.0;
                return 1.0;
            }
            Status::Held => {}
        }
        self.counted += 1.0;
        self.held += 1.0;
        for (s, r) in self.rows.iter_mut().zip(&o.rows) {
            *s += r;
        }
        self.weight += o.rows.iter().sum::<f64>();
        let mut work = 3.0 + 2.0 * self.rows.len() as f64;
        for (a, sum) in self.axes.iter_mut().enumerate() {
            let (mean_square, c) = match &o.windows[a] {
                Some(w) => {
                    let (c, w_work) = legendre(w);
                    work += w_work + DIVISION;
                    (w.kappa2 / w.one, c)
                }
                None => (o.kappa[a] * o.kappa[a], vec![o.kappa[a]]),
            };
            if sum.c.len() < c.len() {
                sum.c.resize(c.len(), 0.0);
                sum.c_squared.resize(c.len(), 0.0);
            }
            sum.mean_square += mean_square;
            for (l, x) in c.iter().enumerate() {
                sum.c[l] += x;
                sum.c_squared[l] += x * x;
            }
            work += 2.0 * c.len() as f64 + 2.0;
        }
        work
    }
    /// These sums plus `sign` times another's; the work.
    fn combine(&mut self, o: &Sums, sign: f64) -> f64 {
        self.counted += sign * o.counted;
        self.held += sign * o.held;
        self.uncounted += sign * o.uncounted;
        for (x, y) in self.rows.iter_mut().zip(&o.rows) {
            *x += sign * y;
        }
        self.weight += sign * o.weight;
        let mut work = 4.0 + self.rows.len() as f64;
        for (x, y) in self.axes.iter_mut().zip(&o.axes) {
            if x.c.len() < y.c.len() {
                x.c.resize(y.c.len(), 0.0);
                x.c_squared.resize(y.c.len(), 0.0);
            }
            x.mean_square += sign * y.mean_square;
            for (l, (c, c2)) in y.c.iter().zip(&y.c_squared).enumerate() {
                x.c[l] += sign * c;
                x.c_squared[l] += sign * c2;
            }
            work += 1.0 + 2.0 * y.c.len() as f64;
        }
        work
    }
    fn loss(&self) -> Option<f64> {
        (self.counted > 0.0).then(|| 1.0 - self.held / self.counted)
    }
    /// P_s = (held/counted)·Σρ̃_s/Σw over the held (spec, the rows): 0 where every one is lost.
    fn row(&self, s: usize) -> Option<f64> {
        (self.counted > 0.0).then(|| if self.weight > 0.0 { self.held / self.counted * self.rows[s] / self.weight } else { 0.0 })
    }
    /// T_a (µK): (ħ/m)/(k_B/ħ)·(mean⟨κ²⟩ − Σ_ℓ (2ℓ + 1)·U_ℓ), U_ℓ the U statistic of (E c_ℓ)². Exactly ≥ 0 (Bessel's
    /// inequality per atom, Σ_ℓ (2ℓ + 1)c_ℓ² ≤ ⟨κ²⟩, and (Σx)² ≤ nΣx²); a round-off below zero reads 0.
    fn temperature(&self, a: usize, hbar_over_mass: f64) -> Option<f64> {
        let n = self.held;
        (n >= 2.0).then(|| {
            let x = &self.axes[a];
            let path: f64 = (0..x.c.len()).map(|l| (2 * l + 1) as f64 * u_statistic(x.c[l], x.c_squared[l], n as usize)).sum();
            ((x.mean_square / n - path) * hbar_over_mass / KT_PER_UK).max(0.0)
        })
    }
    fn temperature_total(&self, hbar_over_mass: f64) -> Option<f64> {
        let t: Option<Vec<f64>> = (0..3).map(|a| self.temperature(a, hbar_over_mass)).collect();
        t.map(|t| t.iter().sum::<f64>() / 3.0)
    }
}

/// An estimate of `f` over the sums, jackknifed over the groups left out (spec §3): its value on all, its SE where
/// at least two groups read it (`reading`) and every group left out leaves it defined; none where all leave it
/// undefined.
fn jackknifed(all: &Sums, leaves: &[Sums], reading: usize, f: impl Fn(&Sums) -> Option<f64>) -> Option<Estimate> {
    let value = f(all)?;
    let left: Option<Vec<f64>> = leaves.iter().map(&f).collect();
    let se = left.filter(|l| reading >= 2 && l.len() >= 2).map(|l| jackknife(&l));
    Some(Estimate { value, se, groups: reading })
}

/// Every output at one time from the observations (spec §2.1–§2.2). Owner: "各输出的估计". Precondition: one
/// observation per trajectory, each `group` < `groups`; a held atom's windows with `one` > 0. Guarantee: the
/// estimators of the module documentation, each jackknifed by deleting a group (the sums of all less the group's);
/// the probabilities over the counted trajectories, the motion over the held atoms; T ≥ 0 by the U statistic; the
/// groups that read a probability are those with a counted trajectory, a motion's those with a held atom. The sums
/// are taken in the observations' order and then the groups', so the result is bit-for-bit the same for the same
/// input. Work: per observation its rows, per window its Legendre recurrence (about (p + 1)(p + 2)/2 multiply-adds
/// and a few per degree), per group left out its sums' difference and the quantities' evaluations.
pub fn estimate(t: f64, observations: &[Observation], groups: usize, context: &Context) -> (Outputs, Work) {
    GroupSums::of(observations).estimate(t, groups, context)
}

/// `estimate`, and the outputs with each group left out in turn (the jackknife's leave-one-group-out values, spec §3):
/// the sums of all less the group's, each quantity's value on them -- no SE of their own (a leave-out's spread is
/// none of the jackknife's). For the readers of a quantity's leave-outs (the pilot's level errors and their
/// jackknife). Precondition, guarantee: as `estimate`'s. Work: `estimate`'s and the leave-outs' evaluations.
pub fn estimate_leaves(t: f64, observations: &[Observation], groups: usize, context: &Context) -> (Outputs, Vec<Outputs>, Work) {
    GroupSums::of(observations).estimate_leaves(t, groups, context)
}

/// The outputs of some sums without their statistics (a leave-out's values): each quantity on the sums alone.
fn values_of(t: f64, s: &Sums, context: &Context) -> Outputs {
    let hm = context.hbar_over_mass;
    let value = |v: Option<f64>| v.map(|value| Estimate { value, se: None, groups: 0 });
    let none = Estimate { value: 0.0, se: None, groups: 0 };
    Outputs {
        t,
        loss: value(s.loss()).unwrap_or(none),
        rows: (0..s.rows.len()).map(|r| value(s.row(r)).unwrap_or(none)).collect(),
        temperature: std::array::from_fn(|a| value(s.temperature(a, hm))),
        temperature_total: value(s.temperature_total(hm)),
        occupation: [None; 3],
        path: [None; 3],
        uncounted: 0.0,
    }
}

/// Every group's sums at one time (FINAL_8state_pipeline §2.5: the readings reduced per group as the trajectories
/// finish, the trajectories' readings let go): an observation added at a time, in the runs' order within each group.
/// `estimate` and `estimate_leaves` are these sums' -- the one way the estimators read observations. The rows' count
/// is the request's, fixed when the sums are made, so a time at which no atom is held still has its rows (each 0) and
/// its loss (1).
#[derive(Clone, Debug)]
pub struct GroupSums {
    per_group: Vec<Sums>,
    /// The shown rows' count.
    rows: usize,
    /// The additions' work.
    work: f64,
}

impl GroupSums {
    /// No observation yet, of `rows` shown rows.
    pub fn new(rows: usize) -> GroupSums {
        GroupSums { per_group: Vec::new(), rows, work: 0.0 }
    }
    /// The sums of the observations, in their order; the shown rows as many as the longest observation carries.
    pub fn of(observations: &[Observation]) -> GroupSums {
        let mut sums = GroupSums::new(observations.iter().map(|o| o.rows.len()).max().unwrap_or(0));
        for o in observations {
            sums.add(o);
        }
        sums
    }
    /// One observation added to its group's sums (the groups up to it made, empty). Precondition: a held
    /// observation carries the shown rows.
    pub fn add(&mut self, o: &Observation) {
        debug_assert!(o.status != Status::Held || o.rows.len() == self.rows, "a held observation carries the {} shown rows", self.rows);
        while self.per_group.len() <= o.group {
            self.per_group.push(Sums::zero(self.rows));
        }
        self.work += self.per_group[o.group].add(o);
    }
    /// The groups with sums made (the last observed group's number plus one).
    pub fn groups(&self) -> usize {
        self.per_group.len()
    }
    /// Every output at the time t on the first `groups` groups (spec §2.1–§2.2; a group with no observation is empty).
    /// Precondition: every observation added in a group below `groups`. Work: the additions' and the evaluations'.
    pub fn estimate(&self, t: f64, groups: usize, context: &Context) -> (Outputs, Work) {
        let (outputs, _, work) = self.finished(t, groups, context, false);
        (outputs, work)
    }
    /// The rows and the loss alone on the first `groups` groups and on each left out: the values `estimate_leaves`
    /// gives them (the same sums, the same `Sums::row` and `Sums::loss`, a quantity with no number 0), without the
    /// axes' sums or any statistic -- per series the rows in their order then the loss, all the groups first. Work:
    /// none counted (the ledger's slopes, `motion-solve` slope.rs).
    pub fn rows_and_loss_leaves(&self, groups: usize) -> Vec<Vec<f64>> {
        let light = |g: &Sums| Sums { counted: g.counted, held: g.held, uncounted: g.uncounted, rows: g.rows.clone(), weight: g.weight, axes: Default::default() };
        let per_group: Vec<Sums> = (0..groups).map(|i| self.per_group.get(i).map(light).unwrap_or_else(|| Sums::zero(self.rows))).collect();
        let mut all = Sums::zero(self.rows);
        for g in &per_group {
            all.combine(g, 1.0);
        }
        let values = |s: &Sums| (0..self.rows).map(|r| s.row(r).unwrap_or(0.0)).chain([s.loss().unwrap_or(0.0)]).collect::<Vec<f64>>();
        std::iter::once(values(&all))
            .chain(per_group.iter().map(|g| {
                let mut s = all.clone();
                s.combine(g, -1.0);
                values(&s)
            }))
            .collect()
    }
    /// `estimate` and the outputs with each group left out (`estimate_leaves`).
    pub fn estimate_leaves(&self, t: f64, groups: usize, context: &Context) -> (Outputs, Vec<Outputs>, Work) {
        self.finished(t, groups, context, true)
    }
    fn finished(&self, t: f64, groups: usize, context: &Context, with_leaves: bool) -> (Outputs, Vec<Outputs>, Work) {
        assert!(self.per_group.len() <= groups, "an observation's group is among the groups read");
        let per_group: Vec<Sums> = (0..groups).map(|i| self.per_group.get(i).cloned().unwrap_or_else(|| Sums::zero(self.rows))).collect();
        finish(t, per_group, self.rows, self.work, context, with_leaves)
    }
}

fn finish(t: f64, per_group: Vec<Sums>, rows: usize, mut work: f64, context: &Context, with_leaves: bool) -> (Outputs, Vec<Outputs>, Work) {
    let hm = context.hbar_over_mass;
    let mut all = Sums::zero(rows);
    for g in &per_group {
        work += all.combine(g, 1.0);
    }
    let leaves: Vec<Sums> = per_group
        .iter()
        .map(|g| {
            let mut s = all.clone();
            work += s.combine(g, -1.0);
            s
        })
        .collect();
    let counting = per_group.iter().filter(|g| g.counted > 0.0).count();
    let holding = per_group.iter().filter(|g| g.held > 0.0).count();
    let none = Estimate { value: 0.0, se: None, groups: 0 };
    // Each quantity evaluated on all and on each group left out, and its jackknife.
    let degrees: f64 = all.axes.iter().map(|x| x.c.len() as f64).sum();
    let per_evaluation = 2.0 + 3.0 * rows as f64 + 6.0 * degrees + 4.0;
    work += (leaves.len() as f64 + 1.0) * per_evaluation + 3.0 * leaves.len() as f64 * (rows as f64 + 8.0);
    let outputs = Outputs {
        t,
        loss: jackknifed(&all, &leaves, counting, Sums::loss).unwrap_or(none),
        rows: (0..rows).map(|s| jackknifed(&all, &leaves, counting, |x| x.row(s)).unwrap_or(none)).collect(),
        temperature: std::array::from_fn(|a| jackknifed(&all, &leaves, holding, |x| x.temperature(a, hm))),
        temperature_total: jackknifed(&all, &leaves, holding, |x| x.temperature_total(hm)),
        occupation: std::array::from_fn(|a| {
            let w = context.trap_frequencies[a];
            (all.held > 0.0 && w > 0.0).then(|| hm * all.axes[a].mean_square / all.held / w - 0.5)
        }),
        path: std::array::from_fn(|a| {
            let x = &all.axes[a];
            (all.held > 0.0).then(|| {
                let square: f64 = x.c.iter().enumerate().map(|(l, c)| (2 * l + 1) as f64 * (c / all.held).powi(2)).sum();
                (hm * square).sqrt()
            })
        }),
        uncounted: {
            let total = all.counted + all.uncounted;
            if total > 0.0 {
                all.uncounted / total
            } else {
                1.0
            }
        },
    };
    let left = if with_leaves {
        work += leaves.len() as f64 * per_evaluation;
        leaves.iter().map(|s| values_of(t, s, context)).collect()
    } else {
        Vec::new()
    };
    (outputs, left, Work(work))
}

/// The delete-a-group jackknife's SE from the g leave-one-group-out estimates θ_(−i) (spec §3). Precondition: g ≥ 2.
/// Guarantee: SE² = ((g − 1)/g)·Σ(θ_(−i) − θ̄)². Work: 3g.
pub fn jackknife(leave_one_out: &[f64]) -> f64 {
    let g = leave_one_out.len() as f64;
    let mean = leave_one_out.iter().sum::<f64>() / g;
    ((g - 1.0) / g * leave_one_out.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>()).sqrt()
}

/// The U statistic ((Σx)² − Σx²)/(n(n − 1)) of (E x)² (spec §2.2). Precondition: n ≥ 2. Guarantee: unbiased.
/// Work: 4 + `DIVISION`.
pub fn u_statistic(sum: f64, sum_of_squares: f64, n: usize) -> f64 {
    let n = n as f64;
    (sum * sum - sum_of_squares) / (n * (n - 1.0))
}

/// The normal's two-sided tail P(|N| > z) = erfc(z/√2) = Q(½, z²/2), the regularized upper incomplete gamma
/// (`motion_core::gamma_upper`) (spec §3: the family's tail at the confidence z). Work: `gamma_upper`'s.
pub fn normal_tail(z: f64) -> (f64, Work) {
    gamma_upper(0.5, 0.5 * z * z)
}

/// Student's t at ν whole degrees of freedom: its two-sided tail P(|t| > q) = 1 − A(q|ν), A by the finite sums of
/// Abramowitz & Stegun 26.7.3–4 in θ = atan(q/√ν) -- exact, no series to truncate.
fn student_two_sided(q: f64, nu: u64) -> f64 {
    let theta = (q / (nu as f64).sqrt()).atan();
    let (s, c) = theta.sin_cos();
    let c2 = c * c;
    let a = if nu % 2 == 1 {
        let (mut term, mut sum, mut k) = (c, if nu > 1 { c } else { 0.0 }, 1);
        while 2 * k + 1 < nu {
            term *= c2 * (2 * k) as f64 / (2 * k + 1) as f64;
            sum += term;
            k += 1;
        }
        2.0 / PI * (theta + s * sum)
    } else {
        let (mut term, mut sum, mut k) = (1.0, 1.0, 1);
        while 2 * k < nu {
            term *= c2 * (2 * k - 1) as f64 / (2 * k) as f64;
            sum += term;
            k += 1;
        }
        s * sum
    };
    1.0 - a
}

/// The q ≥ 0 at which a decreasing upper tail `beyond` meets `tail`: doubling from `start`, then bisection to the
/// last bit.
fn bisect(beyond: impl Fn(f64) -> f64, tail: f64, start: f64) -> f64 {
    let (mut low, mut high) = (0.0, start);
    while beyond(high) > tail {
        low = high;
        high *= 2.0;
    }
    loop {
        let m = 0.5 * (low + high);
        if !(m > low && m < high) {
            return high;
        }
        if beyond(m) > tail {
            low = m;
        } else {
            high = m;
        }
    }
}

thread_local! {
    /// The quantiles met so far, by (kind, ν, tail) bits: a pure function of them, so the cache changes no result.
    static QUANTILES: std::cell::RefCell<std::collections::HashMap<(u8, u64, u64), f64>> = Default::default();
}

/// A quantile from the thread's cache, or `f`'s.
fn cached(kind: u8, nu: f64, tail: f64, f: impl FnOnce() -> f64) -> f64 {
    let key = (kind, nu.to_bits(), tail.to_bits());
    if let Some(q) = QUANTILES.with(|k| k.borrow().get(&key).copied()) {
        return q;
    }
    let q = f();
    QUANTILES.with(|k| k.borrow_mut().insert(key, q));
    q
}

/// Student t's quantile at the upper tail `tail`, P(t_ν > q) = tail, with ν degrees of freedom (spec §3); ν = ∞ is
/// the normal. Precondition: ν a whole number ≥ 1 or ∞ (groups − 1); 0 < tail < 1. Guarantee: to the last bit of a
/// bisection on the exact tail (A&S 26.7.3–4 at whole ν, the normal's through `gamma_upper`); q < 0 for a tail above
/// ½ by the symmetry. Work: none counted (a constant of the statistics, cached per thread).
pub fn student_t_quantile(nu: f64, tail: f64) -> f64 {
    assert!(tail > 0.0 && tail < 1.0, "a tail in (0, 1)");
    if tail > 0.5 {
        return -student_t_quantile(nu, 1.0 - tail);
    }
    if tail == 0.5 {
        return 0.0;
    }
    cached(0, nu, tail, || {
        if nu == f64::INFINITY {
            bisect(|q| 0.5 * normal_tail(q).0, tail, 1.0)
        } else {
            assert!(nu >= 1.0 && nu.fract() == 0.0, "whole degrees of freedom");
            bisect(|q| 0.5 * student_two_sided(q, nu as u64), tail, 1.0)
        }
    })
}

/// Šidák's per-look tail 1 − (1 − p)^{1/m} for m looks at the family tail p (spec §3), as −expm1(ln1p(−p)/m): to
/// round-off however small p is. Precondition: m ≥ 1. Work: 2 `ELEMENTARY`.
pub fn sidak(p: f64, m: usize) -> f64 {
    -((-p).ln_1p() / m as f64).exp_m1()
}

/// The unseen share (spec §3): Wilson's far end of n hits in N independent draws at z (`wilson`); z²/(N + z²) at
/// n = 0. Work: a few + `DIVISION`.
pub fn unseen(hits: u64, draws: u64, z: f64) -> f64 {
    wilson(hits as f64, draws as f64, z).1
}

/// Wilson's interval of n hits in N independent draws at z: (n + z²/2 ∓ z·√(n(N − n)/N + z²/4))/(N + z²), n and N
/// real (a rate's hits at a count it is carried to). The one way it is written: the unseen share's far end, the loss's
/// interval on its events. Work: a few + 2 `DIVISION`.
pub fn wilson(hits: f64, draws: f64, z: f64) -> (f64, f64) {
    let (n, total) = (hits, draws);
    let spread = if draws != 0.0 { n * (total - n) / total } else { 0.0 };
    let half = z * (spread + 0.25 * z * z).sqrt();
    ((n + 0.5 * z * z - half) / (total + z * z), (n + 0.5 * z * z + half) / (total + z * z))
}

impl Estimate {
    /// The half width of its interval at the two-sided tail `tail` with m looks: Student t at ν = groups − 1 and the
    /// Šidák tail, times the SE; none without an SE or with fewer than two groups (spec §3). Work:
    /// `student_t_quantile` + 1.
    pub fn interval(&self, tail: f64, looks: usize) -> Option<f64> {
        let se = self.se?;
        if self.groups < 2 {
            return None;
        }
        if se == 0.0 {
            return Some(0.0);
        }
        Some(student_t_quantile((self.groups - 1) as f64, 0.5 * sidak(tail, looks)) * se)
    }

    /// The share-move bound on T (spec §2.3; owner "份额移动界", its one implementation): a share w of the held
    /// atoms moved anywhere in the bound set moves k_B·T by at most w·(a + max(‖x̄_P‖, min(a, ‖x̄_P‖ + 2aw)))²,
    /// a = √(2K_max). Inputs: w; K_max the bound set's largest kinetic energy (rad/µs) per axis; ‖x̄_P‖ the held mean's
    /// norm in the same units as a (√(rad/µs): x = √(ħ/m)·κ, so x² = (ħ/m)κ² is in k_BT/ħ's unit; `Outputs::path`).
    /// Returns the bound in µK (k_BT/ħ over `KT_PER_UK`), one axis's; the total T's is the axes' mean. A share beyond
    /// 1 is 1; none at w = 0. Precondition: w ≥ 0. Work: 12.
    pub fn moved(share: f64, kinetic_max: f64, mean_norm: f64) -> f64 {
        if share == 0.0 {
            return 0.0;
        }
        let w = share.min(1.0);
        let a = (2.0 * kinetic_max).sqrt();
        let far = mean_norm.max(a.min(mean_norm + 2.0 * a * w));
        w * (a + far) * (a + far) / KT_PER_UK
    }
}

#[cfg(test)]
mod tests;
