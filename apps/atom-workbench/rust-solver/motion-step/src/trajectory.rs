//! One trajectory (spec `14_step.md` §9–§10). Owner (`20_ownership.md` §1–§2) of "丢失（首次通过）" through
//! `Scene::loss_energy`, and of the judgement "轨迹丢失".
//!
//! - One constant step τ. A step the scheme refuses (`Refused`) is halved; refused down to the time's round-off, the
//!   trajectory ends failed (`Fate::Failed`), counted.
//! - **Readings are bystanders**: a reading time inside a step takes the state as the step's propagation passes it,
//!   the position the step's path's value at that moment: the smooth in-step path (`step::Path`) and the Brownian
//!   bridge at that time conditioned on the step's ΔW and ΔZ, drawn from the `Place(time)` stream. A reading changes nothing of the
//!   trajectory. It reads ρ/tr ρ, (r, κ) and its windows' values (`motion_stats::AxisWindow`, `15_stats.md` §1,
//!   §2.1): the trajectory sums each window of the window table (`Reads`) over its own span alone, on the in-step
//!   path's Gauss–Legendre points.
//! - **The loss** is a first passage: at every step's end and after every jump, by `Scene::loss_energy`. Lost, that
//!   moment is the last state; the readings after it are not held. A window the loss falls in keeps the part the atom
//!   was held in (its upper end cut at the loss, `one` its actual length); a window after the loss is empty
//!   (`one` = 0). Unresolved and failed trajectories, which are not counted, leave their open windows none.
//! - **Checkpoints and replay** (§10): the trajectory stores its state on a binary lattice of step ends, spaced no more
//!   than a quarter of the shortest temperature window: (r, κ, ψ, the Brownian tree's branch, the open windows' partial
//!   sums). Any reading time's state is replayed from the last checkpoint before it, bit-equal to the original; the
//!   replay reads and changes nothing.

use crate::brownian::{split, Branch, Brownian};
use crate::quadrature::fewest;
use crate::step::{Context, Path, Step, StepError, Stepped};
pub use crate::step::State;
use motion_atom::GROUND;
use motion_core::units::rounding;
use motion_core::{Purpose, Stream, Vec3, Work, C64};
use motion_model::{Model, Walked};
use motion_stats::{AxisWindow, Start};

/// What a trajectory ended as (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub enum Fate {
    /// Held to the run's end.
    Held,
    /// Lost at t (µs): the loss energy passed the escape value.
    Lost { t: f64 },
    /// Unresolved at t (`14_step.md` §8).
    Unresolved { t: f64 },
    /// Failed at t: refused to round-off, or the model gave no number (`18_solve.md` §5).
    Failed { t: f64, reason: String },
}

/// One window of the window table: a temperature or push window on one lab axis, belonging to the reading at `at`
/// (`15_stats.md` §2.1). The trajectory sums over [lower, upper] alone the integrals of 1, κ_axis and κ_axis² and of
/// κ_axis·(t − origin)^j, j = 0..=degree.
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    /// The reading time (µs) whose `Reading::windows` carries this window.
    pub at: f64,
    /// The lab axis (0, 1, 2 for x, y, z).
    pub axis: usize,
    /// The window's ends (µs), lower already cut at t = 0; lower < upper.
    pub lower: f64,
    pub upper: f64,
    /// The time powers' origin (µs).
    pub origin: f64,
    /// The Legendre degree p (`motion_stats::shape_degree(ω·h)`).
    pub degree: usize,
}

/// The window table the readings fill (the `reads` of `Trajectory::run`): every window of every reading time, at most
/// one per (reading time, axis).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Reads {
    pub windows: Vec<Window>,
}

/// One reading (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// The reading time (µs).
    pub t: f64,
    /// Whether the atom is held there (false once lost).
    pub held: bool,
    /// ρ_s/tr ρ lifted to the 32 shown rows (the last held state's once lost).
    pub rows: Vec<f64>,
    /// Position (µm) and wave number (1/µm), the step's path's value there.
    pub r: Vec3,
    pub kappa: Vec3,
    /// The trajectory's ∫x dt (x_pop, x_T) to the reading (µs, `13_node.md` §4): through the step the reading lies in
    /// (the last held step's once lost) -- the ledger's X̄(t).
    pub deviation: (f64, f64),
    /// Per lab axis the values of this reading's window (`Reads`), summed over the window's own span; filled when the
    /// trajectory passes the upper end, so a window may reach past `t`. Lost within or before the window: the part the
    /// atom was held in (upper cut at the loss, `one` its length; empty, `one` = 0, when lost before it). None where
    /// the table gives this reading no window on the axis, or the trajectory ended unresolved or failed before the
    /// window's upper end (not counted).
    pub windows: [Option<AxisWindow>; 3],
}

/// A stored state on the binary lattice (spec §10).
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    state: State,
    branch: Branch,
    /// The windows open at the checkpoint: their index in `Reads::windows` and their partial sums.
    open: Vec<(usize, AxisWindow)>,
    /// The jumps and the emitted photons' Σk² so far.
    photons: (u64, f64),
    /// The constant steps taken to it, and their τ (µs).
    steps: u64,
    tau: f64,
}

/// One trajectory's run (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// The readings at the reading times reached, in time order.
    pub readings: Vec<Reading>,
    /// ∫x dt, (x_pop, x_T) (µs) (`13_node.md` §4).
    pub deviation: (f64, f64),
    pub work: Work,
    pub fate: Fate,
    /// The checkpoints on the binary lattice.
    pub checkpoints: Vec<Checkpoint>,
    /// The constant steps taken.
    pub steps: u64,
    /// The jumps made (the photons emitted).
    pub jumps: u64,
    /// Σ k_c² over the emitted photons (rad²/µm²): with `jumps`, the mean k² of T_sc's recoil temperature
    /// (`01_principles.md` §2).
    pub photon_k2: f64,
    /// The explicit model's fast-part account ∫x dt (µs), as the node deviation's (`13_node.md` §4): the K_f map's
    /// relative error and the white-noise approximation's (ν/κ_F,min)², each summed over the steps times τ
    /// (`14_step.md` §7 step 7); zero on all-ground models. Reader: motion-solve's ledger, the optical item.
    pub fast_account: (f64, f64),
    /// Every node the trajectory made, noted (`Walked`: per lab axis Σ κ_a², the nodes, the least tweezer intensity share
    /// s; `14_step.md` §9, `13_node.md` §2.3). Reader: motion-solve, reducing the scout's trajectories in their number's
    /// order (`Walked::reduce`) into the tables' walked range (`Model::buy`; `least_s` the low end of their cover).
    pub walked: Walked,
}

/// One trajectory: its start, its streams and its Brownian lattice (spec §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Trajectory {
    pub start: Start,
    /// The run's seed (`10_core.md` §6).
    pub seed: u64,
    /// The Brownian lattice width (µs): the scout's first-level companion step (`14_step.md` §7).
    pub lattice: f64,
    /// The run's end (µs).
    pub end: f64,
    /// The checkpoints' spacing (µs), no more than a quarter of the shortest temperature window.
    pub spacing: f64,
}

impl Checkpoint {
    /// The stored time (µs).
    pub fn t(&self) -> f64 {
        self.state.t
    }
}

/// The step grid (spec 14 §9): a time as its step index and whether it is that index's grid point t_k = k·τ (within the
/// time's rounding), else the index of the step it lies inside. The one conversion of times to steps: the readings'
/// steps, `state_at`, the resumed runs.
pub(crate) fn locate(t: f64, tau: f64) -> (u64, bool) {
    let x = t / tau;
    let k = x.round();
    if k >= 0.0 && (t - grid(k as u64, tau)).abs() <= rounding(4) * t.abs().max(tau) {
        (k as u64, true)
    } else {
        (x.floor().max(0.0) as u64, false)
    }
}

/// t_k = k·τ, the grid's one expression.
pub(crate) fn grid(k: u64, tau: f64) -> f64 {
    k as f64 * tau
}

/// The step that reads a stop: one on t_k is read by step k − 1 (at its end), one inside step k by step k.
fn owner(s: f64, tau: f64) -> u64 {
    match locate(s, tau) {
        (k, true) => k.saturating_sub(1),
        (k, false) => k,
    }
}

/// The steps a run to t takes: to the grid point at or past it.
fn steps_to(t: f64, tau: f64) -> u64 {
    match locate(t, tau) {
        (k, true) => k,
        (k, false) => k + 1,
    }
}

impl<'m> Run<'m> {
    /// The next top-level step (index `steps`) with the stops it reads; after it the state's time is the grid's.
    fn step_on_grid(&mut self, reads: &Reads, stops: &[f64]) -> Option<Fate> {
        let (j, tau) = (self.steps, self.tau);
        let here: Vec<f64> = stops[self.next_stop.min(stops.len())..].iter().copied().take_while(|&s| owner(s, tau) <= j).collect();
        self.state.t = grid(j, tau);
        let fate = self.advance(reads, &here, tau);
        if fate.is_none() {
            self.steps += 1;
            self.state.t = grid(self.steps, tau);
        }
        fate
    }
}

/// A run in progress: the state, the paths, the windows' sums and what has been read.
struct Run<'m> {
    ctx: Context<'m>,
    state: State,
    brownian: Brownian,
    /// Per window of the table its sums so far; none until its lower end is passed.
    sums: Vec<Option<AxisWindow>>,
    readings: Vec<Reading>,
    deviation: (f64, f64),
    fast_account: (f64, f64),
    walked: Walked,
    work: f64,
    photons: (u64, f64),
    steps: u64,
    /// The last shown rows (for the readings after a loss).
    rows: Vec<f64>,
    /// The states at the readings (for `state_at`).
    states: Vec<State>,
    /// The constant step (µs).
    tau: f64,
    /// The index of the next stop to read.
    next_stop: usize,
    /// The first step's jump power λ·w (`probe_step`).
    jump_power: Option<f64>,
    /// The counted work the stretch may spend (`probe_step`; +∞ for a run), and whether it went past it.
    budget: f64,
    over: bool,
}

/// An empty window's sums.
fn empty(window: &Window) -> AxisWindow {
    AxisWindow { lower: window.lower, origin: window.origin, one: 0.0, kappa: 0.0, kappa2: 0.0, moments: vec![0.0; window.degree + 1] }
}

impl<'m> Run<'m> {
    /// The windows' sums over [a, b] of a step on its in-step path: Gauss–Legendre points enough for the path's
    /// oscillation (twice the flow's largest rate, κ² doubling it) times the powers to p + 2. Work: per point a flow
    /// and the sums.
    fn sum_windows(&mut self, reads: &Reads, path: &Path, a: f64, b: f64) {
        let hm = path.hbar_over_mass;
        let rate = path.reference.curvatures.iter().map(|l| (hm * l.abs()).sqrt()).fold(0.0, f64::max);
        for (i, window) in reads.windows.iter().enumerate() {
            let (lo, hi) = (a.max(window.lower), b.min(window.upper));
            if !(hi > lo) {
                continue;
            }
            let m = fewest(4.0 * rate, hi - lo, 1, window.degree + 2);
            let rule = crate::quadrature::rule(m);
            let sums = self.sums[i].get_or_insert_with(|| empty(window));
            let (c, h) = (0.5 * (lo + hi), 0.5 * (hi - lo));
            for k in 0..rule.nodes.len() {
                let (t, w) = (c + h * rule.nodes[k], h * rule.weights[k]);
                let (_, kappa, work) = path.at(t);
                let x = kappa[window.axis];
                sums.one += w;
                sums.kappa += w * x;
                sums.kappa2 += w * x * x;
                let mut power = 1.0;
                for moment in sums.moments.iter_mut() {
                    *moment += w * x * power;
                    power *= t - window.origin;
                }
                self.work += work.0 + 6.0 + 2.0 * (window.degree + 1) as f64;
            }
        }
    }

    /// The readings of a step on its path: (r, κ) from the path, and the momentum's Brownian part at t exactly: the
    /// step's (ΔW, ΔZ) split at t by the bridge (`brownian::split`, from `Place(t)`), conditioned on both, its ΔW₁
    /// less the share σΔW the path spreads linearly, through Λ.
    fn read(&mut self, stepped: &Stepped, path: &Path) {
        for seen in &stepped.readings {
            let t = &seen.t;
            let (r, mut kappa, w) = path.at(*t);
            let sigma = (t - path.t0) / path.tau;
            if sigma > 0.0 && sigma < 1.0 {
                let mut stream = Stream::new(self.ctx.seed, Purpose::Place(*t), self.ctx.trajectory);
                let (first, _) = split(path.tau, sigma * path.tau, &[path.increment, path.moment], &mut stream);
                let b: Vec3 = std::array::from_fn(|a| first[0][a] - sigma * path.increment[a]);
                for (a, k) in kappa.iter_mut().enumerate() {
                    *k += path.factor[a][0] * b[0] + path.factor[a][1] * b[1] + path.factor[a][2] * b[2];
                }
            }
            self.work += w.0 + 600.0;
            self.rows = seen.rows.clone();
            self.readings.push(Reading { t: *t, held: true, rows: seen.rows.clone(), r, kappa, deviation: self.deviation, windows: [None, None, None] });
            self.states.push(State { t: *t, r, kappa, psi: seen.psi.clone(), jumps: seen.jumps, log_norm: seen.log_norm, cut: None });
        }
    }

    /// The ground populations of ψ, Σ = 1: P's states below GROUND in the model basis.
    fn populations(&self) -> [f64; GROUND] {
        self.ctx.ground_populations(&self.state.psi)
    }

    /// A stretch of length h from the state, halved where the scheme refuses (spec §9). Returns the fate when the
    /// trajectory ends in it.
    fn advance(&mut self, reads: &Reads, inside: &[f64], h: f64) -> Option<Fate> {
        let t0 = self.state.t;
        let inside = inside.to_vec();
        let before = (self.state.clone(), self.brownian.branch.clone());
        self.ctx.budget = self.budget - self.work;
        match (Step { tau: h }).attempt(&self.ctx, &mut self.state, &mut self.brownian, &inside) {
            Err(StepError::Failed(reason)) => Some(Fate::Failed { t: t0, reason }),
            Err(StepError::OverBudget(spent)) => {
                self.work += spent.0;
                self.over = true;
                Some(Fate::Failed { t: t0, reason: "over the budget of counted work".into() })
            }
            Err(StepError::Refused(refused, spent)) => {
                self.work += spent.0;
                (self.state, self.brownian.branch) = before;
                if 0.5 * h <= rounding(4) * t0.abs().max(h) {
                    return Some(Fate::Failed { t: t0, reason: format!("refused to the time's round-off: {}", refused.reason) });
                }
                if self.work > self.budget {
                    self.over = true;
                    return Some(Fate::Failed { t: t0, reason: "over the budget of counted work".into() });
                }
                // The halves take the stops of their own spans (the first up to its end and a rounding past it).
                let middle = t0 + 0.5 * h;
                let edge = middle + rounding(4) * middle.abs().max(h);
                let split = inside.iter().position(|&s| s > edge).unwrap_or(inside.len());
                let (first, second) = inside.split_at(split);
                let second = second.to_vec();
                if let Some(f) = self.advance(reads, first, 0.5 * h) {
                    return Some(f);
                }
                // The second half starts at the step's start plus the half, one expression (14 §9), not the first half's end.
                self.state.t = t0 + 0.5 * h;
                self.advance(reads, &second, 0.5 * h)
            }
            Ok(stepped) => {
                self.work += stepped.work.0;
                self.jump_power.get_or_insert(stepped.hazard * stepped.jump_work);
                self.deviation = (self.deviation.0 + stepped.deviation.0, self.deviation.1 + stepped.deviation.1);
                self.fast_account = (self.fast_account.0 + stepped.fast_account.0, self.fast_account.1 + stepped.fast_account.1);
                self.walked.add(&stepped.walked);
                for k in &stepped.photons {
                    self.photons = (self.photons.0 + 1, self.photons.1 + k * k);
                }
                if stepped.unresolved {
                    return Some(Fate::Unresolved { t: t0 });
                }
                if let Some(t) = stepped.lost {
                    // The stretch before the jump on its path: the windows to the loss, the readings before it.
                    let path = stepped.path.clone().expect("a lost step has its path to the jump");
                    self.sum_windows(reads, &path, t0, t);
                    self.read(&stepped, &path);
                    self.next_stop += stepped.readings.len();
                    return Some(Fate::Lost { t });
                }
                let path = stepped.path.clone().expect("a finished step has its path");
                self.sum_windows(reads, &path, t0, t0 + h);
                self.next_stop += stepped.readings.len();
                self.read(&stepped, &path);
                let (loss, w) = self.ctx.model.scene().loss_energy(&self.ctx.depths, &self.state.r, &self.state.kappa, &self.populations());
                self.work += w.0;
                if loss.energy > loss.escape {
                    return Some(Fate::Lost { t: self.state.t });
                }
                None
            }
        }
    }

    /// The open windows' partial sums (index, sums).
    fn open(&self, reads: &Reads) -> Vec<(usize, AxisWindow)> {
        self.sums.iter().enumerate().filter_map(|(i, s)| s.clone().filter(|_| reads.windows[i].upper > self.state.t).map(|s| (i, s))).collect()
    }

    fn checkpoint(&self, reads: &Reads) -> Checkpoint {
        Checkpoint { state: self.state.clone(), branch: self.brownian.branch.clone(), open: self.open(reads), photons: self.photons, steps: self.steps, tau: self.tau }
    }
}

/// What a priced step gave (`probe_step`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Probe {
    /// The stretch covered (µs), its counted work, the jump power λ·w (counted work a µs).
    Priced { length: f64, work: Work, jump_power: f64 },
    /// Past the budget: stopped there, with the work spent to it.
    OverBudget { spent: Work },
}

/// One step of `model` from `state` at τ, priced (`18_solve.md` §3: a candidate's counted work a µs on the first
/// rung, the prototype's `price`): the run's own stretch (`Run::advance`, the same `Step::attempt`, its refusals
/// halved over the same τ, the refused attempts' work counted in, the loss checked), with the streams of (`seed`,
/// `trajectory`) and the Brownian lattice `lattice`. Precondition: `state.psi` on this model's P (normalized), V_ref's
/// reference state its largest ground population. Guarantee: bit-equal to a run's first step from that state with that
/// reference: the length the stretch covered (µs; τ, or to the loss), the counted work, and the jump power λ·w (counted
/// work a µs): the stretch's first step's start state's hazard at its middle node times one jump's counted work there.
/// Err where the model gives no number, the state is unresolved there, or the step is refused down to the time's
/// round-off. Work: the stretch's.
/// `budget`: the counted work the probe may spend (+∞: none). Past it the stretch stops at once -- inside the panels'
/// loops, and before any point is evaluated once the panels are laid if their points' work would pass it (the same counts
/// the step keeps) -- and the probe returns `Probe::OverBudget` with the work spent. Within it, the result is the
/// budgetless probe's, bit for bit.
pub fn probe_step(model: &Model, state: &State, tau: f64, seed: u64, trajectory: u64, lattice: f64, budget: f64) -> Result<Probe, String> {
    let retained = &model.retained().states;
    if state.psi.len() != retained.len() {
        return Err(format!("the state has {} amplitudes, the model's P {}", state.psi.len(), retained.len()));
    }
    let ground = (0..retained.len())
        .filter(|&p| retained[p] < GROUND)
        .max_by(|&a, &b| state.psi[a].norm_sqr().total_cmp(&state.psi[b].norm_sqr()))
        .map_or(0, |p| retained[p]);
    let mut run = Run {
        ctx: Context::of(model, seed, trajectory, ground),
        state: state.clone(),
        brownian: Brownian::new(seed, trajectory, lattice),
        sums: Vec::new(),
        readings: Vec::new(),
        deviation: (0.0, 0.0),
        fast_account: (0.0, 0.0),
        walked: Walked::default(),
        work: 0.0,
        photons: (0, 0.0),
        steps: 0,
        rows: Vec::new(),
        states: Vec::new(),
        tau,
        next_stop: 0,
        jump_power: None,
        budget,
        over: false,
    };
    let fate = run.advance(&Reads::default(), &[], tau);
    if run.over {
        return Ok(Probe::OverBudget { spent: Work(run.work) });
    }
    let power = run.jump_power.unwrap_or(0.0);
    match fate {
        None | Some(Fate::Held) => Ok(Probe::Priced { length: tau, work: Work(run.work), jump_power: power }),
        Some(Fate::Lost { t }) => Ok(Probe::Priced { length: t - state.t, work: Work(run.work), jump_power: power }),
        Some(Fate::Unresolved { t }) => Err(format!("unresolved at {t} µs")),
        Some(Fate::Failed { reason, .. }) => Err(reason),
    }
}

impl Trajectory {
    /// A run's beginning at the trajectory's start, or at a checkpoint.
    fn begin<'m>(&self, model: &'m Model, tau: f64, reads: &Reads, from: Option<&Checkpoint>) -> Run<'m> {
        let ctx = Context::of(model, self.seed, self.start.trajectory, self.start.state);
        let retained = &model.retained().states;
        let mut brownian = Brownian::new(self.seed, self.start.trajectory, self.lattice);
        let mut sums: Vec<Option<AxisWindow>> = vec![None; reads.windows.len()];
        let (state, photons, steps) = match from {
            Some(cp) => {
                brownian.branch = cp.branch.clone();
                // The open windows the given table holds; a shorter table (an empty one: no readings wanted, `state_at`)
                // reads none of the others.
                for (i, s) in &cp.open {
                    if let Some(slot) = sums.get_mut(*i) {
                        *slot = Some(s.clone());
                    }
                }
                (cp.state.clone(), cp.photons, cp.steps)
            }
            None => {
                let mut psi = vec![C64::ZERO; retained.len()];
                if let Some(p) = retained.iter().position(|&s| s == self.start.state) {
                    psi[p] = C64::ONE;
                }
                (State { t: 0.0, r: self.start.r, kappa: self.start.kappa, psi, jumps: 0, log_norm: 0.0, cut: None }, (0, 0.0), 0)
            }
        };
        Run { ctx, state, brownian, sums, readings: Vec::new(), deviation: (0.0, 0.0), fast_account: (0.0, 0.0), walked: Walked::default(), work: 0.0, photons, steps, rows: Vec::new(), states: Vec::new(), tau, next_stop: 0, jump_power: None, budget: f64::INFINITY, over: false }
    }

    /// The run to the end at the constant step τ, reading at `stops` (spec §9). Precondition: τ inside the stability
    /// edge; `stops` ascending in (0, end], holding every window's `at`. Guarantee: bit-for-bit the same for the same
    /// inputs, whatever the threads; the loss a first passage by `Scene::loss_energy`; the fate one of held, lost,
    /// unresolved, failed; each window summed over its own span. Work: the steps' counted work.
    pub fn run(&self, model: &Model, tau: f64, stops: &[f64], reads: &Reads) -> Outcome {
        crate::quadrature::tabled_rules();
        let mut run = self.begin(model, tau, reads, None);
        // The binary lattice: every 2^j-th step, τ·2^j the largest within the spacing.
        let mut every = 1u64;
        while tau * (2 * every) as f64 <= self.spacing {
            every *= 2;
        }
        let mut checkpoints = vec![run.checkpoint(reads)];
        let mut fate = Fate::Held;
        let total = steps_to(self.end, tau);
        while run.steps < total {
            if let Some(f) = run.step_on_grid(reads, stops) {
                fate = f;
                break;
            }
            if run.steps % every == 0 {
                checkpoints.push(run.checkpoint(reads));
            }
        }
        // The readings after the end: not held once lost; none for unresolved or failed trajectories.
        if let Fate::Lost { t } = fate {
            let _ = t;
            for &s in &stops[run.next_stop.min(stops.len())..] {
                run.readings.push(Reading { t: s, held: false, rows: run.rows.clone(), r: run.state.r, kappa: run.state.kappa, deviation: run.deviation, windows: [None, None, None] });
            }
        }
        let held_or_lost = matches!(fate, Fate::Held | Fate::Lost { .. });
        let end = run.state.t;
        for reading in &mut run.readings {
            for (i, window) in reads.windows.iter().enumerate() {
                if window.at != reading.t {
                    continue;
                }
                let closed = window.upper <= end || held_or_lost;
                if closed && (held_or_lost || window.upper <= end) {
                    reading.windows[window.axis] = Some(run.sums[i].clone().unwrap_or_else(|| empty(window)));
                }
            }
        }
        Outcome {
            readings: run.readings,
            deviation: run.deviation,
            work: Work(run.work),
            fate,
            checkpoints,
            steps: run.steps,
            jumps: run.photons.0,
            photon_k2: run.photons.1,
            fast_account: run.fast_account,
            walked: run.walked,
        }
    }

    /// The one replay path (spec §10): from `checkpoint` at its τ, the steps run on until `until` (or the trajectory's
    /// end), reading at `to`. Returns the run and the fate it met (`Held` where none). Work: the steps', in the run.
    fn replay_run<'m>(&self, model: &'m Model, checkpoint: &Checkpoint, to: f64, until: f64, reads: &Reads) -> (Run<'m>, Fate) {
        let mut run = self.begin(model, checkpoint.tau, reads, Some(checkpoint));
        let stops = [to];
        let total = steps_to(until.min(self.end), checkpoint.tau);
        let mut fate = Fate::Held;
        while run.steps < total {
            if let Some(f) = run.step_on_grid(reads, &stops) {
                fate = f;
                break;
            }
        }
        (run, fate)
    }

    /// The reading at `to` replayed from `checkpoint` (spec §10). Precondition: the checkpoint is this trajectory's at
    /// the same τ (the checkpoint's own) and model, before `to`; `reads` the run's window table, or that table with
    /// windows appended after it (the original windows keep their indices; every appended window starts after the
    /// checkpoint). Guarantee: the reading bit-equal to the original run's at `to`; every window of the reading at `to`
    /// summed to its upper end (the replay runs on to the last of them), the original windows' values bit-equal to the
    /// original run's (the checkpoint holds their partial sums, the steps after it are the same), an appended window's
    /// as a run with the appended table gives it; lost, the held part; unresolved or failed before a window's end,
    /// none. Reads only. Work: the replayed steps'.
    pub fn replay(&self, model: &Model, tau: f64, checkpoint: &Checkpoint, to: f64, reads: &Reads) -> (Reading, Work) {
        debug_assert_eq!(tau, checkpoint.tau, "a checkpoint replays at its own step");
        let last = reads.windows.iter().filter(|w| w.at == to).map(|w| w.upper).fold(to, f64::max);
        let (run, fate) = self.replay_run(model, checkpoint, to, last, reads);
        let mut reading = run.readings.iter().find(|r| r.t == to).cloned().unwrap_or_else(|| Reading {
            t: to,
            held: false,
            rows: run.rows.clone(),
            r: run.state.r,
            kappa: run.state.kappa,
            deviation: run.deviation,
            windows: [None, None, None],
        });
        let lost = matches!(fate, Fate::Lost { .. });
        if let Fate::Lost { t } = fate {
            if t < to {
                reading.held = false;
            }
        }
        for (i, window) in reads.windows.iter().enumerate() {
            if window.at == to && (lost || window.upper <= run.state.t) {
                reading.windows[window.axis] = Some(run.sums[i].clone().unwrap_or_else(|| empty(window)));
            }
        }
        (reading, Work(run.work))
    }

    /// The whole state at t (r, κ, ψ normalized with its survival law 𝓛, `State::unnormalized` the state the law
    /// gives), replayed from the outcome's last checkpoint at or before t by the replay's one path (`replay_run`).
    /// Precondition: `outcome` this trajectory's run on `model`. Guarantee: bit-equal to the original trajectory's: a
    /// step end's state as the step left it, a time inside a step the bystander's (the propagation's state there, the
    /// position and momentum the step's path's with its exact bridge). Err where t lies after the trajectory's loss,
    /// unresolved stop or failure, or beyond its end. Work: the replayed steps'.
    pub fn state_at(&self, model: &Model, outcome: &Outcome, t: f64) -> Result<(State, Work), String> {
        let ended = match &outcome.fate {
            Fate::Held => None,
            Fate::Lost { t } | Fate::Unresolved { t } | Fate::Failed { t, .. } => Some(*t),
        };
        if ended.is_some_and(|e| t > e) || t > self.end {
            return Err(format!("no state at {t} µs: the trajectory ended at {} µs ({:?})", ended.unwrap_or(self.end), outcome.fate));
        }
        // t on the step grid (`locate`, the one conversion): a grid point's state is that step end's, a time inside a
        // step the bystander's there.
        let tau = outcome.checkpoints.first().map_or(f64::NAN, |c| c.tau);
        let (k, on_end) = locate(t, tau);
        let checkpoint = outcome.checkpoints.iter().filter(|c| c.steps <= k).last().ok_or("no checkpoint before the time")?;
        if on_end && checkpoint.steps == k {
            return Ok((checkpoint.state.clone(), Work(0.0)));
        }
        let (run, fate) = self.replay_run(model, checkpoint, t, t, &Reads::default());
        if on_end && run.steps == k && !matches!(fate, Fate::Lost { .. }) {
            return Ok((run.state.clone(), Work(run.work)));
        }
        match run.states.iter().find(|s| s.t == t) {
            Some(s) => Ok((s.clone(), Work(run.work))),
            None => Err(format!("no state at {t} µs: the replay ended at {} µs ({fate:?})", run.state.t)),
        }
    }
}

#[cfg(test)]
mod tests;
