//! One trajectory (spec `14_step.md` §9–§10). Owner (`20_ownership.md` §1–§2) of "丢失（首次通过）" through
//! `Scene::loss_energy`, and of the judgement "轨迹丢失".
//!
//! - One constant step τ. A step the scheme refuses (`Refused`) is halved; refused down to the time's round-off, the
//!   trajectory ends failed (`Fate::Failed`), counted.
//! - **Readings are bystanders**: a reading time inside a step takes the state as the step's propagation passes it,
//!   the position the step's path's value at that moment: the smooth in-step path (`step::Path`) and the Brownian
//!   bridge at that time conditioned on the step's ΔW and ΔZ, drawn from the `Place(time)` stream. A reading changes nothing of the
//!   trajectory. It reads ρ/tr ρ, (r, κ) and its windows' values (`motion_stats::AxisWindow`, `15_stats.md` §1,
//!   §2.1): the trajectory keeps running sums from t = 0 (`windows.rs`), and a window of the window table (`Reads`) is
//!   the difference of the sums between its two ends -- one pass for every window, however many the table holds.
//! - **The loss** is a first passage: at every step's end and after every jump, by `Scene::loss_energy`. Lost, that
//!   moment is the last state; the readings after it are not held. A window the loss falls in keeps the part the atom
//!   was held in (its upper end cut at the loss, `one` its actual length); a window after the loss is empty
//!   (`one` = 0). Unresolved and failed trajectories, which are not counted, leave their open windows none.
//! - **Checkpoints and replay** (§10): a trajectory whose states are read later (`Trajectory::spacing` within its
//!   end) stores its state on a binary lattice of step ends, spaced no more than the spacing: (r, κ, ψ, the Brownian
//!   tree's branch, the photons). Any time's state is replayed from the last checkpoint before it, bit-equal to the
//!   original (`state_at`); the replay reads and changes nothing. A trajectory none reads the states of (its spacing
//!   past its end) stores the start alone.

use crate::brownian::{split, Branch, Brownian};
use crate::step::{Context, Path, Step, StepError, Stepped};
pub use crate::step::State;
use motion_atom::GROUND;
use motion_core::units::rounding;
use motion_core::{Purpose, Stream, Vec3, Work, C64};
use motion_model::{Model, Walked};
use crate::windows::Windows;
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
/// (`15_stats.md` §2.1). Its values are the integrals over [lower, upper] of 1, κ_axis and κ_axis² and of κ_axis·y^j,
/// j = 0..=degree, y the axis's grid origin's time (`windows.rs`): the running sums' differences between its ends.
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    /// The reading time (µs) whose `Reading::windows` carries this window.
    pub at: f64,
    /// The lab axis (0, 1, 2 for x, y, z).
    pub axis: usize,
    /// The window's ends (µs), lower already cut at t = 0; lower < upper.
    pub lower: f64,
    pub upper: f64,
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
    /// The bound the lift's tail puts on each shown row here (absolute; `Ctx::rows`, `Node::lift_tail`): the ledger's
    /// strict part of the rows (`motion-solve` looks.rs `Strict::lifted`). Zero once lost (the rows are then not counted).
    pub lifted: f64,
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
    /// The checkpoints on the binary lattice (the start alone where the trajectory's spacing is past its end).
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
    /// The checkpoints' spacing (µs), no more than a quarter of the shortest temperature window; past `end` where no
    /// state of the trajectory is read later (no lattice, the start alone).
    pub spacing: f64,
}

impl Checkpoint {
    /// The stored time (µs).
    pub fn t(&self) -> f64 {
        self.state.t
    }
    /// LIMIT STUDY F: the stored state.
    #[cfg(test)]
    pub(crate) fn state_of(&self) -> &State {
        &self.state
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
    /// The window table's running sums (`windows.rs`).
    windows: Windows,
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

impl<'m> Run<'m> {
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
            self.readings.push(Reading { t: *t, held: true, rows: seen.rows.clone(), r, kappa, deviation: self.deviation, lifted: seen.lifted, windows: [None, None, None] });
            self.states.push(State { t: *t, r, kappa, psi: seen.psi.clone(), jumps: seen.jumps, log_norm: seen.log_norm, cut: None, pending: self.state.pending });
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
                    self.windows.add(reads, t0, t, &path, &mut self.work);
                    self.read(&stepped, &path);
                    self.next_stop += stepped.readings.len();
                    return Some(Fate::Lost { t });
                }
                let path = stepped.path.clone().expect("a finished step has its path");
                self.windows.add(reads, t0, t0 + h, &path, &mut self.work);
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

    fn checkpoint(&self) -> Checkpoint {
        Checkpoint { state: self.state.clone(), branch: self.brownian.branch.clone(), photons: self.photons, steps: self.steps, tau: self.tau }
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
thread_local! {
    /// LIMIT-K round 6 (item 6): the last probe's walked nodes on this thread (the price table's research).
    pub static PROBE_NODES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// LIMIT-K round 6 (item 6): the last priced model's mean walked nodes a step and the step's τ (µs), as f64 bits (the
/// price table reads the reference's: its nodes a step are the scene's for every explicit model).
pub static PRICED_NODES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PRICED_TAU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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
        windows: Windows::new(&Reads::default()),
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
    PROBE_NODES.with(|c| c.set(run.walked.nodes));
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
        let (state, photons, steps) = match from {
            Some(cp) => {
                brownian.branch = cp.branch.clone();
                (cp.state.clone(), cp.photons, cp.steps)
            }
            None => {
                let mut psi = vec![C64::ZERO; retained.len()];
                if let Some(p) = retained.iter().position(|&s| s == self.start.state) {
                    psi[p] = C64::ONE;
                }
                (State { t: 0.0, r: self.start.r, kappa: self.start.kappa, psi, jumps: 0, log_norm: 0.0, cut: None, pending: [[0.0; 3]; 3] }, (0, 0.0), 0)
            }
        };
        Run { ctx, state, brownian, windows: Windows::new(reads), readings: Vec::new(), deviation: (0.0, 0.0), fast_account: (0.0, 0.0), walked: Walked::default(), work: 0.0, photons, steps, rows: Vec::new(), states: Vec::new(), tau, next_stop: 0, jump_power: None, budget: f64::INFINITY, over: false }
    }

    /// The run to the end at the constant step τ, reading at `stops` (spec §9). Precondition: τ inside the stability
    /// edge; `stops` ascending in (0, end], holding every window's `at`. Guarantee: bit-for-bit the same for the same
    /// inputs, whatever the threads; the loss a first passage by `Scene::loss_energy`; the fate one of held, lost,
    /// unresolved, failed; each window the running sums' difference between its ends. Work: the steps' counted work.
    pub fn run(&self, model: &Model, tau: f64, stops: &[f64], reads: &Reads) -> Outcome {
        // LIMIT-K round 7 (item 7): a trajectory's own time outside its steps' attempts is the scout's.
        let _kt = motion_core::kt::enter(motion_core::kt::SCOUT);
        crate::quadrature::tabled_rules();
        let mut run = self.begin(model, tau, reads, None);
        // The binary lattice: every 2^j-th step, τ·2^j the largest within the spacing; none past the end.
        let mut every = u64::MAX;
        if self.spacing < self.end {
            every = 1;
            while tau * (2 * every) as f64 <= self.spacing {
                every *= 2;
            }
        }
        let mut checkpoints = vec![run.checkpoint()];
        let mut fate = Fate::Held;
        let total = steps_to(self.end, tau);
        while run.steps < total {
            if let Some(f) = run.step_on_grid(reads, stops) {
                fate = f;
                break;
            }
            if run.steps % every == 0 {
                checkpoints.push(run.checkpoint());
            }
        }
        // The readings after the end: not held once lost; none for unresolved or failed trajectories.
        if let Fate::Lost { t } = fate {
            let _ = t;
            for &s in &stops[run.next_stop.min(stops.len())..] {
                run.readings.push(Reading { t: s, held: false, rows: run.rows.clone(), r: run.state.r, kappa: run.state.kappa, deviation: run.deviation, lifted: 0.0, windows: [None, None, None] });
            }
        }
        let held_or_lost = matches!(fate, Fate::Held | Fate::Lost { .. });
        let values = std::mem::replace(&mut run.windows, Windows::new(&Reads::default())).close(reads, held_or_lost);
        // LIMIT-C research (temporary): ZLC_C_FASTWIN=1 matches the windows to the readings by a map, not every
        // window against every reading.
        static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FAST.get_or_init(|| std::env::var("ZLC_C_FASTWIN").as_deref() == Ok("1")) {
            let mut at: std::collections::HashMap<u64, usize> = std::collections::HashMap::with_capacity(run.readings.len());
            for (i, r) in run.readings.iter().enumerate() {
                at.insert(r.t.to_bits(), i);
            }
            for (window, value) in reads.windows.iter().zip(&values) {
                if let Some(&i) = at.get(&window.at.to_bits()) {
                    run.readings[i].windows[window.axis] = value.clone();
                }
            }
        } else {
        for reading in &mut run.readings {
            for (window, value) in reads.windows.iter().zip(&values) {
                if window.at == reading.t {
                    reading.windows[window.axis] = value.clone();
                }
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

    /// The whole state at t (r, κ, ψ normalized with its survival law 𝓛, `State::unnormalized` the state the law
    /// gives), replayed from the outcome's last checkpoint at or before t by the replay's one path (`replay_run`).
    /// Precondition: `outcome` this trajectory's run on `model`. Guarantee: bit-equal to the original trajectory's: a
    /// step end's state as the step left it, a time inside a step the bystander's (the propagation's state there, the
    /// position and momentum the step's path's with its exact bridge). Err where t lies after the trajectory's loss,
    /// unresolved stop or failure, or beyond its end. Work: the replayed steps'.
    /// LIMIT-G round 6 research: the states at the ascending times `times`, one replay a checkpoint's stretch with
    /// every time inside it a stop (`state_at` replays once a time); a time on a step end by `state_at` itself.
    pub fn states_at(&self, model: &Model, outcome: &Outcome, times: &[f64]) -> Result<Vec<State>, String> {
        let tau = outcome.checkpoints.first().map_or(f64::NAN, |c| c.tau);
        let mut out: Vec<Option<State>> = vec![None; times.len()];
        let mut i = 0;
        while i < times.len() {
            let (k, on_end) = locate(times[i], tau);
            if on_end {
                out[i] = Some(self.state_at(model, outcome, times[i])?.0);
                i += 1;
                continue;
            }
            let ci = outcome.checkpoints.iter().rposition(|c| c.steps <= k).ok_or("no checkpoint before the time")?;
            let next = outcome.checkpoints.get(ci + 1).map(|c| c.steps);
            let mut j = i;
            let mut stops = Vec::new();
            while j < times.len() {
                let (kj, ej) = locate(times[j], tau);
                if ej || next.is_some_and(|n| kj >= n) {
                    break;
                }
                stops.push(times[j]);
                j += 1;
            }
            let ended = match &outcome.fate {
                Fate::Held => None,
                Fate::Lost { t } | Fate::Unresolved { t } | Fate::Failed { t, .. } => Some(*t),
            };
            let last = *stops.last().unwrap();
            if ended.is_some_and(|e| last > e) || last > self.end {
                return Err(format!("no state at {last} µs: the trajectory ended"));
            }
            let checkpoint = &outcome.checkpoints[ci];
            let mut run = self.begin(model, checkpoint.tau, &Reads::default(), Some(checkpoint));
            let total = steps_to(last.min(self.end), checkpoint.tau);
            while run.steps < total {
                if run.step_on_grid(&Reads::default(), &stops).is_some() {
                    break;
                }
            }
            for (o, t) in out[i..j].iter_mut().zip(&stops) {
                *o = run.states.iter().find(|s| s.t == *t).cloned();
            }
            for x in i..j {
                if out[x].is_none() {
                    out[x] = Some(self.state_at(model, outcome, times[x])?.0);
                }
            }
            i = j;
        }
        Ok(out.into_iter().map(|x| x.unwrap()).collect())
    }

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
