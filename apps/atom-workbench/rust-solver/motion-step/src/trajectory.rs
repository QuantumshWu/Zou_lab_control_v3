//! One trajectory (spec `14_step.md` §9–§10). Owner (`20_ownership.md` §1–§2) of "丢失（首次通过）" through
//! `Scene::loss_energy`, and of the judgement "轨迹丢失".
//!
//! - One constant step τ. A step that gives no result -- the scheme refuses it (`Refused`) or a number fails in it (a
//!   node, the kernel's block decomposition, a photon's draw: `StepError::Failed`) -- is halved and taken again
//!   (FINAL §2.4); halved down to the time's round-off and still none, the trajectory ends failed (`Fate::Failed`), with
//!   the last reason, counted.
//! - **Readings are bystanders**: a reading time inside a step takes the state as the step's propagation passes it,
//!   the position the step's path's value at that moment: the smooth in-step path (`step::Path`) and the Brownian
//!   bridge at that time conditioned on the step's ΔW and ΔZ, drawn from the `Place(time)` stream. A reading changes nothing of the
//!   trajectory. It reads ρ/tr ρ, (r, κ) and its windows' values (`motion_stats::AxisWindow`, `15_stats.md` §1,
//!   §2.1): the trajectory keeps running sums from t = 0 (`windows.rs`), and a window of the window table (`Reads`) is
//!   the difference of the sums between its two ends -- one pass for every window, however many the table holds.
//! - **The loss** is a first passage: at every step's end and after every jump, by `Scene::loss_energy`. Lost, that
//!   moment is the last state, and nothing is read after it (FINAL_8state_pipeline §2.5): the fate `Lost { t }` says
//!   it (the readers count the trajectory lost at every later time). A window of a reading before the loss that the
//!   loss falls in keeps the part the atom was held in (its upper end cut at the loss, `one` its actual length).
//!   Unresolved and failed trajectories, which are not counted, leave their open windows none.
//! - **Each window to its reading** by its time (a binary search on the readings' times), not by comparing pairs.

use crate::brownian::{split, Branch, Brownian};
use crate::photon::LINES;
use crate::step::{Bystander, Context, Path, Step, StepError};
pub use crate::step::State;
use crate::windows::Windows;
use motion_atom::GROUND;
use motion_core::parts::{self, Part};
use motion_core::units::{rounding, KERNEL_TOLERANCE};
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
    /// Failed at t: a step halved to the time's round-off still gave no result (FINAL §2.4), with its reason.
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

/// One reading (spec §9): made only while the atom is held.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// The reading time (µs).
    pub t: f64,
    /// The 32 shown rows over the state's own norm (`Context::rows`): the diagonal of M·yy†·M†, y = x/‖x‖, M = [1; L]
    /// -- P's rows sum to 1, all to the reading's weight T/‖x‖² ≥ 1. The estimators take their ratio of means
    /// (`motion_stats::estimate`, FINAL §2.6).
    pub rows: Vec<f64>,
    /// Position (µm) and wave number (1/µm), the step's path's value there.
    pub r: Vec3,
    pub kappa: Vec3,
    /// The trajectory's ∫x dt (x_pop, x_T) to the reading (µs, `13_node.md` §4): through the step the reading lies in
    /// -- the ledger's X̄(t).
    pub deviation: (f64, f64),
    /// The bound the lift's tail puts on this reading's share of the shown rows (`Context::rows`, `Node::lift_tail`):
    /// summed over the held readings over the counted trajectories, the ledger's strict part of the rows
    /// (`motion-solve` looks.rs `Strict::lifted`).
    pub lifted: f64,
    /// The photons emitted from t = 0 to the reading, per line (`photon::LINES`: 780 nm, then 795 nm; a photon of
    /// neither line, the tweezer's light scattered, in neither, `photon::lines_of`). Reader: motion-solve's tally
    /// (`Tally::photons`, the result's photons per atom).
    pub photons: [u64; LINES],
    /// Per lab axis the values of this reading's window (`Reads`), summed over the window's own span; filled when the
    /// trajectory passes the upper end, so a window may reach past `t`. Lost within the window: the part the atom was
    /// held in (upper cut at the loss, `one` its length). None where
    /// the table gives this reading no window on the axis, or the trajectory ended unresolved or failed before the
    /// window's upper end (not counted).
    pub windows: [Option<AxisWindow>; 3],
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
    /// The constant steps taken.
    pub steps: u64,
    /// The step attempts that gave no result, refused or failed (each halved). Readers: motion-solve's pilot (its stage
    /// log) and result (a note where any; `pilot::refused_steps`).
    pub refused: u64,
    /// The jumps made (the photons emitted).
    pub jumps: u64,
    /// Σ k_c² over the emitted photons (rad²/µm²): with `jumps`, the mean k² of T_sc's recoil temperature
    /// (`01_principles.md` §2).
    pub photon_k2: f64,
    /// The photons emitted per line to where the trajectory ended (`Reading::photons`): a lost atom's count from its
    /// loss on. Reader: motion-solve's tally (`Tally::photons`).
    pub photons: [u64; LINES],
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
}

/// The step grid (spec 14 §9): a time as its step index and whether it is that index's grid point t_k = k·τ (within the
/// time's rounding), else the index of the step it lies inside. The one conversion of times to steps: the readings'
/// steps and the run's length.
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
        let t0 = parts::now();
        let from = self.next_stop.min(stops.len());
        let here = &stops[from..from + stops[from..].iter().take_while(|&&s| owner(s, tau) <= j).count()];
        parts::step_begin(!here.is_empty());
        let t1 = parts::mark(Part::GridRest, t0);
        self.state.t = grid(j, tau);
        let fate = self.advance(reads, here, tau);
        parts::mark(Part::Advance, t1);
        parts::step_end();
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
    walked: Walked,
    work: f64,
    photons: (u64, f64),
    /// The photons emitted so far per line (`Reading::photons`).
    lines: [u64; LINES],
    steps: u64,
    refused: u64,
    /// The constant step (µs).
    tau: f64,
    /// The index of the next stop to read.
    next_stop: usize,
    /// The state and the Brownian branch at the start of the stretch in hand, put back where the step gives no result
    /// (`advance`): a workspace, overwritten at every stretch, its vectors kept from step to step.
    saved: (State, Branch),
}

/// `saved` made the state and branch given, field by field into its own vectors (no allocation once grown); every
/// field named, so a new one is a compile error here.
fn keep(saved: &mut (State, Branch), state: &State, branch: &Branch) {
    let State { t, r, kappa, psi, jumps, log_norm } = state;
    let (s, b) = saved;
    (s.t, s.r, s.kappa, s.jumps, s.log_norm) = (*t, *r, *kappa, *jumps, *log_norm);
    s.psi.clone_from(psi);
    let Branch { nodes } = branch;
    b.nodes.clone_from(nodes);
}

impl<'m> Run<'m> {
    /// The readings of a step on its path: (r, κ) from the path, and the momentum's Brownian part at t exactly: the
    /// step's (ΔW, ΔZ) split at t by the bridge (`brownian::split`, from `Place(t)`), conditioned on both, its ΔW₁
    /// less the share σΔW the path spreads linearly, through Λ.
    fn read(&mut self, readings: Vec<Bystander>, path: &Path) {
        for seen in readings {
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
            let photons = std::array::from_fn(|l| self.lines[l] + seen.photons[l] as u64);
            self.readings.push(Reading { t: *t, rows: seen.rows, r, kappa, deviation: self.deviation, lifted: seen.lifted, photons, windows: [None, None, None] });
        }
    }

    /// A step's photons per line added to the run's, after its readings took theirs.
    fn count(&mut self, lines: &[u32; LINES]) {
        for (total, n) in self.lines.iter_mut().zip(lines) {
            *total += *n as u64;
        }
    }

    /// The ground populations of ψ, Σ = 1: P's states below GROUND in the model basis.
    fn populations(&self) -> [f64; GROUND] {
        self.ctx.ground_populations(&self.state.psi)
    }

    /// A stretch of length h from the state, halved where the step gives no result, refused or failed (FINAL §2.4,
    /// spec §9). Returns the fate when the trajectory ends in it.
    fn advance(&mut self, reads: &Reads, inside: &[f64], h: f64) -> Option<Fate> {
        let t0 = self.state.t;
        let q0 = parts::now();
        keep(&mut self.saved, &self.state, &self.brownian.branch);
        parts::mark(Part::AdvanceRest, q0);
        let attempt = (Step { tau: h, tol: KERNEL_TOLERANCE }).attempt(&self.ctx, &mut self.state, &mut self.brownian, inside);
        let q = parts::now();
        match attempt {
            Err(error) => {
                let reason = match error {
                    StepError::Refused(refused, spent) => {
                        self.work += spent.0;
                        refused.reason
                    }
                    StepError::Failed(reason) => reason,
                };
                self.refused += 1;
                std::mem::swap(&mut self.state, &mut self.saved.0);
                std::mem::swap(&mut self.brownian.branch, &mut self.saved.1);
                if 0.5 * h <= rounding(4) * t0.abs().max(h) {
                    return Some(Fate::Failed { t: t0, reason: format!("这一步对半分到时间的舍入量级仍没有结果：{reason}") });
                }
                // The halves take the stops of their own spans (the first up to its end and a rounding past it).
                let middle = t0 + 0.5 * h;
                let edge = middle + rounding(4) * middle.abs().max(h);
                let split = inside.iter().position(|&s| s > edge).unwrap_or(inside.len());
                let (first, second) = inside.split_at(split);
                if let Some(f) = self.advance(reads, first, 0.5 * h) {
                    return Some(f);
                }
                // The second half starts at the step's start plus the half, one expression (14 §9), not the first half's end.
                self.state.t = t0 + 0.5 * h;
                self.advance(reads, second, 0.5 * h)
            }
            Ok(mut stepped) => {
                self.work += stepped.work.0;
                self.deviation = (self.deviation.0 + stepped.deviation.0, self.deviation.1 + stepped.deviation.1);
                self.walked.add(&stepped.walked);
                for k in &stepped.photons {
                    self.photons = (self.photons.0 + 1, self.photons.1 + k * k);
                }
                if stepped.unresolved {
                    return Some(Fate::Unresolved { t: t0 });
                }
                if let Some(t) = stepped.lost {
                    // The stretch before the jump on its path: the windows to the loss, the readings before it.
                    let path = stepped.path.take().expect("a lost step has its path to the jump");
                    self.windows.add(reads, t0, t, &path, &mut self.work);
                    self.next_stop += stepped.readings.len();
                    self.read(stepped.readings, &path);
                    self.count(&stepped.lines);
                    return Some(Fate::Lost { t });
                }
                let path = stepped.path.take().expect("a finished step has its path");
                let q = parts::mark(Part::AdvanceRest, q);
                self.windows.add(reads, t0, t0 + h, &path, &mut self.work);
                let q = parts::mark(Part::WindowsAdd, q);
                self.next_stop += stepped.readings.len();
                self.read(stepped.readings, &path);
                self.count(&stepped.lines);
                let q = parts::mark(Part::RunRead, q);
                let (loss, w) = self.ctx.model.scene().loss_energy(&self.ctx.depths, &self.state.r, &self.state.kappa, &self.populations());
                parts::mark(Part::LossEnergy, q);
                self.work += w.0;
                if loss.energy > loss.escape {
                    return Some(Fate::Lost { t: self.state.t });
                }
                None
            }
        }
    }
}

impl Trajectory {
    /// A run's beginning at the trajectory's start.
    fn begin<'m>(&self, model: &'m Model, tau: f64, reads: &Reads) -> Run<'m> {
        let ctx = Context::of(model, self.seed, self.start.trajectory, self.start.state);
        let retained = &model.retained().states;
        let brownian = Brownian::new(self.seed, self.start.trajectory, self.lattice);
        let mut psi = vec![C64::ZERO; retained.len()];
        if let Some(p) = retained.iter().position(|&s| s == self.start.state) {
            psi[p] = C64::ONE;
        }
        let state = State { t: 0.0, r: self.start.r, kappa: self.start.kappa, psi, jumps: 0, log_norm: 0.0 };
        let saved = (state.clone(), brownian.branch.clone());
        Run { ctx, state, brownian, windows: Windows::new(reads), readings: Vec::new(), deviation: (0.0, 0.0), walked: Walked::default(), work: 0.0, photons: (0, 0.0), lines: [0; LINES], steps: 0, refused: 0, tau, next_stop: 0, saved }
    }

    /// The run to the end at the constant step τ, reading at `stops` (spec §9). Precondition: τ inside the stability
    /// edge; `stops` ascending in (0, end], holding every window's `at`. Guarantee: bit-for-bit the same for the same
    /// inputs, whatever the threads; the loss a first passage by `Scene::loss_energy`; the fate one of held, lost,
    /// unresolved, failed; each window the running sums' difference between its ends. Work: the steps' counted work.
    /// Its parts are timed (`motion_core::parts`): the marks count from its begin to its end.
    pub fn run(&self, model: &Model, tau: f64, stops: &[f64], reads: &Reads) -> Outcome {
        let r0 = parts::now();
        parts::trajectory_begin();
        let mut run = self.begin(model, tau, reads);
        parts::mark(Part::Begin, r0);
        let mut fate = Fate::Held;
        let total = steps_to(self.end, tau);
        // Its work marked as it goes (`motion_core::alive`): read by the messages' thread alone, never here.
        let mut stretch = 0;
        while run.steps < total {
            if let Some(f) = run.step_on_grid(reads, stops) {
                fate = f;
                break;
            }
            if run.steps / motion_core::alive::STRETCH != stretch {
                stretch = run.steps / motion_core::alive::STRETCH;
                motion_core::alive::worked();
            }
        }
        // No reading after the end: the fate says where the trajectory ended (FINAL §2.5).
        let held_or_lost = matches!(fate, Fate::Held | Fate::Lost { .. });
        let c0 = parts::now();
        let values = std::mem::replace(&mut run.windows, Windows::new(&Reads::default())).close(reads, held_or_lost);
        // Each window to its reading by its time (the readings ascending in t).
        for (window, value) in reads.windows.iter().zip(values) {
            if let Ok(i) = run.readings.binary_search_by(|r| r.t.total_cmp(&window.at)) {
                run.readings[i].windows[window.axis] = value;
            }
        }
        parts::mark(Part::WindowsClose, c0);
        let outcome = Outcome {
            readings: run.readings,
            deviation: run.deviation,
            work: Work(run.work),
            fate,
            steps: run.steps,
            refused: run.refused,
            jumps: run.photons.0,
            photon_k2: run.photons.1,
            photons: run.lines,
            walked: run.walked,
        };
        parts::mark(Part::Trajectory, r0);
        parts::trajectory_end();
        outcome
    }
}

#[cfg(test)]
mod tests;
