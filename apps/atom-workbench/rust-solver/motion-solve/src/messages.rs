//! The messages (spec `18_solve.md` §6; owner of "消息、阶段", `20_ownership.md` §1).
//!
//! - **The clock** times the messages alone and enters no decision.
//! - **Stages**: one `Stage` at each step's start and at each change of rung, only when it changed: Model → Scout →
//!   Pilot → Product. Model carries no rung.
//! - **Liveness**, one rule for every stage, a single solve and a batch's points: where a point has sent nothing
//!   for `ALIVE`, the caller's thread sends its current stage again, provided work was done since the last time
//!   (`evidence`: the nodes made, `motion_model::nodes_made`, and the stretches of trajectories and readings worked,
//!   `motion_core::alive`); otherwise not, so that a stuck worker is caught by the UI's wait (`CHECKPOINT` twice).
//!   What a stage sends of its own -- its results, every `CHECKPOINT` between two blocks of trajectories -- is the
//!   physics' schedule and no sign of life: a block may run longer than the wait.
//! - **The round**: a stage sent again says how far its step is (`Message::Round`, `Pace`): its trajectories so far
//!   -- the scout's and the pilot's run in the step (counted by `Runner`, a change of rung included), the product's
//!   those its result rests on, from the pilot's level on --, only growing within a step; and in the product the
//!   stop's own number, its chased looks' largest total over target (`Ledger::tightest`) as the newest ledger read it
//!   (a batch's, or a checkpoint's between). The caller's thread sends it whenever it differs from the point's last
//!   one sent, at most once a `ROUND` (`Clock::round_due`), looking at every point under way at least once a `ROUND`
//!   and after every message it passes on; the liveness resend carries it too. A stuck worker's round does not change,
//!   so it sends none, and the UI's wait still catches it. It is told to the course of a running solve alone
//!   (adapter.rs `stage`), kept nowhere, and no decision reads it.
//!
//! The worker sends through `Outbox` (a channel to the caller's thread), which drops a stage equal to the last one
//! sent; the caller's thread sends what arrives and keeps the `Clock`. In a batch (`solve_batch`) every point has its
//! own `Outbox` and its own `Clock`; the one channel carries each message with its point's place in the batch.

use crate::result::Solution;
use motion_core::units::{ALIVE, CHECKPOINT};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A pipeline stage (spec §6). A stage that runs trajectories carries its rung (an index into the ladder) and the
/// rung's step τ (µs), which the protocol shows (`stepUs`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stage {
    Model,
    Scout { rung: usize, tau: f64 },
    Pilot { rung: usize, tau: f64 },
    Product { rung: usize, tau: f64 },
}

impl Stage {
    /// Whether the stage runs trajectories (its checkpoints come from the worker) (spec §6).
    pub fn runs_trajectories(&self) -> bool {
        matches!(self, Stage::Scout { .. } | Stage::Pilot { .. } | Stage::Product { .. })
    }
}

/// What a batch's caller is told of one of its points (`solve_batch`): the point's messages as it runs, then its end.
#[derive(Clone, Debug)]
pub enum Event {
    Message(Message),
    /// The point's result or its refusal; the last event of the point.
    Ended(Result<Solution, String>),
}

/// A message to the caller (spec §1).
#[derive(Clone, Debug)]
pub enum Message {
    /// A complete intermediate result and the estimated remaining time (ms), where the pace gives one.
    Checkpoint(Solution, Option<f64>),
    Stage(Stage),
    /// The stage again, with how far its round is (module documentation).
    Round(Stage, Round),
}

/// How far a step is (module documentation): its trajectories so far, and in the product the stop's number where
/// the ledger read one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Round {
    pub ran: u64,
    pub over_target: Option<f64>,
}

/// A point's count of its step (module documentation): written by the point's pipeline and the threads that run its
/// trajectories, read by the messages' thread. Decides no computation.
#[derive(Debug)]
pub struct Pace {
    ran: AtomicU64,
    /// The stop's number's bits; NaN's where none was read.
    over: AtomicU64,
}

impl Default for Pace {
    fn default() -> Pace {
        Pace { ran: AtomicU64::new(0), over: AtomicU64::new(f64::NAN.to_bits()) }
    }
}

impl Pace {
    /// One more trajectory ran.
    pub fn ran(&self) {
        self.ran.fetch_add(1, Ordering::Relaxed);
    }
    /// The step's count starts at `n` (the product: the pilot's level its result rests on).
    pub fn start_at(&self, n: usize) {
        self.ran.store(n as u64, Ordering::Relaxed);
    }
    /// The stop's number as a ledger read it (none: no chased look has one).
    pub fn read(&self, over_target: Option<f64>) {
        self.over.store(over_target.unwrap_or(f64::NAN).to_bits(), Ordering::Relaxed);
    }
    /// The step's round, where it has run a trajectory or read the stop's number.
    pub fn round(&self) -> Option<Round> {
        let ran = self.ran.load(Ordering::Relaxed);
        let over = f64::from_bits(self.over.load(Ordering::Relaxed));
        let over_target = over.is_finite().then_some(over);
        (ran > 0 || over_target.is_some()).then_some(Round { ran, over_target })
    }
    fn clear(&self) {
        self.ran.store(0, Ordering::Relaxed);
        self.read(None);
    }
}

/// The shortest interval between two rounds of a point (module documentation): the course's count turns at most
/// once a second. Decides no computation.
pub(crate) const ROUND: Duration = Duration::from_secs(1);

/// The caller thread's clock for the messages.
#[derive(Clone, Debug)]
pub(crate) struct Clock {
    pub last: Instant,
    pub stage: Option<Stage>,
    /// The evidence of work (`evidence`) at the last resend.
    pub nodes: u64,
    /// The last round sent and when.
    told: Option<(Round, Instant)>,
}

impl Clock {
    /// A clock started now at the evidence `nodes`.
    pub fn new(nodes: u64) -> Clock {
        Clock { last: Instant::now(), stage: None, nodes, told: None }
    }
    /// The round to send at `now` (module documentation): `round`, the point's round now, with the current stage,
    /// where there is a stage, the round differs from the last one sent and a `ROUND` has passed since it. Decides no
    /// computation.
    pub fn round_due(&self, round: Option<Round>, now: Instant) -> Option<(Stage, Round)> {
        let (stage, round) = (self.stage?, round?);
        match self.told {
            Some((told, at)) if told == round || now.duration_since(at) < ROUND => None,
            _ => Some((stage, round)),
        }
    }
    /// Whether `ALIVE` has passed since the last message (spec §6). Decides no computation.
    pub fn due(&self) -> bool {
        self.due_at(Instant::now())
    }
    /// `due` at the instant `now`.
    pub fn due_at(&self, now: Instant) -> bool {
        now.duration_since(self.last) >= ALIVE
    }
    /// The time left before `ALIVE` has passed (zero when due).
    pub fn left(&self) -> Duration {
        ALIVE.saturating_sub(self.last.elapsed())
    }
    /// A message was sent now: the clock restarts, a stage becomes the current one, a round the last one told.
    pub fn sent(&mut self, message: &Message) {
        self.last = Instant::now();
        match message {
            Message::Stage(stage) => self.stage = Some(*stage),
            Message::Round(_, round) => self.told = Some((*round, self.last)),
            Message::Checkpoint(..) => {}
        }
    }
    /// The stage to resend when due: the current stage, only when the evidence of work grew since the last resend
    /// (spec §6). The caller restarts the clock by `sent` when it sends it.
    pub fn resend(&mut self, nodes: u64) -> Option<Stage> {
        let stage = self.stage?;
        if nodes <= self.nodes {
            return None;
        }
        self.nodes = nodes;
        Some(stage)
    }
}

/// The evidence that the process worked (module documentation): a count that only grows.
pub(crate) fn evidence() -> u64 {
    motion_model::nodes_made() + motion_core::alive::seen()
}

/// The worker's side of the messages: the point's place in its batch, the channel to the caller's thread, the last
/// stage sent and the worker's own clock for the checkpoints of the stages that run trajectories.
pub(crate) struct Outbox {
    point: usize,
    tx: Sender<(usize, Event)>,
    stage: Option<Stage>,
    /// The last checkpoint sent (or the stage's start).
    last: Instant,
    pace: Arc<Pace>,
}

impl Outbox {
    pub fn new(point: usize, tx: Sender<(usize, Event)>, pace: Arc<Pace>) -> Outbox {
        Outbox { point, tx, stage: None, last: Instant::now(), pace }
    }
    /// The point's count of its round, for the runs to count on.
    pub fn pace(&self) -> &Arc<Pace> {
        &self.pace
    }
    fn send(&self, message: Message) {
        let _ = self.tx.send((self.point, Event::Message(message)));
    }
    /// Sends the stage when it differs from the last one sent (spec §6); a new step starts its count (`Pace`), a new
    /// rung of the same step does not.
    pub fn stage(&mut self, stage: Stage) {
        if self.stage != Some(stage) {
            motion_core::trace::line("stage", || format!("{stage:?}"));
            if self.stage.is_none_or(|s| std::mem::discriminant(&s) != std::mem::discriminant(&stage)) {
                self.pace.clear();
            }
            self.stage = Some(stage);
            self.last = Instant::now();
            self.send(Message::Stage(stage));
        }
    }
    /// A stretch of work without trajectories was done (the model error's reading by groups, the pilot's pricing):
    /// evidence for the messages' thread (module documentation). Sends nothing and decides no computation.
    pub fn beat(&self) {
        motion_core::alive::worked();
    }
    /// The stop's number as a ledger of the product read it (module documentation); in another step, nothing.
    pub fn read(&self, over_target: Option<f64>) {
        if matches!(self.stage, Some(Stage::Product { .. })) {
            self.pace.read(over_target);
        }
    }
    /// Whether a checkpoint falls due (spec §6). Decides no computation.
    pub fn due(&self) -> bool {
        self.last.elapsed() >= CHECKPOINT
    }
    /// Sends a checkpoint.
    pub fn checkpoint(&mut self, solution: Solution, remaining_ms: Option<f64>) {
        self.last = Instant::now();
        self.send(Message::Checkpoint(solution, remaining_ms));
    }
}

#[cfg(test)]
mod tests;
