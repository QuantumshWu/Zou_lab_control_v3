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
//!
//! The worker sends through `Outbox` (a channel to the caller's thread), which drops a stage equal to the last one
//! sent; the caller's thread sends what arrives and keeps the `Clock`. In a batch (`solve_batch`) every point has its
//! own `Outbox` and its own `Clock`; the one channel carries each message with its point's place in the batch.

use crate::result::Solution;
use motion_core::units::{ALIVE, CHECKPOINT};
use std::sync::mpsc::Sender;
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
}

/// The caller thread's clock for the messages.
#[derive(Clone, Debug)]
pub(crate) struct Clock {
    pub last: Instant,
    pub stage: Option<Stage>,
    /// The evidence of work (`evidence`) at the last resend.
    pub nodes: u64,
}

impl Clock {
    /// A clock started now at the evidence `nodes`.
    pub fn new(nodes: u64) -> Clock {
        Clock { last: Instant::now(), stage: None, nodes }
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
    /// A message was sent now: the clock restarts and a stage becomes the current one.
    pub fn sent(&mut self, message: &Message) {
        self.last = Instant::now();
        if let Message::Stage(stage) = message {
            self.stage = Some(*stage);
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
}

impl Outbox {
    pub fn new(point: usize, tx: Sender<(usize, Event)>) -> Outbox {
        Outbox { point, tx, stage: None, last: Instant::now() }
    }
    fn send(&self, message: Message) {
        let _ = self.tx.send((self.point, Event::Message(message)));
    }
    /// Sends the stage when it differs from the last one sent (spec §6).
    pub fn stage(&mut self, stage: Stage) {
        if self.stage != Some(stage) {
            motion_core::trace::line("stage", || format!("{stage:?}"));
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
