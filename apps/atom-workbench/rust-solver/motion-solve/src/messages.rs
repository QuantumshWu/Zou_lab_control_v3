//! The messages (spec `18_solve.md` §6; owner of "消息、阶段", `20_ownership.md` §1).
//!
//! - **The clock** times the messages alone and enters no decision.
//! - **Stages**: one `Stage` at each step's start and at each change of rung, only when it changed: Model → Scout →
//!   Pilot → Product. Model carries no rung.
//! - **Stages without trajectories** (model building): when a `CHECKPOINT` falls due with no message, the
//!   caller's thread sends the current stage again, provided the node count (`motion_model::nodes_made`) has grown
//!   since the last; otherwise not, so that a stuck worker is caught by the UI's wait timeout.
//!
//! - **Work without trajectories inside a stage that runs them** (the model error's reading by groups after each pilot
//!   level and after it stood): the worker sends its stage again where a `CHECKPOINT` passed with no message
//!   (`Outbox::beat`, between groups), so the UI, which waits `CHECKPOINT` twice for a message, sees it alive.
//!
//! The worker sends through `Outbox` (a channel to the caller's thread), which drops a stage equal to the last one
//! sent; the caller's thread sends what arrives and keeps the `Clock`. In a batch (`solve_batch`) every point has its
//! own `Outbox` and its own `Clock`; the one channel carries each message with its point's place in the batch.

use crate::result::Solution;
use motion_core::units::CHECKPOINT;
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
    /// The node count at the last resend.
    pub nodes: u64,
}

impl Clock {
    /// A clock started now at the node count `nodes`.
    pub fn new(nodes: u64) -> Clock {
        Clock { last: Instant::now(), stage: None, nodes }
    }
    /// Whether a `CHECKPOINT` has passed since the last message (spec §6). Decides no computation.
    pub fn due(&self) -> bool {
        self.due_at(Instant::now())
    }
    /// `due` at the instant `now`.
    pub fn due_at(&self, now: Instant) -> bool {
        now.duration_since(self.last) >= CHECKPOINT
    }
    /// The time left before the next `CHECKPOINT` falls due (zero when due).
    pub fn left(&self) -> Duration {
        CHECKPOINT.saturating_sub(self.last.elapsed())
    }
    /// A message was sent now: the clock restarts and a stage becomes the current one.
    pub fn sent(&mut self, message: &Message) {
        self.last = Instant::now();
        if let Message::Stage(stage) = message {
            self.stage = Some(*stage);
        }
    }
    /// The stage to resend when due in a stage without trajectories: the current stage, only when the node count
    /// grew since the last resend (spec §6). The caller restarts the clock by `sent` when it sends it.
    pub fn resend(&mut self, nodes: u64) -> Option<Stage> {
        let stage = self.stage?;
        if stage.runs_trajectories() || nodes <= self.nodes {
            return None;
        }
        self.nodes = nodes;
        Some(stage)
    }
}

/// The worker's side of the messages: the point's place in its batch, the channel to the caller's thread, the last
/// stage sent and the worker's own clock for the checkpoints of the stages that run trajectories.
pub(crate) struct Outbox {
    point: usize,
    tx: Sender<(usize, Event)>,
    stage: Option<Stage>,
    /// The last checkpoint sent (or the stage's start); a cell so a beat needs no exclusive borrow (the pilot's
    /// pricing beats from inside its pricing closures).
    last: std::cell::Cell<Instant>,
}

impl Outbox {
    pub fn new(point: usize, tx: Sender<(usize, Event)>) -> Outbox {
        Outbox { point, tx, stage: None, last: std::cell::Cell::new(Instant::now()) }
    }
    fn send(&self, message: Message) {
        let _ = self.tx.send((self.point, Event::Message(message)));
    }
    /// Sends the stage when it differs from the last one sent (spec §6).
    pub fn stage(&mut self, stage: Stage) {
        if self.stage != Some(stage) {
            motion_core::trace::line("stage", || format!("{stage:?}"));
            self.stage = Some(stage);
            self.last.set(Instant::now());
            self.send(Message::Stage(stage));
        }
    }
    /// The current stage sent again where a `CHECKPOINT` passed with no message (module documentation). Decides no
    /// computation.
    pub fn beat(&self) {
        if let (true, Some(stage)) = (self.due(), self.stage) {
            self.last.set(Instant::now());
            self.send(Message::Stage(stage));
        }
    }
    /// Whether a checkpoint falls due (spec §6). Decides no computation.
    pub fn due(&self) -> bool {
        self.last.get().elapsed() >= CHECKPOINT
    }
    /// Sends a checkpoint.
    pub fn checkpoint(&mut self, solution: Solution, remaining_ms: Option<f64>) {
        self.last.set(Instant::now());
        self.send(Message::Checkpoint(solution, remaining_ms));
    }
}

#[cfg(test)]
mod tests;
