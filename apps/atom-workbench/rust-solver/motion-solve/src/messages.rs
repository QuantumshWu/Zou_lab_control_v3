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
//! - **The round**: a stage sent again says how far its trajectories are (`Message::Round`): those run of those the
//!   stage has asked for since it last had none left to run (`Pace`, counted by `Runner`). It is told to the course of
//!   a running solve alone (adapter.rs `stage`), kept nowhere, and no decision reads it.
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

/// How far a stage's trajectories are: `done` run of the `asked` (module documentation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Round {
    pub done: u64,
    pub asked: u64,
}

/// A point's count of its round (module documentation): written by the point's pipeline and the threads that run its
/// trajectories, read by the messages' thread. Decides no computation.
#[derive(Debug, Default)]
pub struct Pace {
    done: AtomicU64,
    asked: AtomicU64,
}

impl Pace {
    /// `n` trajectories are asked for (by the point's pipeline, before they run): a new round where none was left
    /// to run, else more of this one.
    pub fn ask(&self, n: usize) {
        if self.done.load(Ordering::Relaxed) >= self.asked.load(Ordering::Relaxed) {
            self.clear();
        }
        self.asked.fetch_add(n as u64, Ordering::Relaxed);
    }
    /// One of them ran.
    pub fn ran(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
    }
    /// The round, where trajectories were asked for.
    pub fn round(&self) -> Option<Round> {
        let asked = self.asked.load(Ordering::Relaxed);
        (asked > 0).then(|| Round { done: self.done.load(Ordering::Relaxed).min(asked), asked })
    }
    fn clear(&self) {
        self.done.store(0, Ordering::Relaxed);
        self.asked.store(0, Ordering::Relaxed);
    }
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
    /// Sends the stage when it differs from the last one sent (spec §6).
    pub fn stage(&mut self, stage: Stage) {
        if self.stage != Some(stage) {
            motion_core::trace::line("stage", || format!("{stage:?}"));
            self.stage = Some(stage);
            self.pace.clear();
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
