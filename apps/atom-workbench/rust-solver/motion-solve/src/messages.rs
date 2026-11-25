//! The messages (spec `18_solve.md` §6; owner of "消息、阶段", `20_ownership.md` §1).
//!
//! - **The clock** times the messages alone and enters no decision.
//! - **Stages**: one `Stage` at each step's start and at each change of rung, only when it changed: a new choice
//!   Model → Scout → Select → (P not G) Model → Pilot → Product; a cached choice Select → Model → Scout → Pilot →
//!   Product. Select and Model carry no rung. The recheck sends Select too. How the UI takes this order:
//!   `21_open.md` item 1.
//! - **Stages without trajectories** (model building, selection): when a `CHECKPOINT` falls due with no message, the
//!   caller's thread sends the current stage again, provided the node count has grown since the last; otherwise not,
//!   so that a stuck worker is caught by the UI's wait timeout.

use crate::result::Solution;
use std::time::Instant;

/// A pipeline stage (spec §6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Model,
    /// The scout on a rung (an index into the ladder).
    Scout { rung: usize },
    Select,
    Pilot { rung: usize },
    Product { rung: usize },
}

/// A message to the caller (spec §1).
#[derive(Clone, Debug)]
pub enum Message {
    /// A complete intermediate result and the estimated remaining time (ms), where the pace gives one.
    Checkpoint(Solution, Option<f64>),
    Stage(Stage),
}

/// The caller thread's clock for the messages (skeleton-added).
#[derive(Clone, Debug)]
pub(crate) struct Clock {
    pub last: Instant,
    pub stage: Option<Stage>,
    /// The node count at the last resend.
    pub nodes: u64,
}

impl Clock {
    /// Whether a `CHECKPOINT` has passed since the last message (spec §6). Decides no computation.
    pub fn due(&self) -> bool {
        todo!()
    }
    /// The stage to resend when due in a stage without trajectories: the current stage, only when the node count
    /// grew since the last resend (spec §6).
    pub fn resend(&mut self, nodes: u64) -> Option<Stage> {
        todo!()
    }
}

