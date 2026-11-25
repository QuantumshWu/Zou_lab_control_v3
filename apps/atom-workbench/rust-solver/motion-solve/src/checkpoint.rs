//! The intermediate results (spec `18_solve.md` §6; owner of "消息、阶段" with `messages.rs`,
//! `20_ownership.md` §1).
//!
//! - In the stages that run trajectories (the scout, the pilot, the product's batches), every `CHECKPOINT` one
//!   complete result of the groups completed so far, the groups numbered as a prefix.
//! - Only a result on at least two groups, with no fewer trajectories than the last one sent, is sent; otherwise the
//!   last one is sent again.
//! - The product sends one between every two batches.

use crate::result::Solution;

/// The last intermediate result sent (skeleton-added).
#[derive(Clone, Debug, Default)]
pub(crate) struct Progress {
    pub last: Option<Solution>,
}

impl Progress {
    /// The result to send now from the groups completed (spec §6): the new one when it rests on at least two groups
    /// and no fewer trajectories than the last, else the last again (none before a first one). Work: none counted
    /// (the result's assembly is `result.rs`').
    pub fn next(&mut self, candidate: Solution, groups: usize) -> Option<Solution> {
        let fresh = groups >= 2 && self.last.as_ref().map_or(true, |l| candidate.trajectories >= l.trajectories);
        if fresh {
            self.last = Some(candidate);
        }
        self.last.clone()
    }
}

#[cfg(test)]
mod tests;
