//! The evidence that the solver is working (spec `18_solve.md` §6, the messages' liveness): a count the working
//! threads raise as they go and the thread that sends the messages reads. It enters no decision and no result: it
//! says only that work was done since it was last read.
//!
//! Why it is its own count: the messages a solve sends are set by its physics (a stage where it changes, a result
//! where a group of trajectories has ended), and a stretch of work can be long -- one block of a long evolution's
//! trajectories ran 111 s without a message, against the app's 120 s wait. A worker that works must never look dead,
//! whatever it is working on; one that is stuck raises nothing and is caught by that wait.

use std::sync::atomic::{AtomicU64, Ordering};

static WORKED: AtomicU64 = AtomicU64::new(0);

/// The steps of a trajectory between two marks of its work (`Trajectory::run`): a few milliseconds of one thread.
pub const STRETCH: u64 = 4096;

/// A stretch of work was done.
pub fn worked() {
    WORKED.fetch_add(1, Ordering::Relaxed);
}

/// The stretches done so far in this process.
pub fn seen() -> u64 {
    WORKED.load(Ordering::Relaxed)
}
