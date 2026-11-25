//! motion-solve: the scout, the pilot and the step, the product run, the messages and checkpoints, and the result
//! (spec `18_solve.md`); the pipeline from request to result (`02_pipeline.md`). The adapter
//! `src/motion_adapter.rs` maps `solve`'s messages and result to the protocol (`docs/PLUGIN_PROTOCOL.md`,
//! `..\contract.md` §2).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1).

// Skeleton: the bodies are `todo!()`; remove this line when the crate is implemented.
#![allow(dead_code, unused_variables)]

mod checkpoint;
mod messages;
mod pilot;
mod product;
mod result;
mod scout;

pub use messages::{Message, Stage};
pub use motion_select::Scouted;
pub use pilot::Settled;
pub use result::{RunRecord, Solution};
pub use scout::Ladder;

use motion_atom::Request;

/// The solve of a request (spec §1): the pipeline of `02_pipeline.md` -- validation, scene and atom, structure and
/// chain, scout, selection, the chosen model, pilot, recheck, product, result. The pipeline runs on a worker thread
/// and its messages reach the caller's thread through a channel, which sends them (§6); a panic of the pipeline is
/// raised again on the caller's thread. Refusals before any trajectory runs carry their reason (§5). Owner: the
/// pipeline's order. Guarantee: bit-for-bit the same result for the same request and seed, whatever the threads;
/// partial results are never withheld. Work: the stages' counted work.
pub fn solve(request: &Request, send: &mut dyn FnMut(Message)) -> Result<Solution, String> {
    todo!()
}
