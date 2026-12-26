//! The command bus: one catalogue of schema-described commands that the
//! instrument's windows and AI clients submit alike, and the way an AI client's
//! come: from the client to `zlc-mcp` (mcp.rs), and from there through the door
//! of the program it is for (door.rs).
pub mod catalog;
mod compose;
pub mod door;
mod guide;
pub mod mcp;

pub use zlc_core::control::Origin;
