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

/// A short name for what all of `bytes` tells apart: FNV-1a, 64 bits.
fn digest(bytes: impl IntoIterator<Item = u8>) -> String {
    format!("{:016x}", bytes.into_iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)))
}
