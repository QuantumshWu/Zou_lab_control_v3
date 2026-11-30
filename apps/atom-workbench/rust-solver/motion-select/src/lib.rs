//! motion-select: the selection of P -- the reference's exact fold along the scout's paths, the candidates and their
//! nomination, the model error A and its conversion to every reading, the paths' count, the choice and the recheck
//! (spec `16_refold_paths.md` §4, §6–§7, §9–§12, `17_select.md`).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1). `paths` is a public module because the
//! spec calls its functions by the module's name (`paths::run`, `paths::memory`).


mod convert;
mod landing;
#[cfg(all(test, feature = "prof"))]
mod memory;
mod nominate;
pub mod paths;
mod recheck;
mod select;
pub mod study;
mod selk;
mod study_floq;
mod study_randpath;
#[cfg(test)]
mod testing;

pub use convert::ModelErrors;
pub use landing::Landing;
pub use nominate::{nominate, Candidate, Chain};
pub use paths::{Account, Accounts, Path, PathSet, Paths};
pub use recheck::{recheck, Recheck};
pub use select::{judge, paths_needed, select, Choice, Floors, Judgement, Price, Scouted, TopUp, WalkState, Walks};
