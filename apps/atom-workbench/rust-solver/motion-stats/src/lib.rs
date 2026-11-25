//! motion-stats: the initial ensemble, the outputs' estimators and errors, the readings and their verdicts, the
//! analysis times and the error ledger (spec `15_stats.md`). Depends on motion-core alone; motion-step reads its
//! state types (`ensemble`), the crates above its estimates and verdicts.
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1).

// Skeleton: the bodies are `todo!()`; remove this line when the crate is implemented.
#![allow(dead_code, unused_variables)]

mod analysis;
mod decide;
mod ensemble;
mod estimate;
mod ledger;

pub use analysis::{analysis_times, AnalysisReading};
pub use decide::{order_check, richardson, Order, Read, Verdict};
pub use ensemble::{draw_group, AxisSums, Component, Cumulants, Envelope, EnvelopeBeam, Start, Well};
pub use estimate::{
    chi_square_quantile, estimate, jackknife, shape_degree, sidak, student_t_quantile, u_statistic, unseen, AxisWindow, Context,
    Distributions, Estimate, Observation, Outputs, Spread, Status,
};
pub use ledger::{Account, Item, Ledger, Look, Quantity, Total, Totals};
