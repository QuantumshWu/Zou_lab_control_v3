//! The domain (spec `14_step.md` §8; owner of "未分辨" and of the judgement "轨迹未分辨", `20_ownership.md`
//! §1–§2).
//!
//! - One cheap question a step: does this state scatter beyond any state of the atom -- its hazard above the decay of
//!   the fastest excited state fully excited?
//! - A split model asks one more: is the node's κ beyond the split certificate's κ_split(s)
//!   (`12_structure_fold.md` §6.1)?
//! - Either: the trajectory stops there, "unresolved", its state kept as it stopped; its effect on the shown
//!   quantities booked whole (`15_stats.md` §2).

use motion_model::Model;
use motion_core::Vec3;

/// Whether the state is resolved (spec §8; judgement "轨迹未分辨"). Inputs: the hazard λ (1/µs), the intensity
/// share s and κ at the node. Guarantee: false exactly when the hazard exceeds the fastest excited state's full decay,
/// or (split) κ exceeds κ_split(s). Work: 5.
pub(crate) fn resolved(model: &Model, hazard: f64, intensity: f64, kappa: &Vec3) -> bool {
    todo!()
}
