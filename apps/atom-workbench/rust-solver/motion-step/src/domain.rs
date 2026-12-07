//! The domain (spec `14_step.md` §8; owner of "未分辨" and of the judgement "轨迹未分辨", `20_ownership.md`
//! §1–§2).
//!
//! - One cheap question a step: does this state scatter beyond any state of the atom -- its hazard above the decay of
//!   the fastest excited state fully excited (`fastest_decay`)?
//! - A split model asks one more: is the node's κ beyond the split certificate's κ_split(s) of the intensity box that
//!   holds s (`12_structure_fold.md` §6.1)?
//! - Either: the trajectory stops there, "unresolved", its state kept as it stopped; its effect on the shown
//!   quantities booked whole (`15_stats.md` §2).

use motion_core::larger;
use motion_core::{Mat, Vec3};
use motion_model::CertifiedBox;

/// The decay of the atom's fastest excited state fully excited (1/µs): max over the excited states e of
/// Σ_a Σ_g |C_a[g, e]|², C_a the request's emission on the lab axes (ground ← excited). Work: 3 × 32 × 32 × 3.
pub(crate) fn fastest_decay(emission: &[Mat; 3], ground: usize) -> f64 {
    let n = emission[0].cols;
    (ground..n)
        .map(|e| emission.iter().map(|c| (0..c.rows).map(|g| c[(g, e)].norm_sqr()).sum::<f64>()).sum::<f64>())
        .fold(0.0, larger)
}

/// Whether the state is resolved (spec §8; judgement "轨迹未分辨"). Inputs: the fastest decay `limit` (1/µs), the
/// split's certificate (per box of the plan's reach its κ_split, `Split::certificate`) when the model splits, the
/// hazard λ (1/µs), the intensity share s and κ at the node. Guarantee: false exactly when λ > limit, or (split)
/// |κ| > κ_split of s's box (s beyond every box: the last). Work: 5 + the boxes' comparisons.
pub(crate) fn resolved(limit: f64, split: Option<&[CertifiedBox]>, hazard: f64, intensity: f64, kappa: &Vec3) -> bool {
    if hazard > limit {
        return false;
    }
    if let Some(boxes) = split {
        let size = (kappa[0] * kappa[0] + kappa[1] * kappa[1] + kappa[2] * kappa[2]).sqrt();
        let boxed = boxes.iter().position(|b| intensity >= b.s_lo && intensity <= b.s_hi).unwrap_or(boxes.len().saturating_sub(1));
        if let Some(b) = boxes.get(boxed) {
            return size <= b.kappa_split;
        }
    }
    true
}

#[cfg(test)]
mod tests;
