//! The drop tier: its strict bound and the W rule (spec `12_structure_fold.md` §3; owner of "删档的界 D 与选择"
//! and of the judgement "删哪些拍", `20_ownership.md` §1–§2).
//!
//! - **The bound**: with M and M′ the model before and after the drop, the trace distance D(T) ≤ ½(e^{2YT} − 1),
//!   Y = Σ_dropped beats sup‖G_k‖ over the whole reach: the H_eff part by the elements' bounds on the reach
//!   (`Plan::reach`, `13_node.md` §3), ‖G‖ ≤ √(‖S‖₁‖S‖∞) with S ≥ |G| elementwise; the decay part by summing
//!   ½‖ℓ_l‖‖ℓ_r‖ over the decay products ℓ_l†ℓ_r falling in the cell, each spherical channel component's norm by its
//!   own element bounds.
//! - **On the readings**: the shown rows and the loss move by at most D; T: the held atom moves at most the share
//!   D/(n − D) within the bound set (`15_stats.md` §2.3 `Estimate::moved`).
//! - **The choice**: the candidates sorted by Y ascending, a prefix dropped, or none; the one of least
//!   W = w·max_l (E_l² − A_l²)^{−(1 + 1/2p)}, E the user's target, A the selection's measured error plus this drop's
//!   bound (added linearly, both biases), w the work per step the beats change.
//! - The prefix chosen, its Y and D go into the run record (readers: the error ledger, the result's notes).

use crate::tables::Reach;
use motion_core::Work;

/// The drop tier's choice and its bound (spec §3).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct DropBound {
    /// The beats dropped (indices into the structure's candidate beats, sorted by Y ascending), a prefix; empty for none.
    pub prefix: Vec<usize>,
    /// Y = Σ_dropped sup‖G_k‖ over the reach (rad/µs).
    pub y: f64,
}

impl DropBound {
    /// D(T) ≤ ½(e^{2YT} − 1), the trace distance after a run of T µs. Work: `ELEMENTARY` + 3.
    pub fn distance(&self, t: f64) -> f64 {
        todo!()
    }

    /// sup‖G_k‖ over the reach of each candidate beat, in the candidates' order (spec §3). Owner: "删档的界 D".
    /// Precondition: `reach` the model's `Plan::reach`. Guarantee: an upper bound on the whole reach. Work: per beat
    /// its cells' element bounds and one √(‖S‖₁‖S‖∞).
    pub fn sup_norms(reach: &Reach, beats: &[usize]) -> (Vec<f64>, Work) {
        todo!()
    }

    /// The prefix of least W (spec §3; judgement "删哪些拍"). Inputs: per candidate (sorted by Y) its sup‖G_k‖ and the
    /// work per step it changes; per reading l its target E_l and the selection's A_l (the latter without the drop);
    /// the run's length T; the order p. Guarantee: Y and D of the chosen prefix; none dropped where no prefix lowers W.
    /// Work: 4 per candidate and reading.
    pub fn choose(sup_norms: &[f64], work: &[f64], targets: &[f64], model_errors: &[f64], t: f64, order: i32) -> DropBound {
        todo!()
    }
}
