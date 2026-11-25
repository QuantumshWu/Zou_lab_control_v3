//! The reach bound `Plan::reach` (spec `13_node.md` §3; owner of "可达范围界", `20_ownership.md` §1): the one
//! bound on the whole reach in the solver -- the drop tier (`12_structure_fold.md` §3), the split's certificate (§6.1)
//! and the span's residual use it, nothing else.
//!
//! - The reach: intensity s ∈ [0, 1], momentum κ ≤ κ_max(s) = κ_esc·√s, κ_esc the escape energy's momentum.
//! - Boxes in intensity; at each box centre a Neumann series, the change within the box
//!   |Δ| ≤ Σ_σ h_σ|e_aσ − G_σ| + δ_c(s_hi) + Σ_k c̄_k(|g_ak| + |G_k|).
//! - It gives every folded block amplitude's elementwise upper bound.

use crate::fold::Rs;
use motion_core::Work;

/// One intensity box of the reach (spec §3).
#[derive(Clone, Debug, PartialEq)]
pub struct IntensityBox {
    /// [s_lo, s_hi] ⊂ [0, 1].
    pub s_lo: f64,
    pub s_hi: f64,
    /// κ_max(s_hi) = κ_esc·√s_hi (1/µm).
    pub kappa_max: f64,
    /// The folded block amplitudes' elementwise upper bounds on the box, flat in the fold's amplitude order.
    pub amplitude_bounds: Vec<f64>,
}

/// The reach bound (spec §3).
#[derive(Clone, Debug, PartialEq)]
pub struct Reach {
    /// κ_esc (1/µm).
    pub kappa_escape: f64,
    pub boxes: Vec<IntensityBox>,
}

impl Reach {
    /// The reach bound of the model's fold (spec §3). Owner: "可达范围界". Precondition: κ_esc from the scene's
    /// escape energy. Guarantee: every amplitude bound holds on the whole box at every κ ≤ κ_max(s). Work: per box
    /// the centre's Neumann series and the change bound, counted.
    pub fn of(rs: &Rs, kappa_escape: f64) -> Result<(Reach, Work), String> {
        todo!()
    }
}
