//! The one fold rule: Reiter–Sørensen second order with harmonics and dissipation (spec `12_structure_fold.md` §5;
//! owner of "折叠（H_eff、通道、梯度）" and of `Tweezer::still`, `20_ownership.md` §1). One rule in three uses: the
//! tweezer's counter-rotating terms and sidebands; the model's fold of Q and of P's fast sidebands; the split's
//! fold between blocks (`split.rs`).
//!
//! **The formula** (§5.1), on the state set K, its slow elements kept and the rest folded -- all of Q's components and
//! K's own fast elements (K's hyperfine sidebands n_φ and tweezer sidebands n_tw): the folded block's unperturbed
//! generator G₀ = G_BB − (i/2)Γ_BB, Γ = Σ_ch Σ_c L_ch⁽ᶜ⁾†L_ch⁽ᶜ⁾ on the zero bond component. K's column a is taken at
//! its energy E_a = Re G_aa and the component's frequency:
//! - M_c[B, a] = (E_a + f_c − G₀_BB)⁻¹·H⁽ᶜ⁾_Ba, B Q or the block of K the element of component c is fast in;
//! - H_eff = Σ_c [H⁽ᶜ⁾_KK]_slow + ½ Σ_{c′,c} [H⁽ᶜ′⁾_K·M_c + h.c.]_slow, the pair on the bond c + c′;
//! - L_(ch,n) = W(ω) ⊙ [Λ_ch⁽ᶜ⁾_KK + Σ_c′ Λ_ch⁽ᶜ′⁾_K·M_c]_n, each element into the channel of its fast index n; the
//!   products on the reduced emission Λ, W(ω) once on the final element at its photon frequency
//!   (`11_atom_scene.md` §2.2); G₀'s decay from the physical channels' L†L, the excited states' W(ω_eg) bit-equal to
//!   the request's C;
//! - the gradient along r_i, the same formula's derivative:
//!   ∂M_c[B, a] = (E_a + f_c − G₀_BB)⁻¹·(∂H⁽ᶜ⁾_Ba + (∂G₀_BB − ∂E_a)·M_c[B, a]).
//!
//! **Frequencies** (§5.2): a bond's frequency at κ is Σ_g c_g f_g, f_g = ω_g − w_g, w_g = ħ(k_g·κ + |k_g|²/2)/m, the
//! sign opposite on emission. The tweezer's Doppler shift δ enters the denominator by the geometric series
//! (z − δ)⁻¹ = Σ_j δ^j z^{−(j+1)}, one unit fold per power; a point's terms by the strict tail bound (§5.4,
//! `13_node.md` §3).
//!
//! **Two layers** (§5.3):
//! - the full reference (`Tweezer`): all 32 states kept, only the tweezer's sidebands (coordinate n_tw) folded; the
//!   denominators the request's H0 diagonal, fixed and not differentiated (its dependence on the local light shift is
//!   fourth order); the tweezer's components a_tw·X_tw and a_tw*·R_tw, so this layer is done once at unit amplitude --
//!   pair terms times |a_tw|², channels times a_tw. The tweezer's channels are the co-rotating term, the
//!   Kramers–Heisenberg second term and the outside scattering term summed, one per emission axis, all on n_tw = +1.
//!   It gives `Tweezer::still`, every ground state's light shift at unit intensity (`11_atom_scene.md` §4.2).
//! - the model (`Rs`): on the full reference, P folded once more in its rest part: all of Q's components and P's
//!   hyperfine sidebands.
//!
//! **Once and per point** (§5.4): once -- the fixed matrices by landing (K×K, Q×K, K×Q, Q×Q), their elements judged
//! zero (`structure::zero`), the structure (blocks, routes, sums, pairs, outputs); per point -- the fields'
//! coefficients and frequencies substituted, the folded block's resolvent from its spectrum, the rest contractions.

use crate::node::Node;
use crate::structure::{Retained, Structure};
use motion_atom::{Atom, Depths, Scene};
use motion_core::{Vec3, Work};
use std::sync::Arc;

/// The full reference's fold: all 32 states, the tweezer's sidebands folded at unit amplitude (spec §5.3).
#[derive(Clone, Debug)]
pub struct Tweezer {
    scene: Arc<Scene>,
    atom: Arc<Atom>,
    /// Every ground state's light shift at unit intensity (rad/µs).
    still: Depths,
}

/// The model's fold of P on the full reference (spec §5.3): the fixed matrices by landing, judged once.
#[derive(Clone, Debug)]
pub struct Rs {
    tweezer: Arc<Tweezer>,
    p: Retained,
}

impl Tweezer {
    /// The full reference's fold of the scene (spec §5.3). Owner: "折叠". Precondition: a validated scene and its
    /// atom. Guarantee: done once at unit amplitude; the channels on n_tw = +1, one per emission axis. Work: the unit
    /// folds of the co-rotating and counter bonds, the Kramers–Heisenberg term and the outside term (about 3 × 9 × 64
    /// `COMPLEX`), counted.
    pub fn of(scene: Arc<Scene>, atom: Arc<Atom>) -> Result<(Tweezer, Work), String> {
        todo!()
    }
    /// Every ground state's light shift at unit intensity (spec §5.3; owner "`Tweezer::still`"), read by
    /// `Scene::trap_potential` (`11_atom_scene.md` §4.2). Work: none counted.
    pub fn still(&self) -> Depths {
        todo!()
    }
}

impl Rs {
    /// The model's fold of P on the full reference with the structure's tiers (spec §5.3–§5.4). Owner: "折叠".
    /// Precondition: `structure` is P's. Guarantee: the fixed matrices by landing, every element judged once by
    /// `structure::zero`. Work: the fixed matrices' products, counted.
    pub fn of(tweezer: Arc<Tweezer>, structure: &Structure, p: &Retained) -> Result<(Rs, Work), String> {
        todo!()
    }
    /// The fold at one point (r, κ, t) (spec §5.1, §5.4; `13_node.md` §5): the exact point value of what the tables
    /// list. Owner: "折叠（H_eff、通道、梯度）". Precondition: r, κ finite. Guarantee: the node of the formula above,
    /// the Doppler series to the strict tail bound; its deviation zero. Work: the coefficients, the folded block's
    /// resolvent from its spectrum and the contractions, counted.
    pub fn point(&self, r: &Vec3, kappa: &Vec3, t: f64) -> Result<(Node, Work), String> {
        todo!()
    }
}
