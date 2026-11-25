//! The light field (spec `11_atom_scene.md` §3; owner of "光束振幅及其导数、每频率的场、光镊强度 s",
//! `20_ownership.md` §1).
//!
//! - A plane wave a = e^{ikζ}.
//! - A paraxial Gaussian beam focused at the origin: a = e^{ikζ}·exp(−ρ²/(w₀²q))/q, q = 1 + iζ/z_R, z_R = k·w₀²/2,
//!   ζ = n·r, ρ² = |r|² − ζ².
//! - The log gradient g = ∇ln a = ik·n − 2t/(w₀²q) + (i/z_R)(ρ²/(w₀²q²) − 1/q)·n, t = r − ζn, finite where a
//!   underflows; ∇a = a·g; ∇∇a = a·(g gᵀ + ∇g), ∇g = −2(1 − nnᵀ)/(w₀²q) + 2i(ntᵀ + tnᵀ)/(z_R w₀² q²)
//!   − (1/q² − 2ρ²/(w₀²q³))·nnᵀ/z_R².
//! - |a| ≤ 1 everywhere, brightest at the focus.
//! - One coherent field per frequency: E_ω(r) = Σ_{l∈ω} a_l(r)·E_l, the beams of one frequency added with the phases
//!   the request gives.
//! - The trap region: outside it every beam of the trap light is below `REGION_INTENSITY` of its focus value; for the
//!   trap centre's descent alone (§4.3).

use crate::request::{Beam, Request};
use motion_core::{Vec3, Work, C64};

/// A beam's amplitude relative to its focus value and its derivatives at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Amplitude {
    /// a(r), dimensionless, |a| ≤ 1.
    pub a: C64,
    /// ∇a (1/µm) on the lab axes.
    pub gradient: [C64; 3],
    /// ∇∇a (1/µm²), `[i][j]` = ∂_i∂_j a, symmetric.
    pub hessian: [[C64; 3]; 3],
}

/// One frequency's field and its gradient at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldValue {
    /// E_q (V/m), q = −1, 0, +1.
    pub e: [C64; 3],
    /// ∂_i E_q (V/m/µm), `[i][q]`, i the lab axis.
    pub gradient: [[C64; 3]; 3],
}

/// The coherent fields, one per distinct frequency of the beams.
#[derive(Clone, Debug)]
pub struct Field {
    /// The beams, as the request gives them.
    beams: Vec<Beam>,
    /// Per frequency (in the order of the request's outside forms) its integer coordinates and its beams.
    frequencies: Vec<(Vec<i32>, Vec<usize>)>,
}

/// The light as the node tables see it: the fields and the tweezer (skeleton-added type; the spec names
/// `Light::intensity_share`, `11_atom_scene.md` §3).
#[derive(Clone, Debug)]
pub struct Light {
    pub field: Field,
    /// The tweezer, an index into the beams.
    pub trap_beam: usize,
}

impl Beam {
    /// The beam's amplitude a(r), ∇a and ∇∇a at r (µm) (spec §3). Owner: "光束振幅及其导数". Precondition: r
    /// finite. Guarantee: |a| ≤ 1; the log gradient finite where a underflows. Work: a few `COMPLEX`, one
    /// `DIVISION` for 1/q and two `ELEMENTARY` (the phase and the Gaussian).
    pub fn amplitude(&self, r: &Vec3) -> (Amplitude, Work) {
        todo!()
    }
}

impl Field {
    /// The fields of a validated request. Work: none counted (set-up).
    pub fn of(request: &Request) -> Field {
        todo!()
    }
    /// E_ω(r) and ∇E_ω(r) of frequency `omega` (an index into the frequencies, the outside forms' order) (spec §3).
    /// Owner: "每频率的场". Guarantee: the beams of ω added coherently with the request's phases. Work: per beam
    /// `Beam::amplitude` plus 12 `COMPLEX`.
    pub fn at(&self, omega: usize, r: &Vec3) -> (FieldValue, Work) {
        todo!()
    }
    /// The beams, as the request gives them, in its order: every beam's geometry (direction, wave number, waist) and
    /// focus field E_l, for the folds that read each beam's a_l, ∇a_l and the tweezer's focus field.
    pub fn beams(&self) -> &[Beam] {
        todo!()
    }
    /// The number of distinct frequencies.
    pub fn frequencies(&self) -> usize {
        todo!()
    }
}

impl Light {
    /// The tweezer's intensity share s = |a_tw(r)|² ∈ [0, 1], the node tables' axis (spec §3). Owner: "光镊强度 s".
    /// Guarantee: s ∈ [0, 1], 1 at the focus. Work: `Beam::amplitude` + 3.
    pub fn intensity_share(&self, r: &Vec3) -> (f64, Work) {
        todo!()
    }
    /// Whether r lies in the trap region: some beam of the trap light at or above `REGION_INTENSITY` of its focus
    /// value (spec §3; the trap centre's descent alone). Work: per trap-light beam `Beam::amplitude`.
    pub(crate) fn in_region(&self, r: &Vec3) -> (bool, Work) {
        todo!()
    }
}
