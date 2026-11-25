//! The node tables: the fields first, then the product tables (spec `13_node.md` §2–§3). Owner (`20_ownership.md`
//! §1–§2) of "对积表、片、项数 J、份额" (`Plan`), "r_p、尾界、ΔG、插值界、可达范围界" (`Plan::reach`,
//! `tables/reach.rs`), and of the judgement "表的片作不作废" (`tables/lay.rs`).
//!
//! **The formula** (§2.1): beam m's coupling X_m = Σ_c E_m^c·d_c, its frequency offset δ_m with Doppler and recoil;
//! the folded block's resolvent R(z) = (z − G₀(s))⁻¹, varying with the tweezer intensity s alone; the series
//! R(z₀ + δ) = Σ_J (−δ)^J·R^{J+1}; the amplitude M_f = Σ_{c,J} E_f^{(J)c}·R^{J+1}·d_c with the total field's Doppler
//! moments E_f^{(J)} = Σ_m (−δ_m)^J·a_m·ε_m; the generator Σ (E_{f′}^{c′})*·E_f^{(J)c}·[d_{c′}†R^{J+1}d_c](s), the
//! channels alike. The coefficients do not grow with the beams: 9 per carrier pair, 3 per channel, times the terms.
//!
//! **The tables** (§2.2): the fixed matrices [d_{c′}†R^{J+1}d_c](s) on s ∈ [0, 1] in pieces, Chebyshev-interpolated
//! per piece (`motion_core::Chebyshev`); the pieces laid to the budget share by their interpolation bounds, a piece
//! not held halved; a piece whose Neumann ratio no longer falls (a true singularity) stops and is void, its nodes the
//! point fold ("表拒", counted in the run record). Only the Hermitian half is stored: J = 0 same-carrier pairs as
//! Q_{q′q} = (P_{q′q} + P_{qq′}†)/2, 6 tables; J ≥ 1 and different carriers 9. Segments by coefficient: one family
//! shares one physical basis over every block, the elements of one "leg family × amplitude family" in one contiguous
//! contraction; column energy offsets booked by a constant bound. The single axis s holds by construction 【R6 A】:
//! the contract's unique, paraxial, constant-polarization trap beam, the other light on D1/D2 alone, no reflected
//! tweezer make T = E·E† = s·T̂ and G₀ affine in s (`Request::validate`); the remaining small position-dependent
//! factors are in ΔG, strictly bounded per piece, a piece not held void.
//!
//! **Terms and shares** (§2.3): bought once; the samples the run's own momenta (the rms momentum per axis of the
//! nodes trajectories walked before the purchase, all three components at once, the four independent sign
//! combinations: four points); the W rule fixes one pair (J_r*, J_f*) of 16 candidates, each's work the four points'
//! mean work at the node rule's J, its deviation the tails (both sides), the laying share and ΔG's bound; the least
//! W. The two shares by the node's own formula on the bought table at the four points, at J_r*, J_f* terms, the
//! largest. Each node takes the least J with its tail bound ≤ the table's tail share (rates J terms, friction J − 1);
//! a node beyond its share or needing more terms than the table holds is booked as it is and counted.
//!
//! **Strict bounds** (§3), the one set: the resolvent's r_p = max_i ‖R_i‖₂/(1 − h·‖R_i‖₂·drift) per piece; the tail
//! ‖R‖₂·s₂′·ρ^J/(1 − ρ), ρ = max|δ|·‖R(z₀, s)‖₂; ΔG and ΔE per piece once per run, ε_p = x/(1 − x),
//! x = r_p·(‖ΔG‖ + |ΔE|), the gradient side r_p·‖∇ΔG‖; the interpolation bound per table and piece (Bernstein); the
//! reach (`Reach`, `tables/reach.rs`).

mod lay;
mod reach;

pub use reach::{IntensityBox, Reach};

use crate::fold::Rs;
use crate::node::Node;
use motion_core::{Vec3, Work};

/// The tables' run record (spec §2.2–§2.3; readers: the result's notes, `20_ownership.md` §3).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TableRecord {
    /// The tail share and the laying share.
    pub shares: (f64, f64),
    /// The chosen (J_r*, J_f*).
    pub terms: (usize, usize),
    /// The nodes the tables refused ("表拒").
    pub refused: u64,
}

/// A bought table plan (spec §2).
#[derive(Clone, Debug)]
pub struct Plan {
    reach: Reach,
    record: TableRecord,
}

impl Plan {
    /// Buys the tables for the model's fold at the run's own momenta (spec §2.2–§2.3). Owner: "对积表、片、项数 J、
    /// 份额". Precondition: `samples` the four sign combinations of the walked nodes' rms momentum. Guarantee: every
    /// piece held within its share or void; (J_r*, J_f*) the least W of the 16 pairs. Work: the pieces' fixed
    /// matrices and interpolations, counted.
    pub fn buy(rs: &Rs, reach: Reach, samples: &[Vec3; 4]) -> Result<(Plan, Work), String> {
        todo!()
    }
    /// The node at (r, κ, t) read from the tables (spec §2): none where its piece is void (the caller then takes
    /// the point fold and counts a refusal). Guarantee: its deviation the strict bound of §4. Work: the coefficients
    /// and the contractions at the node's J, counted.
    pub fn node(&self, rs: &Rs, r: &Vec3, kappa: &Vec3, t: f64) -> Option<(Node, Work)> {
        todo!()
    }
    /// The reach bound, the one in the solver (spec §3; owner "可达范围界").
    pub fn reach(&self) -> &Reach {
        todo!()
    }
    /// The run record.
    pub fn record(&self) -> &TableRecord {
        todo!()
    }
}
