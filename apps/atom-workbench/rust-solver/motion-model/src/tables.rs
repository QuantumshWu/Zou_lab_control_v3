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
use motion_core::{Mat, Vec3, Work, C64};

// ---------------------------------------------------------------------------------------------------------------------
// The fold's side of the tables: `Tabled` (crate-internal interface; the fold `Rs` implements it in fold.rs, the
// tables read nothing else of the fold). The point fold and the table node run the same contraction
// (`Tabled::contract`): the point fold on the fixed matrices at its own s (`Tabled::fixed_at`), the table node on
// their interpolants (`13_node.md` §5: the exact point value of what the tables list).
// ---------------------------------------------------------------------------------------------------------------------

/// What one element class of a node is (spec §3, "同一类"): a deviation's parts of one class are divided by the
/// class's largest element modulus at the node. Generator: the generator's cells, taken with the table terms and the
/// direct terms written, before θ and the decay products are added; Jump: the channel elements; Lift: the lift; each
/// with its gradient as a class of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum ElementClass {
    Generator,
    GeneratorGradient,
    Jump,
    JumpGradient,
    Lift,
    LiftGradient,
}

impl ElementClass {
    /// Whether the class is on the rate side (its deviation goes to x_pop) rather than the friction side (x_T): the
    /// values are rates, the gradients friction (spec §2.3: rates take the J-term tail, friction the (J − 1)-term
    /// tail; §4).
    pub(crate) fn is_rate(self) -> bool {
        matches!(self, ElementClass::Generator | ElementClass::Jump | ElementClass::Lift)
    }
}

/// One segment (spec §2.2, "按系数连成段"): the elements of one "leg family × amplitude family" through one folded
/// block, one contiguous contraction. Its fixed matrices [ℓ_{c′}†·R(z₀, s)^{J+1}·d_c] for J = 0, 1, … are what the
/// tables list; the coefficients do not vary along its columns, the columns' energy offsets bounded by
/// `column_offset`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Segment {
    /// The folded block it runs through (an index into `Tabled::blocks`).
    pub block: usize,
    /// z₀ (rad/µs): the column energy E_a + f_c at rest; the resolvent R(z₀, s) = (z₀ − G₀(s))⁻¹.
    pub z0: f64,
    /// |ΔE| (rad/µs): the bound of the columns' energy offsets from z₀ (booked as a constant, spec §2.2), entering
    /// x = r_p·(‖ΔG‖ + |ΔE|) (spec §3).
    pub column_offset: f64,
    /// The fixed matrix's shape: rows (the left legs' outputs) × cols (the right legs' columns); its elements flat,
    /// row-major, `rows·cols` per J.
    pub rows: usize,
    pub cols: usize,
    /// Whether J = 0 stores the Hermitian half Q = (P + P†)/2 (a same-carrier generator pair, spec §2.2).
    pub hermitian_half: bool,
    /// The element class its outputs fall in.
    pub class: ElementClass,
    /// ‖W_i‖ per row i: the left legs' row norms, a factor of s₂′'s numerator (spec §3).
    pub leg_row_norms: Vec<f64>,
}

/// One folded block's generator, affine in the tweezer's intensity s by construction (spec §2.2, 【R6 A】):
/// G₀(s) = B + s·S, both d × d row-major (rad/µs), d the block's dimension.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Affine {
    pub b: Mat,
    pub s: Mat,
}

/// The fixed matrices at one s (spec §2.2): per segment and J its flat elements (`Segment::rows` × `cols`,
/// row-major).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Fixed {
    /// The terms held: J = 0..terms.
    pub terms: usize,
    /// `matrices[segment][J]`.
    pub matrices: Vec<Vec<Vec<C64>>>,
}

/// Where a contraction reads its fixed matrices: the exact ones at the point's s (`Fixed`) or the tables'
/// interpolants evaluated at it.
pub(crate) trait FixedSource {
    /// The terms it holds (J = 0..terms).
    fn terms(&self) -> usize;
    /// Segment `segment`'s fixed matrix of order J (flat, row-major), at the node's s. Work: none counted (the source
    /// was counted when it was made or evaluated).
    fn matrix(&self, segment: usize, j: usize) -> &[C64];
}

impl FixedSource for Fixed {
    fn terms(&self) -> usize {
        self.terms
    }
    fn matrix(&self, segment: usize, j: usize) -> &[C64] {
        &self.matrices[segment][j]
    }
}

/// A node's terms (spec §2.3): `rate` for the rate side, `friction` for the friction side, each the number of terms
/// J = 0..n − 1 summed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Terms {
    pub rate: usize,
    pub friction: usize,
}

/// One element class's scales at a node (spec §3): s₂′ = `numerator` / `largest`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ClassScale {
    pub class: ElementClass,
    /// max_ij(‖W_i‖·Σ_m‖X_m,j‖) over the class's node positions -- the legs' row norms times the amplitudes' column
    /// norms at the node --, the bounds of the segments landing on one position summed (the triangle inequality).
    pub numerator: f64,
    /// The class's largest element modulus at the node (the generator's before θ and the decay products).
    pub largest: f64,
}

/// The bounds on one piece [s_lo, s_hi] of the small position-dependent factors the s axis leaves out (ΔG, spec
/// §2.2, §3), over the reach, once per run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Residual {
    /// ‖ΔG‖₂'s bound (rad/µs), the largest over the piece, the reach and the blocks.
    pub delta_g: f64,
    /// ‖∇ΔG‖₂'s bound (rad/µs/µm), the gradient side.
    pub gradient: f64,
}

/// One column j of a folded block as the reach bound `Reach::of` needs it (spec §3). On the reach the column's
/// A = z − G₀ is affine in s; on a box [s_lo, s_hi] with centre s_c and half width h, A = A_c + Δ,
/// A_c = z(s_c) − G₀(s_c), and elementwise
///   |Δ| ≤ E = h·|e_a·1 − G_s| + δ_c(s_hi)·1 + Σ_{k≥1} c̄_k(|g_ak|·1 + |G_k|)   (1 the identity).
/// The spec's symbols, all of this column:
/// - G_s = `Affine::s`, the intensity's part of the block's generator (the spec's G_σ; σ = s alone, the one table
///   axis by construction);
/// - e_a = `energy_slope`, the intensity's part of E_a, the kept state a's energy (the spec's e_aσ);
/// - δ_c(s) = `doppler`·κ_esc·√s, the column's frequency change by Doppler at the box's largest momentum
///   κ_max(s) = κ_esc·√s, `doppler` = (ħ/m)·|K_c|, K_c = Σ_g c_g k_g the column's bond wave vector;
/// - c̄_k: the largest modulus over the reach of the fold's coefficient k ≥ 1 (a beam's amplitude, a product of two, a
///   Doppler power; coefficient 0 is one); G_k the block generator's entries carrying it, g_ak E_a's: given summed as
///   `wobble` = Σ_k c̄_k|G_k| (d × d, elementwise) and `drift` = Σ_k c̄_k|g_ak|.
/// With R_c = A_c⁻¹ and N = E·|R_c| of row sums below 1, |R| ≤ |R_c|·Σ_k N^k elementwise and the column's amplitude
/// bound is |R_c|·Σ_k N^k·|X|.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ReachColumn {
    pub block: usize,
    /// Where the column's d bounds lie in `IntensityBox::amplitude_bounds`: row k at `offset + k`.
    pub offset: usize,
    /// z at s = 0 and rest: E_a(0) + f_c (rad/µs).
    pub z: f64,
    pub energy_slope: f64,
    pub doppler: f64,
    pub drift: f64,
    /// Σ_k c̄_k|G_k| (d × d row-major, rad/µs).
    pub wobble: Vec<f64>,
    /// |X| at the largest coefficients (every factor's modulus at most one): the column's coupling moduli, d entries.
    pub coupling: Vec<f64>,
}

/// The fold's side of the tables (crate-internal; `Rs` implements it, `13_node.md` §2–§3, §5). Everything the tables
/// read of the fold goes through it.
pub(crate) trait Tabled {
    /// The fold's per-node coefficients: the fields' coefficients, the Doppler moments E_f^{(J)} =
    /// Σ_m (−δ_m)^J·a_m·ε_m and the frequencies at (r, κ, t) (spec §2.1).
    type Point;

    /// Every folded block's affine generator G₀(s) = B + s·S (spec §2.2).
    fn blocks(&self) -> &[Affine];
    /// The segments, in the contraction's order (spec §2.2).
    fn segments(&self) -> &[Segment];
    /// The fixed matrices of every segment at s for J = 0..terms, exact: the resolvent from the block's spectrum at
    /// G₀(s) (spec §5; `12_structure_fold.md` §5.4). Precondition: s ∈ [0, 1]. Guarantee: what the tables
    /// interpolate; a `hermitian_half` segment's J = 0 matrix is Q. Work: counted.
    fn fixed_at(&self, s: f64, terms: usize) -> Result<(Fixed, Work), String>;
    /// The node's coefficients at (r, κ, t) (spec §2.1). Work: the fields at the point and the moments, counted.
    fn point(&self, r: &Vec3, kappa: &Vec3, t: f64) -> Result<(Self::Point, Work), String>;
    /// The tweezer's intensity share s ∈ [0, 1] at the point (`Light::intensity_share`).
    fn intensity(&self, point: &Self::Point) -> f64;
    /// max_m|δ_m| (rad/µs) at the point: the largest frequency offset of the Doppler series (spec §3's ρ).
    fn largest_offset(&self, point: &Self::Point) -> f64;
    /// Each element class's scales at the point (spec §3): the numerators from the segments' `leg_row_norms` and the
    /// point's amplitude column norms, the largest moduli from the J = 0 contraction on `fixed`. Work: counted.
    fn scales(&self, point: &Self::Point, fixed: &dyn FixedSource) -> (Vec<ClassScale>, Work);
    /// The node at the point from `fixed` at `terms` (spec §1, §2.1): the generator per slot, the gradients, the
    /// channels by class with their beat components, the decay by `Node::set_decay` (the one Γ), the lift; the fast
    /// noise on explicit models. Its deviation zero (the tables set a table node's). Precondition: both terms ≤
    /// `fixed.terms()`. Work: the contractions, counted in the node's `work`.
    fn contract(&self, point: &Self::Point, fixed: &dyn FixedSource, terms: Terms) -> Result<Node, String>;
    /// The ΔG bounds on the piece [s_lo, s_hi] over the reach (spec §3), once per run and piece. Work: counted.
    fn residual(&self, s_lo: f64, s_hi: f64) -> (Residual, Work);
    /// Every folded block column's reach data (`ReachColumn`) and the length of the fold's amplitude order
    /// (`IntensityBox::amplitude_bounds`'s length) (spec §3).
    fn reach_columns(&self) -> (Vec<ReachColumn>, usize);
}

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
