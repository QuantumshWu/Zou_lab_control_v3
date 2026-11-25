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
use crate::node::{Deviation, Node};
use motion_core::units::{ORDER, POPULATION_TARGET, TEMPERATURE_TARGET};
use motion_core::{Chebyshev, Lu, Mat, Vec3, Work, C64, MOVED};
use std::sync::atomic::{AtomicU64, Ordering};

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
    /// Per column (c₀, c₁) (rad/µs): its z₀(s) = c₀ + c₁·s = E_a(s) + f₀ exactly, the resolvent
    /// R(z₀(s), s) = (z₀(s) − G₀(s))⁻¹ (the prototype's z₀ = E_a(s) + f₀).
    pub columns: Vec<(f64, f64)>,
    /// |ΔE| (rad/µs): the bound of the columns' energies at a point less the table's (the other forms' change),
    /// entering x = r_p·(‖ΔG‖ + |ΔE|) (spec §3).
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
    /// `slopes[segment][J]`: d/ds of `matrices[segment][J]` (the columns' z₀(s) moving in), same layout; empty for a lift
    /// segment.
    pub slopes: Vec<Vec<Vec<C64>>>,
}

impl Segment {
    /// Column `col`'s z₀ at s.
    pub(crate) fn z(&self, col: usize, s: f64) -> f64 {
        self.columns[col].0 + self.columns[col].1 * s
    }
}

/// Where a contraction reads its fixed matrices: the exact ones at the point's s (`Fixed`) or the tables'
/// interpolants evaluated at it.
pub(crate) trait FixedSource {
    /// The terms it holds (J = 0..terms).
    fn terms(&self) -> usize;
    /// Segment `segment`'s fixed matrix of order J (flat, row-major), at the node's s. Work: none counted (the source
    /// was counted when it was made or evaluated).
    fn matrix(&self, segment: usize, j: usize) -> &[C64];
    /// Its slope in s, d/ds of `matrix(segment, j)` at the node's s (the tables': their interpolants' own slope).
    fn slope(&self, segment: usize, j: usize) -> &[C64];
}

impl FixedSource for Fixed {
    fn terms(&self) -> usize {
        self.terms
    }
    fn matrix(&self, segment: usize, j: usize) -> &[C64] {
        &self.matrices[segment][j]
    }
    fn slope(&self, segment: usize, j: usize) -> &[C64] {
        &self.slopes[segment][j]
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

/// One value class's interpolation bound at a node (spec §3; the prototype's `Interpolated`, impl-n
/// `fold_tabled.rs`): given each segment's and term's entry bounds E (value) and E′ (slope in s), absolute, the largest
/// over the class's node positions of the sums over the segments landing there -- `values` Σ|φ||ψ|E on the elements;
/// `through_values` Σ(|∇φ||ψ| + |φ||∇ψ|)E and `slopes` Σ|φ||ψ|E′|∇s| on their gradients (φ, ψ the contraction's
/// leg and amplitude coefficients at the node, at its terms).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ClassInterpolation {
    /// The value class (Generator, Jump or Lift); its gradients are the matching gradient class.
    pub class: ElementClass,
    pub values: f64,
    pub through_values: f64,
    pub slopes: f64,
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
    /// Segment `segment`'s legs: L (rows × d, its outputs' left legs in the block's states; for a lift the identity's
    /// rows) and U (d × cols, its columns' right legs), so that its fixed matrix of order J is L·R(z₀, s)^{J+1}·U (J = 0
    /// of a `hermitian_half` segment the Hermitian half of that). The interpolation's entry bound reads ‖(LV)_row‖ and
    /// ‖(V⁻¹U)_col‖ on each sample's eigenbasis V (spec §3; the prototype's `bernstein`). None where the fold does not
    /// give them yet: the tables are then not bought.
    fn legs(&self, segment: usize) -> Option<(&Mat, &Mat)> {
        let _ = segment;
        None
    }
    /// The node's interpolation bound per value class (`ClassInterpolation`) at `terms`, from the entry bounds
    /// `bounds[segment][J]` = [E, E′] (absolute; the same for every entry of a segment and term). The gradient classes'
    /// largest moduli are `scales`'s. None where the fold does not give it yet: the tables are then not bought. Work:
    /// counted.
    fn interpolated(&self, point: &Self::Point, bounds: &[Vec<[f64; 2]>], terms: Terms) -> Option<(Vec<ClassInterpolation>, Work)> {
        let _ = (point, bounds, terms);
        None
    }
    /// The spans' dropped share (the prototype's `Tables::dropped`): the largest over the families of what their bases
    /// leave out, relative to each class's largest element; zero where the families' bases are their physical rank
    /// (PLAN_FINAL l.43: "物理秩的对积表" in place of "按舍入的张成").
    fn dropped(&self) -> f64 {
        0.0
    }
    /// The unit wave vectors of the beams (the directions `terms_for` reads the reach's momentum along, beside the lab
    /// axes; the prototype's `scene.geometry`).
    fn directions(&self) -> Vec<Vec3> {
        Vec::new()
    }
}

/// The tables' run record (spec §2.2–§2.3; readers: the result's notes, `20_ownership.md` §3).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TableRecord {
    /// The two tail shares (rate, friction), node relative deviations (spec §2.3); the laying share is the rate
    /// share ("铺到权衡时的水平"), the pieces laid to it ÷ the samples' largest base.
    pub shares: (f64, f64),
    /// The chosen (J_r*, J_f*).
    pub terms: (usize, usize),
    /// The nodes the tables refused ("表拒"): a void piece, or ρ ≥ 1 at the node.
    pub refused: u64,
    /// The nodes beyond their share or needing more terms than the table holds, booked as they are (spec §2.3).
    pub beyond: u64,
}

/// One piece [s_lo, s_hi] of the tables (spec §2.2).
#[derive(Clone, Debug)]
pub(crate) struct Piece {
    pub s_lo: f64,
    pub s_hi: f64,
    /// None for a void piece ("表拒": its nodes take the point fold).
    pub fit: Option<PieceFit>,
}

/// A held piece's interpolants and bounds (spec §2.2, §3).
#[derive(Clone, Debug)]
pub(crate) struct PieceFit {
    /// r_p, the piece's Neumann bound of ‖R(z₀, s)‖₂ over its segments (rad/µs⁻¹ = µs).
    pub r_p: f64,
    /// ε_p = x/(1 − x), x = r_p·(‖ΔG‖ + |ΔE|).
    pub epsilon: f64,
    /// r_p·‖∇ΔG‖, the gradient side (for the record; the deviation books ΔG on the values, as the prototype).
    pub gradient: f64,
    /// The piece's interpolation bound relative to ‖R‖^{J+1} (Bernstein, `lay::pieces`), at most the tolerance.
    pub bound: f64,
    /// `interpolants[segment][J][element]` = (Re, Im) Chebyshev interpolants on [s_lo, s_hi].
    pub interpolants: Vec<Vec<Vec<(Chebyshev, Chebyshev)>>>,
}

/// A bought table plan (spec §2).
#[derive(Debug)]
pub struct Plan {
    reach: Reach,
    record: TableRecord,
    /// Sorted by s_lo, covering [0, 1].
    pieces: Vec<Piece>,
    /// The terms the table holds, J = 0..held.
    held: usize,
    /// The measure: the samples' largest base ‖R‖₂·s₂′/(1 − ρ) over the value classes, which turns a piece's bound
    /// (relative to ‖R‖^{J+1}) into the node's relative deviation; the pieces are laid to the laying share ÷ it.
    measure: f64,
    /// The counters of `TableRecord::refused` and `beyond` (nodes are made in parallel; sums are order-free).
    refused: AtomicU64,
    beyond: AtomicU64,
}

impl Clone for Plan {
    fn clone(&self) -> Plan {
        Plan {
            reach: self.reach.clone(),
            record: self.record.clone(),
            pieces: self.pieces.clone(),
            held: self.held,
            measure: self.measure,
            refused: AtomicU64::new(self.refused.load(Ordering::Relaxed)),
            beyond: AtomicU64::new(self.beyond.load(Ordering::Relaxed)),
        }
    }
}

impl Plan {
    /// Buys the tables for the model's fold at the run's own momenta (spec §2.2–§2.3). Owner: "对积表、片、项数 J、
    /// 份额". Precondition: `samples` the four sign combinations of the walked nodes' rms momentum. Guarantee: every
    /// piece held within its share or void; (J_r*, J_f*) the least W of the 16 pairs; where no pair keeps the
    /// deviation within the targets, `Ok(None)`: no tables this run, every node the point fold (spec §5; a normal
    /// outcome, the tables are a fast way only). Err only where the fold itself fails (at a sample or a piece's
    /// point). Work: the samples, the pieces' fixed matrices and interpolations, counted (also when none is bought).
    pub fn buy(rs: &Rs, reach: Reach, samples: &[Vec3; 4]) -> Result<(Option<Plan>, Work), String> {
        Plan::buy_over(rs, reach, samples, motion_core::units::REGION_INTENSITY)
    }
    /// `buy` on [low, 1]: `low` the least tweezer intensity s of the walked nodes (the prototype's `Tabling::low`), the
    /// lowest s the tables are to cover and where `measured` reads its outermost points. (`buy` passes the trap region's
    /// edge until the caller passes the walked one.)
    pub fn buy_over(rs: &Rs, reach: Reach, samples: &[Vec3; 4], low: f64) -> Result<(Option<Plan>, Work), String> {
        buy_with(rs, reach, samples, low)
    }
    /// The node at (r, κ, t) read from the tables (spec §2): none where its piece is void (the caller then takes
    /// the point fold; the refusal is counted here). Guarantee: its deviation the strict bound of §4. Work: the
    /// coefficients and the contractions at the node's J, counted.
    pub fn node(&self, rs: &Rs, r: &Vec3, kappa: &Vec3, t: f64) -> Option<(Node, Work)> {
        node_with(self, rs, r, kappa, t)
    }
    /// The reach bound, the one in the solver (spec §3; owner "可达范围界").
    pub fn reach(&self) -> &Reach {
        &self.reach
    }
    /// The run record, its counters as they stand (a snapshot: the nodes are made in parallel).
    pub fn record(&self) -> TableRecord {
        TableRecord {
            refused: self.refused.load(Ordering::Relaxed),
            beyond: self.beyond.load(Ordering::Relaxed),
            ..self.record.clone()
        }
    }

    /// The piece holding s (s ∈ [0, 1]).
    fn piece_at(&self, s: f64) -> &Piece {
        let i = self.pieces.partition_point(|p| p.s_hi < s);
        &self.pieces[i.min(self.pieces.len() - 1)]
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The bounds (spec §3), the one set.

/// The candidate terms per side: J ∈ 1..=CANDIDATE_TERMS, the spec's 16 pairs (§2.3) = 4 × 4.
pub(crate) const CANDIDATE_TERMS: usize = 4;

/// The tail bound ‖R‖₂·s₂′·ρⁿ/(1 − ρ) after n terms (spec §3). Precondition: norm, s2 ≥ 0. Guarantee: infinite where
/// ρ ≥ 1 or the norm is infinite. Work: `ELEMENTARY` + 4.
pub(crate) fn tail(norm: f64, s2: f64, rho: f64, n: usize) -> f64 {
    if !(rho < 1.0) || !norm.is_finite() || !s2.is_finite() {
        return f64::INFINITY;
    }
    norm * s2 * rho.powi(n as i32) / (1.0 - rho)
}

/// ε_p = x/(1 − x), infinite at x ≥ 1 (spec §3). Work: `DIVISION` + 1.
pub(crate) fn epsilon(x: f64) -> f64 {
    if x < 1.0 {
        x / (1.0 - x)
    } else {
        f64::INFINITY
    }
}

/// The least J ∈ 1..=held whose tail is within the share (spec §2.3), none when no J the table holds is. Work: the
/// tails it evaluates.
pub(crate) fn least_terms(tail_at: impl Fn(usize) -> f64, share: f64, held: usize) -> Option<usize> {
    (1..=held).find(|&j| tail_at(j) <= share)
}

/// s₂′ of a class (spec §3): numerator/largest, zero for a class without elements, infinite for one whose elements
/// vanish while its bound does not.
pub(crate) fn s2(scale: &ClassScale) -> f64 {
    if scale.numerator == 0.0 {
        0.0
    } else if scale.largest > 0.0 {
        scale.numerator / scale.largest
    } else {
        f64::INFINITY
    }
}

/// A class's base ‖R‖₂·s₂′/(1 − ρ) (spec §3): its tail after n terms is base·ρⁿ, its ΔG part base·ε_p (ε_p is R's
/// relative error, carried to the class's elements by the same legs and coefficients). Work: 6.
pub(crate) fn base(scale: &ClassScale, norm: f64, rho: f64) -> f64 {
    tail(norm, s2(scale), rho, 0)
}

/// The node's relative deviation of one side (spec §3–§4, composed as the prototype `fold_tabled.rs`
/// `Tables::deviation`): over the value classes (the generator, the jumps, the lift: each over its own largest element
/// with the direct terms written) the largest tail after n terms, plus the interpolation `booked` -- the piece's bound
/// in the node's measure, laid within the laying share --, plus the largest ΔG part base·ε_p. The rates take n = J, the
/// friction n = J − 1 on the same classes. A NaN anywhere is infinite. Work: about 12 per class.
pub(crate) fn side_deviation(scales: &[ClassScale], norm: f64, rho: f64, n: usize, booked: f64, epsilon: f64) -> f64 {
    let (mut t, mut shifted) = (0.0_f64, 0.0_f64);
    for c in scales.iter().filter(|c| c.class.is_rate()) {
        let b = base(c, norm, rho);
        if b == 0.0 {
            continue;
        }
        t = most(t, b * rho.powi(n as i32));
        shifted = most(shifted, b * epsilon);
    }
    let x = t + booked + shifted;
    if x.is_nan() {
        f64::INFINITY
    } else {
        x
    }
}

/// The larger of two, a NaN infinite.
pub(crate) fn most(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::INFINITY
    } else {
        a.max(b)
    }
}

/// The W of one pair (spec §2.3, the W rule of `12_structure_fold.md` §3): W = w·max_l (E_l² − A_l²)^{−(1 + 1/2p)},
/// l the populations (target `POPULATION_TARGET`, A = x_pop) and the temperature (target `TEMPERATURE_TARGET`,
/// A = x_T), the deviations relative factors of the ledger (§4). Guarantee: infinite where a deviation reaches its
/// target. Work: 2·`ELEMENTARY` + 8.
pub(crate) fn weight(work: f64, x_pop: f64, x_t: f64) -> f64 {
    let power = -(1.0 + 1.0 / (2.0 * ORDER as f64));
    let room = |target: f64, a: f64| {
        let r = target * target - a * a;
        if r > 0.0 {
            r.powf(power)
        } else {
            f64::INFINITY
        }
    };
    work * room(POPULATION_TARGET, x_pop).max(room(TEMPERATURE_TARGET, x_t))
}

/// ‖R(z₀, s)‖₂ = ‖(z₀ − B − s·S)⁻¹‖₂ exactly (spec §3: the samples' exact 2-norms), infinite where the matrix is
/// singular. Work: d² (the matrix) + the LU, its inverse and the 2-norm, counted.
pub(crate) fn resolvent_norm(block: &Affine, z0: f64, s: f64) -> Result<(f64, Work), String> {
    let d = block.b.rows;
    let mut a = Mat { rows: d, cols: d, data: Vec::with_capacity(d * d) };
    for k in 0..d * d {
        a.data.push(-(block.b.data[k] + block.s.data[k] * s));
    }
    for i in 0..d {
        a.data[i * d + i] += C64::real(z0);
    }
    let mut work = Work((d * d) as f64 * (2.0 + MOVED) + d as f64);
    let Ok((lu, w)) = Lu::factor(&a) else { return Ok((f64::INFINITY, work)) };
    work += w;
    let (inverse, w) = lu.inverse();
    work += w;
    if inverse.data.iter().any(|z| !(z.re.is_finite() && z.im.is_finite())) {
        return Ok((f64::INFINITY, work));
    }
    let (norm, w) = inverse.norm2().map_err(|e| format!("tables: the resolvent's 2-norm did not converge ({e:?})"))?;
    Ok((norm, work + w))
}

/// The largest ‖R(z₀, s)‖₂ over the segments (each distinct block and z₀ once). Work: `resolvent_norm`'s each.
pub(crate) fn largest_resolvent(blocks: &[Affine], segments: &[Segment], s: f64) -> Result<(f64, Work), String> {
    let mut seen: Vec<(usize, u64)> = Vec::new();
    let (mut most, mut work) = (0.0_f64, Work(0.0));
    for seg in segments {
        for col in 0..seg.columns.len() {
            let z = seg.z(col, s);
            let key = (seg.block, z.to_bits());
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            let (norm, w) = resolvent_norm(&blocks[seg.block], z, s)?;
            work += w;
            most = most.max(norm);
        }
    }
    Ok((most, work))
}

// ---------------------------------------------------------------------------------------------------------------------
// The purchase and the node, generic over the fold's side.

/// One sample point of the purchase (spec §2.3).
struct Sample {
    norm: f64,
    rho: f64,
    scales: Vec<ClassScale>,
    /// The contraction's work at (J_r, J_f) = (i + 1, j + 1).
    works: [[f64; CANDIDATE_TERMS]; CANDIDATE_TERMS],
}

/// The largest over the samples and the classes of one side of f(sample, class).
fn largest(samples: &[Sample], rate: bool, f: impl Fn(&Sample, &ClassScale) -> f64) -> f64 {
    samples.iter().flat_map(|a| a.scales.iter().filter(|c| c.class.is_rate() == rate).map(move |c| (a, c))).map(|(a, c)| f(a, c)).fold(0.0, most)
}

/// `Plan::buy` on the fold's side `t` (spec §2.2–§2.3): (1) at the four samples (r = 0, the trap beam's focus, the
/// four momenta, t = 0) the exact fixed matrices, ‖R‖₂, ρ, the class scales and the contraction's work of every
/// pair; (2) per pair its shares -- over the value classes and the samples the largest tail at J_r (rates) and at
/// J_f − 1 (friction) --, the laying share the lesser of the two (the pieces' share at the tails' level, in the node's
/// measure), its deviation per side tail + laying share + ΔG (`side_deviation`; ΔG over [0, 1]), its work the
/// samples' mean, its W; the least W; none where no pair has a finite W (no tables: `Ok(None)`); (3) the measure the
/// samples' largest base over the value classes, the pieces laid to laying share ÷ measure (`lay::pieces`),
/// J = 0..max(J_r*, J_f*) + 1 held (a faster atom takes one term more). As the prototype (`selected.rs` # The tables'
/// budget), except that the measure is read on the four samples alone. Work: all of it counted.
pub(crate) fn buy_with<T: Tabled>(t: &T, reach: Reach, samples: &[Vec3; 4], low: f64) -> Result<(Option<Plan>, Work), String> {
    let _ = low;
    let mut work = Work(0.0);
    let (blocks, segments) = (t.blocks(), t.segments());
    let mut drift = 0.0_f64;
    for b in blocks {
        let (norm, w) = b.s.norm2().map_err(|e| format!("tables: ‖S‖₂ did not converge ({e:?})"))?;
        work += w;
        drift = drift.max(norm);
    }
    let mut at = Vec::with_capacity(4);
    for kappa in samples {
        let (point, w) = t.point(&[0.0; 3], kappa, 0.0)?;
        work += w;
        let s = t.intensity(&point);
        let (fixed, w) = t.fixed_at(s, CANDIDATE_TERMS)?;
        work += w;
        let (norm, w) = largest_resolvent(blocks, segments, s)?;
        work += w;
        let rho = t.largest_offset(&point) * norm;
        let (scales, w) = t.scales(&point, &fixed);
        work += w;
        let mut works = [[0.0; CANDIDATE_TERMS]; CANDIDATE_TERMS];
        for (i, row) in works.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let node = t.contract(&point, &fixed, Terms { rate: i + 1, friction: j + 1 })?;
                *cell = node.work().0;
                work += node.work();
            }
        }
        at.push(Sample { norm, rho, scales, works });
    }
    let (residual, w) = t.residual(0.0, 1.0);
    work += w;
    let offset = segments.iter().map(|s| s.column_offset).fold(0.0, f64::max);
    let measure = largest(&at, true, |a, c| base(c, a.norm, a.rho));
    let mut best: Option<(f64, usize, usize, f64, f64)> = None;
    for jr in 1..=CANDIDATE_TERMS {
        for jf in 1..=CANDIDATE_TERMS {
            let share_r = largest(&at, true, |a, c| tail(a.norm, s2(c), a.rho, jr));
            let share_f = largest(&at, true, |a, c| tail(a.norm, s2(c), a.rho, jf - 1));
            let laying = share_r.min(share_f);
            let delta = |a: &Sample| epsilon(a.norm * (residual.delta_g + offset));
            let x_pop = at.iter().map(|a| side_deviation(&a.scales, a.norm, a.rho, jr, laying, delta(a))).fold(0.0, most);
            let x_t = at.iter().map(|a| side_deviation(&a.scales, a.norm, a.rho, jf - 1, laying, delta(a))).fold(0.0, most);
            let mean = at.iter().map(|a| a.works[jr - 1][jf - 1]).sum::<f64>() / at.len() as f64;
            let w = weight(mean, x_pop, x_t);
            work += Work(40.0);
            if w.is_finite() && best.map_or(true, |b| w < b.0) {
                best = Some((w, jr, jf, share_r, share_f));
            }
        }
    }
    let Some((_, jr, jf, share_r, share_f)) = best else {
        // No pair keeps the deviation within the targets: no tables this run, every node the point fold (spec §5).
        return Ok((None, work));
    };
    let held = jr.max(jf) + 1;
    let laying = share_r.min(share_f);
    let tolerance = if measure > 0.0 && measure.is_finite() { laying / measure } else { laying };
    let (pieces, w) = lay::pieces(t, drift, tolerance, held, offset)?;
    work += w;
    let record = TableRecord { shares: (share_r, share_f), terms: (jr, jf), refused: 0, beyond: 0 };
    Ok((Some(Plan { reach, record, pieces, held, measure, refused: AtomicU64::new(0), beyond: AtomicU64::new(0) }), work))
}

/// `Plan::node` on the fold's side `t` (spec §2–§4): the point's coefficients; its piece (void: refused); the
/// interpolants at s; the class scales; ρ = max|δ|·r_p (ρ ≥ 1: refused); the least J per side within the shares
/// over the value classes (beyond the table's terms: the most it holds, counted); the contraction; the deviation
/// (x_pop, x_T) by `side_deviation`, the interpolation booked as the piece's bound in the measure. None where the fold fails at the point (not a refusal: the point fold reports it).
/// Work: the point, the evaluations, the scales and the contraction, all in the node's `work`, which is returned.
pub(crate) fn node_with<T: Tabled>(plan: &Plan, t: &T, r: &Vec3, kappa: &Vec3, time: f64) -> Option<(Node, Work)> {
    let (point, mut work) = t.point(r, kappa, time).ok()?;
    let s = t.intensity(&point);
    let piece = plan.piece_at(s);
    let Some(fit) = &piece.fit else {
        plan.refused.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let mut fixed = Fixed { terms: plan.held, matrices: Vec::with_capacity(fit.interpolants.len()), slopes: Vec::with_capacity(fit.interpolants.len()) };
    for orders in &fit.interpolants {
        let mut by_j = Vec::with_capacity(orders.len());
        let mut slopes_j = Vec::with_capacity(orders.len());
        for elements in orders {
            let mut values = Vec::with_capacity(elements.len());
            let mut slopes = Vec::with_capacity(elements.len());
            for (re, im) in elements {
                let (x, w1) = re.eval(s);
                let (y, w2) = im.eval(s);
                work += w1 + w2 + Work(4.0 * (re.coefficients.len() + im.coefficients.len()) as f64);
                values.push(C64::new(x, y));
                slopes.push(C64::new(chebyshev_slope(re, s), chebyshev_slope(im, s)));
            }
            by_j.push(values);
            slopes_j.push(slopes);
        }
        fixed.matrices.push(by_j);
        fixed.slopes.push(slopes_j);
    }
    let (scales, w) = t.scales(&point, &fixed);
    work += w;
    let rho = t.largest_offset(&point) * fit.r_p;
    if !(rho < 1.0) {
        plan.refused.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let (share_r, share_f) = plan.record.shares;
    let side = |n: usize| scales.iter().filter(|c| c.class.is_rate()).map(|c| tail(fit.r_p, s2(c), rho, n)).fold(0.0, most);
    let mut beyond = false;
    let rate = least_terms(side, share_r, plan.held).unwrap_or_else(|| {
        beyond = true;
        plan.held
    });
    let friction = least_terms(|j| side(j - 1), share_f, plan.held).unwrap_or_else(|| {
        beyond = true;
        plan.held
    });
    if beyond {
        plan.beyond.fetch_add(1, Ordering::Relaxed);
    }
    work += Work(16.0 * (scales.len() * plan.held) as f64);
    let mut node = t.contract(&point, &fixed, Terms { rate, friction }).ok()?;
    // The interpolation booked: the piece's bound in the node's measure (the prototype's `Piece::booked`).
    let booked = fit.bound * plan.measure;
    node.deviation = Deviation {
        x_pop: side_deviation(&scales, fit.r_p, rho, rate, booked, fit.epsilon),
        x_t: side_deviation(&scales, fit.r_p, rho, friction - 1, booked, fit.epsilon),
    };
    node.work += work;
    let total = node.work;
    Some((node, total))
}

#[cfg(test)]
mod tests;

/// The slope in s of a Chebyshev interpolant, d/ds Σ_k c_k T_k(u), u = (2s − a − b)/(b − a): Σ_k k·c_k·U_{k−1}(u)
/// times 2/(b − a) (the interpolant's own slope, the prototype's P′; mfold's interface for `FixedSource::slope`, the
/// tables' bound of it is mnode's). Work: about 4 per coefficient, counted by the caller.
pub(crate) fn chebyshev_slope(ch: &motion_core::Chebyshev, s: f64) -> f64 {
    let u = (2.0 * s - ch.a - ch.b) / (ch.b - ch.a);
    let (mut previous, mut current) = (0.0_f64, 1.0_f64); // U_{−1} = 0, U_0 = 1
    let mut sum = 0.0;
    for (k, &c) in ch.coefficients.iter().enumerate().skip(1) {
        sum += k as f64 * c * current;
        let next = 2.0 * u * current - previous;
        previous = current;
        current = next;
    }
    sum * 2.0 / (ch.b - ch.a)
}
