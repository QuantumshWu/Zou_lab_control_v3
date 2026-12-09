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

mod bound;
pub(crate) mod kernel;
mod kinematics;

pub use kinematics::Kinematics;
mod fit;
/// The segments' ranks (r_w, r_z), for the tests' table sizes.
#[cfg(test)]
pub(crate) use fit::ranks as ranks_of;
pub(crate) mod read;
mod purchase;
mod glue;
mod reach;

pub use read::Tables as Plan;
pub(crate) use glue::{buy_tables, table_node, ModelSide};
#[cfg(test)]
pub(crate) use glue::halved_bounds;
#[cfg(test)]
pub(crate) use glue::inputs_at as glue_inputs_at;
/// The last table node as written before D12 with the `most` it read (tests).
#[cfg(test)]
pub(crate) fn before_d12() -> Option<(crate::node::Node, [[f64; 2]; 3])> {
    read::BEFORE_D12.with(|b| b.borrow_mut().take())
}
/// D2–D12 alone into a started node (tests' timing).
#[cfg(test)]
pub(crate) fn node_into_for_tests(side: &ModelSide, tables: &read::Tables, point: &crate::fold::FoldPoint, making: crate::node::Making, model: &crate::node::flat::ModelId, node: &mut crate::node::Node) {
    let (truncation, member_spread) = glue::inputs_at(side, point);
    let inputs = read::NodeInputs { truncation, member_spread };
    crate::node::flat::with_buffers(model, |b| {
        let sc = glue::table_scratch(b, 0);
        let _ = read::node_into(side.fold, tables, point, making, read::TermsRule::Share(tables.share), &inputs, side.split, sc, node);
    });
}
/// Keep the next table nodes before D12 (`before_d12`) on this thread (tests).
#[cfg(test)]
pub(crate) fn keep_before_d12(keep: bool) {
    read::KEEP_BEFORE_D12.with(|k| k.set(keep));
}
/// The table node's stage times so far (seconds) and counted work, reset to zero (tests' profile).
#[cfg(test)]
pub(crate) fn read_stages_reset() -> [(f64, f64); 16] {
    read::STAGES.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

pub use reach::{IntensityBox, Reach};

use motion_core::{Mat, Vec3, C64};


// ---------------------------------------------------------------------------------------------------------------------
// The fold's side of the tables: `Tabled` (crate-internal interface; the fold `Rs` implements it in fold.rs, the
// tables read nothing else of the fold). The point fold and the table node run the same contraction
// (`Tabled::contract`): the point fold on the fixed matrices at its own s (`Tabled::fixed_at`), the table node on
// their interpolants (`13_node.md` §5: the exact point value of what the tables list).
// ---------------------------------------------------------------------------------------------------------------------

/// What one element class of a node is (spec §3, "同一类"): a deviation's parts of one class are divided by the
/// class's largest element modulus at the node. Generator: the generator's cells, taken with the table terms and the
/// direct terms written, before θ and the decay products are added; Jump: the channel elements; Lift: the lift (a
/// gradient's parts are divided by its value's class).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum ElementClass {
    Generator,
    Jump,
    Lift,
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
    /// Every folded block column's reach data (`ReachColumn`) and the length of the fold's amplitude order
    /// (`IntensityBox::amplitude_bounds`'s length) (spec §3).
    fn reach_columns(&self) -> (Vec<ReachColumn>, usize);
}

/// What a run's trajectories walked before the tables are bought (spec `13_node.md` §2.3, §7, §10): per lab axis the
/// sum over the nodes of κ_a² (1/µm²), the nodes' count and the least tweezer intensity s they met. Each trajectory keeps
/// its own (`Outcome::walked`); `solve` reduces them in trajectory order (`Walked::add`). κ̄ only enters the purchase's
/// cost, `least_s` only the tables' cover: neither enters the account.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Walked {
    pub sum_k2: [f64; 3],
    pub nodes: u64,
    /// The least s; meaningless while `nodes` is zero.
    pub least_s: f64,
}

impl Walked {
    /// The walk's bound before any is walked (the scout's tables, `13_node.md` §2.3): every node at the escape
    /// momentum's per-axis share κ_esc/√3, the reach's whole intensity range from s = 0.
    pub fn bound(kappa_escape: f64) -> Walked {
        let k = kappa_escape / 3f64.sqrt();
        Walked { sum_k2: [k * k; 3], nodes: 1, least_s: 0.0 }
    }
    /// One node at s with momentum κ added. Work: 7.
    pub fn note(&mut self, kappa: &Vec3, s: f64) {
        for a in 0..3 {
            self.sum_k2[a] += kappa[a] * kappa[a];
        }
        self.least_s = if self.nodes == 0 { s } else { self.least_s.min(s) };
        self.nodes += 1;
    }
    /// `other` added after `self` (the reduction, in trajectory order: the same order gives the same bits). An empty
    /// one (no nodes, the derived default) adds nothing. Work: 5.
    pub fn add(&mut self, other: &Walked) {
        if other.nodes == 0 {
            return;
        }
        for a in 0..3 {
            self.sum_k2[a] += other.sum_k2[a];
        }
        self.least_s = if self.nodes == 0 { other.least_s } else { self.least_s.min(other.least_s) };
        self.nodes += other.nodes;
    }
    /// The reduction of trajectories' walks in the order given (their trajectory numbers).
    pub fn reduce<'a>(walks: impl IntoIterator<Item = &'a Walked>) -> Walked {
        let mut out = Walked::default();
        for w in walks {
            out.add(w);
        }
        out
    }
    /// κ̄, the root mean square momentum per axis (1/µm); zero without nodes.
    pub fn rms(&self) -> Vec3 {
        if self.nodes == 0 {
            return [0.0; 3];
        }
        self.sum_k2.map(|x| (x / self.nodes as f64).sqrt())
    }
    /// The purchase's four points (spec §2.3): κ̄ with the signs (+,+,+), (+,+,−), (+,−,+), (−,+,+).
    pub fn points(&self) -> [Vec3; 4] {
        let k = self.rms();
        [[1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]].map(|sign: Vec3| std::array::from_fn(|a| sign[a] * k[a]))
    }
}

/// The tables' run record (spec §2.2–§2.3; readers: the result's notes, `20_ownership.md` §3).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TableRecord {
    /// The least s the tables cover (the walk's they were bought on; 0 on `Walked::bound`): a node below it is read
    /// off the tables bought before, or the point fold.
    pub low: f64,
    /// The two tail shares (rate, friction), node relative deviations (spec §2.3): weighed on the top piece, read
    /// again on the tables bought at (J_r*, J_f*) at the four samples.
    pub shares: (f64, f64),
    /// The chosen (J_r*, J_f*).
    pub terms: (usize, usize),
    /// The nodes the tables refused ("表拒"): a void piece, or ρ ≥ 1 at the node.
    pub refused: u64,
    /// The nodes beyond their share or needing more terms than the table holds, booked as they are (spec §2.3).
    pub beyond: u64,
}

// ---------------------------------------------------------------------------------------------------------------------
// The bounds (spec §3), the one set.











#[cfg(test)]
mod tests;
