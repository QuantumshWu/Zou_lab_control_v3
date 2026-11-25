//! The atom model (spec `11_atom_scene.md` §2), computed once from the request and read-only afterwards.
//! Owner (`20_ownership.md` §1) of: "偶极基 D_q、对称基、能级簇", "约化发射 Λ、外层极化率 α^O" and
//! "光子频率的权重 W(ω)" (`photon_weight`).
//!
//! - **The dipole basis D_q** (q = −1, 0, +1; 32 × 32, excited ← ground): every beam's co-rotating coupling
//!   X_l = Σ_q E_lq D_q and counter-rotating R_l = Σ_q (−1)^q E*_{l,−q} D_q make one least-squares problem in the
//!   elements of the three D_q, solved by the normal equations with LU. Its residual should be round-off (measured
//!   ≤ 6.5e-16) and goes into the run record. Where the beams do not span all three q, the missing components come from
//!   the emission: C_a and D_q† differ by √Γ and the spherical-to-Cartesian change alone. κ_C, the constant between
//!   the reduced emission and the couplings' unit dipole, comes out of the same fit. 【PLAN §3.1; N §4.8, §10.2】
//! - **The emission** C_a as the request gives it; each element's transition frequency ω_eg from H0 and the frames.
//! - **The reduced emission** Λ_a = C_a ⊘ W(ω_eg), elementwise; every fold works on Λ (`12_structure_fold.md` §5).
//! - **The outside polarizability** α^O, read from the tweezer frequency's outside form, ground block only:
//!   α_qq = O_{|E_q|²}; for p < q α_pq = (O_{Re pq} − i·O_{Im pq})/2, α_qp = α_pq†; then from the spherical basis to
//!   the emission's Cartesian axes.
//! - **The symmetry basis X**: the Hermitian X with [X, D_q] = q·D_q for all three q (a 16-dimensional null space,
//!   1_el ⊗ the nuclear spin's operators), the one of least ‖[X, H0]‖, its constant by tr X = 0; X's eigenvalues
//!   within 1e-14 of integers. At B = 0 with π light alone the overall sign of m is not readable and taken +.
//!   【N §10.2】
//! - **The clusters**: H0's exactly degenerate subspaces first, each a group; within one line, between two groups the
//!   second-order coupling through one ground state and one carrier M = coupling ⊘ energy difference, as an operator
//!   between the subspaces (independent of the basis chosen in them); σ_max(M)² is the largest population share;
//!   merged while a share exceeds the population target, the largest pair first. Clusters set the units of the
//!   nomination alone (`17_select.md` §1); their shares enter no error account. 【PLAN §3.1; REVIEW_LOG item 2】
//!
//! **W(ω)** (§2.2) 【R5】: the jump operator's Bohr components carry √J(ω), J ∝ ω³|d|² in the dipole gauge and zero
//! for ω ≤ 0, so W(ω) = (ω/c)^{3/2}, W = 0 at ω ≤ 0; multiplied once on each final output element at its own photon
//! frequency (`13_node.md` §1). Work of the model: Λ's divisions 3 × 8 × 24, the Kramers–Heisenberg second term's
//! unit fold as one counter bond's, the outside term about 3 × 9 × 64 `COMPLEX`; per node one real multiply per
//! channel element plus one x^{3/2} per element, about 200.

use crate::request::{Level, Manifold, Request};
use motion_core::{Mat, RMat, Work};

/// The atom model: everything computed once from the request (spec §2.1).
#[derive(Clone, Debug)]
pub struct Atom {
    /// The 32 levels in the basis order, ground first (`GROUND`).
    pub states: Vec<Level>,
    /// H0's diagonal E_s (rad/µs), in the states' own frames.
    pub energies: Vec<f64>,
    /// D_q for q = −1, 0, +1 in that order (32 × 32 row-major, excited ← ground; the couplings' unit dipole, V/m⁻¹·rad/µs).
    pub dipoles: [Mat; 3],
    /// The least-squares fit's residual of the couplings against Σ_q E_q D_q (relative to the couplings' norm; run
    /// record, reader: the result's notes).
    pub dipole_residual: f64,
    /// C_a on the lab axes x, y, z (1/√µs, 32 × 32, ground ← excited), as the request gives them.
    pub emission: [Mat; 3],
    /// Per element of the emission its transition frequency ω_eg (rad/µs, 32 × 32 row-major, rows ground, columns
    /// excited; zero off the excited → ground elements).
    pub transition_frequencies: RMat,
    /// Λ_a = C_a ⊘ W(ω_eg) on the lab axes (32 × 32, ground ← excited).
    pub reduced_emission: [Mat; 3],
    /// α^O_{âb} at the tweezer's frequency on the emission's Cartesian axes: `[â][b]`, each the 8 × 8 ground block
    /// (rad/µs/(V/m)², row-major).
    pub outside_polarizability: [[Mat; 3]; 3],
    /// κ_C, the constant between the reduced emission and the couplings' unit dipole (from the dipole fit).
    pub kappa_c: f64,
    /// The symmetry basis X, its eigenbasis and every state's m.
    pub symmetry: Symmetry,
    /// The clusters of levels, the nomination's units (`17_select.md` §1).
    pub clusters: Vec<Cluster>,
}

/// The symmetry basis (spec §2.1).
#[derive(Clone, Debug)]
pub struct Symmetry {
    /// X (32 × 32 Hermitian, row-major), [X, D_q] = q·D_q, tr X = 0.
    pub generator: Mat,
    /// X's eigenbasis (32 × 32, columns the eigenvectors).
    pub basis: Mat,
    /// Every model state's m (X's eigenvalue, an integer to 1e-14), in the basis order.
    pub m: Vec<f64>,
}

/// A cluster of levels (spec §2.1).
#[derive(Clone, Debug, PartialEq)]
pub struct Cluster {
    /// The model states of the cluster (indices into the basis).
    pub states: Vec<usize>,
    /// The line (manifold) it lies on.
    pub line: Manifold,
}

impl Atom {
    /// The atom model of a validated request (spec §2.1). Owner: "偶极基 D_q、对称基、能级簇", "约化发射 Λ、外层
    /// 极化率 α^O". Precondition: `request.validate()` holds. Guarantee: the fit's residual reported; X's
    /// eigenvalues integers to 1e-14; the clusters partition the excited states. Work: the fit's normal equations and
    /// LU, the null space and the clusters' operators, counted as they run (spec §2.2's counts for Λ and α^O).
    pub fn of(request: &Request) -> Result<(Atom, Work), String> {
        todo!()
    }
}

/// W(ω) = (ω/c)^{3/2} for the photon frequency ω (rad/µs; c in µm/µs, so ω/c in rad/µm), zero for ω ≤ 0 (spec
/// §2.2). Owner: "光子频率的权重 W(ω)". Precondition: ω finite. Guarantee: W ≥ 0, W = 0 exactly at ω ≤ 0 (a
/// structural zero). Work: `ELEMENTARY` + 1.
pub fn photon_weight(omega: f64) -> f64 {
    todo!()
}
