//! The atom model (spec `11_atom_scene.md` §2), computed once from the request and read-only afterwards.
//! Owner (`20_ownership.md` §1) of: "偶极基 D_q、对称基、能级簇", "约化发射 Λ、外层极化率 α^O" and
//! "光子频率的权重 W(ω)" (`photon_weight`). Structure is given by the physics by construction: the dipole's
//! spherical components, the emission's axes, the symmetry basis, the clusters; no tolerance defines it.
//!
//! # The dipole
//! Every beam's co-rotating coupling is X_l = Σ_q E_lq D_q and its counter-rotating one R_l = Σ_q (−1)^q E*_{l,−q} D_q
//! ((E*)_q = (−1)^q (E_{−q})*): one operator D_q (q = −1, 0, +1, excited ← ground) for every beam, so that the beams
//! span at most its three components whatever their number. D is fitted to every beam's X and R at once, entry by
//! entry, by least squares on the beams' fields (each beam's two rows over its field's norm): the normal equations'
//! 3 × 3 Gram matrix is decomposed, and a direction whose singular value is within the rounding of the largest is spanned
//! by no light (`dipole::fit`). The residual is the fit's largest misfit over each beam's largest coupling (N §10.2:
//! 2.7e-16 to 6.5e-16 on the reference requests) and goes into the run record. 【PLAN §3.1; N §4.8, §10.2】
//!
//! # The emission's fill
//! The emission carries the dipole's three lab components on every line: in the dipole gauge J(ω) ∝ ω³|d|², so the
//! reduced emission Λ_a = C_a ⊘ W(ω_eg) is the lowering dipole's Cartesian component up to one constant κ_C:
//! Λ_a = κ_C Σ_q W_aq D_q†, W the unitary map of the request's spherical components to the lab axes (E_q = Σ_b W_bq*·E_b),
//! W = Q·E with Q the rotation of the quantization frame and E the standard spherical vectors (`dipole::frame`). Q and
//! κ_C are read off the light's spanned directions (each spanned coordinate is the dipole along W v*, its coefficients on
//! the Λ_a† fitted) by the orthogonal Procrustes fit, completed where the light spans fewer frame directions (only π
//! light reads no turning about its axis, which changes no structure: m ↔ −m at B = 0 the same). A direction no beam
//! spans (all light π, or all σ) is then the emission's, D_q = κ_C⁻¹ Σ_a W_aq Λ_a† projected on it (`dipole::complete`):
//! the couplings, which lie in the spanned directions, keep the light's fit to its residual.
//!
//! # The reduced emission and the outside polarizability
//! Λ_a = C_a ⊘ W(ω_eg) elementwise, ω_eg = E_e − E_g + 2π(ν_e − ν_g) from H0 and the frames; every fold works on Λ
//! (`12_structure_fold.md` §5). α^O at the tweezer's frequency is its outside form's ground block on the spherical
//! components, α_qq = O_{|E_q|²}, α_pq = (O_{Re pq} − i·O_{Im pq})/2, α_qp = α_pq†, moved to the emission's Cartesian axes
//! by W: α_âb = Σ_pq W_âp α_pq W_bq*.
//!
//! # The symmetry basis
//! F_n is the Hermitian X with [X, D_q] = q D_q for the three q (N §10.2), solved per line with the ground part by least
//! squares (`symmetry::symmetric`); its null space is 1_el ⊗ N on the nuclear spin, 16 dimensions (the dipole does not
//! touch the nucleus). Of it the part of least ‖[X, H0]‖ is taken (15 directions fixed by the hyperfine coupling), the
//! constant by tr X = 0. X's eigenvalues are then the integers m, and the basis is X's and H0's common eigenbasis. B = 0
//! leaves H0's own breaking ‖[X, H0]‖ (the outside forms at r = 0 are not axially symmetric, up to 4.9e-6 rad/µs on the
//! reference requests); at B ∥ n it is the rounding. 【N §10.2】
//!
//! # The level clusters
//! Within a cluster the light mixes the excited states, between clusters the gap is far above the light's coupling.
//! (They were the units of the removed nomination, `17_select.md` §1, which chose per cluster whether a drive was
//! folded or tracked; the one 8-state path folds every excited state. Their readers now: the run record's count, a
//! note of the result -- `motion-solve` `record.clusters` --, and the model's copy on P, `Model::clusters`, which
//! nothing reads.) The groups of a line start as H0's degenerate subspaces, and two groups are joined while their
//! cross share is above the population target, the two of the largest share first. The share of B a state of A's
//! span takes at second order, the light coupling the two through a common ground state on one carrier, at every
//! beam's largest amplitude (one, its focus), with the beams' relative phases at their worst:
//!   M^{ll′}_ts = Σ_g X_l[t, g] X_l′[s, g]* / max(Ω_f, |E_s − E_g − f + iΓ_s/2|) / (E_s − E_t),   t ∈ B, s ∈ A,
//!   share(A → B) = (Σ_f Σ_{l,l′∈f} σ_max(M^{ll′}))²,   Ω_f = Σ_{l∈f} σ_max(X_l on (A ∪ B) × the ground states),
//! the tweezer's counter-rotating coupling a carrier of its own; two groups' cross share the larger of A → B and B → A.
//! σ_max² is the largest population of B any state of A's span takes, unchanged by a unitary within a degenerate
//! subspace of the excited or the ground states: the clusters do not depend on the basis the request picked there. The
//! shares decide the clusters alone; they enter no error account and are persisted nowhere.
//! 【PLAN §3.1; REVIEW_LOG item 2】
//!
//! **W(ω)** (§2.2) 【R5】: the jump operator's Bohr components carry √J(ω), J ∝ ω³|d|² in the dipole gauge and zero
//! for ω ≤ 0, so W(ω) = (ω/c)^{3/2}, W = 0 at ω ≤ 0; multiplied once on each final output element at its own photon
//! frequency (`13_node.md` §1).

use motion_core::larger;
mod clusters;
mod dipole;
mod symmetry;

use crate::request::{Level, Manifold, Request, GROUND, STATES};
use motion_core::units::SPEED_OF_LIGHT;
use motion_core::{eigh, Mat, RMat, Work, COMPLEX, C64, DIVISION, ELEMENTARY};
use std::f64::consts::TAU;

/// The atom model: everything computed once from the request (spec §2.1).
#[derive(Clone, Debug)]
pub struct Atom {
    /// The 32 levels in the basis order, ground first (`GROUND`).
    pub states: Vec<Level>,
    /// H0's diagonal E_s (rad/µs), in the states' own frames.
    pub energies: Vec<f64>,
    /// D_q for q = −1, 0, +1 in that order (32 × 32 row-major, excited ← ground; the couplings' unit dipole,
    /// rad/µs per V/m): every beam's X_l = Σ_q E_lq D_q and R_l = Σ_q (−1)^q E*_{l,−q} D_q to the fit's residual; a
    /// component no beam spans filled from the emission (module documentation, # The emission's fill).
    pub dipoles: [Mat; 3],
    /// The fit's largest misfit over each beam's largest coupling, X and R (run record, reader: the result's notes).
    pub dipole_residual: f64,
    /// C_a on the lab axes x, y, z (1/√µs, 32 × 32, ground ← excited), as the request gives them.
    pub emission: [Mat; 3],
    /// Per element of the emission its transition frequency ω_eg = E_e − E_g + 2π(ν_e − ν_g) (rad/µs, 32 × 32
    /// row-major, rows ground, columns excited; zero off the ground ← excited elements).
    pub transition_frequencies: RMat,
    /// Λ_a = C_a ⊘ W(ω_eg) on the lab axes (32 × 32, ground ← excited).
    pub reduced_emission: [Mat; 3],
    /// α^O_{âb} at the tweezer's frequency on the emission's Cartesian axes: `[â][b]`, each the 8 × 8 ground block
    /// (rad/µs/(V/m)², row-major): the coefficient of E_â*·E_b in the tweezer's outside form.
    pub outside_polarizability: [[Mat; 3]; 3],
    /// κ_C, the constant between the reduced emission and the couplings' unit dipole: Λ_a = κ_C Σ_q W_aq D_q† with W
    /// the request's spherical components' unitary map to the lab axes (from the dipole fit).
    pub kappa_c: f64,
    /// The symmetry basis X, its eigenbasis and every column's m.
    pub symmetry: Symmetry,
    /// The clusters of levels (the module's # The level clusters, with their readers), per line in the order of
    /// their lowest energy, D1's first.
    pub clusters: Vec<Cluster>,
    /// W, the request's spherical components' map to the lab axes, `[a][q]` (`Atom::lab_map`, its reader; public so
    /// that the tests of the crates above can make a small atom by hand).
    pub lab_map: [[C64; 3]; 3],
}

/// The symmetry basis (spec §2.1).
#[derive(Clone, Debug)]
pub struct Symmetry {
    /// X (32 × 32 Hermitian, row-major), [X, D_q] = q·D_q, tr X = 0.
    pub generator: Mat,
    /// The common eigenbasis of X and H0 (32 × 32 unitary, columns the eigenvectors in the model basis): block by
    /// block (the ground states, then each line), within a block by m ascending, within one m by H0's eigenvalue.
    pub basis: Mat,
    /// Every column's m (X's eigenvalue, an integer to 1e-14), in the order of `basis`' columns.
    pub m: Vec<f64>,
}

/// A cluster of levels (spec §2.1).
#[derive(Clone, Debug, PartialEq)]
pub struct Cluster {
    /// The model states of the cluster (indices into the basis, ascending).
    pub states: Vec<usize>,
    /// The line (manifold) it lies on.
    pub line: Manifold,
}

impl Atom {
    /// The atom model of a validated request (spec §2.1). Owner: "偶极基 D_q、对称基、能级簇", "约化发射 Λ、外层
    /// 极化率 α^O". Precondition: `request.validate()` holds. Guarantee: the fit's residual reported; X's
    /// eigenvalues integers to 1e-14 (on a request of the real atom); the clusters partition the excited states.
    /// Refused: an emission element at a photon frequency ω ≤ 0 (W = 0 cannot carry it), or a dipole that reaches not
    /// every excited state (no symmetry basis; a model defect). Work: the fit's normal equations, the frame's map, the
    /// symmetry's null space and the clusters' operators, counted as they run, and spec §2.2's counts for Λ and α^O.
    pub fn of(request: &Request) -> Result<(Atom, Work), String> {
        let states = request.levels()?;
        let energies: Vec<f64> = (0..STATES).map(|s| request.hamiltonian[(s, s)].re).collect();
        let frames = &request.frame_frequencies_mhz;
        let mut work = Work(0.0);
        // The transition frequencies and the reduced emission (spec §2.1).
        let mut transition_frequencies = RMat { rows: STATES, cols: STATES, data: vec![0.0; STATES * STATES] };
        for g in 0..GROUND {
            for e in GROUND..STATES {
                transition_frequencies[(g, e)] = energies[e] - energies[g] + TAU * (frames[e] - frames[g]);
            }
        }
        let mut reduced_emission: [Mat; 3] = std::array::from_fn(|_| Mat::zeros(STATES, STATES));
        for (a, c) in request.emission.iter().enumerate() {
            for g in 0..GROUND {
                for e in GROUND..STATES {
                    let z = c[(g, e)];
                    if z == C64::ZERO {
                        continue;
                    }
                    let w = photon_weight(transition_frequencies[(g, e)]);
                    if w == 0.0 {
                        return Err(format!("发射 {} ← {} 的光子频率不为正", request.states[g], request.states[e]));
                    }
                    reduced_emission[a][(g, e)] = z * (1.0 / w);
                    work += Work(DIVISION + ELEMENTARY + 2.0);
                }
            }
        }
        // The dipole basis, the frame's map and the fill (module documentation, # The dipole, # The emission's fill).
        let beams: Vec<usize> = (0..request.beams.len()).collect();
        let (fit, w) = dipole::fit(request, &beams)?;
        work += w;
        let (frame, w) = dipole::frame(&fit, &reduced_emission)?;
        work += w;
        let (dipoles, w) = dipole::complete(&fit, &frame, &reduced_emission);
        work += w;
        // The outside polarizability (spec §2.1).
        let (outside_polarizability, w) = outside(request, &frame.w);
        work += w;
        // The symmetry basis and the clusters.
        let (symmetry, w) = symmetry::symmetric(&states, &energies, &dipoles)?;
        work += w;
        let (clusters, _, w) = clusters::clusters(request, &states, &energies)?;
        work += w;
        let atom = Atom {
            states,
            energies,
            dipoles,
            dipole_residual: fit.residual,
            emission: request.emission.clone(),
            transition_frequencies,
            reduced_emission,
            outside_polarizability,
            kappa_c: frame.kappa,
            symmetry,
            clusters,
            lab_map: frame.w,
        };
        Ok((atom, work))
    }

    /// W, the map of the request's spherical components to the lab axes, read off the data (module documentation,
    /// # The emission's fill): `w[a][q]`, row a the lab axis x, y, z, column q the spherical component −1, 0, +1.
    /// A field's lab components are E_a = Σ_q W_aq·E_q and its spherical ones E_q = Σ_a W_aq*·E_a (W unitary); the
    /// emission's axes Λ_a = κ_C Σ_q W_aq·D_q†; α^O is moved to the lab axes with it (`outside_polarizability`).
    /// W = Q·E, E's columns the standard spherical vectors e_{−1} = (x̂ − iŷ)/√2, e_0 = ẑ, e_{+1} = −(x̂ + iŷ)/√2 and Q
    /// the rotation of the request's quantization frame (the identity where the quantization axis is the lab's z).
    /// The one map: every conversion between the spherical components and the lab axes uses it.
    pub fn lab_map(&self) -> &[[C64; 3]; 3] {
        &self.lab_map
    }

    /// The lines' inner edges (rad/µs): the D1 transitions' highest ω_eg and the D2 transitions' lowest
    /// (`transition_frequencies`); −∞ and +∞ where the line is absent. Readers: the photons' line (motion-step
    /// `photon::lines_of`) and `recoil_wave_number`. Work: none counted (set-up).
    pub fn line_edges(&self) -> (f64, f64) {
        let (mut d1, mut d2) = (f64::NEG_INFINITY, f64::INFINITY);
        for e in GROUND..STATES {
            for g in 0..GROUND {
                let w = self.transition_frequencies[(g, e)];
                match self.states[e].manifold {
                    Manifold::D1 => d1 = d1.max(w),
                    Manifold::D2 => d2 = d2.min(w),
                    Manifold::Ground => {}
                }
            }
        }
        (d1, d2)
    }

    /// The wave number (rad/µm) of the photon whose recoil sets T's floor (motion-core `units::sub_doppler`): the D2
    /// line's, at its lowest transition (`line_edges`) -- the least k of the line, the least recoil. Guarantee: an atom
    /// without the D2 line is refused with the reason. Work: none counted (set-up).
    pub fn recoil_wave_number(&self) -> Result<f64, String> {
        let (_, d2) = self.line_edges();
        if d2.is_finite() && d2 > 0.0 {
            Ok(d2 / SPEED_OF_LIGHT)
        } else {
            Err("原子没有 D2 线：温度目标的下限（30 倍反冲温度）读不出".to_string())
        }
    }
}

/// α^O at the tweezer's frequency on the emission's Cartesian axes (spec §2.1): the ground block of its outside form
/// read on the spherical components, α_qq = O_{|E_q|²}, α_pq = (O_{Re pq} − i·O_{Im pq})/2 and α_qp = α_pq† for p < q
/// (O(E) = Σ_pq E_p*·α_pq·E_q), then α_âb = Σ_pq W_âp·α_pq·W_bq* with W the spherical components' map to the lab axes
/// (E_q = Σ_b W_bq*·E_b). Work: about 3 × 9 × 64 `COMPLEX`.
fn outside(request: &Request, w: &[[C64; 3]; 3]) -> ([[Mat; 3]; 3], Work) {
    let tw = &request.beams[request.trap_beam];
    let form = request.outside_forms.iter().find(|f| f.frequency_index == tw.frequency_index).expect("validated: one form per frequency");
    let ground = |m: &Mat, scale: C64| -> Mat { from_fn(GROUND, GROUND, |i, j| m[(i, j)] * scale) };
    let mut spherical: [[Mat; 3]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| Mat::zeros(GROUND, GROUND)));
    for q in 0..3 {
        spherical[q][q] = ground(&form.matrices[q], C64::ONE);
    }
    for (i, (p, q)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        let mut pq = ground(&form.matrices[3 + 2 * i], C64::real(0.5));
        pq.add_scaled(C64::new(0.0, -0.5), &ground(&form.matrices[4 + 2 * i], C64::ONE));
        spherical[q][p] = pq.adjoint();
        spherical[p][q] = pq;
    }
    let mut cartesian: [[Mat; 3]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| Mat::zeros(GROUND, GROUND)));
    let mut work = Work(0.0);
    for a in 0..3 {
        for b in 0..3 {
            for p in 0..3 {
                for q in 0..3 {
                    work += cartesian[a][b].add_scaled(w[a][p] * w[b][q].conj(), &spherical[p][q]);
                }
            }
        }
    }
    (cartesian, work)
}

/// W(ω) = (ω/c)^{3/2} for the photon frequency ω (rad/µs; c in µm/µs, so ω/c in rad/µm), zero for ω ≤ 0 (spec
/// §2.2). Owner: "光子频率的权重 W(ω)". Precondition: ω finite. Guarantee: W ≥ 0, W = 0 exactly at ω ≤ 0 (a
/// structural zero). The power as x·√x (correctly rounded root, within an ulp or two of x^{3/2}; a node takes one per
/// jump element). Work: `ELEMENTARY` + 1.
pub fn photon_weight(omega: f64) -> f64 {
    if omega > 0.0 {
        let x = omega / SPEED_OF_LIGHT;
        x * x.sqrt()
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Small matrix helpers of the atom's construction (the products and decompositions are motion-core's).

/// The rows × cols matrix of f(i, j).
pub(crate) fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> C64) -> Mat {
    let mut data = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            data.push(f(i, j));
        }
    }
    Mat { rows, cols, data }
}

/// The largest modulus of a matrix's elements.
pub(crate) fn max_abs(m: &Mat) -> f64 {
    m.data.iter().map(|z| z.abs()).fold(0.0, larger)
}

/// Re⟨a, b⟩ in the Frobenius product.
pub(crate) fn real_inner(a: &Mat, b: &Mat) -> f64 {
    a.data.iter().zip(&b.data).map(|(x, y)| (x.conj() * *y).re).sum()
}

/// σ_max of a matrix: the square root of A†A's largest eigenvalue (`eigh`). Zero for an empty matrix.
pub(crate) fn largest_singular(a: &Mat) -> Result<(f64, Work), String> {
    if a.rows == 0 || a.cols == 0 {
        return Ok((0.0, Work(0.0)));
    }
    let (gram, w) = Mat::adjoint_mul(a, a);
    let (eigen, w2) = eigh(&gram).map_err(|e| format!("厄米分解没有收敛（{e:?}）"))?;
    Ok((eigen.values.last().copied().unwrap_or(0.0).max(0.0).sqrt(), w + w2 + Work(DIVISION)))
}

/// The commutator [X, H] with a diagonal H of entries `energies`: X_ij·(E_j − E_i). Work: one `COMPLEX` per element.
pub(crate) fn commute_diagonal(x: &Mat, energies: &[f64]) -> (Mat, Work) {
    (from_fn(x.rows, x.cols, |i, j| x[(i, j)] * (energies[j] - energies[i])), Work(COMPLEX * (x.rows * x.cols) as f64))
}

/// The excited states' lines: per manifold D1, D2 (in that order, those present) its states.
pub(crate) fn lines(states: &[Level]) -> Vec<(Manifold, Vec<usize>)> {
    [Manifold::D1, Manifold::D2]
        .into_iter()
        .map(|line| (line, (GROUND..STATES).filter(|&s| states[s].manifold == line).collect::<Vec<_>>()))
        .filter(|(_, s)| !s.is_empty())
        .collect()
}

#[cfg(test)]
mod tests;
