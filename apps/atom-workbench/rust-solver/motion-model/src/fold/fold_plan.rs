//! The fold's plan (spec `12_structure_fold.md` §5.4–§5.10, §9; `13_node.md` §10): the atoms, the folded blocks,
//! the amplitude and leg sums, the families with their span basis, the tables, the segments, the direct terms, the
//! output positions and groups. Made by B5 (`Atoms::of`), B6 (`FoldPlan::blocks`), B8 (`FoldPlan::draft`), cut by
//! B11 (`drop`) and re-formed by B12 (`FoldPlan::reform`); read-only afterwards. The tables' side (`Plan::buy`, the
//! table node, the kernel `sum_terms`) and the point fold read it; neither forms families nor lays segments again.
//!
//! Layouts: every matrix row-major; indices `u32` into the plan's own vectors; a state index is into P (ascending
//! model states) unless it says "model state" (0..32).

use motion_core::larger;
use crate::structure::Beat;
use crate::tables::Reach;
use motion_atom::{Atom, Floquet as Frame, Scene};
use motion_core::{Mat, Vec3, Work, C64};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::atoms::Factor;
use super::Tweezer;
use crate::structure::Retained;

// ---------------------------------------------------------------------------------------------------------------
// B5: atoms (§5.5)
// ---------------------------------------------------------------------------------------------------------------

/// Which atom of the table §5.5 this is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomKind {
    /// Beam l's co-rotating coupling X_l = Σ_q E_lq D_q (key c_l, factor a_l).
    Coupling { beam: u32 },
    /// Its adjoint X_l† (key −c_l, factor a_l*).
    Adjoint { beam: u32 },
    /// The static bare part H0 − Σ_ω O_ω(E_ω(0)) (key 0, factor 1).
    Bare,
    /// The tweezer's intensity part of Doppler power j: j = 0 O_tw(E_tw(0)) + T_0, j ≥ 1 T_j (key 0, factor s,
    /// coefficient δ_tw^j).
    Intensity { power: u32 },
    /// The outside form of two beams of one frequency B(E_l, E_m) (key c_m − c_l, factor a_l*·a_m).
    Outside { left: u32, right: u32 },
    /// The physical emission Λ_â on the spherical axis with the fewest elements (key 0, factor 1).
    Emission { axis: u8 },
    /// The tweezer channel Λ^tw_{â,j} (key c_tw, factor a_tw, coefficient δ_tw^j).
    TweezerChannel { axis: u8, power: u32 },
}

/// One atom: (key, factor, coefficient, fixed sparse matrix) (§5.5). Its value at a point is
/// factor(point) × coefficient(point) × `scale` × matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomTerm {
    pub kind: AtomKind,
    /// The bond key, one component per generator.
    pub key: Vec<i32>,
    /// Index into `Point::factors` (0 is the constant 1).
    pub factor: u32,
    /// Index into `Point::coefficients` (0 is the constant 1; j ≥ 1 the tweezer Doppler power δ_tw^j).
    pub coefficient: u32,
    /// A constant multiplier (1 unless the table says otherwise).
    pub scale: C64,
    /// The fixed matrix, 32 × 32 model states, its nonzero entries (row, column, value), zero tier judged (§2).
    pub matrix: Vec<(u16, u16, C64)>,
    /// fast(key) = (n_φ, n_tw) of the key (`Frame::fast`).
    pub fast: [i64; 2],
}

/// All atoms of one solve, shared by every P (§5.5, §9).
#[derive(Clone, Debug, PartialEq)]
pub struct Atoms {
    pub atoms: Vec<AtomTerm>,
    /// How many factors a point carries (`Point::factors.len()`).
    pub factors: usize,
    /// How many coefficients a point carries (1 + J_tw).
    pub coefficients: usize,
    /// Per factor what it is at a point.
    pub factor_kinds: Vec<Factor>,
    /// Per factor its value at rest at the trap centre (r = 0).
    pub rest: Vec<C64>,
    /// The folded generator's affine parts on the 32 states (§5.4): B = bare + the other forms at r = 0 − (i/2)Γ_phys,
    /// S = the intensity part j = 0 − (i/2)Γ_tw; G₀(s) = B + s·S.
    pub generator: [Mat; 2],
    /// E_s of the request and F_e = ν (rad/µs), for the photon frequencies (`photon_frequency`).
    pub energies: Vec<f64>,
    pub carrier: f64,
    /// The tweezer's co-rotating key (δ_tw = its Doppler shift), its powers' sizes [T, Λ] per j, r_tw and J_tw (B3).
    pub tweezer_key: Vec<i32>,
    pub power_sizes: [Vec<f64>; 2],
    /// The strict truncation's coefficients per power, absolute ([A_j, the channels'], `Tweezer::truncation`).
    pub power_coefficients: [Vec<f64>; 2],
    pub radius: f64,
    /// r = (ħ/m)|k_tw|²/2 (rad/µs), the n_tw = −1 components' booked recoil.
    pub recoil: f64,
    pub terms: usize,
    /// Per emission axis q (−1, 0, +1, the lab map's columns) the second moments ⟨n_a n_b⟩ of its dipole pattern on
    /// the lab axes, (3/8π)(1 − |n·ε_q|²) with ε_q = W[:, q]: ⟨n_a n_b⟩ = (2/5)δ_ab − (1/5)Re(ε_a ε_b*) (the layout's
    /// `patterns`, B10).
    pub patterns: [[[f64; 3]; 3]; 3],
}

impl Atoms {
    /// No atom (a test's hand-made plan).
    pub fn empty() -> Atoms {
        let zero = Mat { rows: 0, cols: 0, data: Vec::new() };
        Atoms { atoms: Vec::new(), factors: 1, coefficients: 1, factor_kinds: vec![Factor::One], rest: vec![C64::ONE], generator: [zero.clone(), zero], energies: Vec::new(), carrier: 0.0, tweezer_key: Vec::new(), power_sizes: [vec![1.0], vec![1.0]], power_coefficients: [vec![0.0], vec![0.0]], radius: 0.0, recoil: 0.0, terms: 1, patterns: [[[0.0; 3]; 3]; 3] }
    }

    /// B5 (§5.5). Precondition: the input side's zero tier judged (§2); `tweezer` with its j ≥ 1 part (B3).
    /// Guarantee: Σ_atoms factor × coefficient × matrix is the whole H and every channel, element by element.
    pub fn of(scene: &Scene, atom: &Atom, tweezer: &Tweezer, frame: &Frame, terms: usize) -> Arc<Atoms> {
        Arc::new(Atoms::build(scene, atom, tweezer, frame, terms))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// B6: folded blocks (§5.4)
// ---------------------------------------------------------------------------------------------------------------

/// One folded block X (§5.4): G₀(s) = B_X + s·S_X, affine by construction.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldBlock {
    /// Its states, model states (0..32), ascending.
    pub states: Vec<usize>,
    /// The fast part s = (n_φ, n_tw) it lies in; Q's blocks have [0, 0] and `of_q` true.
    pub part: [i64; 2],
    pub of_q: bool,
    /// B_X and S_X, d × d row-major.
    pub b: Vec<C64>,
    pub s: Vec<C64>,
}

/// The folded blocks of one P (B6).
#[derive(Clone, Debug, PartialEq)]
pub struct Blocks {
    pub blocks: Vec<FoldBlock>,
    /// K's states (indices into the model basis, ascending) = P.
    pub k: Vec<usize>,
}

// ---------------------------------------------------------------------------------------------------------------
// B8: sums, families, tables, segments, direct terms (§5.6–§5.9)
// ---------------------------------------------------------------------------------------------------------------

/// One amplitude sum z (§5.6): all amplitude atoms of one (block X, class γ = fast(key), group g, K column part s).
#[derive(Clone, Debug, PartialEq)]
pub struct AmplitudeSum {
    pub block: u32,
    /// Its amplitude family zf.
    pub family: u32,
    /// fast(key) of its atoms.
    pub class: [i64; 2],
    /// The lab-frequency group g.
    pub group: u32,
    /// Its K columns, indices into P.
    pub columns: Vec<u32>,
    /// Per column the exact energy z_a(s) = c₀ + s·c₁, c₀ = E_a(0) + f₀, c₁ = e_a (§5.9).
    pub energies: Vec<[f64; 2]>,
    /// Per atom of the family (in the family's atom order) its largest column norm on this sum, n_a (§5.7).
    pub column_norms: Vec<f64>,
    /// The basis vectors U_k on this sum, k < r_zf, each d_X × cols row-major (§5.7).
    pub basis: Vec<Vec<C64>>,
    /// gap_one: min over its columns and the block's eigenvalues at s = 1 of |z₀_a − λ| (§5.7).
    pub gap_one: f64,
}

/// One leg sum w (§5.6): all leg atoms of one (block, class, group, row part, channel).
#[derive(Clone, Debug, PartialEq)]
pub struct LegSum {
    pub block: u32,
    /// Its leg family wf.
    pub family: u32,
    pub class: [i64; 2],
    pub group: u32,
    /// Its K rows, indices into P.
    pub rows: Vec<u32>,
    /// The channel (emission axis index into `FoldPlan::channels`) when it is a jump leg; None for an H leg.
    pub channel: Option<u32>,
    /// The basis vectors L_k on this sum, k < r_wf, each rows × d_X row-major (§5.7).
    pub basis: Vec<Vec<C64>>,
    /// Per basis vector its largest row norm n_k (§5.7).
    pub row_norms: Vec<f64>,
}

/// Amplitude or leg family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FamilyKind {
    Amplitude,
    Leg,
}

/// A family (§5.7): every sum with the same signature, across all blocks, with its span basis.
#[derive(Clone, Debug, PartialEq)]
pub struct Family {
    pub kind: FamilyKind,
    /// Its sums (into `FoldPlan::amplitudes` or `FoldPlan::legs`), in the family's order.
    pub sums: Vec<u32>,
    /// Its atoms (into `Atoms::atoms`), sorted: the signature.
    pub atoms: Vec<u32>,
    /// The rank r_f.
    pub rank: u8,
    /// Per atom its coordinates on the basis, r_f each (same order as `atoms`).
    pub coords: Vec<Vec<C64>>,
    /// Per atom shift_a = f₀ − f_a (rad/µs): its Doppler-free frequency offset from the family's reference (§5.10).
    pub shifts: Vec<f64>,
    /// Per atom its member m (< `members`): the beams of one frequency with their own Doppler (§5.6, §5.10).
    pub member: Vec<u16>,
    pub members: u16,
    /// Per member its key (over the generators): δ_m = −w(key_m) at a point (`Point::members[family]`).
    pub member_keys: Vec<Vec<i32>>,
    /// The family's reference frequency f₀ (rad/µs).
    pub reference: f64,
    /// The share the span dropped (§5.7).
    pub dropped: f64,
}

/// Where a table's output goes (§5.8–§5.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableTarget {
    /// The generator: per element `place` gets ½v and `conjugate_place` ½v̄ (flat node indices).
    Generator,
    /// A jump: per element its index into the node's jump elements.
    Jump,
    /// The lift: per element row·n + col.
    Lift,
}

/// One table t = one slow pair (§5.8).
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub target: TableTarget,
    /// Its leg sum; None is the unit leg (the lift).
    pub leg: Option<u32>,
    pub amplitude: u32,
    pub rows: u32,
    pub cols: u32,
    pub segment: u32,
    /// Its offset in the segment's elements.
    pub offset: u32,
    /// The group its output lies in (H groups or jump groups by `target`; §5.9).
    pub group: u32,
    /// Per element (rows·cols, row-major) the flat node target: for H `place`, for Jump the jump element, for Lift
    /// row·n + col.
    pub place: Vec<u32>,
    /// For H per element the conjugate place; empty otherwise.
    pub conjugate_place: Vec<u32>,
}

/// One segment (wf, zf) across all blocks (§5.8).
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentShape {
    /// The leg family; None is the unit leg.
    pub leg_family: Option<u32>,
    pub amplitude_family: u32,
    pub target: TableTarget,
    /// Its tables, in order.
    pub tables: Vec<u32>,
    pub elements: u32,
    /// ⌈elements/4⌉·4.
    pub padded: u32,
    /// J = 0, leg and amplitude family of one carrier, H: stored as the Hermitian half (§5.8).
    pub hermitian_half: bool,
}

/// One direct output (§5.9): slow H on K×K by key, or a channel by (axis, fast index, key).
#[derive(Clone, Debug, PartialEq)]
pub struct Direct {
    pub target: TableTarget,
    /// The atoms in it (into `Atoms::atoms`) and per atom its coordinates on `basis`.
    pub atoms: Vec<u32>,
    pub coords: Vec<Vec<C64>>,
    /// The basis vectors over the output's structural elements (`places`' order).
    pub basis: Vec<Vec<C64>>,
    /// Per element its flat node target (H: place; Jump: jump element).
    pub places: Vec<u32>,
    /// For H the conjugate places; empty otherwise.
    pub conjugate_places: Vec<u32>,
    pub group: u32,
}

/// One jump element's photon data (§5.10).
#[derive(Clone, Debug, PartialEq)]
pub struct JumpElement {
    /// Row b and column a (model states).
    pub b: u32,
    pub a: u32,
    /// ω_e at rest: f(key) + (E_a + F_a) − (E_b + F_b) + F_e[a ground] (rad/µs).
    pub rest_frequency: f64,
    /// The total keys of the members that reach it (one for a direct element): w̄ = their mean Doppler (§5.10).
    pub keys: Vec<Vec<i32>>,
    /// Its component: the channel's fast index n, the emission axis q, the beat slot relative to the channel's
    /// reference (elements of one component lie one after another).
    pub channel: [i64; 2],
    pub axis: u8,
    pub slot: u32,
    /// w̄ = a·κ + b over those keys (rad/µs; a in rad/µs per 1/µm): [a_x, a_y, a_z, b].
    pub doppler: [f64; 4],
    /// Per key (`keys`' order) its Doppler shift's terms, laid once (`doppler_terms`): `member_spread` evaluates
    /// w_m(κ) from them with `Scene::doppler`'s operations, bit for bit.
    pub members: Vec<Vec<DopplerTerm>>,
}

/// One generator's term of a key's Doppler shift (`Scene::doppler`): c·ħ/m, the generator's wave vector k and ½|k|²;
/// its value at κ is (c·ħ/m)·(k·κ + ½|k|²).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DopplerTerm {
    pub scale: f64,
    pub wave: Vec3,
    pub half: f64,
}

/// A key's Doppler terms (`Scene::doppler`'s, laid once): per nonzero coordinate c on generator g, c·ħ/m, k_g and
/// ½|k_g|², k_g the beam's wave vector (`Beam::wave_vector`, the scene's own; the carrier's zero). Work: none counted
/// (once per model).
pub(crate) fn doppler_terms(scene: &Scene, key: &[i32]) -> Vec<DopplerTerm> {
    let beams = scene.light().field.beams();
    let hm = scene.hbar_over_mass();
    key.iter()
        .enumerate()
        .filter(|(_, &c)| c != 0)
        .map(|(g, &c)| {
            let k: Vec3 = if g < beams.len() { beams[g].wave_vector() } else { [0.0; 3] };
            let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
            DopplerTerm { scale: f64::from(c) * hm, wave: k, half: 0.5 * k2 }
        })
        .collect()
}

/// A key's Doppler shift at κ from its terms, `Scene::doppler`'s operations in its order. Work: 7 per term.
fn doppler_at(terms: &[DopplerTerm], kappa: &Vec3) -> f64 {
    terms
        .iter()
        .map(|t| {
            let k = &t.wave;
            let dot = k[0] * kappa[0] + k[1] * kappa[1] + k[2] * kappa[2];
            t.scale * (dot + t.half)
        })
        .sum()
}

/// ΔG's atoms (spec 12 §7.2 N3, `13_node.md` §3.3), the one implementation the point fold and the table node both read:
/// every atom the folded blocks' denominator G₀ = B + s·S leaves the variation of out -- every outside atom of any key
/// (B holds it at its rest value, ΔG its change x − x_rest) and every tweezer intensity part of Doppler power j ≥ 1
/// (neither B nor S holds it, ΔG its whole δ_tw^j·s·T_j) -- with per block its Frobenius norm there and per state of P
/// its diagonal modulus, |scale| in both. The caller weights each by its own bound on the atom's change.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ResidualAtoms {
    /// The atoms (into `Atoms::atoms`), ascending.
    pub atoms: Vec<usize>,
    /// Per block, per listed atom (in `atoms`' order) |scale|·‖M‖_F on the block.
    pub blocks: Vec<Vec<f64>>,
    /// Per state of P, per listed atom |scale|·|M_aa|.
    pub diagonal: Vec<Vec<f64>>,
}

/// One folded column as the reach's boxes read it (`13_node.md` §3.5; `Reach::boxes`): per amplitude sum and column.
#[derive(Clone, Debug, PartialEq)]
pub struct ReachColumn {
    pub block: u32,
    /// The amplitude sum and the column's index in it (its state `FoldPlan::k[sums.columns[column]]`).
    pub sum: u32,
    pub column: u32,
    /// z_a(s) = z0 + s·slope (rad/µs): E_a(0) + f₀ and e_a.
    pub z0: f64,
    pub slope: f64,
    /// max over the family's members of (ħ/m)·|k_m| (rad/µs per 1/µm): δ_c(κ) ≤ doppler·|κ| + its recoil.
    pub doppler: f64,
    /// The members' recoil (ħ/m)|k_m|²/2 at most (rad/µs).
    pub recoil: f64,
    /// |ΔE_a| over the reach: Σ over the outside atoms of (1 + |x(0)|)·|M_aa| (every |a| ≤ 1).
    pub drift: f64,
    /// |ΔG| over the reach on the block, elementwise (d × d row-major), the same sum.
    pub wobble: Vec<f64>,
    /// |A| of the column over the reach, elementwise on the block (d): Σ_atoms of the sum b_a·|A_a[:, a]|.
    pub x: Vec<f64>,
}

/// The fold's plan of one P (§5.4–§5.10, §9).
#[derive(Clone, Debug, PartialEq)]
pub struct FoldPlan {
    /// The identity the per-thread caches key on (`crate::uid`).
    pub uid: crate::uid::Uid,
    pub atoms: Arc<Atoms>,
    pub blocks: Vec<FoldBlock>,
    /// K = P (model states, ascending).
    pub k: Vec<usize>,
    pub amplitudes: Vec<AmplitudeSum>,
    pub legs: Vec<LegSum>,
    pub families: Vec<Family>,
    pub tables: Vec<Table>,
    pub segments: Vec<SegmentShape>,
    pub directs: Vec<Direct>,
    pub jump_elements: Vec<JumpElement>,
    /// The beats the pairs and directs land on (the rest beat first).
    pub beats: Vec<Beat>,
    /// The emission channels' axes (spherical â index per channel).
    pub channels: Vec<u8>,
    /// The K sideband parts (fast parts s ≠ 0 of K's states), the drop's second-step candidates.
    pub parts: Vec<[i64; 2]>,
    pub h_groups: u32,
    pub jump_groups: u32,
    pub lift_groups: u32,
    /// Per state of P −value(θ_s), the rest slot's diagonal frame term (rad/µs; `13_node.md` §8 D12).
    pub frame_diagonal: Vec<f64>,
    /// n_Q and Q's states (model states, ascending): the lift's rows.
    pub q: Vec<usize>,
    /// max over families and directs of the span's dropped share (§5.7).
    pub dropped: f64,
}

impl FoldPlan {
    /// B6 (§5.4). Precondition: `p` ascending. Guarantee: G₀(s) = B + s·S exactly on every block. Work: integer.
    pub fn blocks(atoms: &Atoms, frame: &Frame, p: &Retained) -> Blocks {
        super::draft::blocks_of(atoms, frame, p)
    }

    /// B8 (§5.6–§5.9): sums, slow pairs only, families with the span basis, segments, directs, positions, groups.
    /// `scene` gives the slots' lab vectors (`Slots::of`).
    pub fn draft(scene: &Scene, atoms: Arc<Atoms>, frame: &Frame, blocks: Blocks, reach: &Reach) -> (Arc<FoldPlan>, Work) {
        let (plan, work) = super::draft::draft_of(scene, atoms, frame, blocks, reach);
        (Arc::new(plan), work)
    }

    /// The folded columns as the reach's boxes read them (`ReachColumn`). Work: none counted (once per model).
    pub fn reach_columns(&self, scene: &Scene) -> Vec<ReachColumn> {
        let atoms = &self.atoms.atoms;
        let bound = |a: usize| -> f64 { atoms[a].scale.abs() * self.atoms.rest[atoms[a].factor as usize].abs().max(1.0) };
        let outside: Vec<usize> = (0..atoms.len()).filter(|&a| matches!(atoms[a].kind, AtomKind::Outside { .. })).collect();
        let entry = |a: usize, i: usize, j: usize| -> C64 { atoms[a].matrix.iter().find(|e| e.0 as usize == i && e.1 as usize == j).map_or(C64::ZERO, |e| e.2) };
        let mut out = Vec::new();
        for (zi, z) in self.amplitudes.iter().enumerate() {
            let blk = &self.blocks[z.block as usize];
            let d = blk.states.len();
            let fam = &self.families[z.family as usize];
            let mut doppler = 0.0_f64;
            let mut recoil = 0.0_f64;
            for key in &fam.member_keys {
                let b = scene.doppler(key, &[0.0; 3]);
                let a: [f64; 3] = std::array::from_fn(|i| {
                    let mut e = [0.0; 3];
                    e[i] = 1.0;
                    scene.doppler(key, &e) - b
                });
                doppler = doppler.max((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt());
                recoil = recoil.max(b.abs());
            }
            let change = |a: usize| 1.0 + self.atoms.rest[atoms[a].factor as usize].abs();
            let wobble: Vec<f64> = (0..d * d).map(|x| outside.iter().map(|&a| change(a) * entry(a, blk.states[x / d], blk.states[x % d]).abs()).sum()).collect();
            for (ci, &col) in z.columns.iter().enumerate() {
                let state = self.k[col as usize];
                let drift: f64 = outside.iter().map(|&a| change(a) * entry(a, state, state).abs()).sum();
                let x: Vec<f64> = blk.states.iter().map(|&r| fam.atoms.iter().map(|&a| bound(a as usize) * entry(a as usize, r, state).abs()).sum()).collect();
                let [z0, slope] = z.energies[ci];
                out.push(ReachColumn { block: z.block, sum: zi as u32, column: ci as u32, z0, slope, doppler, recoil, drift, wobble: wobble.clone(), x });
            }
        }
        out
    }

    /// X of a jump element at κ (§5.10): max over its members' keys of |w_m − w̄|/ω_e, ω_e = rest − w̄; +∞ where
    /// ω_e ≤ 0; w_m from the members' Doppler terms laid at the draft (`JumpElement::members`), bit for bit
    /// `Scene::doppler`'s. Work: per member its terms, twice.
    pub fn member_spread(&self, element: usize, kappa: &Vec3) -> f64 {
        let e = &self.jump_elements[element];
        let (mean, deviation) = self.member_moments(element, kappa);
        let omega = e.rest_frequency - mean;
        if !(omega > 0.0) {
            return f64::INFINITY;
        }
        deviation / omega
    }

    /// The members' mean Doppler w̄ and their largest deviation max_m |w_m − w̄| of a jump element at κ: what
    /// `member_spread` reads; equal for every element of the same members (the point fold takes it once per such set).
    pub(crate) fn member_moments(&self, element: usize, kappa: &Vec3) -> (f64, f64) {
        let e = &self.jump_elements[element];
        let w = |m: &Vec<DopplerTerm>| doppler_at(m, kappa);
        let mean = e.members.iter().map(w).sum::<f64>() / e.members.len().max(1) as f64;
        (mean, e.members.iter().map(|m| (w(m) - mean).abs()).fold(0.0, larger))
    }

    /// X's bound over the reach |κ| ≤ κ_esc, every jump element at once (§5.10; the table node's x_W, once per model):
    /// a member's Doppler is affine in κ, w_m = A_m·κ + B_m (its terms' Σ scale·k and Σ scale·½|k|²), so
    /// |w_m − w̄| ≤ |A_m − Ā|·κ_esc + |B_m − B̄| and ω_e = rest − w̄ ≥ rest − |Ā|·κ_esc − B̄; X ≤ the largest ratio,
    /// +∞ where that ω bound is not positive; its rounding added (γ_n). Work: none counted (once per model).
    pub fn member_spread_bound(&self, kappa_escape: f64) -> f64 {
        let affine = |terms: &Vec<DopplerTerm>| -> (Vec3, f64) {
            let mut a = [0.0; 3];
            let mut b = 0.0;
            for t in terms {
                for i in 0..3 {
                    a[i] += t.scale * t.wave[i];
                }
                b += t.scale * t.half;
            }
            (a, b)
        };
        let norm = |v: Vec3| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let mut most = 0.0f64;
        for e in &self.jump_elements {
            let m = e.members.len().max(1) as f64;
            let parts: Vec<(Vec3, f64)> = e.members.iter().map(affine).collect();
            let mean_a: Vec3 = std::array::from_fn(|i| parts.iter().map(|p| p.0[i]).sum::<f64>() / m);
            let mean_b = parts.iter().map(|p| p.1).sum::<f64>() / m;
            let deviation = parts.iter().map(|(a, b)| norm(std::array::from_fn(|i| a[i] - mean_a[i])) * kappa_escape + (b - mean_b).abs()).fold(0.0, larger);
            let omega = e.rest_frequency - norm(mean_a) * kappa_escape - mean_b;
            if !(omega > 0.0) {
                return f64::INFINITY;
            }
            // The bound's own rounding, as the spread's evaluation rounds (γ_n over the operations of a member's terms).
            let terms = e.members.iter().map(|m| m.len()).max().unwrap_or(0);
            most = most.max(deviation / omega * (1.0 + motion_core::units::rounding(4 * terms + 16)));
        }
        most
    }

    /// ΔG's atoms and their norms (`ResidualAtoms`). Work: none counted (once per model).
    pub fn residual_atoms(&self) -> ResidualAtoms {
        let atoms = &self.atoms.atoms;
        let list: Vec<usize> = (0..atoms.len())
            .filter(|&a| matches!(atoms[a].kind, AtomKind::Outside { .. }) || matches!(atoms[a].kind, AtomKind::Intensity { power } if power >= 1))
            .collect();
        let blocks = self
            .blocks
            .iter()
            .map(|blk| {
                list.iter()
                    .map(|&a| {
                        let f2: f64 = atoms[a].matrix.iter().filter(|(i, j, _)| blk.states.binary_search(&(*i as usize)).is_ok() && blk.states.binary_search(&(*j as usize)).is_ok()).map(|(_, _, v)| v.norm_sqr()).sum();
                        atoms[a].scale.abs() * f2.sqrt()
                    })
                    .collect()
            })
            .collect();
        let diagonal = self
            .k
            .iter()
            .map(|&st| list.iter().map(|&a| atoms[a].scale.abs() * atoms[a].matrix.iter().filter(|(i, j, _)| *i as usize == st && *j as usize == st).map(|(_, _, v)| v.abs()).sum::<f64>()).collect())
            .collect();
        ResidualAtoms { atoms: list, blocks, diagonal }
    }

    /// E = Σ_tables rows·cols·r_w·r_z, the elements per order (§5.8); the unit leg's rank is 1.
    pub fn elements_per_order(&self) -> usize {
        self.tables
            .iter()
            .map(|t| {
                let rz = self.families[self.amplitudes[t.amplitude as usize].family as usize].rank as usize;
                let rw = t.leg.map_or(1, |w| self.families[self.legs[w as usize].family as usize].rank as usize);
                (t.rows * t.cols) as usize * rw * rz
            })
            .sum()
    }

    /// B11's second step and B12 (§3.2, §5.7): the plan without K's sideband parts `gone` -- their blocks, sums,
    /// pairs and segments --, the families' basis and the segments formed again on the kept sums (the draft of the
    /// kept blocks). Work: the draft's.
    pub fn reform(scene: &Scene, atoms: Arc<Atoms>, frame: &Frame, blocks: &Blocks, gone: &[[i64; 2]], reach: &Reach) -> (Arc<FoldPlan>, Work) {
        let mut kept = blocks.clone();
        kept.blocks.retain(|b| b.of_q || !gone.contains(&b.part));
        FoldPlan::draft(scene, atoms, frame, kept, reach)
    }

    /// B11's first step (§3.2): the generator places on the dropped beats' slots (lab vectors `gone`) masked out of
    /// the tables and the direct terms (u32::MAX, skipped by the write); their decay products go with them
    /// (`register_decay_slots`, `compact_slots` and the layout leave no decay pair on a dropped beat). Guarantee: the
    /// masked terms, (row, column) in P and the beat's lab vector, one per element (the conjugate half is the same
    /// term), for the structure's tiers. Work: none counted (once per prefix).
    pub fn mask_beats(&mut self, gone: &[Vec<i32>]) -> Vec<(u32, u32, Vec<i32>)> {
        let n = self.k.len();
        let n2 = n * n;
        let slots: Vec<usize> = self.beats.iter().enumerate().filter(|(_, b)| gone.contains(&b.coordinates)).map(|(i, _)| i).collect();
        let hit = |p: u32| p != u32::MAX && slots.contains(&(p as usize / n2));
        let mut masked = Vec::new();
        let beats = &self.beats;
        let mut note = |p: u32| {
            let (slot, cell) = (p as usize / n2, p as usize % n2);
            masked.push(((cell / n) as u32, (cell % n) as u32, beats[slot].coordinates.clone()));
        };
        for t in self.tables.iter_mut().filter(|t| t.target == TableTarget::Generator) {
            for k in 0..t.place.len() {
                if hit(t.place[k]) || hit(t.conjugate_place[k]) {
                    note(t.place[k]);
                    t.place[k] = u32::MAX;
                }
            }
        }
        for d in self.directs.iter_mut().filter(|d| d.target == TableTarget::Generator) {
            for p in d.places.iter_mut() {
                if hit(*p) {
                    note(*p);
                    *p = u32::MAX;
                }
            }
        }
        masked
    }

    /// Every generator place a node writes (tables' place and conjugate place, the direct terms'), unmasked: flat
    /// value indices slot·n² + b·n + a.
    pub(crate) fn generator_places(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for t in self.tables.iter().filter(|t| t.target == TableTarget::Generator) {
            for k in 0..t.place.len() {
                if t.place[k] != u32::MAX {
                    out.push(t.place[k]);
                    out.push(t.conjugate_place[k]);
                }
            }
        }
        for d in self.directs.iter().filter(|d| d.target == TableTarget::Generator) {
            out.extend(d.places.iter().copied().filter(|&p| p != u32::MAX));
        }
        out
    }

    /// The slot of the lab vector `lab`, registered with value `value` and wave vector `wave` where new (spec §4: slots
    /// by lab vector; a registered slot keeps its own wave, `Beat::wave`).
    pub(crate) fn slot_of_lab(&mut self, lab: Vec<i32>, value: f64, wave: Vec3) -> u32 {
        match self.beats.iter().position(|b| b.coordinates == lab) {
            Some(s) => s as u32,
            None => {
                self.beats.push(Beat { coordinates: lab, value, wave });
                (self.beats.len() - 1) as u32
            }
        }
    }

    /// Per channel (fast index, axis) the slots of its components, ascending.
    fn channel_slots(&self) -> BTreeMap<([i64; 2], u8), BTreeSet<u32>> {
        let mut out: BTreeMap<([i64; 2], u8), BTreeSet<u32>> = BTreeMap::new();
        for e in &self.jump_elements {
            out.entry((e.channel, e.axis)).or_default().insert(e.slot);
        }
        out
    }

    /// The lab vector Ω_r − Ω_l of two slots.
    fn difference(&self, l: u32, r: u32) -> Vec<i32> {
        self.beats[r as usize].coordinates.iter().zip(&self.beats[l as usize].coordinates).map(|(x, y)| x - y).collect()
    }

    /// The decay products' slots (spec §8 `decay_pairs`; `13_node.md` §1: Γ = Σ L†L, its product ℓ_l†ℓ_r of two
    /// components of one channel on Ω_r − Ω_l): each registered where new, none on a dropped beat (`gone`, spec §3:
    /// a dropped beat takes its share of the decay with it). Appends only: no slot is renumbered. Work: none counted.
    pub fn register_decay_slots(&mut self, gone: &[Vec<i32>]) {
        for slots in self.channel_slots().values() {
            for &l in slots {
                for &r in slots {
                    let lab = self.difference(l, r);
                    if gone.contains(&lab) {
                        continue;
                    }
                    let (br, bl) = (&self.beats[r as usize], &self.beats[l as usize]);
                    let value = br.value - bl.value;
                    let wave = std::array::from_fn(|i| br.wave[i] - bl.wave[i]);
                    self.slot_of_lab(lab, value, wave);
                }
            }
        }
    }

    /// The slots a node carries, settled (spec §1, §8): the rest slot, every slot a generator place, a jump component
    /// or a decay product (not on a dropped beat, `gone`) lands on; nothing else. The slots kept in their order (the
    /// rest slot first) and every place and jump slot renumbered. Precondition: `register_decay_slots` done. Work:
    /// none counted (once per model).
    pub fn compact_slots(&mut self, gone: &[Vec<i32>]) {
        let n2 = (self.k.len() * self.k.len()) as u32;
        let mut used = vec![false; self.beats.len()];
        used[0] = true;
        for p in self.generator_places() {
            used[(p / n2) as usize] = true;
        }
        for e in &self.jump_elements {
            used[e.slot as usize] = true;
        }
        for slots in self.channel_slots().values() {
            for &l in slots {
                for &r in slots {
                    let lab = self.difference(l, r);
                    if gone.contains(&lab) {
                        continue;
                    }
                    if let Some(s) = self.beats.iter().position(|b| b.coordinates == lab) {
                        used[s] = true;
                    }
                }
            }
        }
        let mut map = vec![u32::MAX; self.beats.len()];
        let mut beats = Vec::new();
        for (s, b) in self.beats.iter().enumerate() {
            if used[s] {
                map[s] = beats.len() as u32;
                beats.push(b.clone());
            }
        }
        let remap = |p: &mut u32| {
            if *p != u32::MAX {
                *p = map[(*p / n2) as usize] * n2 + *p % n2;
            }
        };
        for t in self.tables.iter_mut().filter(|t| t.target == TableTarget::Generator) {
            for k in 0..t.place.len() {
                if t.place[k] != u32::MAX {
                    remap(&mut t.place[k]);
                    remap(&mut t.conjugate_place[k]);
                }
            }
        }
        for d in self.directs.iter_mut().filter(|d| d.target == TableTarget::Generator) {
            d.places.iter_mut().for_each(remap);
        }
        for e in self.jump_elements.iter_mut() {
            e.slot = map[e.slot as usize];
        }
        self.beats = beats;
    }

    /// The jump elements laid again (the split's parts, spec §6.2): `elements` the new list, `map[e]` the new index of
    /// the old element e; every table's and direct term's jump place renumbered. Work: none counted.
    pub(crate) fn relay_jumps(&mut self, elements: Vec<JumpElement>, map: &[u32]) {
        for t in self.tables.iter_mut().filter(|t| t.target == TableTarget::Jump) {
            t.place.iter_mut().filter(|p| **p != u32::MAX).for_each(|p| *p = map[*p as usize]);
        }
        for d in self.directs.iter_mut().filter(|d| d.target == TableTarget::Jump) {
            d.places.iter_mut().filter(|p| **p != u32::MAX).for_each(|p| *p = map[*p as usize]);
        }
        self.jump_elements = elements;
    }

    /// W_e = W(ω_e) of jump element `element` at `point` (§5.10): ω_e = rest − w̄, w̄ the family's mean member
    /// Doppler; 0 when ω_e ≤ 0. The point fold (§7.2 N7) calls it; the table node (`13_node.md` §8 D10) calls
    /// `photon_weight_of` once per distinct (Doppler, rest frequency) pair.
    pub fn photon_weight_at(&self, element: usize, point: &Point) -> f64 {
        let e = &self.jump_elements[element];
        Self::photon_weight_of(&e.doppler, e.rest_frequency, &point.kappa)
    }

    /// W(rest − w̄(κ)) of one (Doppler, rest frequency) pair at κ: the whole of `photon_weight_at`, so the elements
    /// sharing a pair share its value bit for bit.
    #[inline]
    pub fn photon_weight_of(doppler: &[f64; 4], rest_frequency: f64, kappa: &Vec3) -> f64 {
        let w = doppler[0] * kappa[0] + doppler[1] * kappa[1] + doppler[2] * kappa[2] + doppler[3];
        motion_atom::photon_weight(rest_frequency - w)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// N1: the point (§7.2)
// ---------------------------------------------------------------------------------------------------------------

/// A point's coefficients (§7.2 N1; `13_node.md` §8 D1).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Point {
    pub r: Vec3,
    pub kappa: Vec3,
    pub t: f64,
    /// The tweezer's intensity share s and ∇s.
    pub s: f64,
    pub grad_s: [f64; 3],
    /// Per factor (`AtomTerm::factor`) its value x and ∇x.
    pub factors: Vec<(C64, [C64; 3])>,
    /// Per coefficient (`AtomTerm::coefficient`): 1, δ_tw, δ_tw², … up to j_pt; 0 beyond.
    pub coefficients: Vec<f64>,
    /// Per family its members' δ_m = −w_m (recoil included), rad/µs.
    pub members: Vec<Vec<f64>>,
    /// The tweezer's Doppler shift δ_tw and the point's terms j_pt (§5.2).
    pub tweezer_delta: f64,
    pub tweezer_terms: u32,
}

