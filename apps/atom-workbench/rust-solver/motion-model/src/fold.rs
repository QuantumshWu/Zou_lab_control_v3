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
//!
//! **The point fold and the tables run one kernel** (`13_node.md` §5, `Tabled`): `Rs::point` takes the point's
//! coefficients (`fold/legs.rs`), the exact fixed matrices at its s (`fold/plan.rs`) and the one contraction
//! (`fold/contract.rs`); a table node takes the tables' interpolants of the same fixed matrices. The folded blocks'
//! generators are affine in s by construction, G₀(s) = B + s·S; what the s axis leaves out (the other light's outside
//! forms, the tweezer pair's Doppler dependence) is ΔG, strictly bounded (`fold/bounds.rs`).
//!
//! **Conventions**: a beat slot's value is the rest frequency of its lab vector (`fold/slots.rs`), never with Doppler;
//! the photon frequency's F_e is the carrier generator's value ν, the excited states' frame frequency
//! (`photon_frequency`); the tweezer's focus field goes to the lab axes by the atom's one map (`Atom::lab_map`); the
//! node's `fast_noise` is left None (the step makes the explicit model's K_f at its middle by `riccati`).

mod atoms;
mod bounds;
mod contract;
mod dense;
mod draft;
pub(crate) mod fold_plan;
mod legs;
mod plan;
pub(crate) mod point;
mod reference;
mod slots;
pub(crate) mod spectra;

#[cfg(any(test, feature = "testing"))]
pub(crate) use atoms::dipole_patterns;
pub(crate) use dense::from_fn;
pub(crate) use legs::{Coef, Legs, Point};
pub(crate) use plan::{components as components_of, Output, Plan as DraftPlan};
pub use atoms::Factor;
pub use point::{point_into, FoldScratch};
pub use spectra::SpectralTables;
pub use fold_plan::{
    AmplitudeSum, AtomKind, AtomTerm, Atoms, Blocks, Direct, Family, FamilyKind, FoldBlock, FoldPlan, JumpElement, LegSum,
    Point as FoldPoint, SegmentShape, Table, TableTarget,
};
pub(crate) use slots::Slots;

use crate::node::{Class, LegacyNode as Node};
use crate::structure::{Retained, Structure};
use crate::tables::{Affine, ClassInterpolation, ClassScale, Fixed, FixedSource, ReachColumn, Residual, Segment, Tabled, Terms};
use motion_atom::{Atom, Depths, Floquet, Scene, GROUND, STATES};
use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{Mat, Vec3, Work, C64};
use reference::Unit;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The full reference's fold: all 32 states, the tweezer's sidebands folded at unit amplitude (spec §5.3).
#[derive(Clone, Debug)]
pub struct Tweezer {
    scene: Arc<Scene>,
    atom: Arc<Atom>,
    /// Every ground state's light shift at unit intensity (rad/µs).
    still: Depths,
    /// The unit fold (`fold/reference.rs`).
    pub(crate) unit: Unit,
    /// Σ_â (W ⊙ Λ^{tw}_â)†(W ⊙ Λ^{tw}_â) at unit amplitude and rest (1/µs, 32 × 32): the tweezer channels' decay, times
    /// s in G₀'s intensity part.
    pub(crate) channel_decay: Mat,
    /// F_e = ν, the excited states' frame frequency (rad/µs): the carrier generator's value.
    pub(crate) carrier: f64,
}

/// What the structure fixes of the fold (crate-internal; `Structure` holds it, `Rs::of` reads it): the legs, the plan
/// with its outputs' tiers applied, and the escape momentum of the reach.
#[derive(Clone, Debug)]
pub(crate) struct Draft {
    pub legs: Legs,
    pub plan: DraftPlan,
    /// κ_esc (1/µm), the reach's (`13_node.md` §3).
    pub kappa_escape: f64,
    /// E_s of the request (rad/µs) and F_e = ν, for the photon frequencies.
    pub energies: Vec<f64>,
    pub carrier: f64,
}

/// The one truncation rule (spec 12 §5.2): j_pt = min(J_tw, the least j with |δ|^j·size_j < u·size_0) for both sizes
/// (T and Λ^tw), and the strict remainders after j_pt, absolute in the node's units per unit intensity (the pair) and
/// per unit amplitude (the channels): Δ(j_pt, δ) = |δ|^j_pt·C_j_pt/(1 − |δ|·r_tw), C the coefficients A_j and the
/// channels' (`Unit::coefficients`), plus the recoil's share of the series kept, 2r·r_tw/(1 − (|δ| + 2r)·r_tw) times
/// Σ_{j<j_pt}|δ|^j·C_j + Δ. The node's deviation divides them by its own sizes (s·Δ_T/most, √s·W·Δ_Λ/most and
/// x_tw = r·s·Δ_T; the table node and the point fold alike), the one conversion being here. Work: a few per power.
pub(crate) fn truncation_of(sizes: &[Vec<f64>; 2], coefficients: &[Vec<f64>; 2], radius: f64, recoil: f64, terms: usize, delta: f64) -> (usize, [f64; 2]) {
    let [t, l] = sizes;
    let d = delta.abs();
    let mut j_pt = terms.max(1);
    for j in 1..terms.max(1) {
        if d.powi(j as i32) * t[j] < UNIT_ROUNDOFF * t[0] && d.powi(j as i32) * l[j] < UNIT_ROUNDOFF * l[0] {
            j_pt = j;
            break;
        }
    }
    let denominator = (1.0 - d * radius).max(f64::MIN_POSITIVE);
    // The n_tw = −1 components take −δ where their shift is −δ + 2r (the prototype's, impl-n model/rs.rs l.955–975):
    // the resolvent's relative change at most 2r·r_tw/(1 − (|δ| + 2r)·r_tw), booked with the tails (spec 12 §5.2).
    let recoil_share = if recoil > 0.0 { 2.0 * recoil * radius / (1.0 - (d + 2.0 * recoil) * radius).max(f64::MIN_POSITIVE) } else { 0.0 };
    let bound = |c: &[f64]| -> f64 {
        let tail = if j_pt < c.len() { d.powi(j_pt as i32) * c[j_pt] / denominator } else { 0.0 };
        let kept: f64 = (0..j_pt.min(c.len())).map(|j| d.powi(j as i32) * c[j]).sum();
        tail + recoil_share * (kept + tail)
    };
    (j_pt, [bound(&coefficients[0]), bound(&coefficients[1])])
}

/// The photon frequency of the element b ← a (states of the 32) on a bond of rest frequency f and Doppler shift w
/// (`13_node.md` §1), the one implementation: ω = f − w + (E_a + F_a) − (E_b + F_b) + F_e[a ground], F_s = 0 for a
/// ground state and F_e = ν (the carrier generator's value, the excited states' frame frequency) for an excited one.
pub(crate) fn photon_frequency(energies: &[f64], carrier: f64, b: usize, a: usize, f: f64, w: f64) -> f64 {
    let frame = |s: usize| if s < GROUND { 0.0 } else { carrier };
    let absorbed = if a < GROUND { carrier } else { 0.0 };
    f - w + (energies[a] + frame(a)) - (energies[b] + frame(b)) + absorbed
}

impl Draft {
    /// `photon_frequency` with the draft's energies.
    pub(crate) fn photon(&self, b: usize, a: usize, f: f64, w: f64) -> f64 {
        photon_frequency(&self.energies, self.carrier, b, a, f, w)
    }
}

/// The model's fold of P on the full reference (spec §5.3): the fixed matrices by landing, judged once.
#[derive(Clone, Debug)]
pub struct Rs {
    tweezer: Arc<Tweezer>,
    p: Retained,
    pub(crate) legs: Legs,
    pub(crate) plan: DraftPlan,
    /// E_s of the request (rad/µs), for the photon frequencies.
    pub(crate) energies: Vec<f64>,
    pub(crate) carrier: f64,
    pub(crate) kappa_escape: f64,
    /// The node's beat values, the structure's beats in order (rest first).
    pub(crate) node_beats: Vec<f64>,
    /// Per registered slot its node slot; None where the structure does not carry it (zero or dropped).
    pub(crate) node_slot: Vec<Option<usize>>,
    /// Per node slot its registered slot.
    pub(crate) registry_of: Vec<usize>,
    /// Per node slot the node slot of its opposite beat.
    pub(crate) node_opposite: Vec<Option<usize>>,
    /// The photon classes and per class its channel fast index.
    pub(crate) classes: Vec<Class>,
    pub(crate) class_keys: Vec<[i64; 2]>,
}

impl Tweezer {
    /// The full reference's fold of the scene (spec §5.3). Owner: "折叠". Precondition: a validated scene and its
    /// atom. Guarantee: done once at unit amplitude; the channels on n_tw = +1, one per emission axis. Work: the unit
    /// folds of the co-rotating and counter bonds, the Kramers–Heisenberg term and the outside term (about 3 × 9 × 64
    /// `COMPLEX`), counted.
    pub fn of(scene: Arc<Scene>, atom: Arc<Atom>) -> Result<(Tweezer, Work), String> {
        let (unit, mut work) = Unit::of(&scene, &atom)?;
        let still = unit.still();
        let carrier_key: Vec<i32> = (0..scene.generators()).map(|g| (g + 1 == scene.generators()) as i32).collect();
        let carrier = scene.frequency(&carrier_key);
        // The tweezer channels' decay at rest: W at each element's photon frequency f_tw + E_a − E_b + F_e.
        let f_co = scene.frequency(&unit.co_key);
        let weighted: [Mat; 3] = std::array::from_fn(|a| {
            from_fn(STATES, STATES, |b, c| {
                let x = unit.channels[a][(b, c)];
                if x == C64::ZERO {
                    return C64::ZERO;
                }
                x * motion_atom::photon_weight(f_co + atom.energies[c] - atom.energies[b] + carrier)
            })
        });
        let (channel_decay, w) = reference::decay_of(&weighted);
        work += w;
        Ok((Tweezer { scene, atom, still, unit, channel_decay, carrier }, work))
    }
    /// Every ground state's light shift at unit intensity (spec §5.3; owner "`Tweezer::still`"), read by
    /// `Scene::trap_potential` (`11_atom_scene.md` §4.2). Work: none counted.
    pub fn still(&self) -> Depths {
        self.still
    }
    /// The reference's static energy of every state at the focus, E_s + Re T_ss (rad/µs): what `Floquet::choose`
    /// chooses the frame on.
    pub(crate) fn energies(&self) -> Vec<f64> {
        (0..STATES).map(|s| self.atom.energies[s] + self.unit.pair[(s, s)].re).collect()
    }
    /// T_j, j < J_tw: the tweezer pair's Doppler powers at unit intensity (spec §5.2, B3).
    pub(crate) fn pair_powers(&self, terms: usize) -> Vec<Mat> {
        let mut out = vec![self.unit.pair.clone()];
        out.extend(self.unit.pair_powers.iter().take(terms.saturating_sub(1)).cloned());
        out
    }
    /// Λ^tw_{â,j}, j < J_tw, per axis (spec §5.2, B3).
    pub(crate) fn channel_powers(&self, terms: usize) -> Vec<[Mat; 3]> {
        let mut out = vec![self.unit.channels.clone()];
        out.extend(self.unit.channel_powers.iter().take(terms.saturating_sub(1)).cloned());
        out
    }
    /// The size of T_j and of Λ^tw_j (Frobenius, the three axes together), j < POWERS.
    pub(crate) fn sizes(&self) -> (Vec<f64>, Vec<f64>) {
        let fro = |m: &Mat| m.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let mut t = vec![fro(&self.unit.pair)];
        t.extend(self.unit.pair_powers.iter().map(fro));
        let three = |c: &[Mat; 3]| c.iter().map(|m| fro(m).powi(2)).sum::<f64>().sqrt();
        let mut l = vec![three(&self.unit.channels)];
        l.extend(self.unit.channel_powers.iter().map(three));
        (t, l)
    }
    /// B3 (spec §5.2): J_tw, the least J with Δ_T(J, δ_max) ≤ u·A_0 and Δ_Λ(J, δ_max) ≤ u·(Λ's J = 0 size),
    /// Δ(J, δ) = |δ|^J·A_J/(1 − |δ|·r_tw). Err where δ_max·r_tw ≥ 1 or no J below POWERS suffices.
    pub fn powers(&self, delta_max: f64) -> Result<usize, String> {
        let r = self.unit.radius;
        if !(delta_max * r < 1.0) {
            return Err(format!("the tweezer's Doppler series does not converge: δ_max·r_tw = {}", delta_max * r));
        }
        let (t, l) = self.sizes();
        for j in 1..t.len() {
            let tail = |a: &[f64]| delta_max.powi(j as i32) * a[j] / (1.0 - delta_max * r);
            if tail(&t) <= UNIT_ROUNDOFF * t[0] && tail(&l) <= UNIT_ROUNDOFF * l[0].max(f64::MIN_POSITIVE) {
                return Ok(j);
            }
        }
        Err(format!("the tweezer's Doppler series needs more than {} powers at δ_max = {delta_max} rad/µs", t.len()))
    }
    /// The point's terms j_pt = min(J_tw, the least j with |δ|^j·size_j < u·size_0) and the truncation [Δ_T, Δ_Λ]
    /// after them (spec §5.2, N8; the table node reads the same): absolute, the bound on the pair's remainder per unit
    /// intensity and on each channel element's per unit amplitude, in the node's units (rad/µs; √(1/µs)), the recoil's
    /// share included (`truncation_of`). The node divides by its own sizes; no other conversion.
    pub fn truncation(&self, terms: usize, delta: f64) -> (usize, [f64; 2]) {
        let (t, l) = self.sizes();
        truncation_of(&[t, l], &self.unit.coefficients, self.unit.radius, self.recoil(), terms, delta)
    }
    /// The strict truncation's coefficients per power, [A_j, the channels'] (`Unit::coefficients`).
    pub(crate) fn truncation_coefficients(&self) -> [Vec<f64>; 2] {
        self.unit.coefficients.clone()
    }
    /// r = (ħ/m)|k_tw|²/2, the co-rotating key's Doppler at rest (rad/µs).
    pub(crate) fn recoil(&self) -> f64 {
        let n = self.scene.generators();
        let mut key = self.unit.co_key.clone();
        key.resize(n, 0);
        self.scene.doppler(&key, &[0.0; 3]).abs()
    }
    /// r_tw (µs/rad).
    pub(crate) fn radius(&self) -> f64 {
        self.unit.radius
    }
    pub(crate) fn scene(&self) -> &Arc<Scene> {
        &self.scene
    }
    pub(crate) fn atom(&self) -> &Arc<Atom> {
        &self.atom
    }
}

impl Draft {
    /// The fold's draft of P (crate-internal; `Structure::of` judges it): the legs, the affine generators and the plan
    /// with every slot registered, κ_esc from the scene's loss energy. Work: counted.
    pub(crate) fn of(tweezer: &Tweezer, frame: &Floquet, p: &Retained) -> Result<(Draft, Work), String> {
        let scene = &tweezer.scene;
        let (legs, mut work) = Legs::of(scene, &tweezer.atom, &tweezer.unit, frame);
        let (b, s) = plan::generators(&legs, &tweezer.unit.decay, &tweezer.channel_decay);
        let plan = DraftPlan::draft(&legs, frame, &p.states, &b, &s, Slots::of(scene, frame));
        // κ_esc: the largest over the pure ground states of √(2(escape − V(0))/(ħ/m)) at the focus, the brightest point.
        let mut kappa_escape = 0.0_f64;
        for g in 0..GROUND {
            let mut pop = [0.0; GROUND];
            pop[g] = 1.0;
            let (loss, w) = scene.loss_energy(&tweezer.still, &[0.0; 3], &[0.0; 3], &pop);
            work += w;
            let depth = (loss.escape - loss.energy).max(0.0);
            kappa_escape = kappa_escape.max((2.0 * depth / scene.hbar_over_mass()).sqrt());
        }
        Ok((Draft { legs, plan, kappa_escape, energies: tweezer.atom.energies.clone(), carrier: tweezer.carrier }, work))
    }
}

impl Rs {
    /// The model's fold of P on the full reference with the structure's tiers (spec §5.3–§5.4). Owner: "折叠".
    /// Precondition: `structure` is P's. Guarantee: the fixed matrices by landing, every element judged once by
    /// `structure::zero`; the node carries the structure's beats alone. Work: the photon classes' frequencies,
    /// counted.
    pub fn of(tweezer: Arc<Tweezer>, structure: &Structure, p: &Retained) -> Result<(Rs, Work), String> {
        let draft = structure.draft();
        if draft.plan.kept != p.states {
            return Err("the structure is not this P's".into());
        }
        let plan = draft.plan.clone();
        let node_beats: Vec<f64> = structure.beats.iter().map(|b| b.value).collect();
        let mut node_slot = vec![None; plan.slots.keys.len()];
        let mut registry_of = Vec::with_capacity(structure.beats.len());
        for (k, beat) in structure.beats.iter().enumerate() {
            let id = plan.slots.find(&beat.coordinates).ok_or("a structure beat the plan does not hold")?;
            node_slot[id] = Some(k);
            registry_of.push(id);
        }
        let node_opposite: Vec<Option<usize>> = registry_of.iter().map(|&id| plan.slots.opposite(id).and_then(|o| node_slot[o])).collect();
        let mut rs = Rs {
            energies: tweezer.atom.energies.clone(),
            carrier: tweezer.carrier,
            tweezer,
            p: p.clone(),
            legs: draft.legs.clone(),
            plan,
            kappa_escape: draft.kappa_escape,
            node_beats,
            node_slot,
            registry_of,
            node_opposite,
            classes: Vec::new(),
            class_keys: Vec::new(),
        };
        let work = rs.make_classes();
        Ok((rs, work))
    }

    /// The photon classes (`13_node.md` §1): one per channel fast index the model's jumps carry, its elements' photon
    /// frequencies at rest, `Class::of`; the absorbed bound the largest wave number of the beams its folded elements
    /// absorb (the tweezer's for the tweezer channels). A fast index whose every element has ω ≤ 0 has no class
    /// (W = 0). Work: one photon frequency per element.
    fn make_classes(&mut self) -> Work {
        let beams = self.tweezer.scene.light().field.beams();
        let ktw = beams[self.legs.tw].wave_number;
        let mut by: BTreeMap<[i64; 2], (Vec<f64>, f64)> = BTreeMap::new();
        let mut count = 0usize;
        for d in self.plan.direct.iter().filter(|d| d.channel) {
            if d.slot.and_then(|k| self.node_slot[k]).is_none() {
                continue;
            }
            let l = &self.legs.channels[d.leg];
            let (sb, sa) = (self.plan.kept[d.row], self.plan.kept[d.column]);
            let omega = self.photon(sb, sa, l.frequency, 0.0);
            let e = by.entry(d.fast).or_insert((Vec::new(), 0.0));
            e.0.push(omega);
            if l.coef == Coef::Tweezer {
                e.1 = e.1.max(ktw);
            }
            count += 1;
        }
        for run in self.plan.runs.iter().filter(|r| !r.derivative) {
            let Output::Jump(li) = run.output else { continue };
            let l = &self.legs.channels[li];
            let r = &self.legs.hamiltonian[run.right];
            let k_r = match r.coef {
                Coef::Field { family, .. } | Coef::FieldConj { family, .. } => self.legs.families[family].beams.iter().map(|&b| beams[b].wave_number).fold(0.0, f64::max),
                _ => 0.0,
            };
            let k_l = if l.coef == Coef::Tweezer { ktw } else { 0.0 };
            let cols = run.columns.len();
            for (o, slot) in run.slots.iter().enumerate() {
                if slot.and_then(|k| self.node_slot[k]).is_none() {
                    continue;
                }
                let (b, a) = (run.rows[o / cols], run.columns[o % cols]);
                let omega = self.photon(self.plan.kept[b], self.plan.kept[a], l.frequency + r.frequency, 0.0);
                let e = by.entry(run.fast[o]).or_insert((Vec::new(), 0.0));
                e.0.push(omega);
                e.1 = e.1.max(k_r + k_l);
                count += 1;
            }
        }
        for (key, (freqs, absorbed)) in by {
            if let Some(c) = Class::of(&freqs, absorbed) {
                self.classes.push(c);
                self.class_keys.push(key);
            }
        }
        Work(6.0 * count as f64)
    }

    /// The class of a channel fast index, if it has one.
    pub(crate) fn class_of(&self, n: [i64; 2]) -> Option<usize> {
        self.class_keys.iter().position(|k| *k == n)
    }

    /// The fold at one point (r, κ, t) (spec §5.1, §5.4; `13_node.md` §5): the exact point value of what the tables
    /// list, its folded blocks' generator the point's own (the affine one with ΔG, the columns' energies with ΔE), in
    /// the same contraction as the tables'. Its gradient is the exact derivative: the generator's ∇s·(S − e) and its own
    /// ∇ΔG − ∇ΔE inside the resolvent (`Plan::fixed_inner`). Owner: "折叠（H_eff、通道、梯度）".
    /// Precondition: r, κ finite. Guarantee: the node of the formula above,
    /// every column at its own frequency with each beam's own Doppler shift, one resolvent per family member (no
    /// series); its deviation zero. Work: the coefficients, the folded blocks' spectra and the
    /// contractions, counted (the node's `work`).
    pub(crate) fn point(&self, r: &Vec3, kappa: &Vec3, t: f64) -> Result<(Node, Work), String> {
        let (point, mut work) = Point::of(&self.tweezer.scene, &self.legs, r, kappa, t)?;
        let s = point.s.clamp(0.0, 1.0);
        // The exact generator at the point: the affine one with ΔG, the columns' energies with its diagonal.
        let (delta, w) = self.legs.delta_g(&point);
        work += w;
        let shift: Vec<f64> = (0..STATES).map(|x| delta[(x, x)].re).collect();
        let (spectra, w) = self.plan.spectra_with(s, Some(&delta))?;
        work += w;
        // Every column at its own frequency, each family member's Doppler shift in it: one resolvent per member, no
        // series (the prototype's point fold, impl-n `model/rs.rs` # The frequencies); the term t of a right leg is its
        // member t (z_a − shift_t, the shift w for a beam's coupling and −w for its adjoint).
        let offsets: Vec<Vec<f64>> = self
            .legs
            .hamiltonian
            .iter()
            .map(|l| match l.coef {
                Coef::Field { family, .. } => point.members[family].iter().map(|m| -m.2).collect(),
                Coef::FieldConj { family, .. } => point.members[family].iter().map(|m| m.2).collect(),
                _ => vec![0.0],
            })
            .collect();
        let count = offsets.iter().map(|o| o.len()).max().unwrap_or(1).max(1);
        let terms = Terms { rate: count, friction: count };
        // The folded blocks' own position dependence beyond s, ∂_iΔG and ∂_iΔE, in the eigenbases; an axis whose ∂ΔG is
        // one scalar on every state cancels its ∂ΔE exactly and is left out.
        let (dg, w) = self.legs.delta_g_gradient(&point);
        work += w;
        let mut inner: Vec<(Vec<Mat>, Vec<f64>)> = Vec::with_capacity(3);
        for d in &dg {
            let c = d[(0, 0)];
            let scalar = (0..STATES).all(|i| (0..STATES).all(|j| d[(i, j)] == if i == j { c } else { C64::ZERO }));
            if scalar {
                inner.push((Vec::new(), Vec::new()));
                continue;
            }
            let mut hats = Vec::with_capacity(spectra.len());
            for (blk, (sp, _)) in self.plan.blocks.iter().zip(&spectra) {
                let (a, _) = dense::sub(d, &blk.states, &blk.states);
                let (wa, w1) = Mat::mul(&sp.eig.left, &a);
                let (hat, w2) = Mat::mul(&wa, &sp.eig.right);
                work += w1 + w2;
                hats.push(hat);
            }
            inner.push((hats, (0..STATES).map(|x| d[(x, x)].re).collect()));
        }
        let inner: [(Vec<Mat>, Vec<f64>); 3] = inner.try_into().map_err(|_| "three axes")?;
        // Values, slopes and the inner terms in one pass over the columns.
        let (exact, w) = self.plan.fixed_general(&self.legs, &spectra, s, Some(&shift), Some(&inner), count, Some(&offsets));
        work += w;
        let mut node = self.contract_with(&point, &exact.fixed, terms, Some(&exact.inner), true)?;
        node.work += work;
        let total = node.work;
        Ok((node, total))
    }

    /// The tweezer fold this model folds on.
    pub(crate) fn tweezer(&self) -> &Arc<Tweezer> {
        &self.tweezer
    }

    /// P.
    pub(crate) fn retained(&self) -> &Retained {
        &self.p
    }
}

impl Tabled for Rs {
    type Point = Point;

    fn blocks(&self) -> &[Affine] {
        &self.plan.affine
    }
    fn segments(&self) -> &[Segment] {
        &self.plan.segments
    }
    fn fixed_at(&self, s: f64, terms: usize) -> Result<(Fixed, Work), String> {
        self.plan.fixed_at(&self.legs, s, terms)
    }
    fn point(&self, r: &Vec3, kappa: &Vec3, t: f64) -> Result<(Point, Work), String> {
        Point::of(&self.tweezer.scene, &self.legs, r, kappa, t)
    }
    fn intensity(&self, point: &Point) -> f64 {
        point.s
    }
    fn largest_offset(&self, point: &Point) -> f64 {
        point.largest_offset
    }
    fn scales(&self, point: &Point, fixed: &dyn FixedSource) -> (Vec<ClassScale>, Work) {
        self.class_scales(point, fixed)
    }
    fn contract(&self, point: &Point, fixed: &dyn FixedSource, terms: Terms) -> Result<Node, String> {
        self.contract_node(point, fixed, terms)
    }
    fn residual(&self, s_lo: f64, s_hi: f64) -> (Residual, Work) {
        self.residual_bounds(s_lo, s_hi)
    }
    fn reach_columns(&self) -> (Vec<ReachColumn>, usize) {
        self.columns_of_reach()
    }
    fn legs(&self, segment: usize) -> Option<(&Mat, &Mat)> {
        let src = &self.plan.sources[segment];
        Some((&src.left, &src.right_columns))
    }
    fn interpolated(&self, point: &Point, bounds: &[Vec<[f64; 2]>], terms: Terms) -> Option<(Vec<ClassInterpolation>, Work)> {
        Some(self.class_interpolations(point, bounds, terms))
    }
    fn dropped(&self) -> f64 {
        // The segments are the pair products of the physical rank: the legs are the irreducible operators (a carrier's
        // dipole components, the emission axes, the forms' components), no span is cut (PLAN_FINAL l.43).
        0.0
    }
    fn directions(&self) -> Vec<Vec3> {
        self.tweezer
            .scene
            .light()
            .field
            .beams()
            .iter()
            .map(|b| {
                let norm = (b.direction[0].powi(2) + b.direction[1].powi(2) + b.direction[2].powi(2)).sqrt();
                b.direction.map(|x| x / norm)
            })
            .collect()
    }
}

#[cfg(test)]
pub(crate) mod tests;
