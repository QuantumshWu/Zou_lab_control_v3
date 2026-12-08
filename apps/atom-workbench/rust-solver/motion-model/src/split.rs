//! The split of the ground states into parts (spec `12_structure_fold.md` §6). Owner (`20_ownership.md` §1–§2) of "μ_eff" (`parts_gap`),
//! "拆块的范围认证、κ_split" (`certify`), "拆块的二阶项与缀饰" (`split_into_flat`) and of the judgement "拆不拆（整次运行）"
//! (`certify`).
//!
//! **The groups are grown from the matrix** (the rule of 2026-12-07: the rule sees matrix elements, never the name of
//! a level or of a beat). An element is a generator cell (k, a, c): states a ← c on the slot of beat Ω_k; its
//! denominator is d_a − d_c − Ω_k. Every state of P starts as its own group, at beat offset zero. Every element is
//! asked, and every pair of states at rest (Ω = 0: a pair no element joins still carries a coherence the jumps feed);
//! where its gap on some box of the reach, less the Doppler at the box's κ_max, is not a positive number, it is taken
//! inside (`Groups::join`): its two groups become one, with offsets such that offset_a − offset_c = beat_k, or -- both
//! states already of one group at other offsets -- the chain's net beat joins the group's lattice (`Lattice`). The
//! radii grow with the groups, so the elements are asked again until none joins; joining only brings more joining, so
//! the result is the finest grouping closed under it. An element lies inside a group where its states are of one
//! group and offset_a − offset_c − beat_k is of its lattice; every other element is folded, whatever its beat: the
//! elements between two groups of states (the ground F = 1 and F = 2 on most scenes; a Zeeman-shifted state alone
//! where its shift clears its couplings) and the elements of one group's states on a beat that is apart from them (a
//! turning element far off the group's own frequencies). The number of groups and of folded elements is what comes
//! out. A part (`Split::part`, the step's blocks) is a group's states.
//!
//! **One set of elements between parts, one path.** Everything below reads the fold's plan after the drop (B11, B12)
//! and the structure made from it (`Structure::of_plan`): the parts are numbered once in the exact blocks' order
//! (`Split::part`); the folded generator elements are the plan's generator places that do not lie inside a group
//! (`Split::cells`, made once by `certify`); the decay's between parts are the channel components' products with columns
//! in different parts. A part lies over all of P (the jumps are cut by it, `structure::layout_of_plan`), and the
//! step's blocks are the exact blocks cut by the parts (`Split::blocks`): no other numbering. The certificate, the
//! node's targets (`lay_split`), the layout's cut by part and the step's blocks all read these. The bounds on the
//! reach are the drop's (`structure::CellBounds` on the plan's own boxes, `Reach::boxes`), the one reach bound.
//!
//! **What the split is, and where its error lives** (derivation in `research/FIX_split_unify.md` §9). The split is a
//! model reduction: the parts' generator to second order in the elements between parts (the frame change S, its
//! products and dressings), the rest between parts left out. Its error has one home, the run's model-error reading
//! (motion-solve `model_error.rs`): this model's node, split as here, against the 32-state model's elimination, not
//! split, on the run's own trajectory points. No prior bound is booked beside it. What the split guarantees itself is
//! that the reduction is defined wherever a trajectory can go: the parts' spectra apart on the whole reach, at every
//! momentum the reach allows (the block diagonalisation exists where sep(G_aa, G_bb + Ω) > 0, `rewrite/BLOCKSPLIT.md`
//! theorem 1). Every beat with elements between parts is folded (no choice: the reduction is the whole second order,
//! and what it leaves is read).
//!
//! **When** (§6.1) 【R4 §4】: once at model build, fixed for the run, for all-ground models only (one node per step).
//! On every box [s_lo, s_hi] of the reach and every generator element (k, a, b) between parts:
//! g = min_{s∈box} |d⁰_a − d⁰_b + s·(t_a − t_b) − Ω_k| − ρ̄_a − ρ̄_b, with d⁰ + s·t the rest slot's diagonal from the
//! terms known exactly on the reach (the factor 1 and the tweezer's share s without a Doppler power, `exact`) and ρ̄_a
//! the bound of everything else of H in row a within a's part, on every slot (the rest diagonal's far part and the
//! generator's other cells, the drop's cell bounds): the Gershgorin discs of the parts' H at every time, so g > 0
//! holds the parts' spectra apart by g. The decay is not in ρ̄: a part's generator is G = H − (i/2)Γ with Γ ⪰ 0, so
//! Re x†Gx = x†Hx, and for any Z, Re tr Z†(G_aa Z − Z(G_bb + Ω)) ≥ g‖Z‖² -- sep ≥ g whatever Γ is. Doppler: in the
//! step's frame (motion-step `step.rs`: K_s·v on state s's diagonal, slot k turning at Ω_k − K_k·v) the element's
//! denominator is d_a − d_b − Ω_k + q·v with q = K_a − K_b + K_k, so at κ it moves by at most (ħ/m)|q|κ;
//! κ_split(box) = min over the elements g/((ħ/m)|q|), and the run splits only where κ_split(box) ≥ κ_max(s_hi) with
//! every margin g − (ħ/m)|q|κ_max positive, on every box (the step's domain calls a node beyond κ_split unresolved,
//! `14_step.md` §8). A bound that is not a number never passes. How far the second order is from the model it reduces
//! is the reading's.
//!
//! **On the model's own beats.** The split writes onto the slots the plan already carries and adds none: a product
//! S_k V_k′ is written where Ω_k + Ω_k′ is a slot that is not a dropped beat (no generator term is on a dropped beat),
//! the dressed decay Γ′ on every slot it reaches (`MatrixDecay`); the channels' dressing adds no element at all (it is
//! applied to the state by the channels' readers). What would land elsewhere is part of the reduction, as is the rest
//! of the third order: its error is the reading's, like the rest of the split's -- the one home, no bound beside it.
//! So the step's slots are the model's whether it splits or not.
//!
//! **Per node** (§6.2, `split_into_flat`): S_k,ab = V_k,ab/den + i(v·∇S⁰_k,ab)/den, den = d_a − d_b − Ω_k + q·v,
//! v = (ħ/m)κ the node's velocity, d the node's rest diagonal, ∇S⁰ by the quotient rule (the iṠ term: S moves along
//! the path as the envelope does, at first order in v·∇/den); ½(S_k V_k′ − V_k′ S_k) on Ω_k + Ω_k′ with the product
//! rule's gradient; the elements between parts zeroed; the channels L′ = L(1 − S) kept as L and S (no element of L′
//! is made: the diffusion and the photon apply 1 − S to the state, `Node::split_s`; the diffusion reads L alone where
//! L·S is small by the rule's first step, booked in the node's x_T, `SplitLayout::plain_diffusion`); the decay
//! Γ′ = Σ_c Σ_b (L′_c P_b)†(L′_c P_b) = Σ_b P_b (1 − S)†(Σ_c L_c†L_c)(1 − S) P_b made once by whole matrices
//! (`MatrixDecay`). ∇S is ∇S⁰ (the iṠ term's own gradient is a second
//! derivative of the envelope over den, the next order). The node's deviation is carried through S (a table's or the
//! point fold's error on V and d reaches S over the denominator): x′ = x + the largest error the products and
//! dressings carry, over the sizes its maker read x against (`most`: the table node's before the frame's exact
//! diagonal).

use crate::fold::FoldPlan;
use crate::structure::{exact, CellBounds, Structure};
use crate::tables::{Kinematics, Reach};
use motion_core::{larger, smaller, Vec3, Work};
use std::collections::BTreeMap;

/// One structural element between parts as `parts_gap` takes it (spec §6.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GapElement {
    /// The states a and b (indices into P).
    pub a: usize,
    pub b: usize,
    /// The denominator's least modulus on the box (rad/µs).
    pub denominator: f64,
}

/// μ_eff, the one implementation (spec §6.3; owner "μ_eff"): min over the elements of (denominator − r_a − r_b).
/// Precondition: `radii` per state of P, the bound of everything else of H in its row within its part. Guarantee: the
/// parts' spectra apart when > 0; +∞ without an element; NaN where a number is not one. Work: 3 per element.
pub fn parts_gap(elements: &[GapElement], radii: &[f64]) -> f64 {
    elements.iter().map(|e| e.denominator - radii[e.a] - radii[e.b]).fold(f64::INFINITY, smaller)
}

/// One box of the certificate: its intensities and κ_split (1/µm), which the step's domain reads (`14_step.md` §8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedBox {
    pub s_lo: f64,
    pub s_hi: f64,
    pub kappa_split: f64,
}

/// The split's run record (spec §6.1, §6.4; reader: the result's notes, motion-solve `result::notes`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitRecord {
    /// Why the run does not split (None where it splits).
    pub refused: Option<String>,
    /// The least κ_split/κ_max over the boxes (where certified).
    pub least_ratio: f64,
    /// The beats folded (every beat with elements between parts).
    pub folded: usize,
    /// The parts grown from the matrix, over all of P (reader: the result's notes).
    pub groups: usize,
    /// The folded elements whose two states are of one group: elements on a turning beat (reader: the result's notes).
    pub within: usize,
    /// The temperature deviation the diffusion's undressed channels book at the structure point, where the run's
    /// diffusion reads them so (`SplitLayout::plain_diffusion`; 0 where it reads them dressed; reader: the result's
    /// notes).
    pub diffusion_share: f64,
}

/// The split of a model, fixed for the run (spec §6.1).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Split {
    /// Whether the run splits.
    pub split: bool,
    /// Per exact block of the structure its parts (indices into P), when split.
    pub parts: Vec<Vec<Vec<usize>>>,
    /// Per state of P its part, numbered over every exact block's parts in block order (empty when not split): the one
    /// numbering (the layout's cut, the photons' parts, the step's blocks).
    pub part: Vec<u32>,
    /// The certificate per box of the plan's reach.
    pub certificate: Vec<CertifiedBox>,
    /// The folded elements per slot, (row, column) in P (`certify`; `lay_split` lays them).
    pub(crate) cells: BTreeMap<usize, Vec<(u16, u16)>>,
    /// Per folded element its largest size over the reach's boxes (rad/µs), in `cells`' order (`certify`; read by the
    /// small elements' choice, `small_candidates`).
    pub(crate) sizes: BTreeMap<usize, Vec<f64>>,
    /// The elements outside the groups taken as zero and not folded (`take_small`): zeroed on the node with the folded
    /// ones, their sizes in the drop's Y.
    pub(crate) small: BTreeMap<usize, Vec<(u16, u16)>>,
    /// The groups and the states' beat offsets in them (`certify`).
    pub(crate) groups: Groups,
    pub record: SplitRecord,
    /// The new path's pre-laid targets (spec §6.2; B13), laid by `lay_split`; empty where the run does not split.
    pub layout: SplitLayout,
}

impl Split {
    /// The part of P's state `state`; None when the run does not split (spec §6.1: the node carries no partition, the
    /// model does). Work: none counted.
    pub fn part_of(&self, state: usize) -> Option<u32> {
        if self.split { self.part.get(state).copied() } else { None }
    }

    /// The number of parts over every exact block (0 when the run does not split).
    pub fn part_count(&self) -> usize {
        if self.split { self.parts.iter().map(Vec::len).sum() } else { 0 }
    }

    /// The step's blocks: the parts when split, else the structure's exact blocks (one structure either way).
    pub fn blocks(&self, structure: &Structure) -> Vec<Vec<usize>> {
        if self.split { self.parts.iter().flatten().cloned().collect() } else { structure.blocks.clone() }
    }

    /// The folded elements as candidates to be taken as zero (the rule's first step: a small element is zero, and
    /// booked): each with its Hermitian partner (c, a) on −Ω_k where that is folded too, its Y the sum of their largest
    /// sizes -- a bound on the norm of what is left out, as the drop's Y is -- by Y ascending.
    pub(crate) fn small_candidates(&self, beats: &[crate::structure::Beat]) -> Vec<(Vec<(usize, u16, u16)>, f64)> {
        let minus = |k: usize| beats.iter().position(|b| b.coordinates.iter().zip(&beats[k].coordinates).all(|(x, y)| *x == -*y));
        let mut seen: std::collections::BTreeSet<(usize, u16, u16)> = Default::default();
        let mut out = Vec::new();
        for (&k, list) in &self.cells {
            for (i, &(a, c)) in list.iter().enumerate() {
                if seen.contains(&(k, a, c)) {
                    continue;
                }
                let mut elements = vec![(k, a, c)];
                let mut y = self.sizes[&k][i];
                if let Some(k2) = minus(k).filter(|&k2| (k2, c, a) != (k, a, c)) {
                    if let Some(j) = self.cells.get(&k2).and_then(|l| l.iter().position(|&e| e == (c, a))) {
                        elements.push((k2, c, a));
                        y += self.sizes[&k2][j];
                    }
                }
                seen.extend(elements.iter().copied());
                out.push((elements, y));
            }
        }
        out.sort_by(|x, y| x.1.total_cmp(&y.1));
        out
    }
    /// Takes folded elements as zero: out of `cells` (and `sizes`), into `small`; the record's counts follow.
    pub(crate) fn take_small(&mut self, elements: &[(usize, u16, u16)]) {
        for &(k, a, c) in elements {
            let Some(i) = self.cells.get(&k).and_then(|l| l.iter().position(|&e| e == (a, c))) else { continue };
            self.cells.get_mut(&k).expect("found above").remove(i);
            self.sizes.get_mut(&k).expect("sizes follow cells").remove(i);
            self.small.entry(k).or_default().push((a, c));
            if self.cells[&k].is_empty() {
                self.cells.remove(&k);
                self.sizes.remove(&k);
            }
        }
        self.record.folded = self.cells.len();
        self.record.within = self.cells.values().flatten().filter(|&&(a, c)| self.part[a as usize] == self.part[c as usize]).count();
    }
    pub(crate) fn refused(why: String) -> Split {
        Split { record: SplitRecord { refused: Some(why), ..SplitRecord::default() }, ..Split::default() }
    }
}

/// An integer lattice of beat vectors (the net beats of a group's closed chains of kept elements), its basis in row
/// echelon form with each pivot the gcd of its column over the lattice's vectors that are zero before it.
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Lattice {
    basis: Vec<Vec<i64>>,
}

impl Lattice {
    fn pivot(row: &[i64]) -> usize {
        row.iter().position(|&x| x != 0).expect("a basis row is not zero")
    }
    /// Whether `v` is a vector of the lattice. Work: none counted (integers, once per model).
    pub(crate) fn contains(&self, v: &[i64]) -> bool {
        let mut v = v.to_vec();
        for j in 0..v.len() {
            if v[j] == 0 {
                continue;
            }
            let Some(row) = self.basis.iter().find(|r| Self::pivot(r) == j) else { return false };
            if v[j] % row[j] != 0 {
                return false;
            }
            let q = v[j] / row[j];
            v.iter_mut().zip(row).for_each(|(x, y)| *x -= q * y);
        }
        true
    }
    /// The lattice with `v` added (Euclid's steps on each pivot column, left to right).
    pub(crate) fn add(&mut self, v: &[i64]) {
        let mut v = v.to_vec();
        for j in 0..v.len() {
            if v[j] == 0 {
                continue;
            }
            let Some(r) = self.basis.iter().position(|r| Self::pivot(r) == j) else {
                self.basis.push(v);
                return;
            };
            while v[j] != 0 {
                if v[j].abs() < self.basis[r][j].abs() {
                    std::mem::swap(&mut v, &mut self.basis[r]);
                }
                let q = v[j] / self.basis[r][j];
                v.iter_mut().zip(&self.basis[r]).for_each(|(x, y)| *x -= q * y);
            }
        }
    }
}

/// The groups grown from the matrix (module documentation): per state of P its group and its beat offset within the
/// group -- the element (k, a, c) lies inside a group where a and c are of one group and offset_a − offset_c − beat_k
/// is of the group's lattice (the net beats of its closed chains); every other element joins two groups.
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Groups {
    pub(crate) group: Vec<u32>,
    pub(crate) offset: Vec<Vec<i64>>,
    pub(crate) lattice: BTreeMap<u32, Lattice>,
}

impl Groups {
    /// Every state its own group, at offset zero.
    pub(crate) fn single(states: usize, axes: usize) -> Groups {
        Groups { group: (0..states as u32).collect(), offset: vec![vec![0; axes]; states], lattice: BTreeMap::new() }
    }
    fn chain(&self, a: usize, c: usize, beat: &[i64]) -> Vec<i64> {
        (0..beat.len()).map(|i| self.offset[a][i] - self.offset[c][i] - beat[i]).collect()
    }
    /// Whether the element (a, c) on `beat` lies inside a group.
    pub(crate) fn inside(&self, a: usize, c: usize, beat: &[i64]) -> bool {
        self.group[a] == self.group[c] && {
            let v = self.chain(a, c, beat);
            v.iter().all(|&x| x == 0) || self.lattice.get(&self.group[a]).is_some_and(|l| l.contains(&v))
        }
    }
    /// The element (a, c) on `beat` taken inside: two groups become one (the one's offsets moved so that
    /// offset_a − offset_c = beat), or within one group the chain's net beat joins its lattice.
    pub(crate) fn join(&mut self, a: usize, c: usize, beat: &[i64]) {
        let v = self.chain(a, c, beat);
        let (ga, gc) = (self.group[a], self.group[c]);
        if ga == gc {
            self.lattice.entry(ga).or_default().add(&v);
            return;
        }
        // The larger number's group moves: by −v where it is a's, by +v where it is c's.
        let (keep, gone, sign) = if ga < gc { (ga, gc, 1) } else { (gc, ga, -1) };
        for x in 0..self.group.len() {
            if self.group[x] == gone {
                self.group[x] = keep;
                self.offset[x].iter_mut().zip(&v).for_each(|(o, d)| *o += sign * d);
            }
        }
        if let Some(l) = self.lattice.remove(&gone) {
            let into = self.lattice.entry(keep).or_default();
            l.basis.iter().for_each(|row| into.add(row));
        }
    }
}

/// The least of |α + s·β| over s ∈ [lo, hi]: at the ends, or 0 where the line crosses inside.
fn least_modulus(alpha: f64, beta: f64, lo: f64, hi: f64) -> f64 {
    let at = |s: f64| (alpha + s * beta).abs();
    if beta != 0.0 {
        let s0 = -alpha / beta;
        if s0 > lo && s0 < hi {
            return 0.0;
        }
    }
    smaller(at(lo), at(hi))
}

/// The parts, the reach certificate and κ_split (spec §6.1; owner "拆块的范围认证、κ_split"; judgement "拆不拆（整次运行）"),
/// on the plan after the drop and its structure (module documentation). `state_waves` per state of P its wave vector
/// K_a (rad/µm, `fold::frame_wave`, the step's); `reach` the boxes on the plan's own columns. Guarantee: the groups
/// are the finest grouping whose every element outside a group is apart on every box (module documentation: grown
/// from the matrix, no name of a level or of a beat read); `split` only for an all-ground model with an element
/// outside the groups; the reason otherwise; where it splits, the slots with folded elements (`Split::cells`, all
/// folded). Work: per box the cells' bounds, per sweep the pairs' margins, counted.
pub(crate) fn certify(plan: &FoldPlan, structure: &Structure, state_waves: &[Vec3], kinematics: &Kinematics, reach: &Reach, hbar_over_mass: f64) -> (Split, Vec<usize>, Work) {
    let n = plan.k.len();
    let n2 = n * n;
    if plan.k.iter().any(|&s| s >= motion_atom::GROUND) {
        return (Split::refused("模型含激发态".into()), Vec::new(), Work::default());
    }
    // The rest slot's exact diagonal d⁰ + s·t (P's order).
    let (mut d0, mut slope) = (plan.frame_diagonal.clone(), vec![0.0; n]);
    for dct in plan.directs.iter().filter(|d| d.target == crate::fold::TableTarget::Generator) {
        for &p in &dct.places {
            let p = p as usize;
            if p >= n2 || p / n != p % n {
                continue;
            }
            let a = p / n;
            for &x in dct.atoms.iter().filter(|&&x| exact(plan, x as usize)) {
                let t = &plan.atoms.atoms[x as usize];
                let v = t.matrix.iter().find(|e| e.0 as usize == plan.k[a] && e.1 as usize == plan.k[a]).map_or(0.0, |e| (t.scale * e.2).re);
                match plan.atoms.factor_kinds[t.factor as usize] {
                    crate::fold::Factor::Intensity => slope[a] += v,
                    _ => d0[a] += v,
                }
            }
        }
    }
    let (bounds, mut work) = CellBounds::of(plan, kinematics);
    let on: Vec<crate::structure::BoxBounds> = reach
        .boxes
        .iter()
        .map(|bx| {
            let (b, w) = bounds.on_box(bx);
            work += w;
            b
        })
        .collect();
    let beat = |k: usize| -> Vec<i64> { plan.beats[k].coordinates.iter().map(|&x| x as i64).collect() };
    let beats: Vec<Vec<i64>> = (0..plan.beats.len()).map(beat).collect();
    // The radii ρ̄_a of a grouping on a box: everything else of H in row a inside a's group, on every slot -- the rest
    // diagonal's far part and the generator's cells inside the group (the decay is not in it: module documentation).
    let radii_of = |b: &crate::structure::BoxBounds, groups: &Groups| -> Vec<f64> {
        let mut radius = b.far_diagonal.clone();
        for (k, h) in b.h.iter().enumerate() {
            for a in 0..n {
                radius[a] += (0..n).filter(|&c| !(k == 0 && c == a) && h[a * n + c] != 0.0 && groups.inside(a, c, &beats[k])).map(|c| h[a * n + c]).sum::<f64>();
            }
        }
        radius
    };
    // An element's wave |q| = |K_a − K_c + K_k| (the step's frame) and its gap on a box: the least of its denominator
    // less the two radii.
    let wave = |k: usize, a: usize, c: usize| -> f64 { (0..3).map(|i| (state_waves[a][i] - state_waves[c][i] + plan.beats[k].wave[i]).powi(2)).sum::<f64>().sqrt() };
    let gap = |bi: usize, k: usize, a: usize, c: usize, radius: &[f64]| -> f64 {
        let bx = &reach.boxes[bi];
        let denominator = least_modulus(d0[a] - d0[c] - plan.beats[k].value, slope[a] - slope[c], bx.s_lo, bx.s_hi);
        parts_gap(&[GapElement { a, b: c, denominator }], radius)
    };
    // The elements asked: every generator cell on its slot but the rest diagonal (a turning diagonal cell joins a state
    // to its own copy one beat on), and every pair of states at rest (a pair no element joins still carries a
    // coherence the jumps feed: it is one group unless its energies are apart).
    let places: Vec<(usize, usize, usize)> = {
        let mut every: Vec<(usize, usize, usize)> = plan.generator_places().into_iter().map(|p| (p as usize / n2, (p as usize % n2) / n, p as usize % n)).filter(|&(k, a, c)| !(k == 0 && a == c)).collect();
        every.sort_unstable();
        every.dedup();
        every
    };
    let mut asked = places.clone();
    asked.extend((0..n).flat_map(|a| (a + 1..n).map(move |c| (0, a, c))));
    asked.sort_unstable();
    asked.dedup();
    // The groups, grown from the matrix: every state its own group; an element not apart on some box -- its gap less
    // the Doppler at the box's κ_max not a positive number -- is taken inside (`Groups::join`); the radii grow with the
    // groups, so the elements are asked again until none joins. Joining only brings more joining: the result is the
    // finest grouping closed under it, whatever the order.
    let mut groups = Groups::single(n, beats.first().map_or(0, Vec::len));
    loop {
        let radii: Vec<Vec<f64>> = on.iter().map(|b| radii_of(b, &groups)).collect();
        work += Work((on.len() * plan.beats.len() * n2) as f64);
        let mut joined = false;
        for &(k, a, c) in &asked {
            if groups.inside(a, c, &beats[k]) {
                continue;
            }
            let doppler = hbar_over_mass * wave(k, a, c);
            let apart = (0..on.len()).all(|bi| gap(bi, k, a, c, &radii[bi]) - doppler * reach.boxes[bi].kappa_max > 0.0);
            work += Work((on.len() * 12) as f64);
            if !apart {
                groups.join(a, c, &beats[k]);
                joined = true;
            }
        }
        if !joined {
            break;
        }
    }
    let part = groups.group.clone();
    // Numbered once in the exact blocks' order (a part may lie over several exact blocks: no element joins them, their
    // energies do); each exact block cut by them.
    let mut number: BTreeMap<u32, u32> = BTreeMap::new();
    for &i in structure.blocks.iter().flatten() {
        let next = number.len() as u32;
        number.entry(part[i]).or_insert(next);
    }
    let part: Vec<u32> = part.iter().map(|p| number.get(p).copied().unwrap_or(0)).collect();
    let parts: Vec<Vec<Vec<usize>>> = structure
        .blocks
        .iter()
        .map(|block| {
            let mut by: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
            for &i in block {
                by.entry(part[i]).or_default().push(i);
            }
            by.into_values().collect()
        })
        .collect();
    // The elements folded: every generator cell that does not lie inside a group.
    let mut between: BTreeMap<usize, Vec<(u16, u16)>> = BTreeMap::new();
    for &(k, a, c) in places.iter().filter(|&&(k, a, c)| !groups.inside(a, c, &beats[k])) {
        between.entry(k).or_default().push((a as u16, c as u16));
    }
    if between.is_empty() {
        return (Split::refused("没有分得开的矩阵元".into()), Vec::new(), work);
    }
    let slots: Vec<usize> = between.keys().copied().collect();
    let sizes: BTreeMap<usize, Vec<f64>> = between.iter().map(|(&k, list)| (k, list.iter().map(|&(a, c)| on.iter().map(|b| b.h[k][a as usize * n + c as usize]).fold(0.0, larger)).collect())).collect();
    let cells: Vec<Vec<(u16, u16)>> = between.values().cloned().collect();
    let mut certificate = Vec::with_capacity(reach.boxes.len());
    let mut least_ratio = f64::INFINITY;
    for (bi, bx) in reach.boxes.iter().enumerate() {
        let (lo, hi) = (bx.s_lo, bx.s_hi);
        let radius = radii_of(&on[bi], &groups);
        // The generator elements between groups: κ_split, the momentum their gaps hold to.
        let mut ks = f64::INFINITY;
        let mut positive = true;
        for (&k, list) in slots.iter().zip(&cells) {
            for &(r, c) in list {
                let (a, c) = (r as usize, c as usize);
                let g = gap(bi, k, a, c, &radius);
                let doppler = hbar_over_mass * wave(k, a, c);
                ks = smaller(ks, g / doppler);
                positive &= g - doppler * bx.kappa_max > 0.0;
            }
            work += Work((list.len() * 12) as f64);
        }
        let ratio = ks / bx.kappa_max;
        least_ratio = smaller(least_ratio, ratio);
        if !(ks >= bx.kappa_max) || !positive {
            return (Split::refused(format!("强度盒 [{lo:.3}, {hi:.3}] 上认证不过：κ_split/κ_max = {ratio:.3}")), Vec::new(), work);
        }
        certificate.push(CertifiedBox { s_lo: lo, s_hi: hi, kappa_split: ks });
    }
    let record = SplitRecord { least_ratio, folded: slots.len(), groups: 1 + part.iter().copied().max().unwrap_or(0) as usize, ..SplitRecord::default() };
    let within = between.values().flatten().filter(|&&(a, c)| part[a as usize] == part[c as usize]).count();
    let record = SplitRecord { within, ..record };
    (Split { split: true, parts, part, certificate, record, cells: between, sizes, groups, ..Split::default() }, slots, work)
}

/// The split's pre-laid targets (spec `12_structure_fold.md` §6.2), laid at model build by integer beats (`lay_split`);
/// owned by `Split`, not by the node layout. Every index is the new path's: slots into the node layout's beats, value
/// cells slot·n² + row·n + column, jump elements into the node's flat jumps.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SplitLayout {
    /// The identity the per-thread caches key on (`crate::uid`).
    pub uid: crate::uid::Uid,
    /// Per folded beat k: its slot and P_k, the between-parts cells (row, column) on it, in S's order (S_k's entries lie
    /// one after another, the folded beats in turn).
    pub folded: Vec<(u32, Vec<(u16, u16)>)>,
    /// Per S entry, in S's order, its wave q = K_a − K_b + K_k (rad/µm): the denominator turns by q·v in the step's
    /// frame (module documentation).
    pub waves: Vec<Vec3>,
    /// Per S entry an earlier entry it mirrors, `u32::MAX` where none: S is anti-Hermitian slot against opposite slot
    /// (V Hermitian, the denominator of (−k; b, a) the negative of (k; a, b)'s), so the entry is −conj of that one,
    /// its gradient too.
    pub mirror: Vec<u32>,
    /// ħ/m (µm²/µs): the node's velocity v = (ħ/m)κ.
    pub hbar_over_mass: f64,
    /// Per product (k, k′) of folded beats (indices into `folded`) whose Ω_k + Ω_k′ is a slot of the plan and not a
    /// dropped beat: that slot κ(k, k′).
    pub products: Vec<(u32, u32, u32)>,
    /// The products' terms, ½(S_k V_k′ − V_k′ S_k) element by element: (sum, S entry, V value cell, ±½), a sum per
    /// target made (`product_adds`).
    pub product_terms: Vec<(u32, u32, u32, f64)>,
    /// Where the products' sums go: (target value cell, sum, conjugated). The products are Hermitian -- the target
    /// (−τ; c, a) is the conjugate of (τ; a, c), S anti-Hermitian and V Hermitian slot against opposite slot -- so of
    /// two such targets whose terms mirror each other one sum is made and the other target takes its conjugate.
    pub product_adds: Vec<(u32, u32, bool)>,
    /// The most terms on one product target and on one element of L·S (the deviation's carry bounds a target's sum
    /// by them).
    pub crowd: [u32; 2],
    /// The jump elements S reaches, each once per part it is reached from: the elements of L·S the diffusion sums on
    /// the state where it reads the channels dressed (motion-step `ChannelLayout`'s turned elements).
    pub turned: u32,
    /// The diffusion reads the channels as L, not L(1 − S): the element L·S of size |L||S| is taken as zero there and
    /// booked, the rule's first step (spec 12 §6.1), chosen once for the run by the drop's own measure
    /// (`Model::build`); every node books it in its x_T (`split_into_flat`). The decay, the products and the photon
    /// keep the dressing: there L·S stands at the fold's own order.
    pub plain_diffusion: bool,
    /// Every between-parts generator value cell on every slot, zeroed (values and gradients) after the products.
    pub between: Vec<u32>,
    /// The decay's terms (`MatrixDecay`).
    pub matrix: MatrixDecay,
}

/// The decay of a split node by whole matrices (spec §6.2): the channels are L′ = L·A with A = 1 − S, kept as L and
/// S -- no element of L′ is made on the node; its readers apply A to the state (`Node::split_s`). The decay is
/// Γ′[τ] = Σ_b P_b (A†·G·A)[τ] P_b with G = Σ_c L_c†L_c over every pair of states (the parts' cut comes last), on the
/// beats' lab vectors: G[σ] of the pairs with beat_r − beat_l = σ, N[ρ] = Σ_{σ + k = ρ} G[σ]·A_k,
/// Γ′[τ] = Σ_k A_k†·N[τ + k], τ a slot of the plan. Laid once (`lay_matrix`): only the cells of G and N that reach a
/// target, every index into the node's jump elements, S's entries and the decay's cells.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct MatrixDecay {
    pub g_len: usize,
    pub n_len: usize,
    /// g[cell] += conj(L_l)·L_r as the node's decay pass reads them (`node::flat::decay_runs`): (cell, first pair) per
    /// cell and a last (MAX, pairs), and the pairs (l, r).
    pub g_runs: Vec<(u32, u32)>,
    pub g_pairs: Vec<(u32, u32)>,
    /// g[cell] = conj(g[cell′]): G is Hermitian, G[−σ](r, l) the conjugate of G[σ](l, r); of two such cells that both
    /// reach a target one is summed.
    pub g_mirrors: Vec<(u32, u32)>,
    /// n[cell] += g[cell′].
    pub n_copies: Vec<(u32, u32)>,
    /// n[cell] −= g[cell′]·S[entry].
    pub n_terms: Vec<(u32, u32, u32)>,
    /// decay[cell] += n[cell′].
    pub f_copies: Vec<(u32, u32)>,
    /// decay[cell] −= conj(S[entry])·n[cell′].
    pub f_terms: Vec<(u32, u32, u32)>,
    /// The decay cells written (value cells slot·n² + row·n + column).
    pub targets: Vec<u32>,
    /// decay[cell] = conj(decay[cell′]): Γ′ is Hermitian (G is, whatever S), so of the targets (τ; a′, a) and
    /// (−τ; a, a′) one is made and the other is its conjugate.
    pub mirrors: Vec<(u32, u32)>,
}

/// Lays `MatrixDecay` for the split's S entries `folded` on the plan's jump elements (`part` per state of P its
/// part; `gone` the dropped beats: no target on one). G, N and Γ′ lie on the beats' lab vectors -- G[σ] of the pairs
/// with beat_r − beat_l = σ, N[ρ] = Σ_{σ + k = ρ} G[σ]·A_k, Γ′[τ] = Σ_k A_k†·N[τ + k], τ a slot of the plan; σ and ρ
/// need not be slots (a product through a beat the plan has no slot for is kept where it lands on one). Only the
/// cells of G and N that reach a target are laid. Work: none counted (once per model).
pub(crate) fn lay_matrix(folded: &[(u32, Vec<(u16, u16)>)], part: &[u32], plan: &FoldPlan, gone: &[Vec<i32>]) -> MatrixDecay {
    type Key = (Vec<i32>, usize, usize);
    let n = plan.k.len();
    let n2 = n * n;
    let mut place = vec![usize::MAX; 64];
    for (i, &x) in plan.k.iter().enumerate() {
        place[x] = i;
    }
    let lab = |slot: usize| -> Vec<i32> { plan.beats[slot].coordinates.clone() };
    let add = |a: &[i32], b: &[i32]| -> Vec<i32> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
    let sub = |a: &[i32], b: &[i32]| -> Vec<i32> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
    // S's entries: (lab vector of its beat, row, column).
    let entries: Vec<Key> = folded.iter().flat_map(|(k, cells)| cells.iter().map(|&(r, c)| (lab(*k as usize), r as usize, c as usize))).collect();
    // G's structure: (σ, column of the left, column of the right) → its products.
    let mut g_of: BTreeMap<Key, Vec<(u32, u32)>> = BTreeMap::new();
    for (il, l) in plan.jump_elements.iter().enumerate() {
        for (ir, r) in plan.jump_elements.iter().enumerate() {
            if l.channel == r.channel && l.axis == r.axis && l.b == r.b {
                let sigma = sub(&lab(r.slot as usize), &lab(l.slot as usize));
                g_of.entry((sigma, place[l.a as usize], place[r.a as usize])).or_default().push((il as u32, ir as u32));
            }
        }
    }
    let mut m = MatrixDecay::default();
    let mut g_index: BTreeMap<Key, u32> = BTreeMap::new();
    let mut n_index: BTreeMap<Key, Option<u32>> = BTreeMap::new();
    let g_cell = |key: &Key, g_index: &mut BTreeMap<Key, u32>| -> u32 {
        let next = g_index.len() as u32;
        *g_index.entry(key.clone()).or_insert(next)
    };
    let (mut n_copies, mut n_terms, mut n_count) = (Vec::new(), Vec::new(), 0u32);
    // An N cell (ρ, row, column): its index, none where nothing of G reaches it.
    let mut n_cell = |key: Key, g_index: &mut BTreeMap<Key, u32>| -> Option<u32> {
        if let Some(x) = n_index.get(&key) {
            return *x;
        }
        let (rho, r, a) = &key;
        let mut reached: Vec<(u32, Option<u32>)> = Vec::new();
        if g_of.contains_key(&key) {
            reached.push((g_cell(&key, g_index), None));
        }
        for (e, (k2, c, _)) in entries.iter().enumerate().filter(|(_, x)| x.2 == *a) {
            let gk = (sub(rho, k2), *r, *c);
            if g_of.contains_key(&gk) {
                reached.push((g_cell(&gk, g_index), Some(e as u32)));
            }
        }
        let out = (!reached.is_empty()).then(|| {
            let i = n_count;
            n_count += 1;
            for (g, e) in reached {
                match e {
                    None => n_copies.push((i, g)),
                    Some(e) => n_terms.push((i, g, e)),
                }
            }
            i
        });
        n_index.insert(key, out);
        out
    };
    // The opposite slot of τ where the plan has it and it is no dropped beat: its targets mirror τ's.
    let opposite = |tau: usize| -> Option<usize> {
        let minus: Vec<i32> = lab(tau).iter().map(|x| -x).collect();
        if gone.contains(&minus) {
            return None;
        }
        plan.beats.iter().position(|b| b.coordinates == minus)
    };
    for tau in 0..plan.beats.len() {
        let lt = lab(tau);
        if gone.contains(&lt) {
            continue;
        }
        let other = opposite(tau);
        for a1 in 0..n {
            for a in (0..n).filter(|&a| part[a1] == part[a]) {
                let cell = (tau * n2 + a1 * n + a) as u32;
                let mirror = other.map(|o| (o * n2 + a * n + a1) as u32).filter(|&m| m != cell);
                // The later of two mirrored targets is the earlier one's conjugate (laid with it, below).
                if mirror.is_some_and(|m| m < cell) {
                    continue;
                }
                let mut any = false;
                if let Some(i) = n_cell((lt.clone(), a1, a), &mut g_index) {
                    m.f_copies.push((cell, i));
                    any = true;
                }
                for (e, (k1, r, _)) in entries.iter().enumerate().filter(|(_, x)| x.2 == a1) {
                    if let Some(i) = n_cell((add(&lt, k1), *r, a), &mut g_index) {
                        m.f_terms.push((cell, e as u32, i));
                        any = true;
                    }
                }
                if any {
                    m.targets.push(cell);
                    if let Some(to) = mirror {
                        m.targets.push(to);
                        m.mirrors.push((to, cell));
                    }
                }
            }
        }
    }
    (m.n_copies, m.n_terms, m.n_len, m.g_len) = (n_copies, n_terms, n_count as usize, g_index.len());
    // G's cells summed: of a cell and its mirror (−σ; r, l) the earlier key; the later one is its conjugate.
    let mirror_of = |key: &Key| -> Key { (key.0.iter().map(|x| -x).collect(), key.2, key.1) };
    for (key, &cell) in &g_index {
        let other = mirror_of(key);
        if other < *key {
            if let Some(&from) = g_index.get(&other) {
                m.g_mirrors.push((cell, from));
            }
        }
    }
    let mirrored: std::collections::BTreeSet<u32> = m.g_mirrors.iter().map(|x| x.0).collect();
    let mut products: Vec<(u32, u32, u32)> = g_index.iter().filter(|(_, cell)| !mirrored.contains(cell)).flat_map(|(key, &cell)| g_of[key].iter().map(move |&(l, r)| (cell, l, r))).collect();
    products.sort_unstable();
    for (i, p) in products.iter().enumerate() {
        if m.g_runs.last().is_none_or(|r| r.0 != p.0) {
            m.g_runs.push((p.0, i as u32));
        }
    }
    m.g_runs.push((u32::MAX, products.len() as u32));
    m.g_pairs = products.iter().map(|p| (p.1, p.2)).collect();
    m
}

mod flat;
pub use flat::{lay_split, split_into_flat};

#[cfg(test)]
mod tests;
