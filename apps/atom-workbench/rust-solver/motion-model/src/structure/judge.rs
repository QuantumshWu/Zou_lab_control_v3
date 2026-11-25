//! `Structure::of` (spec `12_structure_fold.md` §1–§4): the fold's draft judged once -- the output side's structural
//! zeros on the fixed matrices, the beats a node carries, the exact blocks and the candidate tones.
//!
//! **The output side's zeros** (§2): an item is one coefficient matrix, one (left leg, right leg) pair (a beam pair ×
//! carrier pair) and its lift; its cell (b, a) sums the item's segments over the folded blocks first, then is judged
//! by `zero` against the sum of its terms' moduli Σ|ℓ_bi||R_ij||r_ja| with K = Σ_B d_B² + 2 terms. The fixed matrices'
//! zeros come from the selection rules and R(s)'s blocks, the same for every s ∈ [0, 1]; a cell zero at the three
//! samples s = 0, ½, 1 is a structural zero, one zero at some of them only is not (it cancels at some positions).

use super::{Beat, Frame, Retained, Structure, Term, Tier};
use crate::fold::{resolvent_moduli, zero_scales, Draft, Output, Tweezer};
use crate::structure::{zero, DropBound};
use motion_atom::{Floquet, GROUND};
use motion_core::{Work, C64};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// An item: the output kind with its left leg, and the right leg.
type Item = (u8, usize, usize);

fn item_of(output: Output, right: usize) -> Item {
    match output {
        Output::Pair(l) => (0, l, right),
        Output::Jump(l) => (1, l, right),
        Output::Lift => (2, 0, right),
    }
}

impl Structure {
    /// The structure of the model P on the scene (spec §1–§4). Owner: "四档、块、拍、候选音". Precondition: P holds
    /// every ground state; `tweezer` the scene's full reference, `frame` its floquet frame (`Floquet::choose` on the
    /// reference's energies). Guarantee: the tiers by the one zero judgement; nothing dropped yet (the drop tier is
    /// chosen by `DropBound::choose` once the reach and the selection's A are known). Work: the fixed matrices' zero
    /// judgements and the connected components, counted.
    pub fn of(tweezer: &Tweezer, frame: &Floquet, p: &Retained) -> Result<(Structure, Work), String> {
        if !(0..GROUND).all(|g| p.states.binary_search(&g).is_ok()) || p.states.windows(2).any(|w| w[0] >= w[1]) {
            return Err("a model's P holds every ground state, ascending".into());
        }
        let (mut draft, mut work) = Draft::of(tweezer, frame, p)?;
        let (zeros, w) = judge_zeros(&mut draft)?;
        work += w;
        let plan = &mut draft.plan;
        let n = plan.kept.len();
        let mut tiers: Vec<(Term, Tier)> = Vec::new();
        // The slots the outputs use, and the support of the generator (pairs (b, a) in P).
        let mut used: BTreeSet<usize> = BTreeSet::new();
        used.insert(0);
        let mut linked: BTreeSet<(usize, usize)> = BTreeSet::new();
        // Per channel (fast index, axis): its rows per column, and its slots.
        let mut channel_rows: BTreeMap<([i64; 2], usize), BTreeMap<usize, BTreeSet<usize>>> = BTreeMap::new();
        let mut channel_slots: BTreeMap<([i64; 2], usize), BTreeSet<usize>> = BTreeMap::new();
        for d in &plan.direct {
            let Some(k) = d.slot else { continue };
            used.insert(k);
            if d.channel {
                let axis = draft.legs.channels[d.leg].axis;
                channel_rows.entry((d.fast, axis)).or_default().entry(d.column).or_default().insert(d.row);
                channel_slots.entry((d.fast, axis)).or_default().insert(k);
            } else {
                linked.insert((d.row, d.column));
                tiers.push((Term { row: plan.kept[d.row], column: plan.kept[d.column], beat: k }, Tier::Kept));
            }
        }
        for run in plan.runs.iter().filter(|r| !r.derivative) {
            let cols = run.columns.len();
            for (o, slot) in run.slots.iter().enumerate() {
                let (ri, ci) = (o / cols, o % cols);
                match run.output {
                    Output::Lift => {}
                    Output::Pair(_) => match slot {
                        Some(k) => {
                            used.insert(*k);
                            if let Some(opp) = plan.slots.opposite(*k) {
                                used.insert(opp);
                            }
                            let (b, a) = (run.rows[ri], run.columns[ci]);
                            linked.insert((b, a));
                            tiers.push((Term { row: plan.kept[b], column: plan.kept[a], beat: *k }, Tier::Kept));
                        }
                        None => {}
                    },
                    Output::Jump(li) => {
                        if let Some(k) = slot {
                            used.insert(*k);
                            let axis = draft.legs.channels[li].axis;
                            channel_rows.entry((run.fast[o], axis)).or_default().entry(run.columns[ci]).or_default().insert(run.rows[ri]);
                            channel_slots.entry((run.fast[o], axis)).or_default().insert(*k);
                        }
                    }
                }
            }
            // The folded tier: the right leg's elements into the block.
            if run.output == Output::Lift {
                let blk = &plan.blocks[run.block];
                let r = &draft.legs.hamiltonian[run.right];
                for &a in &run.columns {
                    for &x in &blk.states {
                        if r.matrix[(x, plan.kept[a])] != C64::ZERO {
                            tiers.push((Term { row: x, column: plan.kept[a], beat: usize::MAX }, Tier::Folded));
                        }
                    }
                }
            }
        }
        tiers.extend(zeros.into_iter().map(|t| (t, Tier::Zero)));
        // A channel's decay products land on its slots' differences: register them.
        for slots in channel_slots.values() {
            for &k1 in slots {
                for &k2 in slots {
                    let lab: Vec<i32> = plan.slots.keys[k2].iter().zip(&plan.slots.keys[k1]).map(|(x, y)| x - y).collect();
                    let id = match plan.slots.find(&lab) {
                        Some(id) => id,
                        None => {
                            plan.slots.keys.push(lab);
                            let v = plan.slots.values_of[k2] - plan.slots.values_of[k1];
                            plan.slots.values_of.push(v);
                            plan.slots.keys.len() - 1
                        }
                    };
                    used.insert(id);
                }
            }
        }
        // Decay links: two columns sharing a row of one channel.
        for rows in channel_rows.values() {
            let cols: Vec<(&usize, &BTreeSet<usize>)> = rows.iter().collect();
            for (i, (a, ra)) in cols.iter().enumerate() {
                for (b, rb) in cols.iter().skip(i + 1) {
                    if ra.intersection(rb).next().is_some() {
                        linked.insert((**a, **b));
                    }
                }
            }
        }
        let beats: Vec<Beat> = used.iter().map(|&k| Beat { coordinates: plan.slots.keys[k].clone(), value: plan.slots.values_of[k] }).collect();
        // The tiers' beats as indices into the beats (the registry's ids so far).
        let order: Vec<usize> = used.iter().copied().collect();
        for (term, _) in tiers.iter_mut() {
            if term.beat != usize::MAX {
                term.beat = order.binary_search(&term.beat).unwrap_or(usize::MAX);
            }
        }
        let mut tones: Vec<Beat> = Vec::new();
        for b in beats.iter().skip(1) {
            for c in [b.clone(), Beat { coordinates: b.coordinates.iter().map(|x| -x).collect(), value: -b.value }] {
                if !tones.iter().any(|t| t.coordinates == c.coordinates) {
                    tones.push(c);
                }
            }
        }
        let places: Vec<usize> = (0..n).collect();
        let blocks = crate::fold::components_of(&places, &|i, j| i != j && linked.contains(&(i, j)));
        work += Work((n * n) as f64);
        let structure = Structure {
            tiers,
            blocks,
            beats,
            tones,
            dropped_bound: DropBound::default(),
            frame: Frame { states: frame.states.iter().map(|t| t.iter().map(|&x| i32::try_from(x).expect("a frame coordinate beyond i32")).collect()).collect() },
            draft: Arc::new(draft),
            hbar_over_mass: tweezer.scene().hbar_over_mass(),
        };
        Ok((structure, work))
    }
}

impl Structure {
    /// The structure with the drop tier's choice applied (spec §3): the chosen candidates' beats (each pair ±Ω, from
    /// `DropBound::sup_norms`' list) out of the beats and tones, their terms' tier Dropped, the bound recorded. The
    /// blocks stay (a drop only removes elements, so the blocks still partition P with no element between them).
    pub(crate) fn dropping(&self, candidates: &[(usize, f64)], bound: DropBound) -> Structure {
        let mut dropped: Vec<usize> = Vec::new();
        for &i in &bound.prefix {
            let k = candidates[i].0;
            dropped.push(k);
            let minus: Vec<i32> = self.beats[k].coordinates.iter().map(|x| -x).collect();
            if let Some(o) = self.beats.iter().position(|b| b.coordinates == minus) {
                dropped.push(o);
            }
        }
        let mut s = self.clone();
        for (term, tier) in s.tiers.iter_mut() {
            if dropped.contains(&term.beat) {
                *tier = Tier::Dropped;
            }
        }
        let gone: Vec<Vec<i32>> = dropped.iter().map(|&k| self.beats[k].coordinates.clone()).collect();
        s.beats.retain(|b| !gone.contains(&b.coordinates));
        s.tones.retain(|b| !gone.contains(&b.coordinates));
        s.dropped_bound = bound;
        s
    }
}

/// The output side's structural zeros (module documentation): every run's output whose item cell is zero at the
/// three samples loses its slot. Work: three spectra per block and the scales, counted.
fn judge_zeros(draft: &mut Draft) -> Result<(Vec<Term>, Work), String> {
    let mut work = Work::default();
    let plan = &draft.plan;
    let legs = &draft.legs;
    // Per item and cell (row state, column state): is it zero at every sample so far.
    let mut zero_everywhere: BTreeMap<(Item, usize, usize), bool> = BTreeMap::new();
    let terms: usize = plan.blocks.iter().map(|b| b.states.len() * b.states.len()).sum::<usize>() + 2;
    for s in [0.0, 0.5, 1.0] {
        let (spectra, w) = plan.spectra_at(s)?;
        work += w;
        let (fixed, w) = plan.fixed_from(legs, &spectra, s, None, 1);
        work += w;
        let mut sums: BTreeMap<(Item, usize, usize), (C64, f64)> = BTreeMap::new();
        for (si, run) in plan.runs.iter().enumerate() {
            if run.derivative {
                continue;
            }
            let blk = &plan.blocks[run.block];
            let d = blk.states.len();
            let (sp, _) = &spectra[run.block];
            let r = &legs.hamiltonian[run.right];
            let rows = run.rows.len();
            let left: Vec<f64> = match run.output {
                Output::Lift => (0..rows * d).map(|k| if k / d == k % d { 1.0 } else { 0.0 }).collect(),
                Output::Pair(li) | Output::Jump(li) => {
                    let l = if matches!(run.output, Output::Pair(_)) { &legs.hamiltonian[li] } else { &legs.channels[li] };
                    let mut v = Vec::with_capacity(rows * d);
                    for &b in &run.rows {
                        for &x in &blk.states {
                            v.push(l.matrix[(plan.kept[b], x)].abs());
                        }
                    }
                    v
                }
            };
            let mut rm = Vec::with_capacity(run.columns.len());
            let mut rv = Vec::with_capacity(run.columns.len());
            for &a in &run.columns {
                let (rho, w) = sp.rho(C64::real(plan.z(a, r, s)));
                work += w;
                let (m, w) = resolvent_moduli(&sp.eig.right, &sp.eig.left, &rho);
                work += w;
                rm.push(m);
                rv.push(blk.states.iter().map(|&x| r.matrix[(x, plan.kept[a])].abs()).collect::<Vec<f64>>());
            }
            let (scales, w) = zero_scales(&left, rows, d, &rm, &rv);
            work += w;
            let f = &fixed.matrices[si][0];
            let item = item_of(run.output, run.right);
            let cols = run.columns.len();
            for o in 0..rows * cols {
                let row_state = match run.output {
                    Output::Lift => blk.states[run.rows[o / cols]],
                    _ => plan.kept[run.rows[o / cols]],
                };
                let e = sums.entry((item, row_state, plan.kept[run.columns[o % cols]])).or_insert((C64::ZERO, 0.0));
                e.0 += f[o];
                e.1 += scales[o];
            }
        }
        for (key, (x, scale)) in sums {
            let z = zero(x, scale, terms);
            let e = zero_everywhere.entry(key).or_insert(true);
            *e = *e && z;
        }
    }
    // Mask the zero cells in every run of the item (the derivative runs too).
    let plan = &mut draft.plan;
    let mut zeros = Vec::new();
    for run in plan.runs.iter_mut() {
        let blk_states = plan.blocks[run.block].states.clone();
        let item = item_of(run.output, run.right);
        let cols = run.columns.len();
        for o in 0..run.slots.len() {
            let row_state = match run.output {
                Output::Lift => blk_states[run.rows[o / cols]],
                _ => plan.kept[run.rows[o / cols]],
            };
            let column_state = plan.kept[run.columns[o % cols]];
            if zero_everywhere.get(&(item, row_state, column_state)) == Some(&true) {
                if let (Some(k), Output::Pair(_), false) = (run.slots[o], run.output, run.derivative) {
                    zeros.push(Term { row: row_state, column: column_state, beat: k });
                }
                run.slots[o] = None;
            }
        }
    }
    Ok((zeros, work))
}
