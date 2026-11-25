//! `Structure::of` (spec `12_structure_fold.md` §1–§4): the fold's draft judged once -- the output side's structural
//! zeros on the fixed matrices, the beats a node carries, the exact blocks and the candidate tones.
//!
//! **The output side's zeros** (§2), on objects that do not depend on s: R(s)'s blocks are given by the graph of
//! G₀(0) and S together (B and S of the folded block's affine form), connected the same for every s ∈ [0, 1]; a
//! fixed matrix [ℓ·R(s)^{J+1}·r] has (b, a) structurally zero iff no component C of that graph holds both an x with
//! ℓ[b, x] ≠ 0 and a y with r[y, a] ≠ 0 -- the selection rules (the legs' zeros) and the block structure. An item is
//! one coefficient matrix (left leg × right leg: a beam pair × carrier pair, and every order J alike, R^{J+1} having
//! R's blocks); its cell is zero iff it is zero in every folded block's segment of the item. The legs' own zeros are
//! the input side's rule (`fold/reference.rs` `judged`) and, for the fixed matrices the engine makes (the tweezer's
//! unit fold), their algebraic zeros by γ_K·S (`zero`). An element that cancels at some positions only is not a
//! structural zero.

use super::{Beat, Frame, Retained, Structure, Term, Tier};
use crate::fold::{Draft, Output, Tweezer};
use crate::structure::{DropBound, DropCandidate};
use motion_atom::{Floquet, GROUND};
use motion_core::{Work, C64};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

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
            draft: Some(Arc::new(draft)),
            plan: None,
            hbar_over_mass: tweezer.scene().hbar_over_mass(),
        };
        Ok((structure, work))
    }
}

impl Structure {
    /// The structure with the drop tier's choice applied (spec §3): the chosen candidates' beats (each pair ±Ω, from
    /// `DropBound::sup_norms`' list) out of the beats and tones, their terms' tier Dropped, the bound recorded. The
    /// blocks stay (a drop only removes elements, so the blocks still partition P with no element between them).
    pub(crate) fn dropping(&self, candidates: &[(DropCandidate, f64)], bound: DropBound) -> Structure {
        let mut dropped: Vec<usize> = Vec::new();
        let mut parts: Vec<usize> = Vec::new();
        for &i in &bound.prefix {
            let k = match candidates[i].0 {
                DropCandidate::Beat(k) => k,
                DropCandidate::Part(p) => {
                    parts.push(p);
                    continue;
                }
            };
            dropped.push(k);
            let minus: Vec<i32> = self.beats[k].coordinates.iter().map(|x| -x).collect();
            if let Some(o) = self.beats.iter().position(|b| b.coordinates == minus) {
                dropped.push(o);
            }
        }
        let mut s = self.clone();
        if !parts.is_empty() {
            // K's sideband parts left out of the fold: their runs gone, their segments, sources and blocks pruned (no
            // spectrum, no pair products, no bounds made of them).
            let mut draft = self.draft().clone();
            draft.plan.drop_blocks(&parts);
            s.draft = Some(Arc::new(draft));
        }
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

/// The output side's structural zeros (module documentation): every run's output whose cell no component of its
/// block's graph connects loses its slot; the masked pairs' cells listed for the tiers. Work: the components and the
/// supports, counted.
fn judge_zeros(draft: &mut Draft) -> Result<(Vec<Term>, Work), String> {
    let mut work = 0.0;
    let legs = &draft.legs;
    let plan = &mut draft.plan;
    // Per block its graph's component of every local state.
    let mut component: Vec<Vec<usize>> = Vec::with_capacity(plan.blocks.len());
    for (blk, aff) in plan.blocks.iter().zip(&plan.affine) {
        let d = blk.states.len();
        let local: Vec<usize> = (0..d).collect();
        let parts = crate::fold::components_of(&local, &|i, j| i != j && (aff.b[(i, j)] != C64::ZERO || aff.s[(i, j)] != C64::ZERO));
        let mut id = vec![0; d];
        for (c, part) in parts.iter().enumerate() {
            for &i in part {
                id[i] = c;
            }
        }
        component.push(id);
        work += (d * d) as f64;
    }
    let mut zeros = Vec::new();
    for run in plan.runs.iter_mut() {
        let blk = &plan.blocks[run.block];
        let id = &component[run.block];
        let r = &legs.hamiltonian[run.right];
        let cols = run.columns.len();
        // Per column the components its right leg reaches.
        let reach_r: Vec<Vec<usize>> = run.columns.iter().map(|&a| (0..blk.states.len()).filter(|&y| r.matrix[(blk.states[y], plan.kept[a])] != C64::ZERO).map(|y| id[y]).collect()).collect();
        for o in 0..run.slots.len() {
            let (ri, ci) = (o / cols, o % cols);
            let reached = match run.output {
                Output::Lift => reach_r[ci].contains(&id[run.rows[ri]]),
                Output::Pair(li) | Output::Jump(li) => {
                    let l = if matches!(run.output, Output::Pair(_)) { &legs.hamiltonian[li] } else { &legs.channels[li] };
                    let b = plan.kept[run.rows[ri]];
                    (0..blk.states.len()).any(|x| l.matrix[(b, blk.states[x])] != C64::ZERO && reach_r[ci].contains(&id[x]))
                }
            };
            work += blk.states.len() as f64;
            if !reached {
                if let (Some(k), Output::Pair(_), false) = (run.slots[o], run.output, run.derivative) {
                    zeros.push(Term { row: plan.kept[run.rows[ri]], column: plan.kept[run.columns[ci]], beat: k });
                }
                run.slots[o] = None;
            }
        }
    }
    Ok((zeros, Work(work)))
}
