//! B9 `Structure::of_plan` (spec `12_structure_fold.md` §1, §2, §4): the structure read off the fold's plan after the
//! drop (B8, B11, B12). The plan holds the slow pairs only (§5.6) and the input side's zeros judged on its atoms (§2),
//! so nothing is judged again here; the four tiers, the beats a node carries, the exact blocks and the candidate tones
//! follow from what the plan writes:
//! - kept: every generator place the plan writes (tables and direct terms), on its slot;
//! - dropped: the places `FoldPlan::mask_beats` took out, on their dropped beat;
//! - folded: every element an amplitude sum's atoms carry from a K column into its folded block;
//! - the beats: the plan's settled slots (`FoldPlan::compact_slots`: the rest slot, every slot a kept place, a jump
//!   component or a kept decay product lands on);
//! - the exact blocks: P's connected components under the kept generator places off the diagonal (values and
//!   gradients lie on the same places) and the decay products' (two columns of one channel component sharing a row,
//!   not on a dropped beat);
//! - the tones: the beats but the rest one, with their opposites.

use super::{Beat, DropBound, Frame, Structure, Term, Tier};
use crate::fold::FoldPlan;
use motion_atom::Floquet;
use motion_core::Work;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

impl Structure {
    /// B9 (spec §1, §2, §4). Owner: "四档、块、拍、候选音" on the new path. Precondition: `plan` B8's or B12's for P,
    /// its dropped beats masked (`masked`, `FoldPlan::mask_beats`' list) and its slots settled
    /// (`FoldPlan::register_decay_slots`, `compact_slots`); `dropped` the drop's choice (its beats and parts by lab
    /// vector and fast part); `frame` the solve's frame. Guarantee: every structural element in exactly one tier; the
    /// plan held, not rebuilt. Work: the places, the folded elements and the components, counted.
    pub fn of_plan(plan: Arc<FoldPlan>, frame: &Floquet, dropped: DropBound, masked: &[(u32, u32, Vec<i32>)]) -> (Structure, Work) {
        let n = plan.k.len();
        let n2 = n * n;
        let mut work = 0usize;
        let mut tiers: Vec<(Term, Tier)> = Vec::new();
        let mut linked: BTreeSet<(usize, usize)> = BTreeSet::new();
        // Kept: the generator places, one term per (row, column, slot).
        let kept: BTreeSet<u32> = plan.generator_places().into_iter().collect();
        for &p in &kept {
            let (slot, cell) = (p as usize / n2, p as usize % n2);
            let (b, a) = (cell / n, cell % n);
            if b != a {
                linked.insert((b.min(a), b.max(a)));
            }
            tiers.push((Term { row: plan.k[b], column: plan.k[a], beat: slot }, Tier::Kept));
        }
        work += kept.len();
        // Dropped: the masked places, on their beat (an index into the dropped beats).
        for (b, a, lab) in masked {
            let beat = dropped.beats.iter().position(|x| x == lab).unwrap_or(usize::MAX);
            tiers.push((Term { row: plan.k[*b as usize], column: plan.k[*a as usize], beat }, Tier::Dropped));
        }
        // Folded: every element the amplitude sums' atoms carry from a K column into their block.
        let mut folded: BTreeSet<(usize, usize)> = BTreeSet::new();
        for z in &plan.amplitudes {
            let blk = &plan.blocks[z.block as usize];
            let fam = &plan.families[z.family as usize];
            let columns: BTreeSet<usize> = z.columns.iter().map(|&c| plan.k[c as usize]).collect();
            for &a in &fam.atoms {
                for &(i, j, _) in &plan.atoms.atoms[a as usize].matrix {
                    let (i, j) = (i as usize, j as usize);
                    work += 1;
                    if columns.contains(&j) && blk.states.binary_search(&i).is_ok() {
                        folded.insert((i, j));
                    }
                }
            }
        }
        tiers.extend(folded.into_iter().map(|(row, column)| (Term { row, column, beat: usize::MAX }, Tier::Folded)));
        // The decay products' links: per channel component pair (same channel, same axis) on a kept slot, two columns
        // sharing a row.
        let mut components: BTreeMap<([i64; 2], u8, u32), Vec<(u32, u32)>> = BTreeMap::new();
        let mut place = vec![usize::MAX; 64];
        for (i, &x) in plan.k.iter().enumerate() {
            place[x] = i;
        }
        for e in &plan.jump_elements {
            components.entry((e.channel, e.axis, e.slot)).or_default().push((e.b, e.a));
        }
        for ((ch_l, ax_l, sl), l) in &components {
            for ((ch_r, ax_r, sr), r) in &components {
                if ch_l != ch_r || ax_l != ax_r {
                    continue;
                }
                let lab: Vec<i32> = plan.beats[*sr as usize].coordinates.iter().zip(&plan.beats[*sl as usize].coordinates).map(|(x, y)| x - y).collect();
                if dropped.beats.contains(&lab) || !plan.beats.iter().any(|b| b.coordinates == lab) {
                    continue;
                }
                for &(bl, al) in l {
                    for &(br, ar) in r {
                        work += 1;
                        let (al, ar) = (place[al as usize], place[ar as usize]);
                        if bl == br && al != ar {
                            linked.insert((al.min(ar), al.max(ar)));
                        }
                    }
                }
            }
        }
        let states: Vec<usize> = (0..n).collect();
        let blocks = crate::fold::components_of(&states, &|i, j| i != j && linked.contains(&(i.min(j), i.max(j))));
        work += n2;
        let beats: Vec<Beat> = plan.beats.clone();
        let tones = tones_of(&beats);
        let structure = Structure {
            tiers,
            blocks,
            beats,
            tones,
            dropped_bound: dropped,
            frame: Frame { states: frame.states.iter().map(|t| t.iter().map(|&x| i32::try_from(x).expect("a frame coordinate beyond i32")).collect()).collect() },
            draft: None,
            plan: Some(plan),
            hbar_over_mass: 0.0,
        };
        (structure, Work(work as f64))
    }
}

impl Structure {
    /// The beats a node carries set to the layout's slots (spec §1: every slot that enters Ĝ(t) is a beat the step
    /// reads -- its Doppler frame and bandwidth bound index the beats by node slot), the tones with them. Used where
    /// the split opens slots for its products and dressings (B13). Work: none counted.
    pub(crate) fn set_beats(&mut self, beats: &[Beat]) {
        self.beats = beats.to_vec();
        self.tones = tones_of(&self.beats);
    }
}

/// The tones (spec §1): the beats but the rest one, with their opposites.
fn tones_of(beats: &[Beat]) -> Vec<Beat> {
    let mut tones: Vec<Beat> = Vec::new();
    for b in beats.iter().skip(1) {
        for c in [b.clone(), Beat { coordinates: b.coordinates.iter().map(|x| -x).collect(), value: -b.value, wave: b.wave.map(|x| -x) }] {
            if !tones.iter().any(|t| t.coordinates == c.coordinates) {
                tones.push(c);
            }
        }
    }
    tones
}
