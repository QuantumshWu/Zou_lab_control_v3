//! B10: the node layout filled from the structure and the fold's plan (spec `12_structure_fold.md` §8). The type is
//! `node::flat::NodeLayout` (one definition, the node's); this module only builds it. Re-laid per prefix by the drop
//! (B11), final after B12, and once more where the run splits (B13, §6.2).

use super::Structure;
use crate::fold::FoldPlan;
use crate::node::flat::{ClassLayout, ComponentLayout, DecayPair, NodeLayout};
use crate::node::Class;
use std::collections::BTreeSet;

/// What a split run adds to the layout (spec §6.2): per state of P its part (the jump components are cut by their
/// column's part and the decay pairs kept within one part, Γ′_b = Σ_c (L′_c P_b)†(L′_c P_b)), and the value cells
/// the split's products write (cleared with the rest).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayoutSplit<'a> {
    pub parts: &'a [u32],
    pub cells: &'a [u32],
}

/// B10 (§8). Guarantee: every cell a node of this model writes has its place; a node fills numbers only.
#[allow(dead_code)]
pub(crate) fn layout_of(structure: &Structure, plan: &FoldPlan, absorbed: f64) -> NodeLayout {
    layout_of_plan(plan, absorbed, &structure.dropped_bound.beats, None)
}

/// The layout of a plan (§8): its beats as the slots, per channel fast index a photon class (`Class::of` on its
/// elements' rest photon frequencies; `absorbed` its bound) with its components (axis, slot, and with a split the
/// column's part) in the plan's element order, the decay pairs within each channel (class, axis, part) on the slot of
/// Ω_r − Ω_l, none on a dropped beat (`gone`); `clears` the cells a node of it writes: every generator place and its
/// three gradients, the rest slot's diagonal (−θ), the decay products' cells, the split's cells. Precondition: the
/// plan's elements grouped by (channel, axis, slot, part) (`FoldPlan::relay_jumps` where it splits), its decay slots
/// registered (`FoldPlan::register_decay_slots`).
pub(crate) fn layout_of_plan(plan: &FoldPlan, absorbed: f64, gone: &[Vec<i32>], split: Option<LayoutSplit>) -> NodeLayout {
    let n = plan.k.len();
    let n2 = n * n;
    let mut place = vec![u16::MAX; 64];
    for (i, &x) in plan.k.iter().enumerate() {
        place[x] = i as u16;
    }
    let part_of = |a: u32| -> u32 { split.map_or(0, |s| s.parts[place[a as usize] as usize]) };
    let mut classes: Vec<ClassLayout> = Vec::new();
    let mut channels: Vec<[i64; 2]> = Vec::new();
    // Per class and component its part (with a split; 0 without).
    let mut component_parts: Vec<Vec<u32>> = Vec::new();
    for (e, j) in plan.jump_elements.iter().enumerate() {
        let ci = match channels.iter().position(|c| *c == j.channel) {
            Some(c) => c,
            None => {
                channels.push(j.channel);
                let freqs: Vec<f64> = plan.jump_elements.iter().filter(|x| x.channel == j.channel).map(|x| x.rest_frequency).collect();
                let class = Class::of(&freqs, absorbed).unwrap_or_else(|| Class::of(&[1.0], absorbed).expect("a class"));
                classes.push(ClassLayout { class, components: Vec::new() });
                component_parts.push(Vec::new());
                channels.len() - 1
            }
        };
        let part = part_of(j.a);
        let comps = &mut classes[ci].components;
        let new = comps.last().is_none_or(|c| c.axis != j.axis || c.slot != j.slot || component_parts[ci].last() != Some(&part));
        if new {
            comps.push(ComponentLayout { axis: j.axis, slot: j.slot, reference: 0, start: e as u32, end: e as u32, entries: Vec::new() });
            component_parts[ci].push(part);
        }
        let c = comps.last_mut().unwrap();
        c.end = e as u32 + 1;
        c.entries.push((place[j.b as usize], place[j.a as usize]));
    }
    // Decay pairs: ℓ_l†ℓ_r within one channel (class, axis) and one part, on the slot of beat_r − beat_l.
    let mut decay_pairs = Vec::new();
    let mut cells: BTreeSet<u32> = BTreeSet::new();
    for (ci, c) in classes.iter().enumerate() {
        for (li, l) in c.components.iter().enumerate() {
            for (ri, r) in c.components.iter().enumerate() {
                if l.axis != r.axis || component_parts[ci][li] != component_parts[ci][ri] {
                    continue;
                }
                let lab: Vec<i32> = plan.beats[r.slot as usize].coordinates.iter().zip(&plan.beats[l.slot as usize].coordinates).map(|(a, b)| a - b).collect();
                let slot = if gone.contains(&lab) { None } else { plan.beats.iter().position(|b| b.coordinates == lab).map(|s| s as u32) };
                if let Some(s) = slot {
                    for &(bl, al) in &l.entries {
                        for &(br, ar) in &r.entries {
                            if bl == br {
                                cells.insert(s * n2 as u32 + al as u32 * n as u32 + ar as u32);
                            }
                        }
                    }
                }
                decay_pairs.push(DecayPair { left: (ci as u32, li as u32), right: (ci as u32, ri as u32), slot });
            }
        }
    }
    let slots = plan.beats.len();
    // The cells a node writes: values (generator places, −θ on the rest diagonal, decay products, the split's) and the
    // generator places' gradients.
    let mut written: BTreeSet<u32> = plan.generator_places().into_iter().collect();
    if let Some(s) = split {
        written.extend(s.cells.iter().copied());
    }
    let sn2 = (slots * n2) as u32;
    let mut clears: BTreeSet<u32> = BTreeSet::new();
    for &c in &written {
        for i in 0..4 {
            clears.insert(i * sn2 + c);
        }
    }
    clears.extend((0..n as u32).map(|s| s * n as u32 + s));
    clears.extend(cells);
    NodeLayout { n, beats: plan.beats.clone(), classes, jump_len: plan.jump_elements.len(), decay_pairs, n_q: plan.q.len(), patterns: plan.atoms.patterns.to_vec(), clears: clears.into_iter().collect(), uid: Default::default() }
}
