//! B10: the node layout filled from the structure and the fold's plan (spec `12_structure_fold.md` §8). The type is
//! `node::flat::NodeLayout` (one definition, the node's); this module only builds it. Re-laid per prefix by the drop
//! (B11), final after B12.

use super::Structure;
use crate::fold::FoldPlan;
use crate::node::flat::{ClassLayout, ComponentLayout, DecayPair, NodeLayout};
use crate::node::Class;

/// B10 (§8). Guarantee: every cell a node of this model writes has its place; a node fills numbers only.
pub(crate) fn layout_of(_structure: &Structure, plan: &FoldPlan, absorbed: f64) -> NodeLayout {
    layout_of_plan(plan, absorbed)
}

/// The layout of a plan (§8): its beats as the slots, per channel fast index a photon class (`Class::of` on its
/// elements' rest photon frequencies; `absorbed` its bound) with its components (axis, slot) in the plan's element
/// order, the decay pairs within each channel (class, axis), every generator cell cleared.
pub(crate) fn layout_of_plan(plan: &FoldPlan, absorbed: f64) -> NodeLayout {
    let n = plan.k.len();
    let mut place = vec![u16::MAX; 64];
    for (i, &x) in plan.k.iter().enumerate() {
        place[x] = i as u16;
    }
    let mut classes: Vec<ClassLayout> = Vec::new();
    let mut channels: Vec<[i64; 2]> = Vec::new();
    for (e, j) in plan.jump_elements.iter().enumerate() {
        let ci = match channels.iter().position(|c| *c == j.channel) {
            Some(c) => c,
            None => {
                channels.push(j.channel);
                let freqs: Vec<f64> = plan.jump_elements.iter().filter(|x| x.channel == j.channel).map(|x| x.rest_frequency).collect();
                let class = Class::of(&freqs, absorbed).unwrap_or_else(|| Class::of(&[1.0], absorbed).expect("a class"));
                classes.push(ClassLayout { class, components: Vec::new() });
                channels.len() - 1
            }
        };
        let comps = &mut classes[ci].components;
        let new = comps.last().is_none_or(|c| c.axis != j.axis || c.slot != j.slot);
        if new {
            comps.push(ComponentLayout { axis: j.axis, slot: j.slot, reference: 0, start: e as u32, end: e as u32, entries: Vec::new() });
        }
        let c = comps.last_mut().unwrap();
        c.end = e as u32 + 1;
        c.entries.push((place[j.b as usize], place[j.a as usize]));
    }
    // Decay pairs: ℓ_l†ℓ_r within one channel (class, axis), on the slot of beat_r − beat_l.
    let mut decay_pairs = Vec::new();
    for (ci, c) in classes.iter().enumerate() {
        for (li, l) in c.components.iter().enumerate() {
            for (ri, r) in c.components.iter().enumerate() {
                if l.axis != r.axis {
                    continue;
                }
                let lab: Vec<i32> = plan.beats[r.slot as usize].coordinates.iter().zip(&plan.beats[l.slot as usize].coordinates).map(|(a, b)| a - b).collect();
                let slot = plan.beats.iter().position(|b| b.coordinates == lab).map(|s| s as u32);
                decay_pairs.push(DecayPair { left: (ci as u32, li as u32), right: (ci as u32, ri as u32), slot });
            }
        }
    }
    let slots = plan.beats.len();
    let clears: Vec<u32> = (0..(4 * slots * n * n) as u32).collect();
    NodeLayout { n, beats: plan.beats.clone(), classes, jump_len: plan.jump_elements.len(), decay_pairs, n_q: plan.q.len(), patterns: Vec::new(), clears }
}
