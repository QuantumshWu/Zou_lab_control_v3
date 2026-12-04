//! A hand-made node for other crates' unit tests (03_engineering.md §3): compiled with the `testing` feature or the
//! crate's own tests, never in a product build. It is built the way every node is -- its own layout, the slots filled
//! in place, Γ = Σ L†L and the probes by `Node::finish_decay`, the one pass a model's node takes -- so a test's node
//! holds the same invariants as a model's.
use super::flat::{ClassLayout, ComponentLayout, DecayPair, Making, Node, NodeLayout};
use super::{Channel, Class};
use crate::structure::Beat;
use motion_core::{Mat, Vec3, C64};
use std::sync::Arc;

impl Node {
    /// A node at (r, κ, t) with n = `generator_slots[0].rows` states, its beat slots `beats` (the rest beat first),
    /// H_eff per slot (`generator_slots`, n × n), ∂_i H_eff per axis and slot (`gradients[i][slot]`), the channels
    /// (`Channel::class` indexes `classes`; `Channel::axis` the spherical emission axis q, its dipole pattern about z)
    /// and the lift (n_Q × n values; its gradients zero; empty for none). The jump elements are each component's
    /// nonzero cells. Γ = Σ L†L: the product of a channel's components at slots k′ and k lands on the slot whose beat
    /// equals beats[k] − beats[k′] exactly, none where there is no such slot; Ĝ = H_eff − (i/2)Γ; the probes where
    /// `making.probes`, by `finish_decay`. Its deviation and work zero.
    #[allow(clippy::too_many_arguments)]
    pub fn for_tests(
        r: Vec3,
        kappa: Vec3,
        t: f64,
        beats: Vec<f64>,
        generator_slots: Vec<Mat>,
        gradients: [Vec<Mat>; 3],
        channels: Vec<Channel>,
        classes: Vec<Class>,
        lift: Mat,
        making: Making,
    ) -> Node {
        let n = generator_slots[0].rows;
        let slots = beats.len();
        assert_eq!(generator_slots.len(), slots, "one H_eff per beat slot");
        let mut layout_classes: Vec<ClassLayout> = classes.into_iter().map(|class| ClassLayout { class, components: Vec::new() }).collect();
        let (mut jump, mut jump_grad) = (Vec::new(), Vec::new());
        let mut decay_pairs = Vec::new();
        for ch in &channels {
            assert!(ch.class < layout_classes.len(), "a channel's class among `classes`");
            let first = layout_classes[ch.class].components.len();
            for part in &ch.components {
                let start = jump.len() as u32;
                let mut entries = Vec::new();
                for b in 0..n {
                    for a in 0..n {
                        let k = b * n + a;
                        let g: [C64; 3] = std::array::from_fn(|i| if part.gradient[i].rows == n { part.gradient[i].data[k] } else { C64::ZERO });
                        if part.value.data[k] != C64::ZERO || g.iter().any(|x| *x != C64::ZERO) {
                            entries.push((b as u16, a as u16));
                            jump.push(part.value.data[k]);
                            jump_grad.push(g);
                        }
                    }
                }
                layout_classes[ch.class].components.push(ComponentLayout { axis: ch.axis as u8, slot: part.slot as u32, reference: 0, start, end: jump.len() as u32, entries });
            }
            // A channel's components pair with each other (both orders), on the slot of their beats' difference.
            let parts = &ch.components;
            for (il, l) in parts.iter().enumerate() {
                for (ir, r) in parts.iter().enumerate() {
                    let slot = beats.iter().position(|&b| b == beats[r.slot] - beats[l.slot]).map(|s| s as u32);
                    decay_pairs.push(DecayPair { left: (ch.class as u32, (first + il) as u32), right: (ch.class as u32, (first + ir) as u32), slot });
                }
            }
        }
        // The standard spherical vectors about z (the patterns of `Atoms::patterns` on them).
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let w = [[C64::new(h, 0.0), C64::ZERO, C64::new(-h, 0.0)], [C64::new(0.0, -h), C64::ZERO, C64::new(0.0, -h)], [C64::ZERO, C64::ONE, C64::ZERO]];
        let n_q = if lift.data.is_empty() { 0 } else { lift.rows };
        let layout = Arc::new(NodeLayout {
            uid: Default::default(),
            n,
            beats: beats.into_iter().map(|value| Beat { coordinates: Vec::new(), value }).collect(),
            classes: layout_classes,
            jump_len: jump.len(),
            decay_pairs,
            n_q,
            patterns: crate::fold::dipole_patterns(&w).to_vec(),
            clears: (0..(4 * slots * n * n) as u32).collect(),
        });
        let mut node = Node::template(&layout);
        node.start(r, kappa, t, making);
        let n2 = n * n;
        for (slot, h) in generator_slots.iter().enumerate() {
            node.elements[slot * n2..(slot + 1) * n2].copy_from_slice(&h.data);
        }
        for (i, per_slot) in gradients.iter().enumerate() {
            assert_eq!(per_slot.len(), slots, "one gradient per beat slot and axis");
            for (slot, g) in per_slot.iter().enumerate() {
                let at = ((1 + i) * slots + slot) * n2;
                node.elements[at..at + n2].copy_from_slice(&g.data);
            }
        }
        node.jump = jump;
        node.jump_grad = jump_grad;
        if n_q > 0 {
            if !making.lift {
                node.lift.resize(4 * n_q * n, C64::ZERO);
            }
            node.lift[..n_q * n].copy_from_slice(&lift.data);
        }
        node.finish_decay();
        node.work = motion_core::Work(0.0);
        node
    }
}

#[cfg(test)]
mod check {
    use super::*;
    use crate::node::ChannelPart;

    fn mat(n: usize, entries: &[(usize, usize, f64)]) -> Mat {
        let mut m = Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
        for &(i, j, x) in entries {
            m.data[i * n + j] = C64::new(x, 0.0);
        }
        m
    }

    /// The hand-made node holds Γ = L†L on the rest slot and Ĝ = H_eff − (i/2)Γ there; its probes, made by the model's
    /// pass, read −∂H on the rest slot and the emitted recoil's D = Γk²/2 on the excited state.
    #[test]
    fn node_for_tests_lays_its_decay_from_its_channels() {
        let n = 2;
        let h = mat(n, &[(0, 0, 1.0), (1, 1, -1.0)]);
        let gx = mat(n, &[(0, 0, 0.5)]);
        let zero = mat(n, &[]);
        let l = mat(n, &[(0, 1, 2.0)]);
        let channel = Channel { class: 0, axis: 2, components: vec![ChannelPart { slot: 0, value: l, gradient: [zero.clone(), zero.clone(), zero.clone()] }] };
        let class = Class { wave_number: 8.0, spread: 0.0, absorbed: 0.0 };
        let lift = Mat { rows: 32, cols: n, data: vec![C64::ZERO; 32 * n] };
        let making = Making { lift: false, probes: crate::node::Probing::ALL, ..Default::default() };
        let node = Node::for_tests([0.0; 3], [0.0; 3], 0.0, vec![0.0], vec![h], [vec![gx], vec![zero.clone()], vec![zero]], vec![channel], vec![class], lift, making);
        let gamma = node.decay(0);
        assert_eq!(gamma[n + 1], C64::new(4.0, 0.0));
        assert_eq!(gamma[0], C64::ZERO);
        let g = node.generator(0);
        assert_eq!(g[n + 1], C64::new(-1.0, -2.0));
        assert_eq!(g[0], C64::new(1.0, 0.0));
        let probes = node.probes().expect("the probes");
        assert_eq!(probes.force[0][0], C64::new(-0.5, 0.0));
        let trace: f64 = (0..3).map(|a| probes.emission[super::super::flat::tensor_index(a, a)][n + 1].re).sum();
        assert!((trace - 4.0 * 64.0 / 2.0).abs() <= 1e-12, "{trace}");
    }
}
