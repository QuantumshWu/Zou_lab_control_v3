//! A hand-made node for other crates' unit tests (03_engineering.md §3): compiled with the `testing` feature or the
//! crate's own tests, never in a product build. It is built the way every node is -- `Node::empty`, the slots filled in
//! place, Γ from the channels by `Node::set_decay` -- so a test's node holds the same invariants as a model's.
use super::*;
use super::LegacyNode as Node;

impl Node {
    /// A node at (r, κ, t) with n = `generator_slots[0].rows` states, its beat slots `beats` (the rest beat first),
    /// H_eff per slot (`generator_slots`, n × n), ∂_i H_eff per axis and slot (`gradients[i][slot]`), the channels and
    /// the lift (32 × n). Γ = Σ L†L is laid by `set_decay`: the product of components at slots k′ and k lands on the slot
    /// whose beat equals beats[k] − beats[k′] exactly, none where there is no such slot. Counts in `nodes_made()`.
    pub fn for_tests(
        r: Vec3,
        kappa: Vec3,
        t: f64,
        beats: Vec<f64>,
        generator_slots: Vec<Mat>,
        gradients: [Vec<Mat>; 3],
        channels: Vec<Channel>,
        lift: Mat,
    ) -> Node {
        let n = generator_slots[0].rows;
        assert_eq!(generator_slots.len(), beats.len(), "one H_eff per beat slot");
        let mut node = Node::empty(r, kappa, t, n, beats.clone(), lift.rows);
        for (slot, h) in generator_slots.iter().enumerate() {
            let range = node.elements_of(slot);
            node.elements[range].copy_from_slice(&h.data);
        }
        for (i, per_slot) in gradients.iter().enumerate() {
            assert_eq!(per_slot.len(), beats.len(), "one gradient per beat slot and axis");
            for (slot, g) in per_slot.iter().enumerate() {
                let range = node.gradient_of(i, slot);
                node.elements[range].copy_from_slice(&g.data);
            }
        }
        node.channels = channels;
        node.lift = lift;
        let pair = |k_: usize, k: usize| beats.iter().position(|&b| b == beats[k] - beats[k_]);
        node.set_decay(&pair);
        node
    }
}

#[cfg(test)]
mod check {
    use super::*;

    fn mat(n: usize, entries: &[(usize, usize, f64)]) -> Mat {
        let mut m = Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
        for &(i, j, x) in entries {
            m.data[i * n + j] = C64::new(x, 0.0);
        }
        m
    }

    /// The hand-made node holds Γ = L†L on the rest slot and Ĝ = H_eff − (i/2)Γ there.
    #[test]
    fn node_for_tests_lays_its_decay_from_its_channels() {
        let n = 2;
        let h = mat(n, &[(0, 0, 1.0), (1, 1, -1.0)]);
        let zero = mat(n, &[]);
        let l = mat(n, &[(0, 1, 2.0)]);
        let channel = Channel {
            class: 0,
            axis: 2,
            components: vec![ChannelPart { slot: 0, value: l, gradient: [zero.clone(), zero.clone(), zero.clone()] }],
        };
        let lift = Mat { rows: 32, cols: n, data: vec![C64::ZERO; 32 * n] };
        let node = Node::for_tests(
            [0.0; 3],
            [0.0; 3],
            0.0,
            vec![0.0],
            vec![h],
            [vec![zero.clone()], vec![zero.clone()], vec![zero]],
            vec![channel],
            lift,
        );
        let gamma = node.decay(0);
        assert_eq!(gamma.data[1 * n + 1], C64::new(4.0, 0.0));
        assert_eq!(gamma.data[0], C64::ZERO);
        let g = &node.generator(0);
        assert_eq!(g[1 * n + 1], C64::new(-1.0, -2.0));
        assert_eq!(g[0], C64::new(1.0, 0.0));
    }
}
