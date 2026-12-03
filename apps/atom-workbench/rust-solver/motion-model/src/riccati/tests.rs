//! Tests of the exact fold's solver (spec `16_refold_paths.md` §2–§3, §5, §8) on a small hand-made Λ-type model:
//! 10 states, ground 0..8, excited 8 and 9; H couples 0, 1 ↔ 8 and 2 ↔ 9 (blocks {0, 1, 8}, {2, 9}, {3} … {7}); five
//! decay channels land on 0, 1, 2 (from 8) and 2, 3 (from 9), across blocks, and a sixth from 8 onto 0 and 2 at once
//! makes the coherences between the blocks {0, 1, 8} and {2, 9}. Every check is against the dense
//! Liouvillian built here independently of the fold.

use super::*;
use crate::blocks::{decompose, ground_locals, refine_ground};
use crate::node::{Channel, ChannelPart, Class, LegacyNode, Node};
use motion_core::{eig, Mat, C64};

const N: usize = 10;

fn c(re: f64, im: f64) -> C64 {
    C64 { re, im }
}

/// A reproducible stream of numbers in [−1, 1) (a 64-bit LCG; the tests' own).
struct Draw(u64);
impl Draw {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
    fn mat(&mut self, n: usize, hermitian: bool) -> Mat {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                m[(i, j)] = c(self.next(), self.next());
            }
        }
        if hermitian {
            let a = m.adjoint();
            for k in 0..n * n {
                m.data[k] = (m.data[k] + a.data[k]).scale(0.5);
            }
        }
        m
    }
}

/// The model's H (rad/µs), its channels (1/√µs) and its exact blocks.
fn model() -> (Mat, Vec<Mat>, Vec<Vec<usize>>) {
    let mut h = Mat::zeros(N, N);
    for i in 0..8 {
        h[(i, i)] = c(0.3 * i as f64, 0.0);
    }
    h[(8, 8)] = c(-20.0, 0.0);
    h[(9, 9)] = c(-18.0, 0.0);
    for &(i, j, w) in &[(0, 8, 2.0), (1, 8, 1.5), (2, 9, 2.5)] {
        h[(i, j)] = c(w, 0.0);
        h[(j, i)] = c(w, 0.0);
    }
    let mut channels = Vec::new();
    for &(to, from, rate) in &[(0, 8, 3.0f64), (1, 8, 2.0), (2, 8, 1.0), (2, 9, 4.0), (3, 9, 2.0)] {
        let mut l = Mat::zeros(N, N);
        l[(to, from)] = c(rate.sqrt(), 0.0);
        channels.push(l);
    }
    // One channel from 8 onto 0 and 2 at once: it makes the coherences between the blocks {0, 1, 8} and {2, 9}.
    let mut both = Mat::zeros(N, N);
    both[(0, 8)] = c(1.0, 0.0);
    both[(2, 8)] = c(1.2, 0.0);
    channels.push(both);
    let blocks = vec![vec![0, 1, 8], vec![2, 9], vec![3], vec![4], vec![5], vec![6], vec![7]];
    (h, channels, blocks)
}























/// A node of the model with two beat slots: the rest one and Ω₁ = 7 rad/µs carrying a 0 ↔ 1 term; gradients per axis
/// on H (within the blocks) and on the channels. Ĝ per slot through `set_decay`.
fn node(t: f64) -> Node {
    let (h, channels, _) = model();
    let mut node = LegacyNode::empty(N, vec![0.0, 7.0], 32);
    let r0 = node.elements_of(0);
    node.elements[r0].copy_from_slice(&h.data);
    let r1 = node.elements_of(1);
    node.elements[r1.start + 1] = c(0.4, 0.1);
    node.elements[r1.start + N] = c(0.2, -0.3);
    let block = |x: usize| {
        if [0, 1, 8].contains(&x) {
            0
        } else if [2, 9].contains(&x) {
            1
        } else {
            2 + x
        }
    };
    let mut draw = Draw(17);
    for i in 0..3 {
        for slot in 0..2 {
            let g = draw.mat(N, true);
            let range = node.gradient_of(i, slot);
            for (k, e) in node.elements[range].iter_mut().enumerate() {
                if block(k / N) == block(k % N) {
                    *e = g.data[k];
                }
            }
        }
    }
    for (class, l) in channels.into_iter().enumerate() {
        let mut gradient: [Mat; 3] = Default::default();
        for (i, gi) in gradient.iter_mut().enumerate() {
            *gi = l.clone();
            for z in gi.data.iter_mut() {
                *z = z.scale(0.1 * (i + 1) as f64);
            }
        }
        let mut components = vec![ChannelPart { slot: 0, value: l.clone(), gradient }];
        if class == 0 {
            // A beat component on slot 1 (Ω₁ = 7): the same jump at 0.3 of its amplitude, its gradient nought.
            let mut part = l.clone();
            for z in part.data.iter_mut() {
                *z = z.scale(0.3);
            }
            components.push(ChannelPart { slot: 1, value: part, gradient: std::array::from_fn(|_| Mat::zeros(N, N)) });
        }
        node.channels.push(Channel { class, axis: 0, components });
    }
    // The decay's products by their beats: L⁽⁰⁾†L⁽¹⁾ turns at Ω₁ − Ω₀ = 7 (slot 1), L⁽¹⁾†L⁽⁰⁾ at −7 (no slot: dropped).
    node.set_decay(&|a, b| match (a, b) {
        (x, y) if x == y => Some(0),
        (0, 1) => Some(1),
        _ => None,
    });
    let mut flat = Node::from_legacy(&node, Class { wave_number: 0.0, spread: 0.0, absorbed: 0.0 });
    flat.t = t;
    flat
}

/// The node's Ĝ(t) and channels at (t, x·v): its slots composed, the gradients times x along v, the decay moving
/// with the channels.
fn composed(node: &Node, t: f64, x: f64, v: [f64; 3]) -> (Mat, Vec<Mat>) {
    let mut g = Mat::zeros(N, N);
    for (k, w) in node.beats().iter().enumerate() {
        let ph = C64::cis(-w.value * t);
        for idx in 0..N * N {
            let mut e = node.generator(k)[idx];
            for i in 0..3 {
                e = e + node.gradient(i, k)[idx].scale(x * v[i]);
            }
            g.data[idx] = g.data[idx] + e * ph;
        }
    }
    let mut ls = Vec::new();
    for ch in node.channels() {
        // L(t, x) = Σ_k e^{−iΩ_k t}(L⁽ᵏ⁾ + x·v·∇L⁽ᵏ⁾); the decay moves with the channels' positions only, its beats in the
        // slots: −(i/2)·(Γ(t, x) − Γ(t, 0)) of the composed channels.
        let (mut l, mut l0) = (Mat::zeros(N, N), Mat::zeros(N, N));
        for part in &ch.components {
            let ph = C64::cis(-node.beats()[part.slot].value * t);
            let mut p = part.value.clone();
            l0.add_scaled(ph, &p);
            for i in 0..3 {
                if part.gradient[i].rows == N {
                    p.add_scaled(C64::real(x * v[i]), &part.gradient[i]);
                }
            }
            l.add_scaled(ph, &p);
        }
        let (now, _) = Mat::adjoint_mul(&l, &l);
        let (then, _) = Mat::adjoint_mul(&l0, &l0);
        g.add_scaled(c(0.0, -0.5), &now);
        g.add_scaled(c(0.0, 0.5), &then);
        ls.push(l);
    }
    (g, ls)
}

















#[test]
#[ignore = "measure: what motion-core's eig counts on an s × s matrix, s = 34 (run by name, --nocapture)"]
fn measure_eig_count() {
    let s = 34;
    let mut draw = Draw(71);
    let a = draw.mat(s, false);
    let (e, w) = eig(&a).unwrap();
    let (_, wn) = e.right.norm2().unwrap();
    let (lu, wl) = motion_core::Lu::factor(&e.right).unwrap();
    let (_, wi) = lu.inverse();
    let cube = (s * s * s) as f64;
    eprintln!(
        "eig: {:.3e} work = {:.1} s³ COMPLEX; of it one norm2 {:.1} s³, the LU {:.1} s³, the inverse {:.1} s³",
        w.0,
        w.0 / 4.0 / cube,
        wn.0 / 4.0 / cube,
        wl.0 / 4.0 / cube,
        wi.0 / 4.0 / cube
    );
}








/// `Sector::of_generator` (AUDIT2_FINAL D13) on the node's own generator at t is `Sector::of`, bit for bit: the
/// step's K_f at rest (no Doppler diagonal) is what it was.
#[test]
fn of_generator_is_of_on_the_node_s_own_generator() {
    let t = 0.3;
    let node = node(t);
    let (_, _, blocks) = model();
    let (g, _) = composed(&node, t, 0.0, [0.0; 3]);
    let (mut be, _) = decompose(&g, &blocks).unwrap();
    let n_g: Vec<usize> = blocks.iter().map(|b| ground_locals(b).len()).collect();
    refine_ground(&mut be, &g, &n_g).unwrap();
    let (s, w) = Sector::of(&node, &be, t).unwrap();
    let (own, _) = generator_at(&node, t);
    let (s2, w2) = Sector::of_generator(&node, &own, &be, t).unwrap();
    assert_eq!((&s.mu, &s.c.data, &s.ground_like), (&s2.mu, &s2.c.data, &s2.ground_like));
    assert!(w2.0 < w.0);
}

#[test]
fn memory_is_the_slowest_decay_but_the_trace_mode() {
    let values = [c(1e-14, 0.0), c(-0.5, 3.0), c(-0.02, -1.0), c(-4.0, 0.0)];
    assert!((memory(&values) - 50.0).abs() <= 1e-12);
    assert!(memory(&[c(0.0, 0.0)]).is_infinite());
}
