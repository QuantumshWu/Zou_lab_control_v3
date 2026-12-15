//! Search coordinates of a shifted harmonic response. A state element is
//! important both when it can be driven and when it can feed back into the
//! slow block. Rank paths by the product of the moduli of their transfers,
//! clipped at one per edge. These weights are a *proposal*, never a bound.
//!
//! The graph is stored per displacement, not once per harmonic. Both walks,
//! the shifted matrix and the recovery of weak elements read the same entries.
//! Validation still applies Average::apply on both signs, on all state pairs,
//! and on the harmonics reached outside this graph.

use super::super::{Average, C64};
use std::collections::BinaryHeap;

#[derive(Clone, Copy)]
struct Edge {
    d: usize,
    node: usize,
    value: C64,
    magnitude: f64,
}

struct Direction {
    edges: Vec<Vec<Edge>>,
    cells: Vec<Vec<usize>>,
}

pub(super) struct Graph {
    pub n: usize,
    pub energy: Vec<C64>,
    pub omega: Vec<f64>,
    forward: Direction,
    backward: Direction,
}

impl Graph {
    pub fn new(av: &mut Average, support: usize) -> Self {
        let n = av.n;
        let nn = n * n;
        let mut forward = vec![Vec::new(); nn];
        let mut backward = vec![Vec::new(); nn];
        // Off-diagonal part of z − A. A source dyad travels left by d,
        // right by −d, and through a jump by the components' difference.
        let mut put = |d, i: usize, j: usize, value: C64| {
            let magnitude = value.abs();
            forward[j].push(Edge { d, node: i, value, magnitude });
            backward[i].push(Edge { d, node: j, value, magnitude });
        };
        let drives = std::iter::once((0, 0, &av.rest)).chain(av.slots.iter().map(|(p, m, g)| (*p, *m, g)));
        for (plus, minus, g) in drives {
            for (i, row) in g.rows.iter().enumerate() {
                for &(k, c) in row {
                    if plus == 0 && i == k {
                        continue;
                    }
                    let z = C64::I * c;
                    for j in 0..n {
                        put(plus, i * n + j, k * n + j, z);
                        put(minus, j * n + i, j * n + k, z.conj());
                    }
                }
            }
        }
        for ((d, _), jumps) in av.jumps.iter().zip(&av.search_jumps) {
            for &(i, j, z) in jumps {
                put(*d, i as usize, j as usize, -z);
            }
        }

        // Reuse the mean's measured support and its neighbours. Only actual
        // terms propagate, including when frequency axes have been identified.
        let lattice = &mut av.lattice;
        let mut used = vec![false; lattice.moves.len()];
        for edge in forward.iter().flatten() {
            used[edge.d] = true;
        }
        let displacements: Vec<_> = (0..used.len()).filter(|&d| used[d]).collect();
        for h in 0..lattice.coordinates.len() {
            if lattice.coordinates[h].iter().map(|a| a.unsigned_abs() as usize).sum::<usize>() <= support {
                for &d in &displacements {
                    lattice.reach(h, d);
                }
            }
        }
        let omega = lattice.omega.clone();
        let mut next = vec![vec![usize::MAX; lattice.moves.len()]; omega.len()];
        let mut prev = next.clone();
        for (h, out) in next.iter_mut().enumerate() {
            for &d in &displacements {
                let j = lattice.reach(h, d);
                if j < omega.len() {
                    out[d] = j;
                    prev[j][d] = h;
                }
            }
        }
        Self { n, energy: av.diagonal(), omega, forward: Direction { edges: forward, cells: next }, backward: Direction { edges: backward, cells: prev } }
    }

    /// The free diagonal at the shift. Its reciprocal scales the receiving
    /// row of each edge, also for the backwards walk.
    pub fn diagonal(&self, pole: C64) -> Vec<C64> {
        let mut diagonal = Vec::with_capacity(self.n * self.n * self.omega.len());
        for &frequency in &self.omega {
            let s = pole - C64::I.scale(frequency);
            for &a in &self.energy {
                for &b in &self.energy {
                    diagonal.push(s + C64::I * (a - b.conj()));
                }
            }
        }
        diagonal
    }

    pub fn weights(&self, seed: &[usize], gain: &[f64], forward: bool, floor: f64) -> Vec<f64> {
        let nn = self.n * self.n;
        let direction = if forward { &self.forward } else { &self.backward };
        let mut best = vec![0.0; gain.len()];
        let mut queue = BinaryHeap::new();
        // All priorities are nonnegative and finite, hence ordered by bits.
        for &p in seed {
            best[p] = 1.0;
            queue.push((1.0f64.to_bits(), p));
        }
        while let Some((bits, p)) = queue.pop() {
            let weight = f64::from_bits(bits);
            if weight < best[p] {
                continue;
            }
            let cells = &direction.cells[p / nn];
            for edge in &direction.edges[p % nn] {
                let h = cells[edge.d];
                if h == usize::MAX {
                    continue;
                }
                let j = h * nn + edge.node;
                let step = edge.magnitude * gain[if forward { j } else { p }];
                let candidate = weight * step.min(1.0);
                if candidate >= floor && candidate > best[j] {
                    best[j] = candidate;
                    queue.push((candidate.to_bits(), j));
                }
            }
        }
        best
    }

    /// Incoming edges of a retained element, in the original generator's order.
    pub fn incoming(&self, i: usize) -> impl Iterator<Item = (usize, C64, f64)> + '_ {
        let nn = self.n * self.n;
        let cells = &self.backward.cells[i / nn];
        self.backward.edges[i % nn].iter().filter_map(move |e| {
            let h = cells[e.d];
            (h != usize::MAX).then(|| (h * nn + e.node, e.value, e.magnitude))
        })
    }
}
