//! Trial inverse for a frequency neighbourhood. There can be hundreds of
//! harmonic cells even for a handful of important components. Only elements
//! well connected *both ways* enter the Arnoldi solves. Recover the weakly
//! connected part of a proposed mode before its full defect check.

use super::{graph::Graph, subspace::Search};
use super::super::{Average, Field, C64, UNIT_ROUNDOFF};
use motion_core::Vector;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub(super) struct Shift {
    nn: usize,
    order: Vec<usize>,
    matrix: Vec<Vec<(usize, C64)>>,
    factors: Vec<Row>,
    entries: Vec<(usize, C64)>,
    recovery: Vec<Recovery>,
    relative: f64,
    solve_tolerance: f64,
}

/// The fastest free elements are eliminated first. A row owns [start, middle)
/// in −L and [middle, end) in −U, excluding the pivots.
struct Row {
    scale: C64,
    inverse: C64,
    start: usize,
    middle: usize,
    end: usize,
}

struct Recovery {
    element: usize,
    diagonal: C64,
    incoming: Vec<(usize, C64)>,
}

impl Shift {
    /// Estimate a direction to the accuracy of its contribution to the fit.
    /// These cuts affect work only. The check sees the original, unscaled
    /// operator, including omitted entries, and uses none of the weights.
    pub(super) fn new(graph: &Graph, landed: &[usize], pole: C64, plan: &Search, relative: f64, credit: usize) -> Result<Self, usize> {
        let (budget, width) = (plan.budget, plan.width);
        let n = graph.n;
        let nn = n * n;
        let free = graph.diagonal(pole);
        let gain: Vec<_> = free.iter().map(|z| z.abs().recip()).collect();
        let mut source = Vec::new();
        for h in 0..graph.omega.len() {
            for &a in landed {
                for &b in landed {
                    let k = h * nn + a * n + b;
                    // The response band at the origin and resonant copies
                    // within one pole width at all the other harmonics.
                    if free[k].im.abs() <= if h == 0 { width } else { pole.re } {
                        source.push(k);
                    }
                }
            }
        }
        let keep = relative * UNIT_ROUNDOFF.sqrt();
        let floor = relative * UNIT_ROUNDOFF.powf(2.0 / 3.0);
        let (from, to) = rayon::join(
            || graph.weights(&source, &gain, true, floor),
            || graph.weights(&source, &gain, false, keep),
        );
        let mut order: Vec<_> = (0..free.len()).filter(|&i| from[i] * to[i] >= keep || from[i] == 1.0).collect();
        if order.len() > credit {
            return Err(order.len());
        }
        order.sort_unstable_by(|&i, &j| gain[i].total_cmp(&gain[j]).then(i.cmp(&j)));
        let mut index = vec![usize::MAX; free.len()];
        for (i, &p) in order.iter().enumerate() {
            index[p] = i;
        }

        // Form the scaled off-diagonal rows once. The incomplete factors
        // are common to all the right hand sides at this pole.
        let threshold = keep / n as f64;
        // A row with a large detuning has a small inverse gain. A term
        // negligible in that scaled equation can still dominate the unscaled
        // defect over the remaining time. Retain either kind of contribution.
        // Share a trial rate error across the active rows and a row's n
        // couplings. The actual defect always uses every term.
        let rate_share = relative / plan.duration / order.len().max(1) as f64 / n as f64;
        let matrix: Vec<Vec<_>> = order.par_iter().map(|&i| {
            let limit = (threshold / (gain[i] * to[i])).min(rate_share);
            graph.incoming(i).filter_map(|(k, z, size)| {
                (index[k] != usize::MAX && size * from[k] >= limit)
                    .then(|| (index[k], z / free[i]))
            }).collect()
        }).collect();
        let sparse = matrix.iter().map(|r| r.iter().filter(|v| v.1.norm_sqr() >= budget).copied().collect()).collect();
        let (factors, entries) = factor(sparse, &order, &free, budget).ok_or(0usize)?;

        // Visibility to the slow block is no longer required for recovery.
        // Freeze the strongly connected core and its resonances. Also update
        // the rim of the trial space, which couples back to the omitted rows.
        for i in 0..free.len() {
            if index[i] == usize::MAX && from[i] >= floor {
                index[i] = order.len();
                order.push(i);
            }
        }
        let drop = budget.sqrt();
        let cutoff = floor / n as f64;
        let recovery = order.par_iter().enumerate().filter_map(|(p, &i)| {
            if from[i] * to[i] >= drop || p < matrix.len() && free[i].norm_sqr() < (2.0 * pole.re).powi(2) {
                return None;
            }
            let limit = (cutoff / gain[i]).min(rate_share);
            let incoming = graph.incoming(i).filter_map(|(k, z, size)| {
                (index[k] != usize::MAX && size * from[k] >= limit).then_some((index[k], -z))
            }).collect();
            Some(Recovery { element: p, diagonal: free[i] - pole, incoming })
        }).collect();
        // Resolving a mode near the shift to relative error e in the
        // inverse can leave a rate error of order Re(pole)·e. Price that
        // error over the continuation, keeping the old geometric margin
        // between the requested accuracy and floating-point resolution.
        let accuracy = relative / (plan.duration * pole.re).max(1.0);
        let solve_tolerance = (UNIT_ROUNDOFF * accuracy.max(UNIT_ROUNDOFF)).sqrt();
        Ok(Self { nn, order, matrix, factors, entries, recovery, relative, solve_tolerance })
    }

    pub(super) fn len(&self) -> usize {
        self.matrix.len()
    }

    /// Seed the zero harmonic with a physical matrix.
    pub(super) fn seed(&self, x: &[C64]) -> Option<Vec<C64>> {
        let mut b: Vec<_> = self.order[..self.matrix.len()].iter().map(|&i| x.get(i).copied().unwrap_or(C64::ZERO)).collect();
        let norm = b.norm();
        if !(norm > 0.0 && norm.is_finite()) {
            return None;
        }
        b.scale(norm.recip());
        Some(b)
    }

    fn precondition(&self, w: &mut [C64]) {
        for (i, row) in self.factors.iter().enumerate() {
            let mut v = w[i];
            for &(j, z) in &self.entries[row.start..row.middle] {
                v = v.mul_add(z, w[j]);
            }
            w[i] = v;
        }
        for (i, row) in self.factors.iter().enumerate().rev() {
            let mut v = w[i];
            for &(j, z) in &self.entries[row.middle..row.end] {
                v = v.mul_add(z, w[j]);
            }
            w[i] = v * row.inverse;
        }
    }

    /// Use the same left-preconditioned GMRES as the response. Price at
    /// most one application per requested bit here. Even a stalled inverse
    /// can supply a useful direction, subject to the unshortened check.
    pub(super) fn solve(&self, av: &mut Average, b: &[C64]) -> Option<Vec<C64>> {
        let mut rhs: Vec<_> = self.factors.iter().zip(b).map(|(row, &v)| row.scale * v).collect();
        self.precondition(&mut rhs);
        let tolerance = self.solve_tolerance;
        let stop = motion_core::Stop {
            tolerance,
            dimension: ((-tolerance.log2()).ceil() as usize).min(b.len()),
            stall: av.lattice.moves.len(),
        };
        let mut step = |x: &Vec<C64>| {
            motion_core::alive::worked();
            av.inner += 1;
            let mut out = x.clone();
            out.par_chunks_mut(256).enumerate().for_each(|(p, chunk)| {
                for (j, a) in chunk.iter_mut().enumerate() {
                    let i = p * 256 + j;
                    *a = self.matrix[i].iter().fold(x[i], |s, &(j, c)| s.mul_add(c, x[j]));
                }
            });
            self.precondition(&mut out);
            Ok((out, motion_core::Work::default()))
        };
        Some(motion_core::gmres_left(&mut step, &rhs, stop).ok()?.0.x)
    }

    /// A cheap physical direction at the matching time. Copies of a lifted
    /// mode translated by a lattice vector have the same physical signature.
    /// This is used only to order and thin the proposals before recovery.
    pub(super) fn signature(&self, y: &[C64], phases: &[C64]) -> Vec<C64> {
        let mut v = vec![C64::ZERO; self.nn];
        for (&i, &z) in self.order.iter().zip(y) {
            let j = i % self.nn;
            v[j] = v[j].mul_add(z, phases[i / self.nn]);
        }
        v
    }

    /// Complete a trial eigenvector at its own rate. Budget one sweep per
    /// requested bit, then let the full equation decide whether it is useful.
    pub(super) fn lift(&self, y: &[C64], lambda: C64) -> Field {
        let mut current = vec![C64::ZERO; self.order.len()];
        current[..y.len()].copy_from_slice(y);
        let mut next = current.clone();
        let inv: Vec<_> = self.recovery.iter().map(|r| C64::ONE / (lambda + r.diagonal)).collect();
        for _ in 0..(-self.relative.log2()).ceil().max(1.0) as usize {
            for (row, &d) in self.recovery.iter().zip(&inv) {
                next[row.element] = d * row.incoming.iter().fold(C64::ZERO, |s, &(j, c)| s.mul_add(c, current[j]));
            }
            std::mem::swap(&mut current, &mut next);
        }
        let mut field = vec![vec![]; self.order.iter().max().map_or(0, |&p| p / self.nn + 1)];
        for (&p, v) in self.order.iter().zip(current) {
            let block = &mut field[p / self.nn];
            if block.is_empty() {
                block.resize(self.nn, C64::ZERO);
            }
            block[p % self.nn] = v;
        }
        field
    }
}
/// Row-wise elimination. Visit only occupied lower columns, in pivot order.
/// Once a column is present accumulate even small updates into it.
fn factor(matrix: Vec<Vec<(usize, C64)>>, order: &[usize], free: &[C64], cut: f64)
    -> Option<(Vec<Row>, Vec<(usize, C64)>)>
{
    let mut rows: Vec<Row> = Vec::with_capacity(order.len());
    let mut entries: Vec<(usize, C64)> = Vec::new();
    let mut work = vec![C64::ZERO; order.len()];
    let mut seen = vec![usize::MAX; order.len()];
    let mut lower = BinaryHeap::new();
    let mut upper = Vec::new();
    for (i, row) in matrix.into_iter().enumerate() {
        let start = entries.len();
        seen[i] = i;
        work[i] = C64::ONE;
        let mut add = |j: usize, v: C64, work: &mut [C64], lower: &mut BinaryHeap<Reverse<usize>>| {
            if seen[j] == i {
                work[j] += v;
            } else if v.norm_sqr() >= cut {
                seen[j] = i;
                work[j] = v;
                if j < i {
                    lower.push(Reverse(j));
                } else {
                    upper.push(j);
                }
            }
        };
        for (j, v) in row {
            add(j, v, &mut work, &mut lower);
        }
        while let Some(Reverse(j)) = lower.pop() {
            let pivot = &rows[j];
            let v = work[j] * pivot.inverse;
            if v.norm_sqr() >= cut {
                entries.push((j, -v));
                for &(k, w) in &entries[pivot.middle..pivot.end] {
                    add(k, v * w, &mut work, &mut lower);
                }
            }
        }
        let middle = entries.len();
        for j in upper.drain(..) {
            if work[j].norm_sqr() >= cut {
                entries.push((j, -work[j]));
            }
        }
        let d = work[i];
        if !(d.norm_sqr() > 0.0) {
            return None;
        }
        let p = order[i];
        rows.push(Row {
            scale: C64::ONE / free[p], inverse: C64::ONE / d,
            start, middle, end: entries.len(),
        });
    }
    Some((rows, entries))
}
