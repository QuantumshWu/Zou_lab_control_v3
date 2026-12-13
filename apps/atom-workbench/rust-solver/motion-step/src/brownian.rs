//! The Brownian paths (spec `14_step.md` §7; owner of "布朗路径", `20_ownership.md` §1).
//!
//! - Each trajectory three independent standard Brownian paths W, a function of time independent of the step: what a
//!   step reads is a stretch's increment ΔW = ∫dW and its first moment about the stretch's middle ΔZ = ∫(t − m)dW.
//! - Time is cut into a lattice of width `lattice` (the scout's first-level companion step); a cell's (ΔW, ΔZ) is
//!   drawn from the cell's stream `Brownian(node)` (variances w and w³/12, uncorrelated), its halves' bridge from the
//!   same stream after those six draws.
//! - A node's two halves are the Brownian bridge between its ends, drawn from that node's own stream: with the cut at
//!   s from the start (r = w − s), the bridge value B at the cut (variance sr/w) and the pieces' own first moments ζ₁,
//!   ζ₂ (variances s³/12, r³/12) satisfy ΔW₁ = (s/w)ΔW + B, ΔW₂ = (r/w)ΔW − B, ΔZ = ζ₁ + ζ₂ − (w/2)B; given ΔZ each is
//!   its free draw less its variance's share of the constraint's residue (`split`). So the halves join exactly.
//! - A stretch's end that is no node's end takes one more bridge at its cut, stream `Bridge(time)`, inside the deepest
//!   node that still holds the time apart from its ends by more than the time's round-off; above that, every node is
//!   the tree's own. So W(t) is a function of t alone, the same at every step size. Jumps do not cut the lattice.
//! - Nodes are numbered breadth first within their cell (1 the cell, 2i and 2i + 1 the halves of i), the cell's
//!   number in the high bits. The branch from the cell to the last stretch read is kept (`Branch`); the next stretch's
//!   branch starts where it left. The kept nodes are a pure function of the tree, so the cache changes no value.

use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{Purpose, Stream, Vec3, Work, ELEMENTARY};

/// The cell's number's shift in a node's number: the heap index lives in the low bits.
const CELL_SHIFT: u32 = 26;
/// The deepest level a heap index holds.
const DEPTH: u32 = CELL_SHIFT - 1;

/// The tree's branch from the lattice cell to the last stretch read (spec §7): per level the node's number and its
/// (ΔW, ΔZ) per axis.
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Branch {
    pub nodes: Vec<(u64, [Vec3; 2])>,
}

/// A trajectory's three Brownian paths (spec §7).
#[derive(Clone, Debug)]
pub(crate) struct Brownian {
    pub seed: u64,
    pub trajectory: u64,
    /// The lattice width (µs).
    pub lattice: f64,
    pub branch: Branch,
}

/// The work of one normal draw: two uniforms and the transform.
const NORMAL: f64 = 3.0 * ELEMENTARY;

/// The split of a node (ΔW, ΔZ) of width w at s from its start into its two pieces, from `stream` (module
/// documentation). Guarantee: ΔW₁ + ΔW₂ = ΔW, ζ₁ + ζ₂ + (m₁ − m)ΔW₁ + (m₂ − m)ΔW₂ = ΔZ to rounding; the pieces
/// distributed as the Brownian path's given the whole. Work: 9 normal draws + 60.
pub(crate) fn split(w: f64, s: f64, whole: &[Vec3; 2], stream: &mut Stream) -> ([Vec3; 2], [Vec3; 2]) {
    let r = w - s;
    let var = [s * r / w, s * s * s / 12.0, r * r * r / 12.0];
    let coef = [-0.5 * w, 1.0, 1.0];
    let total = w * w * w / 12.0;
    let (mut first, mut second) = ([[0.0; 3]; 2], [[0.0; 3]; 2]);
    for a in 0..3 {
        let y: [f64; 3] = std::array::from_fn(|i| var[i].sqrt() * stream.normal());
        let residue = whole[1][a] - (coef[0] * y[0] + coef[1] * y[1] + coef[2] * y[2]);
        let x: [f64; 3] = std::array::from_fn(|i| y[i] + coef[i] * var[i] / total * residue);
        let (b, z1, z2) = (x[0], x[1], x[2]);
        first[0][a] = s / w * whole[0][a] + b;
        second[0][a] = whole[0][a] - first[0][a];
        first[1][a] = z1;
        second[1][a] = z2;
    }
    (first, second)
}

impl Brownian {
    /// The paths of one trajectory (spec §7).
    pub fn new(seed: u64, trajectory: u64, lattice: f64) -> Brownian {
        Brownian { seed, trajectory, lattice, branch: Branch::default() }
    }

    /// A tree node's values, from the kept branch or made down from its cell. Work: counted into `work`.
    fn node(&mut self, id: u64, work: &mut f64) -> [Vec3; 2] {
        let heap = id & ((1 << CELL_SHIFT) - 1);
        let level = heap.ilog2() as usize;
        // Slot zero holds the cell. Each deeper level holds both children
        // of the last split at that level, indexed by their low bit.
        let slot = if level == 0 { 0 } else { 2 * level - 1 + (heap & 1) as usize };
        if let Some(&(n, values)) = self.branch.nodes.get(slot) {
            if n == id {
                return values;
            }
        }
        if heap == 1 {
            let mut stream = Stream::new(self.seed, Purpose::Brownian(id), self.trajectory);
            let (w, cube) = (self.lattice.sqrt(), (self.lattice.powi(3) / 12.0).sqrt());
            *work += 6.0 * NORMAL;
            let dw: Vec3 = std::array::from_fn(|_| w * stream.normal());
            let dz: Vec3 = std::array::from_fn(|_| cube * stream.normal());
            if self.branch.nodes.is_empty() {
                self.branch.nodes.push((id, [dw, dz]));
            } else {
                self.branch.nodes[0] = (id, [dw, dz]);
            }
            return [dw, dz];
        }

        let parent_id = id - heap + (heap >> 1);
        let parent = self.node(parent_id, work);
        let width = self.lattice / (1u64 << (level - 1)) as f64;
        let mut stream = Stream::new(self.seed, Purpose::Brownian(parent_id), self.trajectory);
        // A cell's stream drew the cell's own six values first; its halves continue from there.
        if level == 1 {
            for _ in 0..6 {
                stream.normal();
            }
        }
        let (a, b) = split(width, 0.5 * width, &parent, &mut stream);
        *work += 9.0 * NORMAL + 60.0;
        let children = [(id & !1, a), (id | 1, b)];
        let start = 2 * level - 1;
        let nodes = &mut self.branch.nodes;
        if start == nodes.len() {
            nodes.extend(children);
        } else {
            nodes[start..start + 2].copy_from_slice(&children);
        }
        nodes[slot].1
    }

    /// (ΔW, ΔZ) of [t0, t1] inside the node `id` of [lo, hi] with values `v`: the node itself where it lies inside,
    /// its halves otherwise, and at the deepest level a bridge at the cut from `Bridge(time)`.
    fn within(&mut self, id: u64, lo: f64, hi: f64, v: [Vec3; 2], t0: f64, t1: f64, work: &mut f64) -> [Vec3; 2] {
        // An end within the time's rounding of the node's ends or middle is that boundary (LIMIT_A §13, F-15; the
        // prototype's `LIMF_SNAP`, on in its kernel runs): a step's end k·τ and a node's boundary differ by an ulp or
        // two, and without this every step went down to the deepest level.
        let eps = 64.0 * f64::EPSILON * hi.abs().max(lo.abs());
        let snap = |t: f64| if (t - lo).abs() <= eps { lo } else if (t - hi).abs() <= eps { hi } else if (t - mid_of(lo, hi)).abs() <= eps { mid_of(lo, hi) } else { t };
        let (t0, t1) = (snap(t0), snap(t1));
        if t1 <= t0 {
            // a stretch of the time's rounding (an end an ulp past a cell's boundary): nothing to add
            return [[0.0; 3]; 2];
        }
        if t0 <= lo && t1 >= hi {
            return v;
        }
        let mid = mid_of(lo, hi);
        let heap = id & ((1 << CELL_SHIFT) - 1);
        let level = 63 - heap.leading_zeros();
        let resolved = (hi - lo) <= 4.0 * UNIT_ROUNDOFF * hi.abs().max(lo.abs());
        if level >= DEPTH || resolved {
            // The cut(s) inside this node by bridges at the times.
            let mut part = v;
            let (mut a, mut b) = (lo, hi);
            if t0 > a {
                let mut stream = Stream::new(self.seed, Purpose::Bridge(t0), self.trajectory);
                let (_, right) = split(b - a, t0 - a, &part, &mut stream);
                *work += 9.0 * NORMAL + 60.0;
                part = right;
                a = t0;
            }
            if t1 < b {
                let mut stream = Stream::new(self.seed, Purpose::Bridge(t1), self.trajectory);
                let (left, _) = split(b - a, t1 - a, &part, &mut stream);
                *work += 9.0 * NORMAL + 60.0;
                part = left;
                b = t1;
            }
            let _ = b;
            return part;
        }
        let base = id - heap;
        let (left_id, right_id) = (base + 2 * heap, base + 2 * heap + 1);
        // at most two pieces, on the stack (no allocation a call)
        let mut pieces = [([[0.0; 3]; 2], 0.0, 0.0); 2];
        let mut np = 0;
        if t0 < mid {
            let lv = self.node(left_id, work);
            pieces[np] = (self.within(left_id, lo, mid, lv, t0, t1.min(mid), work), t0.max(lo), t1.min(mid));
            np += 1;
        }
        if t1 > mid {
            let rv = self.node(right_id, work);
            pieces[np] = (self.within(right_id, mid, hi, rv, t0.max(mid), t1, work), t0.max(mid), t1.min(hi));
            np += 1;
        }
        join(&pieces[..np])
    }

    /// The increments W(t1) − W(t0) per axis and their first moments about the middle (spec §7). Precondition:
    /// 0 ≤ t0 < t1. Guarantee: a pure function of (seed, trajectory, t0, t1) and the lattice, independent of the step
    /// and of the order of the calls. Work: per new tree node 9 normal draws per axis, counted.
    pub fn increment(&mut self, t0: f64, t1: f64) -> (Vec3, Vec3, Work) {
        let mut work = 0.0;
        let w = self.lattice;
        let (first, last) = ((t0 / w).floor() as u64, ((t1 / w).ceil() as u64).max(1) - 1);
        let mut pieces = [([[0.0; 3]; 2], 0.0, 0.0); 16];
        let mut np = 0;
        for cell in first..=last {
            let (lo, hi) = (cell as f64 * w, (cell + 1) as f64 * w);
            let (a, b) = (t0.max(lo), t1.min(hi));
            if !(b > a) {
                continue;
            }
            let id = (cell << CELL_SHIFT) | 1;
            let v = self.node(id, &mut work);
            pieces[np] = (self.within(id, lo, hi, v, a, b, &mut work), a, b);
            np += 1;
        }
        let [dw, dz] = join(&pieces[..np]);
        (dw, dz, Work(work))
    }
}

/// A node's middle, the one expression of its halves' boundary.
#[inline(always)]
fn mid_of(lo: f64, hi: f64) -> f64 {
    0.5 * (lo + hi)
}

/// Joins adjacent pieces (values, start, end) into the whole stretch's (ΔW, ΔZ about its middle).
fn join(pieces: &[([Vec3; 2], f64, f64)]) -> [Vec3; 2] {
    let (Some(first), Some(last)) = (pieces.first(), pieces.last()) else { return [[0.0; 3]; 2] };
    let m = 0.5 * (first.1 + last.2);
    let mut out = [[0.0; 3]; 2];
    for (v, a, b) in pieces {
        let mi = 0.5 * (a + b);
        for k in 0..3 {
            out[0][k] += v[0][k];
            out[1][k] += v[1][k] + (mi - m) * v[0][k];
        }
    }
    out
}

#[cfg(test)]
mod tests;

