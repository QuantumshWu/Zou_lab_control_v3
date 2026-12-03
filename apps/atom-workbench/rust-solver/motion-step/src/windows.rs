//! A trajectory's temperature and push windows as running sums (spec `15_stats.md` §1, the old engine's
//! `solve.rs` `Windows` and `estimate.rs` `Shapes`): per lab axis, from t = 0, the running integrals of 1, κ and κ²,
//! and the running moments R_j = ∫κ·y^j dt about a grid of origins; a window's values are the differences of these
//! between its two ends. One pass over the trajectory serves every window of the table, however many there are.
//!
//! - **The grid**: per axis G, the axis's longest half window, and origins o_q = qG, q ≥ 0. A window whose lower end
//!   lies in [o_q, o_q + G) takes origin q; its half width is at most G, so it ends before o_q + 3G, and with
//!   y = (t − c_q)/S, c_q = o_q + S, S = 3G/2, every y it covers lies in [−1, 1]. An origin is met where the trajectory
//!   enters its cell and dropped at o_q + 3G: three at a time, whatever the windows' overlap.
//! - **A stretch** of the trajectory's path (a step, or a step to its loss) is integrated once on its Gauss–Legendre
//!   points (enough for the path's oscillation, twice the flow's largest rate, κ² doubling it, times the powers):
//!   z_k = ∫κ·((t − c)/S)^k dt about its centre c, then added to every origin met by the binomial theorem in
//!   y = (t − c)/S + b, b = (c − c_q)/S (`shift`). A window end inside a stretch reads the stretch from its start to
//!   the end alike.
//! - **A window's values** (`motion_stats::AxisWindow`): ∫1, ∫κ, ∫κ² and its origin's R_j, j ≤ its degree, the
//!   differences between its ends; its `origin` c_q and `scale` S. A window the trajectory did not reach the end of --
//!   lost in or before it -- takes the running sums where the trajectory ended for that end (its held part; empty,
//!   `one` = 0, where both ends are past the loss).

use motion_core::larger;
use crate::quadrature::{fewest, rule};
use crate::step::Path;
use crate::trajectory::{Reads, Window};
use motion_stats::AxisWindow;
use std::collections::VecDeque;

/// The binomial coefficients C(j, k), j, k ≤ the largest degree a window takes.
fn binomial(n: usize) -> Vec<Vec<f64>> {
    let mut c = vec![vec![0.0; n + 1]; n + 1];
    for j in 0..=n {
        c[j][0] = 1.0;
        for k in 1..=j {
            c[j][k] = c[j - 1][k - 1] + c[j - 1][k];
        }
    }
    c
}

/// One axis's running sums.
#[derive(Clone, Debug)]
struct Axis {
    /// ∫1, ∫κ, ∫κ² from t = 0.
    running: [f64; 3],
    /// The grid's spacing G (µs; +∞ where the axis has no window).
    grid: f64,
    /// The moments' degree: the largest of the axis's windows'.
    degree: usize,
    /// The origins met and not dropped: q and R_j, j ≤ `degree`.
    origins: VecDeque<(i64, Vec<f64>)>,
}

impl Axis {
    /// S = 3G/2.
    fn scale(&self) -> f64 {
        1.5 * self.grid
    }
    /// The origin of a window whose lower end is `lower`.
    fn origin(&self, lower: f64) -> i64 {
        (lower / self.grid).floor().max(0.0) as i64
    }
    /// c_q = qG + S.
    fn centre(&self, q: i64) -> f64 {
        q as f64 * self.grid + self.scale()
    }
    /// The origins over [from, to]: those no window ends past dropped, those whose cells the stretch reaches met.
    fn reach(&mut self, from: f64, to: f64) {
        if !self.grid.is_finite() {
            return;
        }
        while self.origins.front().is_some_and(|o| (o.0 + 3) as f64 * self.grid <= from) {
            self.origins.pop_front();
        }
        let first = self.origins.back().map_or_else(|| self.origin(from), |o| o.0 + 1);
        for q in first..=self.origin(to) {
            self.origins.push_back((q, vec![0.0; self.degree + 1]));
        }
    }
}

/// The values at a window end: the running integrals and its origin's moments there (none where the origin was never
/// met: an end the trajectory reached before entering that cell is t = 0's, all zero).
#[derive(Clone, Debug, Default, PartialEq)]
struct End {
    running: [f64; 3],
    moments: Vec<f64>,
}

/// A stretch's integrals about its centre (`Windows::stretch`): its length, per axis ∫κ, ∫κ² and z_k.
struct Stretch {
    centre: f64,
    length: f64,
    axes: [([f64; 2], Vec<f64>); 3],
}

/// A trajectory's windows while it runs (module documentation).
#[derive(Clone, Debug)]
pub(crate) struct Windows {
    axes: [Axis; 3],
    binomial: Vec<Vec<f64>>,
    /// Per window of the table its two ends as read (lower, upper).
    ends: Vec<[Option<End>; 2]>,
    /// Per axis and side the table's windows by that end's time, and the next one to come.
    order: [[Vec<usize>; 2]; 3],
    next: [[usize; 2]; 3],
}

impl Windows {
    /// The running sums of the table `reads`: per axis the grid of its longest half window, the degree its largest.
    pub(crate) fn new(reads: &Reads) -> Windows {
        let axes: [Axis; 3] = std::array::from_fn(|a| {
            let own = reads.windows.iter().filter(|w| w.axis == a);
            let (half, degree) = own.fold((0.0_f64, 0usize), |(h, d), w| (h.max(0.5 * (w.upper - w.lower)), d.max(w.degree)));
            Axis { running: [0.0; 3], grid: if half > 0.0 { half } else { f64::INFINITY }, degree, origins: VecDeque::new() }
        });
        let largest = axes.iter().map(|a| a.degree).max().unwrap_or(0);
        let order = std::array::from_fn(|a| {
            std::array::from_fn(|side| {
                let mut v: Vec<usize> = (0..reads.windows.len()).filter(|&i| reads.windows[i].axis == a).collect();
                let end = |i: usize| if side == 0 { reads.windows[i].lower } else { reads.windows[i].upper };
                v.sort_by(|&x, &y| end(x).total_cmp(&end(y)));
                v
            })
        });
        let mut w = Windows { axes, binomial: binomial(largest), ends: vec![[None, None]; reads.windows.len()], order, next: [[0; 2]; 3] };
        // The ends at t = 0 (a window cut there): all zero.
        w.read_ends(reads, 0.0, None);
        w
    }

    /// The ends at or before `to` not yet read, from their stretch's start (`from_start`: the stretch begun at its
    /// start and the path to integrate on; none: t = 0, where every sum is zero).
    fn read_ends(&mut self, reads: &Reads, to: f64, from_start: Option<(f64, &Path, &mut f64)>) {
        let mut from_start = from_start;
        let mut made: Vec<(f64, Stretch)> = Vec::new();
        for a in 0..3 {
            for side in 0..2 {
                while let Some(&i) = self.order[a][side].get(self.next[a][side]) {
                    let window = &reads.windows[i];
                    let at = if side == 0 { window.lower } else { window.upper };
                    if at > to {
                        break;
                    }
                    let end = match &mut from_start {
                        None => End { running: [0.0; 3], moments: vec![0.0; window.degree + 1] },
                        Some((from, path, work)) => {
                            let at = at.max(*from);
                            let k = match made.iter().position(|(x, _)| *x == at) {
                                Some(k) => k,
                                None => {
                                    let s = self.stretch(*from, at, path, work);
                                    made.push((at, s));
                                    made.len() - 1
                                }
                            };
                            self.end_with(window, Some(&made[k].1))
                        }
                    };
                    self.ends[i][side] = Some(end);
                    self.next[a][side] += 1;
                }
            }
        }
    }

    /// A window end's values: the running sums with the stretch to the end added (none: as they stand).
    fn end_with(&self, window: &Window, stretch: Option<&Stretch>) -> End {
        let axis = &self.axes[window.axis];
        let mut running = axis.running;
        let q = axis.origin(window.lower);
        let mut moments = axis.origins.iter().find(|o| o.0 == q).map_or_else(|| vec![0.0; axis.degree + 1], |o| o.1.clone());
        if let Some(s) = stretch {
            let ([one, two], z) = &s.axes[window.axis];
            running = [running[0] + s.length, running[1] + one, running[2] + two];
            if axis.origins.iter().any(|o| o.0 == q) {
                self.shift(window.axis, q, s.centre, z, &mut moments);
            }
        }
        moments.truncate(window.degree + 1);
        End { running, moments }
    }

    /// The path's integrals over [from, to] about its centre: Gauss–Legendre points enough for the path's oscillation
    /// (twice the flow's largest rate, κ² doubling it) times the powers to the largest degree. `work` takes a flow per
    /// point and the sums.
    fn stretch(&self, from: f64, to: f64, path: &Path, work: &mut f64) -> Stretch {
        let degree = self.binomial.len() - 1;
        let hm = path.hbar_over_mass;
        let rate = path.reference.curvatures.iter().map(|l| (hm * l.abs()).sqrt()).fold(0.0, larger);
        let (c, h) = (0.5 * (from + to), 0.5 * (to - from));
        let mut axes: [([f64; 2], Vec<f64>); 3] = std::array::from_fn(|a| ([0.0; 2], vec![0.0; self.axes[a].degree + 1]));
        if h > 0.0 {
            let m = fewest(4.0 * rate, to - from, 1, degree + 2);
            let r = rule(m);
            for (x, w) in r.nodes.iter().zip(&r.weights) {
                let (t, w) = (c + h * x, h * w);
                let (_, kappa, flow) = path.at(t);
                *work += flow.0;
                for (a, (sums, z)) in axes.iter_mut().enumerate() {
                    let k = kappa[a];
                    sums[0] += w * k;
                    sums[1] += w * k * k;
                    let y = (t - c) / self.axes[a].scale();
                    let mut power = w * k;
                    for zk in z.iter_mut() {
                        *zk += power;
                        power *= y;
                    }
                }
                *work += 6.0 + 2.0 * (degree + 1) as f64 * 3.0;
            }
        }
        Stretch { centre: c, length: to - from, axes }
    }

    /// A stretch's moments z about its centre c added to origin q's of axis a: with y = (t − c)/S + b,
    /// b = (c − c_q)/S, ∫κ y^j dt = Σ_{k ≤ j} C(j, k) b^{j−k} z_k.
    fn shift(&self, a: usize, q: i64, c: f64, z: &[f64], moments: &mut [f64]) {
        let axis = &self.axes[a];
        let b = (c - axis.centre(q)) / axis.scale();
        let mut powers = vec![1.0; z.len()];
        for k in 1..z.len() {
            powers[k] = powers[k - 1] * b;
        }
        for (j, m) in moments.iter_mut().enumerate() {
            *m += (0..=j).map(|k| self.binomial[j][k] * powers[j - k] * z[k]).sum::<f64>();
        }
    }

    /// The path's stretch [from, to] taken: the ends inside it read, then the whole stretch added to the running
    /// integrals and to every origin met. Work: counted into `work`.
    pub(crate) fn add(&mut self, reads: &Reads, from: f64, to: f64, path: &Path, work: &mut f64) {
        if !(to > from) || reads.windows.is_empty() {
            return;
        }
        for axis in self.axes.iter_mut() {
            axis.reach(from, to);
        }
        self.read_ends(reads, to, Some((from, path, work)));
        let whole = self.stretch(from, to, path, work);
        for a in 0..3 {
            let ([one, two], z) = &whole.axes[a];
            let r = self.axes[a].running;
            self.axes[a].running = [r[0] + whole.length, r[1] + one, r[2] + two];
            for o in 0..self.axes[a].origins.len() {
                let (q, mut m) = std::mem::take(&mut self.axes[a].origins[o]);
                self.shift(a, q, whole.centre, z, &mut m);
                self.axes[a].origins[o] = (q, m);
            }
            *work += (self.axes[a].origins.len() * (z.len() * z.len())) as f64;
        }
    }

    /// The trajectory ended at its last state: per window of the table its values (`AxisWindow`), the ends it did not
    /// reach taking the running sums as they stand where `ended` (held to the end or lost: the held part), none
    /// where it ended unresolved or failed before an end.
    pub(crate) fn close(mut self, reads: &Reads, ended: bool) -> Vec<Option<AxisWindow>> {
        (0..reads.windows.len())
            .map(|i| {
                let window = &reads.windows[i];
                for side in 0..2 {
                    if self.ends[i][side].is_none() {
                        if !ended {
                            return None;
                        }
                        self.ends[i][side] = Some(self.end_with(window, None));
                    }
                }
                let [Some(lo), Some(hi)] = &self.ends[i] else { return None };
                let axis = &self.axes[window.axis];
                let q = axis.origin(window.lower);
                Some(AxisWindow {
                    lower: window.lower,
                    origin: axis.centre(q),
                    scale: if axis.grid.is_finite() { axis.scale() } else { 1.0 },
                    one: hi.running[0] - lo.running[0],
                    kappa: hi.running[1] - lo.running[1],
                    kappa2: hi.running[2] - lo.running[2],
                    moments: hi.moments.iter().zip(&lo.moments).map(|(h, l)| h - l).collect(),
                })
            })
            .collect()
    }
}
