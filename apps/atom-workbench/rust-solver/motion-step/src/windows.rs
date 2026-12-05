//! A trajectory's temperature and push windows as running sums (spec `15_stats.md` §1, the old engine's
//! `solve.rs` `Windows` and `estimate.rs` `Shapes`): per lab axis, from t = 0, the running integrals of 1, κ and κ²,
//! and the running moments R_j = ∫κ·y^j dt about a grid of origins; a window's values are the differences of these
//! between its two ends. One pass over the trajectory serves every window of the table, however many there are.
//!
//! - **The grid**: per axis G, the axis's longest half window, and origins o_q = qG, q ≥ 0. A window whose lower end
//!   lies in [o_q, o_q + G) takes origin q; its half width is at most G, so it ends before o_q + 3G, and with
//!   y = (t − c_q)/S, c_q = o_q + S, S = 3G/2, every y it covers lies in [−1, 1]. An origin is met where the trajectory
//!   enters its cell and dropped at o_q + 3G: three at a time, whatever the windows' overlap.
//! - **A stretch** of the trajectory's path (a step, or a step to its loss) is integrated once, exactly to the
//!   round-off, from the path's momentum series (the in-step path is the reference's driven harmonic flow, so its
//!   Taylor coefficients follow by a two-term recursion; pieces with ω·h ≤ 1, one flow each, `momentum_series`):
//!   z_k = ∫κ·((t − c)/S)^k dt about its centre c, then added to every origin met by the binomial theorem in
//!   y = (t − c)/S + b, b = (c − c_q)/S (`shift`). A window end inside a stretch reads the same pieces' series from the
//!   stretch's start to the end: the pieces before the end's whole, the end's own from its start to the end by the
//!   powers' antiderivative there (`Windows::integrate`) -- no flow and no series again (LIMIT_A §4.3).
//! - **A window's values** (`motion_stats::AxisWindow`): ∫1, ∫κ, ∫κ² and its origin's R_j, j ≤ its degree, the
//!   differences between its ends; its `origin` c_q and `scale` S. A window the trajectory did not reach the end of --
//!   lost in or before it -- takes the running sums where the trajectory ended for that end (its held part; empty,
//!   `one` = 0, where both ends are past the loss).

use motion_core::larger;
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
#[derive(Clone, Debug, Default)]
struct Stretch {
    centre: f64,
    length: f64,
    axes: [([f64; 2], Vec<f64>); 3],
}

/// One piece of a stretch (`Windows::stretch`): its centre c_p, half width h_p and per lab axis the momentum series
/// about c_p (`momentum_series`), its first `terms`.
#[derive(Clone, Debug, Default)]
struct Piece {
    centre: f64,
    half: f64,
    terms: usize,
    series: [Vec<f64>; 3],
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
    /// The work area, kept from step to step (no allocation a step, LIMIT_A §4.3): the whole stretch's integrals and
    /// pieces, the window ends' stretches, the power and moment buffers. No number carries from one stretch to the next.
    area: Area,
}

/// `Windows`' work area.
#[derive(Clone, Debug, Default)]
struct Area {
    whole: Stretch,
    pieces: Vec<Piece>,
    made: Vec<(f64, Stretch)>,
    powers: Vec<f64>,
    moments: Vec<f64>,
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
        let mut w = Windows { axes, binomial: binomial(largest), ends: vec![[None, None]; reads.windows.len()], order, next: [[0; 2]; 3], area: Area::default() };
        // The ends at t = 0 (a window cut there): all zero.
        w.read_ends(reads, 0.0, None);
        w
    }

    /// The ends at or before `to` not yet read, from their stretch's start (`from_start`: the stretch begun there,
    /// its pieces in the work area (`stretch`), and the work; none: t = 0, where every sum is zero).
    fn read_ends(&mut self, reads: &Reads, to: f64, from_start: Option<(f64, &mut f64)>) {
        let mut from_start = from_start;
        let mut area = std::mem::take(&mut self.area);
        let mut used = 0;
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
                        Some((from, work)) => {
                            let at = at.max(*from);
                            let k = match area.made[..used].iter().position(|(x, _)| *x == at) {
                                Some(k) => k,
                                None => {
                                    if used == area.made.len() {
                                        area.made.push((at, Stretch::default()));
                                    }
                                    let Area { whole, pieces, made, powers, moments } = &mut area;
                                    made[used].0 = at;
                                    self.integrate(pieces, (*from, at), whole.centre, false, &mut made[used].1, powers, moments, work);
                                    used += 1;
                                    used - 1
                                }
                            };
                            self.end_with(window, Some(&area.made[k].1))
                        }
                    };
                    self.ends[i][side] = Some(end);
                    self.next[a][side] += 1;
                }
            }
        }
        self.area = area;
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

    /// The path's stretch [from, to]: cut into pieces of half width h with ω·h ≤ 1 (ω the reference's largest rate
    /// √((ħ/m)|λ|)), each piece's momentum series about its centre c_p (`momentum_series`, one flow) kept in `pieces`,
    /// and its integrals about its centre c = (from + to)/2 into `out` (`integrate`, every piece whole). `work` takes a
    /// flow and the recursion per piece, and the sums.
    #[allow(clippy::too_many_arguments)]
    fn stretch(&self, from: f64, to: f64, path: &Path, work: &mut f64, out: &mut Stretch, pieces: &mut Vec<Piece>, powers: &mut Vec<f64>, moments: &mut Vec<f64>) {
        let hm = path.hbar_over_mass;
        let rate = path.reference.curvatures.iter().map(|l| (hm * l.abs()).sqrt()).fold(0.0, larger);
        let h = 0.5 * (to - from);
        let count = if h > 0.0 { (rate * h).ceil().max(1.0) as usize } else { 0 };
        // the pieces' places kept from stretch to stretch, their series' too
        pieces.resize_with(count, Piece::default);
        let hp = h / count.max(1) as f64;
        for (p, piece) in pieces.iter_mut().enumerate() {
            let cp = from + (2 * p + 1) as f64 * hp;
            (piece.centre, piece.half) = (cp, hp);
            piece.terms = momentum_series(path, cp, hp, &mut piece.series, work);
        }
        self.integrate(pieces, (from, to), 0.5 * (from + to), true, out, powers, moments, work);
    }

    /// The integrals over [from, upto] of the stretch whose pieces are `pieces` (`stretch`, begun at `from`), about the
    /// centre c, into `out` (its buffers reused): on a piece about c_p, κ_a(c_p + σ) = Σ_n K_n σ^n gives ∫κ, ∫κ² and
    /// w_j = ∫κ(σ/S)^j dσ by the powers' integrals P_n = ∫σ^n dσ over the piece's part in [from, upto], then
    /// z_k = Σ_{j ≤ k} C(k, j) b^{k−j} w_j, b = (c_p − c)/S. `whole`: every piece whole, P_n = 2h^{n+1}/(n + 1) (n even,
    /// else 0); otherwise the pieces before the one `upto` lies in whole and that one from its start to upto,
    /// P_n = (σ^{n+1} − (−h)^{n+1})/(n + 1), σ = upto − c_p -- the same series, exact to round-off on |σ| ≤ h. `work`
    /// takes the sums per piece.
    #[allow(clippy::too_many_arguments)]
    fn integrate(&self, pieces: &[Piece], (from, upto): (f64, f64), c: f64, whole: bool, out: &mut Stretch, powers: &mut Vec<f64>, moments: &mut Vec<f64>, work: &mut f64) {
        let axes = &mut out.axes;
        for (a, (sums, z)) in axes.iter_mut().enumerate() {
            *sums = [0.0; 2];
            z.clear();
            z.resize(self.axes[a].degree + 1, 0.0);
        }
        // The piece `upto` lies in (the last where past them all); every piece before it whole.
        let last = match pieces.first() {
            Some(first) if !whole => ((((upto - from) / (2.0 * first.half)).floor().max(0.0)) as usize).min(pieces.len() - 1),
            _ => pieces.len().saturating_sub(1),
        };
        if upto > from {
            let degree = self.binomial.len() - 1;
            let most = pieces.iter().take(last + 1).map(|p| p.terms).max().unwrap_or(0);
            powers.clear();
            powers.resize(2 * most + degree, 0.0);
            moments.clear();
            moments.resize(degree + 1, 0.0);
            for (p, piece) in pieces.iter().enumerate().take(last + 1) {
                let (cp, hp, terms) = (piece.centre, piece.half, piece.terms);
                let top = 2 * terms + degree;
                if whole || p < last {
                    let mut x = hp;
                    for (n, v) in powers.iter_mut().enumerate().take(top) {
                        *v = if n % 2 == 0 { 2.0 * x / (n + 1) as f64 } else { 0.0 };
                        x *= hp;
                    }
                } else {
                    let sigma = upto - cp;
                    let (mut x, mut y) = (sigma, -hp);
                    for (n, v) in powers.iter_mut().enumerate().take(top) {
                        *v = (x - y) / (n + 1) as f64;
                        x *= sigma;
                        y *= -hp;
                    }
                }
                for (a, (sums, z)) in axes.iter_mut().enumerate() {
                    let k = &piece.series[a][..terms];
                    let scale = self.axes[a].scale();
                    sums[0] += (0..terms).map(|n| k[n] * powers[n]).sum::<f64>();
                    sums[1] += (0..terms).map(|n| k[n] * (0..terms).map(|m| k[m] * powers[n + m]).sum::<f64>()).sum::<f64>();
                    // w_j about c_p in units of S, then to c
                    let w = &mut moments[..z.len()];
                    let mut unit = 1.0;
                    for (j, wj) in w.iter_mut().enumerate() {
                        *wj = unit * (0..terms).map(|n| k[n] * powers[n + j]).sum::<f64>();
                        unit /= scale;
                    }
                    let b = (cp - c) / scale;
                    for (kk, zk) in z.iter_mut().enumerate() {
                        let mut bp = 1.0;
                        let mut acc = 0.0;
                        for j in (0..=kk).rev() {
                            acc += self.binomial[kk][j] * bp * w[j];
                            bp *= b;
                        }
                        *zk += acc;
                    }
                    *work += (terms * terms + terms * (z.len() + 1) + z.len() * z.len()) as f64;
                }
            }
        }
        out.centre = c;
        out.length = upto - from;
    }

    /// A stretch's moments z about its centre c added to origin q's of axis a: with y = (t − c)/S + b,
    /// b = (c − c_q)/S, ∫κ y^j dt = Σ_{k ≤ j} C(j, k) b^{j−k} z_k.
    fn shift(&self, a: usize, q: i64, c: f64, z: &[f64], moments: &mut [f64]) {
        let axis = &self.axes[a];
        let b = (c - axis.centre(q)) / axis.scale();
        for (j, m) in moments.iter_mut().enumerate() {
            let (mut bp, mut sum) = (1.0, 0.0);
            for k in (0..=j).rev() {
                sum += self.binomial[j][k] * bp * z[k];
                bp *= b;
            }
            *m += sum;
        }
    }

    /// The path's stretch [from, to] taken: the ends inside it read, then the whole stretch added to the running
    /// integrals and to every origin met. Work: counted into `work`.
    pub(crate) fn add(&mut self, reads: &Reads, from: f64, to: f64, path: &Path, work: &mut f64) {
        if !(to > from) || reads.windows.is_empty() {
            return;
        }
        let t0 = motion_core::parts::now();
        for axis in self.axes.iter_mut() {
            axis.reach(from, to);
        }
        // The whole stretch first (its pieces kept), then the ends inside it on the same pieces.
        let mut area = std::mem::take(&mut self.area);
        {
            let Area { whole, pieces, powers, moments, .. } = &mut area;
            self.stretch(from, to, path, work, whole, pieces, powers, moments);
        }
        self.area = area;
        let t1 = motion_core::parts::mark(motion_core::parts::Part::WindowsStretch, t0);
        self.read_ends(reads, to, Some((from, work)));
        let area = std::mem::take(&mut self.area);
        let whole = &area.whole;
        let t2 = motion_core::parts::mark(motion_core::parts::Part::WindowsEnds, t1);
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
        self.area = area;
        motion_core::parts::mark(motion_core::parts::Part::WindowsShift, t2);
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

/// The lab momentum's Taylor coefficients about t, κ_a(t + σ) = Σ_n K[a][n]·σ^n, to the round-off over |σ| ≤ h with
/// ω·h ≤ 1: the path's state at t by one flow, then per principal axis the driven harmonic flow's recursion
/// (y' = (ħ/m)κ, κ' = −λy − g, g = the axis's gradient less the drive's component, as `Reference::driven`)
/// y_{n+1} = (ħ/m)κ_n/(n + 1), κ_{n+1} = −(λy_n + g·[n = 0])/(n + 1). Every second term of κ is the one two before
/// times −(ħ/m)λσ²/((n + 1)(n + 2)), at most ½ in size past n = 0, so the tail past two terms within u of the terms'
/// sum is within 2u of it: the series stops there (with ω·h ≤ 1 the terms fall as 1/n!, below the round-off by
/// n ≈ 20), or where its sum is no number. Returns the terms, `out` grown to them; `work` takes the flow and the
/// recursion.
fn momentum_series(path: &Path, t: f64, h: f64, out: &mut [Vec<f64>; 3], work: &mut f64) -> usize {
    let (r, kappa, flow) = path.at(t);
    *work += flow.0;
    let reference = &path.reference;
    let hm = path.hbar_over_mass;
    let mut terms = 2;
    for i in 0..3 {
        let e = &reference.axes[i];
        let d = [r[0] - reference.p[0], r[1] - reference.p[1], r[2] - reference.p[2]];
        let (mut y, lambda) = (e[0] * d[0] + e[1] * d[1] + e[2] * d[2], reference.curvatures[i]);
        let g = reference.gradients[i] - (e[0] * path.drive[0] + e[1] * path.drive[1] + e[2] * path.drive[2]);
        // the principal axis's series in out[i], turned to the lab axes below
        let k = &mut out[i];
        k.clear();
        k.push(e[0] * kappa[0] + e[1] * kappa[1] + e[2] * kappa[2]);
        let (mut size, mut hn) = (k[0].abs(), 1.0);
        let mut n = 0;
        loop {
            let next = -(lambda * y + if n == 0 { g } else { 0.0 }) / (n + 1) as f64;
            y = hm * k[n] / (n + 1) as f64;
            n += 1;
            hn *= h;
            k.push(next);
            size += (next * hn).abs();
            if n >= 2 && (k[n].abs() * hn + k[n - 1].abs() * hn / h) <= motion_core::units::UNIT_ROUNDOFF * size || !size.is_finite() {
                break;
            }
        }
        terms = terms.max(n + 1);
        *work += 6.0 * n as f64;
    }
    for k in out.iter_mut() {
        k.resize(terms, 0.0);
    }
    for n in 0..terms {
        let principal = [out[0][n], out[1][n], out[2][n]];
        for a in 0..3 {
            out[a][n] = (0..3).map(|i| reference.axes[i][a] * principal[i]).sum();
        }
    }
    *work += (9 * terms) as f64;
    terms
}

#[cfg(test)]
mod tests;
