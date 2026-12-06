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
//!   Taylor coefficients follow by a two-term recursion; pieces with ω·h ≤ 1, one flow each, `momentum_series`; κ²'s
//!   series is the series' self-convolution, once a piece and axis): z_k = ∫κ·((t − c)/S)^k dt about its centre c,
//!   then added to every origin met by the binomial theorem in y = (t − c)/S + b, b = (c − c_q)/S (`shift`).
//! - **A window end** inside a stretch reads the same pieces' series from the stretch's start to the end, on its own
//!   axis alone: the pieces before the end's whole, the end's own from its start to the end by the powers'
//!   antiderivative there, each piece's moments moved straight to the end's origin c_q (`integrate`) -- no flow and no
//!   series again (LIMIT_A §4.3). Its values go into the table's end store, laid out once from the table.
//! - **A window's values** (`motion_stats::AxisWindow`): ∫1, ∫κ, ∫κ² and its origin's R_j, j ≤ its degree, the
//!   differences between its ends; its `origin` c_q and `scale` S. A window the trajectory did not reach the end of --
//!   lost in or before it -- takes the running sums where the trajectory ended for that end (its held part; empty,
//!   `one` = 0, where both ends are past the loss).

use motion_core::larger;
use crate::step::Path;
use crate::trajectory::Reads;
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
    /// The dropped origins' vectors, kept for the next ones met (no allocation once grown; no number carries over).
    spare: Vec<Vec<f64>>,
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
            if let Some((_, v)) = self.origins.pop_front() {
                self.spare.push(v);
            }
        }
        let first = self.origins.back().map_or_else(|| self.origin(from), |o| o.0 + 1);
        for q in first..=self.origin(to) {
            // a dropped origin's vector taken again where there is one
            let mut moments = self.spare.pop().unwrap_or_default();
            moments.clear();
            moments.resize(self.degree + 1, 0.0);
            self.origins.push_back((q, moments));
        }
    }
    /// Origin q's moments R_j, j < `out.len()`, into `out` (zero where it was never met: an end the trajectory reached
    /// before entering that cell is t = 0's); whether it was met.
    fn moments(&self, q: i64, out: &mut [f64]) -> bool {
        match self.origins.iter().find(|o| o.0 == q) {
            Some(o) => {
                out.copy_from_slice(&o.1[..out.len()]);
                true
            }
            None => {
                out.fill(0.0);
                false
            }
        }
    }
}

/// One piece of a stretch (`Windows::stretch`): its centre c_p, half width h_p and per lab axis the momentum series
/// about c_p (`momentum_series`), its first `terms`, and that series' square's coefficients
/// Q_s = Σ_{n+m=s} K_n K_m, s < 2·terms − 1.
#[derive(Clone, Debug, Default)]
struct Piece {
    centre: f64,
    half: f64,
    terms: usize,
    series: [Vec<f64>; 3],
    squares: [Vec<f64>; 3],
}

/// A trajectory's windows while it runs (module documentation).
#[derive(Clone, Debug)]
pub(crate) struct Windows {
    axes: [Axis; 3],
    binomial: Vec<Vec<f64>>,
    /// Per window of the table, per end (lower, upper): the running integrals there, and whether it was read.
    running: Vec<[[f64; 3]; 2]>,
    read: Vec<[bool; 2]>,
    /// The ends' moments, laid out from the table: window i's lower end's R_j, j ≤ its degree, from `offsets[i]`, its
    /// upper end's right after.
    offsets: Vec<usize>,
    moments: Vec<f64>,
    /// Per axis and side the table's windows by that end's time, and the next one to come.
    order: [[Vec<usize>; 2]; 3],
    next: [[usize; 2]; 3],
    /// The work area, kept from step to step (no allocation a step, LIMIT_A §4.3). No number carries from one
    /// stretch to the next.
    area: Area,
}

/// `Windows`' work area: the stretch's pieces (`Windows::stretch`), its integrals about its centre (per axis ∫κ, ∫κ²
/// and z_k), `integrate`'s buffers.
#[derive(Clone, Debug, Default)]
struct Area {
    /// The pieces' places, kept at the most a stretch has had (their series' vectors with them); the stretch at hand's
    /// are the first `count`.
    pieces: Vec<Piece>,
    count: usize,
    centre: f64,
    whole: [([f64; 2], Vec<f64>); 3],
    buffers: Buffers,
}

impl Windows {
    /// The running sums of the table `reads`: per axis the grid of its longest half window, the degree its largest;
    /// the end store laid out for the table's windows.
    pub(crate) fn new(reads: &Reads) -> Windows {
        let axes: [Axis; 3] = std::array::from_fn(|a| {
            let own = reads.windows.iter().filter(|w| w.axis == a);
            let (half, degree) = own.fold((0.0_f64, 0usize), |(h, d), w| (h.max(0.5 * (w.upper - w.lower)), d.max(w.degree)));
            Axis { running: [0.0; 3], grid: if half > 0.0 { half } else { f64::INFINITY }, degree, origins: VecDeque::new(), spare: Vec::new() }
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
        let mut offsets = Vec::with_capacity(reads.windows.len());
        let mut size = 0;
        for w in &reads.windows {
            offsets.push(size);
            size += 2 * (w.degree + 1);
        }
        let n = reads.windows.len();
        let mut w = Windows {
            axes,
            binomial: binomial(largest),
            running: vec![[[0.0; 3]; 2]; n],
            read: vec![[false; 2]; n],
            offsets,
            moments: vec![0.0; size],
            order,
            next: [[0; 2]; 3],
            area: Area::default(),
        };
        // The ends at t = 0 (a window cut there): all zero.
        w.read_ends(reads, 0.0, None);
        w
    }

    /// The ends at or before `to` not yet read, from their stretch's start (`from_start`: the stretch begun there,
    /// its pieces in `area` (`stretch`), and the work; none: t = 0, where every sum is zero).
    fn read_ends(&mut self, reads: &Reads, to: f64, mut from_start: Option<(f64, &mut Area, &mut f64)>) {
        for a in 0..3 {
            for side in 0..2 {
                while let Some(&i) = self.order[a][side].get(self.next[a][side]) {
                    let window = &reads.windows[i];
                    let at = if side == 0 { window.lower } else { window.upper };
                    if at > to {
                        break;
                    }
                    let m = window.degree + 1;
                    let off = self.offsets[i] + side * m;
                    let out = &mut self.moments[off..off + m];
                    let axis = &self.axes[a];
                    self.running[i][side] = match &mut from_start {
                        None => {
                            out.fill(0.0);
                            [0.0; 3]
                        }
                        Some((from, area, work)) => {
                            let at = at.max(*from);
                            let q = axis.origin(window.lower);
                            let met = axis.moments(q, out);
                            let mut sums = [0.0; 2];
                            let Area { pieces, count, buffers, .. } = &mut **area;
                            let z = if met { out } else { &mut [][..] };
                            integrate(&self.binomial, axis.scale(), &pieces[..*count], a, (*from, at), false, axis.centre(q), &mut sums, z, buffers, work);
                            let r = axis.running;
                            [r[0] + (at - *from), r[1] + sums[0], r[2] + sums[1]]
                        }
                    };
                    self.read[i][side] = true;
                    self.next[a][side] += 1;
                }
            }
        }
    }

    /// The path's stretch [from, to]: cut into pieces of half width h with ω·h ≤ 1 (ω the reference's largest rate
    /// √((ħ/m)|λ|)), each piece's momentum series about its centre c_p (`momentum_series`, one flow) and its square
    /// kept in `area.pieces`, and the stretch's integrals about its centre c = (from + to)/2 into `area` (`integrate`,
    /// every piece whole). `work` takes a flow and the recursion per piece, the squares and the sums.
    fn stretch(&self, from: f64, to: f64, path: &Path, work: &mut f64, area: &mut Area) {
        let hm = path.hbar_over_mass;
        let rate = path.reference.curvatures.iter().map(|l| (hm * l.abs()).sqrt()).fold(0.0, larger);
        let h = 0.5 * (to - from);
        let count = if h > 0.0 { (rate * h).ceil().max(1.0) as usize } else { 0 };
        let Area { pieces, count: used, centre, whole, buffers } = area;
        // the pieces' places kept from stretch to stretch, their series' too: grown, never shrunk
        if pieces.len() < count {
            pieces.resize_with(count, Piece::default);
        }
        *used = count;
        let pieces = &mut pieces[..count];
        let hp = h / count.max(1) as f64;
        for (p, piece) in pieces.iter_mut().enumerate() {
            let cp = from + (2 * p + 1) as f64 * hp;
            (piece.centre, piece.half) = (cp, hp);
            let terms = momentum_series(path, cp, hp, &mut piece.series, work);
            piece.terms = terms;
            // the self-convolution Q_s = Σ_{n+m=s} K_n K_m, its symmetry used
            for (k, q) in piece.series.iter().zip(piece.squares.iter_mut()) {
                q.clear();
                q.resize(2 * terms - 1, 0.0);
                // over slices (one contiguous multiply-add run per n, no per-place bounds check): the same sums in the
                // same order
                for n in 0..terms {
                    q[2 * n] += k[n] * k[n];
                    let twice = 2.0 * k[n];
                    for (qs, km) in q[2 * n + 1..n + terms].iter_mut().zip(&k[n + 1..terms]) {
                        *qs += twice * km;
                    }
                }
            }
            *work += (3 * terms * (terms + 1) / 2) as f64;
        }
        *centre = 0.5 * (from + to);
        for (a, (sums, z)) in whole.iter_mut().enumerate() {
            *sums = [0.0; 2];
            z.clear();
            z.resize(self.axes[a].degree + 1, 0.0);
            integrate(&self.binomial, self.axes[a].scale(), pieces, a, (from, to), true, *centre, sums, z, buffers, work);
        }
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
        self.stretch(from, to, path, work, &mut area);
        let t1 = motion_core::parts::mark(motion_core::parts::Part::WindowsStretch, t0);
        self.read_ends(reads, to, Some((from, &mut area, &mut *work)));
        let t2 = motion_core::parts::mark(motion_core::parts::Part::WindowsEnds, t1);
        for a in 0..3 {
            let ([one, two], z) = &area.whole[a];
            let r = self.axes[a].running;
            self.axes[a].running = [r[0] + (to - from), r[1] + one, r[2] + two];
            for o in 0..self.axes[a].origins.len() {
                let (q, mut m) = std::mem::take(&mut self.axes[a].origins[o]);
                self.shift(a, q, area.centre, z, &mut m);
                self.axes[a].origins[o] = (q, m);
            }
            *work += (self.axes[a].origins.len() * (z.len() * (z.len() + 1) / 2)) as f64;
        }
        self.area = area;
        motion_core::parts::mark(motion_core::parts::Part::WindowsShift, t2);
    }

    /// The trajectory ended at its last state: per window of the table its values (`AxisWindow`), the ends it did not
    /// reach taking the running sums as they stand where `ended` (held to the end or lost: the held part), none
    /// where it ended unresolved or failed before an end.
    pub(crate) fn close(mut self, reads: &Reads, ended: bool) -> Vec<Option<AxisWindow>> {
        let mut values = Vec::with_capacity(reads.windows.len());
        for (i, window) in reads.windows.iter().enumerate() {
            let axis = &self.axes[window.axis];
            let q = axis.origin(window.lower);
            let (m, off) = (window.degree + 1, self.offsets[i]);
            if !ended && !(self.read[i][0] && self.read[i][1]) {
                values.push(None);
                continue;
            }
            for side in 0..2 {
                if !self.read[i][side] {
                    self.running[i][side] = axis.running;
                    axis.moments(q, &mut self.moments[off + side * m..off + (side + 1) * m]);
                }
            }
            let [lo, hi] = &self.running[i];
            let (lower, upper) = self.moments[off..off + 2 * m].split_at(m);
            values.push(Some(AxisWindow {
                lower: window.lower,
                origin: axis.centre(q),
                scale: if axis.grid.is_finite() { axis.scale() } else { 1.0 },
                one: hi[0] - lo[0],
                kappa: hi[1] - lo[1],
                kappa2: hi[2] - lo[2],
                moments: upper.iter().zip(lower).map(|(h, l)| h - l).collect(),
            }));
        }
        values
    }
}

/// `integrate`'s buffers, kept from stretch to stretch: the powers' integrals P_n, the moments w_j, the powers of b
/// and the reciprocals 1/(n + 1), the last grown to the most terms met.
#[derive(Clone, Debug, Default)]
struct Buffers {
    powers: Vec<f64>,
    w: Vec<f64>,
    b: Vec<f64>,
    reciprocals: Vec<f64>,
}

/// The integrals over [from, upto] on lab axis a of the stretch whose pieces are `pieces` (`Windows::stretch`, begun
/// at `from`), added into `sums` (∫κ, ∫κ²) and `z` (z_k = ∫κ((t − c)/S)^k dt about the centre c, k < z.len(); none
/// where empty): on a piece about c_p, κ_a(c_p + σ) = Σ_n K_n σ^n and κ_a² = Σ_s Q_s σ^s give ∫κ, ∫κ² and
/// w_j = ∫κ(σ/S)^j dσ by the powers' integrals P_n = ∫σ^n dσ over the piece's part in [from, upto], then
/// z_k += Σ_{j ≤ k} C(k, j) b^{k−j} w_j, b = (c_p − c)/S. `whole`: every piece whole, P_n = 2h^{n+1}/(n + 1) (n even,
/// else 0, its terms not taken); otherwise the pieces before the one `upto` lies in whole and that one from its start
/// to upto, P_n = (σ^{n+1} − (−h)^{n+1})/(n + 1), σ = upto − c_p -- the same series, exact to round-off on |σ| ≤ h.
/// `work` takes the sums per piece.
#[allow(clippy::too_many_arguments)]
fn integrate(binomial: &[Vec<f64>], scale: f64, pieces: &[Piece], a: usize, (from, upto): (f64, f64), whole: bool, c: f64, sums: &mut [f64; 2], z: &mut [f64], buffers: &mut Buffers, work: &mut f64) {
    let Some(first) = pieces.first() else { return };
    if !(upto > from) {
        return;
    }
    // The piece `upto` lies in (the last where past them all); every piece before it whole.
    let last = if whole { pieces.len() - 1 } else { ((((upto - from) / (2.0 * first.half)).floor().max(0.0)) as usize).min(pieces.len() - 1) };
    let m = z.len();
    let Buffers { powers, w, b: bp, reciprocals } = buffers;
    let unit = 1.0 / scale;
    for (p, piece) in pieces.iter().enumerate().take(last + 1) {
        let (cp, hp, terms) = (piece.centre, piece.half, piece.terms);
        let top = (2 * terms - 1).max(terms + m);
        while reciprocals.len() < top {
            reciprocals.push(1.0 / (reciprocals.len() + 1) as f64);
        }
        powers.clear();
        powers.resize(top, 0.0);
        // a whole piece's odd powers integrate to zero: only even n taken (step 2), the odd P_n left zero
        let full = !(whole || p < last);
        let step = if full { 1 } else { 2 };
        if full {
            let sigma = upto - cp;
            let (mut x, mut y) = (sigma, -hp);
            for (v, r) in powers.iter_mut().zip(reciprocals.iter()) {
                *v = (x - y) * r;
                x *= sigma;
                y *= -hp;
            }
        } else {
            let (mut x, h2) = (2.0 * hp, hp * hp);
            for n in (0..top).step_by(2) {
                powers[n] = x * reciprocals[n];
                x *= h2;
            }
        }
        let (k, q) = (&piece.series[a][..terms], &piece.squares[a]);
        sums[0] += (0..terms).step_by(step).map(|n| k[n] * powers[n]).sum::<f64>();
        sums[1] += (0..q.len()).step_by(step).map(|s| q[s] * powers[s]).sum::<f64>();
        // w_j about c_p in units of S: n outside, one accumulator per j (a whole piece's n + j even only)
        w.clear();
        w.resize(m, 0.0);
        for (n, &kn) in k.iter().enumerate() {
            let first = if full { 0 } else { n % 2 };
            for j in (first..m).step_by(step) {
                w[j] += kn * powers[n + j];
            }
        }
        let mut u = 1.0;
        for wj in w.iter_mut() {
            *wj *= u;
            u *= unit;
        }
        // then to c: b's powers once
        let b = (cp - c) * unit;
        bp.clear();
        bp.resize(m, 1.0);
        for i in 1..m {
            bp[i] = bp[i - 1] * b;
        }
        for (kk, zk) in z.iter_mut().enumerate() {
            *zk += (0..=kk).map(|j| binomial[kk][j] * bp[kk - j] * w[j]).sum::<f64>();
        }
        *work += ((top + terms + q.len() + terms * m).div_ceil(step) + m * (m + 1) / 2 + 2 * m) as f64;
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
