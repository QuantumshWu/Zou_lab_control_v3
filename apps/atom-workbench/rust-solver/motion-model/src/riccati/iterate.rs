//! The one fixed-point rule of the exact fold (spec `16_refold_paths.md` §3.2–§3.4; PLAN_FINAL §3.7 映射与次数),
//! shared by the map, every solve of 𝒮 and the dual: x ← g(x), its first iterate x₁ given in closed form (the
//! iteration's first order from x = 0: the map's second-order fold (−B_F·C_S) ⊘ (μ_f − μ_s), a solve's
//! G ⊘ (μ_f − μ_s) -- no product with a zero matrix), the second plain g(x₁) (so q̂ = ‖x₂ − x₁‖/‖x₁‖ is the plain
//! map's, and every solve's second step holds the refill N(Y)), Anderson(5)'s mixing from the third (Walker–Ni 2011).
//!
//! - **Stop** from step `least` on (2 for the map, the dual and a solve of 𝒮), at the first of: the last ratio
//!   of successive changes below `MAP_AGAIN`, the last change at round-off (≤ γ_d·‖x‖, `units::rounding`). The
//!   iterate before the last, x_k, is the map's and the dual's value, with what g made at x_k beside it (the map's
//!   Z_S, so Λ_k comes with no product of its own; the dual's V); x_{k+1} only for the reading. A solve of 𝒮 takes
//!   x_{k+1} itself (the prototype's, `riccati::solve_s`), booked by `after_last`. The error read k
//!   against k + 1: d_k = ‖x_{k+1} − x_k‖ relative to x_k, the ratio c to the change before, booked
//!   d_k/(1 − max(c, MAP_AGAIN)) (`before_last`: the change and the geometric tail beyond it at the stop's bound on the
//!   tail's ratio; spec 16 §3.2–§3.3).
//! - **Not converged** (the node unseparated): an iterate not finite, or no new least change over `STALLED_WINDOWS` whole Anderson
//!   windows, 4·(m + 1) = 24 steps: the span is counted in Anderson(5)'s memory length m + 1 = 6 (the iterates one
//!   least-squares step mixes) -- Anderson's change need not fall every step (its window restarts), and on R4's walks
//!   a converging node reached a new least within four windows while one window was too short (S.status 升级 1).

use motion_core::{units, Lu, Mat, Work, COMPLEX, C64, MOVED};

/// The constants of the rule (`motion_core::units`, spec 10 §1).
pub(super) use motion_core::units::{ANDERSON, MAP_AGAIN, STALLED_WINDOWS};

/// A stopped fixed-point iteration: its last iterate x_{k+1} (`next`) and the one before, x_k (`x`), what g made
/// beside its value at x_k (`aux`), the change d_k relative to x_k, the ratio of its last two changes, the ratio at
/// its second step (q̂ = ‖x₂ − x₁‖/‖x₁‖), and its steps.
pub struct Iterated<A> {
    pub x: Vec<C64>,
    pub next: Vec<C64>,
    pub aux: A,
    pub relative: f64,
    pub ratio: f64,
    pub first_ratio: f64,
    pub steps: usize,
}

/// The Frobenius norm of a flat vector. Work: 3 per element (counted by the callers' sums).
pub(super) fn frobenius(x: &[C64]) -> f64 {
    x.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// The error of the iterate before the last, x_k, from the same x and c: the last change and the tail beyond it,
/// bounded by the stop's own guarantee on the tail's ratio -- every ratio past the stop below `MAP_AGAIN`, and the
/// last read c where it is larger -- x/(1 − max(c, MAP_AGAIN)) (the coordinator's ruling of 2026-11-25: at k = 1 the
/// read c is q̂, the first step's size, not the tail's ratio), without bound where c ≥ 1.
pub fn before_last(x: f64, c: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else if c >= 1.0 {
        f64::INFINITY
    } else {
        x / (1.0 - c.max(MAP_AGAIN))
    }
}

/// The error of the last iterate x_{k+1} from its own last change x relative to it and the ratio c of its last two
/// changes: x·max(1, c/(1 − c)), the geometric tail past it at its own ratio, without bound where c ≥ 1 (the
/// prototype's `grown`, impl-s refold.rs l.1069–1080: a solve of 𝒮's value and error).
pub fn after_last(x: f64, c: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else if c >= 1.0 {
        f64::INFINITY
    } else {
        x * (c / (1.0 - c)).max(1.0)
    }
}

/// The iteration x ← g(x) from its first iterate `first` by the module's rule, d the sector's dimension (the rounding
/// γ_d), stopping no earlier than step `least` (2: X₁ and X₂ for the map's q̂; a solve of 𝒮's value Y₂ on holds the
/// refill). `g` returns its value, what it made beside it at that x, and its
/// counted work. None where the iteration does not converge. Work: g's and Anderson's, added to `work`.
pub fn fixed_point<A>(
    first: Vec<C64>,
    d: usize,
    least: usize,
    work: &mut Work,
    g: impl FnMut(&[C64]) -> (Vec<C64>, A, Work),
) -> Option<Iterated<A>> {
    fixed_point_with(first, d, least, work, false, g)
}

/// LIMIT-M7 (research, ZLC_M7AND; the selection's prototype only): `fixed_point` with Anderson's normal equations
/// kept up to date by the new column's inner products alone (2k + 1 of them a step, not the (k + 1)² of the whole
/// product) and the window's columns held apart (not copied a step): the same iteration, its Gram matrix summed in
/// another order (round-off).
pub fn fixed_point_m7<A>(
    first: Vec<C64>,
    d: usize,
    least: usize,
    work: &mut Work,
    g: impl FnMut(&[C64]) -> (Vec<C64>, A, Work),
) -> Option<Iterated<A>> {
    fixed_point_with(first, d, least, work, true, g)
}

fn fixed_point_with<A>(
    first: Vec<C64>,
    d: usize,
    least: usize,
    work: &mut Work,
    fast: bool,
    mut g: impl FnMut(&[C64]) -> (Vec<C64>, A, Work),
) -> Option<Iterated<A>> {
    let len = first.len();
    let gamma = units::rounding(d.max(1));
    let mut x = first;
    let size1 = frobenius(&x);
    *work += Work(3.0 * len as f64);
    if !size1.is_finite() {
        return None;
    }
    if crate::limit_a_counters::on() {
        crate::limit_a_counters::FIXED_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let mut anderson = Anderson::new(ANDERSON);
    let mut fast_and = fast.then(|| Fast::new(ANDERSON));
    let mut last = size1;
    let (mut smallest, mut since, mut steps, mut first_ratio) = (size1, 0usize, 1usize, 0.0);
    loop {
        let (gx, aux, w) = g(&x);
        if crate::limit_a_counters::on() {
            crate::limit_a_counters::MAP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        *work += w;
        // The second step plain (q̂ is the plain map's), Anderson's mixing from the third.
        let (next, w) = if steps >= 2 {
            let r = match fast_and.as_mut() {
                Some(f) => f.next(&x, &gx),
                None => anderson.next(&x, &gx),
            };
            motion_core::ws::give_buf(gx);
            r
        } else {
            (gx, Work::default())
        };
        *work += w;
        let mut change2 = 0.0;
        for (a, b) in next.iter().zip(&x) {
            change2 += (*a - *b).norm_sqr();
        }
        let change = change2.sqrt();
        *work += Work((MOVED + 3.0) * len as f64);
        if !change.is_finite() {
            return None;
        }
        let ratio = if last > 0.0 { change / last } else { 0.0 };
        steps += 1;
        if steps == 2 {
            first_ratio = ratio;
        }
        if change < smallest {
            (smallest, since) = (change, 0);
        } else {
            since += 1;
        }
        let size = frobenius(&x);
        *work += Work(3.0 * len as f64);
        if steps >= least && (change <= gamma * size || ratio < MAP_AGAIN || size1 == 0.0) {
            let relative = if size > 0.0 { change / size } else { 0.0 };
            return Some(Iterated { x, next, aux, relative, ratio, first_ratio, steps });
        }
        if since >= STALLED_WINDOWS * (ANDERSON + 1) {
            return None;
        }
        motion_core::ws::give_buf(std::mem::replace(&mut x, next));
        last = change;
    }
}

/// LIMIT-M7: Anderson(m) as `Anderson`, its window's residual differences Δr_j and last residual r_k held as separate
/// vectors (a ring, nothing copied a step) and the normal equations' matrix [ΔR, r_k]†[ΔR, r_k] kept: a step adds
/// one difference (its inner products with the held ones and with the new r_k) and replaces r_k's column.
struct Fast {
    m: usize,
    gs: std::collections::VecDeque<Vec<C64>>,
    /// Δr_0 … Δr_{k−1}, oldest first.
    dr: std::collections::VecDeque<Vec<C64>>,
    /// r_k (empty before the first step).
    r: Vec<C64>,
    /// ⟨Δr_p, Δr_q⟩ for the held differences (k × k, row-major on `cap`), ⟨Δr_p, r_k⟩, ⟨r_k, r_k⟩ unused.
    dd: Vec<C64>,
    dk: Vec<C64>,
}

/// Σ conj(a_i)·b_i, four running sums.
fn dot(a: &[C64], b: &[C64]) -> C64 {
    let mut acc = [C64::ZERO; 4];
    let chunks = a.len() / 4;
    for c in 0..chunks {
        for l in 0..4 {
            let i = 4 * c + l;
            acc[l] = acc[l].mul_add(a[i].conj(), b[i]);
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for i in 4 * chunks..a.len() {
        s = s.mul_add(a[i].conj(), b[i]);
    }
    s
}

impl Drop for Fast {
    fn drop(&mut self) {
        self.clear();
    }
}

impl Fast {
    fn new(m: usize) -> Fast {
        Fast { m, gs: std::collections::VecDeque::new(), dr: std::collections::VecDeque::new(), r: Vec::new(), dd: Vec::new(), dk: Vec::new() }
    }

    fn clear(&mut self) {
        for v in self.gs.drain(..).chain(self.dr.drain(..)) {
            motion_core::ws::give_buf(v);
        }
        motion_core::ws::give_buf(std::mem::take(&mut self.r));
        self.dd.clear();
        self.dk.clear();
    }

    /// As `Anderson::next`. Work: the residual, 2k + 1 inner products, the k × k solve and the mixing, counted.
    fn next(&mut self, x: &[C64], g: &[C64]) -> (Vec<C64>, Work) {
        let n = x.len();
        let mut work = Work::default();
        let mut r = motion_core::ws::take_buf(n);
        r.extend((0..n).map(|i| g[i] - x[i]));
        let mut gv = motion_core::ws::take_buf(n);
        gv.extend((0..n).map(|i| x[i] + (g[i] - x[i])));
        let held = self.gs.len();
        if held > 0 {
            // The new difference Δr = r − r_k; the oldest let go past m + 1 iterates.
            if held >= self.m + 1 {
                if let Some(v) = self.dr.pop_front() {
                    motion_core::ws::give_buf(v);
                }
                let k = self.dr.len() + 1;
                let mut dd = Vec::with_capacity(k * k);
                for p in 1..k {
                    for q in 1..k {
                        dd.push(self.dd[p * k + q]);
                    }
                }
                self.dd = dd;
            }
            let mut d = motion_core::ws::take_buf(n);
            d.extend(r.iter().zip(&self.r).map(|(a, b)| *a - *b));
            let k = self.dr.len();
            let mut dd = vec![C64::ZERO; (k + 1) * (k + 1)];
            for p in 0..k {
                for q in 0..k {
                    dd[p * (k + 1) + q] = self.dd[p * k + q];
                }
                let z = dot(&self.dr[p], &d);
                dd[p * (k + 1) + k] = z;
                dd[k * (k + 1) + p] = z.conj();
            }
            dd[k * (k + 1) + k] = dot(&d, &d);
            self.dd = dd;
            self.dr.push_back(d);
            work += Work(COMPLEX * ((k + 1) * n) as f64);
        }
        motion_core::ws::give_buf(std::mem::replace(&mut self.r, r));
        self.gs.push_back(gv);
        if self.gs.len() > self.m + 1 {
            if let Some(old) = self.gs.pop_front() {
                motion_core::ws::give_buf(old);
            }
        }
        work += Work((MOVED + 3.0) * n as f64);
        let k = self.gs.len() - 1;
        if k == 0 {
            return (copied(g), work);
        }
        self.dk = (0..k).map(|p| dot(&self.dr[p], &self.r)).collect();
        work += Work(COMPLEX * (k * n) as f64);
        let mut a = Mat::zeros(k, k);
        let mut rhs = Mat::zeros(k, 1);
        for p in 0..k {
            for q in 0..k {
                a[(p, q)] = self.dd[p * k + q];
            }
            rhs[(p, 0)] = self.dk[p];
        }
        let gamma = match Lu::factor(&a) {
            Ok((lu, w)) => {
                work += w;
                let (sol, w) = lu.solve(&rhs);
                work += w;
                sol
            }
            Err(_) => {
                self.clear();
                return (copied(g), work);
            }
        };
        if gamma.data.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            self.clear();
            return (copied(g), work);
        }
        let mut out = motion_core::ws::take_buf(n);
        out.extend_from_slice(&self.gs[k]);
        for j in 0..k {
            let (lo, hi, gj) = (&self.gs[j], &self.gs[j + 1], gamma[(j, 0)]);
            for i in 0..n {
                out[i] = out[i] - (hi[i] - lo[i]) * gj;
            }
        }
        work += Work((COMPLEX + 3.0 * MOVED) * (k * n) as f64);
        (out, work)
    }
}

/// Anderson(m)'s mixing of a fixed-point iteration (Walker–Ni 2011): of the last m + 1 iterates, their images
/// g_j = x_j + r_j (r_j = g(x_j) − x_j) and the residuals' differences Δr_j = r_{j+1} − r_j beside the last residual,
/// as the columns [Δr_0 … Δr_{k−1}, r_k] of one len × (k + 1) matrix; the next iterate the least-squares combination
/// of the last k differences, by its normal equations ΔR†ΔR γ = ΔR†r_k, read off the one product [ΔR, r_k]†[ΔR, r_k].
/// The memory held is the 2(m + 1) vectors of the window and nothing per step (round 17: the reference node's live
/// heap).
struct Anderson {
    m: usize,
    /// g_j, oldest first.
    gs: std::collections::VecDeque<Vec<C64>>,
    /// [Δr_0 … Δr_{k−1}, r_k], len × (k + 1) row-major; empty before the first step.
    right: Mat,
    /// The product [ΔR, r_k]†[ΔR, r_k], (k + 1) × (k + 1).
    gram: Mat,
}

/// LIMIT-K round 7 (item 1): a copy on the thread's resident storage (`motion_core::ws`, ZLC_K7WS).
fn copied(g: &[C64]) -> Vec<C64> {
    let mut v = motion_core::ws::take_buf(g.len());
    v.extend_from_slice(g);
    v
}

impl Drop for Anderson {
    fn drop(&mut self) {
        self.clear();
        motion_core::ws::give(std::mem::take(&mut self.gram));
    }
}

impl Anderson {
    fn new(m: usize) -> Anderson {
        Anderson { m, gs: std::collections::VecDeque::new(), right: Mat::default(), gram: Mat::default() }
    }

    /// Forgets the window (the normal equations singular: it restarts).
    fn clear(&mut self) {
        for v in self.gs.drain(..) {
            motion_core::ws::give_buf(v);
        }
        motion_core::ws::give(std::mem::take(&mut self.right));
    }

    /// The next iterate from x and g(x): plain g(x) where no difference is held yet (the first step) or the normal
    /// equations are singular (the window then restarts). Work: the residual and the window's moves, the product
    /// (k + 1)²·len and the k × k solve, counted.
    fn next(&mut self, x: &[C64], g: &[C64]) -> (Vec<C64>, Work) {
        let n = x.len();
        let mut work = Work::default();
        // r = g − x; the window's columns [Δr…, r] grown by the new difference, the oldest let go past m + 1 iterates.
        let held = self.gs.len();
        let width = self.right.cols;
        let keep_from = usize::from(held >= self.m + 1);
        let cols = if held == 0 { 1 } else { width - keep_from + 1 };
        let mut next = motion_core::ws::zeros(n, cols).into_mat();
        for i in 0..n {
            let r = g[i] - x[i];
            let new = &mut next.data[i * cols..(i + 1) * cols];
            if held > 0 {
                let old = &self.right.data[i * width..(i + 1) * width];
                // The kept differences, then Δr = r − r_k, then r.
                new[..width - 1 - keep_from].copy_from_slice(&old[keep_from..width - 1]);
                new[cols - 2] = r - old[width - 1];
            }
            new[cols - 1] = r;
        }
        motion_core::ws::give(std::mem::replace(&mut self.right, next));
        let mut gv = motion_core::ws::take_buf(n);
        gv.extend((0..n).map(|i| x[i] + (g[i] - x[i])));
        self.gs.push_back(gv);
        if self.gs.len() > self.m + 1 {
            if let Some(old) = self.gs.pop_front() {
                motion_core::ws::give_buf(old);
            }
        }
        work += Work((MOVED * cols as f64 + 3.0) * n as f64);
        let k = self.gs.len() - 1;
        if k == 0 {
            return (copied(g), work);
        }
        work += Mat::adjoint_mul_into(&self.right, &self.right, &mut self.gram);
        let mut a = Mat::zeros(k, k);
        let mut rhs = Mat::zeros(k, 1);
        for p in 0..k {
            for q in 0..k {
                a[(p, q)] = self.gram[(p, q)];
            }
            rhs[(p, 0)] = self.gram[(p, k)];
        }
        let gamma = match Lu::factor(&a) {
            Ok((lu, w)) => {
                work += w;
                let (sol, w) = lu.solve(&rhs);
                work += w;
                sol
            }
            Err(_) => {
                self.clear();
                return (copied(g), work);
            }
        };
        if gamma.data.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            self.clear();
            return (copied(g), work);
        }
        let mut out = motion_core::ws::take_buf(n);
        out.extend((0..n)
            .map(|i| {
                let mut v = self.gs[k][i];
                for j in 0..k {
                    let step = self.gs[j + 1][i] - self.gs[j][i];
                    v = v - step * gamma[(j, 0)];
                }
                v
            }));
        work += Work((COMPLEX + 3.0 * MOVED) * (k * n) as f64);
        (out, work)
    }
}
