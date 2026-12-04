//! The model error of the populations (FINAL_8state_pipeline §2.7; CHECK_8state_model_error.md §5 the reading, §7.4
//! the early signal; the research prototype `check8.rs` `sparse`, ported without its switches). Owner of the rows' A.
//!
//! - **Input**: the trajectories of a pilot level, read through the one reading path (`Tally::keep_paths`, FINAL
//!   §2.5): each one's start (t = 0), its (r, κ) at the places of the grid while it is held (`Reading::places`, taken
//!   by the level's runs, `Trajectory::run_placed`), its last output read and its loss. **The invariant** (FINAL §2.7,
//!   corrected in step 13): the readings booked are of trajectories of the result -- those of the level the pilot
//!   stands on, which the product reuses -- so a shown row's model error E[held·Δρ] carries their held share. Each
//!   level the pilot reads, then the level it stands on, gives the reading its trajectories (`Reading::on`); readings
//!   of other trajectories are let go (a level left read only for its own prices).
//! - **The points lie on a grid in time of their own** (CHECK8 §5.3: the reading's error is almost all between the
//!   trajectories; many trajectories at few points each, not few at many; step 15): the places k·Δ while held, Δ G's
//!   own slowest relaxation time 1/|Re λ| (λ the eigenvalue of Λ_G next to the steady state's zero) at the first
//!   group's starts, the shortest of them -- a start, not a constant: no point count and no grid follows the outputs.
//!   **The rungs**: every 2^L-th place, L = 0, 1, … while 2^L·Δ is within the run (rung 0 alone where Δ is not): the
//!   same points, so a coarser rung costs no point more and its readings and their standard errors are measured on
//!   the same trajectories.
//! - **Each point** (`point`), at its (r, κ, t): G's node (the point fold, with its lift) and its Liouvillian Λ_G
//!   (Ĝ the rest slot with the Doppler frame, `series::rest`; its jumps, every element pair within a component); G's
//!   steady state g (Λ_G·g = 0, tr g = 1: the LU of Λ_G with its first row the trace's); the 32-state model F's node
//!   and its zero-frequency series (`series`); per order m of `ORDERS` the steady state p_m of S_m, p_m = g + d_m,
//!   S_m·d_m = −S_m·g with tr d_m = 0, by GMRES preconditioned by that LU; Λ_G's eigen-decomposition.
//! - **Each trajectory, on each rung**, carries its deviation from point to point by G's own slow relaxation, exactly
//!   between two points: δ ← d + e^{Λ_G Δ}(δ − d), d and Λ_G the earlier point's, δ = 0 at the start; at an output,
//!   δ is carried by the same formula from the rung's last point at or before it (its decomposition reused, no steady
//!   state solved there) and read N_m(g + δ_m) − N_G(g) on that point's series, per state -- N_m the populations of the
//!   series at order m (`Series::populations`), N_G G's own (its ground diagonal and the lift's excited diagonal,
//!   `ground_populations`).
//! - **At each output, rung and state**, over the trajectories counted there (those held, read; those lost before it,
//!   zero: a shown row is E[held·ρ]), summed as each group is read, in the trajectories' order (`Sums`: the memory is
//!   the outputs' times the rungs', whatever the trajectories): the reading = the mean at m = 4; its own error = its
//!   interval's half width -- Student t at ν = n − 1 at one look times its standard error, the ledger's own interval
//!   (`looks::quantile`) -- + |mean at m = 6 − mean at m = 4| (the series' next order); A = |reading| + its own error.
//! - **How many trajectories and which rung** (`Reading::more`), by the least total work: every trajectory of the
//!   level first read on rung 0 (a sparse point on each beats dense points on a few: CHECK8 §5), then per rung L from the finest every group has (`finest`) up and per m groups more of
//!   the level's trajectories (m = 0 through those left), the work = the product's count -- `price` on the account of
//!   rung L with its standard errors carried m groups on as N^{−1/2} -- times the work of a product trajectory, plus
//!   the m groups' reading on rung L: their points and their outputs' readings counted on their paths, at the work a
//!   point and a reading have taken so far. Where some m > 0 costs less than stopping on any rung, the m groups of the
//!   least are read on its rung and the price is taken again (one price a decision: at 1001 outputs a price is a
//!   ledger of 40000 looks); else the rung of the least is booked. One formula whether A is above the cap or below it.
//!   A ledger with no count at any reading (no room at that level: tilt0's first level, its loss's step error 4.4
//!   targets) prices every candidate alike, and the reading waits for the next (FINAL §2.7).
//! - **The booking**: min(A, ε/√2) in the account (FINAL §2.6: the step error and the statistics keep the room
//!   √(ε² − ε²/2)); the true A is reported. The cap is the chase's own booking, not a verdict: no words are said for
//!   it (FINAL §2.7, step 13). Where the whole account of a look is beyond its target, the ledger's flag says so with
//!   its parts; a model error past the cap within the target is a number in the ledger's items alone.
//! - **The early signal** (CHECK8 §7.4): on the first group's starts, where the next order's change of the frozen
//!   reading, max_s |Z₆ − Z₄|, exceeds the reading itself, max_s |Z₄ − G| (Z_m = N_m(p_m)), the series does not converge
//!   there: flagged `MODEL_INVALID` at once (the interim checkpoints carry it).
//! - **Failures** are reported, never hidden: F not built or a point not made (an eigen-decomposition, G's steady
//!   state, or a GMRES that does not reach its tolerance) leaves the trajectory out, flagged `MODEL_READ_FAILED` with
//!   its count and first reason; no trajectory read leaves the rows unmeasured (`looks::UNMEASURED`).
//! - Known limits (FINAL §2.7, in the result's notes): the reading does not condition on the internal state's
//!   correlation with the motion; on fast atoms it reads about 8–9 % short (no path-dependent order). A rung's
//!   readings differ from a finer one's by the grid itself; that difference is not booked (measured, step 15).

mod series;

use crate::looks::{quantile, ModelAccount, MODEL_INVALID, MODEL_READ_FAILED};
use crate::setup::Setup;
use motion_atom::STATES;
use motion_core::units::{GROUP, MOST_TRAJECTORIES, POPULATION_TARGET, UNIT_ROUNDOFF};
use motion_core::{eig_no_kappa, gmres, larger, Eig, Lu, Mat, Vec3, Work, C64, COMPLEX, ELEMENTARY, MOVED};
use motion_model::{memory_at, Making, Model, Node, Retained};
use motion_stats::Quantity;
use rayon::prelude::*;
use series::{components, normalize, rest, Series};
use std::sync::Arc;

/// The series' orders read (module documentation): m = 4 the reading (one order more than G's second-order fold),
/// m = 6 the next, for the reading's own error.
pub(crate) const ORDERS: [usize; 2] = [4, 6];

/// GMRES's relative residual for the steady states: √u. The solve's error enters a reading as at most that share of
/// d (the LU of Λ_G is the operator's dominant part, so the preconditioned residual is the relative error), eight
/// orders below the share of ε a reading resolves; u itself the recursively updated residual does not reliably reach.
fn tolerance() -> f64 {
    UNIT_ROUNDOFF.sqrt()
}

/// A trajectory's path on a pilot level (module documentation).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Path {
    pub number: u64,
    /// (t, r, κ): the start at t = 0, then its places k·Δ while held, k = 1, 2, … in order.
    pub points: Vec<(f64, Vec3, Vec3)>,
    /// The last output it was read at (0 where none): it is held at every output up to it.
    pub reached: f64,
    /// Where it was lost: it counts zero at the outputs from then on.
    pub lost: Option<f64>,
}

impl Path {
    /// Its points on rung L: every 2^L-th.
    fn on_rung(&self, rung: usize) -> usize {
        self.points.len().div_ceil(1 << rung)
    }
}

/// One point's parts (module documentation).
struct Point {
    g: Vec<C64>,
    /// Per order d_m = p_m − g.
    d: [Vec<C64>; 2],
    /// N_G(g).
    ground: [f64; STATES],
    series: Series,
    /// Λ_G's decomposition, for the carry.
    eig: Eig,
    /// Per order the populations' rows before normalization (`Series::population_rows`) on Λ_G's right eigenvectors,
    /// and on g + d_m: a reading at any time after the point is a product of these (`Point::reading`).
    modal: [Mat; 2],
    settled: [Vec<C64>; 2],
}

/// F, the 32-state model (every state retained), built for the request as G is (`build_g`). Work: the build's, not
/// returned.
fn build_f(setup: &Setup, duration: f64) -> Result<Model, String> {
    let memory = |node: &Node, blocks: &[Vec<usize>]| memory_at(node, blocks);
    let all = Retained { states: (0..STATES).collect() };
    Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), all, duration, &memory).map(|(m, _)| m)
}

/// The Liouvillian (n² × n², ρ row-major) of Ĝ and the jumps: −i(Ĝρ − ρĜ†) + Σ_c L_c ρ L_c†, every element pair
/// within a component. Work: the elements set.
fn liouvillian(g: &Mat, jumps: &[Vec<(usize, usize, C64)>]) -> (Mat, Work) {
    let n = g.rows;
    let nn = n * n;
    let mut l = Mat::zeros(nn, nn);
    let mut count = 0usize;
    for i in 0..n {
        for j in 0..n {
            let row = i * n + j;
            for k in 0..n {
                let x = g.data[i * n + k];
                if x != C64::ZERO {
                    l.data[row * nn + k * n + j] = l.data[row * nn + k * n + j] - C64::I * x;
                }
                let y = g.data[j * n + k].conj();
                if y != C64::ZERO {
                    l.data[row * nn + i * n + k] = l.data[row * nn + i * n + k] + C64::I * y;
                }
                count += 2;
            }
        }
    }
    for c in jumps {
        for &(i, k, x) in c {
            for &(j, m, y) in c {
                let at = (i * n + j) * nn + k * n + m;
                l.data[at] = l.data[at].mul_add(x, y.conj());
                count += 1;
            }
        }
    }
    (l, Work(count as f64 * COMPLEX + (nn * nn) as f64 * MOVED))
}

/// G's physical populations of a ground density matrix ρ (n², row-major), indexed by the atom's states: its ground
/// diagonal and, through the node's lift M, the diagonal of M ρ M† on the fold's Q states; normalized. Work: the
/// products.
fn ground_populations(node: &Node, model: &Model, rho: &[C64]) -> ([f64; STATES], Work) {
    let n = node.dimension();
    let mut p = [0.0; STATES];
    for i in 0..n {
        p[i] = rho[i * n + i].re;
    }
    let mut work = Work::default();
    if let Some((lift, _)) = node.lift() {
        let q = lift.len() / n;
        let m = Mat { rows: q, cols: n, data: lift.to_vec() };
        let (mr, w1) = Mat::mul(&m, &Mat { rows: n, cols: n, data: rho.to_vec() });
        work += w1;
        for (k, &s) in model.fold_plan().q.iter().enumerate().take(q) {
            p[s] = (0..n).fold(C64::ZERO, |acc, j| acc.mul_add(mr.data[k * n + j], m.data[k * n + j].conj())).re;
        }
        work += Work((q * n) as f64 * COMPLEX);
    }
    normalize(&mut p);
    (p, work)
}

/// The point at (t, r, κ) (module documentation); with `frozen`, also N_m(p_m) − N_G(g). Err where a part fails.
/// Work: the nodes' and every part's.
fn point(g_model: &Model, f_model: &Model, hbar_over_mass: f64, (t, r, kappa): (f64, Vec3, Vec3), frozen: bool) -> Result<(Point, Option<[[f64; STATES]; 2]>, Work), String> {
    let making = Making { lift: true, ..Making::default() };
    let node = g_model.point_node(r, kappa, t, making)?;
    let mut work = node.work();
    let n = node.dimension();
    let n2 = n * n;
    let (lambda, w) = liouvillian(&rest(&node, g_model, kappa, hbar_over_mass), &components(&node));
    work += w;
    // Λ_G with its first row the trace's: its LU solves the steady state and preconditions the series' solves.
    let mut traced = lambda.clone();
    for j in 0..n2 {
        traced.data[j] = C64::ZERO;
    }
    for i in 0..n {
        traced.data[i * n + i] = C64::ONE;
    }
    let (lu, w) = Lu::factor(&traced).map_err(|e| format!("G 的刘维尔算子奇异（第 {} 列）", e.column))?;
    work += w;
    let mut unit = Mat::zeros(n2, 1);
    unit.data[0] = C64::ONE;
    let (g, w) = lu.solve(&unit);
    work += w;
    let g = g.data;
    let (ground, w) = ground_populations(&node, g_model, &g);
    work += w;
    let f_node = f_model.point_node(r, kappa, t, Making::default())?;
    work += f_node.work();
    let (series, w) = Series::new(&f_node, f_model, kappa, hbar_over_mass, n)?;
    work += w;
    let solve = |x: Vec<C64>| -> (Vec<C64>, Work) {
        let mut b = Mat { rows: n2, cols: 1, data: x };
        b.data[0] = C64::ZERO;
        let (y, w) = lu.solve(&b);
        (y.data, w)
    };
    let as_mat = |x: &[C64]| Mat { rows: n, cols: n, data: x.to_vec() };
    let mut d: [Vec<C64>; 2] = Default::default();
    for (k, &m) in ORDERS.iter().enumerate() {
        let (sg, w) = series.apply(&as_mat(&g), m);
        work += w;
        let (b, w) = solve(sg.data.iter().map(|z| -*z).collect());
        work += w;
        let mut op = |x: &[C64]| {
            let (s, w1) = series.apply(&as_mat(x), m);
            let (y, w2) = solve(s.data);
            (y, w1 + w2)
        };
        let (solved, w) = gmres(&mut op, &b, tolerance());
        work += w;
        if !(solved.residual <= tolerance()) {
            return Err(format!("{m} 阶稳态的 GMRES 在 {} 次后残差 {:.1e}，未到 {:.1e}", solved.calls, solved.residual, tolerance()));
        }
        d[k] = solved.x;
    }
    let (eig, w) = eig_no_kappa(&lambda).map_err(|e| format!("G 的刘维尔算子分解失败：{e:?}"))?;
    work += w;
    let mut modal: [Mat; 2] = Default::default();
    let mut settled: [Vec<C64>; 2] = Default::default();
    for (k, &m) in ORDERS.iter().enumerate() {
        let (rows, w) = series.population_rows(m);
        work += w;
        let (x, w) = Mat::mul(&rows, &eig.right);
        work += w;
        modal[k] = x;
        let p: Vec<C64> = g.iter().zip(&d[k]).map(|(a, b)| *a + *b).collect();
        let (x, w) = rows.apply(&p);
        work += w;
        settled[k] = x;
    }
    let point = Point { g, d, ground, series, eig, modal, settled };
    let frozen = if frozen {
        let mut z = [[0.0; STATES]; 2];
        for (k, &m) in ORDERS.iter().enumerate() {
            let p: Vec<C64> = point.g.iter().zip(&point.d[k]).map(|(a, b)| *a + *b).collect();
            let (np, w) = point.series.populations(&as_mat(&p), m);
            work += w;
            for s in 0..STATES {
                z[k][s] = np[s] - point.ground[s];
            }
        }
        Some(z)
    } else {
        None
    };
    Ok((point, frozen, work))
}

impl Point {
    /// δ carried over Δ on this point's generator: d + e^{Λ_G Δ}(δ − d) (order k's d). Work: the two products and the
    /// exponentials.
    fn carry(&self, delta: &[C64], k: usize, dt: f64) -> (Vec<C64>, Work) {
        let x: Vec<C64> = delta.iter().zip(&self.d[k]).map(|(a, b)| *a - *b).collect();
        let (mut y, w1) = self.eig.left.apply(&x);
        for (yk, l) in y.iter_mut().zip(&self.eig.values) {
            *yk = *yk * (*l * C64::real(dt)).exp();
        }
        let (z, w2) = self.eig.right.apply(&y);
        let n = z.len() as f64;
        (z.iter().zip(&self.d[k]).map(|(a, b)| *a + *b).collect(), w1 + w2 + Work(n * (ELEMENTARY + 2.0 * COMPLEX)))
    }

    /// δ's modes y = W(δ − d) on Λ_G's left eigenvectors (order k's d): δ carried over s is d + V·(e^{λs} ⊙ y).
    /// Work: the product.
    fn modes(&self, delta: &[C64], k: usize) -> (Vec<C64>, Work) {
        let x: Vec<C64> = delta.iter().zip(&self.d[k]).map(|(a, b)| *a - *b).collect();
        self.eig.left.apply(&x)
    }

    /// N_m(g + δ(s)) − N_G(g), order k, δ carried s from this point with the modes y (`modes`): the populations' rows
    /// on g + d_m plus their modes' (`modal`) times e^{λs} ⊙ y, normalized -- `carry` then `read`, to rounding, at the
    /// work of one small product whatever the series. Work: the exponentials and the product.
    fn reading(&self, y: &[C64], k: usize, s: f64) -> ([f64; STATES], Work) {
        let e: Vec<C64> = y.iter().zip(&self.eig.values).map(|(y, l)| *y * (*l * C64::real(s)).exp()).collect();
        let (u, w) = self.modal[k].apply(&e);
        let mut out = [0.0; STATES];
        for (o, (a, b)) in out.iter_mut().zip(self.settled[k].iter().zip(&u)) {
            *o = a.re + b.re;
        }
        normalize(&mut out);
        for s in 0..STATES {
            out[s] -= self.ground[s];
        }
        (out, w + Work(e.len() as f64 * (ELEMENTARY + COMPLEX)))
    }

    /// N_m(g + δ) − N_G(g), order k, through the series (`reading`'s check). Work: the series'.
    #[cfg(test)]
    fn read(&self, delta: &[C64], k: usize) -> ([f64; STATES], Work) {
        let n = (self.g.len() as f64).sqrt() as usize;
        let x: Vec<C64> = self.g.iter().zip(delta).map(|(a, b)| *a + *b).collect();
        let (np, w) = self.series.populations(&Mat { rows: n, cols: n, data: x }, ORDERS[k]);
        let mut out = [0.0; STATES];
        for s in 0..STATES {
            out[s] = np[s] - self.ground[s];
        }
        (out, w)
    }

    /// G's slowest relaxation time (µs): 1/|Re λ| of the eigenvalue of Λ_G next to the steady state's zero; infinite
    /// where that one does not relax (a second steady state: no light).
    fn slowest_relaxation(&self) -> f64 {
        let mut re: Vec<f64> = self.eig.values.iter().map(|l| l.re).collect();
        re.sort_by(|a, b| b.total_cmp(a));
        match re.get(1) {
            Some(&x) if x < 0.0 => 1.0 / -x,
            _ => f64::INFINITY,
        }
    }
}

/// One output's reading: per order N_m(g + δ_m) − N_G(g).
type Value = [[f64; STATES]; 2];

/// One trajectory's carry on one rung in progress (`read_in_stretches`): its last point (its time; its
/// decomposition carries δ on), δ per order there, the next output to read, the readings so far, and the carries' and
/// readings' work.
struct Stride {
    /// Every so many of the points made (2^(L − the rung read)).
    every: usize,
    last: Option<(f64, Arc<Point>)>,
    delta: [Vec<C64>; 2],
    /// δ's modes at the last point, per order (`Point::modes`).
    modes: [Vec<C64>; 2],
    next: usize,
    at: Vec<Value>,
    carried: Work,
    reads: usize,
}

impl Stride {
    fn new(every: usize) -> Stride {
        Stride { every, last: None, delta: Default::default(), modes: Default::default(), next: 0, at: Vec::new(), carried: Work::default(), reads: 0 }
    }

    /// The readings at the outputs before `to` (`outputs` those the path is held at): δ carried from the last point to
    /// the output on its generator and read on its series (module documentation).
    fn read_to(&mut self, outputs: &[f64], to: f64) {
        let Some((from, last)) = &self.last else { return };
        while self.next < outputs.len() && outputs[self.next] < to {
            let t = outputs[self.next];
            let mut reading = [[0.0; STATES]; 2];
            for (o, r) in reading.iter_mut().enumerate() {
                let (x, w) = last.reading(&self.modes[o], o, t - from);
                self.carried += w;
                *r = x;
            }
            self.at.push(reading);
            self.reads += 1;
            self.next += 1;
        }
    }

    /// The point at t taken: the outputs before it read from the last point, δ carried to it (δ = 0 at the start).
    fn take(&mut self, t: f64, point: &Arc<Point>, outputs: &[f64]) {
        self.read_to(outputs, t);
        for o in 0..ORDERS.len() {
            match &self.last {
                None => self.delta[o] = vec![C64::ZERO; point.g.len()],
                Some((from, last)) => {
                    let (next, w) = last.carry(&self.delta[o], o, t - from);
                    self.carried += w;
                    self.delta[o] = next;
                }
            }
            let (y, w) = point.modes(&self.delta[o], o);
            self.carried += w;
            self.modes[o] = y;
        }
        self.last = Some((t, point.clone()));
    }
}

/// What a group's reading made: per path, per rung from the one read, its readings at the outputs it is held at, or
/// the reason a point failed; the points made and their work; the output readings made (one per order pair) and
/// their work.
struct Made {
    read: Vec<Result<Vec<Vec<Value>>, String>>,
    points: usize,
    point_work: Work,
    reads: usize,
    read_work: Work,
}

/// Paths read, a group (`GROUP`) at a time, on rung `rung` and every coarser one up to `rungs` (module documentation):
/// the points of rung `rung` made, each rung carried on its own points and read at the outputs (times after 0,
/// ascending) each path is held at. Within a group the points are made in parallel a stretch of each path at a time (as many points of each path as there
/// are threads, so every round keeps every thread busy) and each path carried through its stretch at once, so only
/// the last point each rung took outlives a round: the memory held is the threads' count of points per path and a
/// point per rung (each about 1 MB on the 3D PGC example), whatever the number of points. Work: summed in the paths'
/// order -- the points', then the carries and readings.
fn read_group(g_model: &Model, f_model: &Model, hbar_over_mass: f64, paths: &[Path], outputs: &[f64], rung: usize, rungs: usize) -> Made {
    let threads = rayon::current_num_threads().max(1);
    let mut made = Made { read: Vec::with_capacity(paths.len()), points: 0, point_work: Work::default(), reads: 0, read_work: Work::default() };
    // A group at a time: the points alive stay a group's stretch whatever the paths' count (88 paths at once held
    // 2.6 GB and made each point several times slower).
    for group in paths.chunks(GROUP) {
        let m = read_in_stretches(g_model, f_model, hbar_over_mass, group, outputs, rung, rungs, threads);
        made.read.extend(m.read);
        made.points += m.points;
        made.point_work += m.point_work;
        made.reads += m.reads;
        made.read_work += m.read_work;
    }
    made
}


/// `read_group` with `stretch` points of each path a round.
#[allow(clippy::too_many_arguments)]
fn read_in_stretches(g_model: &Model, f_model: &Model, hbar_over_mass: f64, paths: &[Path], outputs: &[f64], rung: usize, rungs: usize, stretch: usize) -> Made {
    let step = 1usize << rung;
    // Per path the outputs it is held at (a prefix: read in order up to its last).
    let held: Vec<&[f64]> = paths.iter().map(|p| &outputs[..outputs.partition_point(|&t| t <= p.reached)]).collect();
    let mut carrying: Vec<Result<Vec<Stride>, String>> = paths.iter().map(|_| Ok((rung..rungs.max(rung + 1)).map(|l| Stride::new(1 << (l - rung))).collect())).collect();
    // Each path's points' work in its order, those before a failure included (summed below in the paths' order).
    let mut made_work: Vec<Vec<Work>> = paths.iter().map(|_| Vec::new()).collect();
    let longest = paths.iter().map(|p| p.on_rung(rung)).max().unwrap_or(0);
    for from in (0..longest).step_by(stretch) {
        let jobs: Vec<(usize, usize)> = paths
            .iter()
            .enumerate()
            .filter(|(i, _)| carrying[*i].is_ok())
            .flat_map(|(i, p)| (from..(from + stretch).min(p.on_rung(rung))).map(move |j| (i, j)))
            .collect();
        let made: Vec<Result<(Point, Option<Value>, Work), String>> = jobs.par_iter().map(|&(i, j)| point(g_model, f_model, hbar_over_mass, paths[i].points[j * step], false)).collect();
        let mut per_path: Vec<Vec<(usize, Result<(Point, Option<Value>, Work), String>)>> = paths.iter().map(|_| Vec::new()).collect();
        for (&(i, j), m) in jobs.iter().zip(made) {
            per_path[i].push((j, m));
        }
        carrying.par_iter_mut().zip(made_work.par_iter_mut()).zip(per_path).zip(paths.par_iter().zip(held.par_iter())).for_each(|(((slot, works), made), (path, held))| {
            for (j, m) in made {
                let Ok(strides) = slot else { return };
                match m {
                    Ok((point, _, w)) => {
                        works.push(w);
                        let point = Arc::new(point);
                        let t = path.points[j * step].0;
                        for stride in strides.iter_mut().filter(|s| j % s.every == 0) {
                            stride.take(t, &point, held);
                        }
                    }
                    Err(e) => *slot = Err(e),
                }
            }
        });
    }
    let mut made = Made { read: Vec::with_capacity(paths.len()), points: 0, point_work: Work::default(), reads: 0, read_work: Work::default() };
    for w in made_work.iter().flatten() {
        made.point_work += *w;
        made.points += 1;
    }
    for (c, held) in carrying.into_iter().zip(&held) {
        made.read.push(c.map(|strides| {
            strides
                .into_iter()
                .map(|mut s| {
                    // The outputs after the last point, read from it.
                    s.read_to(held, f64::INFINITY);
                    made.read_work += s.carried;
                    made.reads += s.reads;
                    s.at
                })
                .collect()
        }));
    }
    made
}

/// Per rung, output (after t = 0) and state the trajectories counted there, summed in their order (module
/// documentation): the count, the mean at m = 4 and its sum of squared deviations (Welford's), the mean at m = 6.
#[derive(Clone, Debug, Default)]
struct Sums {
    /// Per output: the count, and per state (mean at m = 4, Σ(x − mean)², mean at m = 6).
    at: Vec<(usize, Vec<[f64; 3]>)>,
}

impl Sums {
    fn new(outputs: usize) -> Sums {
        Sums { at: vec![(0, vec![[0.0; 3]; STATES]); outputs] }
    }

    /// One trajectory's value at output i counted (a zero where lost before it).
    fn add(&mut self, i: usize, value: &Value) {
        let (n, rows) = &mut self.at[i];
        *n += 1;
        let nf = *n as f64;
        for (s, row) in rows.iter_mut().enumerate() {
            let (x4, x6) = (value[0][s], value[1][s]);
            let d = x4 - row[0];
            row[0] += d / nf;
            row[1] += d * (x4 - row[0]);
            row[2] += (x6 - row[2]) / nf;
        }
    }

    /// One trajectory's readings at the outputs it is held at (`values`, in order), then zeros at those it is lost at
    /// or before (`counts`); an output after it ended otherwise (unresolved, failed) is not counted.
    fn add_path(&mut self, outputs: &[f64], values: &[Value], lost: Option<f64>) {
        for (i, &t) in outputs.iter().enumerate() {
            match values.get(i) {
                Some(v) => self.add(i, v),
                None if counts(false, lost, t) => self.add(i, &[[0.0; STATES]; 2]),
                None => {}
            }
        }
    }
}

/// Per output after t = 0 and state: (the reading, its interval's half width, the next order's change), the half
/// width of the standard error carried to `more` trajectories more as N^{−1/2} (module documentation); None at an
/// output fewer than two trajectories count at.
type Summary = Vec<(f64, Option<Vec<(f64, f64, f64)>>)>;

/// The summary of the sums on one rung (`Summary`).
fn summarize(sums: &Sums, outputs: &[f64], more: usize) -> Summary {
    outputs
        .iter()
        .zip(&sums.at)
        .map(|(&t, (n, rows))| {
            let n = *n;
            if n < 2 {
                return (t, None);
            }
            let q = half_quantile(n, more);
            let rows = rows.iter().map(|r| (r[0], q * (r[1] / (n - 1) as f64 / (n + more) as f64).sqrt(), (r[2] - r[0]).abs())).collect();
            (t, Some(rows))
        })
        .collect()
}

/// The quantile a standard error of n trajectories carried to n + `more` is taken at: Student t at ν = n + more − 1,
/// one look -- the ledger's own interval (`looks::quantile`), one rule wherever an interval is read from a few
/// trajectories (written as in the uncommitted step-14 work, `REL8_work\fix1_uncommitted.patch`). Precondition: n ≥ 2.
fn half_quantile(n: usize, more: usize) -> f64 {
    quantile((n + more - 1) as f64, 1)
}

/// Whether a trajectory counts at output t: held there (`held`), or lost at or before it (a zero of P = E[held·ρ]).
fn counts(held: bool, lost: Option<f64>, t: f64) -> bool {
    held || lost.is_some_and(|lost| lost <= t)
}

/// A = |reading| + its interval's half width + the next order's change.
fn error_of((reading, half, next): (f64, f64, f64)) -> f64 {
    reading.abs() + half + next
}

/// The account of a summary: per output each row's A booked at min(A, ε/√2) and its true A (module documentation:
/// the cap is said nowhere).
fn account_of(summary: &Summary) -> ModelAccount {
    let cap = POPULATION_TARGET / std::f64::consts::SQRT_2;
    let mut account = ModelAccount::default();
    for (t, rows) in summary {
        let Some(rows) = rows else { continue };
        let entries = rows
            .iter()
            .enumerate()
            .map(|(s, &x)| {
                let a = error_of(x);
                (Quantity::Row(s), a.min(cap), a)
            })
            .collect();
        account.times.push((*t, entries));
    }
    account
}

/// The early signal on the first group's starts (module documentation): the flag where some start's next order
/// changes the frozen reading by more than the reading itself.
fn early_signal(frozen: &[Value]) -> Option<String> {
    let most = |z: &[f64; STATES]| z.iter().map(|x| x.abs()).fold(0.0_f64, larger);
    let ratios: Vec<f64> = frozen
        .iter()
        .map(|z| {
            let change: [f64; STATES] = std::array::from_fn(|s| z[1][s] - z[0][s]);
            // No change at all (no light: F's series is G's own): the series converges, whatever the reading.
            if most(&change) == 0.0 { 0.0 } else { most(&change) / most(&z[0]) }
        })
        .collect();
    let over = ratios.iter().filter(|&&x| !(x <= 1.0)).count();
    (over > 0).then(|| {
        let worst = ratios.iter().copied().fold(0.0_f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
        format!("{MODEL_INVALID}：首组 {} 个起点里 {over} 个上，多一阶的改变比读数本身还大（最大比 {worst:.2}），8 态展开不收敛", frozen.len())
    })
}

/// The rungs of a grid Δ on a run to `end` (module documentation): L = 0, 1, … while 2^L·Δ ≤ end, at least rung 0.
fn rungs_of(grid: f64, end: f64) -> usize {
    let mut r = 1;
    while ((1usize << r) as f64) * grid <= end {
        r += 1;
    }
    r
}

/// What the reading did, for the run's trace.
pub(crate) struct Done {
    pub groups: usize,
    pub trajectories: usize,
    pub failed: usize,
    /// The largest true A over its target, and the largest half width over its target, on the rung booked.
    pub largest: f64,
    pub half: f64,
    /// The grid Δ (µs), the rungs, the rung booked and its spacing (µs).
    pub grid: f64,
    pub rungs: usize,
    pub booked: usize,
    pub spacing: f64,
    /// The points made, the output readings made (order pairs), F's build (s), the pricing's own time (s).
    pub points: usize,
    pub reads: usize,
    pub build_s: f64,
    pub priced_s: f64,
}

/// The reading in progress (module documentation): F, the grid, the level read on and its paths, the sums so far.
pub(crate) struct Reading {
    /// None where F could not be built (flagged).
    f_model: Option<Model>,
    hbar_over_mass: f64,
    /// The grid Δ (µs), its places on the run and its rungs.
    grid: f64,
    places: Vec<f64>,
    rungs: usize,
    /// The level's τ (µs) and its paths in their numbers' order.
    tau: f64,
    paths: Vec<Path>,
    /// The outputs after t = 0.
    outputs: Vec<f64>,
    /// Per rung the sums of the trajectories read on it or a finer one.
    sums: Vec<Sums>,
    /// The trajectories read (the paths' first so many), the finest rung every one of them is read on, the rung booked.
    read: usize,
    finest: usize,
    booked: usize,
    groups: usize,
    failed: usize,
    first_failure: Option<String>,
    /// The early signal and F's failure.
    flags: Vec<String>,
    /// The points made and their work, the output readings made and their work: what a point and a reading cost.
    points: usize,
    point_work: Work,
    reads: usize,
    read_work: Work,
    /// For the trace (`Done`).
    build_s: f64,
    priced_s: f64,
}

impl Reading {
    /// F built; the points at the first group's `starts` made (t = 0): the early signal on them and the grid, G's
    /// slowest relaxation there, the shortest (module documentation). `times` the outputs, t = 0 among them; `end` the
    /// run's. Work: the points'.
    pub fn start(setup: &Setup, duration: f64, g_model: &Model, starts: &[(Vec3, Vec3)], times: &[f64], end: f64) -> (Reading, Work) {
        let clock = std::time::Instant::now();
        let (f_model, mut flags) = match build_f(setup, duration) {
            Ok(f) => (Some(f), Vec::new()),
            Err(e) => (None, vec![format!("{MODEL_READ_FAILED}：32 态模型建不起来（{e}）")]),
        };
        let build_s = clock.elapsed().as_secs_f64();
        let mut work = Work::default();
        let mut grid = f64::INFINITY;
        let mut frozen = Vec::new();
        if let Some(f) = &f_model {
            let made: Vec<Result<(Point, Option<Value>, Work), String>> = starts.par_iter().map(|&(r, kappa)| point(g_model, f, setup.hbar_over_mass, (0.0, r, kappa), true)).collect();
            for (p, z, w) in made.into_iter().flatten() {
                work += w;
                grid = grid.min(p.slowest_relaxation());
                frozen.extend(z);
            }
        }
        flags.extend(early_signal(&frozen));
        let places: Vec<f64> = if grid.is_finite() { (1..).map(|k| k as f64 * grid).take_while(|&t| t <= end).collect() } else { Vec::new() };
        let outputs: Vec<f64> = times.iter().copied().filter(|&t| t > 0.0).collect();
        let rungs = if grid.is_finite() { rungs_of(grid, end) } else { 1 };
        let reading = Reading {
            f_model,
            hbar_over_mass: setup.hbar_over_mass,
            grid,
            places,
            rungs,
            tau: f64::NAN,
            paths: Vec::new(),
            sums: vec![Sums::new(outputs.len()); rungs],
            outputs,
            read: 0,
            finest: 0,
            booked: 0,
            groups: 0,
            failed: 0,
            first_failure: None,
            flags,
            points: starts.len(),
            point_work: work,
            reads: 0,
            read_work: Work::default(),
            build_s,
            priced_s: 0.0,
        };
        (reading, work)
    }

    /// The grid's places on the run (module documentation): what the levels whose paths are kept are placed at.
    pub fn places(&self) -> &[f64] {
        &self.places
    }

    /// The reading on the trajectories `paths` of the level at τ `tau` (module documentation's invariant: what is booked
    /// is read on trajectories of the result). The sums kept are those of trajectories among `paths`: a level's
    /// paths are its runs in their numbers' order and its groups are read in order, so on the same level they are all
    /// of those read where `paths` holds the trajectories read, and on another level none. Where none is kept, the
    /// whole of `paths` is read on rung 0 (`beat` after it). Work: theirs.
    pub fn on(&mut self, g_model: &Model, tau: f64, paths: &[Path], beat: &mut dyn FnMut()) -> Work {
        if !self.keeps(tau, paths) {
            (self.tau, self.read, self.finest, self.booked, self.groups, self.failed, self.first_failure) = (tau, 0, 0, 0, 0, 0, None);
            self.sums = vec![Sums::new(self.outputs.len()); self.rungs];
        }
        self.paths = paths.to_vec();
        if self.groups > 0 {
            return Work::default();
        }
        // A level's first reading: every trajectory it has, on the grid (rung 0); pricing reads on from there (`more`).
        let work = self.group(g_model, 0, self.paths.len());
        beat();
        work
    }

    /// Whether every trajectory read so far is among `paths` of the level at τ `tau` (`on`).
    fn keeps(&self, tau: f64, paths: &[Path]) -> bool {
        self.tau == tau && self.read <= paths.len() && self.paths[..self.read].iter().zip(paths).all(|(a, b)| a.number == b.number)
    }

    /// The next `count` trajectories (as many as are left) read on rung `rung` (and every coarser), where F is built;
    /// their readings summed in the paths' order on every rung from `rung` up. Work: theirs.
    fn group(&mut self, g_model: &Model, rung: usize, count: usize) -> Work {
        let Some(f_model) = &self.f_model else { return Work::default() };
        let from = self.read;
        if from >= self.paths.len() {
            return Work::default();
        }
        let these = &self.paths[from..(from + count).min(self.paths.len())];
        let made = read_group(g_model, f_model, self.hbar_over_mass, these, &self.outputs, rung, self.rungs);
        for (r, path) in made.read.iter().zip(these) {
            match r {
                Ok(per_rung) => {
                    for (l, values) in (rung..self.rungs).zip(per_rung) {
                        self.sums[l].add_path(&self.outputs, values, path.lost);
                    }
                }
                Err(e) => {
                    self.failed += 1;
                    self.first_failure.get_or_insert(e.clone());
                }
            }
        }
        self.read += these.len();
        self.groups += these.len().div_ceil(GROUP);
        self.finest = self.finest.max(rung);
        self.booked = self.booked.max(self.finest);
        self.points += made.points;
        self.point_work += made.point_work;
        self.reads += made.reads;
        self.read_work += made.read_work;
        made.point_work + made.read_work
    }

    /// The work of reading the next `groups` groups on rung `rung` (module documentation): their points on it and the
    /// readings of their held outputs on it and every coarser rung, at the work a point and a reading took so far.
    fn cost(&self, rung: usize, groups: usize) -> f64 {
        let per_point = self.point_work.0 / self.points.max(1) as f64;
        let per_read = if self.reads > 0 { self.read_work.0 / self.reads as f64 } else { 0.0 };
        let next = &self.paths[self.read..(self.read + groups * GROUP).min(self.paths.len())];
        next.iter()
            .map(|p| p.on_rung(rung) as f64 * per_point + self.outputs.partition_point(|&t| t <= p.reached) as f64 * (self.rungs - rung) as f64 * per_read)
            .sum()
    }

    /// The trajectories read on rung `rung`: every one read (on it or a finer one).
    fn summary(&self, rung: usize, more: usize) -> Summary {
        summarize(&self.sums[rung], &self.outputs, more)
    }

    /// Groups read while reading on is the least total work (module documentation): per rung from `finest` up and per m
    /// groups more (m = 0 through those left), the work is the product's count -- `price` on the rung's account with
    /// the standard errors carried m groups on, A(n) = |reading| + t(ν)·se·√(n_now/n) + the next order's change booked
    /// at min(A(n), ε/√2); none (no room, or no stop by `MOST_TRAJECTORIES`) counted at `MOST_TRAJECTORIES` -- times
    /// `per_trajectory`, plus the m groups' reading on the rung (`cost`). The m groups of the least are read on its rung
    /// and the price taken again while some m > 0 costs less than stopping on any rung; else the rung of the least
    /// stopping is booked. Before the
    /// price, groups are read on the finest rung while one not yet read counts at an output whose A is still unread
    /// (fewer than two readings count there): an unread A leaves its rows unread (never booked as zero), which no count
    /// prices. `beat` called after each group. Work: the groups'.
    pub fn more(&mut self, g_model: &Model, price: &dyn Fn(&ModelAccount) -> Option<usize>, per_trajectory: f64, beat: &mut dyn FnMut()) -> Work {
        let mut work = Work::default();
        while self.f_model.is_some() && self.read < self.paths.len() && self.fills_unread() {
            work += self.group(g_model, self.finest, GROUP);
            beat();
        }
        if self.f_model.is_none() || self.read < 2 {
            return work;
        }
        loop {
            let clock = std::time::Instant::now();
            let (rung, more) = self.plan(price, per_trajectory);
            self.priced_s += clock.elapsed().as_secs_f64();
            beat();
            self.booked = rung;
            if more == 0 {
                return work;
            }
            work += self.group(g_model, rung, more * GROUP);
            beat();
        }
    }

    /// The least total work (`more`): the rung, and the groups more read on it (none: stop). Precondition: `price` never
    /// counts more on a smaller A (a ledger's count falls, or stays, as its model error does).
    fn plan(&self, price: &dyn Fn(&ModelAccount) -> Option<usize>, per_trajectory: f64) -> (usize, usize) {
        let left = self.paths.len().saturating_sub(self.read);
        let most = left.div_ceil(GROUP);
        let count = |rung: usize, more: usize| price(&account_of(&self.summary(rung, more))).map_or(MOST_TRAJECTORIES as f64, |c| c as f64) * per_trajectory;
        let rungs = self.finest..self.rungs;
        // Stopping: the rung of the least count, the finer where two tie.
        let (mut stop_rung, mut best) = (self.finest, f64::INFINITY);
        for rung in rungs.clone() {
            let c = count(rung, 0);
            if c < best {
                (stop_rung, best) = (rung, c);
            }
        }
        let mut choice = (stop_rung, 0);
        if most == 0 {
            return choice;
        }
        for rung in rungs {
            // The count never grows as more is read (A(n) falls with n), so it is at least the count with every group
            // read: m groups on this rung can cost less than the best so far only where that count's work and their
            // reading do. Exact: no m that costs less is passed over, and none past the first that cannot is priced.
            let least = count(rung, left);
            for m in 1..=most {
                let reading = self.cost(rung, m);
                if least + reading >= best {
                    break;
                }
                let total = count(rung, (m * GROUP).min(left)) + reading;
                if total < best {
                    (best, choice) = (total, (rung, m));
                }
            }
        }
        choice
    }

    /// Whether a group not yet read counts at an output where fewer than two readings count so far (its A unread; one
    /// rule with `summarize`, `counts`): the groups are read in order, so the next is read while any later one may fill
    /// such an output.
    fn fills_unread(&self) -> bool {
        let next = &self.paths[self.read.min(self.paths.len())..];
        let sums = &self.sums[self.finest];
        self.outputs.iter().zip(&sums.at).any(|(&t, (n, _))| *n < 2 && next.iter().any(|p| counts(t <= p.reached, p.lost, t)))
    }

    /// The account of what is read on the rung booked (module documentation), with every flag. Work: none counted.
    pub fn account(&self) -> ModelAccount {
        let mut account = account_of(&self.summary(self.booked, 0));
        let mut flags = self.flags.clone();
        if let Some(e) = &self.first_failure {
            flags.push(format!("{MODEL_READ_FAILED}：{} 条轨迹的点算不出（首个原因：{e}），读数不含它们", self.failed));
        }
        flags.append(&mut account.flags);
        account.flags = flags;
        account
    }

    /// What the reading did.
    pub fn done(&self) -> Done {
        let summary = self.summary(self.booked, 0);
        let rows = || summary.iter().filter_map(|(_, r)| r.as_ref()).flatten();
        let largest = rows().map(|&x| error_of(x) / POPULATION_TARGET).fold(0.0, larger);
        let half = rows().map(|x| x.1 / POPULATION_TARGET).fold(0.0, larger);
        Done {
            groups: self.groups,
            trajectories: self.read - self.failed,
            failed: self.failed,
            largest,
            half,
            grid: self.grid,
            rungs: self.rungs,
            booked: self.booked,
            spacing: self.grid * (1usize << self.booked) as f64,
            points: self.points,
            reads: self.reads,
            build_s: self.build_s,
            priced_s: self.priced_s,
        }
    }
}

#[cfg(test)]
mod tests;
