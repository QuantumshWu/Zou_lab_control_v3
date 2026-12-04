//! The model error of the populations (FINAL_8state_pipeline §2.7; CHECK_8state_model_error.md §5 the reading, §7.4
//! the early signal; the research prototype `check8.rs` `sparse`, ported without its switches). Owner of the rows' A.
//!
//! - **Input**: the trajectories of a pilot level, read through the one reading path (`Tally::keep_paths`, FINAL
//!   §2.5): each one's start (t = 0) and the outputs it is held at, with its (r, κ) there. **The invariant** (FINAL
//!   §2.7, corrected in step 13): the readings booked are of trajectories of the result -- those of the level the
//!   pilot stands on, which the product reuses -- so a shown row's model error E[held·Δρ] carries their held share.
//!   Each level the pilot reads, then the level it stands on, gives the reading its trajectories (`Reading::on`);
//!   readings of other trajectories are let go (a level left read only for the early signal and the prices).
//! - **Each point** (`point`), at its (r, κ, t): G's node (the point fold, with its lift) and its Liouvillian Λ_G
//!   (Ĝ the rest slot with the Doppler frame, `series::rest`; its jumps, every element pair within a component); G's
//!   steady state g (Λ_G·g = 0, tr g = 1: the LU of Λ_G with its first row the trace's); the 32-state model F's node
//!   and its zero-frequency series (`series`); per order m of `ORDERS` the steady state p_m of S_m, p_m = g + d_m,
//!   S_m·d_m = −S_m·g with tr d_m = 0, by GMRES preconditioned by that LU; Λ_G's eigen-decomposition.
//! - **Each trajectory** carries its deviation from point to point by G's own slow relaxation, exactly between two
//!   points: δ ← d + e^{Λ_G Δ}(δ − d), d and Λ_G the earlier point's, δ = 0 at the start; at each output read
//!   N_m(g + δ_m) − N_G(g) per state -- N_m the populations of the series at order m (`Series::populations`), N_G G's own
//!   (its ground diagonal and the lift's excited diagonal, `ground_populations`).
//! - **At each output and state**, over the trajectories counted there (those held, read; those lost before it, zero:
//!   a shown row is E[held·ρ]): the reading = the mean at m = 4; its own error = `CONFIDENCE` × its standard error
//!   + |mean at m = 6 − mean at m = 4| (the series' next order); A = |reading| + its own error.
//! - **Group by group** (`GROUP` trajectories) by the least total work (`Reading::more`): the first group of each
//!   level (the pilot's first level's starts give the early signal; each level's A that level's prices); another only
//!   where reading on to some later count -- its standard errors carried as N^{−1/2} -- saves the product more
//!   trajectories than those groups' reading costs, priced on that level's ledger, then, after the pilot stands, the
//!   stood level's. A ledger with no count at any reading (no room at that level: tilt0's first level, its loss's step
//!   error 4.4 targets) cannot price a group, and the reading waits for the next (FINAL §2.7).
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
//!   correlation with the motion; on fast atoms it reads about 8–9 % short (no path-dependent order).

mod series;

use crate::looks::{ModelAccount, MODEL_INVALID, MODEL_READ_FAILED};
use crate::setup::Setup;
use motion_atom::STATES;
use motion_core::units::{CONFIDENCE, GROUP, MOST_TRAJECTORIES, POPULATION_TARGET, UNIT_ROUNDOFF};
use motion_core::{eig_no_kappa, gmres, larger, Eig, Lu, Mat, Vec3, Work, C64, COMPLEX, ELEMENTARY, MOVED};
use motion_model::{memory_at, Making, Model, Node, Retained};
use motion_stats::Quantity;
use rayon::prelude::*;
use series::{components, normalize, rest, Series};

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
    /// (t, r, κ): the start at t = 0, then each output it is held at, ascending.
    pub points: Vec<(f64, Vec3, Vec3)>,
    /// Where it was lost: it counts zero at the outputs from then on.
    pub lost: Option<f64>,
}

/// One trajectory's readings: per output it is held at (t, per order N_m(g + δ_m) − N_G(g)); on its start the frozen
/// N_m(p_m) − N_G(g) (the early signal's).
struct Readings {
    at: Vec<(f64, [[f64; STATES]; 2])>,
    frozen: [[f64; STATES]; 2],
    lost: Option<f64>,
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
    let point = Point { g, d, ground, series, eig };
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

    /// N_m(g + δ) − N_G(g), order k. Work: the series'.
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
}

/// One trajectory's reading in progress (`read_group`): the last point made (its decomposition carries δ to the next),
/// δ per order, the readings so far, the start's frozen readings, and the carries' and readings' work.
struct Carrying {
    last: Option<Point>,
    delta: [Vec<C64>; 2],
    at: Vec<(f64, [[f64; STATES]; 2])>,
    frozen: [[f64; STATES]; 2],
    /// The carries' and the readings' work, in the path's order.
    carried: Work,
}

impl Carrying {
    /// The point k of `path` taken in turn (module documentation): at the start δ = 0 and the frozen readings kept;
    /// after it δ carried over the step from the last point and read here.
    fn take(&mut self, path: &Path, k: usize, point: Point, frozen: Option<[[f64; STATES]; 2]>) {
        if let Some(z) = frozen {
            self.frozen = z;
        }
        match &self.last {
            None => self.delta = [vec![C64::ZERO; point.g.len()], vec![C64::ZERO; point.g.len()]],
            Some(last) => {
                let dt = path.points[k].0 - path.points[k - 1].0;
                let mut reading = [[0.0; STATES]; 2];
                for o in 0..ORDERS.len() {
                    let (next, w) = last.carry(&self.delta[o], o, dt);
                    self.carried += w;
                    self.delta[o] = next;
                    let (r, w) = point.read(&self.delta[o], o);
                    self.carried += w;
                    reading[o] = r;
                }
                self.at.push((path.points[k].0, reading));
            }
        }
        self.last = Some(point);
    }
}

/// One group's paths read (module documentation), per path its readings or the reason a point failed. The points are
/// made in parallel a stretch of each path at a time -- as many points of each path as there are threads, so every
/// round keeps every thread busy -- and each path carried through its stretch at once, so only the last point of
/// each path outlives its round: the memory held is the threads' count of points per path, whatever the number of
/// outputs (each point holds its decompositions and F's series, about 1 MB on the 3D PGC example: 1001 outputs held
/// whole took 9 GB). The readings and the work are those of making every point first and carrying after, bit for bit.
/// Work: summed in the paths' order, each path's points first, then the carries and readings.
fn read_group(g_model: &Model, f_model: &Model, hbar_over_mass: f64, paths: &[Path]) -> (Vec<Result<Readings, String>>, Work) {
    read_in_stretches(g_model, f_model, hbar_over_mass, paths, rayon::current_num_threads().max(1))
}

/// `read_group` with `stretch` points of each path a round.
fn read_in_stretches(g_model: &Model, f_model: &Model, hbar_over_mass: f64, paths: &[Path], stretch: usize) -> (Vec<Result<Readings, String>>, Work) {
    let mut carrying: Vec<Result<Carrying, String>> = paths
        .iter()
        .map(|_| Ok(Carrying { last: None, delta: Default::default(), at: Vec::new(), frozen: [[0.0; STATES]; 2], carried: Work::default() }))
        .collect();
    // Each path's points' work in its order, those before a failure included (summed below in the paths' order).
    let mut made_work: Vec<Vec<Work>> = paths.iter().map(|_| Vec::new()).collect();
    let longest = paths.iter().map(|p| p.points.len()).max().unwrap_or(0);
    for from in (0..longest).step_by(stretch) {
        let jobs: Vec<(usize, usize)> = paths
            .iter()
            .enumerate()
            .filter(|(i, _)| carrying[*i].is_ok())
            .flat_map(|(i, p)| (from..(from + stretch).min(p.points.len())).map(move |k| (i, k)))
            .collect();
        let made: Vec<Result<(Point, Option<[[f64; STATES]; 2]>, Work), String>> = jobs.par_iter().map(|&(i, k)| point(g_model, f_model, hbar_over_mass, paths[i].points[k], k == 0)).collect();
        let mut per_path: Vec<Vec<(usize, Result<(Point, Option<[[f64; STATES]; 2]>, Work), String>)>> = paths.iter().map(|_| Vec::new()).collect();
        for (&(i, k), m) in jobs.iter().zip(made) {
            per_path[i].push((k, m));
        }
        carrying.par_iter_mut().zip(made_work.par_iter_mut()).zip(per_path).zip(paths.par_iter()).for_each(|(((slot, works), made), path)| {
            for (k, m) in made {
                let Ok(c) = slot else { return };
                match m {
                    Ok((point, frozen, w)) => {
                        works.push(w);
                        c.take(path, k, point, frozen);
                    }
                    Err(e) => *slot = Err(e),
                }
            }
        });
    }
    let mut work = Work::default();
    for &w in made_work.iter().flatten() {
        work += w;
    }
    let mut out = Vec::with_capacity(paths.len());
    for (c, path) in carrying.into_iter().zip(paths) {
        out.push(c.map(|c| {
            work += c.carried;
            Readings { at: c.at, frozen: c.frozen, lost: path.lost }
        }));
    }
    (out, work)
}

/// Per output after t = 0 and state: (the reading, its standard error, the next order's change, the trajectories
/// counted), from the trajectories read; the standard errors carried to `more` trajectories more as N^{−1/2}. None
/// at an output fewer than two trajectories count at.
type Summary = Vec<(f64, Option<Vec<(f64, f64, f64)>>)>;

fn summarize(read: &[Readings], times: &[f64], more: usize) -> Summary {
    times
        .iter()
        .filter(|&&t| t > 0.0)
        .map(|&t| {
            let counted: Vec<Option<&[[f64; STATES]; 2]>> = read
                .iter()
                .filter_map(|r| match r.at.binary_search_by(|x| x.0.total_cmp(&t)) {
                    Ok(i) => Some(Some(&r.at[i].1)),
                    Err(_) => counts(false, r.lost, t).then_some(None),
                })
                .collect();
            let n = counted.len();
            if n < 2 {
                return (t, None);
            }
            let value = |c: &Option<&[[f64; STATES]; 2]>, k: usize, s: usize| c.map_or(0.0, |x| x[k][s]);
            let rows = (0..STATES)
                .map(|s| {
                    let mean4 = counted.iter().map(|c| value(c, 0, s)).sum::<f64>() / n as f64;
                    let mean6 = counted.iter().map(|c| value(c, 1, s)).sum::<f64>() / n as f64;
                    let var = counted.iter().map(|c| (value(c, 0, s) - mean4).powi(2)).sum::<f64>() / (n - 1) as f64;
                    let se = (var / (n + more) as f64).sqrt();
                    (mean4, se, (mean6 - mean4).abs())
                })
                .collect();
            (t, Some(rows))
        })
        .collect()
}

/// Whether a trajectory counts at output t: held there (`held`), or lost at or before it (a zero of P = E[held·ρ]).
fn counts(held: bool, lost: Option<f64>, t: f64) -> bool {
    held || lost.is_some_and(|lost| lost <= t)
}

/// A = |reading| + `CONFIDENCE`·se + the next order's change.
fn error_of((reading, se, next): (f64, f64, f64)) -> f64 {
    reading.abs() + CONFIDENCE * se + next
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
fn early_signal(read: &[Readings]) -> Option<String> {
    let most = |z: &[f64; STATES]| z.iter().map(|x| x.abs()).fold(0.0_f64, larger);
    let ratios: Vec<f64> = read
        .iter()
        .map(|r| {
            let change: [f64; STATES] = std::array::from_fn(|s| r.frozen[1][s] - r.frozen[0][s]);
            // No change at all (no light: F's series is G's own): the series converges, whatever the reading.
            if most(&change) == 0.0 { 0.0 } else { most(&change) / most(&r.frozen[0]) }
        })
        .collect();
    let over = ratios.iter().filter(|&&x| !(x <= 1.0)).count();
    (over > 0).then(|| {
        let worst = ratios.iter().copied().fold(0.0_f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
        format!("{MODEL_INVALID}：首组 {} 个起点里 {over} 个上，多一阶的改变比读数本身还大（最大比 {worst:.2}），8 态展开不收敛", read.len())
    })
}

/// What the reading did, for the run's trace.
pub(crate) struct Done {
    pub groups: usize,
    pub trajectories: usize,
    pub failed: usize,
    /// The largest true A over its target.
    pub largest: f64,
    /// The points made, and F's build (s).
    pub points: usize,
    pub build_s: f64,
}

/// The reading in progress (module documentation): F, the level read on and its paths, the trajectories read so far.
pub(crate) struct Reading {
    /// None where F could not be built (flagged).
    f_model: Option<Model>,
    hbar_over_mass: f64,
    /// The level's τ (µs) and its paths in their numbers' order.
    tau: f64,
    paths: Vec<Path>,
    times: Vec<f64>,
    read: Vec<Readings>,
    groups: usize,
    failed: usize,
    first_failure: Option<String>,
    /// The early signal and F's failure.
    flags: Vec<String>,
    /// The last group's work: what one more group costs.
    last: Work,
    /// For the trace (`Done`).
    points: usize,
    build_s: f64,
}

impl Reading {
    /// F built and the first group of the pilot's first level (at τ `tau`, its `paths`) read, the early signal on its
    /// starts (module documentation); `beat` called after each part (the stage's message where one is due,
    /// `Outbox::beat`). Work: the group's.
    pub fn start(setup: &Setup, duration: f64, g_model: &Model, tau: f64, paths: &[Path], times: &[f64], beat: &mut dyn FnMut()) -> (Reading, Work) {
        let clock = std::time::Instant::now();
        let (f_model, flags) = match build_f(setup, duration) {
            Ok(f) => (Some(f), Vec::new()),
            Err(e) => (None, vec![format!("{MODEL_READ_FAILED}：32 态模型建不起来（{e}）")]),
        };
        let build_s = clock.elapsed().as_secs_f64();
        beat();
        let mut reading = Reading { f_model, hbar_over_mass: setup.hbar_over_mass, tau: f64::NAN, paths: Vec::new(), times: times.to_vec(), read: Vec::new(), groups: 0, failed: 0, first_failure: None, flags, last: Work::default(), points: 0, build_s };
        let work = reading.on(g_model, tau, paths, beat);
        if let Some(signal) = early_signal(&reading.read) {
            reading.flags.push(signal);
        }
        (reading, work)
    }

    /// The reading on the trajectories `paths` of the level at τ `tau` (module documentation's invariant: what is booked
    /// is read on trajectories of the result). The readings kept are those of trajectories among `paths`: a level's
    /// paths are its runs in their numbers' order and its groups are read in order, so on the same level they are all
    /// of those read where `paths` holds the groups read, and on another level none. Where none is kept, the first
    /// group of `paths` is read (`beat` after it). Work: that group's.
    pub fn on(&mut self, g_model: &Model, tau: f64, paths: &[Path], beat: &mut dyn FnMut()) -> Work {
        if !self.keeps(tau, paths) {
            (self.tau, self.groups, self.failed, self.first_failure, self.last, self.points) = (tau, 0, 0, None, Work::default(), 0);
            self.read.clear();
        }
        self.paths = paths.to_vec();
        if self.groups > 0 {
            return Work::default();
        }
        let work = self.group(g_model);
        beat();
        work
    }

    /// Whether every trajectory read so far is among `paths` of the level at τ `tau` (`on`).
    fn keeps(&self, tau: f64, paths: &[Path]) -> bool {
        let read = (self.groups * GROUP).min(self.paths.len());
        self.tau == tau && read <= paths.len() && self.paths[..read].iter().zip(paths).all(|(a, b)| a.number == b.number)
    }

    /// The next group read, where there is one and F is built. Work: the group's.
    fn group(&mut self, g_model: &Model) -> Work {
        let Some(f_model) = &self.f_model else { return Work::default() };
        let from = self.groups * GROUP;
        if from >= self.paths.len() {
            return Work::default();
        }
        let these = &self.paths[from..(from + GROUP).min(self.paths.len())];
        let (results, w) = read_group(g_model, f_model, self.hbar_over_mass, these);
        self.groups += 1;
        self.points += these.iter().map(|p| p.points.len()).sum::<usize>();
        for r in results {
            match r {
                Ok(x) => self.read.push(x),
                Err(e) => {
                    self.failed += 1;
                    self.first_failure.get_or_insert(e);
                }
            }
        }
        self.last = w;
        w
    }

    /// Groups read while reading on is the least total work (module documentation): per m groups more (m = 0 through
    /// those left), the work is the product's count -- `price` on the account with the standard errors carried m groups
    /// on as N^{−1/2}, A(n) = |reading| + `CONFIDENCE`·se·√(n_now/n) + the next order's change booked at min(A(n), ε/√2);
    /// none (no room, or no stop by `MOST_TRAJECTORIES`) counted at `MOST_TRAJECTORIES` -- times `per_trajectory`,
    /// plus m times the last group's work. One more group is read while some m > 0 costs less than stopping; one
    /// formula whether A is above the cap or below it: where |reading| + the next order's change is past the cap,
    /// reading on books nothing less and the reading stops (the excess reported); where only the statistics put it past,
    /// reading on brings it under and the reading goes on. Before the price, groups are read while one not
    /// yet read counts at an output whose A is still unread (fewer than two readings count there, `summarize`): an
    /// unread A leaves its rows unread (never booked as zero), which no count prices. With the lost counted as zeros
    /// that is an output whose readings failed. `beat` called after each group. Work: the groups'.
    pub fn more(&mut self, g_model: &Model, price: &dyn Fn(&ModelAccount) -> Option<usize>, per_trajectory: f64, beat: &mut dyn FnMut()) -> Work {
        let mut work = Work::default();
        while self.f_model.is_some() && self.groups * GROUP < self.paths.len() && self.fills_unread() {
            work += self.group(g_model);
            beat();
        }
        while self.f_model.is_some() && self.groups * GROUP < self.paths.len() && self.read.len() >= 2 && self.reads_on(price, per_trajectory) {
            work += self.group(g_model);
            beat();
        }
        work
    }

    /// Whether some m > 0 groups more cost less in all than stopping now (`more`). Precondition: `price` never counts
    /// more on a smaller A (a ledger's count falls, or stays, as its model error does).
    fn reads_on(&self, price: &dyn Fn(&ModelAccount) -> Option<usize>, per_trajectory: f64) -> bool {
        let left = self.paths.len().saturating_sub(self.groups * GROUP);
        let total = |m: usize| {
            let count = price(&account_of(&summarize(&self.read, &self.times, (m * GROUP).min(left))));
            count.map_or(MOST_TRAJECTORIES as f64, |c| c as f64) * per_trajectory + m as f64 * self.last.0
        };
        let (stop, most) = (total(0), left.div_ceil(GROUP));
        if most == 0 {
            return false;
        }
        // The count never grows as more is read (A(n) falls with n), so it is at least the count with every group read:
        // m groups can cost less than stopping only where that count's work and m groups' reading do. Exact: no m that
        // costs less is passed over, and none past the first that cannot is priced.
        let least = total(most) - most as f64 * self.last.0;
        (1..=most).take_while(|&m| least + m as f64 * self.last.0 < stop).any(|m| total(m) < stop)
    }

    /// Whether a group not yet read counts at an output where fewer than two readings count so far (its A unread; one
    /// rule with `summarize`, `counts`): the groups are read in order, so the next is read while any later one may fill
    /// such an output.
    fn fills_unread(&self) -> bool {
        let next = &self.paths[(self.groups * GROUP).min(self.paths.len())..];
        let held = |at: &[(f64, Vec3, Vec3)], t: f64| at.binary_search_by(|x| x.0.total_cmp(&t)).is_ok();
        self.times.iter().filter(|&&t| t > 0.0).any(|&t| {
            self.read.iter().filter(|r| counts(r.at.binary_search_by(|x| x.0.total_cmp(&t)).is_ok(), r.lost, t)).count() < 2
                && next.iter().any(|p| counts(held(&p.points, t), p.lost, t))
        })
    }

    /// The account of what is read (module documentation), with every flag. Work: none counted.
    pub fn account(&self) -> ModelAccount {
        let mut account = account_of(&summarize(&self.read, &self.times, 0));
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
        let summary = summarize(&self.read, &self.times, 0);
        let largest = summary.iter().filter_map(|(_, r)| r.as_ref()).flatten().map(|&x| error_of(x) / POPULATION_TARGET).fold(0.0, larger);
        Done { groups: self.groups, trajectories: self.read.len(), failed: self.failed, largest, points: self.points, build_s: self.build_s }
    }
}

#[cfg(test)]
mod tests;
