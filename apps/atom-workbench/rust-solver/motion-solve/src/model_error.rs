//! The model error of the populations (FINAL_8state_pipeline §2.7; CHECK_8state_model_error.md §5 the reading, §7.4
//! the early signal; the frozen reading 甲 of the research scan, step 16). Owner of the rows' A.
//!
//! - **Input**: the trajectories of a pilot level, read through the one reading path (`Tally::keep_paths`, FINAL
//!   §2.5): each one's (r, κ) at the outputs after t = 0 it is held at, and its loss. **The invariant** (FINAL §2.7,
//!   corrected in step 13): the readings booked are of trajectories of the result -- those of the level the pilot
//!   stands on, which the product reuses -- so a shown row's model error E[held·Δρ] carries their held share. Each
//!   level the pilot reads, then the level it stands on, gives the reading its trajectories (`Reading::on`); readings
//!   of other trajectories are let go (a level left read only for its own prices).
//! - **The reading is frozen** (甲; the user's choice after step 16, "最开始的偏大无所谓"): at each output a trajectory
//!   is held at, the steady state one order more than G at its (r, κ, t), against G's own there -- no memory of the
//!   path. Measured on the three app examples against the carried reading at a 1 µs grid (乙, step 16): never lower
//!   in the window means, larger by up to 0.13 ε on the probe; and per point no eigen-decomposition (7.5–10 ms a point
//!   on the 3D PGC example against 14.5 ms).
//! - **Each point** (`point`), at its (r, κ, t): G's node (the point fold, with its lift) and its Liouvillian Λ_G
//!   (Ĝ the rest slot with the Doppler frame, `series::rest`; its jumps, every element pair within a component); G's
//!   steady state g (Λ_G·g = 0, tr g = 1: the LU of Λ_G with its first row the trace's); the 32-state model F's node
//!   and its zero-frequency series (`series`); per order m of `ORDERS` the steady state p_m of S_m, p_m = g + d_m,
//!   S_m·d_m = −S_m·g with tr d_m = 0, by GMRES preconditioned by that LU; read N_m(p_m) and N_G(g) per state --
//!   N_m the populations of the series at order m (`Series::populations`), N_G G's own (its ground diagonal and the
//!   lift's excited diagonal, `ground_populations`), each over its retained trace (tr p_m = tr g = 1), so its sum is
//!   the point's weight, as a trajectory's reading is (`motion_step::Reading::rows`).
//! - **The rungs** (step 19; CHECK8 §5.3: the error goes with the trajectories' count, neighbouring points of one
//!   trajectory are highly correlated; §5.5, §3.6: a point at every output is far more than needed): rung k reads a
//!   trajectory at every 2^k-th output it is held at, from the first, and at its last; each output between two read
//!   ones is the line between them in t, per trajectory before the mean, so an interpolated output carries the
//!   between-trajectory spread as a read one does. Rung k + 1's points are among rung k's: a trajectory read on rung
//!   k is read on every coarser rung at no point more. Rung 0 reads every output. The rungs reach while rung k + 1
//!   still holds a point between the first output and the last (2^(k+1) < outputs − 1); the coarsest only compares.
//! - **The thinning's error** on rung k ≥ 1: |reading on rung k − reading on rung k + 1| at the output and state, on
//!   the same trajectories (step 18: on the three app examples the part of k against every output it leaves uncovered
//!   is at most 0.056 ε, mostly the readings' own spread; the window means of every rung were never below the carried
//!   reading at 1 µs). Rung 0 has none.
//! - **At each output and state**, over the trajectories counted there (those held, read; those lost before it add
//!   to the count alone), summed as each group is read, in the trajectories' order (`Sums`: the memory is the
//!   outputs', whatever the trajectories): a shown row is the held share times the ratio of the held readings' means
//!   (`motion_stats::estimate`, FINAL §2.6), so the reading at order m is D_m = h·(ΣN_m,s/ΣW_m − ΣN_G,s/ΣW_G), h the
//!   held share, W a point's weight (its populations' sum), signed; its own error = its interval's half width --
//!   Student t at ν = n − 1 at one look times its standard error, the delta method's (the between-trajectory
//!   standard deviation of the reading's influence over √n), the ledger's own interval (`looks::quantile`, 2 at
//!   large n) -- + |D_6 − D_4| (the series' next order) + the thinning's error; A = |reading| + its own error.
//! - **How many trajectories and which rung** (`Reading::more`), by the least total work: a level's first group read
//!   on the coarsest rung booked, then per rung k from the finest every trajectory read has (`finest`) and per m
//!   groups more of the level's trajectories (m = 0 through those left), the work = the product's count -- `price` on
//!   rung k's account with its standard errors carried m groups on as N^{−1/2} -- times the work of a product
//!   trajectory, plus the m groups' reading on rung k: their points on it at the work a point has taken so far. Where
//!   some m > 0 costs less than stopping on any rung, the m groups of the least are read on its rung and the price is
//!   taken again (one price a decision); else the rung of the least is booked. One formula whether A is above the cap
//!   or below it.
//!   **Finer as asked** (`Reading::refine`): a rung finer than those read has no reading to price, so where the least
//!   lies on the finest rung read -- and that is the coarsest booked (nothing coarser to compare with), or it costs
//!   strictly less than the next coarser rung (the work still falling towards the finer) -- every trajectory read is
//!   first made one rung finer (its points there not yet read; none made twice) and the price taken again. A ledger
//!   that prices every candidate alike (no count anywhere) makes it finer once and no further. A ledger with no count
//!   at any reading (no room at that level: tilt0's first level, its loss's step error 4.4 targets) prices every
//!   candidate alike, and the reading waits for the next (FINAL §2.7).
//! - **The booking**: min(A, ε/√2) in the account (FINAL §2.6: the step error and the statistics keep the room
//!   √(ε² − ε²/2)); the true A is reported. The cap is the chase's own booking, not a verdict: no words are said for
//!   it (FINAL §2.7, step 13). Where the whole account of a look is beyond its target, the ledger's flag says so with
//!   its parts; a model error past the cap within the target is a number in the ledger's items alone.
//! - **The early signal** (CHECK8 §7.4): on the first group's starts, where the next order's change of the frozen
//!   reading, max_s |Z₆ − Z₄|, exceeds the reading itself, max_s |Z₄ − G| (Z_m = N_m(p_m)), the series does not converge
//!   there: flagged `MODEL_INVALID` at once (the interim checkpoints carry it).
//! - **Failures** are reported, never hidden: F not built or a point not made (G's steady state, or a GMRES that does
//!   not reach its tolerance) leaves the trajectory out, flagged `MODEL_READ_FAILED` with its count and first reason;
//!   no trajectory read leaves the rows unmeasured (`looks::UNMEASURED`).
//! - Known limits (FINAL §2.7, in the result's notes): the reading does not condition on the internal state's
//!   correlation with the motion; on fast atoms it reads about 8–9 % short (no path-dependent order).

mod series;

use crate::looks::{quantile, ModelAccount, MODEL_INVALID, MODEL_READ_FAILED};
use crate::setup::Setup;
use motion_atom::STATES;
use motion_core::units::{GROUP, MOST_TRAJECTORIES, POPULATION_TARGET, UNIT_ROUNDOFF};
use motion_core::{gmres, larger, Lu, Mat, Vec3, Work, C64, COMPLEX, MOVED};
use motion_model::{memory_at, Making, Model, Node, Retained};
use motion_stats::Quantity;
use rayon::prelude::*;
use series::{components, rest, Series};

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
    /// (t, r, κ) at each output after t = 0 it is held at: the first so many, ascending.
    pub points: Vec<(f64, Vec3, Vec3)>,
    /// Where it was lost: it counts zero at the outputs from then on.
    pub lost: Option<f64>,
}

impl Path {
    /// Its points on rung k (module documentation): the indices of every 2^k-th output it is held at, from the first,
    /// and of its last.
    fn on_rung(&self, rung: usize) -> Vec<usize> {
        let held = self.points.len();
        let mut at: Vec<usize> = (0..held).step_by(1 << rung).collect();
        if held > 0 && at.last() != Some(&(held - 1)) {
            at.push(held - 1);
        }
        at
    }
}

/// One point's parts (module documentation).
struct Point {
    g: Vec<C64>,
    /// Per order d_m = p_m − g.
    d: [Vec<C64>; 2],
    /// N_G(g), over tr g = 1.
    ground: [f64; STATES],
    series: Series,
}

/// F, the 32-state model (module documentation), and the seconds it took: a function of the setup alone, so the
/// solve builds it beside the purchase and the scout (`crate::pipeline`) and hands it to `Reading::start`.
pub(crate) fn build_f_timed(setup: &Setup, duration: f64) -> (Result<Model, String>, f64) {
    let clock = std::time::Instant::now();
    let f = build_f(setup, duration);
    (f, clock.elapsed().as_secs_f64())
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
/// diagonal and, through the node's lift M, the diagonal of M ρ M† on the fold's Q states; over ρ's own trace (their
/// sum its weight, module documentation). Work: the products.
fn ground_populations(node: &Node, model: &Model, rho: &[C64]) -> ([f64; STATES], Work) {
    let n = node.dimension();
    let mut p = [0.0; STATES];
    for i in 0..n {
        p[i] = rho[i * n + i].re;
    }
    let mut work = Work::default();
    if let Some(lift) = node.lift() {
        let q = lift.len() / n;
        let m = Mat { rows: q, cols: n, data: lift.to_vec() };
        let (mr, w1) = Mat::mul(&m, &Mat { rows: n, cols: n, data: rho.to_vec() });
        work += w1;
        for (k, &s) in model.fold_plan().q.iter().enumerate().take(q) {
            p[s] = (0..n).fold(C64::ZERO, |acc, j| acc.mul_add(mr.data[k * n + j], m.data[k * n + j].conj())).re;
        }
        work += Work((q * n) as f64 * COMPLEX);
    }
    (p, work)
}

/// The point at (t, r, κ) (module documentation). Err where a part fails. Work: the nodes' and every part's.
fn point(g_model: &Model, f_model: &Model, hbar_over_mass: f64, (t, r, kappa): (f64, Vec3, Vec3)) -> Result<(Point, Work), String> {
    let making = Making { lift: true, ..Making::default() };
    let node = g_model.point_node(r, kappa, t, making)?;
    let mut work = node.work();
    let n = node.dimension();
    let n2 = n * n;
    let (lambda, w) = liouvillian(&rest(&node, g_model, kappa, hbar_over_mass), &components(&node));
    work += w;
    // Λ_G with its first row the trace's: its LU solves the steady state and preconditions the series' solves.
    let mut traced = lambda;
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
    Ok((Point { g, d, ground, series }, work))
}

impl Point {
    /// Its reading (module documentation): per order N_m(p_m), and N_G(g). Work: the series'.
    fn frozen(&self) -> (Value, Work) {
        let n = (self.g.len() as f64).sqrt() as usize;
        let mut z = [[0.0; STATES]; 3];
        let mut work = Work::default();
        for (k, &m) in ORDERS.iter().enumerate() {
            let p: Vec<C64> = self.g.iter().zip(&self.d[k]).map(|(a, b)| *a + *b).collect();
            let (np, w) = self.series.populations(&Mat { rows: n, cols: n, data: p }, m);
            work += w;
            z[k] = np;
        }
        z[2] = self.ground;
        (z, work)
    }
}

/// One point's reading: N_4(p_4), N_6(p_6) and N_G(g), each over its retained trace (module documentation).
type Value = [[f64; STATES]; 3];

/// A point's own difference at order k (0: m = 4, 1: m = 6): N_m/W_m − N_G/W_G, each over its weight -- the early
/// signal's, a point by itself.
fn difference(z: &Value, k: usize) -> [f64; STATES] {
    let (wm, wg) = (z[k].iter().sum::<f64>(), z[2].iter().sum::<f64>());
    std::array::from_fn(|s| z[k][s] / wm - z[2][s] / wg)
}

/// What a reading of paths made: per path its readings at its points on the rung read (index of the output, reading),
/// or the reason a point failed; the points made and their work.
struct Made {
    read: Vec<Result<Vec<(usize, Value)>, String>>,
    points: usize,
    point_work: Work,
}

/// Paths read on rung `rung` (`read_points` at their points on it).
fn read_paths(g_model: &Model, f_model: &Model, hbar_over_mass: f64, paths: &[Path], rung: usize) -> Made {
    let at: Vec<Vec<usize>> = paths.iter().map(|p| p.on_rung(rung)).collect();
    read_points(g_model, f_model, hbar_over_mass, paths, &at)
}

/// Paths read at the outputs `at` (per path, indices ascending; module documentation): every point made at once on
/// the pool, each kept only as its reading (a point, about 1 MB on the 3D PGC example, is let go as it is read: the
/// memory is the readings', 512 B a point). Work: the points made, summed in the paths' order.
fn read_points(g_model: &Model, f_model: &Model, hbar_over_mass: f64, paths: &[Path], at: &[Vec<usize>]) -> Made {
    let jobs: Vec<(usize, usize)> = at.iter().enumerate().flat_map(|(i, js)| js.iter().map(move |&j| (i, j))).collect();
    let made: Vec<Result<(Value, Work), String>> = jobs
        .par_iter()
        .map(|&(i, j)| {
            point(g_model, f_model, hbar_over_mass, paths[i].points[j]).map(|(p, w)| {
                let (z, w2) = p.frozen();
                (z, w + w2)
            })
        })
        .collect();
    let mut out = Made { read: paths.iter().map(|_| Ok(Vec::new())).collect(), points: 0, point_work: Work::default() };
    for (&(i, j), m) in jobs.iter().zip(made) {
        match m {
            Ok((z, w)) => {
                out.points += 1;
                out.point_work += w;
                if let Ok(at) = &mut out.read[i] {
                    at.push((j, z));
                }
            }
            Err(e) => {
                if out.read[i].is_ok() {
                    out.read[i] = Err(e);
                }
            }
        }
    }
    out
}

/// One path's readings at every output it is held at from its readings at its points on a rung (`read`, ascending,
/// its first and last among them; module documentation): an output between two read ones is the line between them
/// in t, per order and state. `times` the outputs' times. Work: the values made.
fn interpolate(read: &[(usize, Value)], times: &[f64]) -> (Vec<Value>, Work) {
    let Some(&(last, _)) = read.last() else { return (Vec::new(), Work::default()) };
    let mut out = Vec::with_capacity(last + 1);
    for pair in read.windows(2) {
        let ((a, va), (b, vb)) = (pair[0], pair[1]);
        out.push(va);
        for j in a + 1..b {
            let s = (times[j] - times[a]) / (times[b] - times[a]);
            out.push(std::array::from_fn(|o| std::array::from_fn(|x| va[o][x] + s * (vb[o][x] - va[o][x]))));
        }
    }
    out.push(read[read.len() - 1].1);
    let made = (out.len() - read.len()) as f64;
    (out, Work(made * (3 * STATES) as f64 * (COMPLEX + MOVED)))
}

/// One trajectory's readings `at` (read on rung `from` or finer, ascending) summed on rung `from` and each next one,
/// as many as `sums` holds (module documentation): rung l's points among them -- every 2^l-th output from the first,
/// and the last -- and the outputs between interpolated. `lost` where it was lost. Work: the interpolations'.
fn add_rungs(sums: &mut [Sums], from: usize, at: &[(usize, Value)], outputs: &[f64], lost: Option<f64>) -> Work {
    let mut work = Work::default();
    for (l, sums) in (from..).zip(sums.iter_mut()) {
        let every = 1usize << l;
        let on: Vec<(usize, Value)> = at.iter().enumerate().filter(|&(k, &(j, _))| j % every == 0 || k + 1 == at.len()).map(|(_, x)| *x).collect();
        let (values, w) = interpolate(&on, outputs);
        work += w;
        sums.add_path(outputs, &values, lost);
    }
    work
}

/// Per output (after t = 0) the trajectories counted there, summed in their order (module documentation): the
/// count, the held, and the held readings' sums -- per state ΣN_4, ΣN_6, ΣN_G and the products the delta method
/// reads (N_4², N_4·N_G, N_G², N_4·W_4, N_4·W_G, N_G·W_4, N_G·W_G), and over the states ΣW_4, ΣW_6, ΣW_G, ΣW_4²,
/// ΣW_4·W_G, ΣW_G².
#[derive(Clone, Debug, Default)]
struct Sums {
    at: Vec<At>,
}

/// One output's sums (`Sums`).
#[derive(Clone, Debug)]
struct At {
    counted: usize,
    held: usize,
    states: Vec<[f64; 10]>,
    weights: [f64; 6],
}

impl Sums {
    fn new(outputs: usize) -> Sums {
        Sums { at: vec![At { counted: 0, held: 0, states: vec![[0.0; 10]; STATES], weights: [0.0; 6] }; outputs] }
    }

    /// One trajectory counted at output i, held there with `value` (None: lost before it).
    fn add(&mut self, i: usize, value: Option<&Value>) {
        let at = &mut self.at[i];
        at.counted += 1;
        let Some(v) = value else { return };
        at.held += 1;
        let (w4, w6, wg) = (v[0].iter().sum::<f64>(), v[1].iter().sum::<f64>(), v[2].iter().sum::<f64>());
        for (s, x) in at.states.iter_mut().enumerate() {
            let (f, f6, g) = (v[0][s], v[1][s], v[2][s]);
            for (o, y) in x.iter_mut().zip([f, f6, g, f * f, f * g, g * g, f * w4, f * wg, g * w4, g * wg]) {
                *o += y;
            }
        }
        for (o, y) in at.weights.iter_mut().zip([w4, w6, wg, w4 * w4, w4 * wg, wg * wg]) {
            *o += y;
        }
    }

    /// One trajectory's readings at the outputs it is held at (`values`, in order), then those it is lost at or
    /// before counted alone (`counts`); an output after it ended otherwise (unresolved, failed) is not counted.
    fn add_path(&mut self, outputs: &[f64], values: &[Value], lost: Option<f64>) {
        for (i, &t) in outputs.iter().enumerate() {
            match values.get(i) {
                Some(v) => self.add(i, Some(v)),
                None if counts(false, lost, t) => self.add(i, None),
                None => {}
            }
        }
    }
}

impl At {
    /// Per state (D_4, D_6, the variance of one trajectory's influence on D_4) (module documentation), D_m =
    /// h·(ΣN_m/ΣW_m − ΣN_G/ΣW_G); zero where none is held. The influence of trajectory i, held (A_i = 1) or lost (0):
    /// z_i = A_i·[a·(N_4,i − r_4·W_4,i) − b·(N_G,i − r_G·W_G,i) + r_4 − r_G] − D_4, r the ratios, a = h/E[A·W_4],
    /// b = h/E[A·W_G] -- its variance E[z²] = E[A·u²] − D_4², u the bracket, from the sums of products.
    fn readings(&self) -> Vec<(f64, f64, f64)> {
        let n = self.counted as f64;
        let [w4, w6, wg, w44, w4g, wgg] = self.weights;
        if self.held == 0 || !(w4 > 0.0 && w6 > 0.0 && wg > 0.0) {
            return vec![(0.0, 0.0, 0.0); self.states.len()];
        }
        let h = self.held as f64 / n;
        let (a, b) = (n * h / w4, n * h / wg);
        self.states
            .iter()
            .map(|x| {
                let [f, f6, g, ff, fg, gg, fw4, fwg, gw4, gwg] = *x;
                let (r4, r6, rg) = (f / w4, f6 / w6, g / wg);
                let (d4, d6) = (h * (r4 - rg), h * (r6 - rg));
                // u = c·(N_4, W_4, N_G, W_G, 1), c = (a, −a·r_4, −b, b·r_G, r_4 − r_G); Σ_held u² from the products.
                let c = [a, -a * r4, -b, b * rg, r4 - rg];
                let m = [[ff, fw4, fg, fwg, f], [fw4, w44, gw4, w4g, w4], [fg, gw4, gg, gwg, g], [fwg, w4g, gwg, wgg, wg], [f, w4, g, wg, self.held as f64]];
                let uu: f64 = (0..5).map(|i| (0..5).map(|j| c[i] * m[i][j] * c[j]).sum::<f64>()).sum();
                (d4, d6, (uu / n - d4 * d4).max(0.0))
            })
            .collect()
    }
}

/// Per output after t = 0 and state: (the reading, its interval's half width, the next order's change, the
/// thinning's error), the half width of the standard error carried to `more` trajectories more as N^{−1/2} (module
/// documentation); None at an output fewer than two trajectories count at.
type Summary = Vec<(f64, Option<Vec<(f64, f64, f64, f64)>>)>;

/// The summary of a rung's sums (`Summary`); `coarser` the next rung's, on the same trajectories (none on rung 0:
/// no thinning).
fn summarize(sums: &Sums, coarser: Option<&Sums>, outputs: &[f64], more: usize) -> Summary {
    outputs
        .iter()
        .enumerate()
        .zip(&sums.at)
        .map(|((i, &t), at)| {
            let n = at.counted;
            if n < 2 {
                return (t, None);
            }
            let q = half_quantile(n, more);
            let thinner = coarser.map(|c| c.at[i].readings());
            let rows = at
                .readings()
                .into_iter()
                .enumerate()
                .map(|(s, (d4, d6, var))| {
                    let thin = thinner.as_ref().map_or(0.0, |c| (d4 - c[s].0).abs());
                    // the sample variance of the influence, n/(n − 1)·E[z²], over n + more
                    (d4, q * (var * n as f64 / (n - 1) as f64 / (n + more) as f64).sqrt(), (d6 - d4).abs(), thin)
                })
                .collect();
            (t, Some(rows))
        })
        .collect()
}

/// The quantile a standard error of n trajectories carried to n + `more` is taken at: Student t at ν = n + more − 1,
/// one look -- the ledger's own interval (`looks::quantile`), one rule wherever an interval is read from a few
/// trajectories. Precondition: n ≥ 2.
fn half_quantile(n: usize, more: usize) -> f64 {
    quantile((n + more - 1) as f64, 1)
}

/// Whether a trajectory counts at output t: held there (`held`), or lost at or before it (it adds to the count
/// alone: P = h·E[ρ̃ | held]/E[w | held], `motion_stats::estimate`).
fn counts(held: bool, lost: Option<f64>, t: f64) -> bool {
    held || lost.is_some_and(|lost| lost <= t)
}

/// A = |reading| + its interval's half width + the next order's change + the thinning's error.
fn error_of((reading, half, next, thin): (f64, f64, f64, f64)) -> f64 {
    reading.abs() + half + next + thin
}

/// The rungs kept for `outputs` outputs (module documentation): those booked, k = 0 and every k ≥ 1 with 2^(k+1) <
/// outputs − 1 (rung k + 1 still holds a point between the first output and the last), and the next, which only
/// compares. Rung 0 alone where no coarser rung holds such a point.
fn rungs_of(outputs: usize) -> usize {
    let mut r = 1;
    while (1usize << r) + 1 < outputs {
        r += 1;
    }
    r
}

/// The coarsest rung booked among `rungs` kept (`rungs_of`): the next one compares.
fn coarsest(rungs: usize) -> usize {
    rungs.saturating_sub(2)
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
            let (d4, d6) = (difference(z, 0), difference(z, 1));
            let change: [f64; STATES] = std::array::from_fn(|s| d6[s] - d4[s]);
            // No change at all (no light: F's series is G's own): the series converges, whatever the reading.
            if most(&change) == 0.0 { 0.0 } else { most(&change) / most(&d4) }
        })
        .collect();
    let over = ratios.iter().filter(|&&x| !(x <= 1.0)).count();
    (over > 0).then(|| {
        let worst = ratios.iter().copied().fold(0.0_f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
        format!("{MODEL_INVALID}：首组 {} 个起点里 {over} 个上，多一阶的改变比读数本身还大（最大比 {worst:.2}），8 态展开不收敛", frozen.len())
    })
}

/// What the reading did, for the run's trace.
pub(crate) struct Done {
    pub groups: usize,
    pub trajectories: usize,
    pub failed: usize,
    /// The largest true A over its target, the largest half width and thinning's error over the target, on the rung
    /// booked.
    pub largest: f64,
    pub half: f64,
    pub thin: f64,
    /// The rungs kept and the rung booked.
    pub rungs: usize,
    pub booked: usize,
    /// The points made, F's build (s), the pricing's own time (s).
    pub points: usize,
    pub build_s: f64,
    pub priced_s: f64,
}

/// The reading in progress (module documentation): F, the level read on and its paths, the sums so far.
pub(crate) struct Reading {
    /// None where F could not be built (flagged).
    f_model: Option<Model>,
    hbar_over_mass: f64,
    /// The level's τ (µs) and its paths in their numbers' order.
    tau: f64,
    paths: Vec<Path>,
    /// The outputs after t = 0 and the rungs kept (`rungs_of`).
    outputs: Vec<f64>,
    rungs: usize,
    /// Per rung the sums of the trajectories read on it or a finer one.
    sums: Vec<Sums>,
    /// Per trajectory read, in order: the finest rung it is read on and its readings there (index of the output,
    /// reading), ascending -- what a finer rung adds its points to (`refine`); none where a point failed.
    kept: Vec<Option<(usize, Vec<(usize, Value)>)>>,
    /// The trajectories read (the paths' first so many), the finest rung every one of them is read on, the rung booked.
    read: usize,
    finest: usize,
    booked: usize,
    groups: usize,
    failed: usize,
    first_failure: Option<String>,
    /// The early signal and F's failure.
    flags: Vec<String>,
    /// The points made and their work: what a point costs.
    points: usize,
    point_work: Work,
    /// For the trace (`Done`).
    build_s: f64,
    priced_s: f64,
}

impl Reading {
    /// On F as built (`build_f_timed`: the model or why it could not be built, and the seconds it took), the points at
    /// the first group's `starts` made (t = 0) and the early signal on them (module documentation). `times` the
    /// outputs, t = 0 among them. Work: the points'.
    pub fn start(setup: &Setup, (built, build_s): (Result<Model, String>, f64), g_model: &Model, starts: &[(Vec3, Vec3)], times: &[f64]) -> (Reading, Work) {
        let (f_model, mut flags) = match built {
            Ok(f) => (Some(f), Vec::new()),
            Err(e) => (None, vec![format!("{MODEL_READ_FAILED}：32 态模型建不起来（{e}）")]),
        };
        let mut work = Work::default();
        let mut frozen = Vec::new();
        if let Some(f) = &f_model {
            let paths: Vec<Path> = starts.iter().map(|&(r, kappa)| Path { number: 0, points: vec![(0.0, r, kappa)], lost: None }).collect();
            let made = read_paths(g_model, f, setup.hbar_over_mass, &paths, 0);
            work += made.point_work;
            frozen.extend(made.read.into_iter().flatten().flatten().map(|(_, z)| z));
        }
        flags.extend(early_signal(&frozen));
        let outputs: Vec<f64> = times.iter().copied().filter(|&t| t > 0.0).collect();
        let rungs = rungs_of(outputs.len());
        let reading = Reading {
            f_model,
            hbar_over_mass: setup.hbar_over_mass,
            tau: f64::NAN,
            paths: Vec::new(),
            sums: vec![Sums::new(outputs.len()); rungs],
            kept: Vec::new(),
            outputs,
            rungs,
            read: 0,
            finest: 0,
            booked: 0,
            groups: 0,
            failed: 0,
            first_failure: None,
            flags,
            points: starts.len(),
            point_work: work,
            build_s,
            priced_s: 0.0,
        };
        (reading, work)
    }

    /// The reading on the trajectories `paths` of the level at τ `tau` (module documentation's invariant: what is booked
    /// is read on trajectories of the result). The sums kept are those of trajectories among `paths`: a level's
    /// paths are its runs in their numbers' order and its groups are read in order, so on the same level they are all
    /// of those read where `paths` holds the trajectories read, and on another level none. Where none is kept, the
    /// first group of `paths` is read on the coarsest rung booked (`beat` after it); pricing reads on, and finer, from
    /// there (`more`). Work: its.
    pub fn on(&mut self, g_model: &Model, tau: f64, paths: &[Path], beat: &mut dyn FnMut()) -> Work {
        if !self.keeps(tau, paths) {
            (self.tau, self.read, self.finest, self.booked, self.groups, self.failed, self.first_failure) = (tau, 0, 0, 0, 0, 0, None);
            self.sums = vec![Sums::new(self.outputs.len()); self.rungs];
            self.kept.clear();
        }
        self.paths = paths.to_vec();
        if self.groups > 0 {
            return Work::default();
        }
        let work = self.group(g_model, coarsest(self.rungs), GROUP);
        beat();
        work
    }

    /// Whether every trajectory read so far is among `paths` of the level at τ `tau` (`on`).
    fn keeps(&self, tau: f64, paths: &[Path]) -> bool {
        self.tau == tau && self.read <= paths.len() && self.paths[..self.read].iter().zip(paths).all(|(a, b)| a.number == b.number)
    }

    /// The next `count` trajectories (as many as are left) read on rung `rung`, where F is built; their readings, on it
    /// and every coarser rung, summed in the paths' order. Work: theirs.
    fn group(&mut self, g_model: &Model, rung: usize, count: usize) -> Work {
        let Some(f_model) = &self.f_model else { return Work::default() };
        let from = self.read;
        if from >= self.paths.len() {
            return Work::default();
        }
        let these = &self.paths[from..(from + count).min(self.paths.len())];
        let made = read_paths(g_model, f_model, self.hbar_over_mass, these, rung);
        let mut work = made.point_work;
        let lost: Vec<Option<f64>> = these.iter().map(|p| p.lost).collect();
        for (r, lost) in made.read.into_iter().zip(lost) {
            match r {
                Ok(at) => {
                    work += add_rungs(&mut self.sums[rung..], rung, &at, &self.outputs, lost);
                    self.kept.push(Some((rung, at)));
                }
                Err(e) => {
                    self.failed += 1;
                    self.first_failure.get_or_insert(e);
                    self.kept.push(None);
                }
            }
        }
        self.read += these.len();
        self.groups += these.len().div_ceil(GROUP);
        self.finest = self.finest.max(rung);
        self.booked = self.booked.max(self.finest);
        self.points += made.points;
        self.point_work += made.point_work;
        work
    }

    /// Every trajectory read made finer to rung `rung` (module documentation: a coarser rung's points are among a finer
    /// one's): its points on `rung` not yet read made, and its readings on the rungs from `rung` to the one it was read
    /// on summed, in the trajectories' order. One whose new point fails is left out of those rungs (counted failed).
    /// Precondition: `rung` < `finest`. Work: the points made and the readings.
    fn refine(&mut self, g_model: &Model, rung: usize) -> Work {
        let Some(f_model) = &self.f_model else { return Work::default() };
        let read = &self.paths[..self.read];
        let at: Vec<Vec<usize>> = read
            .iter()
            .zip(&self.kept)
            .map(|(p, k)| match k {
                Some((q, have)) if *q > rung => p.on_rung(rung).into_iter().filter(|j| have.binary_search_by_key(j, |x| x.0).is_err()).collect(),
                _ => Vec::new(),
            })
            .collect();
        let made = read_points(g_model, f_model, self.hbar_over_mass, read, &at);
        let mut work = made.point_work;
        for (i, r) in made.read.into_iter().enumerate() {
            let Some((q, have)) = &mut self.kept[i] else { continue };
            if *q <= rung {
                continue;
            }
            match r {
                Ok(new) => {
                    have.extend(new);
                    have.sort_by_key(|x| x.0);
                    work += add_rungs(&mut self.sums[rung..*q], rung, have, &self.outputs, self.paths[i].lost);
                    *q = rung;
                }
                Err(e) => {
                    self.failed += 1;
                    self.first_failure.get_or_insert(e);
                    self.kept[i] = None;
                }
            }
        }
        self.finest = rung;
        self.points += made.points;
        self.point_work += made.point_work;
        work
    }

    /// The work of reading the next `groups` groups on rung `rung` (module documentation): their points on it, at the
    /// work a point took so far.
    fn cost(&self, rung: usize, groups: usize) -> f64 {
        let per_point = self.point_work.0 / self.points.max(1) as f64;
        let next = &self.paths[self.read..(self.read + groups * GROUP).min(self.paths.len())];
        next.iter().map(|p| p.on_rung(rung).len() as f64 * per_point).sum()
    }

    /// The trajectories read on rung `rung` (on it or a finer one), their standard errors carried `more` on.
    fn summary(&self, rung: usize, more: usize) -> Summary {
        let coarser = (rung > 0).then(|| &self.sums[rung + 1]);
        summarize(&self.sums[rung], coarser, &self.outputs, more)
    }

    /// Groups read while reading on is the least total work (module documentation): per rung from `finest` to the
    /// coarsest booked and per m groups more (m = 0 through those left), the work is the product's count -- `price` on
    /// the rung's account with the standard errors carried m groups on, A(n) = |reading| + t(ν)·se·√(n_now/n) + the
    /// next order's change + the thinning's error, booked at min(A(n), ε/√2); none (no room, or no stop by
    /// `MOST_TRAJECTORIES`) counted at `MOST_TRAJECTORIES` -- times `per_trajectory`, plus the m groups' reading on the
    /// rung (`cost`). The m groups of the least are read on its rung and the price taken again while some m > 0 costs
    /// less than stopping on any rung; else the rung of the least stopping is booked. Before the price, groups are read
    /// on the finest rung while one not yet read counts at an output whose A is still unread (fewer than two readings
    /// count there): an unread A leaves its rows unread (never booked as zero), which no count prices. `beat` called
    /// after each group. Work: the groups'.
    pub fn more(&mut self, g_model: &Model, price: &(dyn Fn(&ModelAccount) -> Option<usize> + Sync), per_trajectory: f64, beat: &mut dyn FnMut()) -> Work {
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
            let (rung, more, finer) = self.plan(price, per_trajectory);
            self.priced_s += clock.elapsed().as_secs_f64();
            beat();
            if finer {
                work += self.refine(g_model, self.finest - 1);
                beat();
                continue;
            }
            self.booked = rung;
            if more == 0 {
                return work;
            }
            work += self.group(g_model, rung, more * GROUP);
            beat();
        }
    }

    /// The least total work (`more`): the rung, and the groups more read on it (none: stop); and whether to make the
    /// trajectories read finer first (`refine`): where the least lies on the finest rung read, and that rung is the
    /// coarsest booked (nothing coarser to compare) or costs strictly less than the next coarser one -- the work still
    /// falling towards the finer rungs, which no reading prices before their points are read. Precondition: `price`
    /// never counts more on a smaller A (a ledger's count falls, or stays, as its model error does).
    fn plan(&self, price: &(dyn Fn(&ModelAccount) -> Option<usize> + Sync), per_trajectory: f64) -> (usize, usize, bool) {
        let left = self.paths.len().saturating_sub(self.read);
        let most = left.div_ceil(GROUP);
        let count = |rung: usize, more: usize| price(&account_of(&self.summary(rung, more))).map_or(MOST_TRAJECTORIES as f64, |c| c as f64) * per_trajectory;
        let top = coarsest(self.rungs).max(self.finest);
        let rungs = self.finest..=top;
        // Per rung its count stopping now and with every group left read (each a pure function of the rung): priced
        // on the pool, read below in the rungs' order.
        let ends: Vec<(f64, f64)> = rungs.clone().into_par_iter().map(|rung| (count(rung, 0), if most > 0 { count(rung, left) } else { f64::NAN })).collect();
        // The least total priced per rung (`lowest`, from finest up), for the refinement's test.
        let mut lowest = vec![f64::INFINITY; top + 1 - self.finest];
        // Stopping: the rung of the least count, the finer where two tie.
        let (mut stop_rung, mut best) = (self.finest, f64::INFINITY);
        for rung in rungs.clone() {
            let c = ends[rung - self.finest].0;
            lowest[rung - self.finest] = c;
            if c < best {
                (stop_rung, best) = (rung, c);
            }
        }
        let mut choice = (stop_rung, 0);
        let finer = |choice: (usize, usize), lowest: &[f64]| self.finest > 0 && choice.0 == self.finest && (self.finest == top || lowest[0] < lowest[1]);
        if most == 0 {
            return (choice.0, choice.1, finer(choice, &lowest));
        }
        // The (rung, m) the walk below can price: the best only falls as it goes, so every m it prices passes the bound
        // with the best stopping (`least + reading < best` with this best) -- those counted on the pool beforehand (each
        // a pure function of (rung, m)), read below in the walk's order; one the walk stops before is counted and
        // dropped (CPU only, no result changes).
        let candidates: Vec<(usize, usize)> = rungs
            .clone()
            .flat_map(|rung| {
                let least = ends[rung - self.finest].1;
                (1..=most).take_while(move |&m| least + self.cost(rung, m) < best).map(move |m| (rung, m))
            })
            .collect();
        let counted: Vec<f64> = candidates.par_iter().map(|&(rung, m)| count(rung, (m * GROUP).min(left))).collect();
        let counted_at = |rung: usize, m: usize| counted[candidates.binary_search(&(rung, m)).expect("every (rung, m) the walk prices is a candidate")];
        for rung in rungs {
            // The count never grows as more is read (A(n) falls with n), so it is at least the count with every group
            // read: m groups on this rung can cost less than the best so far only where that count's work and their
            // reading do. Exact: no m that costs less is passed over, and none past the first that cannot is priced.
            let least = ends[rung - self.finest].1;
            for m in 1..=most {
                let reading = self.cost(rung, m);
                if least + reading >= best {
                    break;
                }
                let total = counted_at(rung, m) + reading;
                let at = &mut lowest[rung - self.finest];
                *at = at.min(total);
                if total < best {
                    (best, choice) = (total, (rung, m));
                }
            }
        }
        (choice.0, choice.1, finer(choice, &lowest))
    }

    /// Whether a group not yet read counts at an output where fewer than two readings count so far (its A unread; one
    /// rule with `summarize`, `counts`): the groups are read in order, so the next is read while any later one may fill
    /// such an output.
    fn fills_unread(&self) -> bool {
        let next = &self.paths[self.read.min(self.paths.len())..];
        let sums = &self.sums[self.finest];
        self.outputs.iter().enumerate().zip(&sums.at).any(|((i, &t), at)| at.counted < 2 && next.iter().any(|p| counts(i < p.points.len(), p.lost, t)))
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
        let thin = rows().map(|x| x.3 / POPULATION_TARGET).fold(0.0, larger);
        Done {
            groups: self.groups,
            trajectories: self.read - self.failed,
            failed: self.failed,
            largest,
            half,
            thin,
            rungs: self.rungs,
            booked: self.booked,
            points: self.points,
            build_s: self.build_s,
            priced_s: self.priced_s,
        }
    }
}

#[cfg(test)]
mod tests;
