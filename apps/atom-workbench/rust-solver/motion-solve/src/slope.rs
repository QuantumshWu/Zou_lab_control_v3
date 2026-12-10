//! |dO/dt| of the rows and the loss for the ledger's X̄·|dO/dt| (`13_node.md` §4; `looks::Strict`): a local straight
//! line through the outputs' estimates, its window the one of least mean square error, the error read from the data.
//!
//! - **Why not the neighbours' difference** (the old engine's `deviation_at`): each estimate carries its whole noise,
//!   so the difference over one output interval Δ reads √2·σ/Δ -- noise that grows as the outputs get denser, not
//!   the slope (IMPL_kernel_tolerance §2, §7.4: at 1 µs it read up to 200 times the slope).
//! - **The fit**: at output k, on the ladder of windows of half-width m_j = 2^j outputs, j = 0, 1, …, J (cut at the
//!   first and the last output; J the first window that holds every output), the least-squares line's slope ŝ_j
//!   through (t_i, O_i).
//! - **Its noise** Var_j: the delete-a-group jackknife of ŝ_j over the level's groups (`Tally::leaves`, the
//!   estimators' own leaves) -- every output of a group left out at once, so the outputs' correlation through
//!   their shared trajectories (the pumping's memory) is in it, with no correlation time to read.
//! - **Its bias** b_j: a slope's bias grows at least as the window's half-width (h for a window cut at an end,
//!   O(f'')·h; h² for a whole one, O(f''')·h²/10), so b_j ≤ |ŝ_{j+1} − ŝ_j| (b(2h) ≥ 2b(h): b(h) ≤ b(2h) − b(h));
//!   the widest, J, takes |ŝ_J − ŝ_{J−1}|; one window alone (J = 0) none. Its square read less the difference's
//!   own jackknife variance (an unbiased b², at least zero).
//! - **The window**: the j of least Var_j + b_j² -- the balance h* = (c·σ²·τ_c/f'''²)^{1/7} of a parametric fit,
//!   here with σ²τ_c read as the jackknife variance and f''' as the next window's difference, no parameter beside
//!   the ladder's ratio 2 (Richardson's: it sets where h can fall, not where it does). The same rule at every level:
//!   few groups make Var large and the window wide; one group (no jackknife) makes every Var infinite and the first
//!   window is kept, its look unread (`looks::read_of`) all the same.
//! - **Booked**: X̄·|ŝ_j*| in the strict part; X̄·√(Var_j* + b_j*²), the slope's own error, in the look's
//!   statistics (`product::pending`): the estimate's SE and it in quadrature.

use crate::tally::Tally;
use motion_stats::{jackknife, Estimate, Outputs};
use rayon::prelude::*;

/// Per quantity (the rows in their order, then the loss) and output: the slope |dO/dt| read (1/µs) and its root mean
/// square error (1/µs) (module documentation); NaN at an output where none is (one output alone).
#[derive(Clone, Debug, Default)]
pub(crate) struct Slopes {
    of: Vec<Vec<(f64, f64)>>,
}

impl Slopes {
    /// The slopes of the tally's rows and loss at its outputs (`outputs` the tally's own: their times and rows).
    /// Work: none counted (the ledger's).
    pub fn of(tally: &Tally, outputs: &[Outputs]) -> Slopes {
        crate::threads::par(|| Slopes::of_on_pool(tally, outputs))
    }

    /// `of`, on the pool.
    fn of_on_pool(tally: &Tally, outputs: &[Outputs]) -> Slopes {
        let times: Vec<f64> = outputs.iter().map(|o| o.t).collect();
        let rows = outputs.first().map_or(0, |o| o.rows.len());
        // per time, per series (all, then each group left out), the quantities' values (`Tally::rows_and_loss_leaves`:
        // the estimators' own values, without their axes or statistics)
        let per_time: Vec<Vec<Vec<f64>>> = times.par_iter().map(|&t| tally.rows_and_loss_leaves(t)).collect();
        let series = per_time.first().map_or(0, |s| s.len());
        let of = (0..rows + 1)
            .into_par_iter()
            .map(|q| {
                let ys: Vec<Vec<f64>> = (0..series).map(|i| per_time.iter().map(|p| p[i][q]).collect()).collect();
                read(&times, &ys)
            })
            .collect();
        Slopes { of }
    }

    /// Row s's slope and its error at output k.
    pub fn row(&self, s: usize, k: usize) -> (f64, f64) {
        self.of[s][k]
    }

    /// The loss's slope and its error at output k.
    pub fn loss(&self, k: usize) -> (f64, f64) {
        self.of[self.of.len() - 1][k]
    }
}

/// The sums of the rows `groups` at output k (the derived quantities, `Quantity::Group`): per group its slope and the
/// slope's error as a row's (`read` on the sum's own series), and its estimate -- the sum on all the groups of
/// trajectories and the jackknife of the sum itself over those left out (its rows move against each other: the
/// sum's spread is not theirs added). Work: none counted (a derived reading's).
pub(crate) fn group_reads(tally: &Tally, outputs: &[Outputs], groups: &[Vec<usize>], k: usize) -> Vec<((f64, f64), Estimate)> {
    let times: Vec<f64> = outputs.iter().map(|o| o.t).collect();
    let per_time: Vec<Vec<Vec<f64>>> = crate::threads::par(|| times.par_iter().map(|&t| tally.rows_and_loss_leaves(t)).collect());
    let series = per_time.first().map_or(0, |s| s.len());
    let reading = outputs[k].loss.groups;
    groups
        .iter()
        .map(|members| {
            let ys: Vec<Vec<f64>> = (0..series).map(|i| per_time.iter().map(|p| members.iter().map(|&s| p[i][s]).sum()).collect()).collect();
            let leaves: Vec<f64> = ys[1..].iter().map(|y| y[k]).collect();
            let se = (reading >= 2 && leaves.len() >= 2).then(|| jackknife(&leaves));
            (read(&times, &ys)[k], Estimate { value: ys[0][k], se, groups: reading })
        })
        .collect()
}

/// Prefix sums of a series for the windows' least-squares slopes.
struct Prefix {
    y: Vec<f64>,
    ty: Vec<f64>,
}

impl Prefix {
    fn of(times: &[f64], y: &[f64]) -> Prefix {
        let (mut sy, mut sty) = (vec![0.0; y.len() + 1], vec![0.0; y.len() + 1]);
        for (i, (&t, &v)) in times.iter().zip(y).enumerate() {
            sy[i + 1] = sy[i] + v;
            sty[i + 1] = sty[i] + t * v;
        }
        Prefix { y: sy, ty: sty }
    }
}

/// One quantity's slopes at every output (`Slopes`): `ys[0]` its estimates, `ys[1..]` each group left out.
fn read(times: &[f64], ys: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let n = times.len();
    let (mut st, mut stt) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    for (i, &t) in times.iter().enumerate() {
        st[i + 1] = st[i] + t;
        stt[i + 1] = stt[i] + t * t;
    }
    let prefixes: Vec<Prefix> = ys.iter().map(|y| Prefix::of(times, y)).collect();
    // The least-squares slope of series p on outputs a..=b: Σ(t − t̄)(y − ȳ)/Σ(t − t̄)².
    let fit = |p: &Prefix, a: usize, b: usize| {
        let m = (b + 1 - a) as f64;
        let (sum_t, sum_y) = (st[b + 1] - st[a], p.y[b + 1] - p.y[a]);
        let mean_t = sum_t / m;
        (p.ty[b + 1] - p.ty[a] - mean_t * sum_y) / (stt[b + 1] - stt[a] - mean_t * sum_t)
    };
    // the jackknife variance of a value over the groups left out (∞ with fewer than two)
    let jackknife = |left: &[f64]| {
        if left.len() < 2 {
            return f64::INFINITY;
        }
        let mean = left.iter().sum::<f64>() / left.len() as f64;
        (left.len() - 1) as f64 / left.len() as f64 * left.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>()
    };
    (0..n)
        .map(|k| {
            if n < 2 {
                return (f64::NAN, f64::NAN);
            }
            // the ladder's windows, each the slope on all and on each group left out
            let mut ladder: Vec<(f64, Vec<f64>)> = Vec::new();
            let mut half = 1usize;
            loop {
                let (a, b) = (k.saturating_sub(half), (k + half).min(n - 1));
                ladder.push((fit(&prefixes[0], a, b), prefixes[1..].iter().map(|p| fit(p, a, b)).collect()));
                if a == 0 && b == n - 1 {
                    break;
                }
                half *= 2;
            }
            let last = ladder.len() - 1;
            let mut best = (f64::INFINITY, 0usize);
            for j in 0..ladder.len() {
                let var = jackknife(&ladder[j].1);
                let bias2 = if last == 0 {
                    0.0
                } else {
                    let (u, v) = if j < last { (j, j + 1) } else { (j - 1, j) };
                    let d = ladder[v].0 - ladder[u].0;
                    let dl: Vec<f64> = ladder[v].1.iter().zip(&ladder[u].1).map(|(x, y)| x - y).collect();
                    let dv = jackknife(&dl);
                    if dv.is_finite() { (d * d - dv).max(0.0) } else { d * d }
                };
                let mse = var + bias2;
                if mse < best.0 {
                    best = (mse, j);
                }
            }
            (ladder[best.1].0.abs(), best.0.sqrt())
        })
        .collect()
}

#[cfg(test)]
mod tests;
