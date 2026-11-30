//! LIMIT-Y6 research (ZLC_Y6=loss): the loss look read with the energy process's drift from the walks' own occupation
//! and net crossings (the continuity equation), the diffusion and the two models' differences from the nodes; the
//! exact (Duhamel) difference L_c − L_r with the candidate's own escape probability. Default off.
//!
//! - The walks' generator A_w u = (1/m)·∂_E(D_w·ρ·∂_Eu) + (J/m)·∂_Eu, finite volume on equal-time cells of the walks'
//!   loss energies: m the walks' time in a cell, ρ their time per unit energy between neighbouring nodes, J the net
//!   crossings of a face (end above minus start above; a lost walk ends at the escape value), all per unit walk
//!   weight; D_w = D_ref + δD_G (the walks are G's). From the continuity equation μ_w = (J + ∂_E(D_w ρ))/ρ: the drift is
//!   never read from the instantaneous v·(F̄ − F_trap), whose conditional mean on few samples is noise (PGC3D 3.79 µs:
//!   μ/D +1.7 on the upper bins against the walks' occupation falling as e^{−E/6.4}).
//! - The reference A_r = A_w − δA_G, the candidate A_c = A_r + δA_c, δA = δμ∂_E + δD∂²_E from the node bins (held
//!   beyond them), each in the same conservative form (δD inside the conductance, δμ − ∂_E(δD ρ)/ρ an upwind drift).
//! - δL(t) = L_c(t) − L_r(t) = E_walks ∫₀^{min(t, T_L)} [(A_c − A_r) u_c](E_s, t − s) ds, one history a walk.
//! - Above the walks' highest energy the time above E is continued by its log-linear fit over the upper `tail` share
//!   of the walks' time (D, δμ, δD held at the highest bin's); the fit done twice (½, ¼) is the tail's booking.

use super::pool::{self, at, Bin};
use crate::paths::Accounts;

/// One walk: its weight, its history (t, E), its loss time.
struct W<'a> {
    weight: f64,
    history: &'a [(f64, f64, motion_core::Vec3)],
    lost_at: Option<f64>,
}

/// The grid and the walks' occupation.
struct Grid {
    nodes: Vec<f64>,
    mass: Vec<f64>,
    /// Face conductance factor ρ between node i and i+1 (time per unit energy), and at the escape face.
    rho: Vec<f64>,
    /// Net crossings per unit weight of the face above node i (the last: the escape face).
    j: Vec<f64>,
    escape: f64,
}

/// A tridiagonal generator: per node (lower, diag, upper) and the escape column (the source).
struct Gen {
    a: Vec<[f64; 3]>,
    src: Vec<f64>,
}

fn walks<'a>(accounts: &'a Accounts, keep: &dyn Fn(usize) -> bool) -> Vec<W<'a>> {
    let Some(paths) = accounts.paths.as_ref() else { return Vec::new() };
    paths.set.paths.iter().enumerate().filter(|(i, p)| keep(*i) && !p.late && !p.history.is_empty()).map(|(_, p)| W { weight: p.weight, history: &p.history, lost_at: p.lost_at }).collect()
}

fn grid(ws: &[W<'_>], escape: f64, factor: f64, tail: f64, top_d: f64, step: f64) -> Option<Grid> {
    let total_w: f64 = ws.iter().map(|w| w.weight).sum();
    let mut r: Vec<(f64, f64)> = Vec::new();
    for w in ws {
        let h = w.history;
        for k in 0..h.len() {
            let dt = if k + 1 < h.len() { h[k + 1].0 - h[k].0 } else if k > 0 { h[k].0 - h[k - 1].0 } else { 1.0 };
            if h[k].1 < escape {
                r.push((h[k].1, w.weight * dt));
            }
        }
    }
    if r.len() < 4 || !(total_w > 0.0) {
        return None;
    }
    r.sort_by(|a, b| a.0.total_cmp(&b.0));
    let tot: f64 = r.iter().map(|x| x.1).sum();
    // suffix sums: time at energies ≥ r[k].0
    let mut suffix = vec![0.0; r.len() + 1];
    for k in (0..r.len()).rev() {
        suffix[k] = suffix[k + 1] + r[k].1;
    }
    let emax = r[r.len() - 1].0;
    // the tail's log-linear fit over the readings whose time above is within the upper `tail` share
    let (mut sx, mut sy, mut sxx, mut sxy, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for k in 0..r.len() {
        if suffix[k] <= tail * tot && suffix[k] > 0.0 {
            let (x, y) = (r[k].0, suffix[k].ln());
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            n += 1.0;
        }
    }
    let slope = if n >= 2.0 && (n * sxx - sx * sx).abs() > 0.0 { (n * sxy - sx * sy) / (n * sxx - sx * sx) } else { -1.0 };
    let slope = if slope < 0.0 { slope } else { -1.0 / (escape - emax).max(1e-9) };
    let t_top = suffix[r.len() - 1];
    let above = |x: f64| -> f64 {
        if x >= emax {
            t_top * (slope * (x - emax)).exp() / total_w
        } else {
            suffix[r.partition_point(|y| y.0 < x)] / total_w
        }
    };
    // equal-time cells
    let nb = ((((r.len() as f64).sqrt()) * factor).ceil() as usize).clamp(2, r.len());
    let mut sums = vec![(0.0f64, 0.0f64); nb];
    let mut acc = 0.0;
    for &(e, wt) in &r {
        let k = ((nb as f64 * (acc + 0.5 * wt) / tot) as usize).min(nb - 1);
        sums[k].0 += e * wt;
        sums[k].1 += wt;
        acc += wt;
    }
    let mut nodes: Vec<f64> = Vec::new();
    for s in sums.iter().filter(|s| s.1 > 0.0) {
        let c = s.0 / s.1;
        if nodes.last().map_or(true, |&l| c > l) {
            nodes.push(c);
        }
    }
    if nodes.len() < 2 {
        return None;
    }
    // the gap to the escape value in cells as wide as the top spacing, the diffusion's reach in one step at most
    let top = nodes[nodes.len() - 1];
    let cell = (nodes[nodes.len() - 1] - nodes[nodes.len() - 2]).max((2.0 * top_d.max(0.0) * step).sqrt());
    let gap = escape - top;
    if cell > 0.0 && gap > cell {
        let cells = (gap / cell).ceil() as usize;
        for k in 1..cells {
            nodes.push(top + gap * k as f64 / cells as f64);
        }
    }
    let n = nodes.len();
    let face = |i: usize| -> f64 { 0.5 * (nodes[i] + nodes[i + 1]) };
    let mass: Vec<f64> = (0..n)
        .map(|i| {
            let lo = if i == 0 { tot / total_w } else { above(face(i - 1)) };
            let hi = if i + 1 < n { above(face(i)) } else { above(escape) };
            (lo - hi).max(1e-300)
        })
        .collect();
    let mut rho: Vec<f64> = (0..n - 1).map(|i| ((above(nodes[i]) - above(nodes[i + 1])) / (nodes[i + 1] - nodes[i])).max(1e-300)).collect();
    rho.push((-slope * above(escape)).max(1e-300));
    let crossings = |x: f64| -> f64 {
        ws.iter()
            .map(|w| {
                let e0 = w.history[0].1;
                let e1 = if w.lost_at.is_some() { escape } else { w.history[w.history.len() - 1].1 };
                w.weight * (f64::from(u8::from(e1 > x)) - f64::from(u8::from(e0 > x)))
            })
            .sum::<f64>()
            / total_w
    };
    let mut j: Vec<f64> = (0..n - 1).map(|i| crossings(face(i))).collect();
    j.push(crossings(escape - 1e-9 * escape.abs().max(1.0)));
    Some(Grid { nodes, mass, rho, j, escape })
}

/// The generator A_w + (δμ, δD) on the grid (`d_w` the walks' D per node).
fn generator(g: &Grid, d_w: &[f64], dmu: &[f64], dd: &[f64]) -> Gen {
    let n = g.nodes.len();
    let x = &g.nodes;
    let dt: Vec<f64> = (0..n).map(|i| (d_w[i] + dd[i]).max(0.0)).collect();
    let cond: Vec<f64> = (0..n).map(|i| if i + 1 < n { 0.5 * (dt[i] + dt[i + 1]) * g.rho[i] / (x[i + 1] - x[i]) } else { dt[i] * g.rho[i] / (g.escape - x[i]) }).collect();
    let ddr: Vec<f64> = (0..n).map(|i| if i + 1 < n { 0.5 * (dd[i] + dd[i + 1]) * g.rho[i] } else { dd[i] * g.rho[i] }).collect();
    let mut a = vec![[0.0; 3]; n];
    let mut src = vec![0.0; n];
    for i in 0..n {
        let m = g.mass[i];
        let right = if i + 1 < n { x[i + 1] } else { g.escape };
        let v = dmu[i] - (ddr[i] - if i > 0 { ddr[i - 1] } else { 0.0 }) / m;
        let up = cond[i] / m + g.j[i].max(0.0) / m + v.max(0.0) / (right - x[i]);
        let dn = if i > 0 { cond[i - 1] / m + (-g.j[i - 1]).max(0.0) / m + (-v).max(0.0) / (x[i] - x[i - 1]) } else { 0.0 };
        a[i] = [dn, -(up + dn), if i + 1 < n { up } else { 0.0 }];
        if i + 1 == n {
            src[i] = up;
        }
    }
    Gen { a, src }
}

/// u on the nodes at every τ of the lattice by Crank–Nicolson (the matrix diagonally dominant: off-diagonals ≥ 0,
/// rows sum to ≤ 0).
fn evolve(gen: &Gen, length: f64, step: f64) -> Option<Vec<Vec<f64>>> {
    let n = gen.a.len();
    let lower: Vec<f64> = (0..n).map(|i| -0.5 * step * gen.a[i][0]).collect();
    let upper: Vec<f64> = (0..n).map(|i| -0.5 * step * gen.a[i][2]).collect();
    let mut pivot = vec![0.0; n];
    let mut factor = vec![0.0; n];
    for i in 0..n {
        let d = 1.0 - 0.5 * step * gen.a[i][1];
        pivot[i] = if i == 0 { d } else { d - factor[i] * upper[i - 1] };
        if !(pivot[i].abs() > 0.0) || !pivot[i].is_finite() {
            return None;
        }
        if i + 1 < n {
            factor[i + 1] = lower[i + 1] / pivot[i];
        }
    }
    let steps = (length / step).ceil() as usize;
    let mut u = vec![0.0; n];
    let mut out = Vec::with_capacity(steps + 1);
    out.push(u.clone());
    for _ in 0..steps {
        let mut rhs: Vec<f64> = (0..n)
            .map(|i| {
                let mut x = u[i] + 0.5 * step * gen.a[i][1] * u[i] + step * gen.src[i];
                if i > 0 {
                    x += 0.5 * step * gen.a[i][0] * u[i - 1];
                }
                if i + 1 < n {
                    x += 0.5 * step * gen.a[i][2] * u[i + 1];
                }
                x
            })
            .collect();
        for i in 1..n {
            rhs[i] -= factor[i] * rhs[i - 1];
        }
        rhs[n - 1] /= pivot[n - 1];
        for i in (0..n - 1).rev() {
            rhs[i] = (rhs[i] - upper[i] * rhs[i + 1]) / pivot[i];
        }
        u = rhs;
        out.push(u.clone());
    }
    Some(out)
}

fn apply(gen: &Gen, u: &[f64]) -> Vec<f64> {
    let n = u.len();
    (0..n).map(|i| gen.a[i][1] * u[i] + if i > 0 { gen.a[i][0] * u[i - 1] } else { 0.0 } + if i + 1 < n { gen.a[i][2] * u[i + 1] } else { 0.0 } + gen.src[i]).collect()
}

/// A node quantity at (E, τ): linear in E between the nodes (held below the first; between the last node and the
/// escape value toward `escv`), linear in τ between the lattice's times (held beyond its end); 0 at or above escape
/// when `escv` is 0, 1 for u.
fn value(nodes: &[f64], escape: f64, step: f64, rows: &[Vec<f64>], escv: f64, e: f64, tau: f64) -> f64 {
    if e >= escape {
        return escv;
    }
    let k = (tau / step).max(0.0);
    let k0 = (k.floor() as usize).min(rows.len() - 1);
    let k1 = (k0 + 1).min(rows.len() - 1);
    let s = (k - k0 as f64).clamp(0.0, 1.0);
    let in_e = |row: &[f64]| -> f64 {
        match nodes.iter().position(|&x| x >= e) {
            Some(0) => row[0],
            Some(i) => row[i - 1] + (e - nodes[i - 1]) / (nodes[i] - nodes[i - 1]) * (row[i] - row[i - 1]),
            None => {
                let i = nodes.len() - 1;
                row[i] + (e - nodes[i]) / (escape - nodes[i]) * (escv - row[i])
            }
        }
    };
    (1.0 - s) * in_e(&rows[k0]) + s * in_e(&rows[k1])
}

/// The loss read on the paths `keep` (samples on every `stride`-th node, bins and cells × `factor`, the tail fit
/// over the upper `tail` share): per output [the booked |δL| + the walks' self-check, the signed δL], as
/// `loss_once_f`'s. All zero where it cannot be read.
pub(crate) fn loss_once(accounts: &Accounts, candidate: usize, times: &[f64], keep: &dyn Fn(usize) -> bool, stride: usize, factor: f64, tail: f64) -> Vec<[f64; 2]> {
    let zero = vec![[0.0, 0.0]; times.len()];
    let Some(paths) = accounts.paths.as_ref() else { return zero };
    let length = paths.run.max(times.iter().copied().fold(0.0, f64::max));
    let step = super::lattice(accounts, times);
    let ws = walks(accounts, keep);
    if ws.is_empty() {
        return zero;
    }
    let b: Vec<Bin> = pool::bins_f(&pool::samples_strided(accounts, candidate, keep, stride), factor);
    let bg: Vec<Bin> = pool::bins_f(&pool::samples_strided(accounts, 1, keep, stride), factor);
    if b.is_empty() || bg.is_empty() {
        return zero;
    }
    let top_d = b[b.len() - 1].diffusion;
    let Some(g) = grid(&ws, accounts.escape, factor, tail, top_d, step) else { return zero };
    let col = |bins: &[Bin], f: &dyn Fn(&Bin) -> f64| -> Vec<f64> { g.nodes.iter().map(|&x| at(bins, x, f)).collect() };
    let d_w: Vec<f64> = col(&b, &|x| x.diffusion).iter().zip(col(&bg, &|x| x.d_diffusion)).map(|(a, c)| a + c).collect();
    let (dmu_c, dd_c, dmu_g, dd_g) = (col(&b, &|x| x.d_mu), col(&b, &|x| x.d_diffusion), col(&bg, &|x| x.d_mu), col(&bg, &|x| x.d_diffusion));
    let neg = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| -x).collect() };
    let sub = |a: &[f64], c: &[f64]| -> Vec<f64> { a.iter().zip(c).map(|(x, y)| x - y).collect() };
    let gen_r = generator(&g, &d_w, &neg(&dmu_g), &neg(&dd_g));
    let gen_c = generator(&g, &d_w, &sub(&dmu_c, &dmu_g), &sub(&dd_c, &dd_g));
    let gen_w = generator(&g, &d_w, &vec![0.0; d_w.len()], &vec![0.0; d_w.len()]);
    let (Some(uc), Some(uw)) = (evolve(&gen_c, length, step), evolve(&gen_w, length, step)) else { return zero };
    let da: Vec<Vec<f64>> = uc.iter().map(|u| apply(&gen_c, u).iter().zip(apply(&gen_r, u)).map(|(a, c)| a - c).collect()).collect();
    let total: f64 = ws.iter().map(|w| w.weight).sum();
    times
        .iter()
        .map(|&t| {
            let (mut dl, mut lw_model, mut lw) = (0.0, 0.0, 0.0);
            for w in &ws {
                let h = w.history;
                let end = w.lost_at.map_or(t, |l| l.min(t));
                lw_model += w.weight * value(&g.nodes, g.escape, step, &uw, 1.0, h[0].1, t - h[0].0);
                if w.lost_at.is_some_and(|l| l <= t) {
                    lw += w.weight;
                }
                for (k, &(s, e, _)) in h.iter().enumerate() {
                    if s >= end {
                        break;
                    }
                    let next = h.get(k + 1).map_or(end, |x| x.0.min(end));
                    dl += w.weight * (next - s) * value(&g.nodes, g.escape, step, &da, 0.0, e, t - s);
                }
            }
            let (dl, lw_model, lw) = (dl / total, lw_model / total, lw / total);
            // the self-check, as the engine's (spec 17 §2.2 l.47): the walks' own generator against their count
            let gap = (lw_model - lw).abs();
            let check = if gap > 0.0 { gap / lw_model.max(gap) * dl.abs() } else { 0.0 };
            [dl.abs() + check, dl]
        })
        .collect()
}
