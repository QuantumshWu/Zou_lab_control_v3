//! The loss by the first-order dual (spec `17_select.md` §2.2, steps 2–4) 【R6 C.2】: on the bins' centres the
//! tridiagonal 𝒜 = μ(E)∂_E + D(E)∂²_E (non-uniform second differences, the drift by one-sided differences on the side
//! it comes from, a reflecting bottom ∂_Eu = 0, an absorbing node at E_esc where u = 1); u(E, τ) = P_E(lost within τ) by Crank–Nicolson from u(·, 0) = 0 on the readings' time
//! lattice; then δL(t) = E_paths ∫₀^{min(t, T_L)} [δμ(E_s)·∂_Eu(E_s, t − s) + δD(E_s)·∂²_Eu(E_s, t − s)] ds along
//! every walk, the strata's weights.

use super::pool::{at, Bin};


/// u, ∂_Eu, ∂²_Eu on the nodes (the bins' centres; the escape node's u = 1 held apart) at every τ of the lattice.
pub(crate) struct Backward {
    pub nodes: Vec<f64>,
    pub escape: f64,
    pub step: f64,
    /// [τ index][node].
    pub u: Vec<Vec<f64>>,
    pub du: Vec<Vec<f64>>,
    pub d2u: Vec<Vec<f64>>,
}

/// The second difference of node i: ∂²_E weights on (u_{i−1}, u_i, u_{i+1}), non-uniform, the bottom by its ghost
/// (∂_Eu = 0).
fn second(nodes: &[f64], escape: f64, i: usize) -> [f64; 3] {
    let right = if i + 1 < nodes.len() { nodes[i + 1] } else { escape };
    let hp = right - nodes[i];
    if i == 0 {
        // u_{−1} = u_1 at the mirror: ∂²u = 2(u_1 − u_0)/h².
        return [0.0, -2.0 / (hp * hp), 2.0 / (hp * hp)];
    }
    let hm = nodes[i] - nodes[i - 1];
    let s = hm + hp;
    [2.0 / (hm * s), -2.0 / (hm * hp), 2.0 / (hp * s)]
}

/// The drift's one-sided difference at node i on (u_{i−1}, u_i, u_{i+1}): forward where μ > 0, backward where μ < 0
/// (nought at the reflecting bottom). The same difference reads ∂_Eu for δμ (`Backward::du`): δ𝒜 is 𝒜's own stencil. With D ≥ 0 every off-diagonal of 𝒜 is then non-negative and
/// its rows sum to nought or less whatever the cell's Péclet number |μ|h/D, so u stays a probability in [0, 1] (with
/// Crank–Nicolson while ½·Δτ·|𝒜_ii| ≤ 1) -- the central difference's off-diagonals turn negative past Péclet 2: on PGC3D's bins (Péclet up to 556) it read u = −5.1
/// (AUDIT2_refnode_measured §14.1; the spec leaves the drift's difference open, 17 §2.2 l.43).
fn upwind(nodes: &[f64], escape: f64, i: usize, mu: f64) -> [f64; 3] {
    if i == 0 {
        return [0.0; 3];
    }
    let right = if i + 1 < nodes.len() { nodes[i + 1] } else { escape };
    if mu > 0.0 {
        let hp = right - nodes[i];
        [0.0, -1.0 / hp, 1.0 / hp]
    } else {
        let hm = nodes[i] - nodes[i - 1];
        [-1.0 / hm, 1.0 / hm, 0.0]
    }
}

/// The gap from the highest bin to the escape value in equal cells (the coordinator's rulings of 2026-11-26): each
/// cell as wide as the largest of the top two bins' spacing, |μ|·Δτ and √(2D·Δτ) -- μ and D the highest bin's, Δτ the
/// lattice step `step` --, the distance the drift or the diffusion covers in one step: a finer cell the time
/// discretization does not resolve. The nodes added carry the highest bin's μ and D. One cell across the gap makes the
/// drift's one-sided difference a numerical diffusion μ·gap/2 there (PGC3D: gap 103 rad/µs, μ 0.033, 1.7 against D
/// 0.045, u 0.245 where none reaches the escape value). The bins' spacing alone asked 741 683 cells of a scene whose
/// two bins stood 2.8e-4 apart below a gap of 211. The samples end at the highest bin: μ and D past it are the
/// nearest data's, an extrapolation (its sign the samples' noise, which the jackknife reads). Nothing added with
/// fewer than two nodes or no gap wider than a cell.
fn fill_gap(nodes: &mut Vec<f64>, mu: &mut Vec<f64>, dd: &mut Vec<f64>, escape: f64, step: f64) {
    let n = nodes.len();
    if n < 2 {
        return;
    }
    let (top, (m, d)) = (nodes[n - 1], (mu[n - 1], dd[n - 1]));
    let cell = (nodes[n - 1] - nodes[n - 2]).max(m.abs() * step).max((2.0 * d.max(0.0) * step).sqrt());
    let gap = escape - top;
    if !(cell > 0.0) || !(gap > cell) {
        return;
    }
    let cells = (gap / cell).ceil() as usize;
    let width = gap / cells as f64;
    for k in 1..cells {
        nodes.push(top + width * k as f64);
        mu.push(m);
        dd.push(d);
    }
}

/// The backward equation on the bins to the time `length` at the lattice step `step` (spec §2.2 steps 2–3).
/// Precondition: bins' centres ascending below `escape`; step > 0. Guarantee: Crank–Nicolson, second order in τ.
pub(crate) fn backward(bins: &[Bin], escape: f64, length: f64, step: f64) -> Result<Backward, String> {
    let mut nodes: Vec<f64> = bins.iter().map(|b| b.energy).filter(|&e| e < escape).collect();
    if nodes.is_empty() {
        return Err("no energy below the escape value".into());
    }
    let mut mu: Vec<f64> = bins.iter().filter(|b| b.energy < escape).map(|b| b.mu).collect();
    let mut dd: Vec<f64> = bins.iter().filter(|b| b.energy < escape).map(|b| b.diffusion).collect();
    fill_gap(&mut nodes, &mut mu, &mut dd, escape, step);
    let n = nodes.len();
    // 𝒜 (n × n) and the escape node's column (the boundary's source).
    let mut a = vec![[0.0f64; 3]; n];
    let mut source = vec![0.0; n];
    for i in 0..n {
        let (d1, d2) = (upwind(&nodes, escape, i, mu[i]), second(&nodes, escape, i));
        let row = [0, 1, 2].map(|k| mu[i] * d1[k] + dd[i] * d2[k]);
        a[i] = row;
        if i + 1 == n {
            source[i] = row[2];
        }
    }
    // I − ½Δτ𝒜, tridiagonal (spec §2.2), factored once by elimination without pivoting: 𝒜's off-diagonals are
    // non-negative and its rows sum to nought or less, so the matrix is strictly diagonally dominant. O(n) memory and
    // work a step (a dense factor held n² entries: 8.8 TB for the 741 683 nodes of the gap's first fill).
    let lower: Vec<f64> = (0..n).map(|i| if i > 0 { -0.5 * step * a[i][0] } else { 0.0 }).collect();
    let upper: Vec<f64> = (0..n).map(|i| if i + 1 < n { -0.5 * step * a[i][2] } else { 0.0 }).collect();
    let mut pivot = vec![0.0; n];
    let mut factor = vec![0.0; n];
    for i in 0..n {
        let d = 1.0 - 0.5 * step * a[i][1];
        pivot[i] = if i == 0 { d } else { d - factor[i] * upper[i - 1] };
        if !(pivot[i].abs() > 0.0) || !pivot[i].is_finite() {
            return Err("the backward equation's step is singular".to_string());
        }
        if i + 1 < n {
            factor[i + 1] = lower[i + 1] / pivot[i];
        }
    }
    let solve = |rhs: &mut [f64]| {
        for i in 1..n {
            rhs[i] -= factor[i] * rhs[i - 1];
        }
        rhs[n - 1] /= pivot[n - 1];
        for i in (0..n - 1).rev() {
            rhs[i] = (rhs[i] - upper[i] * rhs[i + 1]) / pivot[i];
        }
    };
    let steps = (length / step).ceil() as usize;
    let derivatives = |u: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let get = |j: isize| -> f64 {
            if j < 0 {
                u[1.min(n - 1)]
            } else if j as usize >= n {
                1.0
            } else {
                u[j as usize]
            }
        };
        let mut d1 = vec![0.0; n];
        let mut d2 = vec![0.0; n];
        for i in 0..n {
            let (s1, s2) = (upwind(&nodes, escape, i, mu[i]), second(&nodes, escape, i));
            let v = [get(i as isize - 1), get(i as isize), get(i as isize + 1)];
            d1[i] = s1.iter().zip(&v).map(|(s, x)| s * x).sum();
            d2[i] = s2.iter().zip(&v).map(|(s, x)| s * x).sum();
        }
        (d1, d2)
    };
    let mut u = vec![0.0; n];
    let (mut us, mut d1s, mut d2s) = (Vec::with_capacity(steps + 1), Vec::with_capacity(steps + 1), Vec::with_capacity(steps + 1));
    let (d1, d2) = derivatives(&u);
    us.push(u.clone());
    d1s.push(d1);
    d2s.push(d2);
    for _ in 0..steps {
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            let mut x = u[i] + 0.5 * step * a[i][1] * u[i] + step * source[i];
            if i > 0 {
                x += 0.5 * step * a[i][0] * u[i - 1];
            }
            if i + 1 < n {
                x += 0.5 * step * a[i][2] * u[i + 1];
            }
            rhs[i] = x;
        }
        solve(&mut rhs);
        u = rhs;
        let (d1, d2) = derivatives(&u);
        us.push(u.clone());
        d1s.push(d1);
        d2s.push(d2);
    }
    Ok(Backward { nodes, escape, step, u: us, du: d1s, d2u: d2s })
}

impl Backward {
    /// A node quantity at (E, τ): linear in E between the nodes (held below the first; above the escape value u = 1
    /// and its derivatives zero), linear in τ between the lattice's times (held beyond its end).
    fn value(&self, which: &[Vec<f64>], escape_value: f64, e: f64, tau: f64) -> f64 {
        if e >= self.escape {
            return escape_value;
        }
        let k = (tau / self.step).max(0.0);
        let k0 = (k.floor() as usize).min(which.len() - 1);
        let k1 = (k0 + 1).min(which.len() - 1);
        let s = (k - k0 as f64).clamp(0.0, 1.0);
        let in_e = |row: &[f64]| -> f64 {
            match self.nodes.iter().position(|&x| x >= e) {
                Some(0) => row[0],
                Some(i) => {
                    let t = (e - self.nodes[i - 1]) / (self.nodes[i] - self.nodes[i - 1]);
                    row[i - 1] + t * (row[i] - row[i - 1])
                }
                None => {
                    // Between the last node and the escape node.
                    let i = self.nodes.len() - 1;
                    let t = (e - self.nodes[i]) / (self.escape - self.nodes[i]);
                    row[i] + t * (escape_value - row[i])
                }
            }
        };
        (1.0 - s) * in_e(&which[k0]) + s * in_e(&which[k1])
    }
    pub(crate) fn u(&self, e: f64, tau: f64) -> f64 {
        self.value(&self.u, 1.0, e, tau)
    }
    pub(crate) fn du(&self, e: f64, tau: f64) -> f64 {
        let last = self.du.last().and_then(|r| r.last()).copied().unwrap_or(0.0);
        self.value(&self.du, if e >= self.escape { 0.0 } else { last }, e, tau)
    }
    pub(crate) fn d2u(&self, e: f64, tau: f64) -> f64 {
        let last = self.d2u.last().and_then(|r| r.last()).copied().unwrap_or(0.0);
        self.value(&self.d2u, if e >= self.escape { 0.0 } else { last }, e, tau)
    }
}

/// One walk as the dual reads it: its weight, its history (t µs, E rad/µs) and its loss time.
pub(crate) struct Walk<'a> {
    pub weight: f64,
    pub history: &'a [(f64, f64, [f64; 3])],
    pub lost_at: Option<f64>,
}

/// δL(t) for each output (spec §2.2 step 4): along each walk the history's readings before min(t, T_L), each over
/// its stretch to the next, δμ and δD pooled at its energy. Guarantee: the strata's weighted mean.
pub(crate) fn delta_loss(bins: &[Bin], back: &Backward, walks: &[Walk<'_>], times: &[f64]) -> Vec<f64> {
    let total: f64 = walks.iter().map(|w| w.weight).sum();
    times
        .iter()
        .map(|&t| {
            let mut sum = 0.0;
            for w in walks {
                let end = w.lost_at.map_or(t, |l| l.min(t));
                let h = w.history;
                for (k, &(s, e, _)) in h.iter().enumerate() {
                    if s >= end {
                        break;
                    }
                    let next = h.get(k + 1).map_or(end, |x| x.0.min(end));
                    let ds = next - s;
                    let dmu = at(bins, e, &|b| b.d_mu);
                    let dd = at(bins, e, &|b| b.d_diffusion);
                    sum += w.weight * ds * (dmu * back.du(e, t - s) + dd * back.d2u(e, t - s));
                }
            }
            if total > 0.0 {
                sum / total
            } else {
                0.0
            }
        })
        .collect()
}

/// The pooled model's reference loss L_model(t) = E_paths u(E_p(0), t) (spec §2.2, the self-check).
pub(crate) fn model_loss(back: &Backward, walks: &[Walk<'_>], times: &[f64]) -> Vec<f64> {
    let total: f64 = walks.iter().map(|w| w.weight).sum();
    times
        .iter()
        .map(|&t| {
            let s: f64 = walks.iter().filter_map(|w| w.history.first().map(|&(t0, e, _)| w.weight * back.u(e, t - t0))).sum();
            if total > 0.0 {
                s / total
            } else {
                0.0
            }
        })
        .collect()
}

/// The walks' own loss curve L(t) = E_paths 1{T_L ≤ t} (the scout's, on its model).
pub(crate) fn walked_loss(walks: &[Walk<'_>], times: &[f64]) -> Vec<f64> {
    let total: f64 = walks.iter().map(|w| w.weight).sum();
    times
        .iter()
        .map(|&t| {
            let s: f64 = walks.iter().filter(|w| w.lost_at.is_some_and(|l| l <= t)).map(|w| w.weight).sum();
            if total > 0.0 {
                s / total
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
