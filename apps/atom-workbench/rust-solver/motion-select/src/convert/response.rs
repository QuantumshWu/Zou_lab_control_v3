//! LIMIT-G round 11 research (ZLC_TRESP=1): the temperature's response read on the scout ensemble itself.
//!
//! The derivation (LIMIT_G §68): the candidate's generator is the reference's plus δL; to first order
//! δ⟨f(X_t)⟩ = ∫₀ᵗ ds E[(δL u)(X_s, t − s)], u(x, τ) = E_x[f(X_τ)]. For an added kinetic power δP_b (a momentum
//! diffusion, or a friction linear in v_b, which acts alike on u), (δL u) = δD_b·∂²_{v_b}u with δD_b = δP_b·k_B/(2m).
//! The held kinetic temperature T_a(t) = ⟨τ_a(t)⟩_held, τ_a = m(v_a − v̄_a)²/k_B: f = (τ_a(t) − T_a(t))·1_held(t), over
//! the held share. u is read by a linear regression over the walks alive at s on a basis of the state there,
//! φ = {1, τ_x, τ_y, τ_z, (r_x − r̄_x)², (r_y − r̄_y)², (r_z − r̄_z)²}; of these only τ_b has a second v_b-derivative
//! (2m/k_B), so ∂²_{v_b}u·k_B/(2m) = c_{τ_b}(s, t) and
//!     δT_a(t) = Σ_b ∫₀ᵗ ds c_{ab}(s, t)·(N_alive(s)/N_held(t))·δP̄_b(s),
//! δP̄_b(s) the alive walks' mean of the bins' δP_b at their energy. No α: the trap's potential share, the axes'
//! exchange, the loss of the hottest atoms and the friction are all in c. The statistics: the delete-a-group
//! jackknife over the scout's groups for c (with δP̄ held), beside the paths' jackknife for δP̄.
use std::sync::{Arc, Mutex};

/// One scout walk's readings: (t µs, held, loss energy rad/µs, r µm, v µm/µs).
pub(crate) type Reading = (f64, bool, f64, [f64; 3], [f64; 3]);

/// The scout ensemble the kernel is read on: per walk its readings and its group; m/k_B as 1/(ħ/m·k_B/ħ).
#[derive(Clone)]
pub(crate) struct Ensemble {
    pub walks: Vec<Vec<Reading>>,
    pub groups: Vec<usize>,
    pub hm_kt: f64,
}

/// The kernel on the grid (s, ds) × times: per set (0 all, then each group left out) the total temperature's
/// Σ_a c_ab/3·N_alive/N_held per (s, t, b); the per-axis c for set 0; per s the alive walks' energies.
pub(crate) struct Kernel {
    pub s: Vec<(f64, f64)>,
    pub times: Vec<f64>,
    pub sets: Vec<Vec<f64>>,
    pub axes: Vec<f64>,
    pub alive: Vec<Vec<f64>>,
}

static ENSEMBLE: Mutex<Option<Arc<Ensemble>>> = Mutex::new(None);
static KERNEL: Mutex<Vec<(usize, Vec<f64>, Arc<Kernel>)>> = Mutex::new(Vec::new());

pub(crate) fn active() -> bool {
    std::env::var("ZLC_TRESP").is_ok() && ENSEMBLE.lock().unwrap().is_some()
}

/// The ensemble's walks (0 with none).
pub(crate) fn size() -> usize {
    ENSEMBLE.lock().unwrap().as_ref().map_or(0, |e| e.walks.len())
}

/// Sets the scout ensemble (select.rs, each round after the scout's top-up).
pub(crate) fn set(e: Ensemble) {
    *ENSEMBLE.lock().unwrap() = Some(Arc::new(e));
}

/// The kernel at these output times (cached on the ensemble's size and the times).
pub(crate) fn kernel(times: &[f64]) -> Option<Arc<Kernel>> {
    let e = ENSEMBLE.lock().unwrap().clone()?;
    let mut cache = KERNEL.lock().unwrap();
    if let Some((_, _, k)) = cache.iter().find(|(n, t, _)| *n == e.walks.len() && t.as_slice() == times) {
        return Some(k.clone());
    }
    let begun = std::time::Instant::now();
    let k = Arc::new(build(&e, times));
    let lens = e.walks.iter().map(|w| w.len()).fold((usize::MAX, 0), |m, l| (m.0.min(l), m.1.max(l)));
    let t1 = e.walks.iter().filter_map(|w| w.get(1).map(|r| r.0)).fold((f64::INFINITY, 0.0_f64), |m, t| (m.0.min(t), m.1.max(t)));
    eprintln!("DIAGTRESP readings per walk {lens:?}, second reading at {t1:?}");
    eprintln!("DIAGTRESP kernel: {} walks, {} groups, {} s-points, {} times, {:.2} s", e.walks.len(), k.sets.len() - 1, k.s.len(), times.len(), begun.elapsed().as_secs_f64());
    cache.retain(|(n, _, _)| *n == e.walks.len());
    cache.push((e.walks.len(), times.to_vec(), k.clone()));
    Some(k)
}

const NF: usize = 7;

/// A x = b for the 7 × 7 A and 7 × cols b (row-major), Gaussian elimination with partial pivoting.
fn solve7(a: &[[f64; NF]; NF], b: &[f64], cols: usize) -> Vec<f64> {
    let mut m = *a;
    let mut x = b.to_vec();
    for i in 0..NF {
        let p = (i..NF).max_by(|&r, &q| m[r][i].abs().total_cmp(&m[q][i].abs())).unwrap();
        m.swap(i, p);
        if p != i {
            for c in 0..cols {
                x.swap(i * cols + c, p * cols + c);
            }
        }
        let d = m[i][i];
        if d.abs() < 1e-300 {
            continue;
        }
        for r in (i + 1)..NF {
            let f = m[r][i] / d;
            if f == 0.0 {
                continue;
            }
            for c in i..NF {
                m[r][c] -= f * m[i][c];
            }
            for c in 0..cols {
                x[r * cols + c] -= f * x[i * cols + c];
            }
        }
    }
    for i in (0..NF).rev() {
        let d = m[i][i];
        for c in 0..cols {
            let mut v = x[i * cols + c];
            for j in (i + 1)..NF {
                v -= m[i][j] * x[j * cols + c];
            }
            x[i * cols + c] = if d.abs() < 1e-300 { 0.0 } else { v / d };
        }
    }
    x
}

fn build(e: &Ensemble, times: &[f64]) -> Kernel {
    use rayon::prelude::*;
    let n = e.walks.len();
    let nr = e.walks.iter().map(|w| w.len()).min().unwrap_or(0);
    let grid: Vec<f64> = if n > 0 { e.walks[0][..nr].iter().map(|r| r.0).collect() } else { Vec::new() };
    let mut gs: Vec<usize> = e.groups.clone();
    gs.sort_unstable();
    gs.dedup();
    // The jackknife's blocks: the scout's groups dealt into at most 32 (the delete-a-block jackknife; fewer, larger
    // blocks bound the kernel's memory, the estimate of its SE unchanged in expectation).
    let ng = gs.len().min(32);
    let gi: Vec<usize> = e.groups.iter().map(|g| gs.binary_search(g).unwrap() % ng.max(1)).collect();
    let nt = times.len();
    // Each output time's reading: the last at or before it.
    let tk: Vec<Option<usize>> = times.iter().map(|&t| grid.iter().rposition(|&g| g <= t * (1.0 + 1e-12) + 1e-9)).collect();
    // Per reading the held walks' mean v and r (all walks; the leave-a-group shift of the means is second order).
    let mut vm = vec![[0.0; 3]; nr];
    let mut rm = vec![[0.0; 3]; nr];
    for k in 0..nr {
        let held: Vec<&Reading> = e.walks.iter().map(|w| &w[k]).filter(|r| r.1).collect();
        let c = held.len().max(1) as f64;
        for a in 0..3 {
            vm[k][a] = held.iter().map(|r| r.4[a]).sum::<f64>() / c;
            rm[k][a] = held.iter().map(|r| r.3[a]).sum::<f64>() / c;
        }
    }
    let tau = |w: usize, k: usize| -> [f64; 3] {
        let v = e.walks[w][k].4;
        [0, 1, 2].map(|a| (v[a] - vm[k][a]).powi(2) / e.hm_kt)
    };
    // Per output and group: Σ τ_a·1_held and Σ 1_held; per set the temperatures and the held counts.
    let mut tsum = vec![vec![[0.0; 3]; nt]; ng];
    let mut hsum = vec![vec![0.0; nt]; ng];
    for w in 0..n {
        for (j, k) in tk.iter().enumerate() {
            if let Some(k) = *k {
                if e.walks[w][k].1 {
                    let t = tau(w, k);
                    for a in 0..3 {
                        tsum[gi[w]][j][a] += t[a];
                    }
                    hsum[gi[w]][j] += 1.0;
                }
            }
        }
    }
    let nsets = ng + 1;
    let tmean: Vec<Vec<([f64; 3], f64)>> = (0..nsets)
        .map(|s| {
            (0..nt)
                .map(|j| {
                    let (mut t, mut h) = ([0.0; 3], 0.0);
                    for g in 0..ng {
                        if s > 0 && g == s - 1 {
                            continue;
                        }
                        for a in 0..3 {
                            t[a] += tsum[g][j][a];
                        }
                        h += hsum[g][j];
                    }
                    ([0, 1, 2].map(|a| if h > 1.0 { t[a] / (h - 1.0) } else { 0.0 }), h)
                })
                .collect()
        })
        .collect();
    // The s grid: every reading, strided to at most 250 points.
    let stride = ((nr + 249) / 250).max(1);
    let sidx: Vec<usize> = (0..nr).step_by(stride).collect();
    let step = if grid.len() >= 2 { grid[1] - grid[0] } else { 1.0 };
    let s: Vec<(f64, f64)> = sidx.iter().map(|&k| (grid[k], step * stride as f64)).collect();
    let cols = 4 * nt; // τ_a(t)·1_h (3nt), then 1_h (nt)
    let rows: Vec<(Vec<Vec<f64>>, Vec<f64>, Vec<f64>)> = sidx
        .par_iter()
        .map(|&k| {
            let mut a = vec![[[0.0; NF]; NF]; ng];
            let mut b = vec![vec![0.0; NF * cols]; ng];
            let mut alive = vec![0.0; ng];
            let mut energies = Vec::new();
            for w in 0..n {
                let r = &e.walks[w][k];
                if !r.1 {
                    continue;
                }
                energies.push(r.2);
                let t0 = tau(w, k);
                let phi = [1.0, t0[0], t0[1], t0[2], (r.3[0] - rm[k][0]).powi(2), (r.3[1] - rm[k][1]).powi(2), (r.3[2] - rm[k][2]).powi(2)];
                let g = gi[w];
                alive[g] += 1.0;
                for i in 0..NF {
                    for j in 0..NF {
                        a[g][i][j] += phi[i] * phi[j];
                    }
                }
                for (j, kk) in tk.iter().enumerate() {
                    let Some(kk) = *kk else { continue };
                    if kk < k || !e.walks[w][kk].1 {
                        continue;
                    }
                    let tt = tau(w, kk);
                    for i in 0..NF {
                        let row = &mut b[g][i * cols..(i + 1) * cols];
                        for c in 0..3 {
                            row[j * 3 + c] += phi[i] * tt[c];
                        }
                        row[3 * nt + j] += phi[i];
                    }
                }
            }
            let mut out_sets = Vec::with_capacity(nsets);
            let mut axes = vec![0.0; nt * 9];
            for set in 0..nsets {
                let mut aa = [[0.0; NF]; NF];
                let mut bb = vec![0.0; NF * cols];
                let mut na = 0.0;
                for g in 0..ng {
                    if set > 0 && g == set - 1 {
                        continue;
                    }
                    for i in 0..NF {
                        for j in 0..NF {
                            aa[i][j] += a[g][i][j];
                        }
                    }
                    for (x, y) in bb.iter_mut().zip(&b[g]) {
                        *x += y;
                    }
                    na += alive[g];
                }
                // The regression of (τ_a(t) − T_a(t))·1_h(t) on φ: right-hand sides B_τ − T·B_1.
                let mut rhs = vec![0.0; NF * 3 * nt];
                for i in 0..NF {
                    for j in 0..nt {
                        let (tm, _) = tmean[set][j];
                        for c in 0..3 {
                            rhs[i * 3 * nt + j * 3 + c] = bb[i * cols + j * 3 + c] - tm[c] * bb[i * cols + 3 * nt + j];
                        }
                    }
                }
                let mut row = vec![0.0; nt * 3];
                if na > NF as f64 + 2.0 {
                    let c = solve7(&aa, &rhs, 3 * nt);
                    for j in 0..nt {
                        let (_, nh) = tmean[set][j];
                        let Some(kk) = tk[j] else { continue };
                        if nh <= 0.0 || kk < k {
                            continue;
                        }
                        let scale = na / nh;
                        for bx in 0..3 {
                            let coef = |ai: usize| c[(1 + bx) * 3 * nt + j * 3 + ai] * scale;
                            row[j * 3 + bx] = (coef(0) + coef(1) + coef(2)) / 3.0;
                            if set == 0 {
                                for ai in 0..3 {
                                    axes[j * 9 + ai * 3 + bx] = coef(ai);
                                }
                            }
                        }
                    }
                }
                out_sets.push(row);
            }
            (out_sets, axes, energies)
        })
        .collect();
    let mut sets = vec![Vec::with_capacity(s.len() * nt * 3); nsets];
    let mut axes = Vec::with_capacity(s.len() * nt * 9);
    let mut alive = Vec::with_capacity(s.len());
    for (os, ax, en) in rows {
        for (set, r) in os.into_iter().enumerate() {
            sets[set].extend(r);
        }
        axes.extend(ax);
        alive.push(en);
    }
    Kernel { s, times: times.to_vec(), sets, axes, alive }
}

impl Kernel {
    /// Per s the alive walks' mean of a field per axis at their energy.
    pub(crate) fn along(&self, field: &dyn Fn(f64) -> [f64; 3]) -> Vec<[f64; 3]> {
        self.alive
            .iter()
            .map(|en| {
                let mut m = [0.0; 3];
                for &x in en {
                    let f = field(x);
                    for a in 0..3 {
                        m[a] += f[a];
                    }
                }
                let c = en.len().max(1) as f64;
                m.map(|v| v / c)
            })
            .collect()
    }
    /// The weight of grid point s in ∫ to t: its ds, half at the last one.
    fn weight(s: f64, ds: f64, t: f64) -> f64 {
        if s > t + 1e-9 {
            0.0
        } else if s + ds > t + 1e-9 {
            0.5 * ds
        } else {
            ds
        }
    }
    /// The total temperature's δT at output j for set `set` of a power series per s (µK/µs), s ≥ `from` only.
    pub(crate) fn total(&self, set: usize, series: &[[f64; 3]], j: usize, from: f64) -> f64 {
        let nt = self.times.len();
        let t = self.times[j];
        let mut sum = 0.0;
        for (si, &(s, ds)) in self.s.iter().enumerate() {
            if s < from {
                continue;
            }
            let w = Self::weight(s, ds, t);
            if w == 0.0 {
                continue;
            }
            for b in 0..3 {
                sum += self.sets[set][(si * nt + j) * 3 + b] * series[si][b] * w;
            }
        }
        sum
    }
    /// The per-axis δT_a at output j (set 0).
    pub(crate) fn per_axis(&self, series: &[[f64; 3]], j: usize) -> [f64; 3] {
        let nt = self.times.len();
        let t = self.times[j];
        let mut out = [0.0; 3];
        for (si, &(s, ds)) in self.s.iter().enumerate() {
            let w = Self::weight(s, ds, t);
            if w == 0.0 {
                continue;
            }
            for a in 0..3 {
                for b in 0..3 {
                    out[a] += self.axes[(si * nt + j) * 9 + a * 3 + b] * series[si][b] * w;
                }
            }
        }
        out
    }
}
