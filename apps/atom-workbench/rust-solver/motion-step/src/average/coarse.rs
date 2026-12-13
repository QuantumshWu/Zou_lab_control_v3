//! Left preconditioner for the harmonic resolvent. Only the preconditioner uses the ground-block
//! approximation below. The operator used by the outer projection and the density all
//! keep the entire node.
//!
//! Separate the states a jump lands on (G) from the others (E). For a drive V_s from G to E,
//! T_s[e,a] = V_s[e,a] / (f_s + H_aa - H_ee) is its first optical response. Its return through
//! the light W_t and through the jumps gives a small approximation to the Schur complement on GG.
//! In particular s and t need not be the same tone. A slowly turning ground coherence can couple
//! to another one through a fast optical coherence even when no slot joins them directly.
//!
//! Keep the resonant GG entries together in a banded solve. The criterion only decides which
//! entries to precondition together. It never identifies two nearby frequencies as equal.

use super::band::Band;
use super::paired::{self, Layout};
use super::{Action, Average, Field, Jump, Lattice, Mat, C64, KERNEL_TOLERANCE};
use motion_core::{RealBlocks, Vector};
use rayon::prelude::*;
use std::collections::BTreeMap;

struct Tone {
    d: usize,
    response: Mat,
    back: Mat,
}

struct Entry {
    h: usize,
    k: usize,
}

/// The reduced couplings do not depend on a shift or the support of the current vector.
pub(super) struct Couplings {
    kernel: BTreeMap<usize, Mat>,
    energies: Vec<C64>,
    ground: Vec<bool>,
    position: Vec<usize>,
    width: f64,
    scale: f64,
    reach: usize,
    /// Stationary jump terms from excited pairs to the landed block.
    excited: Vec<Jump>,
}

pub(super) struct Coarse {
    slow: Vec<Entry>,
    lu: Band,
}

fn degree(v: &[i32]) -> usize {
    v.iter().map(|c| c.unsigned_abs() as usize).sum()
}

/// Measure holes inside the radius independently of leakage across its edge.
/// Either sign can contribute after evaluating the full, unprojected residual.
fn omitted_norm(defect: &Field, lattice: &Lattice, active: &paired::Support, radius: usize) -> f64 {
    let mut sum = 0.0;
    for (h, row) in defect.iter().enumerate().filter(|(_, row)| !row.is_empty()) {
        let representative = h.min(lattice.opposite[h]);
        if !active.contains(representative) && degree(&lattice.coordinates[h]) <= radius {
            sum += row.iter().map(|z| z.norm_sqr()).sum::<f64>();
        }
    }
    sum.sqrt()
}

impl Couplings {
    pub(super) fn new(av: &mut Average) -> Self {
        let (n, r) = (av.n, av.landed.len());
        let position: Vec<_> = (0..n).map(|i| av.landed.iter().position(|&j| j == i).unwrap_or(r)).collect();
        let ground: Vec<_> = position.iter().map(|&p| p < r).collect();
        let mut slots = BTreeMap::new();
        let all = std::iter::once((0, 0, &av.rest)).chain(av.slots.iter().map(|(d, m, g)| (*d, *m, g)));
        for (d, minus, row) in all {
            let mut g = Mat::zeros(n, n);
            for (i, rr) in row.rows.iter().enumerate() {
                for &(j, z) in rr {
                    g[(i, j)] = z;
                }
            }
            slots.insert(d, (minus, g));
        }
        let energies: Vec<_> = (0..n).map(|i| slots[&0].1[(i, i)]).collect();
        let mut tones = Vec::new();
        let mut kernel = BTreeMap::new();
        let empty = || Mat::zeros(r * r, r * r);
        for (&d, &(minus, ref g)) in &slots {
            let mut response = Mat::zeros(n, r);
            for (i, &a) in av.landed.iter().enumerate() {
                for e in 0..n {
                    if !ground[e] && g[(e, a)] != C64::ZERO {
                        let den = energies[a] + C64::real(av.lattice.moves[d].1) - energies[e];
                        if den != C64::ZERO {
                            response[(e, i)] = g[(e, a)] / den;
                        }
                    }
                }
                for (j, &b) in av.landed.iter().enumerate() {
                    if d == 0 && a == b || g[(a, b)] == C64::ZERO {
                        continue;
                    }
                    for k in 0..r {
                        kernel.entry(d).or_insert_with(empty)[(i * r + k, j * r + k)] += -C64::I * g[(a, b)];
                        kernel.entry(minus).or_insert_with(empty)[(k * r + i, k * r + j)] += C64::I * g[(a, b)].conj();
                    }
                }
            }
            if response.data.iter().any(|&z| z != C64::ZERO) {
                let back = slots.get(&minus).map(|s| s.1.clone()).unwrap_or_else(|| Mat::zeros(n, n));
                tones.push(Tone { d, response, back });
            }
        }

        // The return on d = s - t is -i W_{-t} T_s p, its adjoint on -d, and J_0(T_s p T_t†).
        let jump = av.jumps.iter().find(|(d, _)| *d == 0);
        for p in &tones {
            for q in &tones {
                let v: Vec<i32> = av.lattice.moves[p.d].0.iter().zip(&av.lattice.moves[q.d].0).map(|(a,b)| a - b).collect();
                let f = av.lattice.moves[p.d].1 - av.lattice.moves[q.d].1;
                let d = av.lattice.a_move(v.clone(), f);
                let minus = av.lattice.a_move(v.iter().map(|a| -a).collect(), -f);
                let h = Mat::mul(&q.back, &p.response).0;
                for i in 0..r {
                    for j in 0..r {
                        let u = -C64::I * h[(av.landed[i], j)];
                        for k in 0..r {
                            kernel.entry(d).or_insert_with(empty)[(i * r + k, j * r + k)] += u;
                            kernel.entry(minus).or_insert_with(empty)[(k * r + i, k * r + j)] += u.conj();
                        }
                    }
                }
                let a = kernel.entry(d).or_insert_with(empty);
                if let Some((_, jump)) = jump {
                    for &(o, i, z) in jump {
                        let row = position[o as usize / n] * r + position[o as usize % n];
                        for j in 0..r {
                            let val = z * p.response[(i as usize / n, j)];
                            if val != C64::ZERO {
                                for k in 0..r {
                                    a[(row, j * r + k)] += val * q.response[(i as usize % n, k)].conj();
                                }
                            }
                        }
                    }
                }
            }
        }
        kernel.retain(|_, m| m.data.iter().any(|&z| z != C64::ZERO));
        // Use the combined row and column strength of the coupling to separate nearly resonant
        // entries from those dominated by their free turning. A population's damping sets the
        // scale on the known trace component of the equation.
        let mut width = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..r * r {
            let mut sum = 0.0;
            for mat in kernel.values() {
                for j in 0..r * r {
                    sum += mat[(i, j)].norm_sqr() + mat[(j, i)].norm_sqr();
                }
            }
            width = width.max(sum.sqrt());
            if i / r == i % r {
                if let Some(m) = kernel.get(&0) {
                    scale = scale.max(m[(i, i)].re.abs());
                }
            }
        }
        let reach = av.lattice.moves.iter().map(|(v, _)| degree(v)).max().unwrap_or(0).max(1);
        let excited = av.jumps.iter().position(|(d, _)| *d == 0).map_or_else(Vec::new, |i| {
            av.search_jumps[i].iter().copied().filter(|&(_, k, _)| !ground[k as usize / n] && !ground[k as usize % n]).collect()
        });
        Self { kernel, energies, ground, position, width, scale, reach, excited }
    }

    fn denominator(&self, i: usize, j: usize, omega: f64, sigma: f64) -> C64 {
        C64::new(sigma, -omega) + C64::I * (self.energies[i] - self.energies[j].conj())
    }

    /// Breadth-first order keeps neighbouring harmonics near one another. A graph component
    /// is expanded only through its resonant blocks. All other entries use their diagonal.
    pub(super) fn factor(&self, lattice: &mut Lattice, landed: &[usize], sigma: f64, radius: usize) -> Result<Coarse, String> {
        let (n, r) = (self.energies.len(), landed.len());
        let mut by = BTreeMap::new();
        let mut cells = vec![0usize];
        let mut seen = std::collections::BTreeSet::from([0]);
        let mut slow = Vec::new();
        let mut index = 0;
        while index < cells.len() {
            let h = cells[index];
            index += 1;
            let start = slow.len();
            for &a in landed {
                for &b in landed {
                    if (self.energies[a].re - self.energies[b].re - lattice.omega[h]).abs() <= self.width {
                        slow.push(Entry { h, k: a * n + b });
                    }
                }
            }
            if start == slow.len() {
                continue;
            }
            by.insert(h, start..slow.len());
            for &d in self.kernel.keys() {
                let t = lattice.reach(h, d);
                if seen.insert(t) && degree(&lattice.coordinates[t]) <= radius + self.reach {
                    cells.push(t);
                }
            }
        }
        let mut width = 0;
        for (i, a) in slow.iter().enumerate() {
            for &d in self.kernel.keys() {
                let h = lattice.reach(a.h, d);
                if let Some(rows) = by.get(&h) {
                    width = width.max(i.abs_diff(rows.start)).max(i.abs_diff(rows.end - 1));
                }
            }
        }
        let mut m = Band::new(slow.len(), width);
        for (i, a) in slow.iter().enumerate() {
            m.add(i, i, self.denominator(a.k / n, a.k % n, lattice.omega[a.h], sigma));
            let c = self.position[a.k / n] * r + self.position[a.k % n];
            for (&d, op) in &self.kernel {
                let dest = lattice.reach(a.h, d);
                let Some(rows) = by.get(&dest) else { continue };
                for j in rows.clone() {
                    let b = &slow[j];
                    m.add(j, i, -op[(self.position[b.k / n] * r + self.position[b.k % n], c)]);
                    if d == 0 && a.k / n == a.k % n && b.k / n == b.k % n {
                        m.add(j, i, C64::real(self.scale / r as f64));
                    }
                }
            }
        }
        m.factor()?;
        Ok(Coarse { slow, lu: m })
    }

    /// Eliminate the optical coherences from the right hand side, then the excited dyads which
    /// feed the jumps. This triangular operation is part of the left preconditioner only.
    fn pre(&self, av: &mut Average, sigma: f64, coarse: &Coarse, b: &Field, folded: bool) -> Field {
        let n = av.n;
        let ground = &self.ground;
        let mut z: Field = b.par_iter().enumerate().map(|(h, row)| {
            if row.is_empty() {
                return Vec::new();
            }
            let mut x = vec![C64::ZERO; n * n];
            for (k, &u) in row.iter().enumerate() {
                if ground[k / n] != ground[k % n] {
                    x[k] = u / self.denominator(k / n, k % n, av.lattice.omega[h], sigma);
                }
            }
            x
        }).collect();
        let layout = if folded { Layout::Half } else { Layout::Full };
        let mut v = av.action(&paired::sources(&av.lattice, n, &z, layout), Action::Optical, folded);
        if v.len() < b.len() {
            v.resize_with(b.len(), Vec::new);
        }
        z.resize_with(v.len(), Vec::new);
        z.par_iter_mut().zip(v.par_iter_mut()).enumerate().for_each(|(h, (x, row))| {
            if let Some(src) = b.get(h).filter(|src| !src.is_empty()) {
                if row.is_empty() {
                    row.resize(n * n, C64::ZERO);
                }
                row.axpy(C64::ONE, src);
            }
            if row.is_empty() {
                return;
            }
            if x.is_empty() {
                x.resize(n * n, C64::ZERO);
            }
            for (k, &u) in row.iter().enumerate() {
                if !ground[k / n] && !ground[k % n] {
                    x[k] = u / self.denominator(k / n, k % n, av.lattice.omega[h], sigma);
                }
            }
            for &(o, i, z) in &self.excited {
                row[o as usize] += z * x[i as usize];
            }
            for &a in &av.landed {
                for &b in &av.landed {
                    x[a * n + b] = row[a * n + b] / (self.denominator(a, b, av.lattice.omega[h], sigma) + C64::real(self.scale));
                }
            }
        });
        // The band solve still couples both signs, including resonances across
        // the centre. Supply the missing right-hand sides by adjunction.
        let value = |h: usize, k: usize| v.get(h).and_then(|row| row.get(k)).copied().unwrap_or(C64::ZERO);
        let mut rhs: Vec<_> = coarse.slow.iter().map(|a| {
            if folded && !av.lattice.representative(a.h) {
                value(av.lattice.opposite[a.h], a.k % n * n + a.k / n).conj()
            } else {
                value(a.h, a.k)
            }
        }).collect();
        coarse.lu.solve(&mut rhs);
        for (a, u) in coarse.slow.iter().zip(rhs) {
            if folded && !av.lattice.representative(a.h) {
                continue;
            }
            // A zero from the coupled solve supersedes the diagonal estimate, too.
            if u == C64::ZERO && z.get(a.h).is_none_or(Vec::is_empty) {
                continue;
            }
            if a.h >= z.len() {
                z.resize_with(a.h + 1, Vec::new);
            }
            if z[a.h].is_empty() {
                z[a.h].resize(n * n, C64::ZERO);
            }
            z[a.h][a.k] = u;
        }
        z
    }

    /// The trace of every block is known in a shifted system. Add the same multiple of its
    /// trace equation to the landed diagonal on both sides. This lifts the trace pole without
    /// projecting out any dark state. The scale cancels for an exact solution.
    fn lift(&self, av: &Average, out: &mut Field, b: &[impl AsRef<[C64]>], shift: Option<f64>) {
        let n = av.n;
        for (h, (o, v)) in out.iter_mut().zip(b).enumerate() {
            let v = v.as_ref();
            if o.is_empty() || v.is_empty() || av.landed.is_empty() {
                continue;
            }
            let mut t = (0..n).fold(C64::ZERO, |a, i| a + v[i * n + i]);
            if let Some(sigma) = shift {
                t = t / C64::new(sigma, -av.lattice.omega[h]);
            }
            let part = t.scale(self.scale / av.landed.len() as f64);
            for &i in &av.landed {
                o[i * n + i] += part;
            }
        }
    }

    /// Estimate the radius from the preconditioned forcing at each positive
    /// shift. A later forcing may reach further than the initial density.
    /// Within that radius a harmonic pair participates only if the Krylov
    /// images need it. Verify the result against the unprojected equation;
    /// on a failed cut, retry the full radius with complex coefficients.
    /// The preconditioned defect is an estimate, not an output error bound.
    pub(super) fn solve(&self, av: &mut Average, sigma: f64, b: &Field, tolerance: f64, support: &mut usize, leading: bool) -> Result<(Field, f64), String> {
        let mut init = b.clone();
        self.lift(av, &mut init, b, Some(sigma));
        let mut radius = (*support).max(self.reach);
        let mut estimate_support = sigma > 0.0;
        let mut folded = sigma > 0.0 && paired::symmetric(&av.lattice, av.n, b);
        let trim = |lattice: &Lattice, z: &mut Field, radius, half| {
            for (i, u) in z.iter_mut().enumerate() {
                if !u.is_empty() && degree(&lattice.coordinates[i]) > radius {
                    *u = Vec::new();
                }
            }
            super::trim(z, KERNEL_TOLERANCE * tolerance, half);
        };
        // A negative shift is used only for a trial relaxation mode. Do not spend
        // more GMRES iterations on it than on building the response itself. Its
        // quality is judged separately by applying the full generator.
        let dimension = if sigma < 0.0 { av.inner.max(1) } else { usize::MAX };
        let stop = motion_core::Stop { tolerance, dimension, stall: av.lattice.moves.len() };
        loop {
            motion_core::alive::worked();
            let c = self.factor(&mut av.lattice, &av.landed, sigma, radius)?;
            let mut rhs = self.pre(av, sigma, &c, &init, false);
            let edge_share = |a: &Average, x: &Field| {
                let mut sum = 0.0;
                let mut edge = 0.0;
                for (i, u) in x.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
                    let norm: f64 = u.iter().map(|z| z.norm_sqr()).sum();
                    sum += norm;
                    if degree(&a.lattice.coordinates[i]) + self.reach > radius {
                        edge += norm;
                    }
                }
                if sum > 0.0 { (edge / sum).sqrt() } else { 0.0 }
            };
            if estimate_support {
                let norm = rhs.norm();
                let mut shells = vec![0.0; radius + self.reach + 1];
                for (h, row) in rhs.iter().enumerate().filter(|(_, b)| !b.is_empty()) {
                    let d = degree(&av.lattice.coordinates[h]);
                    if d >= shells.len() { shells.resize(d + 1, 0.0); }
                    shells[d] += row.iter().map(|z| z.norm_sqr()).sum::<f64>();
                }
                let mut loss = 0.0;
                let mut keep = 0;
                for (i, v) in shells.iter().enumerate().rev() {
                    loss += v;
                    if loss > (KERNEL_TOLERANCE * norm).powi(2) {
                        keep = i;
                        break;
                    }
                }
                if keep + self.reach > radius {
                    radius = radius.checked_mul(2).ok_or("谐波编号超出范围")?;
                    continue;
                }
                estimate_support = false;
                if (keep + self.reach).max(*support) < radius {
                    radius = (keep + self.reach).max(*support);
                    continue;
                }
            }
            // A trace pole or the band solve can amplify small asymmetries.
            folded = folded && paired::symmetric(&av.lattice, av.n, &rhs);
            trim(&av.lattice, &mut rhs, radius, false);
            if folded {
                paired::pack(&av.lattice, av.n, &mut rhs);
            }
            let mut active = paired::Support::new(&rhs);
            let layout = if folded { Layout::Packed } else { Layout::Full };
            let mut step = |input: &Field| -> Result<_, String> {
                let v = paired::sources(&av.lattice, av.n, input, layout);
                av.inner += 1;
                motion_core::alive::worked();
                let mut w = av.action(&v, Action::Search, folded);
                w.par_iter_mut().enumerate().for_each(|(h, row)| {
                    if row.is_empty() {
                        return;
                    }
                    if let Some(src) = v.get(h).filter(|src| !src.is_empty()) {
                        for (y, z) in row.iter_mut().zip(src.iter()) {
                            *y = z.scale(sigma) - *y;
                        }
                    } else {
                        row.scale(-1.0);
                    }
                });
                self.lift(av, &mut w, &v, None);
                super::trim(&mut w, KERNEL_TOLERANCE * tolerance, folded);
                let mut z = self.pre(av, sigma, &c, &w, folded);
                trim(&av.lattice, &mut z, radius, folded);
                if folded {
                    paired::pack(&av.lattice, av.n, &mut z);
                    active.project(&mut z, tolerance);
                }
                Ok((z, motion_core::Work(0.0)))
            };
            let g = if folded {
                let mut real = |x: &RealBlocks| {
                    let (field, work) = step(&x.0)?;
                    Ok((RealBlocks(field), work))
                };
                let (g, _) = motion_core::gmres_left(&mut real, &RealBlocks(rhs), stop)?;
                let x = paired::sources(&av.lattice, av.n, &g.x.0, Layout::Packed).into_iter().map(|row| row.into_owned()).collect();
                motion_core::Gmres { x, calls: g.calls, residual: g.residual }
            } else {
                motion_core::gmres_left(&mut step, &rhs, stop)?.0
            };
            let edge = edge_share(av, &g.x);
            let mut estimate = g.residual;
            if sigma > 0.0 {
                let mut residual = av.apply(&g.x);
                residual.scale(-1.0);
                residual.axpy(C64::real(sigma), &g.x);
                self.lift(av, &mut residual, &g.x, None);
                residual.axpy(-C64::ONE, &init);
                let defect = self.pre(av, sigma, &c, &residual, false);
                let norm = g.x.norm();
                let error = defect.norm();
                if !norm.is_finite() || !error.is_finite() || !estimate.is_finite() || norm == 0.0 && error != 0.0 {
                    if folded {
                        folded = false;
                        continue;
                    }
                    return Err("谐波方程无法得到有效的相对残差".into());
                }
                if norm > 0.0 {
                    estimate = estimate.max(error / norm);
                }
                // The radius test alone cannot see a missing interior pair.
                // Inspect both signs after the full optical return and band solve.
                if folded {
                    let missing = omitted_norm(&defect, &av.lattice, &active, radius);
                    if missing > tolerance * norm || (estimate > KERNEL_TOLERANCE && edge <= KERNEL_TOLERANCE) {
                        folded = false;
                        continue;
                    }
                }
                if edge > KERNEL_TOLERANCE && (leading || estimate > KERNEL_TOLERANCE) {
                    radius = radius.checked_mul(2).ok_or("谐波编号超出范围")?;
                    continue;
                }
            }
            *support = radius;
            return Ok((g.x, estimate));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_interior_pairs_are_distinct_from_radius_leakage() {
        let mut l = Lattice::new(&[0]);
        let d = l.a_move(vec![1], 1.0);
        let first = l.reach(0, d);
        let second = l.reach(first, d);
        let outside = l.reach(second, d);
        let active = paired::Support::new(&vec![vec![C64::ONE], vec![C64::ONE]]);
        let mut defect = vec![Vec::new(); l.opposite.len()];
        defect[l.opposite[first]] = vec![C64::real(50.0)];
        defect[second] = vec![C64::real(3.0)];
        defect[l.opposite[second]] = vec![C64::I.scale(4.0)];
        defect[outside] = vec![C64::real(100.0)];
        assert_eq!(omitted_norm(&defect, &l, &active, 2), 5.0);
    }
}
