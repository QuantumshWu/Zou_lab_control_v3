//! GMRES (Saad & Schultz 1986; Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., §6.5 and, with the
//! preconditioner on the right, §9.3.2): x = P·u, u in the Krylov space of A·P on b, with the least residual
//! ‖b − A·x‖₂, no restart. The one implementation: the model error's steady states (FINAL_8state_pipeline §2.7;
//! `motion-solve` model_error.rs) and the held atom's resolvents (`motion-step` average.rs) solve with it.
//!
//! - **The vectors** are anything with a norm, an inner product, y += α·x and a real scaling ([`Vector`]): a flat
//!   vector, or a vector in blocks where an absent or empty block is zero (it may grow as the operator reaches
//!   further).
//! - **Arnoldi**: v₁ = b/‖b‖, each A·P·v_j orthogonalized against v₁..v_j, the Hessenberg column h_{1..j+1, j}
//!   kept. In [`gmres`] the caller gives both z_j = P·v_j and A·z_j. In [`gmres_left`] A and b already include
//!   the left preconditioner. The caller gives A·v_j alone and the basis itself supplies z_j = v_j.
//! - **The least squares** min ‖βe₁ − H̄_j y‖ by complex Givens rotations applied to each new column as it comes: the
//!   rotation of (x, y) is c = |x|/r, s = (x/|x|)·ȳ/r, r = √(|x|² + |y|²), so that [c, s; −s̄, c]·(x, y) = ((x/|x|)·r, 0)
//!   (x = 0: c = 0, s = 1; x = y = 0: the identity). The rotated right-hand side's last element is the residual's
//!   norm, without forming x.
//! - **The stop**: the residual within `tolerance` of ‖b‖; a breakdown h_{j+1, j} = 0 (the Krylov space invariant, x
//!   exact there); `dimension` vectors reached; or stalled — the residual no lower than it was `stall` iterations ago,
//!   `stall` being the number of applications after which every part of the operator has acted on the vector (for an
//!   operator without that structure it is the dimension, and the rule is then the dimension's stop). Then y by back
//!   substitution on the triangle (a zero pivot's component left zero), x = Σ y_l·z_l.

use crate::work::{Work, COMPLEX, DIVISION, MOVED};
use crate::C64;

/// What GMRES needs of a vector (module documentation).
pub trait Vector: Clone {
    /// ‖x‖₂.
    fn norm(&self) -> f64;
    /// ⟨self, other⟩ = Σ s̄·o.
    fn dot(&self, other: &Self) -> C64;
    /// self += α·x.
    fn axpy(&mut self, alpha: C64, x: &Self);
    /// self ← α·self.
    fn scale(&mut self, alpha: f64);
    /// The zero vector of this one's kind.
    fn zero(&self) -> Self;
    /// The complex numbers held (the work's count).
    fn size(&self) -> usize;
    /// self made orthogonal to the orthonormal `basis`; returns its components along each, ⟨q_i, self⟩ before
    /// (modified Gram–Schmidt, one sweep).
    fn orthogonalize(&mut self, basis: &[Self]) -> Vec<C64> {
        let mut h = Vec::with_capacity(basis.len());
        for q in basis {
            let c = q.dot(self);
            self.axpy(-c, q);
            h.push(c);
        }
        h
    }
}

impl Vector for Vec<C64> {
    fn norm(&self) -> f64 {
        self.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }
    fn dot(&self, other: &Self) -> C64 {
        self.iter().zip(other).fold(C64::ZERO, |acc, (a, b)| acc.mul_add(a.conj(), *b))
    }
    fn axpy(&mut self, alpha: C64, x: &Self) {
        for (p, q) in self.iter_mut().zip(x) {
            *p = p.mul_add(alpha, *q);
        }
    }
    fn scale(&mut self, alpha: f64) {
        for z in self.iter_mut() {
            *z = z.scale(alpha);
        }
    }
    fn zero(&self) -> Self {
        vec![C64::ZERO; self.len()]
    }
    fn size(&self) -> usize {
        self.len()
    }
}

/// A vector in blocks; an absent or empty block is zero, and y += α·x gives y the blocks x holds.
impl Vector for Vec<Vec<C64>> {
    fn norm(&self) -> f64 {
        self.iter().flatten().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }
    fn dot(&self, other: &Self) -> C64 {
        let mut s = C64::ZERO;
        for (x, y) in self.iter().zip(other) {
            if x.is_empty() || y.is_empty() {
                continue;
            }
            for (p, q) in x.iter().zip(y) {
                s = s.mul_add(p.conj(), *q);
            }
        }
        s
    }
    fn axpy(&mut self, alpha: C64, x: &Self) {
        if self.len() < x.len() {
            self.resize(x.len(), Vec::new());
        }
        for (b, xb) in self.iter_mut().zip(x) {
            if xb.is_empty() {
                continue;
            }
            if b.is_empty() {
                b.resize(xb.len(), C64::ZERO);
            }
            for (p, q) in b.iter_mut().zip(xb) {
                *p = p.mul_add(alpha, *q);
            }
        }
    }
    fn scale(&mut self, alpha: f64) {
        for z in self.iter_mut().flatten() {
            *z = z.scale(alpha);
        }
    }
    fn zero(&self) -> Self {
        Vec::new()
    }
    fn size(&self) -> usize {
        self.iter().map(Vec::len).sum()
    }
    fn orthogonalize(&mut self, basis: &[Self]) -> Vec<C64> {
        orthogonalize_blocks::<false>(self, basis)
    }
}

/// Complex entries treated as pairs of real coordinates. Use for real-linear
/// operators, such as a harmonic field folded by conjugate symmetry. Dot products
/// and hence all Arnoldi and solution coefficients are real. The caller applies
/// any multiplicity weights when packing the coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct RealBlocks(pub Vec<Vec<C64>>);

impl AsRef<[Vec<C64>]> for RealBlocks {
    fn as_ref(&self) -> &[Vec<C64>] {
        &self.0
    }
}

impl Vector for RealBlocks {
    fn norm(&self) -> f64 {
        self.0.norm()
    }
    fn dot(&self, other: &Self) -> C64 {
        C64::real(self.0.dot(&other.0).re)
    }
    fn axpy(&mut self, alpha: C64, x: &Self) {
        debug_assert_eq!(alpha.im, 0.0);
        self.0.axpy(alpha, &x.0)
    }
    fn scale(&mut self, alpha: f64) {
        self.0.scale(alpha)
    }
    fn zero(&self) -> Self {
        Self(Vec::new())
    }
    fn size(&self) -> usize {
        self.0.size()
    }
    fn orthogonalize(&mut self, basis: &[Self]) -> Vec<C64> {
        orthogonalize_blocks::<true>(&mut self.0, basis)
    }
}

/// Classical Gram–Schmidt twice (as orthogonal as modified Gram–Schmidt to the rounding, Giraud et al. 2005),
/// each sweep over the blocks in parallel: the components of every basis vector at once, then the update, each
/// block of every basis vector read once a sweep. Each block's share of the components is made on its own and
/// the shares are summed in block order, so the result is the same bit for bit whatever the threads do.
fn orthogonalize_blocks<const REAL: bool>(v: &mut Vec<Vec<C64>>, basis: &[impl AsRef<[Vec<C64>]> + Sync]) -> Vec<C64> {
    use rayon::prelude::*;
    let m = basis.len();
    let mut h = vec![C64::ZERO; m];
    let len = basis.iter().map(|q| q.as_ref().len()).max().unwrap_or(0).max(v.len());
    v.resize(len, Vec::new());
    for _ in 0..2 {
        let me = &*v;
        let shares: Vec<Vec<C64>> = (0..len)
            .into_par_iter()
            .map(|b| {
                if me[b].is_empty() {
                    return Vec::new();
                }
                basis
                    .iter()
                    .map(|q| {
                        let Some(qb) = q.as_ref().get(b).filter(|x| !x.is_empty()) else { return C64::ZERO };
                        if REAL {
                            C64::real(qb.iter().zip(&me[b]).map(|(p, x)| p.re * x.re + p.im * x.im).sum())
                        } else {
                            qb.iter().zip(&me[b]).fold(C64::ZERO, |s, (p, x)| s.mul_add(p.conj(), *x))
                        }
                    })
                    .collect()
            })
            .collect();
        let mut c = vec![C64::ZERO; m];
        for share in shares.iter().filter(|s| !s.is_empty()) {
            c.iter_mut().zip(share).for_each(|(x, y)| *x = *x + *y);
        }
        v.par_iter_mut().enumerate().for_each(|(b, w)| {
            for (ci, q) in c.iter().zip(basis) {
                let Some(qb) = q.as_ref().get(b).filter(|x| !x.is_empty()) else { continue };
                if *ci == C64::ZERO {
                    continue;
                }
                if w.is_empty() {
                    w.resize(qb.len(), C64::ZERO);
                }
                let a = -*ci;
                for (p, x) in w.iter_mut().zip(qb) {
                    *p = if REAL { *p + x.scale(a.re) } else { p.mul_add(a, *x) };
                }
            }
        });
        h.iter_mut().zip(&c).for_each(|(x, y)| *x = *x + *y);
    }
    while v.last().is_some_and(|b| b.is_empty()) {
        v.pop();
    }
    h
}

/// Where GMRES stops (module documentation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    /// The residual's bound, relative to ‖b‖.
    pub tolerance: f64,
    /// The most vectors: the space's dimension.
    pub dimension: usize,
    /// The applications after which every part of the operator has acted.
    pub stall: usize,
}

/// What GMRES returns (module documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct Gmres<V> {
    pub x: V,
    /// The operator's applications.
    pub calls: usize,
    /// The relative residual ‖b − A·x‖/‖b‖ as the rotations carry it (zero where b = 0).
    pub residual: f64,
}

/// The x with A·x = b (module documentation). `step(v)` gives (z, A·z, its work) with z = P·v, P the right
/// preconditioner (none: z = v); an Err of it ends the solve with that Err. Guarantee: x of least residual over the
/// space reached; `residual` within `stop.tolerance` unless the iteration stalled or reached the dimension first (the
/// caller judges it). Work: the steps', the orthogonalization's (per column j about 2(j + 1)·size `COMPLEX`), the
/// rotations' and the back substitution's.
pub fn gmres<V: Vector>(step: &mut dyn FnMut(&V) -> Result<(V, V, Work), String>, b: &V, stop: Stop) -> Result<(Gmres<V>, Work), String> {
    solve(Operator::Right { step, solved: Vec::new() }, b, stop)
}

/// GMRES on the system after left preconditioning: for M·x = f and a fixed left preconditioner L, supply
/// `step(v)` = (L·M·v, its work) and `b` = L·f. The residual used for stopping and returned is relative to this
/// system, ‖L·(f − M·x)‖/‖L·f‖. The solution uses the Arnoldi vectors directly, keeping only one set of vectors.
pub fn gmres_left<V: Vector>(step: &mut dyn FnMut(&V) -> Result<(V, Work), String>, b: &V, stop: Stop) -> Result<(Gmres<V>, Work), String> {
    solve(Operator::Left(step), b, stop)
}

enum Operator<'a, V> {
    Right { step: &'a mut dyn FnMut(&V) -> Result<(V, V, Work), String>, solved: Vec<V> },
    Left(&'a mut dyn FnMut(&V) -> Result<(V, Work), String>),
}

fn solve<V: Vector>(mut op: Operator<'_, V>, b: &V, stop: Stop) -> Result<(Gmres<V>, Work), String> {
    let len = b.size();
    let mut work = Work(len as f64 * (COMPLEX + 1.0) + DIVISION);
    let beta = b.norm();
    if !(beta > 0.0) {
        return Ok((Gmres { x: b.zero(), calls: 0, residual: 0.0 }, work));
    }
    let mut first = b.clone();
    first.scale(1.0 / beta);
    let mut basis: Vec<V> = vec![first];
    let mut columns: Vec<Vec<C64>> = Vec::new();
    let (mut cs, mut sn): (Vec<f64>, Vec<C64>) = (Vec::new(), Vec::new());
    let mut g = vec![C64::real(beta)];
    let mut history: Vec<f64> = Vec::new();
    loop {
        let j = columns.len();
        let (mut w, w_op) = match &mut op {
            Operator::Right { step, solved } => {
                let (z, w, work) = step(&basis[j])?;
                solved.push(z);
                (w, work)
            }
            Operator::Left(step) => step(&basis[j])?,
        };
        work += w_op;
        let mut column = w.orthogonalize(&basis[..=j]);
        column.push(C64::ZERO);
        let below = w.norm();
        column[j + 1] = C64::real(below);
        work += Work(2.0 * (j + 1) as f64 * len as f64 * COMPLEX + len as f64 * (COMPLEX + 1.0) + DIVISION);
        for i in 0..j {
            let (x, y) = (column[i], column[i + 1]);
            column[i] = x.scale(cs[i]) + sn[i] * y;
            column[i + 1] = y.scale(cs[i]) - sn[i].conj() * x;
        }
        let (x, y) = (column[j], column[j + 1]);
        let r = (x.norm_sqr() + y.norm_sqr()).sqrt();
        let (c, s) = if !(r > 0.0) {
            (1.0, C64::ZERO)
        } else if x.abs() == 0.0 {
            (0.0, C64::ONE)
        } else {
            (x.abs() / r, x.scale(1.0 / x.abs()) * y.conj().scale(1.0 / r))
        };
        cs.push(c);
        sn.push(s);
        column[j] = x.scale(c) + s * y;
        column[j + 1] = C64::ZERO;
        let gj = g[j];
        g[j] = gj.scale(c);
        g.push(-(s.conj() * gj));
        work += Work(j as f64 * 6.0 * COMPLEX + 6.0 * COMPLEX + 3.0 * DIVISION);
        columns.push(column);
        let residual = g[j + 1].abs();
        history.push(residual);
        let stalled = j >= stop.stall && !(residual < history[j - stop.stall]);
        if residual <= stop.tolerance * beta || !(below > 0.0) || j + 1 >= stop.dimension || stalled {
            let k = j + 1;
            let mut y = vec![C64::ZERO; k];
            for i in (0..k).rev() {
                let mut acc = g[i];
                for l in i + 1..k {
                    acc = acc - columns[l][i] * y[l];
                }
                y[i] = if columns[i][i] == C64::ZERO { C64::ZERO } else { acc / columns[i][i] };
            }
            let mut x = b.zero();
            let directions = match &op {
                Operator::Right { solved, .. } => solved,
                Operator::Left(_) => &basis,
            };
            for (yl, z) in y.iter().zip(directions) {
                x.axpy(*yl, z);
            }
            work += Work((k * k) as f64 * COMPLEX + k as f64 * (DIVISION + 2.0 * COMPLEX) + (k * len) as f64 * COMPLEX + len as f64 * MOVED);
            return Ok((Gmres { x, calls: k, residual: residual / beta }, work));
        }
        w.scale(1.0 / below);
        basis.push(w);
    }
}

#[cfg(test)]
mod tests;
