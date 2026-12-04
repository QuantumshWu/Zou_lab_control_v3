//! GMRES (Saad & Schultz 1986; Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., §6.5): x in the Krylov
//! space of the operator on b with the least residual ‖b − A·x‖₂, no restart. The model error's steady states solve
//! with it (FINAL_8state_pipeline §2.7; `motion-solve` model_error.rs).
//!
//! - **Arnoldi** by modified Gram–Schmidt: v₁ = b/‖b‖, each A·v_j orthogonalized against v₁..v_j in turn, the
//!   Hessenberg column h_{1..j+1, j} kept.
//! - **The least squares** min ‖βe₁ − H̄_j y‖ by complex Givens rotations applied to each new column as it comes: the
//!   rotation of (x, y) is c = |x|/r, s = (x/|x|)·ȳ/r, r = √(|x|² + |y|²), so that [c, s; −s̄, c]·(x, y) = ((x/|x|)·r, 0)
//!   (x = 0: c = 0, s = 1). The rotated right-hand side's last element is the residual's norm, without forming x.
//! - **The stop**: the relative residual within `tol`; a breakdown h_{j+1, j} = 0 (the Krylov space invariant under A,
//!   x exact there); or the dimension reached. Then y by back substitution on the triangle, x = Σ y_l·v_l.

use crate::work::{Work, COMPLEX, DIVISION, MOVED};
use crate::C64;

/// What GMRES returns (module documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct Gmres {
    pub x: Vec<C64>,
    /// The operator's applications.
    pub calls: usize,
    /// The relative residual ‖b − A·x‖/‖b‖ as the rotations carry it (zero where b = 0).
    pub residual: f64,
}

/// The x with A·x = b (module documentation), A given by its action `op` (its own work returned with each
/// application). Precondition: `op` maps vectors of b's length to vectors of that length. Guarantee: x of least
/// residual over the Krylov space reached; `residual` within `tol` unless the dimension was reached first (the
/// caller judges it). Work: the operator's, the orthogonalization's (per column j about 2(j + 1)·len `COMPLEX`), the
/// rotations' and the back substitution's.
pub fn gmres(op: &mut dyn FnMut(&[C64]) -> (Vec<C64>, Work), b: &[C64], tol: f64) -> (Gmres, Work) {
    let len = b.len();
    let norm = |x: &[C64]| x.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let mut work = Work(len as f64 * (COMPLEX + 1.0) + DIVISION);
    let beta = norm(b);
    if beta == 0.0 {
        return (Gmres { x: vec![C64::ZERO; len], calls: 0, residual: 0.0 }, work);
    }
    let mut basis: Vec<Vec<C64>> = vec![b.iter().map(|z| z.scale(1.0 / beta)).collect()];
    let mut columns: Vec<Vec<C64>> = Vec::new();
    let (mut cs, mut sn): (Vec<f64>, Vec<C64>) = (Vec::new(), Vec::new());
    let mut g = vec![C64::real(beta)];
    for j in 0..len {
        let (mut w, w_op) = op(&basis[j]);
        work += w_op;
        let mut column = vec![C64::ZERO; j + 2];
        for i in 0..=j {
            let h = basis[i].iter().zip(&w).fold(C64::ZERO, |acc, (a, b)| acc.mul_add(a.conj(), *b));
            column[i] = h;
            for (wk, vk) in w.iter_mut().zip(&basis[i]) {
                *wk = *wk - h * *vk;
            }
        }
        let below = norm(&w);
        column[j + 1] = C64::real(below);
        work += Work(2.0 * (j + 1) as f64 * len as f64 * COMPLEX + len as f64 * (COMPLEX + 1.0) + DIVISION);
        for i in 0..j {
            let (x, y) = (column[i], column[i + 1]);
            column[i] = x.scale(cs[i]) + sn[i] * y;
            column[i + 1] = y.scale(cs[i]) - sn[i].conj() * x;
        }
        let (x, y) = (column[j], column[j + 1]);
        let r = (x.norm_sqr() + y.norm_sqr()).sqrt();
        let (c, s) = if x.abs() == 0.0 { (0.0, C64::ONE) } else { (x.abs() / r, x.scale(1.0 / x.abs()) * y.conj().scale(1.0 / r)) };
        cs.push(c);
        sn.push(s);
        column[j] = x.scale(c) + s * y;
        column[j + 1] = C64::ZERO;
        let gj = g[j];
        g[j] = gj.scale(c);
        g.push(-(s.conj() * gj));
        work += Work(j as f64 * 6.0 * COMPLEX + 6.0 * COMPLEX + 3.0 * DIVISION);
        columns.push(column);
        let residual = g[j + 1].abs() / beta;
        if residual <= tol || below == 0.0 || j + 1 == len {
            let k = j + 1;
            let mut y = vec![C64::ZERO; k];
            for i in (0..k).rev() {
                let mut acc = g[i];
                for l in i + 1..k {
                    acc = acc - columns[l][i] * y[l];
                }
                y[i] = acc / columns[i][i];
            }
            let mut x = vec![C64::ZERO; len];
            for (l, yl) in y.iter().enumerate() {
                for (xk, vk) in x.iter_mut().zip(&basis[l]) {
                    *xk = xk.mul_add(*yl, *vk);
                }
            }
            work += Work((k * k) as f64 * COMPLEX + k as f64 * (DIVISION + 2.0 * COMPLEX) + (k * len) as f64 * COMPLEX + len as f64 * MOVED);
            return (Gmres { x, calls: k, residual }, work);
        }
        basis.push(w.iter().map(|z| z.scale(1.0 / below)).collect());
    }
    unreachable!("the loop returns at the dimension at the latest")
}

#[cfg(test)]
mod tests;
