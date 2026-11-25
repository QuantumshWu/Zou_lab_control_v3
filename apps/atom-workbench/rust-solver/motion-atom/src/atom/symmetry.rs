//! The symmetry basis (spec `11_atom_scene.md` §2.1; the parent module's # The symmetry basis).

use super::{commute_diagonal, from_fn, lines, real_inner, Symmetry};
use crate::request::{Level, GROUND, STATES};
use motion_core::units::rounding;
use motion_core::{eigh, Mat, Work, C64};

/// A matrix's decomposition, as the construction's refusal where it does not converge (a defect of the model).
fn decompose(m: &Mat) -> Result<(motion_core::Eigh, Work), String> {
    eigh(m).map_err(|_| "The symmetry basis' decomposition did not converge (a defect of the model)".to_string())
}

/// The product A·B (`Mat::mul`).
fn product(a: &Mat, b: &Mat, work: &mut Work) -> Mat {
    let (c, w) = Mat::mul(a, b);
    *work += w;
    c
}

/// A Hermitian positive semidefinite matrix's pseudo-inverse on its eigenvalues above `floor` times its largest, and
/// the count of those.
fn pseudo_inverse(m: &Mat, floor: f64, work: &mut Work) -> Result<(Mat, usize), String> {
    let (eigen, w) = decompose(m)?;
    *work += w;
    let top = eigen.values.iter().fold(0.0, |a: f64, &b| a.max(b.abs()));
    let n = m.rows;
    let mut out = Mat::zeros(n, n);
    let mut kept = 0;
    for k in 0..n {
        if eigen.values[k] > floor * top {
            kept += 1;
            let inverse = 1.0 / eigen.values[k];
            for i in 0..n {
                for j in 0..n {
                    out[(i, j)] += eigen.vectors[(i, k)] * eigen.vectors[(j, k)].conj() * inverse;
                }
            }
        }
    }
    *work += Work((kept * n * n) as f64 * motion_core::COMPLEX);
    Ok((out, kept))
}

/// The basis of the Hermitian n × n matrices (n² of them, orthonormal in the Frobenius product).
fn hermitian_basis(n: usize) -> Vec<Mat> {
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in i..n {
            if i == j {
                out.push(from_fn(n, n, |a, b| if a == i && b == i { C64::ONE } else { C64::ZERO }));
            } else {
                out.push(from_fn(n, n, |a, b| if (a, b) == (i, j) || (a, b) == (j, i) { C64::real(r) } else { C64::ZERO }));
                out.push(from_fn(n, n, |a, b| if (a, b) == (i, j) { C64::new(0.0, r) } else if (a, b) == (j, i) { C64::new(0.0, -r) } else { C64::ZERO }));
            }
        }
    }
    out
}

/// One line's data: its states, A_L = [D_{−1} | D_0 | D_{+1}] on its rows and the ground columns (dim_L × 24),
/// A_L⁺ and 1 − A_L⁺A_L.
struct Line {
    states: Vec<usize>,
    a: Mat,
    plus: Mat,
    perp: Mat,
}

/// The symmetry basis of a complete dipole (the parent module's # The symmetry basis): F_n is the Hermitian X with
/// [X, D_q] = q D_q for the three q. X never joins two lines (F_n + 1 ⊗ N does not join J = 1/2 to J = 3/2): per line L,
/// X_L A_L = B_L(X_g) = [D_{−1}(X_g − 1) | D_0 X_g | D_{+1}(X_g + 1)], so X_L = B_L A_L⁺ and X_g solves
/// B_L(X_g)(1 − A_L⁺A_L) = 0 on both lines -- 64 real unknowns by least squares (the normal equations' decomposition,
/// the null space where an eigenvalue is within the rounding of the largest: 1_el ⊗ N, 16 dimensions). Of the null
/// space the part of least ‖[X, H0]‖ is taken, the constant by tr X = 0; the basis is X's and H0's common eigenbasis
/// (H0 diagonalized within each m of each block). Refused where a line is not of full row rank (an excited state the
/// dipole does not reach). Work: the lines' products and decompositions, the 64-dimensional normal equations, the
/// blocks' decompositions, counted as they run.
pub(crate) fn symmetric(states: &[Level], energies: &[f64], d: &[Mat; 3]) -> Result<(Symmetry, Work), String> {
    let mut work = Work(0.0);
    let ground: Vec<usize> = (0..GROUND).collect();
    let ng = GROUND;
    let mut made = Vec::new();
    for (_, line) in lines(states) {
        let a = from_fn(line.len(), 3 * ng, |i, j| d[j / ng][(line[i], ground[j % ng])]);
        let aa = product(&a, &a.adjoint(), &mut work);
        let (inverse, rank) = pseudo_inverse(&aa, rounding(3 * ng), &mut work)?;
        if rank < line.len() {
            return Err("The dipole does not reach every excited state: no symmetry basis (a defect of the model)".into());
        }
        let plus = product(&a.adjoint(), &inverse, &mut work);
        let projector = product(&plus, &a, &mut work);
        let perp = from_fn(3 * ng, 3 * ng, |i, j| if i == j { C64::ONE } else { C64::ZERO } - projector[(i, j)]);
        made.push(Line { states: line, a, plus, perp });
    }
    // B_L's part linear in X_g, A_L (1 ⊗ X_g), and its constant [−D_{−1}, 0, D_{+1}].
    let linear = |line: &Line, x: &Mat| -> Mat { from_fn(line.states.len(), 3 * ng, |i, j| (0..ng).fold(C64::ZERO, |s, k| s + line.a[(i, (j / ng) * ng + k)] * x[(k, j % ng)])) };
    let constant = |line: &Line| -> Mat { from_fn(line.states.len(), 3 * ng, |i, j| line.a[(i, j)] * ((j / ng) as f64 - 1.0)) };
    let basis = hermitian_basis(ng);
    let mut images: Vec<Vec<Mat>> = Vec::with_capacity(basis.len());
    for e in &basis {
        images.push(made.iter().map(|l| product(&linear(l, e), &l.perp, &mut work)).collect());
    }
    let constants: Vec<Mat> = made.iter().map(|l| product(&constant(l), &l.perp, &mut work)).collect();
    let k = basis.len();
    let normal = from_fn(k, k, |i, j| C64::real(images[i].iter().zip(&images[j]).map(|(a, b)| real_inner(a, b)).sum()));
    let rhs: Vec<f64> = (0..k).map(|i| -images[i].iter().zip(&constants).map(|(a, b)| real_inner(a, b)).sum::<f64>()).collect();
    let (eigen, w) = decompose(&normal)?;
    work += w;
    let top = eigen.values.iter().fold(0.0, |a: f64, &b| a.max(b.abs()));
    let floor = rounding(k * 3 * ng) * top;
    let combined = |v: &[f64]| -> Mat {
        let mut m = Mat::zeros(ng, ng);
        for (i, e) in basis.iter().enumerate() {
            m.add_scaled(C64::real(v[i]), e);
        }
        m
    };
    let mut xg = Mat::zeros(ng, ng);
    let mut null: Vec<Mat> = Vec::new();
    for c in 0..k {
        let v: Vec<f64> = (0..k).map(|i| eigen.vectors[(i, c)].re).collect();
        if eigen.values[c] > floor {
            let coefficient = v.iter().zip(&rhs).map(|(a, b)| a * b).sum::<f64>() / eigen.values[c];
            xg.add_scaled(C64::real(coefficient), &combined(&v));
        } else {
            null.push(combined(&v));
        }
    }
    // The whole X of a ground part: X_L = B_L(X_g) A_L⁺ (with the constant where `inhomogeneous`).
    let mut whole = |x_g: &Mat, inhomogeneous: bool| -> Mat {
        let mut x = Mat::zeros(STATES, STATES);
        for i in 0..ng {
            for j in 0..ng {
                x[(i, j)] = x_g[(i, j)];
            }
        }
        for line in &made {
            let mut b = linear(line, x_g);
            if inhomogeneous {
                b.add_scaled(C64::ONE, &constant(line));
            }
            let xl = product(&b, &line.plus, &mut work);
            for (i, &a) in line.states.iter().enumerate() {
                for (j, &c) in line.states.iter().enumerate() {
                    x[(a, c)] = xl[(i, j)];
                }
            }
        }
        x
    };
    let mut x = whole(&xg, true);
    let nulls: Vec<Mat> = null.iter().map(|n| whole(n, false)).collect();
    // The nuclear part by H0: the least ‖[X, H0]‖ over the null space (H0 diagonal: [X, H0]_ij = X_ij (E_j − E_i)).
    let (v0, w) = commute_diagonal(&x, energies);
    work += w;
    let vs: Vec<Mat> = nulls.iter().map(|n| commute_diagonal(n, energies).0).collect();
    let m = nulls.len();
    let normal = from_fn(m, m, |i, j| C64::real(real_inner(&vs[i], &vs[j])));
    let (inverse, _) = pseudo_inverse(&normal, rounding(STATES * STATES), &mut work)?;
    let rhs: Vec<f64> = vs.iter().map(|v| -real_inner(v, &v0)).collect();
    for i in 0..m {
        let y: f64 = (0..m).map(|j| inverse[(i, j)].re * rhs[j]).sum();
        x.add_scaled(C64::real(y), &nulls[i]);
    }
    let x = from_fn(STATES, STATES, |i, j| (x[(i, j)] + x[(j, i)].conj()) * 0.5);
    let trace = (0..STATES).map(|i| x[(i, i)].re).sum::<f64>() / STATES as f64;
    let x = from_fn(STATES, STATES, |i, j| if i == j { x[(i, j)] - C64::real(trace) } else { x[(i, j)] });
    // The basis: block by block, X's eigenvalues the integers, H0 diagonalized within each m.
    let mut u = Mat::zeros(STATES, STATES);
    let mut ms = vec![0.0; STATES];
    let mut column = 0;
    let blocks: Vec<Vec<usize>> = std::iter::once(ground.clone()).chain(made.iter().map(|l| l.states.clone())).collect();
    for block in &blocks {
        let xb = from_fn(block.len(), block.len(), |i, j| x[(block[i], block[j])]);
        let (eigen, w) = decompose(&xb)?;
        work += w;
        let labels: Vec<i64> = eigen.values.iter().map(|v| v.round() as i64).collect();
        let mut distinct = labels.clone();
        distinct.dedup();
        for &mm in &distinct {
            let cols: Vec<usize> = (0..block.len()).filter(|&c| labels[c] == mm).collect();
            let v = from_fn(block.len(), cols.len(), |i, j| eigen.vectors[(i, cols[j])]);
            let hb = from_fn(block.len(), block.len(), |i, j| if i == j { C64::real(energies[block[i]]) } else { C64::ZERO });
            let projected = product(&product(&v.adjoint(), &hb, &mut work), &v, &mut work);
            let (inner, w) = decompose(&projected)?;
            work += w;
            let rotated = product(&v, &inner.vectors, &mut work);
            for j in 0..cols.len() {
                for (i, &s) in block.iter().enumerate() {
                    u[(s, column)] = rotated[(i, j)];
                }
                ms[column] = eigen.values[cols[j]];
                column += 1;
            }
        }
    }
    Ok((Symmetry { generator: x, basis: u, m: ms }, work))
}
