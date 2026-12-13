use super::*;
use crate::dense::tests::random;
use crate::units::UNIT_ROUNDOFF;
use crate::{Lu, Mat};

/// A well-conditioned nonsymmetric system: GMRES's x agrees with the LU's within the residual it reports, its residual
/// recomputed from x is the one it carries (to rounding), and a zero right-hand side is x = 0 with no application.
#[test]
fn gmres_solves_what_the_lu_solves() {
    let n = 24;
    let mut a = random(n, n, 7);
    for i in 0..n {
        a[(i, i)] = a[(i, i)] + C64::real(3.0 * n as f64);
    }
    let b: Vec<C64> = (0..n).map(|i| C64::new((i as f64).sin(), (2.0 * i as f64).cos())).collect();
    let mut op = |x: &Vec<C64>| {
        let (y, w) = a.apply(x);
        Ok((x.clone(), y, w))
    };
    let (g, _) = gmres(&mut op, &b, Stop { tolerance: 1e-12, dimension: n, stall: n }).unwrap();
    assert!(g.residual <= 1e-12 && g.calls < n, "residual {} after {} calls", g.residual, g.calls);
    let (lu, _) = Lu::factor(&a).unwrap();
    let (x, _) = lu.solve(&Mat { rows: n, cols: 1, data: b.clone() });
    let bn = b.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let xn = x.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let err = g.x.iter().zip(&x.data).map(|(p, q)| (*p - *q).norm_sqr()).sum::<f64>().sqrt();
    assert!(err <= 1e-10 * xn, "‖x − x_LU‖ {err:e} against ‖x‖ {xn:e}");
    let (ax, _) = a.apply(&g.x);
    let r = ax.iter().zip(&b).map(|(p, q)| (*p - *q).norm_sqr()).sum::<f64>().sqrt() / bn;
    assert!((r - g.residual).abs() <= 1e-12 + 64.0 * n as f64 * UNIT_ROUNDOFF, "recomputed {r:e} against carried {:e}", g.residual);
    let (z, _) = gmres(&mut op, &vec![C64::ZERO; n], Stop { tolerance: 1e-12, dimension: n, stall: n }).unwrap();
    assert_eq!((z.calls, z.residual), (0, 0.0));
    assert!(z.x.iter().all(|x| *x == C64::ZERO));
}

/// b an eigenvector of A: the Krylov space is invariant after one application, h₂₁ = 0 exactly, and the breakdown
/// ends the iteration there with x exact, whatever the tolerance.
#[test]
fn gmres_stops_at_a_breakdown_exactly() {
    let n = 6;
    let mut a = Mat::identity(n);
    a[(0, 0)] = C64::new(2.0, 1.0);
    a[(1, 0)] = C64::ZERO;
    a[(0, 1)] = C64::real(3.0);
    let mut b = vec![C64::ZERO; n];
    b[0] = C64::real(4.0);
    let mut op = |x: &Vec<C64>| {
        let (y, w) = a.apply(x);
        Ok((x.clone(), y, w))
    };
    let (g, _) = gmres(&mut op, &b, Stop { tolerance: 0.0, dimension: n, stall: n }).unwrap();
    assert_eq!(g.calls, 1);
    assert_eq!(g.x[0], C64::real(4.0) / C64::new(2.0, 1.0));
    assert!(g.x[1..].iter().all(|x| *x == C64::ZERO));
}

/// A lower bidiagonal operator with i on the subdiagonal reaches one more block at each step.
/// The left solve must give the same vectors, residual, calls and work as the identity right preconditioner.
#[test]
fn gmres_left_uses_the_basis_as_the_solution_directions() {
    let b = vec![vec![C64::ONE]];
    let stop = Stop { tolerance: 0.0, dimension: 3, stall: 3 };
    let apply = |v: &Vec<Vec<C64>>| {
        let mut w = v.clone();
        w.resize((v.len() + 1).min(3), vec![C64::ZERO]);
        for i in 1..w.len() {
            w[i][0] += C64::I * v[i - 1][0];
        }
        w
    };
    let left = crate::gmres_left(&mut |v: &Vec<Vec<C64>>| Ok((apply(v), Work(1.0))), &b, stop).unwrap();
    let right = gmres(&mut |v: &Vec<Vec<C64>>| Ok((v.clone(), apply(v), Work(1.0))), &b, stop).unwrap();
    assert_eq!(left, right);
    assert_eq!(left.0.calls, 3);
    assert_eq!(left.0.x.len(), 3);
    for (row, x) in left.0.x.iter().zip([C64::ONE, -C64::I, -C64::ONE]) {
        assert!((row[0] - x).abs() < 32.0 * UNIT_ROUNDOFF);
    }
}

#[test]
fn real_blocks_keep_the_imaginary_quadrature_orthogonal() {
    let q = RealBlocks(vec![vec![C64::ONE]]);
    let mut v = RealBlocks(vec![vec![C64::new(2.0, 3.0)]]);
    assert_eq!(q.0.dot(&v.0), C64::new(2.0, 3.0));
    assert_eq!(q.dot(&v), C64::real(2.0));
    assert_eq!(v.orthogonalize(&[q]), vec![C64::real(2.0)]);
    assert_eq!(v.0[0][0], C64::new(0.0, 3.0));
}

/// A(z) = 3z + conj(z) scales the two real coordinates by 4 and 2.
#[test]
fn real_blocks_solve_a_real_linear_equation_in_two_directions() {
    let b = RealBlocks(vec![Vec::new(), vec![C64::new(4.0, 6.0)]]);
    let mut step = |v: &RealBlocks| {
        let z = v.0[1][0];
        Ok((RealBlocks(vec![Vec::new(), vec![z.scale(3.0) + z.conj()]]), Work(0.0)))
    };
    let (g, _) = gmres_left(&mut step, &b, Stop { tolerance: 1e-12, dimension: 2, stall: 2 }).unwrap();
    assert_eq!(g.calls, 2);
    assert!(g.residual <= 1e-12);
    assert!((g.x.0[1][0] - C64::new(1.0, 3.0)).abs() < 64.0 * UNIT_ROUNDOFF);
}

/// A = ½I, P = 2I. The right solve must combine the returned P·v, even when A·P·v is just v.
#[test]
fn gmres_right_uses_the_returned_solution_directions() {
    let b = vec![C64::real(4.0), C64::ZERO];
    let mut step = |v: &Vec<C64>| {
        let mut z = v.clone();
        z.scale(2.0);
        Ok((z, v.clone(), Work(0.0)))
    };
    let (g, _) = gmres(&mut step, &b, Stop { tolerance: 0.0, dimension: 2, stall: 2 }).unwrap();
    assert_eq!(g.calls, 1);
    assert_eq!(g.x, vec![C64::real(8.0), C64::ZERO]);
}

/// The blocked vectors' orthogonalization (classical Gram–Schmidt twice, in parallel over the blocks) against the
/// one-sweep modified Gram–Schmidt on the same numbers laid out flat: the same components and the same remainder to
/// rounding, the remainder orthogonal to the basis, blocks the vector lacks made where a basis vector has them, and
/// trailing empty blocks let go.
#[test]
fn blocked_orthogonalization_matches_modified_gram_schmidt() {
    let (blocks, size, m) = (7, 5, 4);
    let entry = |seed: usize, i: usize| C64::new(((seed * 31 + i * 7) as f64).sin(), ((seed * 17 + i * 3) as f64).cos());
    // Basis vectors with some empty blocks; orthonormalized flat by modified Gram–Schmidt.
    let mut flat: Vec<Vec<C64>> = Vec::new();
    for k in 0..m {
        let mut v: Vec<C64> = (0..blocks * size).map(|i| if (i / size + k) % 3 == 0 { C64::ZERO } else { entry(k, i) }).collect();
        v.orthogonalize(&flat);
        let norm = v.norm();
        v.scale(1.0 / norm);
        flat.push(v);
    }
    let block = |v: &Vec<C64>| -> Vec<Vec<C64>> { (0..blocks).map(|b| v[b * size..(b + 1) * size].to_vec()).map(|x| if x.iter().all(|z| *z == C64::ZERO) { Vec::new() } else { x }).collect() };
    let basis: Vec<Vec<Vec<C64>>> = flat.iter().map(block).collect();
    // The vector: nonzero only on the first two blocks.
    let x: Vec<C64> = (0..blocks * size).map(|i| if i < 2 * size { entry(9, i) } else { C64::ZERO }).collect();
    let (mut a, mut b) = (x.clone(), vec![x[..size].to_vec(), x[size..2 * size].to_vec()]);
    let ha = a.orthogonalize(&flat);
    let hb = b.orthogonalize(&basis);
    let scale = x.norm();
    for (p, q) in ha.iter().zip(&hb) {
        assert!((*p - *q).norm_sqr().sqrt() <= 64.0 * UNIT_ROUNDOFF * scale, "component {p:?} against {q:?}");
    }
    let bf: Vec<C64> = (0..blocks).flat_map(|k| b.get(k).filter(|x| !x.is_empty()).cloned().unwrap_or_else(|| vec![C64::ZERO; size])).collect();
    let err = a.iter().zip(&bf).map(|(p, q)| (*p - *q).norm_sqr()).sum::<f64>().sqrt();
    assert!(err <= 64.0 * UNIT_ROUNDOFF * scale, "remainder differs by {err:e}");
    for q in &basis {
        assert!(q.dot(&b).norm_sqr().sqrt() <= 64.0 * UNIT_ROUNDOFF * scale);
    }
    assert!(b.len() > 2 && b.last().is_some_and(|x| !x.is_empty()));
}
