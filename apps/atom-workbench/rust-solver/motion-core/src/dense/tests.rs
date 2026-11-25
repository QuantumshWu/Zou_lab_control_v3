use super::*;
use crate::random::{Purpose, Stream};
use crate::units::UNIT_ROUNDOFF;

/// A matrix of standard complex normal elements, the stream's `index`.
pub(crate) fn random(rows: usize, cols: usize, index: u64) -> Mat {
    let mut s = Stream::new(7, Purpose::Resample, index);
    Mat { rows, cols, data: (0..rows * cols).map(|_| C64::new(s.normal(), s.normal())).collect() }
}

/// The plain triple loop, each element summed in ascending k.
fn naive(a: &Mat, b: &Mat) -> Mat {
    let mut c = Mat::zeros(a.rows, b.cols);
    for i in 0..a.rows {
        for j in 0..b.cols {
            c[(i, j)] = (0..a.cols).fold(C64::ZERO, |s, k| s.mul_add(a[(i, k)], b[(k, j)]));
        }
    }
    c
}

/// zeros, identity, adjoint and indexing are what they say, exactly.
#[test]
fn dense_shapes_identity_adjoint() {
    let z = Mat::zeros(2, 3);
    assert!(z.rows == 2 && z.cols == 3 && z.data.iter().all(|x| *x == C64::ZERO));
    let i = Mat::identity(3);
    assert!((0..3).all(|r| (0..3).all(|c| i[(r, c)] == if r == c { C64::ONE } else { C64::ZERO })));
    let a = random(3, 5, 1);
    let h = a.adjoint();
    assert!(h.rows == 5 && h.cols == 3);
    assert!((0..3).all(|r| (0..5).all(|c| h[(c, r)] == a[(r, c)].conj())));
    assert_eq!(h.adjoint(), a);
    let mut r = RMat::zeros(2, 2);
    r[(1, 0)] = 3.0;
    assert_eq!(r.data, vec![0.0, 0.0, 3.0, 0.0]);
}

/// The blocked products are the plain loop's bit for bit (shapes across the 8 × 8 blocks and the groups of four);
/// the adjoint product is the product with the adjoint; the multiply-add, apply and add_scaled agree; the work is
/// n·k·m `COMPLEX`.
#[test]
fn dense_products_are_the_plain_loop_s() {
    for (n, k, m) in [(1, 1, 1), (3, 5, 2), (13, 11, 17), (16, 8, 24), (9, 20, 7)] {
        let (a, b) = (random(n, k, 2), random(k, m, 3));
        let (c, w) = Mat::mul(&a, &b);
        assert_eq!(c, naive(&a, &b), "{n}x{k}x{m}");
        assert_eq!(w, Work((n * k * m) as f64 * COMPLEX));
        let at = random(k, n, 4);
        let (d, _) = Mat::adjoint_mul(&at, &b);
        assert_eq!(d, naive(&at.adjoint(), &b));
        let mut e = random(n, m, 5);
        let start = e.clone();
        let alpha = C64::new(0.5, -1.25);
        let w = Mat::mul_add(&mut e, alpha, &a, &b);
        assert_eq!(w, Work((n * k * m + n * m) as f64 * COMPLEX));
        let mut f = start.clone();
        f.add_scaled(alpha, &c);
        assert_eq!(e, f);
        let v: Vec<C64> = random(k, 1, 6).data;
        let (av, w) = a.apply(&v);
        assert_eq!(av, naive(&a, &Mat { rows: k, cols: 1, data: v.clone() }).data);
        assert_eq!(w, Work((n * k) as f64 * COMPLEX));
    }
}

/// The norms: ‖·‖₁, ‖·‖∞ and Frobenius of a known matrix; √(‖A‖₁‖A‖∞) ≥ ‖A‖₂; ‖A‖₂ the largest singular value
/// (of a diagonal and of a rank-one matrix, to round-off).
#[test]
fn dense_norms() {
    let a = Mat { rows: 2, cols: 2, data: vec![C64::new(3.0, 4.0), C64::real(1.0), C64::real(-2.0), C64::new(0.0, 6.0)] };
    assert_eq!(a.norm1().0, 7.0);
    assert_eq!(a.norm_inf().0, 8.0);
    assert!((a.norm_frobenius().0 - 66f64.sqrt()).abs() <= 4.0 * UNIT_ROUNDOFF * 8.2);
    let b = random(9, 6, 7);
    let (bound, _) = b.norm2_bound();
    let (exact, _) = b.norm2().unwrap();
    assert!(bound >= exact && exact <= b.norm_frobenius().0 && exact > 0.0);
    let d = Mat { rows: 3, cols: 3, data: vec![C64::real(2.0), C64::ZERO, C64::ZERO, C64::ZERO, C64::new(0.0, -5.0), C64::ZERO, C64::ZERO, C64::ZERO, C64::real(1.0)] };
    assert!((d.norm2().unwrap().0 - 5.0).abs() <= 8.0 * UNIT_ROUNDOFF * 5.0);
    // A rank-one u v†: ‖u‖‖v‖.
    let (u, v) = (random(5, 1, 8), random(1, 4, 9));
    let (r, _) = Mat::mul(&u, &v);
    let expect = u.norm_frobenius().0 * v.norm_frobenius().0;
    assert!((r.norm2().unwrap().0 - expect).abs() <= 64.0 * UNIT_ROUNDOFF * expect);
    assert_eq!(Mat::zeros(0, 0).norm2().unwrap().0, 0.0);
}

/// PA = LU to n·u·‖A‖ times the growth; the solve's residual is backward-stable small; the inverse is A⁻¹; an exactly
/// singular matrix is refused at its zero pivot's column.
#[test]
fn dense_lu_factor_solve_inverse() {
    for n in [1, 2, 7, 30] {
        let a = random(n, n, 10 + n as u64);
        let (lu, _) = Lu::factor(&a).unwrap();
        // PA against LU.
        let mut l = Mat::identity(n);
        let mut u = Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                if j < i {
                    l[(i, j)] = lu.lu[(i, j)];
                } else {
                    u[(i, j)] = lu.lu[(i, j)];
                }
            }
        }
        let (prod, _) = Mat::mul(&l, &u);
        let scale = a.norm_inf().0;
        let growth = u.norm_inf().0 / scale;
        for i in 0..n {
            for j in 0..n {
                assert!((prod[(i, j)] - a[(lu.pivots[i], j)]).abs() <= (n as f64) * UNIT_ROUNDOFF * scale * growth.max(1.0) * 4.0, "n {n}");
            }
        }
        let b = random(n, 3, 50 + n as u64);
        let (x, _) = lu.solve(&b);
        let (ax, _) = Mat::mul(&a, &x);
        let tol = 8.0 * (n as f64) * UNIT_ROUNDOFF * scale * x.norm_inf().0.max(1.0) * growth.max(1.0);
        assert!(ax.data.iter().zip(&b.data).all(|(p, q)| (*p - *q).abs() <= tol), "n {n}");
        let (inv, _) = lu.inverse();
        let (one, _) = Mat::mul(&a, &inv);
        let tol = 8.0 * (n as f64) * UNIT_ROUNDOFF * scale * inv.norm_inf().0 * growth.max(1.0);
        assert!((0..n).all(|i| (0..n).all(|j| (one[(i, j)] - if i == j { C64::ONE } else { C64::ZERO }).abs() <= tol)), "n {n}");
    }
    let mut s = random(4, 4, 99);
    for j in 0..4 {
        s[(2, j)] = s[(0, j)] + s[(1, j)].scale(0.0);
        s[(3, j)] = C64::ZERO;
    }
    s[(3, 0)] = C64::ZERO;
    let col0 = Mat { rows: 3, cols: 3, data: vec![C64::ZERO, C64::ONE, C64::ONE, C64::ZERO, C64::ONE, C64::real(2.0), C64::ZERO, C64::ONE, C64::real(3.0)] };
    assert_eq!(Lu::factor(&col0).unwrap_err(), Singular { column: 0 });
    assert!(Lu::factor(&s).is_err());
}
