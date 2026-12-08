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
