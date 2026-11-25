use super::*;
use crate::dense::tests::random;
use crate::eig::{eig, eigh};
use crate::units::UNIT_ROUNDOFF;

fn distance(a: &[C64], b: &[C64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sqr()).sum::<f64>().sqrt()
}

fn norm(v: &[C64]) -> f64 {
    v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// e^{tA}v of a Hermitian generator A = −iH − 250i (the shift taken out exactly) with ‖tH‖ up to some 10³, against the
/// exact one through `eigh`: within u·‖v‖ (one segment, q = 1) plus the reference's own n·u·‖tH‖; the norm is kept.
#[test]
fn expm_expmv_of_a_hermitian_generator() {
    for (n, t) in [(1usize, 3.0), (4, 0.5), (12, 40.0), (12, 400.0)] {
        let r = random(n, n, 500 + n as u64);
        let mut h = Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                h[(i, j)] = (r[(i, j)] + r[(j, i)].conj()).scale(0.5);
            }
        }
        let mut a = Mat { rows: n, cols: n, data: h.data.iter().map(|z| *z * C64::new(0.0, -1.0)).collect() };
        for i in 0..n {
            a[(i, i)] += C64::new(0.0, -250.0);
        }
        let v = random(n, 1, 600).data;
        let (got, w) = expmv(&a, t, &v);
        assert!(w.0 > 0.0);
        let (e, _) = eigh(&h).unwrap();
        let (c, _) = Mat::adjoint_mul(&e.vectors, &Mat { rows: n, cols: 1, data: v.clone() });
        let scaled: Vec<C64> = c.data.iter().zip(&e.values).map(|(z, l)| *z * C64::cis(-t * (l + 250.0))).collect();
        let (want, _) = e.vectors.apply(&scaled);
        let size = h.norm2().unwrap().0 * t;
        let tol = UNIT_ROUNDOFF * norm(&v) * (64.0 + 8.0 * (n as f64) * (size + 250.0 * t));
        assert!(distance(&got, &want) <= tol, "n {n}, t {t}: {:e} against {tol:e}", distance(&got, &want));
        assert!((norm(&got) - norm(&v)).abs() <= tol);
    }
}

/// e^{tA}v of a general (decaying, non-normal) A against `expm_eig`'s V e^{tΛ} W v; of the zero matrix v itself.
#[test]
fn expm_expmv_of_a_general_matrix() {
    let n = 8;
    let mut a = random(n, n, 700);
    for i in 0..n {
        a[(i, i)] += C64::new(-2.0 - i as f64, 30.0 * i as f64);
    }
    let v = random(n, 1, 701).data;
    let (e, _) = eig(&a).unwrap();
    for t in [0.01, 0.3, 2.0] {
        let (got, _) = expmv(&a, t, &v);
        let (m, _) = expm_eig(&e, t);
        let (want, _) = m.apply(&v);
        let tol = 1e3 * UNIT_ROUNDOFF * e.kappa2 * norm(&v) * (1.0 + t * a.norm2().unwrap().0);
        assert!(distance(&got, &want) <= tol, "t {t}: {:e} against {tol:e}", distance(&got, &want));
    }
    let (same, _) = expmv(&Mat::zeros(3, 3), 5.0, &v[..3]);
    assert_eq!(same, v[..3].to_vec());
}

/// e^{tA} from the decomposition: of a diagonal A the diagonal e^{tλ}; of the rotation generator the rotation.
#[test]
fn expm_eig_is_the_exponential() {
    let d = Mat { rows: 2, cols: 2, data: vec![C64::new(-1.0, 2.0), C64::ZERO, C64::ZERO, C64::new(0.5, -3.0)] };
    let (e, _) = eig(&d).unwrap();
    let (m, w) = expm_eig(&e, 0.7);
    assert!(w.0 > 0.0);
    assert!((m[(0, 0)] - C64::new(-0.7, 1.4).exp()).abs() <= 8.0 * UNIT_ROUNDOFF);
    assert!((m[(1, 1)] - C64::new(0.35, -2.1).exp()).abs() <= 8.0 * UNIT_ROUNDOFF * 1.5);
    assert!(m[(0, 1)].abs() <= 4.0 * UNIT_ROUNDOFF && m[(1, 0)].abs() <= 4.0 * UNIT_ROUNDOFF);
    let rot = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::ONE, C64::real(-1.0), C64::ZERO] };
    let (e, _) = eig(&rot).unwrap();
    let (m, _) = expm_eig(&e, 1.1);
    let (c, s) = (1.1f64.cos(), 1.1f64.sin());
    for (got, want) in m.data.iter().zip([c, s, -s, c]) {
        assert!((*got - C64::real(want)).abs() <= 16.0 * UNIT_ROUNDOFF * e.kappa2, "{got:?} against {want}");
    }
}
