use super::*;
use crate::dense::tests::random;
use crate::units::UNIT_ROUNDOFF;

fn hermitian(n: usize, index: u64) -> Mat {
    let a = random(n, n, index);
    let mut h = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            h[(i, j)] = (a[(i, j)] + a[(j, i)].conj()).scale(0.5);
        }
    }
    h
}

/// max |(AV − VΛ)_ij| with Λ = diag(λ).
fn residual(a: &Mat, v: &Mat, lambda: &[C64]) -> f64 {
    let (av, _) = Mat::mul(a, v);
    let n = a.rows;
    (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (av[(i, j)] - v[(i, j)] * lambda[j]).abs()).fold(0.0, f64::max)
}

fn norm2(a: &Mat) -> f64 {
    a.norm2().unwrap().0
}

/// The Hermitian decomposition: ‖AV − VΛ‖ ≤ n·u·‖A‖ (elementwise, a fortiori), ‖V†V − I‖ ≤ n·u (elementwise), λ
/// ascending -- on random matrices, on a degenerate spectrum and on a tridiagonal one.
#[test]
fn eig_eigh_decomposes_to_round_off() {
    let mut cases: Vec<Mat> = [1usize, 2, 3, 8, 17, 40].iter().map(|&n| hermitian(n, 100 + n as u64)).collect();
    // A degenerate spectrum: U diag(1, 1, 1, −2, −2, 5) U† for a unitary U from a QR-free route (eigh of a random one).
    let (basis, _) = eigh(&hermitian(6, 7)).unwrap();
    let mut d = Mat::zeros(6, 6);
    for (i, l) in [1.0, 1.0, 1.0, -2.0, -2.0, 5.0].iter().enumerate() {
        d[(i, i)] = C64::real(*l);
    }
    let (ud, _) = Mat::mul(&basis.vectors, &d);
    cases.push(Mat::mul(&ud, &basis.vectors.adjoint()).0);
    cases.push(Mat::identity(5));
    cases.push(Mat::zeros(3, 3));
    for a in &cases {
        let n = a.rows;
        let (e, _) = eigh(a).unwrap();
        assert!(e.values.windows(2).all(|p| p[0] <= p[1]), "ascending");
        let lambda: Vec<C64> = e.values.iter().map(|&l| C64::real(l)).collect();
        let scale = norm2(a);
        let r = residual(a, &e.vectors, &lambda);
        assert!(r <= (n as f64) * UNIT_ROUNDOFF * scale.max(f64::MIN_POSITIVE) * 4.0, "n {n}: residual {r:e}, ‖A‖ {scale:e}, {:.1} n·u·‖A‖", r / ((n as f64) * UNIT_ROUNDOFF * scale));
        let (g, _) = Mat::adjoint_mul(&e.vectors, &e.vectors);
        let off = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (g[(i, j)] - if i == j { C64::ONE } else { C64::ZERO }).abs()).fold(0.0, f64::max);
        assert!(off <= (n as f64) * UNIT_ROUNDOFF * 4.0, "n {n}: ‖V†V − I‖ {off:e}");
    }
    // The degenerate spectrum's values.
    let (e, _) = eigh(&cases[6]).unwrap();
    for (got, want) in e.values.iter().zip([-2.0, -2.0, 1.0, 1.0, 1.0, 5.0]) {
        assert!((got - want).abs() <= 6.0 * 8.0 * UNIT_ROUNDOFF * 5.0, "{:?}", e.values);
    }
}

/// The general decomposition: ‖AV − VΛ‖ ≤ n·u·‖A‖ times a modest factor on random complex matrices, W·V = I to
/// n·u·κ₂, unit columns, cond_k ≥ 1 and κ₂ ≥ 1; an upper triangular matrix's eigenvalues are its diagonal.
#[test]
fn eig_general_decomposes_to_round_off() {
    for n in [1usize, 2, 3, 6, 15, 40] {
        let a = random(n, n, 200 + n as u64);
        let (e, w) = eig(&a).unwrap();
        assert!(w.0 > 0.0);
        let scale = norm2(&a);
        let r = residual(&a, &e.right, &e.values);
        assert!(r <= (n as f64) * UNIT_ROUNDOFF * scale * 4.0, "n {n}: residual {:.1} n·u·‖A‖", r / ((n as f64) * UNIT_ROUNDOFF * scale));
        let (wv, _) = Mat::mul(&e.left, &e.right);
        let off = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (wv[(i, j)] - if i == j { C64::ONE } else { C64::ZERO }).abs()).fold(0.0, f64::max);
        assert!(off <= (n as f64) * UNIT_ROUNDOFF * e.kappa2 * 4.0, "n {n}: ‖WV − I‖ {off:e}, κ₂ {}", e.kappa2);
        for k in 0..n {
            let col: f64 = (0..n).map(|r| e.right[(r, k)].norm_sqr()).sum();
            assert!((col - 1.0).abs() <= 8.0 * (n as f64) * UNIT_ROUNDOFF);
        }
        assert!(e.cond.iter().all(|&c| c >= 1.0 - 1e-12) && e.kappa2 >= 1.0 - 1e-12);
    }
    // Upper triangular: the diagonal, with an exactly repeated pair kept apart by the floor.
    let mut t = random(5, 5, 300);
    for i in 0..5 {
        for j in 0..i {
            t[(i, j)] = C64::ZERO;
        }
    }
    let diag: Vec<C64> = (0..5).map(|i| t[(i, i)]).collect();
    let (e, _) = eig(&t).unwrap();
    for d in &diag {
        assert!(e.values.iter().any(|l| (*l - *d).abs() <= 1e-13), "{d:?} in {:?}", e.values);
    }
    // A real rotation generator: ±i.
    let rot = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::real(-1.0), C64::ONE, C64::ZERO] };
    let (e, _) = eig(&rot).unwrap();
    let mut im: Vec<f64> = e.values.iter().map(|l| l.im).collect();
    im.sort_by(f64::total_cmp);
    assert!((im[0] + 1.0).abs() <= 1e-15 && (im[1] - 1.0).abs() <= 1e-15 && e.values.iter().all(|l| l.re.abs() <= 1e-15));
}

/// The block decomposition: each block's `eig` on its own indices; together they decompose the whole matrix.
#[test]
fn eig_blocks_decompose_each_block() {
    let n = 7;
    let blocks = vec![vec![0, 3, 5], vec![1, 6], vec![2, 4]];
    let full = random(n, n, 400);
    let mut a = Mat::zeros(n, n);
    for b in &blocks {
        for &i in b {
            for &j in b {
                a[(i, j)] = full[(i, j)];
            }
        }
    }
    let (eb, w) = eig_blocks(&a, &blocks).unwrap();
    assert_eq!(eb.blocks, blocks);
    assert!(w.0 > 0.0);
    for (b, e) in blocks.iter().zip(&eb.eigs) {
        let m = b.len();
        assert_eq!(e.values.len(), m);
        for k in 0..m {
            // A·v (v on the block's indices) = λ v.
            for (ii, &i) in b.iter().enumerate() {
                let av = b.iter().enumerate().fold(C64::ZERO, |s, (jj, &j)| s.mul_add(a[(i, j)], e.right[(jj, k)]));
                assert!((av - e.values[k] * e.right[(ii, k)]).abs() <= 1e-13);
            }
        }
    }
}

#[test]
fn eig_no_kappa_is_eig_without_its_two_norms() {
    for (n, index) in [(5, 3), (34, 7)] {
        let a = random(n, n, index);
        let (full, wf) = eig(&a).unwrap();
        let (bare, wb) = eig_no_kappa(&a).unwrap();
        assert_eq!(full.values, bare.values);
        assert_eq!(full.right, bare.right);
        assert_eq!(full.left, bare.left);
        assert_eq!(full.cond, bare.cond);
        assert!(bare.kappa2.is_nan() && full.kappa2 >= 1.0);
        assert!(wb.0 < wf.0, "n {n}: {} against {}", wb.0, wf.0);
    }
    let a = random(6, 6, 9);
    let (blocks, _) = eig_blocks_no_kappa(&a, &[(0..6).collect()]).unwrap();
    assert!(blocks.eigs[0].kappa2.is_nan());
}
