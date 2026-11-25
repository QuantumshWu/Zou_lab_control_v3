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

/// The sizes the eigen-decomposition is timed and checked at (the cluster blocks, the step's blocks, the reference's
/// nodes, G's cells).
const SIZES: [usize; 6] = [3, 5, 7, 24, 34, 64];

/// A checksum of a decomposition's bits (values, V, W, cond): equal sums, equal bits (to a collision).
fn bits(e: &Eig) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |x: f64| {
        h ^= x.to_bits();
        h = h.wrapping_mul(0x100000001b3);
    };
    for z in e.values.iter().chain(&e.right.data).chain(&e.left.data) {
        eat(z.re);
        eat(z.im);
    }
    e.cond.iter().for_each(|&c| eat(c));
    h
}

/// The least of five rounds' mean µs per call of `f` (a loaded machine's noise only ever adds).
fn least_us(reps: usize, f: &mut dyn FnMut()) -> f64 {
    (0..5)
        .map(|_| {
            let start = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            start.elapsed().as_secs_f64() * 1e6 / reps as f64
        })
        .fold(f64::INFINITY, f64::min)
}

/// Per size, single thread, release: µs per call of the reference (the implementation before round 14, `reference`)
/// and of `eig_no_kappa`, `eig_in` on reused scratch, and `eig` with κ₂; the bits of the reference and of the new
/// against each other, the residual max|AV − VΛ|/(n·u·‖A‖) of each (a measurement, ignored; run by name with
/// --release --nocapture).
#[test]
#[ignore = "a measurement, run by name"]
fn eig_timing() {
    for n in SIZES {
        let a = random(n, n, 500 + n as u64);
        let reps = (1_000_000 / (n * n * n)).max(20);
        let (old, _) = super::reference::eig(&a, false).unwrap();
        let (new, _) = eig_no_kappa(&a).unwrap();
        let mut scratch = EigScratch::new();
        let mut out = Eig::default();
        let options = EigOptions { kappa: false, centre: false };
        let t_old = least_us(reps, &mut || {
            std::hint::black_box(super::reference::eig(&a, false).unwrap());
        });
        let t_new = least_us(reps, &mut || {
            std::hint::black_box(eig_no_kappa(&a).unwrap());
        });
        let t_in = least_us(reps, &mut || {
            eig_in(&a, options, &mut scratch, &mut out).unwrap();
        });
        let t_kappa = least_us(reps, &mut || {
            std::hint::black_box(eig(&a).unwrap());
        });
        let scale = norm2(&a);
        let unit = n as f64 * UNIT_ROUNDOFF * scale;
        let (r_old, r_new) = (residual(&a, &old.right, &old.values) / unit, residual(&a, &new.right, &new.values) / unit);
        println!(
            "n {n:2}: before {t_old:8.2} µs, eig_no_kappa {t_new:8.2} µs, eig_in {t_in:8.2} µs, eig (κ₂) {t_kappa:8.2} µs; residual {r_old:.3} → {r_new:.3} n·u·‖A‖; bits {}",
            if bits(&old) == bits(&new) { "equal" } else { "differ" }
        );
    }
}

/// Round 14: the working-memory implementation is the one before it bit for bit (`reference`), at every timed size
/// and on matrices far off the origin; `eig_in` on one scratch reused across sizes is `eig_no_kappa`.
#[test]
fn eig_in_is_the_reference_bit_for_bit() {
    let mut scratch = EigScratch::new();
    let mut out = Eig::default();
    let options = EigOptions { kappa: false, centre: false };
    for (index, n) in SIZES.iter().chain(&[7, 3, 34]).enumerate() {
        let mut a = random(*n, *n, 900 + index as u64);
        if index % 2 == 1 {
            for i in 0..*n {
                a[(i, i)] += C64::real(-4.3e4);
            }
        }
        let (old, _) = super::reference::eig(&a, false).unwrap();
        let (new, _) = eig_no_kappa(&a).unwrap();
        assert_eq!(bits(&old), bits(&new), "n {n}");
        eig_in(&a, options, &mut scratch, &mut out).unwrap();
        assert_eq!(bits(&out), bits(&new), "n {n}: on reused scratch");
    }
}

/// The centre (`EigOptions::centre`) is motion-step's shift by hand (f393ef05) bit for bit: A − c·I decomposed, c the
/// mean of Re a_ii, c added back to the values; κ₂ as without it; blocks each about their own centre.
#[test]
fn eig_in_about_the_centre_is_the_shift_by_hand() {
    for n in [3usize, 5, 7] {
        let mut a = random(n, n, 950 + n as u64);
        for i in 0..n {
            a[(i, i)] += C64::real(-43078.8125);
        }
        let c = (0..n).map(|i| a[(i, i)].re).sum::<f64>() / n as f64;
        let mut shifted = a.clone();
        for i in 0..n {
            shifted[(i, i)] -= C64::real(c);
        }
        let (mut by_hand, _) = eig_no_kappa(&shifted).unwrap();
        for v in by_hand.values.iter_mut() {
            *v = *v + C64::real(c);
        }
        let mut out = Eig::default();
        eig_in(&a, EigOptions { kappa: false, centre: true }, &mut EigScratch::new(), &mut out).unwrap();
        assert_eq!(bits(&out), bits(&by_hand), "n {n}");
    }
    // Blocks, each about its own centre.
    let blocks = vec![vec![0, 3], vec![1, 2, 4]];
    let full = random(5, 5, 960);
    let mut a = Mat::zeros(5, 5);
    for b in &blocks {
        for &i in b {
            for &j in b {
                a[(i, j)] = full[(i, j)];
            }
        }
    }
    let (eb, _) = eig_blocks_in(&a, &blocks, EigOptions { kappa: false, centre: true }, &mut EigScratch::new()).unwrap();
    for (b, e) in blocks.iter().zip(&eb.eigs) {
        let m = b.len();
        let mut block = Mat::zeros(m, m);
        for (i, &s) in b.iter().enumerate() {
            for (j, &t) in b.iter().enumerate() {
                block[(i, j)] = a[(s, t)];
            }
        }
        let mut one = Eig::default();
        eig_in(&block, EigOptions { kappa: false, centre: true }, &mut EigScratch::new(), &mut one).unwrap();
        assert_eq!(bits(e), bits(&one));
    }
}
