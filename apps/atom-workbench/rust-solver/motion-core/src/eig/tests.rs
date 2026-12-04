use crate::{larger, smaller};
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
    (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (av[(i, j)] - v[(i, j)] * lambda[j]).abs()).fold(0.0, larger)
}

/// Each value's condition number ‖w_k‖·‖v_k‖/|w_k·v_k|.
fn conditions(e: &Eig) -> Vec<f64> {
    let n = e.values.len();
    (0..n)
        .map(|k| {
            let wn = (0..n).map(|r| e.left[(k, r)].norm_sqr()).sum::<f64>().sqrt();
            let vn = (0..n).map(|r| e.right[(r, k)].norm_sqr()).sum::<f64>().sqrt();
            let dot = (0..n).fold(C64::ZERO, |acc, r| acc.mul_add(e.left[(k, r)], e.right[(r, k)]));
            wn * vn / dot.abs()
        })
        .collect()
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
        let off = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (g[(i, j)] - if i == j { C64::ONE } else { C64::ZERO }).abs()).fold(0.0, larger);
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
        let off = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (wv[(i, j)] - if i == j { C64::ONE } else { C64::ZERO }).abs()).fold(0.0, larger);
        assert!(off <= (n as f64) * UNIT_ROUNDOFF * e.kappa2 * 4.0, "n {n}: ‖WV − I‖ {off:e}, κ₂ {}", e.kappa2);
        for k in 0..n {
            let col: f64 = (0..n).map(|r| e.right[(r, k)].norm_sqr()).sum();
            assert!((col - 1.0).abs() <= 8.0 * (n as f64) * UNIT_ROUNDOFF);
        }
        assert!(conditions(&e).iter().all(|&c| c >= 1.0 - 1e-12) && e.kappa2 >= 1.0 - 1e-12);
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

/// A checksum of a decomposition's bits (values, V, W): equal sums, equal bits (to a collision).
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
        .fold(f64::INFINITY, smaller)
}

/// Per size, single thread, release: µs per call of the reference (round 14's implementation, `reference`)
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

/// The one implementation against the reference (round 14's, V's LU inverse and the moduli apart, test builds only):
/// the same values to the conditions' round-off, at every timed size and on matrices far off the origin, and W·V = I
/// no worse; `eig_in` on one scratch reused across sizes is `eig_no_kappa` bit for bit.
#[test]
fn eig_in_agrees_with_the_reference() {
    let mut scratch = EigScratch::new();
    let mut out = Eig::default();
    let options = EigOptions { kappa: false, centre: false };
    let off = |e: &Eig, n: usize| -> f64 {
        let (wv, _) = Mat::mul(&e.left, &e.right);
        (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (wv[(i, j)] - if i == j { C64::ONE } else { C64::ZERO }).abs()).fold(0.0, larger)
    };
    for (index, n) in SIZES.iter().chain(&[7, 3, 34]).enumerate() {
        let n = *n;
        let mut a = random(n, n, 900 + index as u64);
        if index % 2 == 1 {
            for i in 0..n {
                a[(i, i)] += C64::real(-4.3e4);
            }
        }
        let (old, _) = super::reference::eig(&a, false).unwrap();
        let (new, _) = eig_no_kappa(&a).unwrap();
        let scale = norm2(&a);
        let cond = conditions(&new);
        for (k, l) in new.values.iter().enumerate() {
            let near = old.values.iter().map(|m| (*m - *l).abs()).fold(f64::INFINITY, smaller);
            assert!(near <= 16.0 * n as f64 * UNIT_ROUNDOFF * scale * cond[k], "n {n}: λ {l:?} {near:e} from the reference's");
        }
        let (o_new, o_old) = (off(&new, n), off(&old, n));
        assert!(o_new <= larger(4.0 * o_old, 8.0 * n as f64 * UNIT_ROUNDOFF), "n {n}: ‖WV − I‖ {o_new:e} against the reference's {o_old:e}");
        eig_in(&a, options, &mut scratch, &mut out).unwrap();
        assert_eq!(bits(&out), bits(&new), "n {n}: on reused scratch");
    }
}

/// Far outside `FOURTH_POWERS` (a matrix scaled by 10^±150) the rotations and the shift take their scaled forms: the
/// values scale with the matrix to round-off and the residual stays at round-off.
#[test]
fn eig_scales_far_outside_the_fourth_powers() {
    for n in [3usize, 5, 8] {
        let a = random(n, n, 970 + n as u64);
        let (e, _) = eig_no_kappa(&a).unwrap();
        let cond = conditions(&e);
        for f in [1e150, 1e-150] {
            let mut b = a.clone();
            b.data.iter_mut().for_each(|z| *z = z.scale(f));
            let (eb, _) = eig_no_kappa(&b).unwrap();
            // ‖B‖₂ = f·‖A‖₂ (the 2-norm itself, by A†A, would leave the range).
            let unit = n as f64 * UNIT_ROUNDOFF * norm2(&a) * f;
            assert!(residual(&b, &eb.right, &eb.values) <= 4.0 * unit, "n {n} ×{f:e}");
            for (k, l) in e.values.iter().enumerate() {
                let near = eb.values.iter().map(|m| (m.scale(1.0 / f) - *l).abs()).fold(f64::INFINITY, smaller);
                assert!(near <= 16.0 * n as f64 * UNIT_ROUNDOFF * norm2(&a) * cond[k], "n {n} ×{f:e}: λ {l:?} {near:e}");
            }
        }
    }
}

/// The centre (`EigOptions::centre`) is the shift by hand bit for bit: A − c·I decomposed, c the mean of Re a_ii, kept
/// in `Eig::centre`; blocks each about their own centre.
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
        let (by_hand, _) = eig_no_kappa(&shifted).unwrap();
        let mut out = Eig::default();
        eig_in(&a, EigOptions { kappa: false, centre: true }, &mut EigScratch::new(), &mut out).unwrap();
        assert_eq!(bits(&out), bits(&by_hand), "n {n}");
        assert_eq!((out.centre, by_hand.centre), (c, 0.0), "n {n}");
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

/// κ₂'s bound where κ₂ is known in closed form: V = [[1, b], [0, 1]] (b exact), Ŵ = V⁻¹ = [[1, −b], [0, 1]] exactly,
/// κ₂ = σ_max/σ_min = σ_max² = ((√(b² + 4) + |b|)/2)² (det V = 1). G = VᵀV is non-negative, so |G| = G and the bound
/// is the tightest it gets: it must stand above κ₂ (by the counted rounding, a few tens of u) and within 1e-12 of it
/// but for the inverse check's rounding, about 3u·κ₂.
/// A Ŵ off the inverse by 1e-6/(1 + b) (‖ŴV − I‖ about 1e-6) still bounds the true κ₂ (the inverse's error enters); a Ŵ off by 1 gives ∞.
#[test]
fn kappa2_bound_holds_where_kappa_is_known() {
    for b in [0.0, 2f64.powi(-20), 1.0, 3.0, 1000.0, 2f64.powi(20)] {
        let v = Mat { rows: 2, cols: 2, data: vec![C64::ONE, C64::real(b), C64::ZERO, C64::ONE] };
        let w = Mat { rows: 2, cols: 2, data: vec![C64::ONE, C64::real(-b), C64::ZERO, C64::ONE] };
        let s = ((b * b + 4.0).sqrt() + b) / 2.0;
        let exact = s * s;
        let (bound, _, steps) = super::kappa::kappa2_steps(&v, &w);
        println!("b {b:e}: κ₂ {exact:.17e}, bound {bound:.17e}, bound/κ₂ − 1 = {:.2e} ({:.1} u), steps {steps:?}", bound / exact - 1.0, (bound / exact - 1.0) / UNIT_ROUNDOFF);
        // Above by the counted rounding; within 1e-12 but for ŴV's own rounding, γ₃‖|Ŵ||V|‖ ≈ 3u·κ₂ (the check of
        // the inverse cannot know ŴV − I is exactly 0 here).
        assert!(bound >= exact * (1.0 + 4.0 * UNIT_ROUNDOFF) && bound <= exact * (1.0 + 1e-12) * (1.0 + 8.0 * UNIT_ROUNDOFF * exact), "b {b}: {bound} against {exact}");
        let mut off = w.clone();
        off.data[1] = off.data[1] + C64::real(1e-6 / (1.0 + b));
        let (bound, _, _) = super::kappa::kappa2_steps(&v, &off);
        assert!(bound >= exact && bound <= exact * (1.0 + 1e-5) * (1.0 + 8.0 * UNIT_ROUNDOFF * exact), "b {b}: Ŵ off by 1e-6/(1 + b): {bound} against {exact}");
        off.data[0] = off.data[0] + C64::ONE;
        assert_eq!(super::kappa::kappa2_steps(&v, &off).0, f64::INFINITY);
    }
    // A diagonal matrix: V = I, Ŵ = I, κ₂ = 1.
    let mut d = Mat::zeros(6, 6);
    for i in 0..6 {
        d[(i, i)] = C64::new(i as f64, 0.5 * i as f64);
    }
    let (e, _) = eig(&d).unwrap();
    assert!(e.kappa2 >= 1.0 && e.kappa2 <= 1.0 + 1e-13, "{}", e.kappa2);
}

/// The test's κ₂ of V by the 2-norms (A†A's largest eigenvalue, `Mat::norm2`) of V and of Ŵ refined by one Newton
/// step Ŵ(2I − VŴ) (its error then of the order of the square of Ŵ's), the residual's ‖ŴV − I‖_F bracketing the true
/// ‖V⁻¹‖₂ ∈ ‖Ŵ‖₂·[1/(1 + ε), 1/(1 − ε)]: the bracket's upper end, and its relative width.
fn kappa2_reference(v: &Mat, w: &Mat) -> (f64, f64) {
    let n = v.rows;
    let (vw, _) = Mat::mul(v, w);
    let mut two = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            two[(i, j)] = if i == j { C64::real(2.0) } else { C64::ZERO } - vw[(i, j)];
        }
    }
    let (refined, _) = Mat::mul(w, &two);
    let (e, _) = Mat::mul(&refined, v);
    let eps = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (e[(i, j)] - if i == j { C64::ONE } else { C64::ZERO }).norm_sqr()).sum::<f64>().sqrt();
    let k = norm2(v) * norm2(&refined);
    (k / (1.0 - eps), 2.0 * eps)
}

/// κ₂'s bound against the reference (`kappa2_reference`) at the timed sizes, on random matrices (V far from unitary)
/// and on near-Hermitian ones (H + 10⁻³·R: V near unitary, the tight case): the bound ≥ the reference's upper end;
/// the ratio bound/κ₂ and the power iterations' steps printed (run with --nocapture to read them).
#[test]
fn kappa2_bound_is_above_the_reference_kappa() {
    for n in SIZES {
        for (kind, a) in [("random", random(n, n, 700 + n as u64)), ("near-Hermitian", {
            let mut h = hermitian(n, 800 + n as u64);
            let r = random(n, n, 900 + n as u64);
            for (x, y) in h.data.iter_mut().zip(&r.data) {
                *x = *x + y.scale(1e-3);
            }
            h
        })] {
            let (e, _) = eig(&a).unwrap();
            let (_, _, steps) = super::kappa::kappa2_steps(&e.right, &e.left);
            let (reference, width) = kappa2_reference(&e.right, &e.left);
            println!("n {n:2} {kind:14}: κ₂ {reference:.6e} (bracket {width:.1e}), bound {:.6e}, bound/κ₂ {:.4}, steps {steps:?}", e.kappa2, e.kappa2 / reference);
            assert!(width < 1e-10, "n {n} {kind}: the reference's bracket {width:e}");
            assert!(e.kappa2 >= reference, "n {n} {kind}: bound {} below κ₂ {reference}", e.kappa2);
        }
    }
}

/// µs per call of `eig` with κ₂: before round 14 (`reference`), at round 14 (`eig_no_kappa` and the two 2-norms, A†A's
/// eigenvalues) and with the bound, per timed size (a measurement, ignored; run by name with --release --nocapture).
#[test]
#[ignore = "a measurement, run by name"]
fn kappa2_timing() {
    for n in SIZES {
        let a = random(n, n, 500 + n as u64);
        let reps = (1_000_000 / (n * n * n)).max(20);
        let t_old = least_us(reps, &mut || {
            std::hint::black_box(super::reference::eig(&a, true).unwrap());
        });
        let t_bare = least_us(reps, &mut || {
            std::hint::black_box(eig_no_kappa(&a).unwrap());
        });
        // Round 14's eig with κ₂: the decomposition and the two 2-norms.
        let t_norms = least_us(reps, &mut || {
            let (e, _) = eig_no_kappa(&a).unwrap();
            std::hint::black_box(e.right.norm2().unwrap().0 * e.left.norm2().unwrap().0);
        });
        let t_new = least_us(reps, &mut || {
            std::hint::black_box(eig(&a).unwrap());
        });
        let (old, _) = super::reference::eig(&a, true).unwrap();
        let (new, _) = eig(&a).unwrap();
        println!(
            "n {n:2}: eig with κ₂ before round 14 {t_old:8.2} µs, round 14 (2-norms) {t_norms:8.2} µs, the bound {t_new:8.2} µs (without κ₂ {t_bare:8.2} µs); κ₂ {:.6e} → bound {:.6e}",
            old.kappa2, new.kappa2
        );
    }
}

