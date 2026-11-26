//! Tests of the exact fold's solver (spec `16_refold_paths.md` §2–§3, §5, §8) on a small hand-made Λ-type model:
//! 10 states, ground 0..8, excited 8 and 9; H couples 0, 1 ↔ 8 and 2 ↔ 9 (blocks {0, 1, 8}, {2, 9}, {3} … {7}); five
//! decay channels land on 0, 1, 2 (from 8) and 2, 3 (from 9), across blocks, and a sixth from 8 onto 0 and 2 at once
//! makes the coherences between the blocks {0, 1, 8} and {2, 9}. Every check is against the dense
//! Liouvillian built here independently of the fold.

use super::*;
use crate::blocks::{decompose, ground_locals, refine_ground};
use crate::node::{Channel, ChannelPart, Class, LegacyNode, Node};
use motion_core::{eig, Mat, C64};

const N: usize = 10;

fn c(re: f64, im: f64) -> C64 {
    C64 { re, im }
}

/// A reproducible stream of numbers in [−1, 1) (a 64-bit LCG; the tests' own).
struct Draw(u64);
impl Draw {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
    fn mat(&mut self, n: usize, hermitian: bool) -> Mat {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                m[(i, j)] = c(self.next(), self.next());
            }
        }
        if hermitian {
            let a = m.adjoint();
            for k in 0..n * n {
                m.data[k] = (m.data[k] + a.data[k]).scale(0.5);
            }
        }
        m
    }
}

/// The model's H (rad/µs), its channels (1/√µs) and its exact blocks.
fn model() -> (Mat, Vec<Mat>, Vec<Vec<usize>>) {
    let mut h = Mat::zeros(N, N);
    for i in 0..8 {
        h[(i, i)] = c(0.3 * i as f64, 0.0);
    }
    h[(8, 8)] = c(-20.0, 0.0);
    h[(9, 9)] = c(-18.0, 0.0);
    for &(i, j, w) in &[(0, 8, 2.0), (1, 8, 1.5), (2, 9, 2.5)] {
        h[(i, j)] = c(w, 0.0);
        h[(j, i)] = c(w, 0.0);
    }
    let mut channels = Vec::new();
    for &(to, from, rate) in &[(0, 8, 3.0f64), (1, 8, 2.0), (2, 8, 1.0), (2, 9, 4.0), (3, 9, 2.0)] {
        let mut l = Mat::zeros(N, N);
        l[(to, from)] = c(rate.sqrt(), 0.0);
        channels.push(l);
    }
    // One channel from 8 onto 0 and 2 at once: it makes the coherences between the blocks {0, 1, 8} and {2, 9}.
    let mut both = Mat::zeros(N, N);
    both[(0, 8)] = c(1.0, 0.0);
    both[(2, 8)] = c(1.2, 0.0);
    channels.push(both);
    let blocks = vec![vec![0, 1, 8], vec![2, 9], vec![3], vec![4], vec![5], vec![6], vec![7]];
    (h, channels, blocks)
}

/// Ĝ = H − (i/2)ΣL†L.
fn generator(h: &Mat, channels: &[Mat]) -> Mat {
    let mut g = h.clone();
    for l in channels {
        let (p, _) = Mat::adjoint_mul(l, l);
        g.add_scaled(c(0.0, -0.5), &p);
    }
    g
}

/// Lρ = −i(Ĝρ − ρĜ†) + Σ L_cρL_c†, the lab Liouvillian.
fn lab(g: &Mat, channels: &[Mat], rho: &Mat) -> Mat {
    let (gr, _) = Mat::mul(g, rho);
    let (rg, _) = Mat::mul(rho, &g.adjoint());
    let mut out = Mat::zeros(N, N);
    out.add_scaled(c(0.0, -1.0), &gr);
    out.add_scaled(c(0.0, 1.0), &rg);
    for l in channels {
        let (lr, _) = Mat::mul(l, rho);
        let (lrl, _) = Mat::mul(&lr, &l.adjoint());
        out.add_scaled(C64::ONE, &lrl);
    }
    out
}

/// The refined sector of the model.
fn sector() -> (Sector, Mat, Vec<Mat>) {
    let (h, channels, blocks) = model();
    let g = generator(&h, &channels);
    let (mut be, _) = decompose(&g, &blocks).unwrap();
    let n_g: Vec<usize> = blocks.iter().map(|b| ground_locals(b).len()).collect();
    refine_ground(&mut be, &g, &n_g).unwrap();
    let (s, work) = Sector::build(&g, &channels, &be, 0.0, &[]).unwrap();
    assert!(work.0 > 0.0);
    (s, g, channels)
}

/// A Hermitian density in the sector: the lab image of a random dressed coordinate, made Hermitian (the sector is
/// closed under (X, Y) → (Y, X)).
fn in_sector(s: &Sector, draw: &mut Draw) -> Mat {
    let v: Vec<C64> = (0..s.dimension).map(|_| c(draw.next(), draw.next())).collect();
    let (m, _) = s.unembed(&v);
    let a = m.adjoint();
    Mat { rows: m.rows, cols: m.cols, data: m.data.iter().zip(&a.data).map(|(x, y)| (*x + *y).scale(0.5)).collect() }
}

/// B (d × r) dense, from the Kronecker form: B_(ab),(ij) = W_ai·W_bj*.
fn b_dense(s: &Sector) -> Mat {
    let basis = &s.basis;
    let mut b = Mat::zeros(s.dimension, basis.ground.len());
    for (place, &(x, y)) in basis.pairs.iter().enumerate() {
        for (gi, &fg) in basis.ground.iter().enumerate() {
            let (i, j) = (fg / basis.g, fg % basis.g);
            b[(place, gi)] = basis.w[(x, i)] * basis.w[(y, j)].conj();
        }
    }
    b
}

/// The fold and its dual.
fn folded(s: &Sector, p: &[usize]) -> (Fold, Dual) {
    let (f, work) = fold_slow(s, p).unwrap();
    assert!(work.0 > 0.0);
    let (du, work) = dual(&f).unwrap();
    assert!(work.0 > 0.0);
    (f, du)
}

/// The map's booked error: |D_k|/(1 − max(c, MAP_AGAIN)), |D_k| = ‖ΔX̃‖/‖X̃‖ (spec 16 §3.2, §7.4).
fn map_error(f: &Fold) -> f64 {
    frobenius(&f.dx.data) / frobenius(&f.x.data) / (1.0 - f.c.max(MAP_AGAIN))
}

/// L̂ = diag(μ) + B·C, dense.
fn dense(s: &Sector) -> Mat {
    let (mut l, _) = Mat::mul(&b_dense(s), &s.c);
    for (k, m) in s.mu.iter().enumerate() {
        l[(k, k)] = l[(k, k)] + *m;
    }
    l
}

fn slow_set(s: &Sector) -> Vec<usize> {
    (0..s.dimension).filter(|&k| s.ground_like[k]).collect()
}

fn largest(x: &[C64]) -> f64 {
    x.iter().map(|z| z.abs()).fold(0.0, f64::max)
}

fn minus(a: &[C64], b: &[C64]) -> Vec<C64> {
    a.iter().zip(b).map(|(x, y)| *x - *y).collect()
}

/// The (rows, cols) part of a dense matrix.
fn part(m: &Mat, rows: &[usize], cols: &[usize]) -> Mat {
    let mut out = Mat::zeros(rows.len(), cols.len());
    for (i, &r) in rows.iter().enumerate() {
        for (j, &k) in cols.iter().enumerate() {
            out[(i, j)] = m[(r, k)];
        }
    }
    out
}

#[test]
fn sector_is_the_liouvillian_in_the_dressed_basis() {
    let (s, g, channels) = sector();
    // The closure of the ground blocks' diagonal pairs under the jumps: (A, A) 9, (B, B) 4, the last channel's (A, B)
    // and (B, A) 6 each, ({3}, {3}) … ({7}, {7}) 1 each: 30 of the 100 pairs; ground pairs 4 + 1 + 2 + 2 + 5.
    assert_eq!(s.dimension, 30);
    assert_eq!(s.c.rows, 14);
    assert_eq!(s.ground_like.iter().filter(|&&x| x).count(), 14);
    let l = dense(&s);
    let mut draw = Draw(7);
    let rho = in_sector(&s, &mut draw);
    let (want, _) = s.embed(&lab(&g, &channels, &rho));
    let (sigma, _) = s.embed(&rho);
    let (got, _) = l.apply(&sigma);
    let err = largest(&minus(&got, &want));
    assert!(err <= 1e-11 * largest(&want).max(1.0), "L̂ against WLρW†: {err:e}");
}

#[test]
fn coordinates_round_trip_and_read_traces() {
    let (s, _, _) = sector();
    assert_eq!(s.pairs().len(), s.dimension);
    assert_eq!(s.pairs()[0], (0, 0));
    let mut draw = Draw(11);
    let rho = in_sector(&s, &mut draw);
    let (v, _) = s.embed(&rho);
    let (back, _) = s.unembed(&v);
    assert!(largest(&minus(&back.data, &rho.data)) <= 1e-12, "unembed(embed(ρ)) = ρ");
    let o = draw.mat(N, false);
    let (f, _) = s.functional(&o);
    let read = f.iter().zip(&v).fold(C64::ZERO, |a, (x, y)| a + *x * *y);
    let (or, _) = Mat::mul(&o, &rho);
    let want = (0..N).fold(C64::ZERO, |a, i| a + or[(i, i)]);
    assert!((read - want).abs() <= 1e-12, "tr(Oρ): {read:?} against {want:?}");
    let (t, _) = s.functional(&Mat::identity(N));
    let tr = t.iter().zip(&v).fold(C64::ZERO, |a, (x, y)| a + *x * *y);
    let want = (0..N).fold(C64::ZERO, |a, i| a + rho[(i, i)]);
    assert!((tr - want).abs() <= 1e-12, "the trace");
}

/// The exact X* and Y* of the dense L̂ on p by its eigenvectors (independent of the fold): the s eigenvalues of
/// Re λ > −1 are the slow ones here (the fast decay at Γ/2 and faster), X* = V_Q,slow·V_P,slow⁻¹,
/// Y* = V_P,fast·V_Q,fast⁻¹.
fn exact(s: &Sector, p: &[usize], q: &[usize]) -> (Mat, Mat) {
    let l = dense(s);
    let (e, _) = eig(&l).unwrap();
    let slow: Vec<usize> = (0..s.dimension).filter(|&j| e.values[j].re > -1.0).collect();
    let fast: Vec<usize> = (0..s.dimension).filter(|&j| e.values[j].re <= -1.0).collect();
    assert_eq!(slow.len(), p.len(), "the slow eigenvalues");
    let inv = |m: &Mat| {
        let (lu, _) = motion_core::Lu::factor(m).unwrap();
        lu.inverse().0
    };
    let (x, _) = Mat::mul(&part(&e.right, q, &slow), &inv(&part(&e.right, p, &slow)));
    let (y, _) = Mat::mul(&part(&e.right, p, &fast), &inv(&part(&e.right, q, &fast)));
    (x, y)
}

fn relative(a: &Mat, b: &Mat) -> f64 {
    frobenius(&minus(&a.data, &b.data)) / frobenius(&a.data)
}

#[test]
fn fold_solves_the_riccati_equation_and_keeps_the_slow_spectrum() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, du) = folded(&s, &p);
    let q = f.fast().to_vec();
    assert_eq!(p.len() + q.len(), s.dimension);
    // X and Y against the exact ones: the true error no more than the booked k/k+1 error.
    let (xs, ys) = exact(&s, &p, &q);
    let (ex, ey) = (relative(&f.x, &xs), relative(&du.y, &ys));
    let em = map_error(&f);
    assert!((f.err - em).abs() <= 1e-15 * em, "Fold::err the booked error");
    eprintln!("X: true/booked {:.4}, c {:.4}; Y: true/booked {:.4}", ex / em, f.c, ey / du.err);
    assert!(ex <= em, "X: true {ex:e}, booked {em:e}");
    assert!(ey <= du.err, "Y: true {ey:e}, booked {:e}", du.err);
    assert!(f.c < MAP_AGAIN && f.q_hat > 0.0);
    // (Λ_{k+1} − Λ_k)ρ_P = B_S·C_F·ΔX̃·ρ_P = L_PQ·ΔX̃·ρ_P, dense.
    let l = dense(&s);
    let rho_p: Vec<C64> = (0..p.len()).map(|i| c(1.0 / (1.0 + i as f64), 0.1)).collect();
    let (a, _) = f.dx.apply(&rho_p);
    let (b, _) = f.c_f.apply(&a);
    let (got, _) = f.b_s.apply(&b);
    let (lpq_d, _) = Mat::mul(&part(&l, &p, &q), &f.dx);
    let (want, _) = lpq_d.apply(&rho_p);
    assert!(largest(&minus(&got, &want)) <= 1e-12 * largest(&want).max(1e-300) + 1e-15, "(Λ₂ − Λ₁)ρ");
    // Λ = L_PP + L_PQ·X at the returned X.
    let (lpqx, _) = Mat::mul(&part(&l, &p, &q), &f.x);
    let mut lam = part(&l, &p, &p);
    lam.add_scaled(C64::ONE, &lpqx);
    assert!(largest(&minus(&lam.data, &f.lambda.data)) <= 1e-12 * 30.0);
    // Λ's eigenvalues are L̂'s to the booked error's order; the trace's zero mode among them.
    let (el, _) = eig(&l).unwrap();
    let (es, _) = eig(&f.lambda).unwrap();
    let scale = largest(&f.lambda.data);
    for v in &es.values {
        let near = el.values.iter().map(|w| (*w - *v).abs()).fold(f64::INFINITY, f64::min);
        assert!(near <= em * scale, "Λ's eigenvalue {v:?} off L̂'s by {near:e}");
    }
    assert!(es.values.iter().any(|v| v.abs() <= em * scale), "the zero mode");
}

#[test]
fn dual_spans_the_fast_fibre() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, du) = folded(&s, &p);
    let q = f.fast().to_vec();
    let l = dense(&s);
    // Rows P: L_PP·Y + L_PQ = Y·Λ_F; rows Q: L_QP·Y + L_QQ = Λ_F.
    let (a, _) = Mat::mul(&part(&l, &p, &p), &du.y);
    let (lf, _) = du.fast.dense();
    let (b, _) = Mat::mul(&du.y, &lf);
    let mut top = part(&l, &p, &q);
    top.add_scaled(C64::ONE, &a);
    top.add_scaled(-C64::ONE, &b);
    let _ = top;
    let (c2, _) = Mat::mul(&part(&l, &q, &p), &du.y);
    let mut bottom = part(&l, &q, &q);
    bottom.add_scaled(C64::ONE, &c2);
    bottom.add_scaled(-C64::ONE, &lf);
    assert!(largest(&bottom.data) <= 1e-11, "Λ_F {:e}", largest(&bottom.data));
    // Woodbury: Λ_F·Λ_F⁻¹ = I, Λ_Fᵀ·Λ_F⁻ᵀ = I, apply = the dense product.
    let mut draw = Draw(31);
    let mut x = Mat::zeros(q.len(), 3);
    for z in x.data.iter_mut() {
        *z = c(draw.next(), draw.next());
    }
    let (sx, _) = du.fast.solve(&x);
    let (back, _) = Mat::mul(&lf, &sx);
    assert!(largest(&minus(&back.data, &x.data)) <= 1e-11, "Λ_F⁻¹");
    let (tx, _) = du.fast.solve_transposed(&x);
    let (back, _) = Mat::mul(&transpose(&lf), &tx);
    assert!(largest(&minus(&back.data, &x.data)) <= 1e-11, "Λ_F⁻ᵀ");
    let (ax, _) = du.fast.apply(&x);
    let (want, _) = Mat::mul(&lf, &x);
    assert!(largest(&minus(&ax.data, &want.data)) <= 1e-11, "Λ_F·x");
    assert!(du.sep.is_some_and(|x| x > 0.0));
}

#[test]
fn solve_s_inverts_s() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, _) = fold_slow(&s, &p).unwrap();
    let q = f.fast().to_vec();
    let l = dense(&s);
    let mut draw = Draw(5);
    let mut rhs = Mat::zeros(q.len(), p.len());
    for z in rhs.data.iter_mut() {
        *z = c(draw.next(), draw.next());
    }
    let (solved, work) = solve_s(&f, &rhs, largest(&rhs.data)).unwrap();
    assert!(work.0 > 0.0);
    let y = solved.y.clone();
    // 𝒮(Y) = (L_QQ − X·L_PQ)·Y − Y·Λ, dense.
    let (xl, _) = Mat::mul(&f.x, &part(&l, &p, &q));
    let mut op = part(&l, &q, &q);
    op.add_scaled(-C64::ONE, &xl);
    let apply = |y: &Mat| {
        let (a, _) = Mat::mul(&op, y);
        let (b, _) = Mat::mul(y, &f.lambda);
        let mut r = a;
        r.add_scaled(-C64::ONE, &b);
        r
    };
    // The exact solution by iterative refinement on the dense residual.
    let mut exact_y = y.clone();
    for _ in 0..12 {
        let mut r = rhs.clone();
        r.add_scaled(-C64::ONE, &apply(&exact_y));
        let (dy, _) = solve_s(&f, &r, 0.0).unwrap();
        exact_y.add_scaled(C64::ONE, &dy.y);
    }
    let mut r = rhs.clone();
    r.add_scaled(-C64::ONE, &apply(&exact_y));
    assert!(largest(&r.data) <= 1e-11, "the refined solution's residual {:e}", largest(&r.data));
    let true_error = relative(&y, &exact_y);
    eprintln!("solve: true/booked {:.4}", true_error / solved.err);
    assert!(true_error <= solved.err, "true {true_error:e}, booked {:e}", solved.err);
    // r_s = (B·C_F·Y)_S of the value.
    let (lpq_y, _) = Mat::mul(&part(&l, &p, &q), &y);
    assert!(largest(&minus(&lpq_y.data, &solved.r_s.data)) <= 1e-12 * largest(&lpq_y.data).max(1.0), "r_s");
    // sep = ‖G‖/‖Y‖, read above the rounding alone.
    let want = frobenius(&rhs.data) / frobenius(&y.data);
    assert!((solved.sep.unwrap() - want).abs() <= 1e-12 * want);
    let (none, _) = solve_s(&f, &rhs, 1e30).unwrap();
    assert!(none.sep.is_none(), "an input within its rounding is not read");
}

#[test]
fn separated_reads_the_displacement_against_sep() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, du) = folded(&s, &p);
    let (ok, e, work) = separated(&f, &[du.sep]);
    assert!(ok, "a gapped node separates");
    assert!(work.0 > 0.0 && e.is_some_and(|e| e.values.len() == p.len()));
    assert!(separated(&f, &[None]).0, "no reading: Λ's distance to μ_F");
    assert!(!separated(&f, &[du.sep, Some(1e-30)]).0, "a reading below the displacement");
}

#[test]
fn memory_is_the_slowest_decay_but_the_trace_mode() {
    let values = [c(1e-14, 0.0), c(-0.5, 3.0), c(-0.02, -1.0), c(-4.0, 0.0)];
    assert!((memory(&values) - 50.0).abs() <= 1e-12);
    assert!(memory(&[c(0.0, 0.0)]).is_infinite());
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, _) = fold_slow(&s, &p).unwrap();
    let (_, e, _) = separated(&f, &[]);
    let tau = memory(&e.unwrap().values);
    assert!(tau.is_finite() && tau > 0.0);
}

#[test]
fn fast_noise_is_the_fast_resolvent_of_the_probes() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, du) = folded(&s, &p);
    let mut draw = Draw(3);
    let probes = [draw.mat(N, true), draw.mat(N, true), draw.mat(N, true)];
    let (k, work) = fast_noise(&f, &du, &fast_solve(&f, &du).unwrap().0, &probes);
    assert!(work.0 > 0.0);
    // Brute force: L̂'s eigenpairs; the fast ones decay faster than 1/µs here (the slow ones much slower).
    let l = dense(&s);
    let (e, _) = eig(&l).unwrap();
    let fast: Vec<usize> = (0..s.dimension).filter(|&j| e.values[j].re < -1.0).collect();
    assert_eq!(fast.len(), f.fast().len(), "the fast eigenvalues");
    let rho = in_sector(&s, &mut draw);
    let (sigma, _) = s.embed(&rho);
    for a in 0..3 {
        let (fa, _) = s.functional(&probes[a]);
        // k·σ = Σ_fast (f·v_j)(w_j·σ)/(−λ_j).
        let mut brute = C64::ZERO;
        for &j in &fast {
            let fv = (0..s.dimension).fold(C64::ZERO, |acc, m| acc + fa[m] * e.right[(m, j)]);
            let ws = (0..s.dimension).fold(C64::ZERO, |acc, m| acc + e.left[(j, m)] * sigma[m]);
            brute = brute + fv * ws / (-e.values[j]);
        }
        let (kr, _) = Mat::mul(&k[a].0, &rho);
        let got = (0..N).fold(C64::ZERO, |acc, i| acc + kr[(i, i)]);
        assert!(brute.im.abs() <= 1e-9 * brute.abs().max(1.0), "the fast part of a Hermitian probe is real: {brute:?}");
        // The fold's X and Y err by their booked k/k+1 errors; K_f by no more than their sum.
        let booked = (map_error(&f) + du.err) * brute.abs().max(1e-300);
        assert!((got.re - brute.re).abs() <= booked, "axis {a}: {got:?} against {brute:?}, booked {booked:e}");
        assert!(got.im.abs() <= 1e-12 * brute.abs().max(1.0));
    }
}

/// A node of the model with two beat slots: the rest one and Ω₁ = 7 rad/µs carrying a 0 ↔ 1 term; gradients per axis
/// on H (within the blocks) and on the channels. Ĝ per slot through `set_decay`.
fn node(t: f64) -> Node {
    let (h, channels, _) = model();
    let mut node = LegacyNode::empty([0.0; 3], [0.0; 3], t, N, vec![0.0, 7.0], 32);
    let r0 = node.elements_of(0);
    node.elements[r0].copy_from_slice(&h.data);
    let r1 = node.elements_of(1);
    node.elements[r1.start + 1] = c(0.4, 0.1);
    node.elements[r1.start + N] = c(0.2, -0.3);
    let block = |x: usize| {
        if [0, 1, 8].contains(&x) {
            0
        } else if [2, 9].contains(&x) {
            1
        } else {
            2 + x
        }
    };
    let mut draw = Draw(17);
    for i in 0..3 {
        for slot in 0..2 {
            let g = draw.mat(N, true);
            let range = node.gradient_of(i, slot);
            for (k, e) in node.elements[range].iter_mut().enumerate() {
                if block(k / N) == block(k % N) {
                    *e = g.data[k];
                }
            }
        }
    }
    for (class, l) in channels.into_iter().enumerate() {
        let mut gradient: [Mat; 3] = Default::default();
        for (i, gi) in gradient.iter_mut().enumerate() {
            *gi = l.clone();
            for z in gi.data.iter_mut() {
                *z = z.scale(0.1 * (i + 1) as f64);
            }
        }
        let mut components = vec![ChannelPart { slot: 0, value: l.clone(), gradient }];
        if class == 0 {
            // A beat component on slot 1 (Ω₁ = 7): the same jump at 0.3 of its amplitude, its gradient nought.
            let mut part = l.clone();
            for z in part.data.iter_mut() {
                *z = z.scale(0.3);
            }
            components.push(ChannelPart { slot: 1, value: part, gradient: std::array::from_fn(|_| Mat::zeros(N, N)) });
        }
        node.channels.push(Channel { class, axis: 0, components });
    }
    // The decay's products by their beats: L⁽⁰⁾†L⁽¹⁾ turns at Ω₁ − Ω₀ = 7 (slot 1), L⁽¹⁾†L⁽⁰⁾ at −7 (no slot: dropped).
    node.set_decay(&|a, b| match (a, b) {
        (x, y) if x == y => Some(0),
        (0, 1) => Some(1),
        _ => None,
    });
    Node::from_legacy(&node, Class { wave_number: 0.0, spread: 0.0, absorbed: 0.0 })
}

/// The node's Ĝ(t) and channels at (t, x·v): its slots composed, the gradients times x along v, the decay moving
/// with the channels.
fn composed(node: &Node, t: f64, x: f64, v: [f64; 3]) -> (Mat, Vec<Mat>) {
    let mut g = Mat::zeros(N, N);
    for (k, w) in node.beats().iter().enumerate() {
        let ph = C64::cis(-w.value * t);
        for idx in 0..N * N {
            let mut e = node.generator(k)[idx];
            for i in 0..3 {
                e = e + node.gradient(i, k)[idx].scale(x * v[i]);
            }
            g.data[idx] = g.data[idx] + e * ph;
        }
    }
    let mut ls = Vec::new();
    for ch in node.channels() {
        // L(t, x) = Σ_k e^{−iΩ_k t}(L⁽ᵏ⁾ + x·v·∇L⁽ᵏ⁾); the decay moves with the channels' positions only, its beats in the
        // slots: −(i/2)·(Γ(t, x) − Γ(t, 0)) of the composed channels.
        let (mut l, mut l0) = (Mat::zeros(N, N), Mat::zeros(N, N));
        for part in &ch.components {
            let ph = C64::cis(-node.beats()[part.slot].value * t);
            let mut p = part.value.clone();
            l0.add_scaled(ph, &p);
            for i in 0..3 {
                if part.gradient[i].rows == N {
                    p.add_scaled(C64::real(x * v[i]), &part.gradient[i]);
                }
            }
            l.add_scaled(ph, &p);
        }
        let (now, _) = Mat::adjoint_mul(&l, &l);
        let (then, _) = Mat::adjoint_mul(&l0, &l0);
        g.add_scaled(c(0.0, -0.5), &now);
        g.add_scaled(c(0.0, 0.5), &then);
        ls.push(l);
    }
    (g, ls)
}

#[test]
fn sector_of_a_node_with_beats_and_its_derivative() {
    let t = 0.3;
    let node = node(t);
    let (_, _, blocks) = model();
    let (g, ls) = composed(&node, t, 0.0, [0.0; 3]);
    let (mut be, _) = decompose(&g, &blocks).unwrap();
    let n_g: Vec<usize> = blocks.iter().map(|b| ground_locals(b).len()).collect();
    refine_ground(&mut be, &g, &n_g).unwrap();
    let (s, _) = Sector::of(&node, &be, t).unwrap();
    let mut draw = Draw(23);
    let rho = in_sector(&s, &mut draw);
    let (sigma, _) = s.embed(&rho);
    let (want, _) = s.embed(&lab(&g, &ls, &rho));
    let (got, _) = dense(&s).apply(&sigma);
    assert!(largest(&minus(&got, &want)) <= 1e-11 * largest(&want).max(1.0), "Sector::of at t");
    // L̂̇ against the central difference of W·L(t ± h, ±h·v)ρ·W† in the same basis.
    let v = [0.3, -0.2, 0.5];
    let column = Mat { rows: s.dimension, cols: 1, data: sigma.clone() };
    let (rates, work) = Rates::of(&node, v, t);
    assert!(work.0 > 0.0);
    let (op, work) = s.derivative_op(&rates);
    assert!(work.0 > 0.0);
    let (got, work) = op.apply(&s, &column);
    assert!(work.0 > 0.0);
    let h = 1e-5;
    let (gp, lp) = composed(&node, t + h, h, v);
    let (gm, lm) = composed(&node, t - h, -h, v);
    let (up, _) = s.embed(&lab(&gp, &lp, &rho));
    let (dn, _) = s.embed(&lab(&gm, &lm, &rho));
    let fd: Vec<C64> = up.iter().zip(&dn).map(|(a, b)| (*a - *b).scale(0.5 / h)).collect();
    let err = largest(&minus(&got.data, &fd));
    assert!(err <= 1e-6 * largest(&fd).max(1.0), "L̂̇ against the difference: {err:e}");
    // 𝓛̇†O in the lab: tr(O·L̇ρ) = tr((𝓛̇†O)·ρ), L̇ρ by the same difference.
    let o = draw.mat(N, false);
    let (adj, work) = rates.adjoint(&o);
    assert!(work.0 > 0.0);
    let (lp_rho, lm_rho) = (lab(&gp, &lp, &rho), lab(&gm, &lm, &rho));
    let ldot_rho = Mat { rows: N, cols: N, data: lp_rho.data.iter().zip(&lm_rho.data).map(|(a, b)| (*a - *b).scale(0.5 / h)).collect() };
    let (a, _) = Mat::mul(&o, &ldot_rho);
    let (b, _) = Mat::mul(&adj, &rho);
    let (ta, tb) = ((0..N).fold(C64::ZERO, |z, i| z + a[(i, i)]), (0..N).fold(C64::ZERO, |z, i| z + b[(i, i)]));
    assert!((ta - tb).abs() <= 1e-6 * ta.abs().max(1.0), "𝓛̇†: {ta:?} against {tb:?}");
}

/// The μ part (`Sector::spectrum`) is the sector's: its places, μ and ground-like places bit for bit those of
/// `Sector::of`, and those of the sector closed also under the composed channels (the closure before the split,
/// `Sector::build` with the channels and their components and gradients), on a node with beats.
#[test]
fn spectrum_is_the_sectors_mu_part_bit_for_bit() {
    for t in [0.0, 0.3] {
        let node = node(t);
        let (_, _, blocks) = model();
        let n = node.dimension();
        // Ĝ(t) and the channels composed as `Sector::spectrum` and `Sector::of` compose them.
        let phases: Vec<C64> = node.beats().iter().map(|w| C64::cis(-w.value * t)).collect();
        let mut g = Mat::zeros(n, n);
        for (k, ph) in phases.iter().enumerate() {
            for (e, x) in g.data.iter_mut().zip(node.generator(k)) {
                *e = e.mul_add(*x, *ph);
            }
        }
        let mut work = Work::default();
        let channels: Vec<Mat> = node.channels().iter().map(|c| sector::compose(n, c.components.iter().map(|p| (p.slot, &p.value)), &phases, &mut work)).collect();
        let dense = node.channels();
        let reach: Vec<&Mat> = dense.iter().flat_map(|c| c.components.iter().flat_map(|p| std::iter::once(&p.value).chain(p.gradient.iter()))).collect();
        let (mut be, _) = decompose(&g, &blocks).unwrap();
        let n_g: Vec<usize> = blocks.iter().map(|b| ground_locals(b).len()).collect();
        refine_ground(&mut be, &g, &n_g).unwrap();
        let (sp, ws) = Sector::spectrum(&node, &be, t).unwrap();
        let (s, w) = Sector::of(&node, &be, t).unwrap();
        let (old, _) = Sector::build(&g, &channels, &be, t, &reach).unwrap();
        assert!(ws.0 > 0.0 && w.0 > ws.0, "the work: {ws:?} within {w:?}");
        let bits = |m: &[C64]| m.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect::<Vec<_>>();
        for (name, other_pairs, other_mu, other_like) in [("of", s.pairs(), &s.mu, &s.ground_like), ("closed under the composed channels", old.pairs(), &old.mu, &old.ground_like)] {
            assert_eq!(sp.pairs(), other_pairs, "t {t}: the places against {name}");
            assert_eq!(bits(&sp.mu), bits(other_mu), "t {t}: μ against {name}");
            assert_eq!(&sp.ground_like, other_like, "t {t}: the ground-like places against {name}");
        }
        assert_eq!(sp.dimension, s.dimension);
    }
}

#[test]
fn a_channel_off_the_ground_states_is_refused() {
    let (h, mut channels, blocks) = model();
    let mut up = Mat::zeros(N, N);
    up[(8, 0)] = C64::ONE;
    channels.push(up);
    let g = generator(&h, &channels);
    let (be, _) = decompose(&g, &blocks).unwrap();
    assert!(Sector::build(&g, &channels, &be, 0.0, &[]).is_err());
}


#[test]
fn operator_inverts_functional() {
    let (s, _, _) = sector();
    let mut draw = Draw(29);
    let o = draw.mat(N, false);
    let (f, _) = s.functional(&o);
    let (back, work) = s.operator(&f);
    assert!(work.0 > 0.0);
    // operator(functional(O)) reads as O on the sector.
    let probe = in_sector(&s, &mut draw);
    let (x, _) = Mat::mul(&back, &probe);
    let (y, _) = Mat::mul(&o, &probe);
    let (tx, ty) = ((0..N).fold(C64::ZERO, |z, i| z + x[(i, i)]), (0..N).fold(C64::ZERO, |z, i| z + y[(i, i)]));
    assert!((tx - ty).abs() <= 1e-12, "operator(functional(O)) = O on the sector");
    let row: Vec<C64> = (0..s.dimension).map(|_| c(draw.next(), draw.next())).collect();
    let (op, _) = s.operator(&row);
    let (again, _) = s.functional(&op);
    assert!(largest(&minus(&again, &row)) <= 1e-12, "functional(operator(f)) = f");
    // tr(Oρ) = Σ f·ρ̂.
    let rho = in_sector(&s, &mut draw);
    let (sigma, _) = s.embed(&rho);
    let read = row.iter().zip(&sigma).fold(C64::ZERO, |a, (x, y)| a + *x * *y);
    let (or, _) = Mat::mul(&op, &rho);
    let want = (0..N).fold(C64::ZERO, |a, i| a + or[(i, i)]);
    assert!((read - want).abs() <= 1e-12);
}

/// The step's explicit cluster at rest, two-level-like: ground 0..8, the driven excited state 8 coupled to ground 0;
/// three decay channels from 8, each onto two ground states (so the closure holds coherences across the ground
/// blocks).
fn cluster() -> Sector {
    let n = 9;
    let mut h = Mat::zeros(n, n);
    for i in 0..8 {
        h[(i, i)] = c(0.1 * i as f64, 0.0);
    }
    h[(8, 8)] = c(-10.0, 0.0);
    h[(0, 8)] = c(1.5, 0.0);
    h[(8, 0)] = c(1.5, 0.0);
    let mut channels = Vec::new();
    for &(a, b) in &[(0usize, 1usize), (0, 2), (1, 3)] {
        let mut l = Mat::zeros(n, n);
        l[(a, 8)] = c(1.0, 0.0);
        l[(b, 8)] = c(0.7, 0.0);
        channels.push(l);
    }
    let mut g = h.clone();
    for l in &channels {
        let (p, _) = Mat::adjoint_mul(l, l);
        g.add_scaled(c(0.0, -0.5), &p);
    }
    let mut blocks = vec![vec![0, 8]];
    blocks.extend((1..8).map(|i| vec![i]));
    let (be, _) = decompose(&g, &blocks).unwrap();
    Sector::build(&g, &channels, &be, 0.0, &[]).unwrap().0
}

#[test]
fn the_fast_block_of_a_small_cluster_is_solved_directly() {
    let s = cluster();
    let p: Vec<usize> = (0..s.dimension).filter(|&k| s.ground_like[k]).collect();
    let (f, du) = folded(&s, &p);
    let q = f.fast().len();
    assert!(q < s.c.rows, "q {q} below r {}: the direct factorization", s.c.rows);
    let (lf, _) = du.fast.dense();
    let mut draw = Draw(37);
    let mut x = Mat::zeros(q, 3);
    for z in x.data.iter_mut() {
        *z = c(draw.next(), draw.next());
    }
    let (sx, _) = du.fast.solve(&x);
    let (back, _) = Mat::mul(&lf, &sx);
    assert!(largest(&minus(&back.data, &x.data)) <= 1e-12, "Λ_F⁻¹");
    let (tx, _) = du.fast.solve_transposed(&x);
    let (back, _) = Mat::mul(&transpose(&lf), &tx);
    assert!(largest(&minus(&back.data, &x.data)) <= 1e-12, "Λ_F⁻ᵀ");
}


/// A node of the model at time τ along the path x = τ·(1, 0, 0): its slots' H amplitudes quadratic in τ, the channels'
/// components linear (so the decay's slots, Σ L†L, quadratic), the gradients their exact τ-derivatives; beats [0, 7],
/// channel 0 with a component on slot 1, the decay's slot 1 its L⁽⁰⁾†L⁽¹⁾. Central differences of these amplitudes are
/// exact, so L̈ is too, to round-off.
struct Poly {
    h: [[Mat; 3]; 2],
    l: Vec<Vec<(usize, Mat, Mat)>>,
}

fn poly() -> Poly {
    let (h, channels, _) = model();
    let mut draw = Draw(51);
    let block = |x: usize| if [0, 1, 8].contains(&x) { 0 } else if [2, 9].contains(&x) { 1 } else { 2 + x };
    let mut within = |scale: f64| {
        let mut m = draw.mat(N, false);
        for (k, z) in m.data.iter_mut().enumerate() {
            *z = if block(k / N) == block(k % N) { z.scale(scale) } else { C64::ZERO };
        }
        m
    };
    let mut slot1 = Mat::zeros(N, N);
    slot1[(0, 1)] = c(0.4, 0.1);
    slot1[(1, 0)] = c(0.2, -0.3);
    let hs = [[h, within(0.5), within(0.3)], [slot1, within(0.2), within(0.1)]];
    let mut l = Vec::new();
    for (class, ch) in channels.into_iter().enumerate() {
        let mut d = ch.clone();
        for z in d.data.iter_mut() {
            *z = z.scale(0.2);
        }
        let mut parts = vec![(0, ch.clone(), d.clone())];
        if class == 0 {
            let mut a = ch.clone();
            for z in a.data.iter_mut() {
                *z = z.scale(0.3);
            }
            let mut b = d;
            for z in b.data.iter_mut() {
                *z = z.scale(-0.5);
            }
            parts.push((1, a, b));
        }
        l.push(parts);
    }
    Poly { h: hs, l }
}

fn at(m: &[Mat; 3], tau: f64) -> Mat {
    let mut out = m[0].clone();
    out.add_scaled(C64::real(tau), &m[1]);
    out.add_scaled(C64::real(tau * tau), &m[2]);
    out
}

fn poly_node(p: &Poly, tau: f64) -> Node {
    let mut node = LegacyNode::empty([tau, 0.0, 0.0], [0.0; 3], tau, N, vec![0.0, 7.0], 32);
    for k in 0..2 {
        let r = node.elements_of(k);
        node.elements[r].copy_from_slice(&at(&p.h[k], tau).data);
        let mut grad = p.h[k][1].clone();
        grad.add_scaled(C64::real(2.0 * tau), &p.h[k][2]);
        let r = node.gradient_of(0, k);
        node.elements[r].copy_from_slice(&grad.data);
    }
    for (class, parts) in p.l.iter().enumerate() {
        let components = parts
            .iter()
            .map(|(slot, l0, l1)| {
                let mut value = l0.clone();
                value.add_scaled(C64::real(tau), l1);
                ChannelPart { slot: *slot, value, gradient: [l1.clone(), Mat::zeros(N, N), Mat::zeros(N, N)] }
            })
            .collect();
        node.channels.push(Channel { class, axis: 0, components });
    }
    node.set_decay(&|a, b| match (a, b) {
        (x, y) if x == y => Some(0),
        (0, 1) => Some(1),
        _ => None,
    });
    Node::from_legacy(&node, Class { wave_number: 0.0, spread: 0.0, absorbed: 0.0 })
}

#[test]
fn second_derivative_is_exact_on_quadratic_amplitudes_with_a_beating_decay() {
    let p = poly();
    let (t, h) = (0.3, 0.05);
    let (nm, n0, np) = (poly_node(&p, t - h), poly_node(&p, t), poly_node(&p, t + 1.5 * h));
    let v = [1.0, 0.0, 0.0];
    let (rm, _) = Rates::of(&nm, v, t - h);
    let (r0, _) = Rates::of(&n0, v, t);
    let (rp, _) = Rates::of(&np, v, t + 1.5 * h);
    // The sector at t on the composed generator.
    let (_, _, blocks) = model();
    let mut g = Mat::zeros(N, N);
    for (k, w) in n0.beats().iter().enumerate() {
        g.add_scaled(C64::cis(-w.value * t), &Mat { rows: N, cols: N, data: n0.generator(k).to_vec() });
    }
    let (be, _) = decompose(&g, &blocks).unwrap();
    let (s, _) = Sector::of(&n0, &be, t).unwrap();
    let (op, work) = s.second_derivative_op(Some(&rm), &r0, Some(&rp)).unwrap();
    assert!(work.0 > 0.0);
    // The exact second derivative in the lab: the slots' amplitudes and phases differentiated by hand.
    let beats = [0.0, 7.0];
    let phase = |k: usize| C64::cis(-beats[k] * t);
    let rate = |k: usize| C64::new(0.0, -beats[k]);
    // Channels: L = Σ e(L0 + τL1); L̇ = Σ e(rate·L + L1); L̈ = Σ e(rate²·L + 2·rate·L1).
    let (mut ls, mut lds, mut ldds) = (Vec::new(), Vec::new(), Vec::new());
    // Per slot: Γ_k, Γ̇_k, Γ̈_k from the components' products (slot 0: k′ = k″; slot 1: (0, 1)).
    let mut gam = [[Mat::zeros(N, N), Mat::zeros(N, N), Mat::zeros(N, N)], [Mat::zeros(N, N), Mat::zeros(N, N), Mat::zeros(N, N)]];
    for parts in &p.l {
        let (mut l, mut ld, mut ldd) = (Mat::zeros(N, N), Mat::zeros(N, N), Mat::zeros(N, N));
        for (slot, l0, l1) in parts {
            let mut value = l0.clone();
            value.add_scaled(C64::real(t), l1);
            l.add_scaled(phase(*slot), &value);
            let mut d = l1.clone();
            d.add_scaled(rate(*slot), &value);
            ld.add_scaled(phase(*slot), &d);
            let mut dd = value.clone();
            for z in dd.data.iter_mut() {
                *z = *z * rate(*slot) * rate(*slot);
            }
            dd.add_scaled(rate(*slot).scale(2.0), l1);
            ldd.add_scaled(phase(*slot), &dd);
        }
        for (ka, (sa, a0, a1)) in parts.iter().enumerate() {
            for (kb, (sb, b0, b1)) in parts.iter().enumerate() {
                let slot = match (sa, sb) {
                    (x, y) if x == y => 0,
                    (0, 1) => 1,
                    _ => continue,
                };
                let _ = (ka, kb);
                let mut a = a0.clone();
                a.add_scaled(C64::real(t), a1);
                let mut b = b0.clone();
                b.add_scaled(C64::real(t), b1);
                let (p00, _) = Mat::adjoint_mul(&a, &b);
                let (p10, _) = Mat::adjoint_mul(a1, &b);
                let (p01, _) = Mat::adjoint_mul(&a, b1);
                let (p11, _) = Mat::adjoint_mul(a1, b1);
                gam[slot][0].add_scaled(C64::ONE, &p00);
                gam[slot][1].add_scaled(C64::ONE, &p10);
                gam[slot][1].add_scaled(C64::ONE, &p01);
                gam[slot][2].add_scaled(C64::real(2.0), &p11);
            }
        }
        ls.push(l);
        lds.push(ld);
        ldds.push(ldd);
    }
    let half = c(0.0, -0.5);
    let mut gdd = Mat::zeros(N, N);
    for k in 0..2 {
        let mut gk = at(&p.h[k], t);
        gk.add_scaled(half, &gam[k][0]);
        let mut gkd = p.h[k][1].clone();
        gkd.add_scaled(C64::real(2.0 * t), &p.h[k][2]);
        gkd.add_scaled(half, &gam[k][1]);
        let mut gkdd = p.h[k][2].clone();
        for z in gkdd.data.iter_mut() {
            *z = z.scale(2.0);
        }
        gkdd.add_scaled(half, &gam[k][2]);
        let mut x = gk;
        for z in x.data.iter_mut() {
            *z = *z * rate(k) * rate(k);
        }
        x.add_scaled(rate(k).scale(2.0), &gkd);
        x.add_scaled(C64::ONE, &gkdd);
        gdd.add_scaled(phase(k), &x);
    }
    let mut draw = Draw(53);
    let rho = in_sector(&s, &mut draw);
    let (sigma, _) = s.embed(&rho);
    let (gr, _) = Mat::mul(&gdd, &rho);
    let (rg, _) = Mat::mul(&rho, &gdd.adjoint());
    let mut want = Mat::zeros(N, N);
    want.add_scaled(c(0.0, -1.0), &gr);
    want.add_scaled(c(0.0, 1.0), &rg);
    for ((l, ld), ldd) in ls.iter().zip(&lds).zip(&ldds) {
        for (x, y, w) in [(ldd, l, 1.0), (ld, ld, 2.0), (l, ldd, 1.0)] {
            let (xr, _) = Mat::mul(x, &rho);
            let (xry, _) = Mat::mul(&xr, &y.adjoint());
            want.add_scaled(C64::real(w), &xry);
        }
    }
    let (want, _) = s.embed(&want);
    let column = Mat { rows: s.dimension, cols: 1, data: sigma };
    let (got, _) = op.apply(&s, &column);
    let err = largest(&minus(&got.data, &want));
    eprintln!("L̈ against the exact: {err:.3e} of {:.3e}", largest(&want));
    assert!(err <= 1e-12 * largest(&want).max(1.0), "L̈: {err:e}");
}

#[test]
#[ignore = "measure: the PGC3D_1ms request's 32-state node -- the reference node's parts in maps (run by name, --nocapture)"]
fn measure_pgc3d_node() {
    use std::time::Instant;
    let line: serde_json::Value = serde_json::from_str(include_str!("../../../motion/refs/requests/PGC3D_1ms.json")).unwrap();
    let request = motion_atom::Request::from_native(&line).expect("PGC3D_1ms");
    let (scene, atom, tweezer, _) = crate::fold::tests::setup_request(request);
    let all = crate::structure::Retained { states: (0..motion_atom::STATES).collect() };
    let (model, _) = crate::Model::build(scene, atom, tweezer, all, None, 1000.0, &|_, _| 10.0).expect("the model");
    let hm = model.scene().hbar_over_mass();
    let v = [0.1, 0.0, 0.0];
    let kappa = [v[0] / hm, 0.0, 0.0];
    let dt = 0.25;
    let mk = |t: f64| model.point_node([0.13 + v[0] * t, -0.07, 0.04], kappa, t, crate::Making::default()).expect("the node");
    let (nm, n0, np) = (mk(-dt), mk(0.0), mk(dt));
    let n = n0.dimension();
    let blocks = model.structure().blocks.clone();
    let states = &model.retained().states;
    let ground: Vec<usize> = blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < motion_atom::GROUND).count()).collect();
    fn best<T>(mut f: impl FnMut() -> T) -> (T, f64) {
        let mut least = f64::INFINITY;
        let mut out = None;
        for _ in 0..20 {
            let t = Instant::now();
            let v = f();
            least = least.min(t.elapsed().as_secs_f64() * 1e3);
            out = Some(v);
        }
        (out.unwrap(), least)
    }
    let nnz: usize = r_count(&n0);
    eprintln!("channel nonzeros: {nnz} over {} channels", n0.channels().len());
    let mut rows: Vec<(&str, f64, f64)> = Vec::new();
    let ((r0, w), ms) = best(|| Rates::of(&n0, v, 0.0));
    rows.push(("F2 Rates", w.0, ms));
    let (rm, _) = Rates::of(&nm, v, -dt);
    let (rp, _) = Rates::of(&np, v, dt);
    let g0 = Mat { rows: n, cols: n, data: n0.generator(0).to_vec() };
    let ((be, w), ms) = best(|| {
        let (mut be, mut w) = decompose(&g0, &blocks).unwrap();
        w += refine_ground(&mut be, &g0, &ground).unwrap();
        (be, w)
    });
    rows.push(("F3 eig + refine", w.0, ms));
    let ((s, w), ms) = best(|| Sector::of(&n0, &be, 0.0).unwrap());
    rows.push(("F4 Sector::of", w.0, ms));
    let ((_, w), ms) = best(|| Sector::spectrum(&n0, &be, 0.0).unwrap());
    rows.push(("F4a Sector::spectrum (the pre-scan's)", w.0, ms));
    // The cut's P: the 34 ground-like places of least |μ| (PGC3D's s, spec 16 §14).
    let mut like: Vec<usize> = (0..s.dimension).filter(|&k| s.ground_like[k]).collect();
    like.sort_by(|&a, &b| s.mu[a].abs().total_cmp(&s.mu[b].abs()));
    let mut p: Vec<usize> = like[..34.min(like.len())].to_vec();
    p.sort_unstable();
    let ((f, w), ms) = best(|| fold_slow(&s, &p).unwrap());
    rows.push(("F5 fold_slow", w.0, ms));
    let ((op1, w), ms) = best(|| s.derivative_op(&r0));
    rows.push(("F6 L̂̇ made", w.0, ms));
    let (sn, q) = (p.len(), f.fast().len());
    let mut graph = Mat::zeros(s.dimension, sn);
    for (j, &k) in p.iter().enumerate() {
        graph[(k, j)] = C64::ONE;
    }
    for (i, &k) in f.fast().iter().enumerate() {
        for j in 0..sn {
            graph[(k, j)] = f.x[(i, j)];
        }
    }
    let ((l1, w), ms) = best(|| op1.apply(&s, &graph));
    rows.push(("F6 one apply", w.0, ms));
    let ((_, w), ms) = best(|| s.second_derivative_op(Some(&rm), &r0, Some(&rp)).unwrap());
    rows.push(("F7 L̂̈ made", w.0, ms));
    let cols: Vec<usize> = (0..sn).collect();
    let (ms_, mq) = (part(&l1, &p, &cols), part(&l1, f.fast(), &cols));
    let (xm, _) = Mat::mul(&f.x, &ms_);
    let mut ric = mq;
    ric.add_scaled(-C64::ONE, &xm);
    let scale = frobenius(&ric.data);
    let ((_, w), ms) = best(|| solve_s(&f, &ric, scale).unwrap());
    rows.push(("one solve of S", w.0, ms));
    let ((_, _, w), ms) = best(|| separated(&f, &[]));
    rows.push(("F9 separated", w.0, ms));
    let ((_, w), ms) = best(|| dual(&f).unwrap());
    rows.push(("dual", w.0, ms));
    let m_unit = 4.0 * ((s.c.rows * q * sn + q * sn * sn) as f64);
    eprintln!("PGC3D node: n {n}, blocks {:?}, channels {}, d {}, r {}, s {sn}, q {q}; M = {:.3e} work", blocks.iter().map(|b| b.len()).collect::<Vec<_>>(), n0.channels().len(), s.dimension, s.c.rows, m_unit);
    for (name, w, ms) in rows {
        eprintln!("  {name}: {:.2} M ({w:.3e}), {ms:.3} ms", w / m_unit);
    }
}

fn r_count(node: &Node) -> usize {
    node.channels().iter().flat_map(|c| c.components.iter()).map(|p| p.value.data.iter().filter(|z| **z != C64::ZERO).count()).sum()
}

#[test]
fn the_refill_by_either_way_is_the_liouvillian() {
    // Dense channels (every ground row full: the outer-product way, checked below) and the model's sparse ones (the
    // bare rows' way), each against the lab Liouvillian.
    let (h, sparse, blocks) = model();
    let mut draw = Draw(61);
    let mut dense_channels = Vec::new();
    for _ in 0..4 {
        let mut l = Mat::zeros(N, N);
        // Every ground row full, the columns those of one block (so Σ L†L keeps the blocks exact).
        for i in 0..8 {
            for &k in &[0usize, 1, 8] {
                l[(i, k)] = c(draw.next(), draw.next()).scale(0.3);
            }
        }
        dense_channels.push(l);
    }
    for channels in [dense_channels, sparse] {
        let g = generator(&h, &channels);
        let (be, _) = decompose(&g, &blocks).unwrap();
        let (s, _) = Sector::build(&g, &channels, &be, 0.0, &[]).unwrap();
        let rho = in_sector(&s, &mut draw);
        let (want, _) = s.embed(&lab(&g, &channels, &rho));
        let (sigma, _) = s.embed(&rho);
        let (got, _) = dense(&s).apply(&sigma);
        assert!(largest(&minus(&got, &want)) <= 1e-11 * largest(&want).max(1.0), "the refill, d {}", s.dimension);
        // Both ways alike.
        let (outer, _) = sector::refill_by(&s.basis, &channels, &channels, Some(true));
        let (bare, _) = sector::refill_by(&s.basis, &channels, &channels, Some(false));
        assert!(largest(&minus(&outer.data, &bare.data)) <= 1e-12 * largest(&outer.data), "the two ways");
    }
}

#[test]
#[ignore = "measure: what motion-core's eig counts on an s × s matrix, s = 34 (run by name, --nocapture)"]
fn measure_eig_count() {
    let s = 34;
    let mut draw = Draw(71);
    let a = draw.mat(s, false);
    let (e, w) = eig(&a).unwrap();
    let (_, wn) = e.right.norm2().unwrap();
    let (lu, wl) = motion_core::Lu::factor(&e.right).unwrap();
    let (_, wi) = lu.inverse();
    let cube = (s * s * s) as f64;
    eprintln!(
        "eig: {:.3e} work = {:.1} s³ COMPLEX; of it one norm2 {:.1} s³, the LU {:.1} s³, the inverse {:.1} s³",
        w.0,
        w.0 / 4.0 / cube,
        wn.0 / 4.0 / cube,
        wl.0 / 4.0 / cube,
        wi.0 / 4.0 / cube
    );
}

/// A channel's values on its pattern as a dense n × n matrix.
fn dense_of(n: usize, at: &[(usize, usize)], vals: &[C64]) -> Mat {
    let mut m = Mat::zeros(n, n);
    for (&(i, k), &z) in at.iter().zip(vals) {
        m[(i, k)] = z;
    }
    m
}

/// The dense reference of `Rates::of` (its form before the channels were taken on their nonzeros): Ġ_lab, L_c and L̇_c
/// as n × n matrices.
fn dense_rates(node: &Node, v: [f64; 3], t: f64) -> (Mat, Vec<Mat>, Vec<Mat>) {
    let n = node.dimension();
    let beats: Vec<f64> = node.beats().iter().map(|b| b.value).collect();
    let phases: Vec<C64> = beats.iter().map(|&w| C64::cis(-w * t)).collect();
    let mut gdot = Mat::zeros(n, n);
    for (k, ph) in phases.iter().enumerate() {
        let rate = C64::new(0.0, -beats[k]);
        for idx in 0..n * n {
            let mut a = C64::ZERO;
            for (i, &vi) in v.iter().enumerate() {
                a = a + node.gradient(i, k)[idx].scale(vi);
            }
            gdot.data[idx] = gdot.data[idx] + (rate * node.generator(k)[idx] + a) * *ph;
        }
    }
    let (mut ls, mut lds) = (Vec::new(), Vec::new());
    for chan in node.channels() {
        let (mut l, mut beat, mut grad) = (Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n));
        for p in &chan.components {
            let (ph, rate) = (phases[p.slot], C64::new(0.0, -beats[p.slot]));
            l.add_scaled(ph, &p.value);
            beat.add_scaled(rate * ph, &p.value);
            for (i, &vi) in v.iter().enumerate() {
                if p.gradient[i].rows == n {
                    grad.add_scaled(ph.scale(vi), &p.gradient[i]);
                }
            }
        }
        let (p1, _) = Mat::adjoint_mul(&grad, &l);
        let (p2, _) = Mat::adjoint_mul(&l, &grad);
        gdot.add_scaled(c(0.0, -0.5), &p1);
        gdot.add_scaled(c(0.0, -0.5), &p2);
        beat.add_scaled(C64::ONE, &grad);
        ls.push(l);
        lds.push(beat);
    }
    (gdot, ls, lds)
}

/// `Rates::of` on the channels' nonzeros against the dense reference, element by element to round-off, on a node with
/// beats and gradients; L and L̇ on one pattern.
#[test]
fn sparse_rates_are_the_dense_ones() {
    for (t, v) in [(0.3, [0.3, -0.2, 0.5]), (0.0, [0.0, 0.0, 1.0])] {
        let node = node(t);
        let (rates, work) = Rates::of(&node, v, t);
        assert!(work.0 > 0.0);
        let (gdot, ls, lds) = dense_rates(&node, v, t);
        let scale = largest(&gdot.data).max(1.0);
        assert!(largest(&minus(&rates.gdot.data, &gdot.data)) <= 1e-13 * scale, "t {t}: Ġ_lab");
        assert_eq!(rates.channels.len(), ls.len());
        for (ch, (l, ld)) in rates.channels.iter().zip(ls.iter().zip(&lds)) {
            assert_eq!(ch.l.len(), ch.at.len());
            assert_eq!(ch.ldot.len(), ch.at.len());
            assert!(ch.at.windows(2).all(|w| w[0] < w[1]), "the pattern row-major ascending");
            let (gl, gld) = (dense_of(N, &ch.at, &ch.l), dense_of(N, &ch.at, &ch.ldot));
            assert!(largest(&minus(&gl.data, &l.data)) <= 1e-14 * largest(&l.data).max(1.0), "t {t}: L_c");
            assert!(largest(&minus(&gld.data, &ld.data)) <= 1e-14 * largest(&ld.data).max(1.0), "t {t}: L̇_c");
        }
    }
}

/// `Rates::adjoint` on the channels' nonzeros against the dense i(Ġ†O − OĠ) + Σ_c(L̇_c†OL_c + L_c†OL̇_c), element by
/// element to round-off; its count below the dense 4n³ per channel.
#[test]
fn sparse_adjoint_is_the_dense_one() {
    let t = 0.3;
    let v = [0.3, -0.2, 0.5];
    let node = node(t);
    let (rates, _) = Rates::of(&node, v, t);
    let (gdot, ls, lds) = dense_rates(&node, v, t);
    let mut draw = Draw(29);
    let o = draw.mat(N, false);
    let (got, work) = rates.adjoint(&o);
    let mut want = Mat::zeros(N, N);
    let (go, _) = Mat::adjoint_mul(&gdot, &o);
    let (og, _) = Mat::mul(&o, &gdot);
    want.add_scaled(C64::I, &go);
    want.add_scaled(-C64::I, &og);
    for (l, ld) in ls.iter().zip(&lds) {
        let (ol, _) = Mat::mul(&o, l);
        let (old, _) = Mat::mul(&o, ld);
        let (a, _) = Mat::adjoint_mul(ld, &ol);
        let (b, _) = Mat::adjoint_mul(l, &old);
        want.add_scaled(C64::ONE, &a);
        want.add_scaled(C64::ONE, &b);
    }
    assert!(largest(&minus(&got.data, &want.data)) <= 1e-13 * largest(&want.data).max(1.0), "𝓛̇†O");
    let dense_count = (2 + 4 * ls.len()) as f64 * COMPLEX * (N * N * N) as f64;
    assert!(work.0 < dense_count, "{} against the dense {dense_count}", work.0);
}

/// C on the channels' nonzeros against the dense refill (both of its ways), element by element to round-off: the
/// sector's C (dense channels and the model's sparse ones), L̂̇'s Ċ and L̂̈'s C̈ (the latter against the dense refill
/// of the same L̈, L̇, L).
#[test]
fn sparse_c_is_the_dense_refill() {
    let (h, sparse, blocks) = model();
    let mut draw = Draw(61);
    let mut dense_channels = Vec::new();
    for _ in 0..4 {
        let mut l = Mat::zeros(N, N);
        for i in 0..8 {
            for &k in &[0usize, 1, 8] {
                l[(i, k)] = c(draw.next(), draw.next()).scale(0.3);
            }
        }
        dense_channels.push(l);
    }
    for channels in [dense_channels, sparse] {
        let g = generator(&h, &channels);
        let (be, _) = decompose(&g, &blocks).unwrap();
        let (s, _) = Sector::build(&g, &channels, &be, 0.0, &[]).unwrap();
        for way in [Some(true), Some(false)] {
            let (want, _) = sector::refill_by(&s.basis, &channels, &channels, way);
            assert!(largest(&minus(&s.c.data, &want.data)) <= 1e-13 * largest(&want.data), "C, d {}", s.dimension);
        }
    }
    // Ċ on a node with beats: [L̇, L]·[L, L̇]† densely.
    let t = 0.3;
    let v = [0.3, -0.2, 0.5];
    let node = node(t);
    let (_, _, blocks) = model();
    let (g, _) = composed(&node, t, 0.0, [0.0; 3]);
    let (be, _) = decompose(&g, &blocks).unwrap();
    let (s, _) = Sector::of(&node, &be, t).unwrap();
    let (rates, _) = Rates::of(&node, v, t);
    let (op, _) = s.derivative_op(&rates);
    let l: Vec<Mat> = rates.channels.iter().map(|ch| dense_of(N, &ch.at, &ch.l)).collect();
    let ld: Vec<Mat> = rates.channels.iter().map(|ch| dense_of(N, &ch.at, &ch.ldot)).collect();
    let left: Vec<Mat> = ld.iter().chain(&l).cloned().collect();
    let right: Vec<Mat> = l.iter().chain(&ld).cloned().collect();
    let (want, _) = sector::refill_dense(&s.basis, &left, &right);
    assert!(largest(&minus(&op.c.data, &want.data)) <= 1e-13 * largest(&want.data).max(1.0), "Ċ");
    // The sector's own C against the dense refill of the composed channels.
    let (want, _) = sector::refill_dense(&s.basis, &l, &l);
    assert!(largest(&minus(&s.c.data, &want.data)) <= 1e-13 * largest(&want.data).max(1.0), "C of the node");
}

/// `fast_noise` is its three public parts: `functional` per probe, `fast_noise_places`, `operator` per axis -- the same
/// numbers bit for bit and the same work.
#[test]
fn fast_noise_is_its_three_parts() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, du) = folded(&s, &p);
    let mut draw = Draw(3);
    let probes = [draw.mat(N, true), draw.mat(N, true), draw.mat(N, true)];
    let (k, work) = fast_noise(&f, &du, &fast_solve(&f, &du).unwrap().0, &probes);
    let mut total = Work::default();
    let mut fs: [Vec<C64>; 3] = Default::default();
    for (slot, probe) in fs.iter_mut().zip(&probes) {
        let (v, w) = functional(&f, probe);
        total += w;
        *slot = v;
        let (want, _) = s.functional(probe);
        assert_eq!(*slot, want, "functional is the sector's");
    }
    let (places, w) = fast_noise_places(&f, &du, &fast_solve(&f, &du).unwrap().0, &fs);
    total += w;
    for (a, kv) in places.iter().enumerate() {
        let (h, w) = operator(&f, kv);
        total += w;
        assert_eq!(h.0.data, k[a].0.data, "axis {a}");
    }
    assert_eq!(total.0, work.0);
}

/// The fast coordinate's two forms (AUDIT2_FINAL E12), k_Q = (I − XY)⁻ᵀw by the q-dimensional factor and
/// w + Yᵀ(I − YX)⁻ᵀXᵀw by the s-dimensional one, are one quantity: they agree to the rounding of the larger.
#[test]
fn the_fast_coordinate_s_two_forms_agree() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, du) = folded(&s, &p);
    let mut draw = Draw(5);
    let fs: [Vec<C64>; 3] = std::array::from_fn(|_| (0..f.dimension).map(|_| c(draw.next(), draw.next())).collect());
    let (by_q, _) = fast_noise_places(&f, &du, &fast_solve_by(&f, &du, true).unwrap().0, &fs);
    let (by_s, _) = fast_noise_places(&f, &du, &fast_solve_by(&f, &du, false).unwrap().0, &fs);
    let size = by_s.iter().flatten().map(|c| c.abs()).fold(0.0, f64::max);
    let apart = by_q.iter().flatten().zip(by_s.iter().flatten()).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max);
    eprintln!("q {} s {}: apart {apart:.3e} of {size:.3e}", f.x.rows, f.x.cols);
    assert!(apart <= 1e-12 * size, "{apart:e} of {size:e}");
}

/// `Sector::of_generator` (AUDIT2_FINAL D13) on the node's own generator at t is `Sector::of`, bit for bit: the
/// step's K_f at rest (no Doppler diagonal) is what it was.
#[test]
fn of_generator_is_of_on_the_node_s_own_generator() {
    let t = 0.3;
    let node = node(t);
    let (_, _, blocks) = model();
    let (g, _) = composed(&node, t, 0.0, [0.0; 3]);
    let (mut be, _) = decompose(&g, &blocks).unwrap();
    let n_g: Vec<usize> = blocks.iter().map(|b| ground_locals(b).len()).collect();
    refine_ground(&mut be, &g, &n_g).unwrap();
    let (s, w) = Sector::of(&node, &be, t).unwrap();
    let (own, _) = generator_at(&node, t);
    let (s2, w2) = Sector::of_generator(&node, &own, &be, t).unwrap();
    assert_eq!((&s.mu, &s.c.data, &s.ground_like), (&s2.mu, &s2.c.data, &s2.ground_like));
    assert!(w2.0 < w.0);
}
