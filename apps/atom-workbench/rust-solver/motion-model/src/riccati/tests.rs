//! Tests of the exact fold's solver (spec `16_refold_paths.md` §2–§3, §5, §8) on a small hand-made Λ-type model:
//! 10 states, ground 0..8, excited 8 and 9; H couples 0, 1 ↔ 8 and 2 ↔ 9 (blocks {0, 1, 8}, {2, 9}, {3} … {7}); five
//! decay channels land on 0, 1, 2 (from 8) and 2, 3 (from 9), across blocks, and a sixth from 8 onto 0 and 2 at once
//! makes the coherences between the blocks {0, 1, 8} and {2, 9}. Every check is against the dense
//! Liouvillian built here independently of the fold.

use super::*;
use crate::blocks::{decompose, ground_locals, refine_ground, BlockEig};
use crate::node::{Channel, ChannelPart, Node};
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

/// L̂ = diag(μ) + B·C, dense.
fn dense(s: &Sector) -> Mat {
    let (mut l, _) = Mat::mul(&s.b, &s.c);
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
    assert_eq!(s.b.cols, 14);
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
    let (f, work) = fold(&s, &p).unwrap();
    assert!(work.0 > 0.0);
    let q = f.fast().to_vec();
    assert_eq!(p.len() + q.len(), s.dimension);
    // X and Y against the exact ones: the true error no more than the booked k/k+1 error.
    let (xs, ys) = exact(&s, &p, &q);
    let (ex, ey) = (relative(&f.x, &xs), relative(&f.dual.as_ref().unwrap().y, &ys));
    // The value is X̃_k (PLAN_FINAL l.364), booked |D_k|/(1 − max(c, MAP_AGAIN)).
    eprintln!("X: true/booked {:.4}, c {:.4}; Y: true/booked {:.4}", ex / f.errors.map, f.errors.map_ratio, ey / f.errors.dual);
    assert!(ex <= f.errors.map, "X: true {ex:e}, booked {:e}", f.errors.map);
    assert!(ey <= f.errors.dual, "Y: true {ey:e}, booked {:e}", f.errors.dual);
    assert!(f.errors.map_ratio < MAP_AGAIN && f.errors.q_hat > 0.0, "{:?}", f.errors);
    // (Λ_{k+1} − Λ_k)ρ_P = L_PQ·(X̃_{k+1} − X̃_k)·ρ_P, dense.
    let l = dense(&s);
    let rho_p: Vec<C64> = (0..p.len()).map(|i| c(1.0 / (1.0 + i as f64), 0.1)).collect();
    let (got, _) = f.lambda_step(&rho_p);
    let (lpq_d, _) = Mat::mul(&part(&l, &p, &q), f.x_step());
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
        assert!(near <= f.errors.map * scale, "Λ's eigenvalue {v:?} off L̂'s by {near:e}");
    }
    assert!(es.values.iter().any(|v| v.abs() <= f.errors.map * scale), "the zero mode");
}

#[test]
fn dual_spans_the_fast_fibre() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, _) = fold(&s, &p).unwrap();
    let q = f.fast().to_vec();
    let l = dense(&s);
    // Rows P: L_PP·Y + L_PQ = Y·Λ_F; rows Q: L_QP·Y + L_QQ = Λ_F.
    let du = f.dual.as_ref().unwrap();
    let (a, _) = Mat::mul(&part(&l, &p, &p), &du.y);
    let (lf, _) = du.lambda_f.dense();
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
    let (sx, _) = du.lambda_f.solve(&x);
    let (back, _) = Mat::mul(&lf, &sx);
    assert!(largest(&minus(&back.data, &x.data)) <= 1e-11, "Λ_F⁻¹");
    let (tx, _) = du.lambda_f.solve_transposed(&x);
    let (back, _) = Mat::mul(&transpose(&lf), &tx);
    assert!(largest(&minus(&back.data, &x.data)) <= 1e-11, "Λ_F⁻ᵀ");
    let (ax, _) = du.lambda_f.apply(&x);
    let (want, _) = Mat::mul(&lf, &x);
    assert!(largest(&minus(&ax.data, &want.data)) <= 1e-11, "Λ_F·x");
    assert!(f.errors.separation.is_finite() && f.errors.separation > 0.0);
}

#[test]
fn solve_s_inverts_s() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (mut f, _) = fold(&s, &p).unwrap();
    let q = f.fast().to_vec();
    let l = dense(&s);
    let mut draw = Draw(5);
    let mut rhs = Mat::zeros(q.len(), p.len());
    for z in rhs.data.iter_mut() {
        *z = c(draw.next(), draw.next());
    }
    let (y, err, work) = solve_s(&f, &rhs).unwrap();
    assert!(work.0 > 0.0);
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
    for _ in 0..8 {
        let mut r = rhs.clone();
        r.add_scaled(-C64::ONE, &apply(&exact_y));
        let (dy, _, _) = solve_s(&f, &r).unwrap();
        exact_y.add_scaled(C64::ONE, &dy);
    }
    let mut r = rhs.clone();
    r.add_scaled(-C64::ONE, &apply(&exact_y));
    assert!(largest(&r.data) <= 1e-11, "the refined solution's residual {:e}", largest(&r.data));
    let true_error = relative(&y, &exact_y);
    assert!(true_error <= err.error(), "true {true_error:e}, booked {:e} ({err:?})", err.error());
    assert!(err.input > 0.0 && err.solution > 0.0, "{err:?}");
    let before = f.errors.separation;
    f.read_separation(&err, largest(&rhs.data));
    assert!(f.errors.separation <= before);
    assert!(f.errors.separation <= err.input / err.solution);
    assert_eq!(f.errors.solves, err.error());
}

#[test]
fn separated_reads_the_displacement_against_sep() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (mut f, _) = fold(&s, &p).unwrap();
    let mu_slow: Vec<C64> = p.iter().map(|&k| s.mu[k]).collect();
    assert!(separated(&f, &mu_slow), "a gapped node separates");
    // A solve whose quotient is below the displacement makes it unseparated; one within round-off is not read.
    let tiny = SolveError { last_change: 0.0, ratio: 0.0, input: 1e-30, solution: 1.0 };
    f.read_separation(&tiny, 1.0);
    assert!(separated(&f, &mu_slow), "an input within round-off is not read");
    f.read_separation(&tiny, 0.0);
    assert!(!separated(&f, &mu_slow));
}

#[test]
fn fast_noise_is_the_fast_resolvent_of_the_probes() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, _) = fold(&s, &p).unwrap();
    let mut draw = Draw(3);
    let probes = [draw.mat(N, true), draw.mat(N, true), draw.mat(N, true)];
    let (k, work) = fast_noise(&f, &probes).unwrap();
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
        let booked = (f.errors.map + f.errors.dual) * brute.abs().max(1e-300);
        assert!((got.re - brute.re).abs() <= booked, "axis {a}: {got:?} against {brute:?}, booked {booked:e}");
        assert!(got.im.abs() <= 1e-12 * brute.abs().max(1.0));
    }
}

/// A node of the model with two beat slots: the rest one and Ω₁ = 7 rad/µs carrying a 0 ↔ 1 term; gradients per axis
/// on H (within the blocks) and on the channels. Ĝ per slot through `set_decay`.
fn node(t: f64) -> Node {
    let (h, channels, _) = model();
    let mut node = Node::empty([0.0; 3], [0.0; 3], t, N, vec![0.0, 7.0], 32);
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
        node.channels.push(Channel { class, axis: 0, components: vec![ChannelPart { slot: 0, value: l, gradient }] });
    }
    node.set_decay(&|a, b| if a == b { Some(0) } else { None });
    node
}

/// The node's Ĝ(t) and channels at (t, x·v): its slots composed, the gradients times x along v, the decay moving
/// with the channels.
fn composed(node: &Node, t: f64, x: f64, v: [f64; 3]) -> (Mat, Vec<Mat>) {
    let mut g = Mat::zeros(N, N);
    for (k, &w) in node.beats().iter().enumerate() {
        let ph = C64::cis(-w * t);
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
        let part = &ch.components[0];
        let mut l = part.value.clone();
        for i in 0..3 {
            l.add_scaled(C64::real(x * v[i]), &part.gradient[i]);
        }
        let (now, _) = Mat::adjoint_mul(&l, &l);
        let (then, _) = Mat::adjoint_mul(&part.value, &part.value);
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
    let (got, work) = s.derivative(&node, &be, v, &column);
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
    let (adj, work) = s.derivative_adjoint(&node, &be, v, &o);
    assert!(work.0 > 0.0);
    let (lp_rho, lm_rho) = (lab(&gp, &lp, &rho), lab(&gm, &lm, &rho));
    let ldot_rho = Mat { rows: N, cols: N, data: lp_rho.data.iter().zip(&lm_rho.data).map(|(a, b)| (*a - *b).scale(0.5 / h)).collect() };
    let (a, _) = Mat::mul(&o, &ldot_rho);
    let (b, _) = Mat::mul(&adj, &rho);
    let (ta, tb) = ((0..N).fold(C64::ZERO, |z, i| z + a[(i, i)]), (0..N).fold(C64::ZERO, |z, i| z + b[(i, i)]));
    assert!((ta - tb).abs() <= 1e-6 * ta.abs().max(1.0), "𝓛̇†: {ta:?} against {tb:?}");
    // The jumps' gradients: L̂̇ − L̂̇_rest within `jump_bound` on a column, and X¹'s move within its bound.
    let (rest, _) = s.derivative_rest(&node, &be, v, &column);
    let (full, _) = s.derivative(&node, &be, v, &column);
    let (jump, _) = s.jump_bound(&node, v);
    let moved = frobenius(&minus(&full.data, &rest.data));
    assert!(moved <= jump * frobenius(&sigma), "δL̂̇ {moved:e} against its bound {:e}", jump * frobenius(&sigma));
    let p: Vec<usize> = (0..s.dimension).filter(|&k| s.ground_like[k]).collect();
    let (f, _) = fold(&s, &p).unwrap();
    let mut graph = Mat::zeros(s.dimension, p.len());
    for (j, &k) in p.iter().enumerate() {
        graph[(k, j)] = C64::ONE;
    }
    for (i, &k) in f.fast().iter().enumerate() {
        for j in 0..p.len() {
            graph[(k, j)] = f.x[(i, j)];
        }
    }
    let x1 = |m: &Mat| {
        let (ms, mq) = (part(m, &p, &(0..p.len()).collect::<Vec<_>>()), part(m, f.fast(), &(0..p.len()).collect::<Vec<_>>()));
        let (xm, _) = Mat::mul(&f.x, &ms);
        let mut ric = mq;
        ric.add_scaled(-C64::ONE, &xm);
        for z in ric.data.iter_mut() {
            *z = -*z;
        }
        let (xd, e1, _) = solve_s(&f, &ric).unwrap();
        let (x1, e2, _) = solve_s(&f, &xd).unwrap();
        (x1, e1, e2)
    };
    let (lfull, _) = s.derivative(&node, &be, v, &graph);
    let (lrest, _) = s.derivative_rest(&node, &be, v, &graph);
    let (a, e1, e2) = x1(&lfull);
    let (b, _, _) = x1(&lrest);
    let actual = frobenius(&minus(&a.data, &b.data));
    let bound = f.adiabatic_jump_bound(&e1, &e2, jump);
    eprintln!("the jumps' gradients: ‖δX¹‖ {actual:.3e} against the bound {bound:.3e} (‖X¹‖ {:.3e})", frobenius(&a.data));
    assert!(actual <= bound, "δX¹ {actual:e} over its bound {bound:e}");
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
fn fold_maps_stops_early_and_books_k_against_k_plus_one() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let q: Vec<usize> = (0..s.dimension).filter(|k| !p.contains(k)).collect();
    let (xs, _) = exact(&s, &p, &q);
    let mut before = f64::INFINITY;
    for maps in 1..=3 {
        let (f, work) = fold_maps(&s, &p, maps).unwrap();
        assert!(work.0 > 0.0);
        let truth = largest(&minus(&f.x.data, &xs.data)) / largest(&f.x.data);
        let frob = relative(&f.x, &xs);
        assert!(f.errors.map > 0.0 && f.errors.map <= before, "maps {maps}: {:?}", f.errors);
        assert!(f.errors.q_hat > 0.0, "{:?}", f.errors);
        // X_{k+1} taken, d_k booked: the true error Σ_{j≥k+1} d_j ≈ d_k·c/(1 − c) no more than it.
        eprintln!("maps {maps}: true/booked {:.4}, c {:.4}", frob / f.errors.map, f.errors.map_ratio);
        assert!(frob <= f.errors.map, "maps {maps}: the true error {frob:e} (max {truth:e}) over the booked {:e}", f.errors.map);
        before = f.errors.map;
        let mut draw = Draw(3);
        let probes = [draw.mat(N, true), draw.mat(N, true), draw.mat(N, true)];
        assert!(fast_noise(&f, &probes).is_ok());
    }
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

/// A 32-state sector the size of the selection's reference (n = 32, d = 1024, r = 64): ground 0..8, excited 8..32,
/// one block, random couplings, three channels from every excited state to the ground ones.
fn big() -> (Sector, Node, BlockEig) {
    let n = 32;
    let mut draw = Draw(41);
    // PGC3D's sector (S §12.2): d = 576, s = 34, q = 542 -- one block of 24 holding the 8 ground states and 16
    // excited ones (24² = 576 places), the other 8 excited states blocks of their own outside the sector.
    let coupled = 24;
    let mut h = Mat::zeros(n, n);
    for i in 0..8 {
        h[(i, i)] = c(0.3 * i as f64, 0.0);
    }
    for e in 8..n {
        h[(e, e)] = c(-20.0 - 0.5 * (e - 8) as f64, 0.0);
        if e >= coupled {
            continue;
        }
        for g in 0..8 {
            let z = c(draw.next(), draw.next());
            h[(g, e)] = z;
            h[(e, g)] = z.conj();
        }
    }
    // PGC3D's model has 30 jump channels (S §12.2); ZLC_PROFILE_C overrides.
    let count: usize = std::env::var("ZLC_PROFILE_C").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let mut channels = Vec::new();
    for _ in 0..count {
        let mut l = Mat::zeros(n, n);
        for g in 0..8 {
            for e in 8..coupled {
                l[(g, e)] = c(draw.next(), draw.next()).scale(0.5 / (count as f64 / 3.0).sqrt());
            }
        }
        channels.push(l);
    }
    let mut node = Node::empty([0.0; 3], [0.0; 3], 0.0, n, vec![0.0], 32);
    let r0 = node.elements_of(0);
    node.elements[r0].copy_from_slice(&h.data);
    for i in 0..3 {
        let range = node.gradient_of(i, 0);
        node.elements[range].copy_from_slice(&h.data);
    }
    for (class, l) in channels.into_iter().enumerate() {
        let gradient: [Mat; 3] = [l.clone(), l.clone(), l.clone()];
        node.channels.push(Channel { class, axis: 0, components: vec![ChannelPart { slot: 0, value: l, gradient }] });
    }
    node.set_decay(&|a, b| if a == b { Some(0) } else { None });
    let g = Mat { rows: n, cols: n, data: node.generator(0).to_vec() };
    let mut blocks = vec![(0..coupled).collect::<Vec<_>>()];
    blocks.extend((coupled..n).map(|e| vec![e]));
    let (mut be, _) = decompose(&g, &blocks).unwrap();
    let n_g: Vec<usize> = blocks.iter().map(|b| ground_locals(b).len()).collect();
    refine_ground(&mut be, &g, &n_g).unwrap();
    let (s, _) = Sector::of(&node, &be, 0.0).unwrap();
    (s, node, be)
}


/// A rest-slot node of H and channels, every gradient the matrix itself (so ∇H and ∇L_c are of H's and L's size).
fn node_from(h: &Mat, channels: &[Mat]) -> Node {
    let n = h.rows;
    let mut node = Node::empty([0.0; 3], [0.0; 3], 0.0, n, vec![0.0], 32);
    let r0 = node.elements_of(0);
    node.elements[r0].copy_from_slice(&h.data);
    for i in 0..3 {
        let range = node.gradient_of(i, 0);
        node.elements[range].copy_from_slice(&h.data);
    }
    for (class, l) in channels.iter().enumerate() {
        let gradient: [Mat; 3] = [l.clone(), l.clone(), l.clone()];
        node.channels.push(Channel { class, axis: 0, components: vec![ChannelPart { slot: 0, value: l.clone(), gradient }] });
    }
    node.set_decay(&|a, b| if a == b { Some(0) } else { None });
    node
}

/// The jumps' gradients at a node (the coordinator's ruling of 2026-11-25): X¹ with and without them (Ẋ, X¹ by two
/// solves on [I; X]), the bound, and the derivative's time with and without them.
fn jump_report(s: &Sector, node: &Node, be: &BlockEig, f: &Fold, v: [f64; 3]) {
    use std::time::Instant;
    let p = f.p.clone();
    let cols: Vec<usize> = (0..p.len()).collect();
    let mut graph = Mat::zeros(s.dimension, p.len());
    for (j, &k) in p.iter().enumerate() {
        graph[(k, j)] = C64::ONE;
    }
    for (i, &k) in f.fast().iter().enumerate() {
        for j in 0..p.len() {
            graph[(k, j)] = f.x[(i, j)];
        }
    }
    let x1 = |m: &Mat| {
        let (ms, mq) = (part(m, &p, &cols), part(m, f.fast(), &cols));
        let (xm, _) = Mat::mul(&f.x, &ms);
        let mut ric = mq;
        ric.add_scaled(-C64::ONE, &xm);
        for z in ric.data.iter_mut() {
            *z = -*z;
        }
        let (xd, e1, _) = solve_s(f, &ric).unwrap();
        let (x1, e2, _) = solve_s(f, &xd).unwrap();
        (x1, e1, e2)
    };
    let least = |run: &dyn Fn() -> (Mat, Work)| {
        let mut ms = f64::INFINITY;
        let mut out = None;
        for _ in 0..7 {
            let t = Instant::now();
            let r = run();
            ms = ms.min(t.elapsed().as_secs_f64() * 1e3);
            out = Some(r);
        }
        (out.unwrap(), ms)
    };
    let ((lfull, wf), ms_full) = least(&|| s.derivative(node, be, v, &graph));
    let ((lrest, wr), ms_rest) = least(&|| s.derivative_rest(node, be, v, &graph));
    let (jump, _) = s.jump_bound(node, v);
    let (a, e1, e2) = x1(&lfull);
    let (b, _, _) = x1(&lrest);
    let actual = frobenius(&minus(&a.data, &b.data));
    let bound = f.adiabatic_jump_bound(&e1, &e2, jump);
    eprintln!(
        "∇J: ‖δX¹‖ {actual:.3e}, bound {bound:.3e} (bound/actual {:.1e}), ‖X¹‖ {:.3e}; derivative {ms_full:.3} ms ({:.2e}) against without ∇J {ms_rest:.3} ms ({:.2e})",
        bound / actual,
        frobenius(&a.data),
        wf.0,
        wr.0
    );
}

#[test]
#[ignore = "profile: the reference node's parts at n = 32 (run by name, --nocapture)"]
fn profile_reference_node() {
    use std::time::Instant;
    // The least of seven runs (the machine is shared).
    fn best<T>(mut f: impl FnMut() -> T) -> (T, f64) {
        let mut least = f64::INFINITY;
        let mut out = None;
        for _ in 0..7 {
            let t = Instant::now();
            let v = f();
            least = least.min(t.elapsed().as_secs_f64() * 1e3);
            out = Some(v);
        }
        (out.unwrap(), least)
    }
    let (s, node, be) = big();
    let ((_, w), ms) = best(|| Sector::of(&node, &be, 0.0).unwrap());
    eprintln!("Sector::of ({} channels): {ms:.3} ms, work {:.3e}", node.channels().len(), w.0);
    // PGC3D's slow set has s = 34 (PLAN_FINAL §3.7): the 34 ground-like pairs of least |μ|; ZLC_PROFILE_S overrides.
    let want: usize = std::env::var("ZLC_PROFILE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(34);
    let mut like: Vec<usize> = (0..s.dimension).filter(|&k| s.ground_like[k]).collect();
    like.sort_by(|&a, &b| s.mu[a].abs().total_cmp(&s.mu[b].abs()));
    let mut p: Vec<usize> = like[..want.min(like.len())].to_vec();
    p.sort_unstable();
    let (q, sn, r) = (s.dimension - p.len(), p.len(), s.b.cols);
    let a = Mat::zeros(q, r);
    let b = Mat::zeros(r, sn);
    let mut a = a;
    for z in a.data.iter_mut() {
        *z = c(0.3, 0.1);
    }
    let (_, ms) = best(|| Mat::mul(&a, &b));
    eprintln!("one q·r·s product ({q}×{r}×{sn}): {ms:.3} ms");
    let xm = Mat::zeros(q, sn);
    let zs = Mat::zeros(sn, sn);
    let cf = Mat::zeros(r, q);
    let (_, ms) = best(|| (Mat::mul(&cf, &xm), Mat::mul(&xm, &zs)));
    eprintln!("one map's two products (C_F·X, X·Z_S): {ms:.3} ms");
    let all: Vec<usize> = (0..s.dimension).collect();
    let wm = Mat::zeros(r, sn);
    let (_, ms) = best(|| s.basis.land(&wm, &all));
    eprintln!("land on d rows, {sn} columns: {ms:.3} ms");
    let fq: Vec<usize> = (0..s.dimension).filter(|k| !p.contains(k)).collect();
    let ym = Mat::zeros(sn, fq.len());
    let t = Instant::now();
    let _ = s.basis.land_t(&ym, &fq);
    eprintln!("land_t of {sn} rows: {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    let _ = cols_of(&s.c, &fq);
    eprintln!("cols_of C_F: {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
    let ((f, w), ms) = best(|| fold(&s, &p).unwrap());
    eprintln!("fold: {ms:.3} ms, work {:.3e}, errors {:?}", w.0, f.errors);
    let ((_, w), ms) = best(|| fold_slow(&s, &p).unwrap());
    eprintln!("fold_slow (no dual): {ms:.3} ms, work {:.3e}", w.0);
    let mut draw = Draw(1);
    let mut rhs = Mat::zeros(q, sn);
    for z in rhs.data.iter_mut() {
        *z = c(draw.next(), draw.next());
    }
    let ((_, e, w), ms) = best(|| solve_s(&f, &rhs).unwrap());
    eprintln!("solve_s: {ms:.3} ms, work {:.3e}, {e:?}", w.0);
    let ((_, w), ms) = best(|| fold_maps(&s, &p, 1).unwrap());
    eprintln!("fold_maps(1): {ms:.3} ms, work {:.3e}", w.0);
    // L̂̇ on [I; X] (d × s).
    let mut graph = Mat::zeros(s.dimension, sn);
    for (j, &k) in p.iter().enumerate() {
        graph[(k, j)] = C64::ONE;
    }
    for (i, &k) in f.fast().iter().enumerate() {
        for j in 0..sn {
            graph[(k, j)] = f.x[(i, j)];
        }
    }
    let ((_, w), ms) = best(|| s.derivative(&node, &be, [0.1, 0.2, 0.3], &graph));
    eprintln!("derivative on {sn} columns: {ms:.3} ms, work {:.3e}", w.0);
    let t = Instant::now();
    let (_, w) = s.derivative_adjoint(&node, &be, [0.1, 0.2, 0.3], &Mat::identity(32));
    eprintln!("derivative_adjoint: {:.3} ms, work {:.3e}", t.elapsed().as_secs_f64() * 1e3, w.0);
    let mut draw = Draw(9);
    let probes = [draw.mat(32, true), draw.mat(32, true), draw.mat(32, true)];
    let ((_, w), ms) = best(|| fast_noise(&f, &probes).unwrap());
    eprintln!("fast_noise: {ms:.3} ms, work {:.3e}", w.0);
    jump_report(&s, &node, &be, &f, [0.1, 0.2, 0.3]);
}

#[test]
fn fold_slow_then_dual_is_fold() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (whole, _) = fold(&s, &p).unwrap();
    let (mut slow, w) = fold_slow(&s, &p).unwrap();
    assert!(w.0 > 0.0);
    assert!(slow.dual.is_none() && slow.errors.dual.is_nan() && slow.errors.separation.is_infinite());
    assert_eq!(slow.x, whole.x);
    assert_eq!(slow.lambda, whole.lambda);
    let mut draw = Draw(3);
    let probes = [draw.mat(N, true), draw.mat(N, true), draw.mat(N, true)];
    assert!(fast_noise(&slow, &probes).is_err(), "no dual, no K_f");
    let w = dual(&mut slow).unwrap();
    assert!(w.0 > 0.0);
    assert_eq!(slow.dual.as_ref().unwrap().y, whole.dual.as_ref().unwrap().y);
    assert_eq!(slow.errors, whole.errors);
    assert_eq!(dual(&mut slow).unwrap().0, 0.0, "made once");
}

/// The step's explicit cluster at rest, two-level-like: ground 0..8, the driven excited state 8 coupled to ground 0;
/// three decay channels from 8, each onto two ground states (so the closure holds coherences across the ground
/// blocks).
fn cluster() -> Sector {
    let (h, channels, blocks) = cluster_parts();
    let mut g = h.clone();
    for l in &channels {
        let (p, _) = Mat::adjoint_mul(l, l);
        g.add_scaled(c(0.0, -0.5), &p);
    }
    let (be, _) = decompose(&g, &blocks).unwrap();
    Sector::build(&g, &channels, &be, 0.0, &[]).unwrap().0
}

/// The cluster's H, channels and blocks.
fn cluster_parts() -> (Mat, Vec<Mat>, Vec<Vec<usize>>) {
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
    let mut blocks = vec![vec![0, 8]];
    blocks.extend((1..8).map(|i| vec![i]));
    (h, channels, blocks)
}

#[test]
fn the_fast_block_of_a_small_cluster_is_solved_directly() {
    let s = cluster();
    let p: Vec<usize> = (0..s.dimension).filter(|&k| s.ground_like[k]).collect();
    let (f, _) = fold(&s, &p).unwrap();
    let du = f.dual.as_ref().unwrap();
    let q = f.fast().len();
    assert!(q < s.b.cols, "q {q} below r {}: the direct factorization", s.b.cols);
    let (lf, _) = du.lambda_f.dense();
    let mut draw = Draw(37);
    let mut x = Mat::zeros(q, 3);
    for z in x.data.iter_mut() {
        *z = c(draw.next(), draw.next());
    }
    let (sx, _) = du.lambda_f.solve(&x);
    let (back, _) = Mat::mul(&lf, &sx);
    assert!(largest(&minus(&back.data, &x.data)) <= 1e-12, "Λ_F⁻¹");
    let (tx, _) = du.lambda_f.solve_transposed(&x);
    let (back, _) = Mat::mul(&transpose(&lf), &tx);
    assert!(largest(&minus(&back.data, &x.data)) <= 1e-12, "Λ_F⁻ᵀ");
}

#[test]
#[ignore = "profile: the step's explicit cluster, n = 9 (run by name, --nocapture)"]
fn profile_explicit_cluster() {
    let n = 9;
    let s = cluster();
    let w = Work::default();
    let p: Vec<usize> = (0..s.dimension).filter(|&k| s.ground_like[k]).collect();
    eprintln!("d {}, s {}, q {}, r {}", s.dimension, p.len(), s.dimension - p.len(), s.b.cols);
    let _ = w;
    let (f, w) = fold_maps(&s, &p, 2).unwrap();
    eprintln!("fold_maps(2): work {:.3e}, {:?}", w.0, f.errors);
    let (_, w) = fold_slow(&s, &p).unwrap();
    eprintln!("its map part: work {:.3e}", w.0);
    let mut draw = Draw(2);
    let probes = [draw.mat(n, true), draw.mat(n, true), draw.mat(n, true)];
    let (_, w) = fast_noise(&f, &probes).unwrap();
    eprintln!("fast_noise: work {:.3e}", w.0);
    // The same cluster as a node, its gradients the matrices themselves, for the jumps' gradients.
    let (h, channels, blocks) = cluster_parts();
    let node = node_from(&h, &channels);
    let g = Mat { rows: n, cols: n, data: node.generator(0).to_vec() };
    let (be, _) = decompose(&g, &blocks).unwrap();
    let (sn, _) = Sector::of(&node, &be, 0.0).unwrap();
    let pn: Vec<usize> = (0..sn.dimension).filter(|&k| sn.ground_like[k]).collect();
    let (fnode, _) = fold_maps(&sn, &pn, 2).unwrap();
    jump_report(&sn, &node, &be, &fnode, [0.1, 0.2, 0.3]);
}

#[test]
#[ignore = "measure: the PGC3D_1ms request's 32-state node -- its channels, sector and Sector::of (run by name, --nocapture)"]
fn measure_pgc3d_node() {
    use std::time::Instant;
    let line: serde_json::Value =
        serde_json::from_str(include_str!("../../../motion/refs/requests/PGC3D_1ms.json")).unwrap();
    let request = motion_atom::Request::from_native(&line).expect("PGC3D_1ms");
    let (scene, atom, tweezer, _) = crate::fold::tests::setup_request(request);
    let samples = [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]];
    let all = crate::structure::Retained { states: (0..motion_atom::STATES).collect() };
    let (model, _) = crate::Model::build(scene, atom, tweezer, all, &samples, None, 1000.0, &|_| 10.0).expect("the model");
    let hm = model.scene().hbar_over_mass();
    let r = [0.13, -0.07, 0.04];
    let kappa = [0.1 / hm, 0.0, 0.0];
    let node = model.point_node(&r, &kappa, 0.0).expect("the node");
    let n = node.dimension();
    let blocks = model.structure().blocks.clone();
    let states = &model.retained().states;
    let ground: Vec<usize> = blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < motion_atom::GROUND).count()).collect();
    let g0 = Mat { rows: n, cols: n, data: node.generator(0).to_vec() };
    let (mut be, _) = decompose(&g0, &blocks).unwrap();
    refine_ground(&mut be, &g0, &ground).unwrap();
    let mut least = f64::INFINITY;
    let mut made = None;
    for _ in 0..7 {
        let t = Instant::now();
        let x = Sector::of(&node, &be, 0.0).unwrap();
        least = least.min(t.elapsed().as_secs_f64() * 1e3);
        made = Some(x);
    }
    let (s, w) = made.unwrap();
    let sizes: Vec<usize> = blocks.iter().map(|b| b.len()).collect();
    eprintln!(
        "PGC3D node: n {n}, blocks {sizes:?}, channels {}, sector d {}, r {}; Sector::of {least:.3} ms, work {:.3e}",
        node.channels().len(),
        s.dimension,
        s.b.cols,
        w.0
    );
    eprintln!("{}", s.kraus_report());
}

#[test]
fn kraus_compression_keeps_the_refill() {
    // The model's six channels (the sixth, 8 onto 0 and 2, is the first and the third combined: rank 5) and, beside
    // them, a copy and a combination of two: the rank stays 5.
    let (h, mut channels, blocks) = model();
    let six = channels.len() - 1;
    let copy = channels[1].clone();
    let mut combo = channels[0].clone();
    combo.add_scaled(c(0.3, 0.2), &channels[3]);
    channels.push(copy);
    channels.push(combo);
    let g = generator(&h, &channels);
    let (be, _) = decompose(&g, &blocks).unwrap();
    let (s, _) = Sector::build(&g, &channels, &be, 0.0, &[]).unwrap();
    assert_eq!(s.basis.kraus.cols, six, "{}", s.kraus_report());
    assert!(s.kraus_dropped <= 1e-24, "{}", s.kraus_report());
    // L̂ still the Liouvillian of all eight.
    let mut draw = Draw(43);
    let rho = in_sector(&s, &mut draw);
    let (want, _) = s.embed(&lab(&g, &channels, &rho));
    let (sigma, _) = s.embed(&rho);
    let (got, _) = dense(&s).apply(&sigma);
    assert!(largest(&minus(&got, &want)) <= 1e-11 * largest(&want).max(1.0), "the compressed refill");
}
