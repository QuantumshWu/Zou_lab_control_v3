//! Tests of the exact fold's solver (spec `16_refold_paths.md` §2–§3, §5, §8) on a small hand-made Λ-type model:
//! 10 states, ground 0..8, excited 8 and 9; H couples 0, 1 ↔ 8 and 2 ↔ 9 (blocks {0, 1, 8}, {2, 9}, {3} … {7}); five
//! decay channels land on 0, 1, 2 (from 8) and 2, 3 (from 9), across blocks. Every check is against the dense
//! Liouvillian built here independently of the fold.

use super::*;
use crate::blocks::{decompose, ground_locals, refine_ground};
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
    let (s, work) = Sector::build(&g, &channels, &be, 0.0).unwrap();
    assert!(work.0 > 0.0);
    (s, g, channels)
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
    assert_eq!(s.dimension, N * N);
    assert_eq!(s.b.cols, 64);
    assert_eq!(s.ground_like.iter().filter(|&&x| x).count(), 64);
    let l = dense(&s);
    let mut draw = Draw(7);
    let rho = draw.mat(N, true);
    let (want, _) = s.embed(&lab(&g, &channels, &rho));
    let (sigma, _) = s.embed(&rho);
    let (got, _) = l.apply(&sigma);
    let err = largest(&minus(&got, &want));
    assert!(err <= 1e-11 * largest(&want).max(1.0), "L̂ against WLρW†: {err:e}");
}

#[test]
fn coordinates_round_trip_and_read_traces() {
    let (s, _, _) = sector();
    assert_eq!(s.pairs().len(), N * N);
    assert_eq!(s.pairs()[3 * N + 7], (3, 7));
    let mut draw = Draw(11);
    let rho = draw.mat(N, false);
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

#[test]
fn fold_solves_the_riccati_equation_and_keeps_the_slow_spectrum() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, work) = fold(&s, &p).unwrap();
    assert!(work.0 > 0.0);
    let q = f.fast().to_vec();
    assert_eq!(p.len() + q.len(), s.dimension);
    let l = dense(&s);
    // L_QP + L_QQ·X − X·Λ = 0.
    let (lqqx, _) = Mat::mul(&part(&l, &q, &q), &f.x);
    let (xl, _) = Mat::mul(&f.x, &f.lambda);
    let mut r = part(&l, &q, &p);
    r.add_scaled(C64::ONE, &lqqx);
    r.add_scaled(-C64::ONE, &xl);
    assert!(largest(&r.data) <= 1e-12 * 30.0, "the Riccati residual {:e}", largest(&r.data));
    // Λ = L_PP + L_PQ·X.
    let (lpqx, _) = Mat::mul(&part(&l, &p, &q), &f.x);
    let mut lam = part(&l, &p, &p);
    lam.add_scaled(C64::ONE, &lpqx);
    assert!(largest(&minus(&lam.data, &f.lambda.data)) <= 1e-12 * 30.0);
    // Λ's eigenvalues are L̂'s; the trace's zero mode among them.
    let (el, _) = eig(&l).unwrap();
    let (es, _) = eig(&f.lambda).unwrap();
    for v in &es.values {
        let near = el.values.iter().map(|w| (*w - *v).abs()).fold(f64::INFINITY, f64::min);
        assert!(near <= 1e-9, "Λ's eigenvalue {v:?} off L̂'s by {near:e}");
    }
    assert!(es.values.iter().any(|v| v.abs() <= 1e-10), "the zero mode");
    assert!(f.errors.map <= 1e-12 && f.errors.dual <= 1e-12, "{:?}", f.errors);
}

#[test]
fn dual_spans_the_fast_fibre() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (f, _) = fold(&s, &p).unwrap();
    let q = f.fast().to_vec();
    let l = dense(&s);
    // Rows P: L_PP·Y + L_PQ = Y·Λ_F; rows Q: L_QP·Y + L_QQ = Λ_F.
    let (a, _) = Mat::mul(&part(&l, &p, &p), &f.y);
    let (b, _) = Mat::mul(&f.y, &f.lambda_f);
    let mut top = part(&l, &p, &q);
    top.add_scaled(C64::ONE, &a);
    top.add_scaled(-C64::ONE, &b);
    assert!(largest(&top.data) <= 1e-11, "the fibre's P rows {:e}", largest(&top.data));
    let (c2, _) = Mat::mul(&part(&l, &q, &p), &f.y);
    let mut bottom = part(&l, &q, &q);
    bottom.add_scaled(C64::ONE, &c2);
    bottom.add_scaled(-C64::ONE, &f.lambda_f);
    assert!(largest(&bottom.data) <= 1e-11, "Λ_F {:e}", largest(&bottom.data));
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
    // 𝒮(Y) = (L_QQ − X·L_PQ)·Y − Y·Λ.
    let (xl, _) = Mat::mul(&f.x, &part(&l, &p, &q));
    let mut op = part(&l, &q, &q);
    op.add_scaled(-C64::ONE, &xl);
    let (a, _) = Mat::mul(&op, &y);
    let (b, _) = Mat::mul(&y, &f.lambda);
    let mut r = a;
    r.add_scaled(-C64::ONE, &b);
    r.add_scaled(-C64::ONE, &rhs);
    assert!(largest(&r.data) <= 1e-11, "𝒮(Y) − rhs {:e}", largest(&r.data));
    assert!(err.error() <= 1e-12 && err.input > 0.0 && err.solution > 0.0, "{err:?}");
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
    let rho = draw.mat(N, true);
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
        assert!((got.re - brute.re).abs() <= 1e-9 * brute.abs().max(1.0), "axis {a}: {got:?} against {brute:?}");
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
    let rho = draw.mat(N, true);
    let (sigma, _) = s.embed(&rho);
    let (want, _) = s.embed(&lab(&g, &ls, &rho));
    let (got, _) = dense(&s).apply(&sigma);
    assert!(largest(&minus(&got, &want)) <= 1e-11 * largest(&want).max(1.0), "Sector::of at t");
    // L̂̇ against the central difference of W·L(t ± h, ±h·v)ρ·W† in the same basis.
    let v = [0.3, -0.2, 0.5];
    let (d, work) = s.derivative(&node, &be, v);
    assert!(work.0 > 0.0);
    let h = 1e-5;
    let (gp, lp) = composed(&node, t + h, h, v);
    let (gm, lm) = composed(&node, t - h, -h, v);
    let (up, _) = s.embed(&lab(&gp, &lp, &rho));
    let (dn, _) = s.embed(&lab(&gm, &lm, &rho));
    let fd: Vec<C64> = up.iter().zip(&dn).map(|(a, b)| (*a - *b).scale(0.5 / h)).collect();
    let (got, _) = d.apply(&sigma);
    let err = largest(&minus(&got, &fd));
    assert!(err <= 1e-6 * largest(&fd).max(1.0), "L̂̇ against the difference: {err:e}");
}

#[test]
fn a_channel_off_the_ground_states_is_refused() {
    let (h, mut channels, blocks) = model();
    let mut up = Mat::zeros(N, N);
    up[(8, 0)] = C64::ONE;
    channels.push(up);
    let g = generator(&h, &channels);
    let (be, _) = decompose(&g, &blocks).unwrap();
    assert!(Sector::build(&g, &channels, &be, 0.0).is_err());
}

#[test]
fn fold_maps_stops_early_and_books_k_against_k_plus_one() {
    let (s, _, _) = sector();
    let p = slow_set(&s);
    let (exact, _) = fold(&s, &p).unwrap();
    let mut before = f64::INFINITY;
    for maps in 1..=3 {
        let (f, work) = fold_maps(&s, &p, maps).unwrap();
        assert!(work.0 > 0.0);
        let truth = largest(&minus(&f.x.data, &exact.x.data)) / largest(&f.x.data);
        let frob = frobenius(&minus(&f.x.data, &exact.x.data)) / frobenius(&f.x.data);
        assert!(f.errors.map > 0.0 && f.errors.map < before, "maps {maps}: {:?}", f.errors);
        // X_{k+1} taken, d_k booked: the true error Σ_{j≥k+1} d_j ≈ d_k·c/(1 − c) no more than it.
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
    assert!(largest(&minus(&back.data, &o.data)) <= 1e-12, "operator(functional(O)) = O");
    let row: Vec<C64> = (0..N * N).map(|_| c(draw.next(), draw.next())).collect();
    let (op, _) = s.operator(&row);
    let (again, _) = s.functional(&op);
    assert!(largest(&minus(&again, &row)) <= 1e-12, "functional(operator(f)) = f");
    // tr(Oρ) = Σ f·ρ̂.
    let rho = draw.mat(N, false);
    let (sigma, _) = s.embed(&rho);
    let read = row.iter().zip(&sigma).fold(C64::ZERO, |a, (x, y)| a + *x * *y);
    let (or, _) = Mat::mul(&op, &rho);
    let want = (0..N).fold(C64::ZERO, |a, i| a + or[(i, i)]);
    assert!((read - want).abs() <= 1e-12);
}
