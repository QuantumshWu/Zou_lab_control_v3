//! The 3 × 3 general eigen-decomposition in closed form: the same A·V = V·Λ, W = V⁻¹ as `general::eig_in`, by a
//! faster algorithm for this size, taken only where its own check shows it exact to the check's round-off; elsewhere
//! the caller runs the general one (`eig_in`).
//!
//! 1. B = A − m·I with m = tr A/3, A's mean value (A − c·I first where a centre c is asked, formed as the general
//!    algorithm forms it): det(λ − B) = λ³ + pλ + q, p = −tr(B²)/2, q = −det B. Cardano: s = √(q²/4 + p³/27), t = −q/2 ± s (the sign that makes |t| the
//!    larger: no cancellation), u = ∛t, v = −p/(3u), λ_k = ωᵏu + ω⁻ᵏv (ω = e^{2πi/3}).
//! 2. V: the right eigenvector of λ_k is the cross product of two rows of B − λ_k·I (r_i·(r_i × r_j) = 0 without
//!    conjugation, so (B − λ_k)·v = 0 where the two rows span the row space); of the three pairs the largest, of unit
//!    2-norm. W = V⁻¹ by the adjugate: its rows are the cross products of V's columns over det V.
//! 3. The values are read back on the matrix: λ_k ← (W·B·V)_kk, the two-sided Rayleigh quotient, whose error is the
//!    product of V's and W's (it removes the root's error, which the polynomial's conditioning sets: about
//!    u·spread²/gap² where two values lie close, against the matrix's u·spread). V and W are made again on these
//!    values and the values read once more on them.
//! 4. The check: F = W·B·V and W·V, computed as they stand. The decomposition is taken where every off-diagonal
//!    element of F and every element of W·V − I lies within the rounding bound of its own computation -- γ_k·(|W||B||V|)
//!    and γ_k·(|W||V|), γ_k = k·u/(1 − k·u) with k the operations a computed element went through (Higham, Accuracy
//!    and Stability, §3.1 and §3.6: k = 2·3 + 4 and 3 + 2 for complex sums of products) -- i.e. where the check cannot
//!    tell the decomposition from an exact one. Otherwise (a near-double value, a defective block, an underflow)
//!    `None`, and the caller decomposes by the general algorithm.
//!
//! The work: two cubic roots' worth of elementary functions, about 300 complex products; no iteration.

use super::Eig;
use crate::complex::C64;
use crate::dense::Mat;
use crate::work::{Work, COMPLEX, DIVISION, ELEMENTARY};

type M3 = [[C64; 3]; 3];

/// a × b, bilinear (no conjugation): a·(a × b) = b·(a × b) = 0.
#[inline]
fn cross(a: [C64; 3], b: [C64; 3]) -> [C64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dot(a: [C64; 3], b: [C64; 3]) -> C64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm2(a: [C64; 3]) -> f64 {
    a[0].norm_sqr() + a[1].norm_sqr() + a[2].norm_sqr()
}

/// The principal cube root: ∛|z|·e^{i·arg z/3}, |z|^{1/3} as (|z|²)^{1/6}.
#[inline]
fn cube_root(z: C64) -> C64 {
    C64::cis(z.im.atan2(z.re) / 3.0).scale(z.norm_sqr().sqrt().cbrt())
}

/// The principal square root (`C64::sqrt`'s cut), |z| by `modulus`.
#[inline]
fn square_root(z: C64) -> C64 {
    if z.re == 0.0 && z.im == 0.0 {
        return C64::ZERO;
    }
    let t = (0.5 * (z.re.abs() + modulus(z))).sqrt();
    if z.re >= 0.0 {
        C64::new(t, z.im / (2.0 * t))
    } else {
        C64::new(z.im.abs() / (2.0 * t), t.copysign(z.im))
    }
}

/// V's columns for the values λ: per value the largest of the three row pairs' cross products of B − λ·I, of unit
/// 2-norm. None where every pair's product vanishes (a double value of a diagonalizable block: no single null vector).
fn vectors(b: &M3, lambda: &[C64; 3]) -> Option<[[C64; 3]; 3]> {
    let mut v = [[C64::ZERO; 3]; 3];
    for (k, &l) in lambda.iter().enumerate() {
        let r = |i: usize| {
            let mut row = b[i];
            row[i] -= l;
            row
        };
        let (r0, r1, r2) = (r(0), r(1), r(2));
        let mut best = cross(r0, r1);
        let mut size = norm2(best);
        for c in [cross(r0, r2), cross(r1, r2)] {
            let s = norm2(c);
            if s > size {
                (best, size) = (c, s);
            }
        }
        if !(size > 0.0 && size.is_finite()) {
            return None;
        }
        let f = 1.0 / size.sqrt();
        v[k] = [best[0].scale(f), best[1].scale(f), best[2].scale(f)];
    }
    Some(v)
}

/// W = V⁻¹ for V given by its columns `v` (W row by row): rows (v₁ × v₂, v₂ × v₀, v₀ × v₁)/det V. None where det V
/// is zero or not finite.
fn inverse(v: &[[C64; 3]; 3]) -> Option<M3> {
    let rows = [cross(v[1], v[2]), cross(v[2], v[0]), cross(v[0], v[1])];
    let det = dot(v[0], rows[0]);
    if !(det.norm_sqr() > 0.0 && det.is_finite()) {
        return None;
    }
    let f = C64::ONE / det;
    Some(rows.map(|r| r.map(|z| z * f)))
}

/// (W·B·V)_kk for every k (V by its columns, W by its rows): the two-sided Rayleigh quotients.
fn quotients(b: &M3, v: &[[C64; 3]; 3], w: &M3) -> [C64; 3] {
    std::array::from_fn(|k| {
        let bv: [C64; 3] = std::array::from_fn(|i| dot(b[i], v[k]));
        dot(w[k], bv)
    })
}

/// γ_k = k·u/(1 − k·u) (Higham §3.1).
fn gamma(k: f64) -> f64 {
    let ku = k * f64::EPSILON;
    ku / (1.0 - ku)
}

/// |z| as √(re² + im²): within an ulp of |z| where the squares neither overflow nor underflow (the block's elements,
/// far inside), and a bound's moduli need no more.
#[inline]
fn modulus(z: C64) -> f64 {
    z.norm_sqr().sqrt()
}

/// F = W·B·V on V and W = V⁻¹ (V by its columns, W by its rows): its diagonal, and whether every off-diagonal element
/// of F and every element of W·V − I lies within its own computation's rounding bound (module documentation, step 4).
fn read(b: &M3, bm: &[[f64; 3]; 3], v: &[[C64; 3]; 3], w: &M3) -> ([C64; 3], bool) {
    let (gf, gi) = (gamma(2.0 * 3.0 + 4.0), gamma(3.0 + 2.0));
    let vm = v.map(|r| r.map(modulus));
    let wm = w.map(|r| r.map(modulus));
    let mut diagonal = [C64::ZERO; 3];
    let mut exact = true;
    for k in 0..3 {
        // column k of B·V and of |B|·|V|
        let bv: [C64; 3] = std::array::from_fn(|l| dot(b[l], v[k]));
        let bva: [f64; 3] = std::array::from_fn(|l| bm[l][0] * vm[k][0] + bm[l][1] * vm[k][1] + bm[l][2] * vm[k][2]);
        for j in 0..3 {
            let f = dot(w[j], bv);
            let mut e = dot(w[j], v[k]);
            let ebound = gi * (wm[j][0] * vm[k][0] + wm[j][1] * vm[k][1] + wm[j][2] * vm[k][2]);
            if j == k {
                diagonal[k] = f;
                e -= C64::ONE;
            } else {
                let bound = gf * (wm[j][0] * bva[0] + wm[j][1] * bva[1] + wm[j][2] * bva[2]);
                exact &= f.norm_sqr() <= bound * bound;
            }
            exact &= e.norm_sqr() <= ebound * ebound;
        }
    }
    (diagonal, exact)
}

/// B's values by Cardano's formula (module documentation, step 1), B traceless.
fn cardano(b: &M3) -> [C64; 3] {
    // p = −tr(B²)/2, q = −det B.
    let tr2 = (0..3).fold(C64::ZERO, |acc, i| (0..3).fold(acc, |acc, j| acc.mul_add(b[i][j], b[j][i])));
    let p = tr2.scale(-0.5);
    let q = -dot(b[0], cross(b[1], b[2]));
    let half = q.scale(-0.5);
    let s = square_root(half * half + p * p * p.scale(1.0 / 27.0));
    let t = if (half + s).norm_sqr() >= (half - s).norm_sqr() { half + s } else { half - s };
    let u = cube_root(t);
    let v = if u.norm_sqr() > 0.0 { -(p / u.scale(3.0)) } else { C64::ZERO };
    let omega = C64::new(-0.5, 0.75f64.sqrt());
    let omega2 = omega.conj();
    [u + v, omega * u + omega2 * v, omega2 * u + omega * v]
}

/// The 3 × 3 decomposition into `out` (module documentation), or None where its check does not pass. Precondition:
/// A 3 × 3, `out` shaped 3 × 3. With `centre`, the decomposition of A − c·I, c = mean Re a_ii, in `out.centre`.
/// Guarantee where Some: `out`'s values, V of unit columns and W = V⁻¹ with every off-diagonal element of W·(A − c)·V
/// and every element of W·V − I within its own computation's rounding bound, the values W·(A − c)·V's diagonal.
/// Work: as counted.
pub(super) fn eig3(a: &Mat, centre: bool, out: &mut Eig) -> Option<Work> {
    debug_assert!(a.rows == 3 && a.cols == 3);
    // A' = A − c·I as the general algorithm forms it (so that the centre is the shift by hand, bit for bit)
    let c = if centre { (0..3).map(|i| a.data[i * 3 + i].re).sum::<f64>() / 3.0 } else { 0.0 };
    let at = |i: usize, j: usize| if centre && i == j { a.data[i * 3 + j] - C64::real(c) } else { a.data[i * 3 + j] };
    // m: A''s mean value, B = A' − m·I traceless; the values are B's plus m.
    let m = (at(0, 0) + at(1, 1) + at(2, 2)).scale(1.0 / 3.0);
    let b: M3 = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { at(i, j) - m } else { at(i, j) }));
    let bm = b.map(|r| r.map(modulus));
    let lambda = cardano(&b);
    let mut work = 4.0 * ELEMENTARY + 5.0 * DIVISION + 40.0 * COMPLEX;
    // V and W on the formula's values, the values read back on the matrix; V and W again on those, read and checked.
    let vecs = vectors(&b, &lambda)?;
    let w = inverse(&vecs)?;
    let lambda = quotients(&b, &vecs, &w);
    let vecs = vectors(&b, &lambda)?;
    let w = inverse(&vecs)?;
    let (lambda, exact) = read(&b, &bm, &vecs, &w);
    work += 2.0 * (3.0 * (9.0 * COMPLEX + DIVISION) + 21.0 * COMPLEX + DIVISION) + 36.0 * COMPLEX + 54.0 * COMPLEX + 27.0 * DIVISION;
    if !exact {
        return None;
    }
    out.values.clear();
    out.values.extend(lambda.iter().map(|&l| l + m));
    out.centre = c;
    for (i, (r, l)) in out.right.data.chunks_exact_mut(3).zip(out.left.data.chunks_exact_mut(3)).enumerate() {
        for k in 0..3 {
            r[k] = vecs[k][i];
            l[k] = w[i][k];
        }
    }
    Some(Work(work))
}

#[cfg(test)]
pub(crate) mod measure {
    use super::super::general::{general_in, EigOptions, EigScratch};
    use super::*;

    /// The blocks a run's kernel decomposed (a measurement build's dump: n as u64, then 2n² f64, row by row).
    pub(crate) fn blocks(path: &str) -> Vec<Mat> {
        let b = std::fs::read(path).expect("the blocks' file");
        let (mut i, mut out) = (0, Vec::new());
        let f = |i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        while i < b.len() {
            let n = u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) as usize;
            i += 8;
            let data = (0..n * n).map(|k| C64::new(f(i + 16 * k), f(i + 16 * k + 8))).collect();
            i += 16 * n * n;
            out.push(Mat { rows: n, cols: n, data });
        }
        out
    }

    /// max over k of |(W·A·V)_jk|, j ≠ k, over ‖A‖_F (the decomposition's backward error), and ‖W·V − I‖_max.
    pub(crate) fn backward(a: &Mat, e: &Eig) -> (f64, f64) {
        let n = a.rows;
        let c = C64::real(e.centre);
        let norm = a.data.iter().enumerate().map(|(i, z)| if i % (n + 1) == 0 { (*z - c).norm_sqr() } else { z.norm_sqr() }).sum::<f64>().sqrt();
        let (mut off, mut inv) = (0.0f64, 0.0f64);
        for j in 0..n {
            for k in 0..n {
                let mut f = C64::ZERO;
                let mut g = C64::ZERO;
                for l in 0..n {
                    let mut av = C64::ZERO;
                    for r in 0..n {
                        let alr = if l == r { a.data[l * n + r] - c } else { a.data[l * n + r] };
                        av = av.mul_add(alr, e.right.data[r * n + k]);
                    }
                    f = f.mul_add(e.left.data[j * n + l], av);
                    g = g.mul_add(e.left.data[j * n + l], e.right.data[l * n + k]);
                }
                if j != k {
                    off = off.max(f.abs() / norm);
                } else {
                    g -= C64::ONE;
                }
                inv = inv.max(g.abs());
            }
        }
        (off, inv)
    }

    /// Per pair of decompositions of the same block: the largest |Δλ| over the spread, and of V's columns and W's rows
    /// the largest difference once each column's phase is aligned (values matched nearest first).
    pub(crate) fn differences(a: &Eig, b: &Eig) -> (f64, f64, f64) {
        let n = a.values.len();
        let spread = b.values.iter().fold(0.0f64, |m, z| m.max(z.abs())).max(f64::MIN_POSITIVE);
        let mut used = vec![false; n];
        let (mut dl, mut dv, mut dw) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..n {
            let la = a.values[k] + C64::real(a.centre - b.centre);
            let j = (0..n).filter(|&j| !used[j]).min_by(|&x, &y| (b.values[x] - la).abs().total_cmp(&(b.values[y] - la).abs())).unwrap();
            used[j] = true;
            dl = dl.max((b.values[j] - la).abs() / spread);
            let ov = (0..n).fold(C64::ZERO, |s, r| s.mul_add(a.right.data[r * n + k], b.right.data[r * n + j].conj()));
            let phase = if ov.abs() > 0.0 { ov.scale(1.0 / ov.abs()) } else { C64::ONE };
            for r in 0..n {
                dv = dv.max((a.right.data[r * n + k] - b.right.data[r * n + j] * phase).abs());
                dw = dw.max((a.left.data[k * n + r] - b.left.data[j * n + r] * phase.conj()).abs());
            }
        }
        (dl, dv, dw)
    }

    fn quantiles(mut x: Vec<f64>) -> String {
        if x.is_empty() {
            return "-".into();
        }
        x.sort_by(|a, b| a.total_cmp(b));
        [0.5, 0.9, 0.99, 0.999, 1.0].iter().map(|q| format!("{:.2e}", x[((x.len() - 1) as f64 * q) as usize])).collect::<Vec<_>>().join(" ")
    }

    /// The closed form against the general algorithm on a run's real blocks (ZLC_BLOCKS: the dump), and the time of
    /// each (ns a block, R rounds, the least).
    #[test]
    #[ignore = "a measurement, run by name"]
    fn three_on_the_runs_blocks() {
        let path = std::env::var("ZLC_BLOCKS").expect("ZLC_BLOCKS");
        let all: Vec<Mat> = blocks(&path).into_iter().filter(|a| a.rows == 3).collect();
        let opts = EigOptions { kappa: false, centre: true };
        let mut sc = EigScratch::new();
        let (mut pass, mut dls, mut dvs, mut dws, mut bc, mut bg, mut ic, mut ig) = (0, vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let fresh = || {
            let mut e = Eig::default();
            for m in [&mut e.right, &mut e.left] {
                (m.rows, m.cols) = (3, 3);
                m.data.resize(9, C64::ZERO);
            }
            e
        };
        for a in &all {
            let mut g = fresh();
            general_in(a, opts, &mut sc, &mut g).unwrap();
            let (b1, i1) = backward(a, &g);
            bg.push(b1);
            ig.push(i1);
            let mut c = fresh();
            if eig3(a, true, &mut c).is_some() {
                pass += 1;
                let (dl, dv, dw) = differences(&c, &g);
                dls.push(dl);
                dvs.push(dv);
                dws.push(dw);
                let (b2, i2) = backward(a, &c);
                bc.push(b2);
                ic.push(i2);
            }
        }
        println!("blocks {} 3x3, closed form taken {} ({:.4} %)", all.len(), pass, 100.0 * pass as f64 / all.len() as f64);
        println!("quantiles 0.5 0.9 0.99 0.999 1");
        println!("  |dlambda|/spread    {}", quantiles(dls));
        println!("  |dV| (phase aligned) {}", quantiles(dvs));
        println!("  |dW|                {}", quantiles(dws));
        println!("  backward offdiag(WAV)/|A|  closed {}  general {}", quantiles(bc), quantiles(bg));
        println!("  |WV - I|            closed {}  general {}", quantiles(ic), quantiles(ig));
        let rounds = 7;
        let (mut tg, mut tc) = (f64::MAX, f64::MAX);
        let mut g = fresh();
        let mut c = fresh();
        for _ in 0..rounds {
            let t = std::time::Instant::now();
            for a in &all {
                general_in(a, opts, &mut sc, &mut g).unwrap();
            }
            tg = tg.min(t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            for a in &all {
                if eig3(a, true, &mut c).is_none() {
                    general_in(a, opts, &mut sc, &mut c).unwrap();
                }
            }
            tc = tc.min(t.elapsed().as_secs_f64());
        }
        let per = |t: f64| t * 1e9 / all.len() as f64;
        println!("time a block: general {:.1} ns, closed form (with its fallbacks) {:.1} ns", per(tg), per(tc));
        // the closed form's parts on the same blocks
        let bs: Vec<M3> = all
            .iter()
            .map(|a| {
                let m = (a.data[0] + a.data[4] + a.data[8]).scale(1.0 / 3.0);
                std::array::from_fn(|i| std::array::from_fn(|j| if i == j { a.data[i * 3 + j] - m } else { a.data[i * 3 + j] }))
            })
            .collect();
        let ls: Vec<[C64; 3]> = bs.iter().map(cardano).collect();
        let vs: Vec<[[C64; 3]; 3]> = bs.iter().zip(&ls).map(|(b, l)| vectors(b, l).unwrap_or([[C64::ONE; 3]; 3])).collect();
        let ws: Vec<M3> = vs.iter().map(|v| inverse(v).unwrap_or([[C64::ONE; 3]; 3])).collect();
        let (mut t1, mut t2, mut t3, mut t4) = (f64::MAX, f64::MAX, f64::MAX, f64::MAX);
        let mut sink = C64::ZERO;
        let mut passes = 0;
        for _ in 0..rounds {
            let t = std::time::Instant::now();
            for b in &bs {
                sink += cardano(b)[1];
            }
            t1 = t1.min(t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            for (b, l) in bs.iter().zip(&ls) {
                sink += vectors(b, l).map_or(C64::ZERO, |v| v[1][1]);
            }
            t2 = t2.min(t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            for v in &vs {
                sink += inverse(v).map_or(C64::ZERO, |w| w[1][1]);
            }
            t3 = t3.min(t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            passes = 0;
            for ((b, v), w) in bs.iter().zip(&vs).zip(&ws) {
                let bm = b.map(|r| r.map(modulus));
                let (d, ok) = read(b, &bm, v, w);
                sink += d[0];
                passes += ok as usize;
            }
            t4 = t4.min(t.elapsed().as_secs_f64());
        }
        println!("parts a block: values {:.1} ns, vectors {:.1}, inverse {:.1}, read and check {:.1}; first pass taken {} of {} ({sink:?})", per(t1), per(t2), per(t3), per(t4), passes, all.len());
    }
}
