//! The general algorithm (`general.rs`, steps 1–4) for one size N fixed when compiled: the same operations in the same
//! order on arrays of that size, so the same numbers bit for bit, without the general code's run-time sizes (slices,
//! bounds, chunked loops). `eig_in` takes it for the sizes it is compiled for; the general code stays the one for
//! every size.

use super::general::{givens, root, tame, EigOptions, ULP};
use super::{reflector, Eig, EigError};
use crate::complex::C64;
use crate::dense::Mat;
use crate::work::{Work, COMPLEX, DIVISION};

/// H row by row (`h[r][c]`), Q column by column (`q[c][r]`).
type Square<const N: usize> = [[C64; N]; N];

/// `general::hessenberg` on N × N.
#[inline(always)]
fn hessenberg<const N: usize>(h: &mut Square<N>, q: &mut Square<N>) -> Work {
    let n = N;
    let mut work = 0.0;
    let mut v = [C64::ZERO; N];
    let mut s = [C64::ZERO; N];
    for k in 0..n.saturating_sub(2) {
        let lo = k + 1;
        let m = (n - lo) as f64;
        for i in lo..n {
            v[i] = h[i][k];
        }
        work += 3.0 * m + 2.0 * DIVISION + 3.0 * COMPLEX + 2.0 * m;
        let Some((beta, top)) = reflector(&mut v[lo..]) else {
            continue;
        };
        for x in s[lo..].iter_mut() {
            *x = C64::ZERO;
        }
        for i in lo..n {
            let f = v[i].conj();
            for j in lo..n {
                s[j] = s[j].mul_add(f, h[i][j]);
            }
        }
        for j in lo..n {
            s[j] = s[j].scale(beta);
        }
        for i in lo..n {
            let vi = v[i];
            for j in lo..n {
                h[i][j] -= vi * s[j];
            }
        }
        h[lo][k] = top;
        for i in lo + 1..n {
            h[i][k] = C64::ZERO;
        }
        for row in h.iter_mut() {
            let mut t = C64::ZERO;
            for j in lo..n {
                t = t.mul_add(row[j], v[j]);
            }
            let t = t.scale(beta);
            for j in lo..n {
                row[j] -= t * v[j].conj();
            }
        }
        let mut s = [C64::ZERO; N];
        for j in lo..n {
            let vj = v[j];
            for r in 0..n {
                s[r] = s[r].mul_add(q[j][r], vj);
            }
        }
        for x in s.iter_mut() {
            *x = x.scale(beta);
        }
        for j in lo..n {
            let c = v[j].conj();
            for r in 0..n {
                q[j][r] -= s[r] * c;
            }
        }
        work += 2.0 * m * m * COMPLEX + 4.0 * n as f64 * m * COMPLEX;
    }
    Work(work)
}

/// (u, w) ← (u·c + t·w, w·c − t̄·u) number by number (`general::rotate_rows`; with t = s̄ `rotate_columns`), the
/// general code's vectors where the build has AVX2: the same numbers.
#[inline(always)]
fn rotate(u: &mut [C64], w: &mut [C64], c: f64, t: C64) {
    let m = u.len().min(w.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: m numbers of each; C64 is two f64 side by side (`repr(C)`); the build has AVX2.
    unsafe {
        super::general::simd::rotate(u.as_mut_ptr() as *mut f64, w.as_mut_ptr() as *mut f64, m, c, t);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for j in 0..m {
        let (a, b) = (u[j], w[j]);
        u[j] = a.scale(c) + t * b;
        w[j] = b.scale(c) - t.conj() * a;
    }
}

/// Columns k, k + 1 of the first `rows` rows of H by G† (`general::turn`): (a, b) ← (a·c + b·s̄, b·c − a·s).
#[inline(always)]
fn turn<const N: usize>(h: &mut Square<N>, k: usize, rows: usize, c: f64, s: C64) {
    assert!(k + 1 < N && rows <= N);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: the two numbers at k of each of the rows lie in h (above), its rows side by side; AVX2.
    unsafe {
        super::general::simd::turn(h.as_mut_ptr() as *mut f64, N, k, rows, c, s);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for row in h.iter_mut().take(rows) {
        let (a, b) = (row[k], row[k + 1]);
        row[k] = a.scale(c) + s.conj() * b;
        row[k + 1] = b.scale(c) - s * a;
    }
}

/// `general::negligible` on N × N.
#[inline(always)]
fn negligible<const N: usize>(h: &Square<N>, k: usize, l: usize, i: usize, small: f64) -> bool {
    let sub = h[k][k - 1].abs1();
    if sub <= small {
        return true;
    }
    let mut test = h[k - 1][k - 1].abs1() + h[k][k].abs1();
    if test == 0.0 {
        if k >= l + 2 {
            test += h[k - 1][k - 2].abs1();
        }
        if k < i {
            test += h[k + 1][k].abs1();
        }
    }
    if sub > ULP * test {
        return false;
    }
    let up = h[k - 1][k].abs1();
    let (ab, ba) = (sub.max(up), sub.min(up));
    let diff = (h[k - 1][k - 1] - h[k][k]).abs1();
    let corner = h[k][k].abs1();
    let (aa, bb) = (corner.max(diff), corner.min(diff));
    let s = aa + ab;
    ba * (ab / s) <= small.max(ULP * (bb * (aa / s)))
}

/// `general::schur` on N × N.
#[inline(always)]
fn schur<const N: usize>(h: &mut Square<N>, q: &mut Square<N>, work: &mut Work) -> Result<usize, usize> {
    let n = N;
    let most = 30 * n;
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    let (mut total, mut i) = (0usize, n - 1);
    let mut its = 0usize;
    while i > 0 {
        let mut l = 0;
        for k in (1..=i).rev() {
            if negligible(h, k, 0, i, small) {
                h[k][k - 1] = C64::ZERO;
                l = k;
                break;
            }
        }
        work.0 += 20.0 * (i - l + 1) as f64;
        if l == i {
            i -= 1;
            its = 0;
            continue;
        }
        total += 1;
        its += 1;
        if total > most {
            return Err(total);
        }
        let mu = if its % 20 == 0 {
            h[i][i] + C64::real(0.75 * h[i][i - 1].abs1())
        } else if its % 10 == 0 {
            h[l][l] + C64::real(0.75 * h[l + 1][l].abs1())
        } else {
            let t = h[i][i];
            let (above, below) = (h[i - 1][i], h[i][i - 1]);
            let u = if tame(above) && tame(below) { root(above * below) } else { root(above) * root(below) };
            let s = u.abs1();
            if s == 0.0 {
                t
            } else {
                let x = (h[i - 1][i - 1] - t).scale(0.5);
                let sx = x.abs1();
                let mut y = if tame(x) && tame(u) {
                    root(x * x + u * u)
                } else {
                    let s = s.max(sx);
                    let (xs, us) = (x.scale(1.0 / s), u.scale(1.0 / s));
                    root(xs * xs + us * us).scale(s)
                };
                if sx > 0.0 {
                    let unit = x.scale(1.0 / sx);
                    if unit.re * y.re + unit.im * y.im < 0.0 {
                        y = -y;
                    }
                }
                t - u * (u / (x + y))
            }
        };
        *work += Work(8.0 * DIVISION + 12.0 * COMPLEX);
        for k in l..i {
            let (x, y) = if k == l { (h[k][k] - mu, h[k + 1][k]) } else { (h[k][k - 1], h[k + 1][k - 1]) };
            let (c, s) = givens(x, y);
            let from = if k == l { l } else { k - 1 };
            {
                let (upper, lower) = h.split_at_mut(k + 1);
                rotate(&mut upper[k][from..], &mut lower[0][from..], c, s);
            }
            if k > l {
                h[k + 1][k - 1] = C64::ZERO;
            }
            let rows = (k + 2).min(i) + 1;
            turn(h, k, rows, c, s);
            {
                let (left, right) = q.split_at_mut(k + 1);
                rotate(&mut left[k], &mut right[0], c, s.conj());
            }
            *work += Work(2.0 * DIVISION + 12.0 + 4.0 * COMPLEX * ((n - from) + rows + n) as f64);
        }
    }
    Ok(total)
}

/// `general::general_in` for N × N into `out` (shaped N × N by `eig_in`): the same numbers bit for bit, the same work.
pub(super) fn eig_fixed<const N: usize>(a: &Mat, options: EigOptions, out: &mut Eig) -> Result<Work, EigError> {
    let n = N;
    debug_assert!(a.rows == N && a.cols == N && out.right.data.len() == N * N && out.left.data.len() == N * N);
    let mut h: Square<N> = std::array::from_fn(|i| std::array::from_fn(|j| a.data[i * N + j]));
    let mut work = Work(0.0);
    if options.centre {
        let centre = (0..n).map(|i| a.data[i * n + i].re).sum::<f64>() / n as f64;
        for (i, row) in h.iter_mut().enumerate() {
            row[i] -= C64::real(centre);
        }
        out.centre = centre;
        work.0 += (2 * n) as f64;
    }
    let mut q: Square<N> = std::array::from_fn(|k| std::array::from_fn(|r| if r == k { C64::ONE } else { C64::ZERO }));
    work += hessenberg(&mut h, &mut q);
    let iterations = schur(&mut h, &mut q, &mut work).map_err(|iterations| EigError { dimension: n, iterations })?;
    let failed = EigError { dimension: n, iterations };
    out.values.clear();
    out.values.extend((0..n).map(|i| h[i][i]));
    // X (row by row): T's eigenvectors, column k with x_kk = 1, upwards.
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    let mut x: Square<N> = [[C64::ZERO; N]; N];
    for k in 0..n {
        x[k][k] = C64::ONE;
        let lambda = h[k][k];
        let floor = (ULP * lambda.abs1()).max(small);
        for j in (0..k).rev() {
            let mut sum = C64::ZERO;
            for l in j + 1..=k {
                sum = sum.mul_add(h[j][l], x[l][k]);
            }
            let mut d = h[j][j] - lambda;
            if d.abs1() < floor {
                d = C64::real(floor);
            }
            x[j][k] = -(sum / d);
        }
    }
    // Y = X⁻¹ (row by row).
    let mut y: Square<N> = [[C64::ZERO; N]; N];
    for k in 0..n {
        y[k][k] = C64::ONE;
        for j in (0..k).rev() {
            let mut sum = C64::ZERO;
            for l in j + 1..=k {
                sum = sum.mul_add(x[j][l], y[l][k]);
            }
            y[j][k] = -sum;
        }
    }
    let (right, left) = (&mut out.right.data, &mut out.left.data);
    for k in 0..n {
        let mut s = [C64::ZERO; N];
        for l in 0..=k {
            let f = x[l][k];
            for r in 0..n {
                s[r] = s[r].mul_add(q[l][r], f);
            }
        }
        let norm = s.iter().fold(0.0, |acc, z| acc + z.norm_sqr()).sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(failed);
        }
        for r in 0..n {
            right[r * n + k] = s[r].scale(1.0 / norm);
        }
        for r in 0..n {
            let mut t = C64::ZERO;
            for l in k..n {
                t = t.mul_add(y[k][l], q[l][r].conj());
            }
            left[k * n + r] = t.scale(norm);
        }
        let (kf, nf) = (k as f64, n as f64);
        work.0 += kf * (kf + 1.0) * COMPLEX + kf * (DIVISION + 2.0 * COMPLEX + 3.0) + nf * (kf + 1.0) * COMPLEX + nf * 5.0 + DIVISION + nf * (nf - kf) * COMPLEX + 2.0 * nf;
    }
    if !left.iter().all(|z| z.is_finite()) {
        return Err(failed);
    }
    out.kappa2 = f64::NAN;
    if options.kappa {
        let (kappa, w, _) = super::kappa::kappa2_steps(&out.right, &out.left);
        work += w;
        out.kappa2 = kappa;
    }
    Ok(work)
}

#[cfg(test)]
mod measure {
    use super::super::general::{general_in, EigScratch};
    use super::*;

    /// The blocks a run's kernel decomposed (a measurement build's dump: n as u64, then 2n² f64, row by row).
    fn blocks(path: &str) -> Vec<Mat> {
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

    fn fresh(n: usize) -> Eig {
        let mut e = Eig::default();
        for m in [&mut e.right, &mut e.left] {
            (m.rows, m.cols) = (n, n);
            m.data.resize(n * n, C64::ZERO);
        }
        e
    }

    /// The fixed-size code against the general one on a run's real blocks (ZLC_BLOCKS): bit for bit, and the time.
    #[test]
    #[ignore = "a measurement, run by name"]
    fn fixed_on_the_runs_blocks() {
        let path = std::env::var("ZLC_BLOCKS").expect("ZLC_BLOCKS");
        let all = blocks(&path);
        let opts = EigOptions { kappa: false, centre: true };
        let mut sc = EigScratch::new();
        for n in [3usize, 5] {
            let bs: Vec<&Mat> = all.iter().filter(|a| a.rows == n).collect();
            if bs.is_empty() {
                continue;
            }
            let mut same = 0;
            for a in &bs {
                let (mut g, mut f) = (fresh(n), fresh(n));
                let wg = general_in(a, opts, &mut sc, &mut g).unwrap();
                let wf = if n == 3 { eig_fixed::<3>(a, opts, &mut f) } else { eig_fixed::<5>(a, opts, &mut f) }.unwrap();
                let bits = |e: &Eig| {
                    let mut v: Vec<u64> = e.values.iter().chain(&e.right.data).chain(&e.left.data).flat_map(|z| [z.re.to_bits(), z.im.to_bits()]).collect();
                    v.push(e.centre.to_bits());
                    v
                };
                same += (bits(&g) == bits(&f) && wg.0.to_bits() == wf.0.to_bits()) as usize;
            }
            let rounds = 7;
            let (mut tg, mut tf) = (f64::MAX, f64::MAX);
            let (mut g, mut f) = (fresh(n), fresh(n));
            for _ in 0..rounds {
                let t = std::time::Instant::now();
                for a in &bs {
                    general_in(a, opts, &mut sc, &mut g).unwrap();
                }
                tg = tg.min(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                for a in &bs {
                    if n == 3 { eig_fixed::<3>(a, opts, &mut f) } else { eig_fixed::<5>(a, opts, &mut f) }.unwrap();
                }
                tf = tf.min(t.elapsed().as_secs_f64());
            }
            let per = |t: f64| t * 1e9 / bs.len() as f64;
            println!("{n}x{n}: {} blocks, bit for bit with the general code {}; general {:.1} ns, fixed {:.1} ns", bs.len(), same, per(tg), per(tf));
            if n == 5 {
                // the parts: H's reduction alone, then with the QR
                let hs: Vec<Square<5>> = bs.iter().map(|a| std::array::from_fn(|i| std::array::from_fn(|j| a.data[i * 5 + j]))).collect();
                let (mut th, mut ts, mut its) = (f64::MAX, f64::MAX, 0usize);
                let mut sink = C64::ZERO;
                for _ in 0..rounds {
                    let t = std::time::Instant::now();
                    for h0 in &hs {
                        let (mut h, mut q) = (*h0, [[C64::ZERO; 5]; 5]);
                        hessenberg(&mut h, &mut q);
                        sink += h[4][4];
                    }
                    th = th.min(t.elapsed().as_secs_f64());
                    let t = std::time::Instant::now();
                    its = 0;
                    for h0 in &hs {
                        let (mut h, mut q) = (*h0, [[C64::ZERO; 5]; 5]);
                        hessenberg(&mut h, &mut q);
                        let mut w = Work(0.0);
                        its += schur(&mut h, &mut q, &mut w).unwrap();
                        sink += h[4][4];
                    }
                    ts = ts.min(t.elapsed().as_secs_f64());
                }
                println!("  5x5 parts: reduction {:.1} ns, QR {:.1} ns ({:.2} iterations, {:.1} ns each), the rest {:.1} ns ({sink:?})", per(th), per(ts - th), its as f64 / bs.len() as f64, (ts - th) * 1e9 / its as f64, per(tf - ts));
            }
        }
    }
}
