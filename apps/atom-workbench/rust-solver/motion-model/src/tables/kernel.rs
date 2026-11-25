//! The contraction kernel `sum_terms` (spec `13_node.md` §8, "核 `sum_terms`"): one free function on slices, called by
//! the table node (D7, D9) and by the point fold (`12_structure_fold.md` §7.2 N6). The coefficients c = φ·ψ are
//! multiplied into the tables first and summed over the Chebyshev degree, one sum per element: each element is made
//! once per call, whatever the number of terms.
//!
//! **The tables' layout** (`13_node.md` §2.5): a segment's numbers for one piece are `[term][d][re | im][padded]`,
//! `padded` the element count rounded up to four lanes; term = (k′·r_z + k)·O + J. The point fold passes m = 1 with
//! T_0 = 1, its slopes F′ in place of T′ (`slopes`), and its three axes' inner terms F^{(i)} (`inner`).
//!
//! **The sums**: `sums` is `[10][padded]` f64 -- value re, im; slope re, im; gradient x re, im; y re, im; z re, im --
//! added to, so that the terms reached in two calls are the same operations in the same order as in one call (the
//! caller orders its terms J-major).

use motion_core::{Work, C64, COMPLEX};

/// What the kernel reads of one segment (crate-internal).
pub(crate) struct KernelSource<'a> {
    /// The values' numbers `[term][d][re | im][padded]`.
    pub table: &'a [f64],
    /// m, the Chebyshev degree count (1 for the point fold).
    pub m: usize,
    pub padded: usize,
    /// T_d at the node's s (length m).
    pub t: &'a [f64],
    /// The slopes: T′_d·2/(b − a) on `table` (the table node), or the point fold's own F′ `[term][re | im][padded]`.
    pub slopes: Slopes<'a>,
    /// The point fold's inner terms F^{(i)} `[term][re | im][padded]` per lab axis (none: the table node).
    pub inner: Option<[&'a [f64]; 3]>,
}

/// Where the slopes in s come from.
pub(crate) enum Slopes<'a> {
    /// No slope wanted (no gradient made).
    None,
    /// The interpolants' own: T′_d on the table.
    Basis(&'a [f64]),
    /// The point fold's F′.
    Given(&'a [f64]),
}

/// One term of a segment: its index into the table, its coefficient c = φ_k′ψ_k^{(J)} and c's gradient.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Term {
    pub index: usize,
    pub c: C64,
    pub grad: [C64; 3],
}

/// The sums' rows.
pub(crate) const ROWS: usize = 10;

/// Σ over `terms` of c·x, c·y and ∇c·x (+ c·F^{(i)}), x = Σ_d T_d·tab[term][d], y the slope's sum, added into `sums`
/// (module documentation). Precondition: `sums.len() ≥ ROWS·padded`; every term's index within the table. Guarantee:
/// the same terms in one call or split over several (in the same order) give the same bits. Work: per element and term
/// (m + 5) `COMPLEX` with a slope, (m/2 + 4) without, plus 4 per term.
pub(crate) fn sum_terms(src: &KernelSource, terms: &[Term], sums: &mut [f64]) -> Work {
    let (m, padded) = (src.m, src.padded);
    let term_span = m * 2 * padded;
    let given_span = 2 * padded;
    let grads = true;
    for e0 in (0..padded).step_by(4) {
        let mut acc = [[0.0f64; 4]; ROWS];
        for (row, a) in acc.iter_mut().enumerate() {
            a.copy_from_slice(&sums[row * padded + e0..row * padded + e0 + 4]);
        }
        for term in terms {
            let base = term.index * term_span;
            // x and y: Σ_d over the degrees, real and imaginary parts apart.
            let (mut xr, mut xi, mut yr, mut yi) = ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
            for d in 0..m {
                let at = base + d * 2 * padded + e0;
                let (re, im) = (&src.table[at..at + 4], &src.table[at + padded..at + padded + 4]);
                let td = src.t[d];
                for l in 0..4 {
                    xr[l] += td * re[l];
                    xi[l] += td * im[l];
                }
                if let Slopes::Basis(dt) = src.slopes {
                    let dd = dt[d];
                    for l in 0..4 {
                        yr[l] += dd * re[l];
                        yi[l] += dd * im[l];
                    }
                }
            }
            if let Slopes::Given(f) = src.slopes {
                let at = term.index * given_span + e0;
                yr.copy_from_slice(&f[at..at + 4]);
                yi.copy_from_slice(&f[at + padded..at + padded + 4]);
            }
            let c = term.c;
            for l in 0..4 {
                acc[0][l] += c.re * xr[l] - c.im * xi[l];
                acc[1][l] += c.re * xi[l] + c.im * xr[l];
            }
            if !matches!(src.slopes, Slopes::None) {
                for l in 0..4 {
                    acc[2][l] += c.re * yr[l] - c.im * yi[l];
                    acc[3][l] += c.re * yi[l] + c.im * yr[l];
                }
            }
            if grads {
                for i in 0..3 {
                    let g = term.grad[i];
                    for l in 0..4 {
                        acc[4 + 2 * i][l] += g.re * xr[l] - g.im * xi[l];
                        acc[5 + 2 * i][l] += g.re * xi[l] + g.im * xr[l];
                    }
                }
                if let Some(inner) = src.inner {
                    for (i, f) in inner.iter().enumerate() {
                        let at = term.index * given_span + e0;
                        let (fr, fi) = (&f[at..at + 4], &f[at + padded..at + padded + 4]);
                        for l in 0..4 {
                            acc[4 + 2 * i][l] += c.re * fr[l] - c.im * fi[l];
                            acc[5 + 2 * i][l] += c.re * fi[l] + c.im * fr[l];
                        }
                    }
                }
            }
        }
        for (row, a) in acc.iter().enumerate() {
            sums[row * padded + e0..row * padded + e0 + 4].copy_from_slice(a);
        }
    }
    let per = if matches!(src.slopes, Slopes::None) { m as f64 / 2.0 + 4.0 } else { m as f64 + 5.0 };
    Work(per * COMPLEX * (padded * terms.len()) as f64 + 4.0 * terms.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(terms: usize, m: usize, padded: usize) -> Vec<f64> {
        (0..terms * m * 2 * padded).map(|k| ((k * 7919) % 101) as f64 / 50.0 - 1.0).collect()
    }

    /// The sums are Σ c·x, Σ c·y and Σ ∇c·x against a plain evaluation, and the same bits whether the terms come in one
    /// call or two.
    #[test]
    fn kernel_sum_terms_values_slopes_gradients() {
        let (m, padded, nt) = (5usize, 8usize, 3usize);
        let tab = table(nt, m, padded);
        let t: Vec<f64> = (0..m).map(|d| 0.3 + 0.1 * d as f64).collect();
        let dt: Vec<f64> = (0..m).map(|d| 0.05 * d as f64).collect();
        let terms: Vec<Term> = (0..nt)
            .map(|k| Term { index: k, c: C64::new(0.5 - 0.2 * k as f64, 0.1 * k as f64), grad: [C64::new(0.1, 0.0), C64::new(0.0, 0.2), C64::new(-0.3, 0.1 * k as f64)] })
            .collect();
        let src = KernelSource { table: &tab, m, padded, t: &t, slopes: Slopes::Basis(&dt), inner: None };
        let mut one = vec![0.0; ROWS * padded];
        sum_terms(&src, &terms, &mut one);
        let mut two = vec![0.0; ROWS * padded];
        sum_terms(&src, &terms[..1], &mut two);
        sum_terms(&src, &terms[1..], &mut two);
        assert_eq!(one, two);
        for e in 0..padded {
            let (mut v, mut y, mut g) = (C64::ZERO, C64::ZERO, [C64::ZERO; 3]);
            for term in &terms {
                let (mut x, mut ys) = (C64::ZERO, C64::ZERO);
                for d in 0..m {
                    let at = term.index * m * 2 * padded + d * 2 * padded + e;
                    let z = C64::new(tab[at], tab[at + padded]);
                    x += z * t[d];
                    ys += z * dt[d];
                }
                v += term.c * x;
                y += term.c * ys;
                for i in 0..3 {
                    g[i] += term.grad[i] * x;
                }
            }
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-13;
            assert!(close(one[e], v.re) && close(one[padded + e], v.im), "value {e}");
            assert!(close(one[2 * padded + e], y.re) && close(one[3 * padded + e], y.im), "slope {e}");
            for i in 0..3 {
                assert!(close(one[(4 + 2 * i) * padded + e], g[i].re) && close(one[(5 + 2 * i) * padded + e], g[i].im), "grad {i} {e}");
            }
        }
    }

    /// The point fold's form: m = 1, T_0 = 1, its own slopes F′ and inner terms F^{(i)} added on the gradients.
    #[test]
    fn kernel_sum_terms_point_fold_form() {
        let (padded, nt) = (4usize, 2usize);
        let f = table(nt, 1, padded);
        let fs = table(nt, 1, padded).iter().map(|x| 2.0 * x).collect::<Vec<_>>();
        let inner = [f.iter().map(|x| -x).collect::<Vec<_>>(), vec![0.0; f.len()], f.clone()];
        let terms = [Term { index: 0, c: C64::new(1.0, 0.5), grad: [C64::ZERO; 3] }, Term { index: 1, c: C64::new(0.0, -1.0), grad: [C64::ZERO; 3] }];
        let src = KernelSource { table: &f, m: 1, padded, t: &[1.0], slopes: Slopes::Given(&fs), inner: Some([&inner[0], &inner[1], &inner[2]]) };
        let mut sums = vec![0.0; ROWS * padded];
        sum_terms(&src, &terms, &mut sums);
        for e in 0..padded {
            let (mut v, mut y) = (C64::ZERO, C64::ZERO);
            for term in &terms {
                let at = term.index * 2 * padded + e;
                v += term.c * C64::new(f[at], f[at + padded]);
                y += term.c * C64::new(fs[at], fs[at + padded]);
            }
            assert!((sums[e] - v.re).abs() <= 1e-14 && (sums[padded + e] - v.im).abs() <= 1e-14);
            assert!((sums[2 * padded + e] - y.re).abs() <= 1e-14);
            // grad x = Σ c·(−F), grad z = Σ c·F.
            assert!((sums[4 * padded + e] + v.re).abs() <= 1e-14 && (sums[8 * padded + e] - v.re).abs() <= 1e-14);
        }
    }
}
