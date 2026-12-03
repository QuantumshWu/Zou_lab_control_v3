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
/// (m + 5) `COMPLEX` with a slope, (m/2 + 4) without, plus 4 per term. (The tests' form; the nodes call
/// `sum_terms_levels`.)
#[cfg(test)]
pub(crate) fn sum_terms(src: &KernelSource, terms: &[Term], sums: &mut [f64]) -> Work {
    sum_terms_levels(src, terms, &[], &mut [], sums)
}

/// `sum_terms` with the sums also taken after the first `after[i]` terms into `levels`' i-th `[10][padded]` block
/// (the table node's one pass over J = 0…O, its sums at each J). Precondition: `after` ascending, each within the
/// terms, `levels.len() ≥ after.len()·ROWS·padded`. Guarantee: each level the bits `sum_terms` gives on those first
/// terms. Work: `sum_terms`'.
pub(crate) fn sum_terms_levels(src: &KernelSource, terms: &[Term], after: &[usize], levels: &mut [f64], sums: &mut [f64]) -> Work {
    let (m, padded) = (src.m, src.padded);
    assert!(after.windows(2).all(|w| w[0] <= w[1]) && after.last().is_none_or(|&a| a <= terms.len()));
    assert!(levels.len() >= after.len() * ROWS * padded);
    let term_span = m * 2 * padded;
    let given_span = 2 * padded;
    assert!(padded % 4 == 0 && src.t.len() >= m && sums.len() >= ROWS * padded);
    assert!(terms.iter().all(|t| (t.index + 1) * term_span <= src.table.len()));
    match src.slopes {
        Slopes::Basis(dt) => assert!(dt.len() >= m),
        Slopes::Given(f) => assert!(terms.iter().all(|t| (t.index + 1) * given_span <= f.len())),
        Slopes::None => {}
    }
    if let Some(inner) = src.inner {
        assert!(inner.iter().all(|f| terms.iter().all(|t| (t.index + 1) * given_span <= f.len())));
    }
    // SAFETY: every load and store lies within the slices (the assertions above: a term's numbers within the table, its
    // slopes and inner terms within theirs, the ten sums within `sums`, e0 + 4 ≤ padded); the build has AVX2 and FMA
    // (apps/atom-workbench/.cargo/config.toml).
    unsafe { lanes(src, terms, after, levels, sums) };
    let per = if matches!(src.slopes, Slopes::None) { m as f64 / 2.0 + 4.0 } else { m as f64 + 5.0 };
    Work(per * COMPLEX * (padded * terms.len()) as f64 + 4.0 * terms.len() as f64)
}

/// The kernel's lanes: four elements at a time, their ten sums held in registers over every term and written once;
/// vectors of four reals with fused multiply-adds (the prototype's `kernel`, impl-n fold_tabled.rs l.1418–1461).
/// Safety: the caller's bounds (`sum_terms`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn lanes(src: &KernelSource, terms: &[Term], after: &[usize], levels: &mut [f64], sums: &mut [f64]) {
    use std::arch::x86_64::{__m256d, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd};
    // y ← y + c·x on split reals: re += c.re·x.re − c.im·x.im, im += c.re·x.im + c.im·x.re.
    #[inline(always)]
    unsafe fn onto(y: &mut (__m256d, __m256d), c: C64, x: (__m256d, __m256d)) {
        let (cr, ci, nci) = (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im), _mm256_set1_pd(-c.im));
        y.0 = _mm256_fmadd_pd(cr, x.0, _mm256_fmadd_pd(nci, x.1, y.0));
        y.1 = _mm256_fmadd_pd(cr, x.1, _mm256_fmadd_pd(ci, x.0, y.1));
    }
    let (m, padded) = (src.m, src.padded);
    let term_span = m * 2 * padded;
    let given_span = 2 * padded;
    let (tp, ap) = (src.table.as_ptr(), sums.as_mut_ptr());
    let (basis, given, none) = match src.slopes {
        Slopes::Basis(dt) => (Some(dt.as_ptr()), None, false),
        Slopes::Given(f) => (None, Some(f.as_ptr()), false),
        Slopes::None => (None, None, true),
    };
    let inner = src.inner.map(|f| [f[0].as_ptr(), f[1].as_ptr(), f[2].as_ptr()]);
    let t = src.t.as_ptr();
    let mut e0 = 0;
    while e0 < padded {
        let at = |k: usize| ap.add(k * padded + e0);
        let mut acc: [(__m256d, __m256d); 5] = std::array::from_fn(|k| (_mm256_loadu_pd(at(2 * k)), _mm256_loadu_pd(at(2 * k + 1))));
        let lp = levels.as_mut_ptr();
        let mut mark = 0;
        // The levels taken after no term: the sums as they came in.
        while mark < after.len() && after[mark] == 0 {
            for (k, (re, im)) in acc.iter().enumerate() {
                _mm256_storeu_pd(lp.add((mark * ROWS + 2 * k) * padded + e0), *re);
                _mm256_storeu_pd(lp.add((mark * ROWS + 2 * k + 1) * padded + e0), *im);
            }
            mark += 1;
        }
        for (ti, term) in terms.iter().enumerate() {
            let base = tp.add(term.index * term_span + e0);
            let (mut xr, mut xi, mut yr, mut yi) = (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd());
            match basis {
                Some(dt) => {
                    for d in 0..m {
                        let (re, im) = (_mm256_loadu_pd(base.add(d * 2 * padded)), _mm256_loadu_pd(base.add(d * 2 * padded + padded)));
                        let (td, tdd) = (_mm256_set1_pd(*t.add(d)), _mm256_set1_pd(*dt.add(d)));
                        xr = _mm256_fmadd_pd(td, re, xr);
                        xi = _mm256_fmadd_pd(td, im, xi);
                        yr = _mm256_fmadd_pd(tdd, re, yr);
                        yi = _mm256_fmadd_pd(tdd, im, yi);
                    }
                }
                None => {
                    for d in 0..m {
                        let (re, im) = (_mm256_loadu_pd(base.add(d * 2 * padded)), _mm256_loadu_pd(base.add(d * 2 * padded + padded)));
                        let td = _mm256_set1_pd(*t.add(d));
                        xr = _mm256_fmadd_pd(td, re, xr);
                        xi = _mm256_fmadd_pd(td, im, xi);
                    }
                    if let Some(f) = given {
                        let g = f.add(term.index * given_span + e0);
                        (yr, yi) = (_mm256_loadu_pd(g), _mm256_loadu_pd(g.add(padded)));
                    }
                }
            }
            onto(&mut acc[0], term.c, (xr, xi));
            if !none {
                onto(&mut acc[1], term.c, (yr, yi));
            }
            for i in 0..3 {
                onto(&mut acc[2 + i], term.grad[i], (xr, xi));
            }
            if let Some(f) = inner {
                for i in 0..3 {
                    let g = f[i].add(term.index * given_span + e0);
                    onto(&mut acc[2 + i], term.c, (_mm256_loadu_pd(g), _mm256_loadu_pd(g.add(padded))));
                }
            }
            while mark < after.len() && after[mark] == ti + 1 {
                for (k, (re, im)) in acc.iter().enumerate() {
                    _mm256_storeu_pd(lp.add((mark * ROWS + 2 * k) * padded + e0), *re);
                    _mm256_storeu_pd(lp.add((mark * ROWS + 2 * k + 1) * padded + e0), *im);
                }
                mark += 1;
            }
        }
        for (k, (re, im)) in acc.into_iter().enumerate() {
            _mm256_storeu_pd(at(2 * k), re);
            _mm256_storeu_pd(at(2 * k + 1), im);
        }
        e0 += 4;
    }
}

/// The kernel's lanes without AVX2 and FMA: the same sums, element by element (the order of the operations per
/// element the same, unfused). Safety: the caller's bounds (`sum_terms`).
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
unsafe fn lanes(src: &KernelSource, terms: &[Term], after: &[usize], levels: &mut [f64], sums: &mut [f64]) {
    let (m, padded) = (src.m, src.padded);
    let term_span = m * 2 * padded;
    let given_span = 2 * padded;
    let onto = |sums: &mut [f64], row: usize, e: usize, c: C64, x: (f64, f64)| {
        sums[row * padded + e] += c.re * x.0 - c.im * x.1;
        sums[(row + 1) * padded + e] += c.re * x.1 + c.im * x.0;
    };
    for e in 0..padded {
        let mut mark = 0;
        let snap = |sums: &[f64], levels: &mut [f64], mark: usize| {
            for row in 0..ROWS {
                levels[(mark * ROWS + row) * padded + e] = sums[row * padded + e];
            }
        };
        while mark < after.len() && after[mark] == 0 {
            snap(sums, levels, mark);
            mark += 1;
        }
        for (ti, term) in terms.iter().enumerate() {
            let base = term.index * term_span + e;
            let (mut x, mut y) = ((0.0, 0.0), (0.0, 0.0));
            for d in 0..m {
                let (re, im) = (src.table[base + d * 2 * padded], src.table[base + d * 2 * padded + padded]);
                x = (x.0 + src.t[d] * re, x.1 + src.t[d] * im);
                if let Slopes::Basis(dt) = src.slopes {
                    y = (y.0 + dt[d] * re, y.1 + dt[d] * im);
                }
            }
            if let Slopes::Given(f) = src.slopes {
                let g = term.index * given_span + e;
                y = (f[g], f[g + padded]);
            }
            onto(sums, 0, e, term.c, x);
            if !matches!(src.slopes, Slopes::None) {
                onto(sums, 2, e, term.c, y);
            }
            for i in 0..3 {
                onto(sums, 4 + 2 * i, e, term.grad[i], x);
            }
            if let Some(f) = src.inner {
                for i in 0..3 {
                    let g = term.index * given_span + e;
                    onto(sums, 4 + 2 * i, e, term.c, (f[i][g], f[i][g + padded]));
                }
            }
            while mark < after.len() && after[mark] == ti + 1 {
                snap(sums, levels, mark);
                mark += 1;
            }
        }
    }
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

    /// The levels taken in one pass are the bits of the sums over the first terms alone, and the whole pass the sums of
    /// all of them.
    #[test]
    fn kernel_levels_are_the_first_terms_sums() {
        let (m, padded, nt) = (4usize, 8usize, 6usize);
        let tab = table(nt, m, padded);
        let t: Vec<f64> = (0..m).map(|d| 0.2 + 0.15 * d as f64).collect();
        let dt: Vec<f64> = (0..m).map(|d| 0.07 * d as f64).collect();
        let terms: Vec<Term> = (0..nt).map(|k| Term { index: k, c: C64::new(0.4 - 0.1 * k as f64, 0.2), grad: [C64::new(0.1, 0.0), C64::new(0.0, 0.3), C64::new(-0.2, 0.1)] }).collect();
        let src = KernelSource { table: &tab, m, padded, t: &t, slopes: Slopes::Basis(&dt), inner: None };
        let after = [0usize, 2, 2, 5];
        let mut levels = vec![0.0; after.len() * ROWS * padded];
        let mut all = vec![0.0; ROWS * padded];
        sum_terms_levels(&src, &terms, &after, &mut levels, &mut all);
        for (i, &a) in after.iter().enumerate() {
            let mut first = vec![0.0; ROWS * padded];
            sum_terms(&src, &terms[..a], &mut first);
            assert_eq!(&levels[i * ROWS * padded..(i + 1) * ROWS * padded], &first[..], "level after {a}");
        }
        let mut whole = vec![0.0; ROWS * padded];
        sum_terms(&src, &terms, &mut whole);
        assert_eq!(all, whole);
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
