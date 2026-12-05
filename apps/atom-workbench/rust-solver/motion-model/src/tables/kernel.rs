//! The contraction kernel `sum_terms` (spec `13_node.md` §8, "核 `sum_terms`"): one free function on slices, called by
//! the table node (D7, D9). The coefficients c = φ·ψ are
//! multiplied into the tables first and summed over the Chebyshev degree, one sum per element: each element is made
//! once per call, whatever the number of terms.
//!
//! **The tables' layout** (`13_node.md` §2.5): a segment's numbers for one piece are `[term][d][re | im][padded]`,
//! `padded` the element count rounded up to four lanes; term = (k′·r_z + k)·O + J.
//!
//! **The sums**: `sums` is `[10][padded]` f64 -- value re, im; slope re, im; gradient x re, im; y re, im; z re, im --
//! added to, so that the terms reached in two calls are the same operations in the same order as in one call (the
//! caller orders its terms J-major).
//!
//! **What is taken** (`Taken`): every row, or the values alone (rows 0 and 1; the others are not written) for a
//! reader of the values only -- the lift (`13_node.md` §9, LIMIT_A §4.3 "提升只算值"). The value rows are the same
//! operations in the same order either way, so they are the same bits.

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
    /// The slopes T′_d·2/(b − a) at the node's s (length m).
    pub dt: &'a [f64],
}

/// Which of the sums' rows a pass takes (module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Taken {
    /// All ten rows: value, slope and the three gradients.
    All,
    /// The value's two rows alone (the lift's reader takes no gradient).
    Values,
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

/// Σ over `terms` of c·x, c·y and ∇c·x, x = Σ_d T_d·tab[term][d], y = Σ_d T′_d·tab[term][d], added into `sums`
/// (module documentation). Precondition: `sums.len() ≥ ROWS·padded`; every term's index within the table. Guarantee:
/// the same terms in one call or split over several (in the same order) give the same bits. Work: per element and term
/// (m + 5) `COMPLEX`, plus 4 per term. (The tests' form; the nodes call
/// `sum_terms_levels`.)
#[cfg(test)]
pub(crate) fn sum_terms(src: &KernelSource, terms: &[Term], sums: &mut [f64]) -> Work {
    sum_terms_levels(src, terms, &[], &mut [], sums, Taken::All)
}

/// `sum_terms` with the sums also taken after the first `after[i]` terms into `levels`' i-th `[10][padded]` block
/// (the table node's one pass over J = 0…O, its sums at each J). Precondition: `after` ascending, each within the
/// terms, `levels.len() ≥ after.len()·ROWS·padded`. Guarantee: each level the bits `sum_terms` gives on those first
/// terms; with `Taken::Values` the value rows alone, the same bits, the other rows neither read nor written. Work:
/// `sum_terms`'; the values alone (m/2 + 1) `COMPLEX` per element and term (one Chebyshev sum, one product), plus 4
/// per term.
pub(crate) fn sum_terms_levels(src: &KernelSource, terms: &[Term], after: &[usize], levels: &mut [f64], sums: &mut [f64], taken: Taken) -> Work {
    let (m, padded) = (src.m, src.padded);
    assert!(after.windows(2).all(|w| w[0] <= w[1]) && after.last().is_none_or(|&a| a <= terms.len()));
    assert!(levels.len() >= after.len() * ROWS * padded);
    let term_span = m * 2 * padded;
    assert!(padded % 4 == 0 && src.t.len() >= m && src.dt.len() >= m && sums.len() >= ROWS * padded);
    assert!(terms.iter().all(|t| (t.index + 1) * term_span <= src.table.len()));
    // SAFETY: every load and store lies within the slices (the assertions above: a term's numbers within the table, T
    // and T′ of length m, the ten sums within `sums`, e0 + 4 ≤ padded); the build has AVX2 and FMA
    // (apps/atom-workbench/.cargo/config.toml).
    unsafe {
        match taken {
            Taken::All => lanes::<5>(src, terms, after, levels, sums),
            Taken::Values => lanes::<1>(src, terms, after, levels, sums),
        }
    };
    let per = match taken {
        Taken::All => m as f64 + 5.0,
        Taken::Values => 0.5 * m as f64 + 1.0,
    };
    Work(per * COMPLEX * (padded * terms.len()) as f64 + 4.0 * terms.len() as f64)
}

/// The kernel's lanes: vectors of four reals with fused multiply-adds (the prototype's `kernel`, impl-n fold_tabled.rs
/// l.1418–1461). `K` the complex sums taken, in the rows' order: 5 every row, 1 the value alone (`Taken`); the slope's
/// Chebyshev sum only where its row is taken. The terms outermost: a term's numbers are read once, in the order they
/// lie, eight elements at a time (`lanes_of`, the last four alone where `padded` is not a multiple of eight), the sums
/// read and written in memory around each; every element sees the same operations in the same order as with its sums
/// held in registers over all terms (same bits). Measured (pinned, padded 192, m = 5): the value rows alone of six
/// terms 1850 → 1110 ns, all ten rows 2650 → 2420 ns -- the table read as one stream instead of 2·m·terms streams
/// interleaved. Safety: the caller's bounds (`sum_terms`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn lanes<const K: usize>(src: &KernelSource, terms: &[Term], after: &[usize], levels: &mut [f64], sums: &mut [f64]) {
    let (m, padded) = (src.m, src.padded);
    let term_span = m * 2 * padded;
    let (tp, ap, lp) = (src.table.as_ptr(), sums.as_mut_ptr(), levels.as_mut_ptr());
    // A level: the taken rows of the sums as they stand.
    let snap = |mark: usize| {
        for row in 0..2 * K {
            std::ptr::copy_nonoverlapping(ap.add(row * padded), lp.add((mark * ROWS + row) * padded), padded);
        }
    };
    let mut mark = 0;
    // The levels taken after no term: the sums as they came in.
    while mark < after.len() && after[mark] == 0 {
        snap(mark);
        mark += 1;
    }
    let pairs = padded - padded % 8;
    for (ti, term) in terms.iter().enumerate() {
        let tb = tp.add(term.index * term_span);
        let mut e0 = 0;
        while e0 < pairs {
            lanes_of::<K, 2>(src, tb, ap, term, e0);
            e0 += 8;
        }
        if e0 < padded {
            lanes_of::<K, 1>(src, tb, ap, term, e0);
        }
        while mark < after.len() && after[mark] == ti + 1 {
            snap(mark);
            mark += 1;
        }
    }
}

/// One term on the W·4 elements from `e0`: x = Σ_d T_d·tab[d] (and y with T′_d), then the sums at those elements
/// ← sums + c·x (+ c·y, ∇c·x). `tb` the term's numbers, `ap` the sums. Safety: the caller's (`lanes`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn lanes_of<const K: usize, const W: usize>(src: &KernelSource, tb: *const f64, ap: *mut f64, term: &Term, e0: usize) {
    use std::arch::x86_64::{__m256d, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd};
    // y ← y + c·x on split reals: re += c.re·x.re − c.im·x.im, im += c.re·x.im + c.im·x.re.
    #[inline(always)]
    unsafe fn onto(y: &mut (__m256d, __m256d), c: C64, x: (__m256d, __m256d)) {
        let (cr, ci, nci) = (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im), _mm256_set1_pd(-c.im));
        y.0 = _mm256_fmadd_pd(cr, x.0, _mm256_fmadd_pd(nci, x.1, y.0));
        y.1 = _mm256_fmadd_pd(cr, x.1, _mm256_fmadd_pd(ci, x.0, y.1));
    }
    let (m, padded) = (src.m, src.padded);
    let (t, dt) = (src.t.as_ptr(), src.dt.as_ptr());
    let z = _mm256_setzero_pd();
    let (mut x, mut y): ([(__m256d, __m256d); W], [(__m256d, __m256d); W]) = ([(z, z); W], [(z, z); W]);
    for d in 0..m {
        let (td, tdd) = (_mm256_set1_pd(*t.add(d)), _mm256_set1_pd(*dt.add(d)));
        let row = tb.add(d * 2 * padded + e0);
        for w in 0..W {
            let (re, im) = (_mm256_loadu_pd(row.add(4 * w)), _mm256_loadu_pd(row.add(padded + 4 * w)));
            x[w].0 = _mm256_fmadd_pd(td, re, x[w].0);
            x[w].1 = _mm256_fmadd_pd(td, im, x[w].1);
            if K > 1 {
                y[w].0 = _mm256_fmadd_pd(tdd, re, y[w].0);
                y[w].1 = _mm256_fmadd_pd(tdd, im, y[w].1);
            }
        }
    }
    for w in 0..W {
        let at = |k: usize| ap.add(k * padded + e0 + 4 * w);
        let mut acc: [(__m256d, __m256d); K] = std::array::from_fn(|k| (_mm256_loadu_pd(at(2 * k)), _mm256_loadu_pd(at(2 * k + 1))));
        onto(&mut acc[0], term.c, x[w]);
        if K > 1 {
            onto(&mut acc[1], term.c, y[w]);
            for i in 0..3 {
                onto(&mut acc[2 + i], term.grad[i], x[w]);
            }
        }
        for (k, (re, im)) in acc.into_iter().enumerate() {
            _mm256_storeu_pd(at(2 * k), re);
            _mm256_storeu_pd(at(2 * k + 1), im);
        }
    }
}

/// The kernel's lanes without AVX2 and FMA: the same sums, element by element (the order of the operations per
/// element the same, unfused); `K` as the vector lanes'. Safety: the caller's bounds (`sum_terms`).
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
unsafe fn lanes<const K: usize>(src: &KernelSource, terms: &[Term], after: &[usize], levels: &mut [f64], sums: &mut [f64]) {
    let (m, padded) = (src.m, src.padded);
    let term_span = m * 2 * padded;
    let onto = |sums: &mut [f64], row: usize, e: usize, c: C64, x: (f64, f64)| {
        sums[row * padded + e] += c.re * x.0 - c.im * x.1;
        sums[(row + 1) * padded + e] += c.re * x.1 + c.im * x.0;
    };
    for e in 0..padded {
        let mut mark = 0;
        let snap = |sums: &[f64], levels: &mut [f64], mark: usize| {
            for row in 0..2 * K {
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
                y = (y.0 + src.dt[d] * re, y.1 + src.dt[d] * im);
            }
            onto(sums, 0, e, term.c, x);
            if K > 1 {
                onto(sums, 2, e, term.c, y);
                for i in 0..3 {
                    onto(sums, 4 + 2 * i, e, term.grad[i], x);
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
        let src = KernelSource { table: &tab, m, padded, t: &t, dt: &dt };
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
        let src = KernelSource { table: &tab, m, padded, t: &t, dt: &dt };
        let after = [0usize, 2, 2, 5];
        let mut levels = vec![0.0; after.len() * ROWS * padded];
        let mut all = vec![0.0; ROWS * padded];
        sum_terms_levels(&src, &terms, &after, &mut levels, &mut all, Taken::All);
        for (i, &a) in after.iter().enumerate() {
            let mut first = vec![0.0; ROWS * padded];
            sum_terms(&src, &terms[..a], &mut first);
            assert_eq!(&levels[i * ROWS * padded..(i + 1) * ROWS * padded], &first[..], "level after {a}");
        }
        let mut whole = vec![0.0; ROWS * padded];
        sum_terms(&src, &terms, &mut whole);
        assert_eq!(all, whole);
    }

    /// The values alone (`Taken::Values`) are the value rows of every row's pass, bit for bit, in the levels and the
    /// whole; the other rows are left as they were.
    #[test]
    fn kernel_values_alone_are_the_value_rows() {
        let (m, padded, nt) = (5usize, 8usize, 6usize);
        let tab = table(nt, m, padded);
        let t: Vec<f64> = (0..m).map(|d| 0.25 + 0.1 * d as f64).collect();
        let dt: Vec<f64> = (0..m).map(|d| 0.06 * d as f64).collect();
        let terms: Vec<Term> = (0..nt).map(|k| Term { index: k, c: C64::new(0.3 + 0.1 * k as f64, -0.2), grad: [C64::new(0.1, 0.2), C64::new(0.0, 0.3), C64::new(-0.2, 0.1)] }).collect();
        let src = KernelSource { table: &tab, m, padded, t: &t, dt: &dt };
        let after = [0usize, 1, 3, 6];
        let (mut levels, mut all) = (vec![0.0; after.len() * ROWS * padded], vec![0.5; ROWS * padded]);
        sum_terms_levels(&src, &terms, &after, &mut levels, &mut all, Taken::All);
        let (mut alone_levels, mut alone) = (vec![7.0; after.len() * ROWS * padded], vec![0.5; ROWS * padded]);
        sum_terms_levels(&src, &terms, &after, &mut alone_levels, &mut alone, Taken::Values);
        assert_eq!(&alone[..2 * padded], &all[..2 * padded], "the whole's values");
        assert!(alone[2 * padded..].iter().all(|&x| x == 0.5), "the other rows untouched");
        for i in 0..after.len() {
            let b = i * ROWS * padded;
            assert_eq!(&alone_levels[b..b + 2 * padded], &levels[b..b + 2 * padded], "level {i}'s values");
            assert!(alone_levels[b + 2 * padded..b + ROWS * padded].iter().all(|&x| x == 7.0), "level {i}'s other rows untouched");
        }
    }
}
