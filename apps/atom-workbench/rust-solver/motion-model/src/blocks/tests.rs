//! Tests of the block eigen-decomposition (spec `13_node.md` §6), on a small hand-made generator.

use motion_core::smaller;
use super::*;

/// A 10-state generator: ground 0..8 (small energies), excited 8, 9 at 50 − 3i rad/µs; 0, 1 ↔ 8 and 2 ↔ 9 coupled.
/// Its exact blocks {0, 1, 8}, {2, 9}, {3} … {7}. Every ground diagonal is shifted by 4.2e4 to stand where a light's
/// frame puts them (S.status 升级 6), so the centring matters.
pub(crate) fn generator() -> (Mat, Vec<Vec<usize>>) {
    let n = 10;
    let mut g = Mat { rows: n, cols: n, data: vec![C64 { re: 0.0, im: 0.0 }; n * n] };
    let lift = 4.2e4;
    for i in 0..8 {
        g.data[i * n + i] = C64 { re: lift + 0.3 * i as f64, im: 0.0 };
    }
    for e in 8..10 {
        g.data[e * n + e] = C64 { re: lift + 50.0, im: -3.0 };
    }
    let mut couple = |i: usize, j: usize, w: f64| {
        g.data[i * n + j] = C64 { re: w, im: 0.0 };
        g.data[j * n + i] = C64 { re: w, im: 0.0 };
    };
    couple(0, 8, 2.0);
    couple(1, 8, 1.5);
    couple(2, 9, 2.5);
    let blocks = vec![vec![0, 1, 8], vec![2, 9], vec![3], vec![4], vec![5], vec![6], vec![7]];
    (g, blocks)
}

/// The largest |(A·V − V·Λ)_ij| on a block, A the generator less `shift`.
fn residual(g: &Mat, block: &[usize], e: &Eig, shift: f64) -> f64 {
    let nb = block.len();
    let mut worst: f64 = 0.0;
    for i in 0..nb {
        for k in 0..nb {
            let mut s = C64::ZERO;
            for j in 0..nb {
                let mut a = g[(block[i], block[j])];
                if i == j {
                    a = a - C64::real(shift);
                }
                s = s.mul_add(a, e.right[(j, k)]);
            }
            s = s - e.right[(i, k)] * e.values[k];
            worst = worst.max(s.abs());
        }
    }
    worst
}

#[test]
fn decompose_satisfies_each_block() {
    let (g, blocks) = generator();
    let (be, work) = decompose(&g, &blocks).unwrap();
    assert_eq!(be.eig.eigs.len(), blocks.len());
    assert_eq!(be.shift, 0.0);
    assert!(work.0 > 0.0);
    let norm = 4.3e4;
    for (k, b) in blocks.iter().enumerate() {
        let r = residual(&g, b, &be.eig.eigs[k], 0.0);
        assert!(r <= 10.0 * b.len() as f64 * f64::EPSILON * norm, "block {k}: residual {r:e}");
        assert!(be.eig.eigs[k].kappa2.is_nan(), "no κ₂ made");
    }
}

#[test]
fn refine_ground_centres_and_keeps_the_ground_subspace() {
    let (g, blocks) = generator();
    let (mut be, _) = decompose(&g, &blocks).unwrap();
    let before: Vec<Vec<C64>> = be.eig.eigs.iter().map(|e| e.values.clone()).collect();
    let n_g: Vec<usize> = blocks.iter().map(|b| ground_locals(b).len()).collect();
    let work = refine_ground(&mut be, &g, &n_g).unwrap();
    assert!(work.0 > 0.0);
    let centre = ground_centre(&g);
    assert_eq!(be.shift, centre);
    for (k, b) in blocks.iter().enumerate() {
        let e = &be.eig.eigs[k];
        // The centred residual of every pair: far below ε·‖Ĝ₀‖ ≈ 1e-11 on the ground-like ones.
        let like = ground_like_of(e, &ground_locals(b));
        for col in 0..b.len() {
            let mut worst: f64 = 0.0;
            for i in 0..b.len() {
                let mut s = C64::ZERO;
                for j in 0..b.len() {
                    let mut a = g[(b[i], b[j])];
                    if i == j {
                        a = a - C64::real(centre);
                    }
                    s = s.mul_add(a, e.right[(j, col)]);
                }
                worst = worst.max((s - e.right[(i, col)] * e.values[col]).abs());
            }
            let bound = if like[col] { 1e-13 } else { 1e-10 };
            assert!(worst <= bound, "block {k}, column {col}: residual {worst:e}");
        }
        // W = V⁻¹.
        for i in 0..b.len() {
            for j in 0..b.len() {
                let mut s = C64::ZERO;
                for m in 0..b.len() {
                    s = s.mul_add(e.left[(i, m)], e.right[(m, j)]);
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((s - C64::real(want)).abs() <= 1e-12, "block {k}: (WV)_{i}{j} = {s:?}");
            }
        }
        // The values moved by −c_g, to the rounding of the original values (the Ritz step may reorder the
        // ground-like ones among themselves).
        for (a, v) in e.values.iter().enumerate() {
            let near = before[k].iter().map(|o| (*v - (*o - C64::real(centre))).abs()).fold(f64::INFINITY, smaller);
            assert!(near <= 1e-9, "block {k}, value {a}: {v:?} off the old values by {near:e}");
        }
    }
}
