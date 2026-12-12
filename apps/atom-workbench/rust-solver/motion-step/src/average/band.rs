//! Banded LU with partial pivoting for the held average's preconditioner.
//! A pivot comes from at most w rows below the diagonal, so U can reach 2w columns
//! to the right. The multipliers stay where they were made. A solve replays the
//! row exchanges and eliminations in order, keeping L within the original band.

use motion_core::C64;

pub(super) struct Band {
    width: usize,
    stride: usize,
    /// Row i has its diagonal at i * stride + width.
    data: Vec<C64>,
    /// Per column, the pivot row and the exclusive right end of the pivot row.
    steps: Vec<(usize, usize)>,
}

impl Band {
    pub(super) fn new(n: usize, bandwidth: usize) -> Self {
        let width = bandwidth.min(n.saturating_sub(1));
        let stride = width + 1 + (2 * width).min(n.saturating_sub(1));
        Self { width, stride, data: vec![C64::ZERO; n * stride], steps: vec![(0, 0); n] }
    }

    pub(super) fn add(&mut self, i: usize, j: usize, z: C64) {
        assert!(i < self.steps.len() && j < self.steps.len() && i.abs_diff(j) <= self.width);
        self.data[i * self.stride + self.width + j - i] += z;
    }

    /// Factor in place. Column k can bring in the original upper band of the
    /// pivot row or fill left by an earlier step, whichever extends further.
    pub(super) fn factor(&mut self) -> Result<(), String> {
        let (n, w, stride) = (self.steps.len(), self.width, self.stride);
        let mut end = 0;
        for k in 0..n {
            let diag = k * stride + w;
            let below = w.min(n - 1 - k);
            let mut pivot = k;
            let mut best = 0.0;
            for d in 0..=below {
                let size = self.data[diag + d * (stride - 1)].abs();
                if !size.is_finite() {
                    return Err(format!("带状预条件矩阵出现非有限值（第 {k} 列）"));
                }
                if size > best {
                    pivot = k + d;
                    best = size;
                }
            }
            if best == 0.0 {
                return Err(format!("带状预条件矩阵奇异（第 {k} 列）"));
            }
            end = end.max((pivot + w + 1).min(n));
            self.steps[k] = (pivot, end);
            let span = end - k;
            if pivot != k {
                let offset = (pivot - k) * (stride - 1);
                for j in diag..diag + span {
                    self.data.swap(j, j + offset);
                }
            }
            let (top, rest) = self.data.split_at_mut((k + 1) * stride);
            let u = &top[diag..diag + span];
            for (d, row) in rest.chunks_exact_mut(stride).take(below).enumerate() {
                let at = w - 1 - d;
                if row[at] == C64::ZERO {
                    continue;
                }
                let l = row[at] / u[0];
                row[at] = l;
                for (x, y) in row[at + 1..at + span].iter_mut().zip(&u[1..]) {
                    *x -= l * *y;
                }
            }
        }
        Ok(())
    }

    /// Overwrite b with the solution using the factors and exchanges above.
    pub(super) fn solve(&self, b: &mut [C64]) {
        let (n, w, stride) = (self.steps.len(), self.width, self.stride);
        assert_eq!(b.len(), n);
        for (k, &(pivot, _)) in self.steps.iter().enumerate() {
            b.swap(k, pivot);
            let x = b[k];
            let diag = k * stride + w;
            for (d, y) in b[k + 1..(k + w + 1).min(n)].iter_mut().enumerate() {
                *y -= self.data[diag + (d + 1) * (stride - 1)] * x;
            }
        }
        for (k, &(_, end)) in self.steps.iter().enumerate().rev() {
            let diag = k * stride + w;
            let mut x = b[k];
            for (u, y) in self.data[diag + 1..diag + end - k].iter().zip(&b[k + 1..end]) {
                x -= *u * *y;
            }
            b[k] = x / self.data[diag];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use motion_core::{Lu, Mat};

    #[test]
    fn band_pivot_fill_and_repeated_solves_match_dense_lu() {
        let n = 12_usize;
        for w in [0, 1, 2, 3, n - 1] {
            let mut band = Band::new(n, w);
            let mut a = Mat::zeros(n, n);
            for i in 0..n {
                for j in i.saturating_sub(w)..(i + w + 1).min(n) {
                    // The first pivot is at the bottom of the band. Its right
                    // edge becomes fill at column 2w whenever that column exists.
                    let z = if i == j + w {
                        C64::new(-0.25, 1.5)
                    } else if j == i + w {
                        C64::new(1.0, 0.5)
                    } else if i == j {
                        C64::new(0.25, -0.125)
                    } else {
                        C64::new(0.015625, 0.03125)
                    };
                    a[(i, j)] = z;
                    band.add(i, j, z.scale(0.5));
                    band.add(i, j, z.scale(0.5));
                }
            }
            band.factor().unwrap();
            assert_eq!(band.steps[0].0, w);
            let lu = Lu::factor(&a).unwrap().0;
            for sign in [-1.0, 1.0] {
                let mut rhs = Mat::zeros(n, 1);
                for (i, x) in rhs.data.iter_mut().enumerate() {
                    *x = C64::new(i as f64, sign);
                }
                let expected = lu.solve(&rhs).0;
                band.solve(&mut rhs.data);
                for (&x, &y) in rhs.data.iter().zip(&expected.data) {
                    assert!((x - y).abs() <= 1e-12 * (1.0 + y.abs()), "bandwidth {w}: {x:?} vs {y:?}");
                }
            }
        }
    }

    #[test]
    fn band_rejects_singular_column() {
        let mut a = Band::new(3, 1);
        a.add(0, 0, C64::ONE);
        a.add(2, 2, C64::I);
        assert!(a.factor().is_err());
    }
}
