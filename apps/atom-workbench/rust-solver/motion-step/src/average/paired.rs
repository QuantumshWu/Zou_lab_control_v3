//! For real shifts the physical resolvent commutes with the involution
//! X[h] ↦ X[−h]†. Its fixed space is real. Store one complex block per pair,
//! and divide the zero block by √2: the real scalar product is then exactly
//! half the full one. The common scale cancels from all relative tolerances.

use super::{C64, Field, Lattice, UNIT_ROUNDOFF};
use motion_core::Vector;
use rayon::prelude::*;
use std::borrow::Cow;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

pub(super) fn symmetric(lattice: &Lattice, n: usize, x: &Field) -> bool {
    let mut difference = 0.0;
    for (h, row) in x.iter().enumerate().filter(|(_, b)| !b.is_empty()) {
        let Some(other) = x.get(lattice.opposite[h]).filter(|b| !b.is_empty()) else { return false };
        for i in 0..n {
            for j in 0..n {
                difference += (row[i * n + j] - other[j * n + i].conj()).norm_sqr();
            }
        }
    }
    difference.sqrt() <= UNIT_ROUNDOFF.sqrt() * x.norm()
}

pub(super) fn pack(lattice: &Lattice, n: usize, x: &mut Field) {
    for (h, row) in x.iter_mut().enumerate().filter(|(_, b)| !b.is_empty()) {
        if h == 0 {
            for i in 0..n {
                for j in 0..=i {
                    let y = (row[i * n + j] + row[j * n + i].conj()).scale(0.5 * FRAC_1_SQRT_2);
                    row[i * n + j] = y;
                    row[j * n + i] = y.conj();
                }
            }
        } else if !lattice.representative(h) {
            *row = Vec::new();
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Layout {
    Full,
    Half,
    Packed,
}

/// The search can read both signs but only computes one. Borrow every
/// retained block and reconstruct the other sign only for this application.
/// The optical leg is already in physical units and needs no rescaling.
pub(super) fn sources<'a>(lattice: &Lattice, n: usize, x: &'a Field, layout: Layout) -> Vec<Cow<'a, [C64]>> {
    if layout == Layout::Full {
        return x.iter().map(|b| Cow::Borrowed(b.as_slice())).collect();
    }
    // Each pair is registered consecutively, representative first. A field
    // may have dropped trailing empty blocks, including the last partner.
    let len = lattice.opposite[..x.len()].last().map_or(0, |t| t + 1).max(x.len());
    (0..len).into_par_iter().map(|h| {
        if lattice.representative(h) {
            let row = x[h].as_slice();
            return if h == 0 && layout == Layout::Packed {
                Cow::Owned(row.iter().map(|z| z.scale(SQRT_2)).collect())
            } else {
                Cow::Borrowed(row)
            };
        }
        let row = &x[lattice.opposite[h]];
        if row.is_empty() {
            return Cow::Borrowed(&[][..]);
        }
        let mut other = vec![C64::ZERO; n * n];
        for i in 0..n {
            for j in 0..n {
                other[i * n + j] = row[j * n + i].conj();
            }
        }
        Cow::Owned(other)
    }).collect()
}

/// Freeze the trial support after observing two applications. The first
/// application is kept in full. On the second, the sum of squared norms of
/// newly omitted pairs cannot exceed tolerance² times the image norm².
/// The mask contains the RHS and the entire first image, so both initial
/// Arnoldi columns are identical to using this one projection from the start.
pub(super) struct Support {
    active: Vec<bool>,
    observed: usize,
}

impl Support {
    pub(super) fn new(rhs: &Field) -> Self {
        Self { active: rhs.iter().map(|r| !r.is_empty()).collect(), observed: 0 }
    }

    pub(super) fn project(&mut self, field: &mut Field, tolerance: f64) {
        if self.observed < 2 {
            let threshold = if self.observed == 0 { 0.0 } else {
                let count = field.iter().filter(|b| !b.is_empty()).count().max(1);
                field.norm() * tolerance / (count as f64).sqrt()
            };
            self.active.resize(self.active.len().max(field.len()), false);
            for (on, row) in self.active.iter_mut().zip(&*field) {
                if !*on && !row.is_empty() && (threshold == 0.0 || row.norm() > threshold) {
                    *on = true;
                }
            }
            self.observed += 1;
        }
        for (h, row) in field.iter_mut().enumerate() {
            if !self.contains(h) {
                *row = Vec::new();
            }
        }
    }

    pub(super) fn contains(&self, h: usize) -> bool {
        self.active.get(h).copied().unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_first_pair_round_trips_and_preserves_relative_norms() {
        let mut l = Lattice::new(&[0]);
        let minus = l.a_move(vec![-1], -1.25);
        let plus = l.a_move(vec![1], 1.25);
        let m = l.reach(0, minus);
        let p = l.reach(0, plus);
        assert!(l.representative(m));
        assert_eq!(l.opposite[p], m);
        assert_eq!(l.omega[p], -l.omega[m]);
        assert_eq!(l.reach(p, minus), 0);
        let mut x = vec![Vec::new(); l.opposite.len()];
        x[0] = vec![C64::ONE, C64::I, -C64::I, C64::real(2.0)];
        x[m] = vec![C64::I, C64::real(3.0), C64::ZERO, C64::ONE];
        x[p] = vec![-C64::I, C64::ZERO, C64::real(3.0), C64::ONE];
        assert!(symmetric(&l, 2, &x));
        let mut q = x.clone();
        pack(&l, 2, &mut q);
        assert!(q.pop().unwrap().is_empty());
        assert!((x.norm() - SQRT_2 * q.norm()).abs() < 1e-14);
        let mut restored: Field = sources(&l, 2, &q, Layout::Packed).into_iter().map(|v| v.into_owned()).collect();
        restored.axpy(-C64::ONE, &x);
        assert!(restored.norm() < 1e-14);
        x[p][2] += C64::I;
        assert!(!symmetric(&l, 2, &x));
    }

    #[test]
    fn equal_numerical_beats_do_not_merge_distinct_coordinates() {
        let mut l = Lattice::new(&[0, 1]);
        let d = l.a_move(vec![1, -1], 0.0);
        let h = l.reach(0, d);
        assert_ne!(h, 0);
        assert_ne!(l.opposite[h], h);
        assert_eq!(l.opposite[0], 0);
    }

    #[test]
    fn support_keeps_the_first_image_and_freezes_after_the_second() {
        let tiny = vec![C64::real(1e-8)];
        let mut support = Support::new(&vec![tiny.clone()]);
        let mut image = vec![Vec::new(), tiny.clone()];
        support.project(&mut image, 1e-4);
        assert_eq!(image[1], tiny);
        let mut next = vec![vec![C64::ONE], tiny.clone(), tiny, vec![C64::real(0.01)]];
        support.project(&mut next, 1e-4);
        assert!(next[2].is_empty());
        assert!(support.contains(0) && support.contains(1) && support.contains(3));
        next[2].push(C64::ONE);
        next.push(vec![C64::I]);
        support.project(&mut next, 1e-4);
        assert!(next[2].is_empty() && next[4].is_empty());
    }
}
