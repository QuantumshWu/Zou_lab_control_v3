//! The decomposition's block pattern (spec `14_step.md` §4): the forms x†Mx the step reads on the start state -- the
//! predicted force and the start hazard -- summed on the pairs within the blocks alone.

use motion_core::C64;

/// The decomposition's blocks as the forms read them (AUDIT2_FINAL E15): per state its block's states, ascending.
/// Every generator, its decay and its gradients has no element between the blocks (the model's structure), so a form
/// is summed on these alone -- in the dense order, each skipped term an exact zero: the same bits.
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Pattern {
    pub n: usize,
    pub members: Vec<Vec<usize>>,
}

impl Pattern {
    /// The pattern of `blocks`, a partition of the n states. Work: none counted (set-up).
    pub fn of(blocks: &[Vec<usize>], n: usize) -> Pattern {
        let mut members = vec![Vec::new(); n];
        for b in blocks {
            let mut sorted = b.clone();
            sorted.sort_unstable();
            for &p in b {
                members[p] = sorted.clone();
            }
        }
        Pattern { n, members }
    }

    /// x†Mx for an n × n row-major M with no element between the blocks. Work: a `COMPLEX` a pair and n.
    pub fn form(&self, m: &[C64], x: &[C64]) -> C64 {
        let n = x.len();
        let mut s = C64::ZERO;
        for p in 0..n {
            let mut row = C64::ZERO;
            for &q in &self.members[p] {
                row = row.mul_add(m[p * n + q], x[q]);
            }
            s = s.mul_add(x[p].conj(), row);
        }
        s
    }

    /// `form` of three matrices on the same x side by side (three independent sums, each in `form`'s order: the same
    /// bits). Work: three `form`s.
    pub fn form3(&self, m: [&[C64]; 3], x: &[C64]) -> [C64; 3] {
        let n = x.len();
        let mut s = [C64::ZERO; 3];
        for p in 0..n {
            let mut row = [C64::ZERO; 3];
            for &q in &self.members[p] {
                let xq = x[q];
                for (r, mi) in row.iter_mut().zip(&m) {
                    *r = r.mul_add(mi[p * n + q], xq);
                }
            }
            let xc = x[p].conj();
            for (si, r) in s.iter_mut().zip(row) {
                *si = si.mul_add(xc, r);
            }
        }
        s
    }
}
