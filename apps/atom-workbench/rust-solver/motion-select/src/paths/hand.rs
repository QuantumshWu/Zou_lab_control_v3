//! The hand-over between adjacent nodes (spec `16_refold_paths.md` §9.6; owner of "交接、温度扫描的交接矩阵 T",
//! `20_ownership.md`): at a cell boundary a state passes from node a to node b by the next node's dressed basis, its
//! slow components taken directly, no Y projection.
//!
//! K_X = W_{b,X}·V_{a,X} per block (b_X³); M_P[(a′b′),(ab)] = K_X[a′,a]·conj(K_Y[b′,b]) on P_b's s rows (s·d elements;
//! all d rows where b is on the whole sector); σ_b = M_P·[x; Z_a(δ)·x], δ the boundary's offset from node a and Z_a
//! the variant's lift (none on a's whole sector). The value variant also forms T = M_{P,P} + M_{P,Q}·Z_a(δ)
//! (s_b × s_a), written into the scan record.

use super::parts::assemble;
use super::site::{Kind, Site};
use motion_core::{Mat, Work, C64, COMPLEX};

/// K_X per block, the dressed states' numbering, a's places by block pair, b's rows.
pub(crate) struct Transfer {
    k: Vec<Mat>,
    sizes: Vec<usize>,
    block_of: Vec<usize>,
    local: Vec<usize>,
    /// Per block pair (X, Y) of a's sector its first place, usize::MAX where not a member.
    start: Vec<usize>,
    /// b's rows (its P's places, or every place) as dressed pairs (a′, b′).
    rows: Vec<(usize, usize)>,
}

/// The dressed states' block and local index, and each block's size.
fn numbering(site: &Site) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let sizes: Vec<usize> = site.eig.eig.blocks.iter().map(|b| b.len()).collect();
    let mut block_of = Vec::new();
    let mut local = Vec::new();
    for (x, &bx) in sizes.iter().enumerate() {
        for l in 0..bx {
            block_of.push(x);
            local.push(l);
        }
    }
    (block_of, local, sizes)
}

impl Transfer {
    /// The transfer from a to b. Err where the two nodes' blocks differ. Work: Σ_X b_X³, counted.
    pub(crate) fn of(a: &Site, b: &Site) -> Result<(Transfer, Work), String> {
        let (block_of, local, sizes) = numbering(a);
        if numbering(b).2 != sizes {
            return Err("adjacent nodes on different blocks".into());
        }
        let mut work = Work::default();
        let mut k = Vec::with_capacity(sizes.len());
        for x in 0..sizes.len() {
            let (m, w) = Mat::mul(&b.eig.eig.eigs[x].left, &a.eig.eig.eigs[x].right);
            work += w;
            k.push(m);
        }
        let nb = sizes.len();
        let mut start = vec![usize::MAX; nb * nb];
        for (place, &(da, db)) in a.sector.pairs().iter().enumerate() {
            let e = &mut start[block_of[da] * nb + block_of[db]];
            if *e == usize::MAX {
                *e = place;
            }
        }
        let pairs = b.sector.pairs();
        let rows = match &b.kind {
            Kind::Slow(s) => s.p().iter().map(|&i| pairs[i]).collect(),
            Kind::Whole(_) => pairs.to_vec(),
        };
        Ok((Transfer { k, sizes, block_of, local, start, rows }, work))
    }

    /// M_P itself, dense (s_b × d_a): row (a′, b′)'s elements K_X[a′, i]·conj(K_Y[b′, j]) at a's places of the pair
    /// (X, Y). Work: Σ_rows b_X·b_Y `COMPLEX`, counted.
    pub(crate) fn dense(&self, d: usize) -> (Mat, Work) {
        let nb = self.sizes.len();
        let mut m = Mat::zeros(self.rows.len(), d);
        let mut count = 0usize;
        for (r, &(ra, rb)) in self.rows.iter().enumerate() {
            let (x, y) = (self.block_of[ra], self.block_of[rb]);
            let first = self.start[x * nb + y];
            if first == usize::MAX {
                continue;
            }
            let (la, lb) = (self.local[ra], self.local[rb]);
            let (kx, ky) = (&self.k[x], &self.k[y]);
            let by = self.sizes[y];
            for i in 0..self.sizes[x] {
                let ki = kx[(la, i)];
                for j in 0..by {
                    m[(r, first + i * by + j)] = ki * ky[(lb, j)].conj();
                }
            }
            count += self.sizes[x] * by;
        }
        (m, Work(COMPLEX * count as f64))
    }

    /// σ_b = M_P·w of a full coordinate w on a's places (d_a). Work: Σ_rows b_X·b_Y `COMPLEX`, counted.
    pub(crate) fn apply(&self, w: &[C64]) -> (Vec<C64>, Work) {
        let nb = self.sizes.len();
        let mut out = Vec::with_capacity(self.rows.len());
        let mut count = 0usize;
        for &(ra, rb) in &self.rows {
            let (x, y) = (self.block_of[ra], self.block_of[rb]);
            let first = self.start[x * nb + y];
            if first == usize::MAX {
                out.push(C64::ZERO);
                continue;
            }
            let (la, lb) = (self.local[ra], self.local[rb]);
            let (kx, ky) = (&self.k[x], &self.k[y]);
            let by = self.sizes[y];
            let mut acc = C64::ZERO;
            for i in 0..self.sizes[x] {
                let ki = kx[(la, i)];
                let mut inner = C64::ZERO;
                for j in 0..by {
                    inner = inner.mul_add(ky[(lb, j)].conj(), w[first + i * by + j]);
                }
                acc = acc.mul_add(ki, inner);
            }
            count += self.sizes[x] * by;
            out.push(acc);
        }
        (out, Work(COMPLEX * count as f64))
    }
}

/// A state x on node a's coordinates lifted to its full coordinate: [x; Z·x] on the slow block, x on the whole
/// sector. Work: q·s, counted.
pub(crate) fn full(a: &Site, x: &[C64], z: Option<&Mat>) -> (Vec<C64>, Work) {
    match (&a.kind, z) {
        (Kind::Slow(s), Some(z)) => {
            let (xq, w) = z.apply(x);
            (assemble(a.sector.dimension, s.p(), &s.q, x, &xq), w)
        }
        _ => (x.to_vec(), Work::default()),
    }
}

/// T = M_P·[I; Z] = M_{P,P} + M_{P,Q}·Z (s_b × s_a), the value variant's hand-over matrix: M_P made dense once and
/// one product (M_P itself on a's whole sector). Work: M_P's elements, the product and the sum, counted.
pub(crate) fn matrix(t: &Transfer, a: &Site, z: Option<&Mat>) -> (Mat, Work) {
    let (mp, mut work) = t.dense(a.sector.dimension);
    let (Kind::Slow(s), Some(z)) = (&a.kind, z) else { return (mp, work) };
    let columns = |of: &[usize]| -> Mat {
        let mut c = Mat::zeros(mp.rows, of.len());
        for r in 0..mp.rows {
            for (j, &place) in of.iter().enumerate() {
                c[(r, j)] = mp[(r, place)];
            }
        }
        c
    };
    let (mpp, mpq) = (columns(s.p()), columns(&s.q));
    let (prod, w) = Mat::mul(&mpq, z);
    work += w;
    let data = mpp.data.iter().zip(&prod.data).map(|(x, y)| *x + *y).collect();
    work += Work(motion_core::MOVED * (mpp.rows * mpp.cols) as f64);
    (Mat { rows: mpp.rows, cols: mpp.cols, data }, work)
}
