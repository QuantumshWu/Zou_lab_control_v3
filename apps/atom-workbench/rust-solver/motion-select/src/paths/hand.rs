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
    /// LIMIT-G: the transfer block by block, K_X σ_XY K_Y† (a's and b's places the same layout: every block pair's
    /// b_X × b_Y matrix row by row, pair after pair). Work: two products a pair, counted.
    pub(crate) fn apply_blocks(&self, w: &[C64]) -> (Vec<C64>, Work) {
        let nb = self.sizes.len();
        let mut out = vec![C64::ZERO; w.len()];
        let mut work = Work::default();
        for x in 0..nb {
            for y in 0..nb {
                let first = self.start[x * nb + y];
                if first == usize::MAX {
                    continue;
                }
                let (bx, by) = (self.sizes[x], self.sizes[y]);
                let sigma = Mat { rows: bx, cols: by, data: w[first..first + bx * by].to_vec() };
                let (ks, w1) = Mat::mul(&self.k[x], &sigma);
                let ky_h = Mat { rows: by, cols: by, data: (0..by * by).map(|e| self.k[y][(e % by, e / by)].conj()).collect() };
                let (r, w2) = Mat::mul(&ks, &ky_h);
                work += w1 + w2;
                out[first..first + bx * by].copy_from_slice(&r.data);
            }
        }
        (out, work)
    }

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
    if std::env::var("ZLC_HANDSPARSE").is_ok() {
        if let (Kind::Slow(s), Some(z)) = (&a.kind, z) {
            let fast = sparse(t, a.sector.dimension, s.p(), &s.q, z);
            if std::env::var("ZLC_HANDCHECK").is_ok() {
                // LIMIT-G round 8 research: the dense form beside it, element by element.
                let (m, _) = dense_matrix(t, a, Some(z));
                let mut most: f64 = 0.0;
                let mut size: f64 = 0.0;
                for (x, y) in m.data.iter().zip(&fast.0.data) {
                    most = most.max((*x - *y).norm_sqr().sqrt());
                    size = size.max(x.norm_sqr().sqrt());
                }
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 500 == 0 {
                    eprintln!("HANDCHECK {}x{}: max |dense - sparse| {most:.3e} of max |T| {size:.3e}", m.rows, m.cols);
                }
            }
            return fast;
        }
    }
    dense_matrix(t, a, z)
}

/// LIMIT-G round 8 (ZLC_HANDSPARSE): T = M_{P,P} + M_{P,Q}·Z from M_P's own structure -- row (a′, b′) holds only its
/// block pair's b_X·b_Y elements K_X[a′, i]·conj(K_Y[b′, j]), so a row's product with Z is those elements times their
/// rows of Z, not a dense s_b × q times q × s_a product over the zeros. What is made: per row its pair's elements,
/// each a P column's sum or an axpy of Z's row. Work: Σ_rows b_X·b_Y·(1 + s_a·[in Q]) `COMPLEX`, counted.
fn sparse(t: &Transfer, d: usize, p: &[usize], q: &[usize], z: &Mat) -> (Mat, Work) {
    // Each of a's places: its column in P, or its row of Z.
    const NONE: usize = usize::MAX;
    let mut in_p = vec![NONE; d];
    let mut in_q = vec![NONE; d];
    for (j, &place) in p.iter().enumerate() {
        in_p[place] = j;
    }
    for (j, &place) in q.iter().enumerate() {
        in_q[place] = j;
    }
    let sa = p.len();
    let nb = t.sizes.len();
    let mut out = Mat::zeros(t.rows.len(), sa);
    let mut prod = vec![C64::ZERO; sa];
    let mut count = 0usize;
    for (r, &(ra, rb)) in t.rows.iter().enumerate() {
        let (x, y) = (t.block_of[ra], t.block_of[rb]);
        let first = t.start[x * nb + y];
        if first == usize::MAX {
            continue;
        }
        let (la, lb) = (t.local[ra], t.local[rb]);
        let (kx, ky) = (&t.k[x], &t.k[y]);
        let by = t.sizes[y];
        prod.iter_mut().for_each(|v| *v = C64::ZERO);
        let row = &mut out.data[r * sa..(r + 1) * sa];
        for i in 0..t.sizes[x] {
            let ki = kx[(la, i)];
            for jj in 0..by {
                let place = first + i * by + jj;
                let m = ki * ky[(lb, jj)].conj();
                if in_q[place] != NONE {
                    let zr = &z.data[in_q[place] * sa..(in_q[place] + 1) * sa];
                    for (o, &zv) in prod.iter_mut().zip(zr) {
                        *o = o.mul_add(m, zv);
                    }
                    count += sa;
                } else if in_p[place] != NONE {
                    row[in_p[place]] += m;
                }
                count += 1;
            }
        }
        for (o, v) in row.iter_mut().zip(&prod) {
            *o += *v;
        }
    }
    (out, Work(COMPLEX * count as f64))
}

fn dense_matrix(t: &Transfer, a: &Site, z: Option<&Mat>) -> (Mat, Work) {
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
