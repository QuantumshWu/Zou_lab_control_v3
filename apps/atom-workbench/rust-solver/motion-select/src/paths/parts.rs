//! The P/Q parts of the sector's coordinates (spec `16_refold_paths.md` §3, §9–§10): moves and the few products the
//! slow block's readings take. P is a list of pairs (place order of `Sector::pairs`); Q the rest, ascending, the
//! order of X's rows (`riccati::Fold`). Nothing here judges.

use motion_core::{Mat, Work, C64};

/// v's entries at `idx`.
pub(crate) fn take(v: &[C64], idx: &[usize]) -> Vec<C64> {
    idx.iter().map(|&i| v[i]).collect()
}

/// The submatrix of `m` on `rows` × `cols`.
pub(crate) fn sub(m: &Mat, rows: &[usize], cols: &[usize]) -> Mat {
    let mut out = Mat { rows: rows.len(), cols: cols.len(), data: Vec::with_capacity(rows.len() * cols.len()) };
    for &i in rows {
        for &j in cols {
            out.data.push(m[(i, j)]);
        }
    }
    out
}

/// The full vector (d) of its P and Q parts.
pub(crate) fn assemble(d: usize, p: &[usize], q: &[usize], xp: &[C64], xq: &[C64]) -> Vec<C64> {
    let mut v = vec![C64::ZERO; d];
    for (&i, &x) in p.iter().zip(xp) {
        v[i] = x;
    }
    for (&i, &x) in q.iter().zip(xq) {
        v[i] = x;
    }
    v
}

/// `slow_functional` of several readings f (rows of d) on one lift Z: F_P + F_Q·Z (one product). Work: the
/// product, counted.
pub(crate) fn slow_functionals(fs: &[Vec<C64>], p: &[usize], q: &[usize], z: &Mat, work: &mut Work) -> Vec<Vec<C64>> {
    let fq = Mat { rows: fs.len(), cols: q.len(), data: fs.iter().flat_map(|f| q.iter().map(move |&i| f[i])).collect() };
    let (prod, w) = Mat::mul(&fq, z);
    *work += w;
    fs.iter().enumerate().map(|(r, f)| take(f, p).iter().enumerate().map(|(j, x)| *x + prod[(r, j)]).collect()).collect()
}

/// A + B elementwise into a new matrix. Work: `MOVED` per element.
pub(crate) fn sum(a: &Mat, b: &Mat) -> Mat {
    Mat { rows: a.rows, cols: a.cols, data: a.data.iter().zip(&b.data).map(|(x, y)| *x + *y).collect() }
}

/// A column vector as an n × 1 matrix.
pub(crate) fn column(v: &[C64]) -> Mat {
    Mat { rows: v.len(), cols: 1, data: v.to_vec() }
}
