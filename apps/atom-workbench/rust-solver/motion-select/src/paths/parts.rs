//! The P/Q parts of the sector's coordinates (spec `16_refold_paths.md` §3, §9–§10): moves and the few products the
//! slow block's readings take. P is a list of pairs (place order of `Sector::pairs`); Q the rest, ascending, the
//! order of X's rows (`riccati::Fold`). Nothing here judges.

use motion_core::{Mat, Work, C64, COMPLEX};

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

/// Σ a_i·b_i (no conjugate: a functional on a coordinate). Work: n `COMPLEX`.
pub(crate) fn dot(a: &[C64], b: &[C64], work: &mut Work) -> C64 {
    let mut s = C64::ZERO;
    for (x, y) in a.iter().zip(b) {
        s = s.mul_add(*x, *y);
    }
    *work += Work(COMPLEX * a.len() as f64);
    s
}

/// The slow block's functional of a reading f (d) on the manifold lifted by Z (q × s): f_P + f_Q·Z (s).
/// Work: q·s `COMPLEX`.
pub(crate) fn slow_functional(f: &[C64], p: &[usize], q: &[usize], z: &Mat, work: &mut Work) -> Vec<C64> {
    let mut out = take(f, p);
    for (row, &qi) in q.iter().enumerate() {
        let fq = f[qi];
        for (j, o) in out.iter_mut().enumerate() {
            *o = o.mul_add(fq, z[(row, j)]);
        }
    }
    *work += Work(COMPLEX * (q.len() * p.len()) as f64);
    out
}

/// A + B elementwise into a new matrix. Work: `MOVED` per element.
pub(crate) fn sum(a: &Mat, b: &Mat) -> Mat {
    Mat { rows: a.rows, cols: a.cols, data: a.data.iter().zip(&b.data).map(|(x, y)| *x + *y).collect() }
}

/// A column vector as an n × 1 matrix.
pub(crate) fn column(v: &[C64]) -> Mat {
    Mat { rows: v.len(), cols: 1, data: v.to_vec() }
}

/// The largest modulus of a matrix's elements (a norm for the relative changes of the graphs). Work: per element
/// 3 + `DIVISION`.
pub(crate) fn max_abs(m: &Mat) -> f64 {
    m.data.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

/// ‖v‖₁. Work: per element 3 + `DIVISION`.
pub(crate) fn norm1(v: &[C64]) -> f64 {
    v.iter().map(|x| x.abs()).sum()
}
