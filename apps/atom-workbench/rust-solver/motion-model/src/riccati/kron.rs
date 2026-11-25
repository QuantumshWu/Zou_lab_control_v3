//! The refill's landing B in its Kronecker form, and the fast block Λ_F kept through it (spec `16_refold_paths.md`
//! §2–§3; PLAN_FINAL §3.7 "B 用 Kronecker", 9; the prototype's `Dressed::land` and `Dual::fast`).
//!
//! B_(ab),(ij) = W_ai·W_bj* on the bare ground pairs (i, j), i, j < g: on a column w (r = g²) of ground-pair values,
//! B·w is the n × n matrix U·w̃·U† read at the places (a, b), U = W's ground columns (n × g), w̃_ij = w_(ij). A
//! column costs n·g² + (places)·g `COMPLEX`, against d·r dense: B is never formed for the products.
//!
//! Λ_F = diag(μ_F) + B_F·V (q × q, V = C_F + C_S·Y r × q) is rank r past its diagonal: it is kept so and solved by
//! Woodbury through r, Λ_F⁻¹ = D⁻¹ − D⁻¹B_F·K⁻¹·V·D⁻¹, K = I_r + V·D⁻¹·B_F (D = diag(μ_F)); its transpose with Kᵀ.
//! No q × q matrix is made (the prototype's "every product through the recycling's rank, none F × F").

use super::Basis;
use motion_core::{Lu, Mat, Work, COMPLEX, C64, DIVISION, MOVED};
use std::sync::Arc;

impl Basis {
    /// U[a][i] = W_ai, i < g.
    #[inline]
    fn u(&self, a: usize, i: usize) -> C64 {
        self.w[(a, i)]
    }

    /// B·w on the places `rows` (the sector's place indices): w r × k on the sector's ground pairs, the result
    /// rows.len() × k. Pair by pair (spec 16 §2: B acts as U_X·w̃·U_Y† on each member pair (X, Y), U_X = W's rows of
    /// X's dressed states on X's ground states): T = U_X·[w̃_1 … w̃_k] (b_X × g_Y·k); then, for many rows, per dressed
    /// state a of X one product Ū_Y·T_a (b_Y × g_Y times g_Y × k, T_a[l, j] = T[a, j·g_Y + l]), the pair's places
    /// (a, ·) as rows put straight where they go (`land_full`); for few (the slow set), each place read directly.
    /// Work: per pair b_X·g_X·g_Y·k + b_X·b_Y·g_Y·k (or rows·g_Y·k), and the moves.
    pub(super) fn land(&self, w: &Mat, rows: &[usize]) -> (Mat, Work) {
        let g = self.g;
        let k = w.cols;
        let d = self.full.len();
        debug_assert_eq!(w.rows, self.ground.len(), "a column of the sector's ground pairs");
        let mut out = Mat::zeros(rows.len(), k);
        if 4 * rows.len() >= d {
            let mut at = vec![usize::MAX; d];
            for (row, &place) in rows.iter().enumerate() {
                at[place] = row;
            }
            let work = self.land_full(w, |place, values| {
                let row = at[place];
                if row != usize::MAX {
                    out.data[row * k..(row + 1) * k].copy_from_slice(values);
                }
            });
            return (out, work);
        }
        let mut work = Work::default();
        let grounds = self.grounds();
        let mut ts: Vec<Option<(Mat, Mat)>> = Vec::with_capacity(self.pair_blocks.len());
        for &(x, y, _) in &self.pair_blocks {
            let (gx, gy) = (&grounds[x], &grounds[y]);
            if gx.is_empty() || gy.is_empty() {
                ts.push(None);
                continue;
            }
            let (t, w1) = self.landed_left(w, x, y, &grounds);
            work += w1;
            ts.push(Some((t, self.u_of(y, &grounds))));
        }
        for (row, &place) in rows.iter().enumerate() {
            let pi = self.pair_blocks.partition_point(|&(_, _, o)| o <= place) - 1;
            let (_, y, offset) = self.pair_blocks[pi];
            let Some((t, uy)) = &ts[pi] else { continue };
            let by = self.blocks[y].1;
            let (a, b) = ((place - offset) / by, (place - offset) % by);
            let ng = uy.cols;
            for j in 0..k {
                let mut s = C64::ZERO;
                for l in 0..ng {
                    s = s.mul_add(t[(a, j * ng + l)], uy[(b, l)].conj());
                }
                out[(row, j)] = s;
            }
        }
        work += Work(COMPLEX * (rows.len() * k * g) as f64);
        (out, work)
    }

    /// B·w on the slow places `p` and the fast places `f` apart, one landing for both, each place's row put straight
    /// into its part (`land_full`). Work: `land_full`'s.
    pub(super) fn land_parts(&self, w: &Mat, p: &[usize], f: &[usize]) -> (Mat, Mat, Work) {
        let (mut ps, mut fs) = (Mat::default(), Mat::default());
        let work = self.land_parts_into(w, p, f, &mut ps, &mut fs);
        (ps, fs, work)
    }

    /// `land_parts` into the caller's `ps` and `fs` (shaped on their own buffers, reused over a fixed point's steps).
    /// Work: `land_full`'s.
    pub(super) fn land_parts_into(&self, w: &Mat, p: &[usize], f: &[usize], ps: &mut Mat, fs: &mut Mat) -> Work {
        let k = w.cols;
        let d = self.full.len();
        // Per place: its part (0 slow, 1 fast) and row there.
        let mut at = vec![(u8::MAX, 0usize); d];
        for (row, &place) in p.iter().enumerate() {
            at[place] = (0, row);
        }
        for (row, &place) in f.iter().enumerate() {
            at[place] = (1, row);
        }
        for (m, rows) in [(&mut *ps, p.len()), (&mut *fs, f.len())] {
            m.rows = rows;
            m.cols = k;
            m.data.clear();
            m.data.resize(rows * k, C64::ZERO);
        }
        self.land_full(w, |place, values| {
            let (part, row) = at[place];
            let dst = match part {
                0 => &mut ps.data,
                1 => &mut fs.data,
                _ => return,
            };
            dst[row * k..(row + 1) * k].copy_from_slice(values);
        })
    }

    /// Per block its ground states (node indices below g).
    fn grounds(&self) -> Vec<Vec<usize>> {
        self.blocks.iter().map(|&(s, b)| (s..s + b).map(|a| self.states[a]).filter(|&i| i < self.g).collect()).collect()
    }

    /// U_X (b_X × g_X): W's rows of X's dressed states on X's ground states.
    fn u_of(&self, x: usize, grounds: &[Vec<usize>]) -> Mat {
        let (s, b) = self.blocks[x];
        let gx = &grounds[x];
        let mut m = Mat::zeros(b, gx.len());
        for a in 0..b {
            for (c, &i) in gx.iter().enumerate() {
                m[(a, c)] = self.u(s + a, i);
            }
        }
        m
    }

    /// T = U_X·[w̃_1 … w̃_k] (b_X × g_Y·k) of the member pair (X, Y): w̃_j the column j of w on the pair's ground pairs.
    /// Work: b_X·g_X·g_Y·k `COMPLEX` and g_X·g_Y·k moves.
    fn landed_left(&self, w: &Mat, x: usize, y: usize, grounds: &[Vec<usize>]) -> (Mat, Work) {
        let (g, k) = (self.g, w.cols);
        let (gx, gy) = (&grounds[x], &grounds[y]);
        let mut wide = Mat::zeros(gx.len(), gy.len() * k);
        for (ci, &i) in gx.iter().enumerate() {
            for (cl, &l) in gy.iter().enumerate() {
                let gi = self.ground_at[i * g + l];
                if gi == usize::MAX {
                    continue;
                }
                for j in 0..k {
                    wide.data[ci * gy.len() * k + j * gy.len() + cl] = w.data[gi * k + j];
                }
            }
        }
        let (t, w1) = Mat::mul(&self.u_of(x, grounds), &wide);
        (t, w1 + Work(MOVED * (gx.len() * gy.len() * k) as f64))
    }

    /// B·w on every place, each place's row (k values) handed to `put` with its place index. Per member pair (X, Y):
    /// T = U_X·w̃ (`landed_left`), then per dressed state a of X the pair's places (a, ·) as Ū_Y·T_a (b_Y × k). Work:
    /// per pair b_X·g_X·g_Y·k + b_X·b_Y·g_Y·k `COMPLEX`, the gathers' b_X·g_Y·k and the rows' b_X·b_Y·k moves.
    fn land_full(&self, w: &Mat, mut put: impl FnMut(usize, &[C64])) -> Work {
        let k = w.cols;
        let mut work = Work::default();
        let grounds = self.grounds();
        for &(x, y, offset) in &self.pair_blocks {
            let (bx, by) = (self.blocks[x].1, self.blocks[y].1);
            let (gx, gy) = (&grounds[x], &grounds[y]);
            if gx.is_empty() || gy.is_empty() {
                // B lands nothing on this pair: its places are nought.
                let zero = vec![C64::ZERO; k];
                for place in offset..offset + bx * by {
                    put(place, &zero);
                }
                continue;
            }
            let (t, w1) = self.landed_left(w, x, y, &grounds);
            work += w1;
            let ng = gy.len();
            let mut uyc = self.u_of(y, &grounds);
            for z in uyc.data.iter_mut() {
                *z = z.conj();
            }
            let mut ta = Mat::zeros(ng, k);
            let mut block = Mat::default();
            for a in 0..bx {
                for j in 0..k {
                    for l in 0..ng {
                        ta.data[l * k + j] = t.data[a * ng * k + j * ng + l];
                    }
                }
                work += Mat::mul_into(&uyc, &ta, &mut block);
                for b in 0..by {
                    put(offset + a * by + b, &block.data[b * k..(b + 1) * k]);
                }
            }
            work += Work(MOVED * (bx * ng * k + bx * by * k) as f64);
        }
        work
    }

    /// y·B (k × r) of rows y over the sector's places `cols` (y k × cols.len()), on the sector's ground pairs:
    /// (y·B)_(ij) = Σ_(ab) y_(ab)·W_ai·W_bj* = (Uᵀ·ỹ·Ū)_ij. Work: per row cols·g + n·g² `COMPLEX`.
    pub(super) fn land_t(&self, y: &Mat, cols: &[usize]) -> (Mat, Work) {
        let (n, g) = (self.n, self.g);
        let k = y.rows;
        debug_assert_eq!(y.cols, cols.len());
        let mut out = Mat::zeros(k, self.ground.len());
        let mut t = vec![C64::ZERO; n * g];
        for row in 0..k {
            // T[a][j] = Σ_b ỹ_ab·W_bj*.
            t.iter_mut().for_each(|z| *z = C64::ZERO);
            for (c, &place) in cols.iter().enumerate() {
                let x = y[(row, c)];
                if x == C64::ZERO {
                    continue;
                }
                let fp = self.full[place];
                let (a, b) = (fp / n, fp % n);
                for j in 0..g {
                    t[a * g + j] = t[a * g + j].mul_add(x, self.u(b, j).conj());
                }
            }
            for (gi, &fg) in self.ground.iter().enumerate() {
                let (i, j) = (fg / g, fg % g);
                let mut s = C64::ZERO;
                for a in 0..n {
                    s = s.mul_add(self.u(a, i), t[a * g + j]);
                }
                out[(row, gi)] = s;
            }
        }
        (out, Work(COMPLEX * (k * (cols.len() * g + n * g * g)) as f64))
    }
}

/// The fast block Λ_F = diag(μ_F) + B_F·V of a fold (spec §3.4), kept at rank r past its diagonal and solved by
/// Woodbury (module documentation). Fields private; read through `solve`, `solve_transposed`, `apply`, `dense`.
#[derive(Clone, Debug)]
pub struct FastBlock {
    /// The fast places Q.
    f: Vec<usize>,
    /// 1/μ_F.
    dinv: Vec<C64>,
    /// V (r × q).
    v: Mat,
    /// How it is solved: by Woodbury, the LU of K = I + V·D⁻¹·B_F and of Kᵀ (r × r); or, where that counts more
    /// than the q × q matrix itself (q below r: the step's small explicit clusters), the LU of Λ_F and of Λ_Fᵀ.
    solver: Solver,
    basis: Arc<Basis>,
}

/// `FastBlock`'s factorizations.
#[derive(Clone, Debug)]
enum Solver {
    Woodbury { k: Lu, kt: Lu },
    Direct { lu: Lu, lut: Lu },
}

impl FastBlock {
    /// The block of μ_F, V on the places `f`; none where a μ_F is zero or the factor is singular. The cheaper of the
    /// two by count: Woodbury's r·q·r + (4/3)r³ against the dense q·q·r + (4/3)q³. Work: the chosen one's, counted.
    pub(super) fn new(basis: Arc<Basis>, f: Vec<usize>, mu_f: &[C64], v: Mat) -> Option<(FastBlock, Work)> {
        let q = f.len();
        if mu_f.iter().any(|m| *m == C64::ZERO) {
            return None;
        }
        let dinv: Vec<C64> = mu_f.iter().map(|m| C64::ONE / *m).collect();
        let r = v.rows;
        let (qf, rf) = (q as f64, r as f64);
        if qf * qf * rf + 4.0 / 3.0 * qf * qf * qf < rf * rf * qf + 4.0 / 3.0 * rf * rf * rf {
            let (mut m, mut work) = basis.land(&v, &f);
            for i in 0..q {
                m[(i, i)] = m[(i, i)] + mu_f[i];
            }
            let mt = super::transpose(&m);
            let (lu, w1) = Lu::factor(&m).ok()?;
            let (lut, w2) = Lu::factor(&mt).ok()?;
            work += w1 + w2 + Work((DIVISION + 2.0 * COMPLEX) * qf + MOVED * qf * qf);
            return Some((FastBlock { f, dinv, v, solver: Solver::Direct { lu, lut }, basis }, work));
        }
        let mut vd = v.clone();
        for r in 0..vd.rows {
            for c in 0..q {
                vd[(r, c)] = vd[(r, c)] * dinv[c];
            }
        }
        let mut work = Work((DIVISION + 2.0 * COMPLEX) * q as f64 + COMPLEX * (v.rows * q) as f64);
        let (mut k, w) = basis.land_t(&vd, &f);
        work += w;
        for i in 0..k.rows {
            k[(i, i)] = k[(i, i)] + C64::ONE;
        }
        let kt = super::transpose(&k);
        let (k, w1) = Lu::factor(&k).ok()?;
        let (kt, w2) = Lu::factor(&kt).ok()?;
        work += w1 + w2;
        Some((FastBlock { f, dinv, v, solver: Solver::Woodbury { k, kt }, basis }, work))
    }

    /// Λ_F⁻¹·x (x q × k). Work: 2 q·k divisions' products, V·, the r-dimensional solve and B_F·, counted.
    pub fn solve(&self, x: &Mat) -> (Mat, Work) {
        let k = match &self.solver {
            Solver::Direct { lu, .. } => return lu.solve(x),
            Solver::Woodbury { k, .. } => k,
        };
        let q = self.f.len();
        let mut z = x.clone();
        for r in 0..q {
            for c in 0..x.cols {
                z[(r, c)] = z[(r, c)] * self.dinv[r];
            }
        }
        let (t, mut work) = Mat::mul(&self.v, &z);
        let (t, w) = k.solve(&t);
        work += w;
        let (u, w) = self.basis.land(&t, &self.f);
        work += w;
        for r in 0..q {
            for c in 0..x.cols {
                z[(r, c)] = z[(r, c)] - u[(r, c)] * self.dinv[r];
            }
        }
        (z, work + Work(3.0 * COMPLEX * (q * x.cols) as f64))
    }

    /// Λ_F⁻ᵀ·x (x q × k): Λ_Fᵀ = D + Vᵀ·B_Fᵀ, so D⁻¹x − D⁻¹Vᵀ·K⁻ᵀ·B_Fᵀ·D⁻¹x. Work: as `solve`.
    pub fn solve_transposed(&self, x: &Mat) -> (Mat, Work) {
        let kt = match &self.solver {
            Solver::Direct { lut, .. } => return lut.solve(x),
            Solver::Woodbury { kt, .. } => kt,
        };
        let q = self.f.len();
        let mut z = x.clone();
        for r in 0..q {
            for c in 0..x.cols {
                z[(r, c)] = z[(r, c)] * self.dinv[r];
            }
        }
        // B_Fᵀ·z = (zᵀ·B_F)ᵀ.
        let (bt, mut work) = self.basis.land_t(&super::transpose(&z), &self.f);
        let (t, w) = kt.solve(&super::transpose(&bt));
        work += w;
        // Vᵀ·t.
        let (u, w) = Mat::mul(&super::transpose(&self.v), &t);
        work += w;
        for r in 0..q {
            for c in 0..x.cols {
                z[(r, c)] = z[(r, c)] - u[(r, c)] * self.dinv[r];
            }
        }
        (z, work + Work(3.0 * COMPLEX * (q * x.cols) as f64 + 4.0 * MOVED * (q * x.cols) as f64))
    }

    /// Λ_F·x (x q × k). Work: V·x, B_F· and the diagonal, counted.
    pub fn apply(&self, x: &Mat) -> (Mat, Work) {
        let q = self.f.len();
        let (t, mut work) = Mat::mul(&self.v, x);
        let (mut u, w) = self.basis.land(&t, &self.f);
        work += w;
        for r in 0..q {
            for c in 0..x.cols {
                u[(r, c)] = u[(r, c)] + x[(r, c)] / self.dinv[r];
            }
        }
        (u, work + Work((COMPLEX + DIVISION) * (q * x.cols) as f64))
    }

    /// Λ_F dense (q × q): for tests and small sectors. Work: the q columns' landing, counted.
    pub fn dense(&self) -> (Mat, Work) {
        let q = self.f.len();
        let (mut m, work) = self.basis.land(&self.v, &self.f);
        for r in 0..q {
            m[(r, r)] = m[(r, r)] + C64::ONE / self.dinv[r];
        }
        (m, work + Work(DIVISION * q as f64))
    }
}
