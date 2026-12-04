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
use motion_core::{Mat, Work, COMPLEX, C64, MOVED};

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

}

