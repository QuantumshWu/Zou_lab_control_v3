//! The pieces of the tables (spec `13_node.md` §2.2–§3; judgement "表的片作不作废", `20_ownership.md` §2), laid as the
//! prototype lays them (impl-n 578222eb, `fold_tabled.rs` # The pieces, `Tables::layout`).
//!
//! - **A piece's bounds** (`bounded`): at its m Chebyshev points of the second kind, each block's spectrum at G₀(s_i);
//!   per segment c = max ‖(LV)_row‖ · max ‖(V⁻¹U)_col‖, r = max 1/|z₀ − λ|, k = max ‖K‖₂ (`bound.rs`) and the exact
//!   ‖R_i‖₂; r_p = max_i ‖R_i‖₂/(1 − h ‖R_i‖₂ ‖S‖₂), h the half width's farthest distance to a point (infinite where a
//!   denominator is not positive); x = r_p(‖ΔG‖ + |ΔE|), ε_p = x/(1 − x) and r_p‖∇ΔG‖ (`moved`, infinite where x
//!   reaches one); per segment and term the entry's bound [value, slope] with the samples' rounding (`bound.rs`); the
//!   piece's `worst` per term its bound over the entry's scale c r^{J+1}, the J-th weighed by the reach's ratio to the J
//!   (what it adds beside the leading term at the run's fastest atom); its `measure` for halving the Neumann ratio
//!   h ‖R_i‖₂ ‖S‖₂ while it is at one, else the largest x.
//! - **The points** (the rule set with the coordinator): the least m ≥ 2 whose worst is within the target; where one
//!   point more no longer lowers it, the piece is taken at its least and halving decides.
//! - **The laying** (`lay`): a piece holds where its worst is within the target and its resolvent is bounded (`moved`
//!   finite), or where it cannot be halved in floating point. Else it is halved where halving helps -- every part beyond
//!   its target falls by half: the interpolation's worst, and an unbounded resolvent's measure (its Neumann ratio,
//!   linear in h, falls by half where ‖R_i‖₂ holds and not at all at a singularity of R; x by half), or the halves are
//!   bounded --, and kept as it is where it does not (a piece whose resolvent stays unbounded covers nothing: its points
//!   the fold's, refused). With `top` the piece holding s = 1 alone is followed, the halves off it set aside.
//! - **The layout** (`layout`): the top piece first, alone, to the reach's tail at the terms and at one fewer
//!   (ρ_reach^o/(1 − ρ_reach)), filled; the budget weighed on it gives the target and the terms kept; every piece laid to
//!   that target at those terms.

use super::bound::{bernstein, floor, lebesgue, spacing};
use super::{epsilon, Affine, Fixed, Piece, PieceFit, Segment, Tabled};
use motion_core::{eig_no_kappa as eig, Chebyshev, Mat, Work, C64, DIVISION};

/// What the laying reads of the run (crate-internal).
pub(crate) struct Ctx<'a, T: Tabled> {
    pub t: &'a T,
    /// ‖S‖₂ per block.
    pub drift: Vec<f64>,
    /// The segments' largest |ΔE|.
    pub offset: f64,
    /// The largest block's dimension.
    pub largest_block: usize,
    /// ρ at the reach's fastest atom (the worst's weight per term).
    pub reach_rho: f64,
}

/// A piece with its bounds, before its interpolants (crate-internal).
#[derive(Clone, Debug)]
pub(crate) struct Bounded {
    pub range: [f64; 2],
    pub samples: Vec<f64>,
    /// Per sample the largest ‖R_i‖₂ over the segments.
    pub sample_norms: Vec<f64>,
    /// Per sample the exact fixed matrices.
    pub fixed: Vec<Fixed>,
    pub r_p: f64,
    pub ratio: f64,
    pub measure: f64,
    /// [ε_p, r_p‖∇ΔG‖], infinite where the resolvent is not bounded.
    pub moved: [f64; 2],
    pub worst: [f64; 2],
    /// `bounds[segment][J]` = [E, E′], absolute.
    pub bounds: Vec<Vec<[f64; 2]>>,
    pub drift: f64,
}

/// Why a piece could not be bounded: the fold gives no legs (the tables are not bought), or it failed.
pub(crate) enum Unbounded {
    NoLegs,
    Failed(String),
}

impl From<String> for Unbounded {
    fn from(e: String) -> Unbounded {
        Unbounded::Failed(e)
    }
}

/// The 2-norm of a row-major row or column set: the largest row's (rows) Euclidean norm.
fn row_norm(m: &Mat, i: usize) -> f64 {
    (0..m.cols).map(|j| m.data[i * m.cols + j].norm_sqr()).sum::<f64>().sqrt()
}
fn col_norm(m: &Mat, j: usize) -> f64 {
    (0..m.rows).map(|i| m.data[i * m.cols + j].norm_sqr()).sum::<f64>().sqrt()
}

/// One piece's bounds at m points and `orders` terms (module documentation). Work: per sample every block's spectrum,
/// the fixed matrices, the legs' products and the exact norms, counted.
pub(crate) fn bounded<T: Tabled>(ctx: &Ctx<T>, a: f64, b: f64, orders: usize, m: usize) -> Result<(Bounded, Work), Unbounded> {
    let (blocks, segments) = (ctx.t.blocks(), ctx.t.segments());
    let mut work = Work(0.0);
    let (samples, w) = Chebyshev::points(a, b, m);
    work += w;
    let n_seg = segments.len();
    let (mut legs, mut amps, mut resolvent, mut moves) = (vec![0.0f64; n_seg], vec![0.0f64; n_seg], vec![0.0f64; n_seg], vec![0.0f64; n_seg]);
    let mut seg_norms = vec![0.0f64; n_seg * m];
    let mut sample_norms = vec![0.0f64; m];
    let mut fixed = Vec::with_capacity(m);
    // ‖B − S‖₂ per segment: its columns' slopes c₁ and the block's ‖S‖₂ (the prototype's drift = ‖S‖ + max|c₁|).
    let mut drift_of = vec![0.0f64; n_seg];
    for (i, &s) in samples.iter().enumerate() {
        let (f, w) = ctx.t.fixed_at(s, orders)?;
        work += w;
        fixed.push(f);
        // Each block's spectrum and Ŝ = V⁻¹SV at s.
        let mut spectra = Vec::with_capacity(blocks.len());
        for blk in blocks {
            let g = Mat { rows: blk.b.rows, cols: blk.b.cols, data: blk.b.data.iter().zip(&blk.s.data).map(|(x, y)| *x + *y * s).collect() };
            let (e, w) = eig(&g).map_err(|e| Unbounded::Failed(format!("tables: a folded block's spectrum did not converge ({e:?})")))?;
            work += w;
            let (ws, w1) = Mat::mul(&e.left, &blk.s);
            let (hat, w2) = Mat::mul(&ws, &e.right);
            work += w1 + w2;
            spectra.push((e, hat));
        }
        for (k, seg) in segments.iter().enumerate() {
            let (e, hat) = &spectra[seg.block];
            let d = e.values.len();
            // Per column its own z₀(s) = c₀ + c₁·s: D = diag(1/(z₀ − λ)), K = D(c₁ − Ŝ) (the prototype's per column).
            for (col, &(_, slope)) in seg.columns.iter().enumerate() {
                let z = seg.z(col, s);
                let gaps: Vec<f64> = e.values.iter().map(|l| (C64::real(z) - *l).abs()).collect();
                let nearest = gaps.iter().copied().fold(f64::INFINITY, f64::min);
                resolvent[k] = resolvent[k].max(1.0 / nearest);
                let (mut diagonal, mut off) = (0.0f64, 0.0f64);
                for p in 0..d {
                    for q in 0..d {
                        let x = hat.data[p * d + q];
                        if p == q {
                            diagonal = diagonal.max((C64::real(slope) - x).abs() / gaps[p]);
                        } else {
                            off += x.norm_sqr() / (gaps[p] * gaps[p]);
                        }
                    }
                }
                moves[k] = moves[k].max(diagonal + off.sqrt());
                work += Work((d * d) as f64 * (DIVISION + 6.0));
                let (norm, w) = super::resolvent_norm(&blocks[seg.block], z, s)?;
                work += w;
                seg_norms[k * m + i] = seg_norms[k * m + i].max(norm);
                sample_norms[i] = sample_norms[i].max(norm);
                drift_of[k] = drift_of[k].max(slope.abs() + ctx.drift[seg.block]);
            }
            let Some((l, u)) = ctx.t.legs(k) else { return Err(Unbounded::NoLegs) };
            let (lv, w1) = Mat::mul(l, &e.right);
            let (vu, w2) = Mat::mul(&e.left, u);
            work += w1 + w2;
            legs[k] = legs[k].max((0..lv.rows).map(|r| row_norm(&lv, r)).fold(0.0, f64::max));
            amps[k] = amps[k].max((0..vu.cols).map(|c| col_norm(&vu, c)).fold(0.0, f64::max));
        }
    }
    let half = 0.5 * (b - a);
    let h = half * spacing(m);
    let (residual, w) = ctx.t.residual(a, b);
    work += w;
    let (mut ratio, mut most_x, mut moved, mut r_most) = (0.0f64, 0.0f64, [0.0f64; 2], 0.0f64);
    for k in 0..n_seg {
        let drift = drift_of[k];
        let mut r_p = 0.0f64;
        for i in 0..m {
            let r = seg_norms[k * m + i];
            let q = h * r * drift;
            ratio = ratio.max(q);
            r_p = r_p.max(if q < 1.0 { r / (1.0 - q) } else { f64::INFINITY });
        }
        let x = r_p * (residual.delta_g + ctx.offset);
        most_x = most_x.max(x);
        if x < 1.0 && moved[0].is_finite() {
            moved[0] = moved[0].max(epsilon(x));
            moved[1] = moved[1].max(r_p * residual.gradient);
        } else {
            moved = [f64::INFINITY; 2];
        }
        r_most = r_most.max(r_p);
    }
    let measure = if ratio < 1.0 { most_x } else { ratio };
    let (leb, fl) = (lebesgue(m), floor(ctx.largest_block, orders, m));
    let mut bounds = Vec::with_capacity(n_seg);
    let mut worst = [0.0f64; 2];
    for k in 0..n_seg {
        let side = legs[k] * amps[k];
        let mut by_j = Vec::with_capacity(orders);
        for j in 0..orders {
            let p = j as i32 + 1;
            let [value, slope] = bernstein(side, resolvent[k], moves[k], half, m, p);
            let scale = side * resolvent[k].powi(p);
            let round = (leb + 1.0) * fl * scale;
            let mm = ((m - 1) * (m - 1)) as f64;
            let entry = [value + round, slope + mm * round / half];
            by_j.push(entry);
            if scale > 0.0 {
                let weight = ctx.reach_rho.powi(j as i32);
                worst[0] = worst[0].max(weight * entry[0] / scale);
                let slope_scale = scale * p as f64 * moves[k];
                if slope_scale > 0.0 {
                    worst[1] = worst[1].max(weight * entry[1] / slope_scale);
                }
            }
        }
        bounds.push(by_j);
    }
    let drift = drift_of.iter().copied().fold(0.0, f64::max);
    work += Work((n_seg * orders) as f64 * 3200.0);
    Ok((Bounded { range: [a, b], samples, sample_norms, fixed, r_p: r_most, ratio, measure, moved, worst, bounds, drift }, work))
}

/// The piece at the least points within `target` (spec §2.4 `bounded_least`): m = 2, 3, …; the first within the target
/// with its resolvent bounded; else, where one point more lowers none of the sides still above the target, the one
/// before (halving decides). Work: every try's.
pub(crate) fn bounded_least<T: Tabled>(ctx: &Ctx<T>, a: f64, b: f64, orders: usize, target: [f64; 2]) -> Result<(Bounded, Work), Unbounded> {
    let mut work = Work(0.0);
    let mut prev: Option<Bounded> = None;
    let mut m = 2;
    loop {
        let (piece, w) = bounded(ctx, a, b, orders, m)?;
        work += w;
        if piece.worst[0] <= target[0] && piece.worst[1] <= target[1] && piece.moved[0].is_finite() {
            return Ok((piece, work));
        }
        // Only the sides still above the target decide: one point more that lowers none of them is no use.
        if let Some(p) = &prev {
            if (0..2).filter(|&k| piece.worst[k] > target[k]).all(|k| piece.worst[k] >= p.worst[k]) {
                return Ok((prev.expect("held"), work));
            }
        }
        prev = Some(piece);
        m += 1;
    }
}

/// The laying (module documentation): the pieces held, the halves set aside with `top`, and the work.
pub(crate) fn lay<T: Tabled>(ctx: &Ctx<T>, mut todo: Vec<Bounded>, target: [f64; 2], top: bool, orders: usize) -> Result<(Vec<Bounded>, Vec<Bounded>, Work), Unbounded> {
    let (mut pieces, mut left_off, mut work) = (Vec::new(), Vec::new(), Work(0.0));
    while let Some(piece) = todo.pop() {
        let [a, b] = piece.range;
        let c = 0.5 * (a + b);
        let held = piece.moved[0].is_finite();
        if (piece.worst[0] <= target[0] && piece.worst[1] <= target[1] && held) || !(c > a && c < b) {
            pieces.push(piece);
            continue;
        }
        let (left, w1) = bounded_least(ctx, a, c, orders, target)?;
        let (right, w2) = bounded_least(ctx, c, b, orders, target)?;
        work += w1 + w2 + Work(16.0);
        let most = left.measure.max(right.measure);
        let resolvent = held
            || (left.moved[0].is_finite() && right.moved[0].is_finite())
            || if piece.ratio >= 1.0 { left.ratio.max(right.ratio) < piece.ratio } else { most <= 0.5 * piece.measure };
        let falls = resolvent && (0..2).all(|k| piece.worst[k] <= target[k] || left.worst[k].max(right.worst[k]) <= 0.5 * piece.worst[k]);
        if !falls {
            pieces.push(piece);
        } else {
            todo.push(right);
            if top {
                left_off.push(left);
            } else {
                todo.push(left);
            }
        }
    }
    Ok((pieces, left_off, work))
}

/// A piece filled: its interpolants from its samples (void where its resolvent is not bounded). Work: the fits.
pub(crate) fn fill(p: Bounded, segments: &[Segment], orders: usize) -> (Piece, Work) {
    let [a, b] = p.range;
    if !p.moved[0].is_finite() {
        return (Piece { s_lo: a, s_hi: b, fit: None }, Work(0.0));
    }
    let mut work = Work(0.0);
    let mut interpolants = Vec::with_capacity(segments.len());
    for (k, seg) in segments.iter().enumerate() {
        let mut by_j = Vec::with_capacity(orders);
        for j in 0..orders {
            let size = seg.rows * seg.cols;
            let mut elements = Vec::with_capacity(size);
            for e in 0..size {
                let re: Vec<f64> = p.fixed.iter().map(|f| f.matrices[k][j][e].re).collect();
                let im: Vec<f64> = p.fixed.iter().map(|f| f.matrices[k][j][e].im).collect();
                let (cr, w1) = Chebyshev::fit(a, b, &re);
                let (ci, w2) = Chebyshev::fit(a, b, &im);
                work += w1 + w2;
                elements.push((cr, ci));
            }
            by_j.push(elements);
        }
        interpolants.push(by_j);
    }
    let fit = PieceFit {
        r_p: p.r_p,
        epsilon: p.moved[0],
        gradient: p.moved[1],
        samples: p.samples,
        sample_norms: p.sample_norms,
        drift: p.drift,
        bounds: p.bounds,
        worst: p.worst,
        booked: [0.0; 2],
        interpolants,
    };
    (Piece { s_lo: a, s_hi: b, fit: Some(fit) }, work)
}

/// The block drift ‖S‖₂ of each block. Work: the norms.
pub(crate) fn drifts(blocks: &[Affine]) -> Result<(Vec<f64>, Work), String> {
    let mut work = Work(0.0);
    let mut out = Vec::with_capacity(blocks.len());
    for b in blocks {
        let (norm, w) = b.s.norm2().map_err(|e| format!("tables: ‖S‖₂ did not converge ({e:?})"))?;
        work += w;
        out.push(norm);
    }
    Ok((out, work))
}
