//! The laying of the table pieces (spec `13_node.md` §2.2–§3; judgement "表的片作不作废", `20_ownership.md` §2).
//!
//! A piece [a, b] (centre c, half width w) is laid to the tolerance -- the laying share ÷ the purchase samples'
//! largest base, relative to ‖R‖^{J+1} (`tables::buy_with`) -- by its interpolation bound:
//! - **The ellipse**: about c, ‖R(s)‖₂ ≤ ‖R_c‖₂/(1 − |s − c|·‖R_c‖₂·‖S‖₂) (G₀ affine in s), so within the disc of
//!   radius ϱ = 1/(2‖R_c‖₂‖S‖₂) every element of R^{J+1} is analytic and below (2‖R_c‖₂)^{J+1}. The Bernstein
//!   ellipse of the piece with semi-major axis ϱ has ρ = t + √(t² − 1), t = ϱ/w; t ≤ 1 holds no ellipse, the piece
//!   is not held.
//! - **The points** (the rule set with the coordinator): the least n with Bernstein's 4Mρ⁻ⁿ/(ρ − 1) ≤ share, M the
//!   relative bound 2^{held} (each order's error within share·‖R‖^{J+1}); where that n exceeds what the two halves
//!   need together, the piece is halved instead: the points have reached where the disc's ρ no longer lowers the
//!   bound as fast as halving does (the samples' work and each node's evaluation both fall).
//! - **The bounds on the samples**: the samples are the n Chebyshev points; at each the exact ‖R_i‖₂; r_p =
//!   max_i ‖R_i‖₂/(1 − h·‖R_i‖₂·‖S‖₂), h half the largest gap between neighbouring points; x = r_p·(‖ΔG‖ + |ΔE|).
//! - **The verdict** (`lay`): void where x ≥ 1 (halving in s does not lower ΔG); kept where r_p is finite and the
//!   bound within the share; else halved while the piece's Neumann ratio w·‖R_c‖₂·‖S‖₂ still falls against its
//!   parent's, void once it does not (a true singularity) or once the piece cannot be halved in floating point.

use super::{largest_resolvent, Piece, PieceFit, Tabled};
use motion_core::{Chebyshev, Work, DIVISION, ELEMENTARY};

/// The verdict on one piece (skeleton-added).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lay {
    /// Held within its share.
    Keep,
    /// Not held: halve it.
    Halve,
    /// Void: its nodes take the point fold ("表拒").
    Void,
}

/// The verdict on a piece from its r_p, its x = r_p·(‖ΔG‖ + |ΔE|), its interpolation bound against the share, and
/// whether its Neumann ratio still falls against the parent piece's (spec §2.2, §3). Owner: judgement "表的片作不作废".
/// Guarantee: Void where r_p is finite and x ≥ 1, or where the piece is not held and its ratio stopped falling; Keep
/// where r_p is finite, x < 1 and the bound within the share; else Halve. Work: 4.
pub(crate) fn lay(r_p: f64, x: f64, bound: f64, share: f64, ratio_falls: bool) -> Lay {
    if r_p.is_finite() && !(x < 1.0) {
        Lay::Void
    } else if r_p.is_finite() && bound <= share {
        Lay::Keep
    } else if ratio_falls {
        Lay::Halve
    } else {
        Lay::Void
    }
}

/// ρ = t + √(t² − 1) of the ellipse with semi-major axis t in units of the half width; infinite for t infinite.
fn ellipse(t: f64) -> f64 {
    if t.is_infinite() {
        f64::INFINITY
    } else {
        t + (t * t - 1.0).sqrt()
    }
}

/// The least number of points n ≥ 2 with 4·M·ρ⁻ⁿ/(ρ − 1) ≤ share, ρ = `ellipse(t)` (module documentation);
/// infinite where no ellipse holds (t ≤ 1); 2 where the generator does not move with s (t infinite). Work:
/// 2·`ELEMENTARY` + 8.
pub(crate) fn points_needed(t: f64, m: f64, share: f64) -> f64 {
    if !(t > 1.0) {
        return f64::INFINITY;
    }
    if t.is_infinite() {
        return 2.0;
    }
    let rho = ellipse(t);
    let n = ((4.0 * m / ((rho - 1.0) * share)).ln() / rho.ln()).ceil();
    n.max(2.0)
}

/// The pieces of [0, 1] laid to `share` with `held` terms (module documentation), sorted by s_lo. Precondition:
/// `drift` = max over the blocks of ‖S‖₂; `offset` the segments' largest |ΔE|. Work: per piece the centre's
/// resolvents, per sample the exact fixed matrices and resolvents, the ΔG bounds and the fits, counted.
pub(crate) fn pieces<T: Tabled>(t: &T, drift: f64, share: f64, held: usize, offset: f64) -> Result<(Vec<Piece>, Work), String> {
    let (blocks, segments) = (t.blocks(), t.segments());
    let mut work = Work(0.0);
    let mut out = Vec::new();
    let m = 2f64.powi(held as i32);
    // Depth first, left half first: (a, b, the parent's Neumann ratio).
    let mut stack = vec![(0.0_f64, 1.0_f64, f64::INFINITY)];
    while let Some((a, b, parent)) = stack.pop() {
        let (c, w) = (0.5 * (a + b), 0.5 * (b - a));
        let splittable = c > a && c < b;
        let (r_c, wk) = largest_resolvent(blocks, segments, c)?;
        work += wk + Work(4.0 * DIVISION + 4.0 * ELEMENTARY + 24.0);
        let ratio = if drift == 0.0 { 0.0 } else { w * r_c * drift };
        let falls = splittable && (parent.is_infinite() || ratio < parent);
        let t_piece = if drift == 0.0 { f64::INFINITY } else { 1.0 / (2.0 * r_c * drift * w) };
        let n = points_needed(t_piece, m, share);
        let verdict = if !n.is_finite() {
            lay(f64::INFINITY, 0.0, f64::INFINITY, share, falls)
        } else if splittable && 2.0 * points_needed(2.0 * t_piece, m, share) < n {
            Lay::Halve
        } else {
            let n = n as usize;
            let (points, wk) = Chebyshev::points(a, b, n);
            work += wk;
            let mut samples = Vec::with_capacity(n);
            let mut norms = Vec::with_capacity(n);
            for &s in &points {
                let (fixed, wk) = t.fixed_at(s, held)?;
                work += wk;
                let (norm, wk) = largest_resolvent(blocks, segments, s)?;
                work += wk;
                samples.push(fixed);
                norms.push(norm);
            }
            let h = 0.5 * points.windows(2).map(|p| (p[0] - p[1]).abs()).fold(0.0, f64::max);
            let r_p = norms.iter().map(|&r| if h * r * drift < 1.0 { r / (1.0 - h * r * drift) } else { f64::INFINITY }).fold(0.0, f64::max);
            let (residual, wk) = t.residual(a, b);
            work += wk + Work(n as f64 * (DIVISION + 4.0));
            let x = r_p * (residual.delta_g + offset);
            let bound = if t_piece.is_infinite() { 0.0 } else { Chebyshev::bernstein_bound(m, ellipse(t_piece), n) };
            let verdict = lay(r_p, x, bound, share, falls);
            if verdict == Lay::Keep {
                let mut interpolants = Vec::with_capacity(segments.len());
                for (k, seg) in segments.iter().enumerate() {
                    let mut by_j = Vec::with_capacity(held);
                    for j in 0..held {
                        let size = seg.rows * seg.cols;
                        let mut elements = Vec::with_capacity(size);
                        for e in 0..size {
                            let re: Vec<f64> = samples.iter().map(|f| f.matrices[k][j][e].re).collect();
                            let im: Vec<f64> = samples.iter().map(|f| f.matrices[k][j][e].im).collect();
                            let (cr, w1) = Chebyshev::fit(a, b, &re);
                            let (ci, w2) = Chebyshev::fit(a, b, &im);
                            work += w1 + w2;
                            elements.push((cr, ci));
                        }
                        by_j.push(elements);
                    }
                    interpolants.push(by_j);
                }
                let fit = PieceFit { r_p, epsilon: super::epsilon(x), gradient: r_p * residual.gradient, bound, interpolants };
                out.push(Piece { s_lo: a, s_hi: b, fit: Some(fit) });
                continue;
            }
            verdict
        };
        match verdict {
            Lay::Halve => {
                stack.push((c, b, ratio));
                stack.push((a, c, ratio));
            }
            _ => out.push(Piece { s_lo: a, s_hi: b, fit: None }),
        }
    }
    out.sort_by(|p, q| p.s_lo.total_cmp(&q.s_lo));
    Ok((out, work))
}
