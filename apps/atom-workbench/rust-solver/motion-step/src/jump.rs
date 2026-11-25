//! The jump times (spec `14_step.md` §5; owner of "跳变时刻", `20_ownership.md` §1).
//!
//! - **The survival law**: the unnormalized state's norm N, d ln N/du = −λ; the jump time is the root of
//!   𝓛(u) = ln N(u₀) − ∫λ equal to ln θ, θ the jump's drawn threshold. The law integrates the hazard Σ_c‖L_c x‖²/‖x‖²
//!   (the decay Γ = ΣL†L, `motion_model::Node::decay`); the norm of the propagated state is its first guess only (the
//!   generator's anti-Hermitian part also holds the beams' exchange, which is no decay).
//! - **Time first, then the points**: (1) the time g where the norm crosses the threshold, by Illinois on the dense
//!   output; (2) the caller lays this segment's quadrature panels straight to the root; (3) the law read at g, outside
//!   round-off a short Newton u ← u + (𝓛(u) − ln θ)/λ(u), kept in the bracket the law's values give; (4) the jump,
//!   restarted on the same decomposition (`step.rs`).
//! - **Three edges**: (1) the law reaches the threshold at the stretch's end while the norm has not crossed: Newton back
//!   from the end; (2) the root beyond a stop: the caller reads the stop first (readings are bystanders); (3) the norm
//!   crossed at g but the law short of the threshold at the stretch's end: no root in this stretch.
//! - The j-th jump draws its own stream `Jump(j)` (`10_core.md` §6; `step.rs`).

use motion_core::units::{rounding, UNIT_ROUNDOFF};
use motion_core::Work;

/// A jump time found in a stretch (spec §5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct JumpTime {
    /// The step fraction u* of the jump.
    pub u: f64,
}

/// The rounds of a bracketing iteration: the mantissa's bits, twice (Illinois at least halves the bracket every
/// other round).
const ROUNDS: usize = 2 * f64::MANTISSA_DIGITS as usize;

/// The jump time in [a, b] (step fractions) for the threshold ln θ (spec §5). Owner: "跳变时刻". `law(u)` gives
/// (𝓛(u), λ(u)) with λ = −d𝓛/du ≥ 0 per step fraction; `log_norm(u)` the norm's guess on the same scale. Precondition:
/// 𝓛(a) > ln θ. Guarantee: 𝓛(u*) = ln θ to its rounding (γ₄·max(|ln θ|, 1)), or the bracket at round-off; the three
/// edges handled; none in this stretch where neither reaches it. Work: the evaluations' counts and 6 per round.
pub(crate) fn find(
    a: f64,
    b: f64,
    log_threshold: f64,
    law: &mut dyn FnMut(f64) -> (f64, f64, Work),
    log_norm: &mut dyn FnMut(f64) -> (f64, Work),
) -> (Option<JumpTime>, Work) {
    let mut work = 0.0;
    let within = rounding(4) * log_threshold.abs().max(1.0);
    let width = |lo: f64, hi: f64| hi - lo <= 2.0 * UNIT_ROUNDOFF * lo.abs().max(hi.abs()).max(UNIT_ROUNDOFF);
    let (nb, w) = log_norm(b);
    work += w.0;
    // The bracket of the law: law(lo) > ln θ, and law(hi) ≤ ln θ once known.
    let (lo, mut hi): (f64, Option<f64>) = (a, None);
    let mut lo = lo;
    let mut u;
    if nb > log_threshold {
        // Edge 1: the norm has not crossed; the law at the end decides.
        let (lb, _, w) = law(b);
        work += w.0;
        if lb > log_threshold {
            return (None, Work(work));
        }
        hi = Some(b);
        u = b;
    } else {
        // (1) Illinois on the norm over [a, b].
        let (na, w) = log_norm(a);
        work += w.0;
        let (mut x0, mut f0, mut x1, mut f1) = (a, na - log_threshold, b, nb - log_threshold);
        if f0 <= 0.0 {
            u = a;
        } else {
            let mut side = 0i32;
            for _ in 0..ROUNDS {
                if width(x0, x1) || f1 == 0.0 {
                    break;
                }
                let x = x1 - f1 * (x1 - x0) / (f1 - f0);
                let (nx, w) = log_norm(x);
                work += w.0 + 6.0;
                let fx = nx - log_threshold;
                if fx > 0.0 {
                    (x0, f0) = (x, fx);
                    if side == 1 {
                        f1 *= 0.5;
                    }
                    side = 1;
                } else {
                    (x1, f1) = (x, fx);
                    if side == -1 {
                        f0 *= 0.5;
                    }
                    side = -1;
                }
            }
            u = x1;
        }
    }
    // (3) Newton on the law from u, inside the bracket.
    for _ in 0..ROUNDS {
        let (l, rate, w) = law(u);
        work += w.0 + 6.0;
        let f = l - log_threshold;
        if f.abs() <= within {
            return (Some(JumpTime { u }), Work(work));
        }
        if f > 0.0 {
            lo = u;
        } else {
            hi = Some(u);
        }
        if let Some(h) = hi {
            if width(lo, h) {
                return (Some(JumpTime { u: h }), Work(work));
            }
        }
        let mut next = if rate > 0.0 { u + f / rate } else { f64::NAN };
        if !(next > lo) || hi.is_some_and(|h| !(next < h)) || !next.is_finite() {
            next = match hi {
                Some(h) => 0.5 * (lo + h),
                None => b,
            };
        }
        if hi.is_none() && next >= b {
            // Edge 3: past the stretch's end the law has to be read there.
            let (lb, _, w) = law(b);
            work += w.0;
            if lb > log_threshold {
                return (None, Work(work));
            }
            hi = Some(b);
            next = next.min(b);
        }
        u = next;
    }
    (hi.map(|h| JumpTime { u: h }), Work(work))
}

#[cfg(test)]
mod tests;
