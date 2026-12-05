//! The pilot's one decision (spec §4.2 of `LIMIT_P_pilot_spread.md`, its part 3 §11–§12; FINAL_8state_pipeline §2.4).
//!
//! - After every read one decision: stand, double this level's pairs, or read the next level. Each way is priced as
//!   the work spent from now on plus the product's work after it, on one assumption, and the least is taken; a tie
//!   stands.
//! - **The booking's far end** (item 1): F = max(x, 0) + t·se, t one look's two-sided tail (`LIMIT_H` §20.3 item 4).
//!   Standing, pricing and booking read it alike (`PairRead::far`).
//! - **The count** (item 2): the product's own stop on the accounts the level would book (`product::stop_count`).
//! - **Standable** (item 3): every look with A² < ε² has A² + c² < ε² (a look whose c the pair cannot read is not
//!   chased: the ledger shows it unread).
//! - **After a way** (item 4): per look μ̂ the near end, on its own SE, of the inverse-variance mean of this read and
//!   the level above's carried by 2^{−2p} (where held; else of x), never below zero (`signal`), z = (x − μ̂)/se, v from se² = 4μ̂v/g + 2v²/(g(g − 1)) (the
//!   read's own U-statistic variance), split by the level above into the share moving as τ^{2p} and the rest (§12),
//!   and on the way's (g_o, μ_o, v_o) F_o = max(μ_o + z·se_o, 0) + t(g_o − 1)·se_o.
//! - **The prices** (item 5): R_S the least over the standable levels read of (N − n)⁺·w, N there the expected count
//!   over the reads' own distribution (§11; `product::expected_count`); R_D = n(w_τ + w_2τ) + (N_D − 2n)⁺·w_τ;
//!   R_F = n·w_τ/2 + (N_F − n)⁺·w_τ/2, w_τ/2 = w_τ²/w_2τ; a count of none (no room, over the cap) is infinite.
//! - **Every price infinite** (no way reaches a standable level in one move): of the ways that exist, the one whose
//!   largest far end after it is the least -- the move that brings the binding look nearest its room; on a tie the next
//!   level --, else the end. Doubling halves a far end the noise holds, the next level one the step error holds: S2
//!   5 ms reads its loss on decorrelated pairs with F 19.7 now, 9.2 after doubling and 19.7 at the next level, where
//!   "the next level first" went down the ladder at twice the time a level and never stood (FINAL §2.6 had it so).

use super::PairRead;
use crate::looks::quantile;
use motion_core::larger;
use motion_core::units::ORDER;
use motion_stats::Read;

/// The signal's estimate μ̂ of a look (spec item 4; STEPERR_criteria §2, §6): the near end m − t(ν)·s of the mean m
/// on its own standard error s, never below zero -- m the inverse-variance mean of its own read and the level above's
/// carried by 2^{−2p}, s = 1/√(1/se² + 1/se_above²) its SE; without the level above m = x, s = se. Only what is
/// clearly signal is taken to move with τ: the mean itself (max(m, 0)) took a noise excursion for signal where no
/// level above is held, so the next level's far end was said low and doubling's high (APP_pgc3d rung 0: said 5.57
/// and 6.91, read 12.54 and 4.39); and the own read's SE in place of the mean's took a clear signal of the level
/// above for noise (S2 5 ms rung 1: doubled to 2816 pairs where the release went to the next level).
pub(crate) fn signal(own: &Read, above: Option<&Read>) -> f64 {
    let carry = 2_f64.powi(2 * ORDER);
    let (mean, se) = match above {
        Some(a) if a.se.is_finite() && own.se.is_finite() && a.x.is_finite() => {
            let (x2, s2) = (a.x / carry, a.se / carry);
            match (own.se > 0.0, s2 > 0.0) {
                (true, true) => {
                    let (w1, w2) = (1.0 / (own.se * own.se), 1.0 / (s2 * s2));
                    ((w1 * own.x + w2 * x2) / (w1 + w2), 1.0 / (w1 + w2).sqrt())
                }
                (false, _) => (own.x, own.se),
                (true, false) => (x2, 0.0),
            }
        }
        _ => (own.x, own.se),
    };
    let near = if se.is_finite() { mean - quantile(own.nu, 1) * se } else { mean };
    near.max(0.0)
}

/// The group means' variance v from a read's se on g groups at the signal μ (spec item 4): the positive root of
/// se² = 4μv/g + 2v²/(g(g − 1)).
pub(crate) fn noise(mu: f64, se: f64, g: f64) -> f64 {
    if !(se > 0.0) || !se.is_finite() || g < 2.0 {
        return if se.is_finite() { 0.0 } else { f64::INFINITY };
    }
    let a = 2.0 / (g * (g - 1.0));
    let b = 4.0 * mu / g;
    (-b + (b * b + 4.0 * a * se * se).sqrt()) / (2.0 * a)
}

/// The read's standard error on g groups at the signal μ and the group means' variance v: √(4μv/g + 2v²/(g(g − 1))).
pub(crate) fn spread(mu: f64, v: f64, g: f64) -> f64 {
    (4.0 * mu * v / g + 2.0 * v * v / (g * (g - 1.0))).sqrt()
}

/// A look's far end after a way (spec item 4): on `groups` groups at the signal μ̂·`lower`, the same excess z and v.
/// With the level above's read (§12) of the look, v is split into the
/// share that goes as τ^{2p} -- the trajectories' own step errors differing --, v₁ = (v_u − v)/(2^{2p} − 1) from the
/// two levels' v (each the root of its own read's variance, the level above's at the signal 2^{2p}·μ̂), within
/// [0, v], and the rest v₀ = v − v₁, which does not move with τ: after the way v_o = v₀ + v₁·`lower`. Without the
/// level above, all of v is taken as not moving (one read cannot split it).
pub(crate) fn far_after(own: &Read, above: Option<&Read>, groups: f64, lower: f64) -> f64 {
    if own.x.is_nan() || own.se.is_nan() {
        return f64::NAN;
    }
    if !own.se.is_finite() {
        return f64::INFINITY;
    }
    let g = own.nu + 1.0;
    let mu = signal(own, above);
    let z = if own.se > 0.0 { (own.x - mu) / own.se } else { 0.0 };
    let v = noise(mu, own.se, g);
    let v_o = match above {
        Some(a) if a.se.is_finite() && a.se > 0.0 && a.nu >= 1.0 && v.is_finite() => {
            let carry = 2_f64.powi(2 * ORDER);
            let v_u = noise(mu * carry, a.se, a.nu + 1.0);
            let moving = ((v_u - v) / (carry - 1.0)).clamp(0.0, v);
            v - moving + moving * lower
        }
        _ => v,
    };
    let mu_o = mu * lower;
    let se_o = spread(mu_o, v_o, groups);
    (mu_o + z * se_o).max(0.0) + quantile(groups - 1.0, 1) * se_o
}

/// The ways after a read (spec item 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    Stand,
    Double,
    Finer,
}

/// The far ends per look: this read's, and after doubling and after the next level (spec item 4). `above` per look the
/// level above's read where held. An unread look's are no number.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ahead {
    pub now: Vec<f64>,
    pub double: Vec<f64>,
    pub finer: Vec<f64>,
}

pub(crate) fn ahead(read: &PairRead, above: &[Option<Read>]) -> Ahead {
    use rayon::prelude::*;
    let lower = 2_f64.powi(-2 * ORDER);
    // Each look by itself on the pool, gathered in the looks' order.
    let per: Vec<(f64, f64, f64)> = read
        .reads
        .par_iter()
        .enumerate()
        .map(|(i, r)| {
            let up = above.get(i).copied().flatten();
            let g = r.nu + 1.0;
            (read.far(i), far_after(r, up.as_ref(), 2.0 * g, 1.0), far_after(r, up.as_ref(), g, lower))
        })
        .collect();
    let mut a = Ahead::default();
    for (now, double, finer) in per {
        a.now.push(now);
        a.double.push(double);
        a.finer.push(finer);
    }
    a
}

/// The prices and counts of the three ways (spec item 5). `n` the pairs read; `w` per trajectory [w_τ, w_2τ, w_τ/2];
/// `stood` the least (N − n)⁺·w over the standable levels read before; `count(far, start)` the product's count on the
/// far ends per look from `start` trajectories (none: not standable or over the cap); `stand(far, n)` the count
/// standing here costs in expectation (§11: E[min(N, cap)] over the reads' own distribution -- after
/// standing no decision is left, so not the count on the read itself); `double`, `finer` whether the ways exist.
pub(crate) struct Priced {
    pub prices: [f64; 3],
    pub counts: [Option<f64>; 3],
    pub way: Option<Way>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn price(
    ahead: &Ahead,
    n: usize,
    w: [f64; 3],
    stood: f64,
    double: bool,
    finer: bool,
    count: &(dyn Fn(&[f64], usize) -> Option<usize> + Sync),
    stand: &(dyn Fn(&[f64], usize) -> Option<f64> + Sync),
) -> Priced {
    let nf = n as f64;
    // The three counts, each a pure function of its far ends, on the pool at once.
    let (n_s, (n_d, n_f)) = rayon::join(
        || stand(&ahead.now, n),
        || {
            rayon::join(
                || if double { count(&ahead.double, 2 * n).map(|c| c as f64) } else { None },
                || if finer { count(&ahead.finer, n).map(|c| c as f64) } else { None },
            )
        },
    );
    let here = n_s.map_or(f64::INFINITY, |c| (c - nf).max(0.0) * w[0]);
    let r_s = stood.min(here);
    let r_d = n_d.map_or(f64::INFINITY, |c| nf * (w[0] + w[1]) + (c - 2.0 * nf).max(0.0) * w[0]);
    let r_f = n_f.map_or(f64::INFINITY, |c| nf * w[2] + (c - nf).max(0.0) * w[2]);
    let prices = [r_s, r_d, r_f];
    let way = if r_s.is_finite() && r_s <= r_d && r_s <= r_f {
        Some(Way::Stand)
    } else if r_d.is_finite() && r_d <= r_f {
        Some(Way::Double)
    } else if r_f.is_finite() {
        Some(Way::Finer)
    } else {
        // The largest far end of the looks read (an unread look moves no way).
        let largest = |far: &[f64]| far.iter().copied().filter(|x| !x.is_nan()).fold(0.0, larger);
        match (double, finer) {
            (true, true) if largest(&ahead.double) < largest(&ahead.finer) => Some(Way::Double),
            (_, true) => Some(Way::Finer),
            (true, false) => Some(Way::Double),
            (false, false) => None,
        }
    };
    Priced { prices, counts: [n_s, n_d, n_f], way }
}
