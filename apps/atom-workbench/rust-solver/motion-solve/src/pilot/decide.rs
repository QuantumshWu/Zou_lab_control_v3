//! The pilot's one decision (spec §4.2 of `LIMIT_P_pilot_spread.md`, its part 3 §11–§12; FINAL_8state_pipeline §2.4).
//!
//! - After every read one decision: stand, double this level's pairs, or read the next level. Each way is priced as
//!   the work spent from now on plus the product's work after it, on one assumption, and the least is taken; a tie
//!   stands.
//! - **The booking's far end** (item 1): F = max(x, 0) + t·se, t one look's two-sided tail (`LIMIT_H` §20.3 item 4).
//!   Standing, pricing and booking read it alike (`PairRead::far`).
//! - **The count** (item 2): the product's own stop on the accounts the level would book (`product::stop_count`).
//! - **Standable** (item 3): every look with A² < ε² has A² + c² < ε² (a look whose c the pair cannot read is not
//!   chased: the ledger shows it unread -- unless the companion lacks it, `pilot::PairRead::lacking`, and then the
//!   read is no size, below); a look its range settles (`looks::settled`) needs no room (`product::roomless`).
//! - **After a way** (item 4): per look μ̂ the near end of this read on its own SE, never below zero (`signal`; the
//!   level above's read is not carried into it), z = (x − μ̂)/se, v from se² = 4μ̂v/g + 2v²/(g(g − 1)) (the
//!   read's own U-statistic variance), split by the level above into the share moving as τ^{2p} and the rest (§12),
//!   and on the way's (g_o, μ_o, v_o) F_o = max(μ_o + z·se_o, 0) + t(g_o − 1)·se_o.
//! - **The prices** (item 5): R_S the least over the standable levels read of (N − n)⁺·w, N there the expected count
//!   over the reads' own distribution (§11; `product::expected_count`); R_D = n(w_τ + w_2τ) + (N_D − 2n)⁺·w_τ;
//!   R_F = n·w_τ/2 + (N_F − n)⁺·w_τ/2, w_τ/2 = w_τ²/w_2τ; a count of none (no room, over the cap) is infinite.
//! - **A read that is no size** (`sized` false; the pair outside the asymptotic range, `pilot::outside`, or a look
//!   the companion lacks, `pilot::PairRead::lacking`): this level
//!   has no count to stand on and no doubling -- more pairs against the same companion read the same unknown --; the
//!   next level where there is one, else the end.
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

/// The signal's estimate μ̂ of a look (spec item 4; STEPERR_criteria §2, §6): the near end x − t(ν)·se of its own
/// read, never below zero. Only what this level's own pairs show clearly is taken to move with τ.
/// - The level above's read is not carried down into it: x_above/2^{2p} is this level's signal only where the order
///   holds from 2τ to τ, and nothing read checks that -- the ratio of the two reads is this read over the one above,
///   the same data again. Measured (pgc1d, −26.2 MHz, 1.24 µs, Row(7)): the read above 26.9 ± 3.3 carried down said
///   1.68 ± 0.21, the own read 1.39 ± 0.86, 704 pairs 0.11; the next level was taken on it, said 0.82, read 4.16, and
///   the run cost 213 CPU s where doubling here costs 80.
/// - A clear signal needs no level above: S2 5 ms rung 1 goes to the next level on its own read at 704 pairs (seeds
///   0, 1, 2), where the carried signal kept seed 1 doubling to 2816 pairs.
pub(crate) fn signal(own: &Read) -> f64 {
    let near = if own.se.is_finite() { own.x - quantile(own.nu, 1) * own.se } else { own.x };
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
    let mu = signal(own);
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
    let per: Vec<(f64, f64, f64)> = crate::threads::par(|| {
        read
            .reads
            .par_iter()
            .enumerate()
            .map(|(i, r)| {
                let up = above.get(i).copied().flatten();
                let g = r.nu + 1.0;
                (read.far(i), far_after(r, up.as_ref(), 2.0 * g, 1.0), far_after(r, up.as_ref(), g, lower))
            })
            .collect()
    });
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
/// far ends per look from `start` trajectories (none: not standable or over the cap); `sized` whether this level's
/// read is a size (module documentation: where not, it neither stands nor doubles); `stand(far, n)` the count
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
    sized: bool,
    double: bool,
    finer: bool,
    count: &(dyn Fn(&[f64], usize) -> Option<usize> + Sync),
    stand: &(dyn Fn(&[f64], usize) -> Option<f64> + Sync),
) -> Priced {
    let nf = n as f64;
    let double = double && sized;
    // The three counts, each a pure function of its far ends, on the pool at once.
    let (n_s, (n_d, n_f)) = crate::threads::par(|| {
        rayon::join(
            || if sized { stand(&ahead.now, n) } else { None },
            || {
                rayon::join(
                    || if double { count(&ahead.double, 2 * n).map(|c| c as f64) } else { None },
                    || if finer { count(&ahead.finer, n).map(|c| c as f64) } else { None },
                )
            },
        )
    });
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
