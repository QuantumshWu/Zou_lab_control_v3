//! LIMIT-P research (`ZLC_PILOT`, default off: the pilot as before, bit for bit): the pilot's one decision
//! (`research/LIMIT_P_pilot_spread.md` §3, the specification §4.2; `LIMIT_H_phases.md` §20.14).
//!
//! - After every read one decision: stand, double this level's pairs, or read the next level. Each way is priced as
//!   the work spent from now on plus the product's work after it, on one assumption, and the least is taken; a tie
//!   stands.
//! - **The booking's far end** (item 1): F = max(x, 0) + t_b·se, t_b the family's Šidák tail (`ZLC_PILOT=fam`) or one
//!   look's (`ZLC_PILOT=one`, `LIMIT_H` §20.3 item 4). Standing, pricing and booking read it alike (`PairRead::far`).
//! - **The count** (item 2): the product's own stop on the accounts the level would book (`product::stop_count`).
//! - **Standable** (item 3): every look with A² < ε² has A² + c² < ε², and the order is not refuted.
//! - **After a way** (item 4): per look μ̂ the inverse-variance mean of this read and the level above's carried by
//!   2^{−2p} (where held and not refuted; else max(x, 0)), z = (x − μ̂)/se, v from se² = 4μ̂v/g + 2v²/(g(g − 1)) (the
//!   read's own U-statistic variance), split by the level above into the share moving as τ^{2p} and the rest (part 3,
//!   §12), and on the way's (g_o, μ_o, v_o) F_o = max(μ_o + z·se_o, 0) + t_b(g_o − 1, m)·se_o.
//! - **The prices** (item 5): R_S the least over the standable levels read of (N − n)⁺·w, N there the expected count
//!   over the reads' own distribution (part 3, §11; `product::expected_count`); R_D = n(w_τ + w_2τ) +
//!   (N_D − 2n)⁺·w_τ; R_F = n·w_τ/2 + (N_F − n)⁺·w_τ/2, w_τ/2 = w_τ²/w_2τ; a count of none (no room, over the cap) is
//!   infinite. Every price infinite: the next level where there is one (no read said it cannot stand there; the
//!   specification's "the beyond extreme"), else more pairs where room is left, else the end.

use super::PairRead;
use crate::looks::quantile;
use motion_core::units::ORDER;
use motion_stats::Read;

/// Which tail the booking's far end reads (spec item 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Booking {
    /// The family's Šidák tail over the level's m looks (the product's code before).
    Family,
    /// One look's: Student t(ν) at the two-sided tail (`LIMIT_H` §20.3 item 4).
    One,
}

impl Booking {
    /// t_b(ν, m).
    pub fn tail(self, nu: f64, looks: usize) -> f64 {
        match self {
            Booking::Family => quantile(nu, looks),
            Booking::One => quantile(nu, 1),
        }
    }
}

/// The research switch: `ZLC_PILOT=fam` (or `1`) the one decision with the family's tail, `ZLC_PILOT=one` with one
/// look's; anything else, or unset, none (the pilot as before).
pub(crate) fn rule() -> Option<Booking> {
    match std::env::var("ZLC_PILOT").as_deref() {
        Ok("fam") | Ok("1") => Some(Booking::Family),
        Ok("one") => Some(Booking::One),
        _ => None,
    }
}

/// The signal's estimate μ̂ of a look (spec item 4): the inverse-variance mean of its own read and the level above's
/// carried by 2^{−2p}; its own max(x, 0) without one; never below zero.
pub(crate) fn signal(own: &Read, above: Option<&Read>) -> f64 {
    let carry = 2_f64.powi(2 * ORDER);
    let mu = match above {
        Some(a) if a.se.is_finite() && own.se.is_finite() && a.x.is_finite() => {
            let (x2, s2) = (a.x / carry, a.se / carry);
            match (own.se > 0.0, s2 > 0.0) {
                (true, true) => {
                    let (w1, w2) = (1.0 / (own.se * own.se), 1.0 / (s2 * s2));
                    (w1 * own.x + w2 * x2) / (w1 + w2)
                }
                (false, _) => own.x,
                (true, false) => x2,
            }
        }
        _ => own.x,
    };
    mu.max(0.0)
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
/// LIMIT-P part 3 (`LIMIT_P_pilot_spread.md` §12): with the level above's read of the look, v is split into the
/// share that goes as τ^{2p} -- the trajectories' own step errors differing --, v₁ = (v_u − v)/(2^{2p} − 1) from the
/// two levels' v (each the root of its own read's variance, the level above's at the signal 2^{2p}·μ̂), within
/// [0, v], and the rest v₀ = v − v₁, which does not move with τ: after the way v_o = v₀ + v₁·`lower`. Without the
/// level above, all of v is taken as not moving (one read cannot split it).
pub(crate) fn far_after(own: &Read, above: Option<&Read>, groups: f64, lower: f64, booking: Booking, looks: usize) -> f64 {
    if !own.se.is_finite() || own.x.is_nan() {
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
    (mu_o + z * se_o).max(0.0) + booking.tail(groups - 1.0, looks) * se_o
}

/// The ways after a read (spec item 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    Stand,
    Double,
    Finer,
}

/// The far ends per look: this read's, and after doubling and after the next level (spec item 4). `above` per look the
/// level above's read where held and the order not refuted.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ahead {
    pub now: Vec<f64>,
    pub double: Vec<f64>,
    pub finer: Vec<f64>,
}

pub(crate) fn ahead(read: &PairRead, above: &[Option<Read>]) -> Ahead {
    let booking = read.booking.unwrap_or(Booking::Family);
    let m = read.reads.len();
    let lower = 2_f64.powi(-2 * ORDER);
    let mut a = Ahead::default();
    for (i, r) in read.reads.iter().enumerate() {
        let up = above.get(i).copied().flatten().filter(|_| !read.not_asymptotic.get(i).copied().unwrap_or(false));
        let g = r.nu + 1.0;
        a.now.push(read.far(i));
        a.double.push(far_after(r, up.as_ref(), 2.0 * g, 1.0, booking, m));
        a.finer.push(far_after(r, up.as_ref(), g, lower, booking, m));
    }
    a
}

/// The prices and counts of the three ways (spec item 5). `n` the pairs read; `w` per trajectory [w_τ, w_2τ, w_τ/2];
/// `stood` the least (N − n)⁺·w over the standable levels read before; `count(far, start)` the product's count on the
/// far ends per look from `start` trajectories (none: not standable or over the cap); `stand(far, n)` the count
/// standing here costs in expectation (LIMIT-P part 3, §11: E[min(N, cap)] over the reads' own distribution -- after
/// standing no decision is left, so not the count on the read itself); `standable` whether this read may stand (the
/// order not refuted); `double`, `finer` whether the ways exist.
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
    standable: bool,
    double: bool,
    finer: bool,
    count: &dyn Fn(&[f64], usize) -> Option<usize>,
    stand: &dyn Fn(&[f64], usize) -> Option<f64>,
) -> Priced {
    let nf = n as f64;
    let n_s = if standable { stand(&ahead.now, n) } else { None };
    let n_d = if double { count(&ahead.double, 2 * n).map(|c| c as f64) } else { None };
    let n_f = if finer { count(&ahead.finer, n).map(|c| c as f64) } else { None };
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
    } else if finer {
        Some(Way::Finer)
    } else if double {
        Some(Way::Double)
    } else {
        None
    };
    Priced { prices, counts: [n_s, n_d, n_f], way }
}
