//! LIMIT STUDY F: the kernel of limit_f.rs for n ≤ 16 (pairs ≤ 256), the couplings a quadratic in t per slot (the
//! explicit models' three nodes), the sums per (slot, node) with the Lagrange weights. Generated from limit_f.rs.
#![allow(dead_code)]
//! LIMIT STUDY F (research only, never committed): one step's kernel for the G models (n ≤ 8, exact blocks), every
//! scene through the same algorithm (LIMIT_F_stepkernel.md §2):
//! 1. the rest generator's eigen-decomposition per block, its centre out (a common phase per block cancels in every
//!    within-block form);
//! 2. the beat slots kept only where they hold a number; in the eigen-basis each coupling entry turns at its own known
//!    frequency ω = λ_p − λ_q − ν_k;
//! 3. the interaction picture y (x = V e^{−i(Λ−C)s} y) carried node to node by the first Magnus term integrated
//!    exactly at those frequencies, M(s) = E⁻¹(s)·[Σ_k H_k(s)·(Ĝ_k ⊘ iω)]·E(s), Ω₁ = M(s_b) − M(s_a); an entry with
//!    |ω|τ small by its own series; e^{Ω₁} by three Taylor terms;
//! 4. one Gauss–Legendre rule over the step; the pairs (a, b) whose kick form or ringing matters to the target kept,
//!    the others booked; among the kept, those turning faster than the cap integrated against their own phase exactly
//!    (Filon weights on the same nodes: the envelope e^{(Im λ_a + Im λ_b)s}y_a y_b*H_k/‖x‖² is slow), the rest on the
//!    nodes; the cap chosen by the cheapest total;
//! 5. the kick contracted with V†∂G_kV once; the survival law the norm's log (an identity of the no-jump evolution);
//!    the middle and the end states.
//! The phases of all nodes in one batch (`cexp_batch`). Every buffer in the workspace, made once.
use motion_core::C64;

/// e^{a + ib} for every (a, b), branch-free: exp by 2^k·e^r (|r| ≤ ln2/2, degree 13), sin/cos by Cody–Waite reduction
/// to |r| ≤ π/4 (degrees 15/16) and the quadrant's signs as arithmetic.
pub(crate) fn cexp_batch_unused(re: &[f64], im: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    const LN2: f64 = std::f64::consts::LN_2;
    const P1: f64 = 1.570_796_326_734_125_6;
    const P2: f64 = 6.077_100_506_303_966e-11;
    const P3: f64 = 2.022_266_248_795_950_7e-21;
    let n = re.len();
    for i in 0..n {
        let a = re[i];
        let k = (a / LN2).round();
        let r = a - k * LN2;
        let mut e = 1.0 / 6227020800.0;
        e = e * r + 1.0 / 479001600.0;
        e = e * r + 1.0 / 39916800.0;
        e = e * r + 1.0 / 3628800.0;
        e = e * r + 1.0 / 362880.0;
        e = e * r + 1.0 / 40320.0;
        e = e * r + 1.0 / 5040.0;
        e = e * r + 1.0 / 720.0;
        e = e * r + 1.0 / 120.0;
        e = e * r + 1.0 / 24.0;
        e = e * r + 1.0 / 6.0;
        e = e * r + 0.5;
        e = e * r + 1.0;
        e = e * r + 1.0;
        let scale = f64::from_bits(((k as i64 + 1023) << 52) as u64);
        let m = e * scale;
        let b = im[i];
        let q = (b / P1).round();
        let t = ((b - q * P1) - q * P2) - q * P3;
        let t2 = t * t;
        let mut s = -1.0 / 1307674368000.0;
        s = s * t2 + 1.0 / 6227020800.0;
        s = s * t2 - 1.0 / 39916800.0;
        s = s * t2 + 1.0 / 362880.0;
        s = s * t2 - 1.0 / 5040.0;
        s = s * t2 + 1.0 / 120.0;
        s = s * t2 - 1.0 / 6.0;
        s = s * t2 + 1.0;
        s *= t;
        let mut c = 1.0 / 20922789888000.0;
        c = c * t2 - 1.0 / 87178291200.0;
        c = c * t2 + 1.0 / 479001600.0;
        c = c * t2 - 1.0 / 3628800.0;
        c = c * t2 + 1.0 / 40320.0;
        c = c * t2 - 1.0 / 720.0;
        c = c * t2 + 1.0 / 24.0;
        c = c * t2 - 0.5;
        c = c * t2 + 1.0;
        let j = q - 4.0 * (q * 0.25).floor();
        let (j0, j1, j2, j3) = ((j == 0.0) as u8 as f64, (j == 1.0) as u8 as f64, (j == 2.0) as u8 as f64, (j == 3.0) as u8 as f64);
        let cs = c * (j0 - j2) + s * (j3 - j1);
        let sn = s * (j0 - j2) + c * (j1 - j3);
        out_re[i] = m * cs;
        out_im[i] = m * sn;
    }
}

/// The kernel's inputs for one step (the step's own prelude made them: the middle node at r_h, its Doppler frame).
pub(crate) struct StepIn<'a> {
    pub n: usize,
    pub blocks: &'a [Vec<usize>],
    /// G_0 + diag(Doppler), n × n
    pub g0: &'a [C64],
    /// The coupling slots (k ≥ 1 with a number): generator, rate ν_k in time from the step's start, phase P_k at s = 0.
    pub gk: Vec<([Option<&'a [C64]>; 3], f64, C64)>,
    /// The sums' slots: (ν, P at t = 0, the node j of the Lagrange weight or None); `grads` one a sum slot.
    pub sums: Vec<(f64, C64, Option<usize>)>,
    /// The Lagrange weights' frame: s = frac0 + t/τ_full (`step::lagrange`).
    pub lag: (f64, f64),
    /// The kick's forms per summed slot (0 first, then the coupling slots in order): per axis ∂_iG (n × n).
    pub grads: Vec<[&'a [C64]; 3]>,
    pub tau: f64,
    pub x0: &'a [C64],
    /// The target relative accuracy of the step's integrals.
    pub tol: f64,
    /// Force the cap (rad/µs; ∞: no Filon pair) instead of choosing it.
    pub cap: Option<f64>,
    /// The kick's expected size (1/µm, e.g. the step's predicted τ·force): the dropped pairs are then booked against
    /// it (absolute bound ≤ tol·kick_scale) instead of against the largest pair.
    pub kick_scale: Option<f64>,
}

thread_local! {
    /// LIMIT_S part 8 (diagnostic): the walk's "small" section in TSC cycles: N at the node, the small Ω₂ elements, the
    /// block commutators, the small first-order elements; counts: nodes, Σ small Ω₂ elements, Σ N's combos×powers,
    /// Σ small first-order elements
    pub(crate) static W2T: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
    pub(crate) static W2C: std::cell::Cell<[f64; 4]> = const { std::cell::Cell::new([0.0; 4]) };
}
pub(crate) const W2T_NAMES: [&str; 4] = ["N at the node", "small Omega_2 elements", "block commutators", "small first-order elements"];
#[inline]
fn w2t(on: bool, k: usize, t: &mut u64) {
    if on {
        let now = motion_core::kt::rdtsc();
        W2T.with(|c| {
            let mut a = c.get();
            a[k] += now.wrapping_sub(*t);
            c.set(a);
        });
        *t = now;
    }
}
/// Per-section nanoseconds of the last runs (`Kernel::timing`).
pub(crate) const SECTIONS16: [&str; 11] = ["decompose", "couplings + forms", "pairs + rule", "phases", "walk", "Filon pairs", "kick", "walk: P,M", "walk: small", "walk: taylor", "walk: x, sums"];

#[derive(Default)]
pub(crate) struct Kernel {
    pub lam: Vec<C64>,
    pub centre: Vec<f64>,
    pub v: Vec<C64>,
    pub w: Vec<C64>,
    pub pairs: Vec<(u8, u8)>,
    pub block_of: Vec<usize>,
    /// [slot][nn] Ĝ_k ⊘ iω (the regular entries)
    pub gp: Vec<C64>,
    /// the entries with |ω|τ < 0.05: (p, q, slot, g, ω)
    pub small: Vec<(u8, u8, u8, [C64; 3], C64)>,
    pub has_coupling: bool,
    pub kept: Vec<(u8, u8)>,
    pub filon: Vec<(u8, u8)>,
    pub booked: f64,
    pub forms: Vec<C64>,
    pub times: Vec<f64>,
    pub weights: Vec<f64>,
    pub ph_re: Vec<f64>,
    pub ph_im: Vec<f64>,
    pub out_re: Vec<f64>,
    pub out_im: Vec<f64>,
    pub sums: Vec<C64>,
    pub y: Vec<C64>,
    pub om: Vec<C64>,
    pub mprev: Vec<C64>,
    pub mnow: Vec<C64>,
    pub pk: Vec<C64>,
    pub tmp: Vec<C64>,
    pub tmp2: Vec<C64>,
    pub z: Vec<C64>,
    pub x: Vec<C64>,
    pub x_mid: Vec<C64>,
    pub x_end: Vec<C64>,
    pub amp: Vec<f64>,
    pub sig: Vec<f64>,
    pub small_prev: Vec<C64>,
    /// Filon: per Filon pair and node the envelope g, per (pair, slot) the sum
    pub env: Vec<C64>,
    pub kick: [f64; 3],
    pub law: f64,
    pub points: usize,
    pub bandwidth: f64,
    pub scratch: motion_core::EigScratch,
    pub g0m: motion_core::Mat,
    pub timing: bool,
    pub ns: [u64; 11],
    pub table: Option<std::sync::Arc<RuleTable>>,
    pub rates: Vec<f64>,
    pub cands: Vec<f64>,
    pub gp_re: Vec<f64>,
    pub gp_im: Vec<f64>,
    pub colnorm: Vec<f64>,
    pub slab: Vec<C64>,
    pub pidx: Vec<usize>,
    pub pa: Vec<u8>,
    pub pb: Vec<u8>,
    pub mp: Vec<C64>,
    pub omp: Vec<C64>,
    pub pr: Vec<f64>,
    pub pim: Vec<f64>,
    pub leg: Vec<f64>,
    pub leg_m: usize,
    pub bes: Vec<f64>,
    pub old_eig: bool,
    pub lay: Lay,
    pub norm0: f64,
    pub node_s: Vec<f64>,
    pub node_ln: Vec<f64>,
    pub node_y: Vec<f64>,
    pub node_m: Vec<f64>,
    pub node_small: Vec<C64>,
    pub jump_evals: usize,
    pub maxpow: Vec<usize>,
    pub hat: Vec<C64>,
    pub sr: Vec<f64>,
    pub sim: Vec<f64>,
    pub warm: bool,
    pub warm_rounds: [u64; 9],
    pub prev_v: Vec<[C64; 256]>,
    pub prev_w: Vec<[C64; 256]>,
    pub prev_m: Vec<usize>,
    pub booked_abs: f64,
    pub pwall: Vec<C64>,
    pub taylor: usize,
    pub force_points: usize,
    /// LIMIT_S part 6 (`LIMS_FEST=1`): the Filon pairs' interpolation error of the last run (relative to the kick), booked
    /// into `booked`; the runs redone at the points resolving the envelopes' micromotion; the micromotion's largest κ
    pub filon_est: f64,
    pub filon_retry: usize,
    pub filon_kmicro: f64,
    /// LIMIT_S part 7: the points of the run a Filon rerun discarded (0 without a rerun; the counted work adds it)
    pub fest_discard: usize,
    retrying: bool,
    bes2: Vec<f64>,
    pub magnus2: bool,
    pub ga: Vec<C64>,
    pub ga_re: Vec<f64>,
    pub ga_im: Vec<f64>,
    /// LIMIT_S part 3 (`LIMS_WALK=1`): the walk's own error, relative to ‖y‖, summed over the gaps -- e^Ω's Taylor rest
    /// (the terms taken until the rest's bound is within the kernel's tol share of the gap) and the Magnus rest by the
    /// embedded pair (the walk without its second term against with it: ‖Ω₂y‖; against RK4 it bounds the walk on all
    /// typical scenes, LIMIT_S §22); per stored node the same for its gap (a partial gap -- jump search, readings --
    /// leaves Ω₂ out). Zero with the switch off.
    pub walk_err: f64,
    /// diagnostic: Σ ‖Ω₂y‖·‖Ω₁‖_F/‖y‖ + the Taylor rest, the next Magnus term's size (under-books up to 50×, §22)
    pub walk_lower: f64,
    pub node_err: Vec<f64>,
    /// the walk's statistics: Taylor terms taken, gaps, the largest ‖Ω₁‖_F of a gap
    pub walk_terms: usize,
    pub walk_gaps: usize,
    pub walk_rmax: f64,
    /// LIMIT_S part 5 (`LIMS_M2X=1`): the walk's second Magnus term of the regular couplings exactly (`x2_prepare`):
    /// per slot pair (k, k') and power d the antiderivative's coefficients of [Ĝ_k(s), P_k'(s)] (SoA, pairs' order),
    /// the elements whose rate is small (by quadrature: pair, its two states, the slot pair, Z_d, rate), their phase at
    /// the last node, and per stored node N(s) and those phases (the partial gaps take Ω₂ from them)
    pub x2_on: bool,
    /// LIMIT_S part 6: the exact Ω₂'s own operations in the last run (complex multiply-adds; the counted work adds them)
    pub x2_ops: f64,
    pub x2_re: Vec<f64>,
    pub x2_im: Vec<f64>,
    pub x2_combo: Vec<(usize, usize)>,
    /// LIMIT_S part 6: the regular part of N by its rate: the slot pairs (k, k') with the same ν_k + ν_k' summed into one
    /// (a representative pair for H_k H_k', each P folded in Ĝ), with its highest power of s; `x2_gre/x2_gim` [group][d][pair]
    pub x2_grp: Vec<(usize, usize, usize)>,
    pub x2_gre: Vec<f64>,
    pub x2_gim: Vec<f64>,
    pub x2_small: Vec<(usize, usize, usize, usize, [C64; 5], C64)>,
    pub x2_prev: Vec<C64>,
    pub node_n: Vec<f64>,
    pub node_x2s: Vec<C64>,
    /// LIMIT_S part 7 (`LIMS_FDRESS=1`): what the walk stores at the Gauss nodes for the dressed quadrature
    pub fd: crate::limit_s_fdress::FdStore,
    /// LIMIT_S part 8 (`LIMS_FD8`): its scratch and absolute booked parts; with `LIMS_FD8=2` part 7's booked (compared)
    pub fd8: crate::limit_s_fd8::Fd8Scratch,
    pub fd8_old: f64,
}

fn tick(on: bool, t: &mut std::time::Instant, acc: &mut u64) {
    if on {
        let now = std::time::Instant::now();
        *acc += (now - *t).as_nanos() as u64;
        *t = now;
    }
}

/// j_l(x) for l < m into `out`: upward from j₀, j₁ where l < |x| (stable there), Miller's downward recurrence from
/// above for the rest, normalized on j₀. j_l(−x) = (−1)^l j_l(x).
fn spherical_bessels(x: f64, m: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(m, 0.0);
    let ax = x.abs();
    if ax < 1e-8 {
        out[0] = 1.0;
        return;
    }
    let (j0, j1) = (ax.sin() / ax, ax.sin() / (ax * ax) - ax.cos() / ax);
    if ax >= m as f64 {
        out[0] = j0;
        if m > 1 {
            out[1] = j1;
        }
        for l in 1..m.saturating_sub(1) {
            out[l + 1] = (2 * l + 1) as f64 / ax * out[l] - out[l - 1];
        }
    } else {
        let top = (m + 16 + ax as usize).min(127);
        let inv = 1.0 / ax;
        let (mut f1, mut f0) = (0.0f64, 1e-300f64);
        let mut vals = [0.0f64; 128];
        vals[top] = f0;
        for l in (1..=top).rev() {
            let fm = (2 * l + 1) as f64 * inv * f0 - f1;
            f1 = f0;
            f0 = fm;
            vals[l - 1] = f0;
            if f0.abs() > 1e200 {
                for v in vals[l - 1..=top].iter_mut() {
                    *v *= 1e-200;
                }
                f0 *= 1e-200;
                f1 *= 1e-200;
            }
        }
        let norm = if j0.abs() > j1.abs() { j0 / vals[0] } else { j1 / vals[1] };
        for l in 0..m {
            out[l] = vals[l] * norm;
        }
    }
    if x < 0.0 {
        for (l, v) in out.iter_mut().enumerate() {
            if l % 2 == 1 {
                *v = -*v;
            }
        }
    }
}

/// LIMIT_S part 7: the spherical Bessels for the dressed quadrature's Filon weights and the Filon estimate (`LIMS_FEST`):
/// as `spherical_bessels`, but the downward recursion started at m + 16 + |x| whatever its size (the old one stops at
/// 127 and indexes past its 128-long store once m > 128 with |x| < m: the part-six FEST reruns panicked there).
pub(crate) fn spherical_bessels_pub(x: f64, m: usize, out: &mut Vec<f64>) {
    let ax = x.abs();
    if ax < 1e-8 || ax >= m as f64 || m + 16 + (ax as usize) <= 127 {
        return spherical_bessels(x, m, out);
    }
    out.clear();
    out.resize(m, 0.0);
    let (j0, j1) = (ax.sin() / ax, ax.sin() / (ax * ax) - ax.cos() / ax);
    let top = m + 16 + ax as usize;
    let inv = 1.0 / ax;
    let (mut f1, mut f0) = (0.0f64, 1e-300f64);
    let mut vals = vec![0.0f64; top + 1];
    vals[top] = f0;
    for l in (1..=top).rev() {
        let fm = (2 * l + 1) as f64 * inv * f0 - f1;
        f1 = f0;
        f0 = fm;
        vals[l - 1] = f0;
        if f0.abs() > 1e200 {
            for v in vals[l - 1..=top].iter_mut() {
                *v *= 1e-200;
            }
            f0 *= 1e-200;
            f1 *= 1e-200;
        }
    }
    let norm = if j0.abs() > j1.abs() { j0 / vals[0] } else { j1 / vals[1] };
    for l in 0..m {
        out[l] = vals[l] * norm;
    }
    if x < 0.0 {
        for (l, v) in out.iter_mut().enumerate() {
            if l % 2 == 1 {
                *v = -*v;
            }
        }
    }
}

/// LIMIT_S part 7: P_l(t_i)·(2l + 1)·w_i, [i][l] (the Filon weights' rows, as the Filon section builds them).
pub(crate) fn legendre_rows(rule: &motion_core::Rule, m: usize) -> Vec<f64> {
    let mut leg = Vec::with_capacity(m * m);
    for i in 0..m {
        let t = rule.nodes[i];
        let (mut p0, mut p1) = (1.0f64, t);
        for l in 0..m {
            let pl = if l == 0 { p0 } else { p1 };
            leg.push(pl * (2 * l + 1) as f64 * rule.weights[i]);
            if l >= 1 {
                let p2 = ((2 * l + 1) as f64 * t * p1 - l as f64 * p0) / (l + 1) as f64;
                p0 = p1;
                p1 = p2;
            }
        }
    }
    leg
}

/// Per m the largest κ whose rule needs no more than m points (`points_for` at κ), for one tolerance; made once.
pub(crate) struct RuleTable {
    pub tol: f64,
    pub gauss: Vec<f64>,
    pub interp: Vec<f64>,
}

static RULE_TABLES: std::sync::Mutex<Vec<std::sync::Arc<RuleTable>>> = std::sync::Mutex::new(Vec::new());
/// LIMIT F round 25: the Filon pairs' first-order dressing (the fast couplings' P z) taken out of their envelope and
/// integrated on the nodes: ρ̂_ab = z̃_a z̃_b* (Filon, z̃ = z − P^f z) + (P^f z)_a z_b* + z_a (P^f z)_b* (nodes), P^f the
/// walk's P on the Filon pairs only.
pub(crate) static DRESS9: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 25: the dressing's sign flipped (diagnostic).
pub(crate) static DRESS9_NEG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 25: the split made exact: Filon on z̃_a z̃_b* + w_a w_b* (both fast), nodes on w_a z̃_b* + z̃_a w_b*.
pub(crate) static DRESS9_EXACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl RuleTable {
    /// One table per tolerance for the process (built once: about 40 ms).
    pub fn shared(tol: f64) -> std::sync::Arc<RuleTable> {
        let mut all = RULE_TABLES.lock().unwrap();
        if let Some(t) = all.iter().find(|t| t.tol == tol) {
            return t.clone();
        }
        let t = std::sync::Arc::new(RuleTable::new(tol));
        all.push(t.clone());
        t
    }
    pub fn new(tol: f64) -> RuleTable {
        let last = |f: &dyn Fn(f64) -> usize, m: usize| -> f64 {
            // the largest κ with f(κ) ≤ m, by bisection on [0, 4m]
            let (mut lo, mut hi) = (0.0f64, 4.0 * m as f64 + 4.0);
            if f(hi) <= m {
                return hi;
            }
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if f(mid) <= m { lo = mid } else { hi = mid }
            }
            lo
        };
        let tail_l = |kappa: f64| -> usize {
            let mut l = (kappa - 0.5).ceil().max(0.0) as usize;
            if kappa > 0.0 {
                while crate::quadrature::tail(kappa, l) > tol {
                    l += 1;
                }
            }
            l
        };
        let g = |k: f64| ((tail_l(k) + 4 + 1) / 2).max(3);
        let i = |k: f64| (tail_l(k) + 2).max(3);
        RuleTable { tol, gauss: (0..400).map(|m| last(&g, m)).collect(), interp: (0..400).map(|m| last(&i, m)).collect() }
    }
    pub fn gauss_points(&self, kappa: f64) -> usize {
        self.gauss.partition_point(|&k| k < kappa).max(3)
    }
    pub fn interp_points(&self, kappa: f64) -> usize {
        self.interp.partition_point(|&k| k < kappa).max(3)
    }
}

/// The fewest Gauss–Legendre points over a width τ for a bandwidth (rad/µs), the Bessel tail below tol, degree 4.
#[allow(dead_code)]
fn points_for(bw: f64, tau: f64, tol: f64) -> usize {
    let kappa = 0.5 * bw * tau;
    let mut l = (kappa - 0.5).ceil().max(0.0) as usize;
    if kappa > 0.0 {
        while crate::quadrature::tail(kappa, l) > tol {
            l += 1;
        }
    }
    ((l + 4 + 1) / 2).max(3)
}

impl Kernel {
    pub fn run(&mut self, inp: &StepIn) {
        let _ftz = FtzGuard::new();
        let lagw = |t: f64, j: Option<usize>| -> f64 {
            match j {
                None => 1.0,
                Some(j) => {
                    let s = inp.lag.0 + t / inp.lag.1;
                    [2.0 * s * s - s, 1.0 - 4.0 * s * s, 2.0 * s * s + s][j]
                }
            }
        };
        let n = inp.n;
        let nn = n * n;
        let tau = inp.tau;
        let on = self.timing;
        let mut clock = std::time::Instant::now();
        // 1. blocks' eigen-decomposition (centres out)
        self.g0m.rows = n;
        self.g0m.cols = n;
        self.g0m.data.clear();
        self.g0m.data.extend_from_slice(inp.g0);
        self.lam.clear();
        self.lam.resize(n, C64::ZERO);
        self.centre.clear();
        self.centre.resize(n, 0.0);
        self.v.clear();
        self.v.resize(nn, C64::ZERO);
        self.w.clear();
        self.w.resize(nn, C64::ZERO);
        self.pairs.clear();
        self.block_of.clear();
        self.block_of.resize(n, 0);
        for (bi, b) in inp.blocks.iter().enumerate() {
            for &p in b {
                self.block_of[p] = bi;
            }
        }
        if self.old_eig {
            // CHECK8 §6: a failure is the step's, reported; the identity in its place (the step is discarded)
            let (eig, _) = match motion_core::eig_blocks_in(&self.g0m, inp.blocks, motion_core::EigOptions { kappa: false, centre: true }, &mut self.scratch) {
                Ok(e) => e,
                Err(e) => {
                    crate::limit_f::kernel_failed(format!("the explicit kernel's block decomposition: {e:?}"));
                    let blocks: Vec<Vec<usize>> = inp.blocks.to_vec();
                    let unit = |m: usize| motion_core::Mat { rows: m, cols: m, data: (0..m * m).map(|i| if i % (m + 1) == 0 { C64::ONE } else { C64::ZERO }).collect() };
                    let eigs = blocks
                        .iter()
                        .map(|b| motion_core::Eig { values: b.iter().map(|&p| inp.g0[p * n + p]).collect(), right: unit(b.len()), left: unit(b.len()), cond: vec![1.0; b.len()], kappa2: f64::NAN })
                        .collect();
                    (motion_core::EigBlocks { blocks, eigs }, motion_core::Work::default())
                }
            };
            for (block, e) in eig.blocks.iter().zip(&eig.eigs) {
                let c = block.iter().map(|&p| inp.g0[p * n + p].re).sum::<f64>() / block.len() as f64;
                for (kk, &i) in block.iter().enumerate() {
                    self.lam[i] = e.values[kk] - C64::real(c);
                    self.centre[i] = c;
                    for (l, &j) in block.iter().enumerate() {
                        self.v[j * n + i] = e.right[(l, kk)];
                        self.w[i * n + j] = e.left[(kk, l)];
                    }
                }
                for &a in block {
                    for &b in block {
                        self.pairs.push((a as u8, b as u8));
                    }
                }
            }
            drop(eig);
        } else {
            if self.prev_v.len() != inp.blocks.len() {
                self.prev_v = vec![[C64::ZERO; 256]; inp.blocks.len()];
                self.prev_w = vec![[C64::ZERO; 256]; inp.blocks.len()];
                self.prev_m = vec![0; inp.blocks.len()];
            }
            for (bi, block) in inp.blocks.iter().enumerate() {
                let m = block.len();
                let c = block.iter().map(|&p| inp.g0[p * n + p].re).sum::<f64>() / m as f64;
                let mut a = [C64::ZERO; 256];
                for (r, &p) in block.iter().enumerate() {
                    for (cc, &q) in block.iter().enumerate() {
                        a[r * m + cc] = inp.g0[p * n + q];
                    }
                    a[r * m + r] -= C64::real(c);
                }
                let (mut vals, mut rt, mut lf) = ([C64::ZERO; 16], [C64::ZERO; 256], [C64::ZERO; 256]);
                let mut warmed = false;
                if self.warm && self.prev_m[bi] == m {
                    rt = self.prev_v[bi];
                    lf = self.prev_w[bi];
                    match Err::<usize, ()>(()) {
                        Ok(r) => {
                            warmed = true;
                            self.warm_rounds[r.min(7)] += 1;
                        }
                        Err(()) => self.warm_rounds[8] += 1,
                    }
                }
                if !warmed {
                    if eig_small(&a, m, &mut vals, &mut rt, &mut lf).is_err() {
                        // CHECK8 §6: the step's failure, reported; the identity in its place (the step is discarded)
                        crate::limit_f::kernel_failed(format!("the explicit kernel's block decomposition (block {block:?}): the QR sweeps did not converge"));
                        (vals, rt, lf) = ([C64::ZERO; 16], [C64::ZERO; 256], [C64::ZERO; 256]);
                        for k in 0..m {
                            vals[k] = a[k * m + k];
                            rt[k * m + k] = C64::ONE;
                            lf[k * m + k] = C64::ONE;
                        }
                    }
                }
                self.prev_v[bi] = rt;
                self.prev_w[bi] = lf;
                self.prev_m[bi] = m;
                for (kk, &i) in block.iter().enumerate() {
                    self.lam[i] = vals[kk];
                    self.centre[i] = c;
                    for (l, &j) in block.iter().enumerate() {
                        self.v[j * n + i] = rt[l * m + kk];
                        self.w[i * n + j] = lf[kk * m + l];
                    }
                }
                for &a in block {
                    for &b in block {
                        self.pairs.push((a as u8, b as u8));
                    }
                }
            }
        }
        tick(on, &mut clock, &mut self.ns[0]);
        // 2. couplings Ĝ_k = W G_k V on the blocks' pairs, as Ĝ ⊘ iω (regular) or the small list
        let kc = inp.gk.len();
        self.gp.clear();
        self.gp.resize(3 * kc * nn, C64::ZERO);
        self.ga.clear();
        self.ga.resize(3 * kc * nn, C64::ZERO);
        self.maxpow.clear();
        self.small.clear();
        self.has_coupling = false;
        let mut tmp = std::mem::take(&mut self.tmp);
        tmp.clear();
        tmp.resize(nn, C64::ZERO);
        let mut hat = std::mem::take(&mut self.hat);
        hat.clear();
        hat.resize(3 * nn, C64::ZERO);
        for (ki, (orders, nu, ph)) in inp.gk.iter().enumerate() {
            let (nu, ph) = (*nu, *ph);
            let mut top = 0usize;
            for (pw, mat) in orders.iter().enumerate() {
                let Some(gk) = mat else { continue };
                top = pw;
                for &(p, b) in &self.pairs {
                    let (p, b) = (p as usize, b as usize);
                    let mut s = C64::ZERO;
                    for &q in &inp.blocks[self.block_of[p]] {
                        s = s.mul_add(gk[p * n + q], self.v[q * n + b]);
                    }
                    tmp[p * n + b] = s;
                }
                for &(a, b) in &self.pairs {
                    let (a, b) = (a as usize, b as usize);
                    let mut s = C64::ZERO;
                    for &p in &inp.blocks[self.block_of[a]] {
                        s = s.mul_add(self.w[a * n + p], tmp[p * n + b]);
                    }
                    hat[pw * nn + a * n + b] = C64::new(0.0, -1.0) * s * ph;
                }
            }
            self.maxpow.push(top);
            for &(a, b) in &self.pairs {
                let (a, b) = (a as usize, b as usize);
                let g = [hat[a * n + b], hat[nn + a * n + b], hat[2 * nn + a * n + b]];
                if g.iter().all(|z| *z == C64::ZERO) {
                    continue;
                }
                self.has_coupling = true;
                let omega = self.lam[a] - self.lam[b] - C64::real(nu);
                let thr = if g[1] == C64::ZERO && g[2] == C64::ZERO { 0.05 } else { 2.0 };
                if omega.abs() * tau.max(0.25) < thr {
                    self.small.push((a as u8, b as u8, ki as u8, g, omega));
                } else {
                    let z = C64::new(-omega.im, omega.re);
                    let (z1, z2, z3) = (C64::ONE / z, C64::ONE / (z * z), C64::ONE / (z * z * z));
                    let at = |pw: usize| (ki * 3 + pw) * nn + a * n + b;
                    self.gp[at(0)] = g[0] * z1 - g[1] * z2 + g[2] * z3.scale(2.0);
                    self.gp[at(1)] = g[1] * z1 - g[2] * z2.scale(2.0);
                    self.gp[at(2)] = g[2] * z1;
                    for pw in 0..3 {
                        self.ga[at(pw)] = g[pw];
                    }
                }
            }
            for e in hat.iter_mut() {
                *e = C64::ZERO;
            }
        }
        self.hat = hat;
        let np = self.pairs.len();
        self.gp_re.clear();
        self.gp_im.clear();
        self.ga_re.clear();
        self.ga_im.clear();
        for ki in 0..kc {
            for pw in 0..3 {
                for &(a, b) in &self.pairs {
                    let g = self.gp[(ki * 3 + pw) * nn + a as usize * n + b as usize];
                    self.gp_re.push(g.re);
                    self.gp_im.push(g.im);
                    let g = self.ga[(ki * 3 + pw) * nn + a as usize * n + b as usize];
                    self.ga_re.push(g.re);
                    self.ga_im.push(g.im);
                }
            }
        }
        let _ = np;
        let slots = inp.grads.len();
        if false {
        for (s, gr) in inp.grads.iter().enumerate() {
            for (i, gi) in gr.iter().enumerate() {
                for &(p, b) in &self.pairs {
                    let (p, b) = (p as usize, b as usize);
                    let mut acc = C64::ZERO;
                    for &q in &inp.blocks[self.block_of[p]] {
                        acc = acc.mul_add(gi[p * n + q], self.v[q * n + b]);
                    }
                    tmp[p * n + b] = acc;
                }
                let f = &mut self.forms[(s * 3 + i) * nn..(s * 3 + i + 1) * nn];
                for &(a, b) in &self.pairs {
                    let (a, b) = (a as usize, b as usize);
                    let mut acc = C64::ZERO;
                    for &p in &inp.blocks[self.block_of[a]] {
                        acc = acc.mul_add(self.v[p * n + a].conj(), tmp[p * n + b]);
                    }
                    f[a * n + b] = acc;
                }
            }
        }
        }
        self.tmp = tmp;
        tick(on, &mut clock, &mut self.ns[1]);
        // 4. y(0) = W x0; amplitudes; the pairs that matter; the cap; the rule
        self.y.clear();
        self.y.resize(n, C64::ZERO);
        for &(a, p) in &self.pairs {
            self.y[a as usize] = self.y[a as usize].mul_add(self.w[a as usize * n + p as usize], inp.x0[p as usize]);
        }
        self.amp.clear();
        self.amp.extend(self.y.iter().map(|c| c.abs()));
        for ki in 0..kc {
            for pw in 0..3 {
                for &(a, b) in &self.pairs {
                    let g = self.gp[(ki * 3 + pw) * nn + a as usize * n + b as usize];
                    if g != C64::ZERO {
                        // |e^{iωt}·(B₀ + B₁t + B₂t²)| at both ends
                        self.amp[a as usize] += 2.0 * g.abs() * tau.powi(pw as i32) * self.y[b as usize].abs();
                    }
                }
            }
        }
        for &(a, b, _, g, _) in &self.small {
            self.amp[a as usize] += (g[0].abs() * tau + g[1].abs() * tau * tau / 2.0 + g[2].abs() * tau.powi(3) / 3.0) * self.y[b as usize].abs();
        }
        if AMP_BOUND.load(std::sync::atomic::Ordering::Relaxed) {
            // LIMIT_S part 4: a pair's share of the kick is through x, not y: (E y)_a = (W x)_a, |(W x(s))_a| ≤ ‖w_a‖·‖x(s)‖,
            // and the kick divides by ‖x(s)‖², so ‖w_a‖ bounds component a at every s whatever the couplings do within
            // the step (‖x(0)‖ kept as the common scale). The first-order sum above is no bound (a component zero at the
            // start and fed through two couplings gets 0), and its factor e^{|Im λ_a|τ} -- y's growth, which x does not
            // have -- makes the decaying components' pairs look e^{Γτ/2} larger than the ground ones' and drops those
            amp_in_x(&self.w, &self.pairs, n, inp.x0, &mut self.amp);
        }
        if !AMP_BOUND.load(std::sync::atomic::Ordering::Relaxed) {
            for p in 0..n {
                self.amp[p] *= (self.lam[p].im.abs() * tau).exp().max(1.0);
            }
        }
        let blocks = inp.blocks;
        let block_of = &self.block_of;
        let metric = |v: &[C64], a: usize, b: usize| -> f64 { blocks[block_of[a]].iter().fold(C64::ZERO, |s, &r| s.mul_add(v[r * n + a].conj(), v[r * n + b])).abs() };
        let mut scale = 0.0f64;
        self.colnorm.clear();
        for a in 0..n {
            self.colnorm.push(blocks[block_of[a]].iter().map(|&r| self.v[r * n + a].abs()).sum::<f64>());
        }
        self.sig.clear();
        let mut gmax = [0.0f64; 16];
        for gr in &inp.grads {
            for gi in gr {
                for &(p, q) in &self.pairs {
                    let b = block_of[p as usize];
                    gmax[b] = gmax[b].max(gi[p as usize * n + q as usize].abs());
                }
            }
        }
        for &(a, b) in &self.pairs {
            let (a, b) = (a as usize, b as usize);
            let s = gmax[block_of[a]] * self.colnorm[a] * self.colnorm[b] * self.amp[a] * self.amp[b];
            scale = scale.max(s);
            self.sig.push(s);
        }
        let nscale: f64 = (0..n).map(|a| self.amp[a] * self.amp[a] * metric(&self.v, a, a)).sum();
        self.kept.clear();
        self.booked = 0.0;
        self.booked_abs = 0.0;
        // a dropped pair's share of the kick: slots × τ × sig / min‖x‖² (|Ŝ_ab| ≤ τ amp_a amp_b / min‖x‖²)
        let n_min = inp.x0.iter().map(|c| c.norm_sqr()).sum::<f64>() * (-2.0 * (0..n).map(|p| self.lam[p].im.abs()).fold(0.0, f64::max) * tau).exp();
        let per = inp.grads.len() as f64 * tau / n_min.max(1e-300);
        let keep_all = KEEP_ALL.load(std::sync::atomic::Ordering::Relaxed) || KEEP_ALL_HERE.with(|c| c.get());
        let mut rates = std::mem::take(&mut self.rates);
        rates.clear();
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            let (ai, bi) = (a as usize, b as usize);
            let ring = if ai != bi { metric(&self.v, ai, bi) * self.amp[ai] * self.amp[bi] / nscale.max(1e-300) } else { 0.0 };
            let big = match inp.kick_scale {
                Some(k) => self.sig[e] * per > inp.tol * k,
                None => self.sig[e] > inp.tol * scale,
            };
            if big || ring > inp.tol || keep_all {
                self.kept.push((a, b));
                rates.push((self.lam[ai] - self.lam[bi]).re.abs());
            } else {
                self.booked += self.sig[e] / scale.max(1e-300);
                self.booked_abs += self.sig[e] * per;
            }
        }
        let tone = inp.gk.iter().map(|g| g.1.abs()).fold(0.0, f64::max);
        let decay = 2.0 * (0..n).map(|p| self.lam[p].im.abs()).fold(0.0, f64::max);
        if self.table.as_ref().map_or(true, |t| t.tol != inp.tol) {
            self.table = Some(RuleTable::shared(inp.tol));
        }
        let table = self.table.as_ref().unwrap();
        // the cap: the cheapest of "every pair on the nodes below it, the faster ones by Filon"
        self.cands.clear();
        self.cands.extend_from_slice(&rates);
        self.cands.push(f64::INFINITY);
        self.cands.sort_by(f64::total_cmp);
        self.cands.dedup();
        let (mut best_cost, mut cap, mut m_best) = (f64::INFINITY, f64::INFINITY, 3usize);
        let kept_len = self.kept.len();
        let np_all = self.pairs.len();
        let pw_all: usize = self.maxpow.iter().map(|p| p + 1).sum();
        let nr = self.cands.len() - 1;
        // LIMIT_S part 7 (`LIMS_FDRESS`): a rule the table cannot give (κ past its last entry: it answers its length,
        // 400, which resolves nothing near κ) is no candidate
        let fd_rule = crate::limit_s_fdress::FDRESS.load(std::sync::atomic::Ordering::Relaxed);
        let mut try_cap = |c: f64, spread: f64, nf: usize| {
            let kappa = 0.5 * (2.0 * (spread + tone) + tone + decay) * tau;
            let m = if nf > 0 { table.interp_points(kappa) } else { table.gauss_points(kappa) };
            if fd_rule && m >= table.interp.len().min(table.gauss.len()) {
                return;
            }
            let cost = m as f64 * (40.0 + np_all as f64 * (pw_all as f64 + 10.0) + (kept_len - nf) as f64 * slots as f64) + nf as f64 * (0.5 * (m * m) as f64 + (m * slots) as f64);
            if cost < best_cost {
                best_cost = cost;
                cap = c;
                m_best = m;
            }
        };
        match inp.cap {
            Some(c) => {
                let spread = rates.iter().copied().filter(|&r| r <= c).fold(0.0, f64::max);
                let nf = rates.iter().filter(|&&r| r > c).count();
                try_cap(c, spread, nf)
            }
            None => {
                // self.cands: the distinct rates ascending, then ∞; rates above cands[i]: those of the sorted list after it
                let mut sorted = [0.0f64; 256];
                let nk = rates.len();
                sorted[..nk].copy_from_slice(&rates);
                sorted[..nk].sort_by(f64::total_cmp);
                let mut j = 0;
                for (i, &c) in self.cands.iter().enumerate() {
                    while j < nk && sorted[j] <= c {
                        j += 1;
                    }
                    let spread = if i < nr { c } else if nk > 0 { sorted[nk - 1] } else { 0.0 };
                    try_cap(c, spread, nk - j);
                }
            }
        }
        let spread = rates.iter().copied().filter(|&r| r <= cap).fold(0.0, f64::max);
        self.bandwidth = 2.0 * (spread + tone) + tone;
        self.filon.clear();
        let mut k2 = Vec::with_capacity(self.kept.len());
        for (&(a, b), &r) in self.kept.iter().zip(&rates) {
            if r > cap {
                self.filon.push((a, b));
            } else {
                k2.push((a, b));
            }
        }
        self.kept = k2;
        let m = m_best.max(self.force_points);
        self.points = m;
        let rule = crate::quadrature::rule(m);
        self.times.clear();
        self.weights.clear();
        for (t, wt) in rule.nodes.iter().zip(&rule.weights) {
            self.times.push(0.5 * tau * (t + 1.0));
            self.weights.push(0.5 * tau * wt);
        }
        let mid_at = self.times.partition_point(|&t| t < 0.5 * tau);
        self.times.insert(mid_at, 0.5 * tau);
        self.weights.insert(mid_at, -1.0);
        self.times.push(tau);
        self.weights.push(-2.0);
        let nt = self.times.len();
        tick(on, &mut clock, &mut self.ns[2]);
        // 5. the phases: E_p = e^{−iλ_p s}, Einv_p = e^{iλ_p s}, H_k = e^{−iν_k s}
        let ks = inp.sums.len();
        let rows = n + kc + ks;
        self.ph_re.clear();
        self.ph_im.clear();
        for &s in &self.times {
            for p in 0..n {
                self.ph_re.push(self.lam[p].im * s);
                self.ph_im.push(-self.lam[p].re * s);
            }
            for g in &inp.gk {
                self.ph_re.push(0.0);
                self.ph_im.push(-g.1 * s);
            }
            for g in &inp.sums {
                self.ph_re.push(0.0);
                self.ph_im.push(-g.0 * s);
            }
        }
        self.out_re.clear();
        self.out_re.resize(self.ph_re.len(), 0.0);
        self.out_im.clear();
        self.out_im.resize(self.ph_re.len(), 0.0);
        crate::limit_f::cexp_batch(&self.ph_re, &self.ph_im, &mut self.out_re, &mut self.out_im);
        tick(on, &mut clock, &mut self.ns[3]);
        // 6. walk the nodes
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        for buf in [&mut self.om, &mut self.mprev, &mut self.mnow, &mut self.pk] {
            buf.clear();
            buf.resize(nn, C64::ZERO);
        }
        self.z.clear();
        self.z.resize(n, C64::ZERO);
        self.x.clear();
        self.x.resize(n, C64::ZERO);
        self.tmp.clear();
        self.tmp.resize(n, C64::ZERO);
        self.tmp2.clear();
        self.tmp2.resize(n, C64::ZERO);
        self.small_prev.clear();
        self.small_prev.resize(self.small.len(), C64::ONE);
        let nfp = self.filon.len();
        self.env.clear();
        self.env.resize(nfp * slots * (nt + 1), C64::ZERO);
        // the walk in the blocks' own order, everything on the stack, real and imaginary parts apart (SoA):
        // states j = boff[b] + r, pairs pi = poff[b] + r·m + c (the order of self.pairs)
        let np = self.pairs.len();
        assert!(n <= 16 && np <= 256 && slots <= 64);
        let nb = inp.blocks.len();
        let (mut perm, mut lpos) = ([0usize; 16], [0usize; 16]);
        let (mut boff, mut bsz, mut poff) = ([0usize; 4], [0usize; 4], [0usize; 4]);
        {
            let (mut so, mut po) = (0, 0);
            for (bi, blk) in inp.blocks.iter().enumerate() {
                boff[bi] = so;
                bsz[bi] = blk.len();
                poff[bi] = po;
                for (j, &q) in blk.iter().enumerate() {
                    perm[so + j] = q;
                    lpos[q] = so + j;
                }
                so += blk.len();
                po += blk.len() * blk.len();
            }
        }
        let (mut vr, mut vi) = ([0.0f64; 256], [0.0f64; 256]);
        let mut keep = [0.0f64; 256];
        let (mut mpr, mut mpi, mut omr, mut omi) = ([0.0f64; 256], [0.0f64; 256], [0.0f64; 256], [0.0f64; 256]);
        for bi in 0..nb {
            let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
            for r in 0..m {
                for c in 0..m {
                    let vv = self.v[perm[so + r] * n + perm[so + c]];
                    vr[po + r * m + c] = vv.re;
                    vi[po + r * m + c] = vv.im;
                }
            }
        }
        let block_of = &self.block_of;
        let pair_of = |a: usize, b: usize| -> usize {
            let (la, lb) = (lpos[a], lpos[b]);
            let bi = block_of[a];
            poff[bi] + (la - boff[bi]) * bsz[bi] + (lb - boff[bi])
        };
        for &(a, b) in &self.kept {
            keep[pair_of(a as usize, b as usize)] = 1.0;
        }
        let mut small_loc = [(0usize, 0usize, 0usize, 0usize, [C64::ZERO; 3], C64::ZERO); 64];
        let nsmall = self.small.len();
        assert!(nsmall <= 64, "small entries {nsmall}");
        for (e, &(a, b, ki, g, omega)) in self.small.iter().enumerate() {
            small_loc[e] = (pair_of(a as usize, b as usize), lpos[a as usize], lpos[b as usize], ki as usize, g, omega);
        }
        if self.has_coupling {
            for ki in 0..kc {
                let gr = &self.gp_re[ki * 3 * np..(ki * 3 + 1) * np];
                let gi = &self.gp_im[ki * 3 * np..(ki * 3 + 1) * np];
                for ((m_r, m_i), (g_r, g_i)) in mpr[..np].iter_mut().zip(mpi[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                    *m_r += g_r;
                    *m_i += g_i;
                }
            }
        }
        let (mut yr, mut yi) = ([0.0f64; 16], [0.0f64; 16]);
        for j in 0..n {
            yr[j] = self.y[perm[j]].re;
            yi[j] = self.y[perm[j]].im;
        }
        let (mut sr, mut sim) = (std::mem::take(&mut self.sr), std::mem::take(&mut self.sim));
        sr.clear();
        sr.resize(slots * 256, 0.0);
        sim.clear();
        sim.resize(slots * 256, 0.0);
        let mut slot_c = [C64::ZERO; 64];
        let mut filon_loc = [(0usize, 0usize, 0.0f64); 256];
        for (fi, &(a, b)) in self.filon.iter().enumerate() {
            filon_loc[fi] = (lpos[a as usize], lpos[b as usize], self.lam[a as usize].im + self.lam[b as usize].im);
        }
        let dress = DRESS9.load(std::sync::atomic::Ordering::Relaxed) && self.has_coupling;
        let mut filon_pi = [0usize; 256];
        // a pair the nodes cannot resolve: its rate over the node spacing beyond π (Nyquist on the walk's grid)
        let mut unres = [false; 256];
        let spacing = tau / nt.max(1) as f64;
        for (fi, &(a, b)) in self.filon.iter().enumerate() {
            filon_pi[fi] = pair_of(a as usize, b as usize);
            // LIMIT_S part 5 (`LIMF_DRESS9` bit 16): every Filon pair dressed -- the Nyquist test on the node spacing does
            // not resolve the envelope's micromotion for the Legendre interpolation (a short piece, LIMIT_S §34.7)
            unres[fi] = DRESS9_EVERY.load(std::sync::atomic::Ordering::Relaxed) || (self.lam[a as usize] - self.lam[b as usize]).re.abs() * spacing > std::f64::consts::PI;
        }
        let dsign = if DRESS9_NEG.load(std::sync::atomic::Ordering::Relaxed) { -1.0 } else { 1.0 };
        let norm0: f64 = inp.x0.iter().map(|c| c.norm_sqr()).sum();
        let mut s_prev = 0.0;
        let mut gauss_i = 0usize;
        let (mut er, mut ei, mut ir, mut ii) = ([0.0f64; 16], [0.0f64; 16], [0.0f64; 16], [0.0f64; 16]);
        let (mut hr, mut hi) = ([0.0f64; 128], [0.0f64; 128]);
        let (mut pr, mut pim) = ([0.0f64; 256], [0.0f64; 256]);
        // the second Magnus term on the vector, Ω₂y ≈ (h²/12)(A_b(A_a y) − A_a(A_b y)), A = dM/ds at the gap's ends
        let m2 = self.magnus2 && self.has_coupling;
        let (mut aar, mut aai, mut abr, mut abi) = ([0.0f64; 256], [0.0f64; 256], [0.0f64; 256], [0.0f64; 256]);
        if m2 {
            for ki in 0..kc {
                let gr = &self.ga_re[ki * 3 * np..(ki * 3 + 1) * np];
                let gi = &self.ga_im[ki * 3 * np..(ki * 3 + 1) * np];
                for ((a_r, a_i), (g_r, g_i)) in aar[..np].iter_mut().zip(aai[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                    *a_r += g_r;
                    *a_i += g_i;
                }
            }
            for e in 0..nsmall {
                let (pi, _, _, _, g, _) = small_loc[e];
                aar[pi] += g[0].re;
                aai[pi] += g[0].im;
            }
        }
        // LIMIT_S part 5: Ω₂ of the regular couplings exactly (`LIMS_M2X=1`); N(0) and the small elements' phases at 0
        let m2x = m2 && M2X.load(std::sync::atomic::Ordering::Relaxed);
        self.x2_on = m2x;
        let (mut n_prev_r, mut n_prev_i) = ([0.0f64; 256], [0.0f64; 256]);
        if m2x {
            self.x2_prepare(inp, np, nb, &boff, &bsz, &poff, &perm);
            let (one, zero) = ([1.0f64; 16], [0.0f64; 16]);
            let (h1, h0) = ([1.0f64; 64], [0.0f64; 64]);
            self.x2_n_at(0.0, (&one, &zero, &one, &zero), (&h1[..kc], &h0[..kc]), nb, &boff, &bsz, &poff, &mut n_prev_r, &mut n_prev_i);
        }
        let (mut sar, mut sai) = ([0.0f64; 256], [0.0f64; 256]);
        let mut mix_loc = [(0usize, 0usize, 0usize, 0usize, 0usize); 64];
        let mut nmix = 0usize;
        if m2x {
            for e in 0..nsmall {
                let (pi, la, lb, _, _, _) = small_loc[e];
                if mix_loc[..nmix].iter().any(|t| t.0 == pi) {
                    continue;
                }
                let bi = (0..nb).find(|&b| la >= boff[b] && la < boff[b] + bsz[b]).unwrap();
                mix_loc[nmix] = (pi, poff[bi], bsz[bi], la - boff[bi], lb - boff[bi]);
                nmix += 1;
            }
        }
        if m2x {
            for e in 0..nsmall {
                let (pi, _, _, _, g, _) = small_loc[e];
                sar[pi] += g[0].re;
                sai[pi] += g[0].im;
            }
        }
        let (mut zr, mut zi, mut xr, mut xi) = ([0.0f64; 16], [0.0f64; 16], [0.0f64; 16], [0.0f64; 16]);
        let (mut rr, mut ri) = ([0.0f64; 256], [0.0f64; 256]);
        let mut emag = [0.0f64; 16];
        // the layout and the node store for the jump search
        self.lay.perm = perm;
        self.lay.boff = boff;
        self.lay.bsz = bsz;
        self.lay.poff = poff;
        self.lay.nb = nb;
        self.lay.np = np;
        self.lay.vr = vr;
        self.lay.vi = vi;
        self.lay.nsmall = nsmall;
        for e in 0..nsmall {
            self.lay.small[e] = small_loc[e];
        }
        self.norm0 = norm0;
        self.node_s.clear();
        self.node_ln.clear();
        self.node_y.clear();
        self.node_m.clear();
        self.node_small.clear();
        self.node_n.clear();
        self.node_x2s.clear();
        let push_node = |me: &mut Kernel, s: f64, ln: f64, yr: &[f64; 16], yi: &[f64; 16], mpr: &[f64; 256], mpi: &[f64; 256]| {
            me.node_s.push(s);
            me.node_ln.push(ln);
            me.node_y.extend_from_slice(yr);
            me.node_y.extend_from_slice(yi);
            me.node_m.extend_from_slice(mpr);
            me.node_m.extend_from_slice(mpi);
            let k = me.lay.nsmall;
            for e in 0..k {
                me.node_small.push(me.small_prev[e]);
            }
        };
        push_node(self, 0.0, 0.0, &yr, &yi, &mpr, &mpi);
        if m2x {
            self.node_n.extend_from_slice(&n_prev_r);
            self.node_n.extend_from_slice(&n_prev_i);
            self.node_x2s.extend_from_slice(&self.x2_prev);
        }
        let walk_ctl = WALK_CTL.load(std::sync::atomic::Ordering::Relaxed);
        self.walk_err = 0.0;
        self.walk_lower = 0.0;
        self.walk_terms = 0;
        self.x2_ops = 0.0;
        self.walk_gaps = 0;
        self.walk_rmax = 0.0;
        self.node_err.clear();
        self.node_err.push(0.0);
        let mut gap_err = 0.0f64;
        // LIMIT_S part 7 (`LIMS_FDRESS=1`): the pairs whose own rate the nodes resolve, the coupling entries whose
        // micromotion they do not (the kernel's interpolation rule at this run's m); the node store emptied
        let fd = crate::limit_s_fdress::FDRESS.load(std::sync::atomic::Ordering::Relaxed);
        if fd {
            let table = self.table.as_ref().unwrap().clone();
            let res = |r: f64| {
                let p = table.interp_points(0.5 * r.abs() * tau);
                p < table.interp.len() && p <= m
            };
            let st = &mut self.fd;
            st.z.clear();
            st.pd.clear();
            st.a_s.clear();
            st.a_all.clear();
            st.nrm.clear();
            st.s.clear();
            st.w.clear();
            st.h.clear();
            st.resolved.clear();
            st.dressed.clear();
            st.dressed.resize(kc * np, false);
            for (pi, &(a, b)) in self.pairs.iter().enumerate() {
                let d = (self.lam[a as usize] - self.lam[b as usize]).re;
                st.resolved.push(res(d));
                for ki in 0..kc {
                    let regular = (0..3).any(|pw| self.gp_re[(ki * 3 + pw) * np + pi] != 0.0 || self.gp_im[(ki * 3 + pw) * np + pi] != 0.0);
                    st.dressed[ki * np + pi] = regular && !res(d - inp.gk[ki].1);
                }
            }
        }
        for ti in 0..nt {
            let s = self.times[ti];
            let dt = s - s_prev;
            let base = ti * rows;
            for j in 0..n {
                er[j] = self.out_re[base + perm[j]];
                ei[j] = self.out_im[base + perm[j]];
                let m2 = 1.0 / (er[j] * er[j] + ei[j] * ei[j]);
                ir[j] = er[j] * m2;
                ii[j] = -ei[j] * m2;
            }
            for ki in 0..kc {
                hr[ki] = self.out_re[base + n + ki];
                hi[ki] = self.out_im[base + n + ki];
            }
            let mut c2 = clock;
            if self.has_coupling {
                // P = Σ_k H_k·(Ĝ_k ⊘ iω) over the pairs, M = Einv_a·P·E_b, Ω₁ = M − M_prev
                pr[..np].fill(0.0);
                pim[..np].fill(0.0);
                for ki in 0..kc {
                    for pw in 0..=self.maxpow[ki] {
                        let tp = s.powi(pw as i32);
                        let (h_r, h_i) = (hr[ki] * tp, hi[ki] * tp);
                        let gr = &self.gp_re[(ki * 3 + pw) * np..(ki * 3 + pw + 1) * np];
                        let gi = &self.gp_im[(ki * 3 + pw) * np..(ki * 3 + pw + 1) * np];
                        for ((p_r, p_i), (g_r, g_i)) in pr[..np].iter_mut().zip(pim[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                            *p_r += h_r * g_r - h_i * g_i;
                            *p_i += h_r * g_i + h_i * g_r;
                        }
                    }
                }
                for bi in 0..nb {
                    let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                    for r in 0..m {
                        let (a_r, a_i) = (ir[so + r], ii[so + r]);
                        for c in 0..m {
                            let pi = po + r * m + c;
                            let (b_r, b_i) = (er[so + c], ei[so + c]);
                            let (ur, ui) = (a_r * b_r - a_i * b_i, a_r * b_i + a_i * b_r);
                            let (m_r, m_i) = (pr[pi] * ur - pim[pi] * ui, pr[pi] * ui + pim[pi] * ur);
                            omr[pi] = m_r - mpr[pi];
                            omi[pi] = m_i - mpi[pi];
                            mpr[pi] = m_r;
                            mpi[pi] = m_i;
                        }
                    }
                }
                tick(on, &mut c2, &mut self.ns[7]);
                let (mut o2mr, mut o2mi) = ([0.0f64; 256], [0.0f64; 256]);
                let mut tw = if on { motion_core::kt::rdtsc() } else { 0 };
                if on {
                    W2C.with(|c| {
                        let mut a = c.get();
                        a[0] += 1.0;
                        a[1] += self.x2_small.len() as f64;
                        a[2] += self.x2_grp.iter().map(|g| g.2 + 1).sum::<usize>() as f64;
                        a[3] += nsmall as f64;
                        c.set(a);
                    });
                }
                if m2x {
                    // LIMIT_S part 5: Ω₂ = ½(N(s) − N(s_prev) − [Ω₁, M(s_prev)]) on the regular couplings
                    let (mut nr_, mut ni_) = ([0.0f64; 256], [0.0f64; 256]);
                    self.x2_n_at(s, (&er, &ei, &ir, &ii), (&hr[..kc], &hi[..kc]), nb, &boff, &bsz, &poff, &mut nr_, &mut ni_);
                    w2t(on, 0, &mut tw);
                    let (mut dr, mut di) = ([0.0f64; 256], [0.0f64; 256]);
                    for pi in 0..np {
                        dr[pi] = nr_[pi] - n_prev_r[pi];
                        di[pi] = ni_[pi] - n_prev_i[pi];
                    }
                    for e in 0..self.x2_small.len() {
                        let (pi, la, lc, ci, z, om) = self.x2_small[e];
                        let add = self.x2_prev[e] * x2_gap(&z, om, s_prev, dt);
                        dr[pi] += add.re;
                        di[pi] += add.im;
                        let (k, k2) = self.x2_combo[ci];
                        self.x2_prev[e] = C64::new(ir[la], ii[la]) * C64::new(er[lc], ei[lc]) * C64::new(hr[k], hi[k]) * C64::new(hr[k2], hi[k2]);
                    }
                    w2t(on, 1, &mut tw);
                    let (mut mp_r, mut mp_i) = (mpr, mpi);
                    for pi in 0..np {
                        mp_r[pi] -= omr[pi];
                        mp_i[pi] -= omi[pi];
                    }
                    x2_omega2((&omr, &omi), (&mp_r, &mp_i), (&dr, &di), nb, &bsz, &poff, &mut o2mr, &mut o2mi);
                    // LIMIT_S part 6: N at the node (combos x 5 powers x pairs, the rotation 2 a pair), the block
                    // commutators (2m^3 a block), the small elements' moments (~40 each), the mixed part (4m a place)
                    self.x2_ops += (self.x2_grp.iter().map(|g| g.2 + 1).sum::<usize>() * np + 2 * np + (0..nb).map(|b| 2 * bsz[b] * bsz[b] * bsz[b]).sum::<usize>() + 40 * self.x2_small.len() + (0..nmix).map(|e| 4 * mix_loc[e].2).sum::<usize>()) as f64;
                    for pi in 0..np {
                        omr[pi] += o2mr[pi];
                        omi[pi] += o2mi[pi];
                    }
                    n_prev_r = nr_;
                    n_prev_i = ni_;
                }
                w2t(on, 2, &mut tw);
                for si in 0..nsmall {
                    let (pi, la, lb, ki, g, omega) = small_loc[si];
                    let now = C64::new(ir[la], ii[la]) * C64::new(er[lb], ei[lb]) * C64::new(hr[ki], hi[ki]);
                    let add = self.small_prev[si] * gap_integral(g, omega, s_prev, dt);
                    omr[pi] += add.re;
                    omi[pi] += add.im;
                    self.small_prev[si] = now;
                }
                w2t(on, 3, &mut tw);
                tick(on, &mut c2, &mut self.ns[8]);
                let (mut w2r, mut w2i) = ([0.0f64; 16], [0.0f64; 16]);
                // LIMIT_S part 5: Ω₂y of the exact part (in the exponent), for the booking only
                let (mut o2yr, mut o2yi) = ([0.0f64; 16], [0.0f64; 16]);
                if m2 {
                    abr[..np].fill(0.0);
                    abi[..np].fill(0.0);
                    for ki in 0..kc {
                        for pw in 0..=self.maxpow[ki] {
                            let tp = s.powi(pw as i32);
                            let (h_r, h_i) = (hr[ki] * tp, hi[ki] * tp);
                            let gr = &self.ga_re[(ki * 3 + pw) * np..(ki * 3 + pw + 1) * np];
                            let gi = &self.ga_im[(ki * 3 + pw) * np..(ki * 3 + pw + 1) * np];
                            for ((a_r, a_i), (g_r, g_i)) in abr[..np].iter_mut().zip(abi[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                                *a_r += h_r * g_r - h_i * g_i;
                                *a_i += h_r * g_i + h_i * g_r;
                            }
                        }
                    }
                    for bi in 0..nb {
                        let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                        for r in 0..m {
                            let (a_r, a_i) = (ir[so + r], ii[so + r]);
                            for c in 0..m {
                                let pi = po + r * m + c;
                                let (b_r, b_i) = (er[so + c], ei[so + c]);
                                let (ur, ui) = (a_r * b_r - a_i * b_i, a_r * b_i + a_i * b_r);
                                let (q_r, q_i) = (abr[pi], abi[pi]);
                                abr[pi] = q_r * ur - q_i * ui;
                                abi[pi] = q_r * ui + q_i * ur;
                            }
                        }
                    }
                    let (mut sbr, mut sbi) = ([0.0f64; 256], [0.0f64; 256]);
                    for e in 0..nsmall {
                        let (pi, la, lb, ki, g, _) = small_loc[e];
                        let now = (g[0] + g[1].scale(s) + g[2].scale(s * s)) * C64::new(ir[la], ii[la]) * C64::new(er[lb], ei[lb]) * C64::new(hr[ki], hi[ki]);
                        abr[pi] += now.re;
                        abi[pi] += now.im;
                        sbr[pi] += now.re;
                        sbi[pi] += now.im;
                    }
                    let f = dt * dt / 12.0;
                    if m2x {
                        // LIMIT_S part 5: the endpoint formula only where a small element takes part:
                        // [A_b, A_a] − [R_b, R_a] = [A_b, S_a] + [S_b, R_a] (A = R + S; R the regular part, its Ω₂ exact)
                        let (mut rar, mut rai) = (aar, aai);
                        for pi in 0..np {
                            rar[pi] -= sar[pi];
                            rai[pi] -= sai[pi];
                        }
                        // the whole Ω₂ in the exponent: the mixed part as a matrix beside the exact one (a vector added
                        // after e^Ω would leave an O(Ω₁Ω₂) error, LIMIT_S §34.4); S sparse (the small elements' places)
                        for &(pi, po, m, r, q) in &mix_loc[..nmix] {
                            let (sa_r, sa_i, sb_r, sb_i) = (sar[pi], sai[pi], sbr[pi], sbi[pi]);
                            for x in 0..m {
                                // A_b S_a (column q) − R_a S_b (column q)
                                let (u, w) = (po + x * m + r, po + x * m + q);
                                let cr = abr[u] * sa_r - abi[u] * sa_i - (rar[u] * sb_r - rai[u] * sb_i);
                                let ci = abr[u] * sa_i + abi[u] * sa_r - (rar[u] * sb_i + rai[u] * sb_r);
                                o2mr[w] += f * cr;
                                o2mi[w] += f * ci;
                                omr[w] += f * cr;
                                omi[w] += f * ci;
                                // − S_a A_b (row r) + S_b R_a (row r)
                                let (u, w) = (po + q * m + x, po + r * m + x);
                                let cr = -(sa_r * abr[u] - sa_i * abi[u]) + sb_r * rar[u] - sb_i * rai[u];
                                let ci = -(sa_r * abi[u] + sa_i * abr[u]) + sb_r * rai[u] + sb_i * rar[u];
                                o2mr[w] += f * cr;
                                o2mi[w] += f * ci;
                                omr[w] += f * cr;
                                omi[w] += f * ci;
                            }
                        }
                        for bi in 0..nb {
                            let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                            let (mut tr, mut tim) = ([0.0f64; 16], [0.0f64; 16]);
                            tr[..m].copy_from_slice(&yr[so..so + m]);
                            tim[..m].copy_from_slice(&yi[so..so + m]);
                            let (o2r_, o2i_) = blk_mv(&o2mr, &o2mi, po, m, &tr, &tim);
                            for r in 0..m {
                                o2yr[so + r] = o2r_[r];
                                o2yi[so + r] = o2i_[r];
                            }
                        }
                        sar = sbr;
                        sai = sbi;
                    } else {
                    for bi in 0..nb {
                        let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                        let mv = |xr_: &[f64; 256], xi_: &[f64; 256], vr_: &[f64; 16], vi_: &[f64; 16]| -> ([f64; 16], [f64; 16]) {
                            let (mut or_, mut oi_) = ([0.0f64; 16], [0.0f64; 16]);
                            for r in 0..m {
                                let (mut accr, mut acci) = (0.0, 0.0);
                                for c in 0..m {
                                    let pi = po + r * m + c;
                                    accr += xr_[pi] * vr_[c] - xi_[pi] * vi_[c];
                                    acci += xr_[pi] * vi_[c] + xi_[pi] * vr_[c];
                                }
                                or_[r] = accr;
                                oi_[r] = acci;
                            }
                            (or_, oi_)
                        };
                        let (mut tr, mut tim) = ([0.0f64; 16], [0.0f64; 16]);
                        tr[..m].copy_from_slice(&yr[so..so + m]);
                        tim[..m].copy_from_slice(&yi[so..so + m]);
                        let (u1r, u1i) = mv(&aar, &aai, &tr, &tim);
                        let (u2r, u2i) = mv(&abr, &abi, &u1r, &u1i);
                        let (v1r, v1i) = mv(&abr, &abi, &tr, &tim);
                        let (v2r, v2i) = mv(&aar, &aai, &v1r, &v1i);
                        for r in 0..m {
                            w2r[so + r] = f * (u2r[r] - v2r[r]);
                            w2i[so + r] = f * (u2i[r] - v2i[r]);
                        }
                    }
                    }
                    aar = abr;
                    aai = abi;
                }
                // y ← (1 + Ω + Ω²/2 + Ω³/6) y, block-dense
                if walk_ctl {
                    // LIMIT_S part 3: e^Ω until its rest is within the gap's share of tol; the Magnus rest ‖Ω₂y‖·‖Ω₁‖
                    let mut wd = [0.0f64; 16];
                    for j in 0..n {
                        wd[j] = (er[j] * er[j] + ei[j] * ei[j]).sqrt();
                    }
                    let ynorm = (0..n).map(|j| (yr[j] * yr[j] + yi[j] * yi[j]) * wd[j] * wd[j]).sum::<f64>().sqrt().max(1e-300);
                    let target = inp.tol * ynorm * dt / tau;
                    let (mut rest, mut mag, mut w2n) = (0.0f64, 0.0f64, 0.0f64);
                    for bi in 0..nb {
                        let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                        let (k, re, rb) = expm_block(&omr, &omi, po, m, &mut yr, &mut yi, so, &wd, target);
                        self.walk_terms += k;
                        self.walk_rmax = self.walk_rmax.max(rb);
                        rest += re;
                        if m2 {
                            let w = (so..so + m).map(|j| ((w2r[j] + o2yr[j]).powi(2) + (w2i[j] + o2yi[j]).powi(2)) * wd[j] * wd[j]).sum::<f64>().sqrt();
                            w2n += w * w;
                            mag += w * rb;
                        }
                    }
                    self.walk_gaps += 1;
                    self.walk_err += (rest + w2n.sqrt()) / ynorm;
                    self.walk_lower += (rest + mag) / ynorm;
                    gap_err = (w2n.sqrt() + rest) / ynorm;
                } else {
                for bi in 0..nb {
                    let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                    let (mut tr, mut tim) = ([0.0f64; 16], [0.0f64; 16]);
                    tr[..m].copy_from_slice(&yr[so..so + m]);
                    tim[..m].copy_from_slice(&yi[so..so + m]);
                    for order in 1..=self.taylor {
                        let f = 1.0 / order as f64;
                        let (mut ur, mut ui) = ([0.0f64; 16], [0.0f64; 16]);
                        for r in 0..m {
                            let (mut accr, mut acci) = (0.0, 0.0);
                            for c in 0..m {
                                let pi = po + r * m + c;
                                accr += omr[pi] * tr[c] - omi[pi] * tim[c];
                                acci += omr[pi] * tim[c] + omi[pi] * tr[c];
                            }
                            ur[r] = accr * f;
                            ui[r] = acci * f;
                        }
                        for r in 0..m {
                            tr[r] = ur[r];
                            tim[r] = ui[r];
                            yr[so + r] += ur[r];
                            yi[so + r] += ui[r];
                        }
                    }
                }
                }
                if m2 {
                    for j in 0..n {
                        yr[j] += w2r[j];
                        yi[j] += w2i[j];
                    }
                }
                tick(on, &mut c2, &mut self.ns[9]);
            }
            s_prev = s;
            // z = E∘y, x = V z, ‖x‖²
            let mut nrm = 0.0;
            for j in 0..n {
                zr[j] = er[j] * yr[j] - ei[j] * yi[j];
                zi[j] = er[j] * yi[j] + ei[j] * yr[j];
            }
            for bi in 0..nb {
                let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                for r in 0..m {
                    let (mut accr, mut acci) = (0.0, 0.0);
                    for c in 0..m {
                        let pi = po + r * m + c;
                        accr += vr[pi] * zr[so + c] - vi[pi] * zi[so + c];
                        acci += vr[pi] * zi[so + c] + vi[pi] * zr[so + c];
                    }
                    xr[so + r] = accr;
                    xi[so + r] = acci;
                    nrm += accr * accr + acci * acci;
                }
            }
            push_node(self, s, (nrm / norm0).ln(), &yr, &yi, &mpr, &mpi);
            if m2x {
                self.node_n.extend_from_slice(&n_prev_r);
                self.node_n.extend_from_slice(&n_prev_i);
                self.node_x2s.extend_from_slice(&self.x2_prev);
            }
            if walk_ctl {
                self.node_err.push(gap_err);
                gap_err = 0.0;
            }
            let wt = self.weights[ti];
            if nfp > 0 {
                for j in 0..n {
                    emag[j] = (er[j] * er[j] + ei[j] * ei[j]).sqrt();
                }
            }
            if wt > 0.0 && fd {
                // LIMIT_S part 7: the node's z, ‖x‖², h_q, and per pair the dressed P, Â without the dressed entries, Â
                for j in 0..n {
                    self.fd.z.push(C64::new(zr[j], zi[j]));
                }
                self.fd.nrm.push(nrm);
                self.fd.s.push(s);
                self.fd.w.push(wt);
                for si in 0..slots {
                    let (_, pk, node_j) = inp.sums[si];
                    self.fd.h.push((C64::new(self.out_re[base + n + kc + si], self.out_im[base + n + kc + si]) * pk).scale(lagw(s, node_j)));
                }
                let at = self.fd.pd.len();
                self.fd.pd.resize(at + np, C64::ZERO);
                self.fd.a_s.resize(at + np, C64::ZERO);
                self.fd.a_all.resize(at + np, C64::ZERO);
                if self.has_coupling {
                    for ki in 0..kc {
                        let hk = C64::new(hr[ki], hi[ki]);
                        for pw in 0..=self.maxpow[ki] {
                            let tp = hk.scale(s.powi(pw as i32));
                            let o = (ki * 3 + pw) * np;
                            for pi in 0..np {
                                let ga = C64::new(self.ga_re[o + pi], self.ga_im[o + pi]);
                                if ga == C64::ZERO {
                                    continue;
                                }
                                let a = tp * ga;
                                self.fd.a_all[at + pi] += a;
                                if self.fd.dressed[ki * np + pi] {
                                    self.fd.pd[at + pi] += tp * C64::new(self.gp_re[o + pi], self.gp_im[o + pi]);
                                } else {
                                    self.fd.a_s[at + pi] += a;
                                }
                            }
                        }
                    }
                    for e in 0..nsmall {
                        let (pi, _, _, ki, g, _) = small_loc[e];
                        let a = (g[0] + g[1].scale(s) + g[2].scale(s * s)) * C64::new(hr[ki], hi[ki]);
                        self.fd.a_all[at + pi] += a;
                        self.fd.a_s[at + pi] += a;
                    }
                }
                gauss_i += 1;
            } else if wt > 0.0 {
                // ρ̂ = w·z z†/‖x‖² on the kept pairs, then every slot's sum gets H_k P_k ρ̂
                let f = wt / nrm;
                for bi in 0..nb {
                    let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                    for r in 0..m {
                        let (a_r, a_i) = (zr[so + r] * f, zi[so + r] * f);
                        for c in 0..m {
                            let pi = po + r * m + c;
                            let (b_r, b_i) = (zr[so + c], zi[so + c]);
                            rr[pi] = (a_r * b_r + a_i * b_i) * keep[pi];
                            ri[pi] = (a_i * b_r - a_r * b_i) * keep[pi];
                        }
                    }
                }
                for si in 0..slots {
                    let (_, pk, node_j) = inp.sums[si];
                    let hk = (C64::new(self.out_re[base + n + kc + si], self.out_im[base + n + kc + si]) * pk).scale(lagw(s, node_j));
                    slot_c[si] = hk;
                    let (cr, ci) = (hk.re, hk.im);
                    let (acc_r, acc_i) = (&mut sr[si * 256..si * 256 + np], &mut sim[si * 256..si * 256 + np]);
                    for ((s_r, s_i), (r_r, r_i)) in acc_r.iter_mut().zip(acc_i.iter_mut()).zip(rr[..np].iter().zip(&ri[..np])) {
                        *s_r += cr * r_r - ci * r_i;
                        *s_i += cr * r_i + ci * r_r;
                    }
                }
                // DRESS9: w = P^f z on the Filon pairs; ỹ = y − Einv∘w for the envelopes; the slow part on the nodes
                let (mut wdr, mut wdi) = ([0.0f64; 16], [0.0f64; 16]);
                let (mut ytr, mut yti) = (yr, yi);
                if dress {
                    for fi in (0..nfp).filter(|&fi| unres[fi]) {
                        let (la, lb, _) = filon_loc[fi];
                        let pf = filon_pi[fi];
                        let (p_r, p_i) = (dsign * pr[pf], dsign * pim[pf]);
                        wdr[la] += p_r * zr[lb] - p_i * zi[lb];
                        wdi[la] += p_r * zi[lb] + p_i * zr[lb];
                    }
                    for j in 0..n {
                        ytr[j] = yr[j] - (ir[j] * wdr[j] - ii[j] * wdi[j]);
                        yti[j] = yi[j] - (ir[j] * wdi[j] + ii[j] * wdr[j]);
                    }
                    let f = wt / nrm;
                    for fi in (0..nfp).filter(|&fi| unres[fi]) {
                        let (la, lb, _) = filon_loc[fi];
                        let pf = filon_pi[fi];
                        // C = w_a z_b* + z_a w_b* (EXACT: with z̃ = z − w in place of z)
                        let ex = DRESS9_EXACT.load(std::sync::atomic::Ordering::Relaxed);
                        let (zbr, zbi, zar, zai) = if ex { (zr[lb] - wdr[lb], zi[lb] - wdi[lb], zr[la] - wdr[la], zi[la] - wdi[la]) } else { (zr[lb], zi[lb], zr[la], zi[la]) };
                        let c = C64::new(wdr[la], wdi[la]) * C64::new(zbr, -zbi) + C64::new(zar, zai) * C64::new(wdr[lb], -wdi[lb]);
                        let c = c.scale(f);
                        for si in 0..slots {
                            let h = slot_c[si];
                            sr[si * 256 + pf] += h.re * c.re - h.im * c.im;
                            sim[si * 256 + pf] += h.re * c.im + h.im * c.re;
                        }
                    }
                }
                // the Filon pairs' envelope at this node: e^{(Im λ_a + Im λ_b)s} y_a y_b* H_k P_k / ‖x‖²
                for fi in 0..nfp {
                    let (la, lb, dsum) = filon_loc[fi];
                    let _ = dsum;
                    let (ya, yb) = if dress && (unres[fi] || DRESS9_ALL.load(std::sync::atomic::Ordering::Relaxed)) { (C64::new(ytr[la], yti[la]), C64::new(ytr[lb], yti[lb])) } else { (C64::new(yr[la], yi[la]), C64::new(yr[lb], yi[lb])) };
                    let mut yy = ya * yb.conj();
                    if dress && unres[fi] && DRESS9_EXACT.load(std::sync::atomic::Ordering::Relaxed) {
                        // + (Einv w)_a (Einv w)_b*
                        let wa = C64::new(ir[la], ii[la]) * C64::new(wdr[la], wdi[la]);
                        let wb = C64::new(ir[lb], ii[lb]) * C64::new(wdr[lb], wdi[lb]);
                        yy += wa * wb.conj();
                    }
                    let e = yy * (emag[la] * emag[lb] / nrm);
                    for si in 0..slots {
                        self.env[(fi * slots + si) * (nt + 1) + gauss_i] = e * slot_c[si];
                    }
                }
                gauss_i += 1;
            } else {
                let out = if wt == -1.0 { &mut self.x_mid } else { &mut self.x_end };
                out.clear();
                out.resize(n, C64::ZERO);
                for j in 0..n {
                    out[perm[j]] = C64::new(xr[j], xi[j]);
                }
                if wt != -1.0 {
                    self.law = (nrm / norm0).ln();
                }
            }
            clock = c2;
            tick(on, &mut clock, &mut self.ns[10]);
        }
        for j in 0..n {
            self.y[perm[j]] = C64::new(yr[j], yi[j]);
        }
        for si in 0..slots {
            let sm = &mut self.sums[si * nn..(si + 1) * nn];
            for (pi, &(a, b)) in self.pairs.iter().enumerate() {
                sm[a as usize * n + b as usize] = C64::new(sr[si * 256 + pi], sim[si * 256 + pi]);
            }
        }
        tick(on, &mut clock, &mut self.ns[4]);
        // 7. the Filon pairs: Ŝ_ab = (τ/2)e^{−iΔτ/2}Σ_i pw_i(−Δτ/2)·g_i, Δ = Re(λ_a − λ_b)
        let fest = FEST.load(std::sync::atomic::Ordering::Relaxed);
        let mut fest_abs = 0.0f64;
        let fgmax = gmax;
        if fd {
            // LIMIT_S part 7: every pair's sum by the dressed quadrature (`limit_s_fdress`), its rests booked
            let mut use_pair = vec![false; np];
            for pi in 0..np {
                use_pair[pi] = keep[pi] > 0.0;
            }
            for fi in 0..nfp {
                use_pair[filon_pi[fi]] = true;
            }
            match crate::limit_s_fd8::FD8.load(std::sync::atomic::Ordering::Relaxed) {
                0 => {
                    let b = self.fdress(inp, &fgmax, &use_pair, &rule);
                    self.booked += b;
                }
                1 => self.fdress8(inp, &fgmax, &use_pair, &rule),
                _ => {
                    // LIMIT_S part 8 (diagnostic): both; part 7's kept, the differences recorded
                    let b = self.fdress(inp, &fgmax, &use_pair, &rule);
                    self.booked += b;
                    self.fd8_old = b;
                    let old = self.sums.clone();
                    let ops7 = self.fd.ops;
                    let parts7 = (self.fd.b_pair, self.fd.b_dd, self.fd.b_norm);
                    self.fdress8(inp, &fgmax, &use_pair, &rule);
                    let big = old.iter().map(|c| c.abs()).fold(1e-300, f64::max);
                    let d = old.iter().zip(&self.sums).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max) / big;
                    crate::limit_s_fd8::FD8_CMP.with(|c| {
                        let mut x = c.get();
                        x[0] += 1.0;
                        x[1] = x[1].max(d);
                        c.set(x);
                    });
                    self.sums = old;
                    self.fd.ops = ops7;
                    self.fd.b_pair = parts7.0;
                    self.fd.b_dd = parts7.1;
                    self.fd.b_norm = parts7.2;
                }
            }
        }
        if nfp > 0 && !fd {
            if self.leg_m != m {
                // P_l(t_i)·(2l + 1)·w_i, [i][l]
                self.leg.clear();
                for i in 0..m {
                    let t = rule.nodes[i];
                    let (mut p0, mut p1) = (1.0f64, t);
                    for l in 0..m {
                        let pl = if l == 0 { p0 } else { p1 };
                        self.leg.push(pl * (2 * l + 1) as f64 * rule.weights[i]);
                        if l >= 1 {
                            let p2 = ((2 * l + 1) as f64 * t * p1 - l as f64 * p0) / (l + 1) as f64;
                            p0 = p1;
                            p1 = p2;
                        }
                    }
                }
                self.leg_m = m;
            }
            let mut pwall = std::mem::take(&mut self.pwall);
            pwall.clear();
            pwall.resize(nfp * m, C64::ZERO);
            let mut done = [usize::MAX; 256];
            let (mut bre, mut bim) = ([0.0f64; 128], [0.0f64; 128]);
            for (fi, &(a, b)) in self.filon.iter().enumerate() {
                let (a, b) = (a as usize, b as usize);
                let delta = (self.lam[a] - self.lam[b]).re;
                if let Some(rj) = self.filon[..fi].iter().position(|&(c, d)| c as usize == b && d as usize == a) {
                    for i in 0..m {
                        pwall[fi * m + i] = pwall[rj * m + i].conj();
                    }
                    done[fi] = rj;
                } else {
                    let kappa = -delta * tau * 0.5;
                    spherical_bessels(kappa, m, &mut self.bes);
                    // i^l j_l(κ) split: even l to the real part, odd to the imaginary, with the signs of i^l
                    for l in 0..m {
                        let sg = if l % 4 < 2 { 1.0 } else { -1.0 };
                        if l % 2 == 0 {
                            bre[l] = sg * self.bes[l];
                            bim[l] = 0.0;
                        } else {
                            bre[l] = 0.0;
                            bim[l] = sg * self.bes[l];
                        }
                    }
                    for i in 0..m {
                        let row = &self.leg[i * m..(i + 1) * m];
                        let (mut sr, mut si_) = (0.0f64, 0.0f64);
                        for l in 0..m {
                            sr += row[l] * bre[l];
                            si_ += row[l] * bim[l];
                        }
                        pwall[fi * m + i] = C64::new(sr, si_);
                    }
                }
                let pw = &pwall[fi * m..fi * m + m];
                let shift = C64::cis(-delta * tau * 0.5).scale(0.5 * tau);
                // LIMIT_S part 6 (`LIMS_FEST`): the moment's interpolation error from the envelope's own Legendre tail,
                // |Σ_{l≥m} c_l 2(−i)^l j_l(κ)|·τ/2 ≤ (|c_{m−1}| + |c_{m−2}|)·2·max_{l≥m−2}|j_l(κ)|·τ/2 (the degree m−1 and
                // m−3 interpolants on the same nodes: an embedded pair), times the kick's contraction bound of the pair
                let jt = if fest && m >= 3 {
                    let kap = (delta * tau * 0.5).abs();
                    let top = (kap.ceil() as usize + 4).max(m);
                    spherical_bessels_pub(kap, top, &mut self.bes2);
                    self.bes2[(m - 2)..].iter().fold(0.0f64, |x, v| x.max(v.abs()))
                } else {
                    0.0
                };
                for si in 0..slots {
                    let env = &self.env[(fi * slots + si) * (nt + 1)..];
                    let mut acc = C64::ZERO;
                    for i in 0..m {
                        acc = acc.mul_add(pw[i], env[i]);
                    }
                    self.sums[si * nn + a * n + b] += shift * acc;
                    if fest && m >= 3 {
                        let (mut c1, mut c2) = (C64::ZERO, C64::ZERO);
                        for i in 0..m {
                            c1 = c1.mul_add(C64::real(0.5 * self.leg[i * m + m - 1]), env[i]);
                            c2 = c2.mul_add(C64::real(0.5 * self.leg[i * m + m - 2]), env[i]);
                        }
                        let wk = fgmax[self.block_of[a]] * self.colnorm[a] * self.colnorm[b];
                        fest_abs += (c1.abs() + c2.abs()) * 2.0 * jt * 0.5 * tau * wk;
                    }
                }
            }
            self.pwall = pwall;
        }
        tick(on, &mut clock, &mut self.ns[5]);
        // 8. the kick: S_lab = V Ŝ V† per slot (S_lab[q][p] = Σ x_q x_p*), −Σ Re Σ_pq ∂G[p][q]·S_lab[q][p]
        self.slab.clear();
        self.slab.resize(nn, C64::ZERO);
        self.kick = [0.0; 3];
        let mut t2 = std::mem::take(&mut self.om);
        for si in 0..slots {
            let sm = &self.sums[si * nn..(si + 1) * nn];
            // T = V Ŝ (blocks), S_lab = T V†
            for &(q, b) in &self.pairs {
                let (q, b) = (q as usize, b as usize);
                let mut acc = C64::ZERO;
                for &a in &inp.blocks[self.block_of[q]] {
                    acc = acc.mul_add(self.v[q * n + a], sm[a * n + b]);
                }
                t2[q * n + b] = acc;
            }
            for &(q, p) in &self.pairs {
                let (q, p) = (q as usize, p as usize);
                let mut acc = C64::ZERO;
                for &b in &inp.blocks[self.block_of[p]] {
                    acc = acc.mul_add(t2[q * n + b], self.v[p * n + b].conj());
                }
                self.slab[q * n + p] = acc;
            }
            for i in 0..3 {
                let gm = inp.grads[si][i];
                let mut f = 0.0;
                for &(p, q) in &self.pairs {
                    let (p, q) = (p as usize, q as usize);
                    f += (gm[p * n + q] * self.slab[q * n + p]).re;
                }
                self.kick[i] -= f;
            }
        }
        self.om = t2;
        if fd {
            match crate::limit_s_fd8::FD8.load(std::sync::atomic::Ordering::Relaxed) {
                0 => {}
                1 => self.fd8_relative(),
                _ => {
                    let kn = self.kick.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
                    let a = self.fd8.abs;
                    let b8 = (a[0] + a[1] + a[2]) / kn;
                    let d = (b8 - self.fd8_old).abs() / self.fd8_old.abs().max(1e-300);
                    let p7 = (self.fd.b_pair, self.fd.b_dd, self.fd.b_norm);
                    if d > 1e-9 {
                        static SAID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                            eprintln!("LIMS8 FD8 booked differs {d:.3e}: part 7 pair {:.6e} dd {:.6e} norm {:.6e}; FD8 pair {:.6e} dd {:.6e} norm {:.6e}; kd {:?} factor {:.6e} kn {:.6e} points {} tau {:.4e}", p7.0, p7.1, p7.2, a[0] / kn, a[1] / kn, a[2] / kn, self.fd8.kd, self.fd8.pair_factor, kn, self.points, inp.tau);
                        }
                    }
                    crate::limit_s_fd8::FD8_CMP.with(|c| {
                        let mut x = c.get();
                        x[2] = x[2].max(d);
                        c.set(x);
                    });
                }
            }
        }
        tick(on, &mut clock, &mut self.ns[6]);
        self.rates = rates;
        self.filon_est = 0.0;
        self.fest_discard = 0;
        if fest && nfp > 0 {
            let kn = self.kick.iter().map(|v| v * v).sum::<f64>().sqrt();
            self.filon_est = fest_abs / kn.max(1e-300);
            // the envelopes' micromotion: a Filon pair's members fed by the regular couplings at their own rates
            let mut wmax = [0.0f64; 16];
            for ki in 0..kc {
                for &(a, b) in &self.pairs {
                    let (a, b) = (a as usize, b as usize);
                    if (0..3).any(|pw| self.gp[(ki * 3 + pw) * nn + a * n + b] != C64::ZERO) {
                        let r = ((self.lam[a] - self.lam[b]).re - inp.gk[ki].1).abs();
                        wmax[a] = wmax[a].max(r);
                        wmax[b] = wmax[b].max(r);
                    }
                }
            }
            let kmicro = self.filon.iter().map(|&(a, b)| 0.5 * wmax[a as usize].max(wmax[b as usize]) * tau).fold(0.0, f64::max);
            self.filon_kmicro = kmicro;
            let m_need = self.table.as_ref().unwrap().interp_points(kmicro).min(100);
            // one rule with the closed branch: points up while the estimate does not fit tol (once: to the points that
            // resolve the micromotion), else the estimate booked
            if !self.retrying && !FEST_BOOK_ONLY.load(std::sync::atomic::Ordering::Relaxed) && self.filon_est > inp.tol && m_need > m {
                self.retrying = true;
                let fp = self.force_points;
                self.force_points = m_need;
                self.run(inp);
                self.force_points = fp;
                self.retrying = false;
                self.filon_retry += 1;
                self.fest_discard = m;
                return;
            }
            self.booked += self.filon_est;
        }
    }
}

/// LIMIT_S part 6 (`LIMS_FEST=1`, default off): the Filon pairs' interpolation error estimated and booked, the run redone
/// at the points resolving the envelopes' micromotion when it does not fit tol (`Kernel::filon_est`).
pub(crate) static FEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


/// The eigen-decomposition of one small block (m ≤ 8), row by row in `a` (its centre already removed), with
/// everything on the stack: Householder to Hessenberg, the shifted QR sweeps to the Schur form T = Q†AQ (the same
/// steps as `motion_core::eig_in`), T's right eigenvectors X (unit upper triangular, back substitution) and, in
/// place of V's LU inverse, X⁻¹ by a second back substitution (no pivots, no divisions: X has a unit diagonal):
/// V = Q·X·N (columns of unit 2-norm), W = V⁻¹ = N⁻¹·X⁻¹·Q†. Values, V and W row by row, stride m.
trait Abs1 {
    fn a1(self) -> f64;
}
impl Abs1 for C64 {
    #[inline]
    fn a1(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
}

pub(crate) fn eig_small(a: &[C64], m: usize, vals: &mut [C64], right: &mut [C64], left: &mut [C64]) -> Result<(), ()> {
    const ULP: f64 = f64::EPSILON;
    let n = m;
    let mut h = [C64::ZERO; 256];
    let mut q = [C64::ZERO; 256]; // column by column
    h[..n * n].copy_from_slice(&a[..n * n]);
    for k in 0..n {
        q[k * n + k] = C64::ONE;
    }
    // Hessenberg
    let mut v = [C64::ZERO; 16];
    let mut s = [C64::ZERO; 16];
    for k in 0..n.saturating_sub(2) {
        let lo = k + 1;
        for i in lo..n {
            v[i] = h[i * n + k];
        }
        let tail: f64 = v[lo + 1..n].iter().map(|z| z.norm_sqr()).sum();
        if tail == 0.0 {
            continue;
        }
        let x0 = v[lo];
        let norm = (x0.norm_sqr() + tail).sqrt();
        let size = x0.abs();
        let phase = if size == 0.0 { C64::ONE } else { x0.scale(1.0 / size) };
        v[lo] = x0 + phase.scale(norm);
        let beta = 2.0 / (v[lo].norm_sqr() + tail);
        let top = -phase.scale(norm);
        for j in lo..n {
            s[j] = C64::ZERO;
        }
        for i in lo..n {
            let f = v[i].conj();
            for j in lo..n {
                s[j] = s[j].mul_add(f, h[i * n + j]);
            }
        }
        for j in lo..n {
            s[j] = s[j].scale(beta);
        }
        for i in lo..n {
            for j in lo..n {
                h[i * n + j] -= v[i] * s[j];
            }
        }
        h[lo * n + k] = top;
        for i in lo + 1..n {
            h[i * n + k] = C64::ZERO;
        }
        for r in 0..n {
            let mut t = C64::ZERO;
            for j in lo..n {
                t = t.mul_add(h[r * n + j], v[j]);
            }
            let t = t.scale(beta);
            for j in lo..n {
                h[r * n + j] -= t * v[j].conj();
            }
        }
        for r in 0..n {
            let mut t = C64::ZERO;
            for j in lo..n {
                t = t.mul_add(q[j * n + r], v[j]);
            }
            s[r] = t.scale(beta);
        }
        for j in lo..n {
            let c = v[j].conj();
            for r in 0..n {
                q[j * n + r] -= s[r] * c;
            }
        }
    }
    // Schur
    let hyp = |a: f64, b: f64| -> f64 { if a.max(b) > 8.0e-145 && a.max(b) < 1.2e144 { (a * a + b * b).sqrt() } else { a.hypot(b) } };
    let modulus = |z: C64| hyp(z.re.abs(), z.im.abs());
    let root = |z: C64| -> C64 {
        if z.re == 0.0 && z.im == 0.0 {
            return C64::ZERO;
        }
        let t = (0.5 * (z.re.abs() + modulus(z))).sqrt();
        if z.re >= 0.0 {
            C64::new(t, z.im / (2.0 * t))
        } else {
            C64::new(z.im.abs() / (2.0 * t), t.copysign(z.im))
        }
    };
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    if n > 1 {
        let most = 30 * n;
        let (mut total, mut i) = (0usize, n - 1);
        let mut its = 0usize;
        while i > 0 {
            let mut l = 0;
            for k in (1..=i).rev() {
                let at = |r: usize, c: usize| h[r * n + c];
                let sub = at(k, k - 1).a1();
                let neg = if sub <= small {
                    true
                } else {
                    let mut test = at(k - 1, k - 1).a1() + at(k, k).a1();
                    if test == 0.0 {
                        if k >= 2 {
                            test += at(k - 1, k - 2).a1();
                        }
                        if k < i {
                            test += at(k + 1, k).a1();
                        }
                    }
                    if sub > ULP * test {
                        false
                    } else {
                        let up = at(k - 1, k).a1();
                        let (ab, ba) = (sub.max(up), sub.min(up));
                        let diff = (at(k - 1, k - 1) - at(k, k)).a1();
                        let corner = at(k, k).a1();
                        let (aa, bb) = (corner.max(diff), corner.min(diff));
                        let s = aa + ab;
                        ba * (ab / s) <= small.max(ULP * (bb * (aa / s)))
                    }
                };
                if neg {
                    h[k * n + k - 1] = C64::ZERO;
                    l = k;
                    break;
                }
            }
            if l == i {
                i -= 1;
                its = 0;
                continue;
            }
            total += 1;
            its += 1;
            if total > most {
                return Err(());
            }
            let at = |h: &[C64; 256], r: usize, c: usize| h[r * n + c];
            let mu = if its % 20 == 0 {
                at(&h, i, i) + C64::real(0.75 * at(&h, i, i - 1).a1())
            } else if its % 10 == 0 {
                at(&h, l, l) + C64::real(0.75 * at(&h, l + 1, l).a1())
            } else {
                let t = at(&h, i, i);
                let u = root(at(&h, i - 1, i)) * root(at(&h, i, i - 1));
                let su = u.a1();
                if su == 0.0 {
                    t
                } else {
                    let x = (at(&h, i - 1, i - 1) - t).scale(0.5);
                    let sx = x.a1();
                    let sc = su.max(sx);
                    let (xs, us) = (x.scale(1.0 / sc), u.scale(1.0 / sc));
                    let mut y = root(xs * xs + us * us).scale(sc);
                    if sx > 0.0 {
                        let unit = x.scale(1.0 / sx);
                        if unit.re * y.re + unit.im * y.im < 0.0 {
                            y = -y;
                        }
                    }
                    t - u * (u / (x + y))
                }
            };
            for k in l..i {
                let (x, y) = if k == l { (at(&h, k, k) - mu, at(&h, k + 1, k)) } else { (at(&h, k, k - 1), at(&h, k + 1, k - 1)) };
                let (c, sn) = if y.re == 0.0 && y.im == 0.0 {
                    (1.0, C64::ZERO)
                } else {
                    let (ax, ay) = (modulus(x), modulus(y));
                    if ax == 0.0 {
                        (0.0, y.conj().scale(1.0 / ay))
                    } else {
                        let nm = hyp(ax, ay);
                        (ax / nm, x.scale(1.0 / ax) * y.conj().scale(1.0 / nm))
                    }
                };
                let from = if k == l { l } else { k - 1 };
                for j in from..n {
                    let (u0, w0) = (h[k * n + j], h[(k + 1) * n + j]);
                    h[k * n + j] = u0.scale(c) + sn * w0;
                    h[(k + 1) * n + j] = w0.scale(c) - sn.conj() * u0;
                }
                if k > l {
                    h[(k + 1) * n + k - 1] = C64::ZERO;
                }
                let rows = (k + 2).min(i) + 1;
                for r in 0..rows {
                    let (u0, w0) = (h[r * n + k], h[r * n + k + 1]);
                    h[r * n + k] = u0.scale(c) + w0 * sn.conj();
                    h[r * n + k + 1] = w0.scale(c) - u0 * sn;
                }
                for r in 0..n {
                    let (u0, w0) = (q[k * n + r], q[(k + 1) * n + r]);
                    q[k * n + r] = u0.scale(c) + w0 * sn.conj();
                    q[(k + 1) * n + r] = w0.scale(c) - u0 * sn;
                }
            }
        }
    }
    for k in 0..n {
        vals[k] = h[k * n + k];
    }
    // X (unit upper triangular, column k: T x = λ_k x), its inverse Y, V = Q X N, W = N⁻¹ Y Q†
    let mut xm = [C64::ZERO; 256];
    for k in 0..n {
        xm[k * n + k] = C64::ONE;
        let lambda = vals[k];
        let floor = (ULP * lambda.a1()).max(small);
        for j in (0..k).rev() {
            let mut sum = C64::ZERO;
            for l in j + 1..=k {
                sum = sum.mul_add(h[j * n + l], xm[l * n + k]);
            }
            let mut d = h[j * n + j] - lambda;
            if d.a1() < floor {
                d = C64::real(floor);
            }
            xm[j * n + k] = -(sum / d);
        }
    }
    let mut ym = [C64::ZERO; 256];
    for k in 0..n {
        ym[k * n + k] = C64::ONE;
        for j in (0..k).rev() {
            let mut sum = C64::ZERO;
            for l in j + 1..=k {
                sum = sum.mul_add(xm[j * n + l], ym[l * n + k]);
            }
            ym[j * n + k] = -sum;
        }
    }
    for k in 0..n {
        let mut nrm = 0.0;
        for r in 0..n {
            let mut t = C64::ZERO;
            for l in 0..=k {
                t = t.mul_add(q[l * n + r], xm[l * n + k]);
            }
            right[r * n + k] = t;
            nrm += t.norm_sqr();
        }
        let nrm = nrm.sqrt();
        if !(nrm > 0.0 && nrm.is_finite()) {
            return Err(());
        }
        let inv = 1.0 / nrm;
        for r in 0..n {
            right[r * n + k] = right[r * n + k].scale(inv);
        }
        // row k of W: nrm·Σ_{l ≥ k} Y[k][l]·conj(Q[r][l])
        for r in 0..n {
            let mut t = C64::ZERO;
            for l in k..n {
                t = t.mul_add(ym[k * n + l], q[l * n + r].conj());
            }
            left[k * n + r] = t.scale(nrm);
        }
    }
    Ok(())
}

/// The walk's layout kept for the partial-gap evaluations of the jump search (`Kernel::ln_norm_at`).
#[derive(Clone, Copy)]
pub(crate) struct Lay {
    pub perm: [usize; 16],
    pub boff: [usize; 4],
    pub bsz: [usize; 4],
    pub poff: [usize; 4],
    pub nb: usize,
    pub np: usize,
    pub vr: [f64; 256],
    pub vi: [f64; 256],
    pub small: [(usize, usize, usize, usize, [C64; 3], C64); 64],
    pub nsmall: usize,
}

impl Default for Lay {
    fn default() -> Lay {
        Lay { perm: [0; 16], boff: [0; 4], bsz: [0; 4], poff: [0; 4], nb: 0, np: 0, vr: [0.0; 256], vi: [0.0; 256], small: [(0, 0, 0, 0, [C64::ZERO; 3], C64::ZERO); 64], nsmall: 0 }
    }
}

impl Kernel {
    /// ln N(s) = ln(‖x(s)‖²/‖x(0)‖²) for s after the walk's node `i` (kept in the node store): the same Magnus step
    /// from node i to s -- the phases at s (n + kc exponentials), M(s) − M(s_i) exactly, the small entries' series,
    /// three Taylor terms, x = V·E∘y -- the cost of one node.
    pub fn ln_norm_at(&self, inp: &StepIn, i: usize, s: f64, mut out: Option<&mut Vec<C64>>) -> f64 {
        let n = inp.n;
        let kc = inp.gk.len();
        let l = &self.lay;
        let np = l.np;
        let (mut pre, mut pim_) = ([0.0f64; 160], [0.0f64; 160]);
        for p in 0..n {
            pre[p] = self.lam[l.perm[p]].im * s;
            pim_[p] = -self.lam[l.perm[p]].re * s;
        }
        for k in 0..kc {
            pre[n + k] = 0.0;
            pim_[n + k] = -inp.gk[k].1 * s;
        }
        let (mut ore, mut oim) = ([0.0f64; 160], [0.0f64; 160]);
        crate::limit_f::cexp_batch(&pre[..n + kc], &pim_[..n + kc], &mut ore[..n + kc], &mut oim[..n + kc]);
        let (er, ei) = (&ore[..n], &oim[..n]);
        let (mut ir, mut ii) = ([0.0f64; 16], [0.0f64; 16]);
        for j in 0..n {
            let m2 = 1.0 / (er[j] * er[j] + ei[j] * ei[j]);
            ir[j] = er[j] * m2;
            ii[j] = -ei[j] * m2;
        }
        let si0 = self.node_s[i];
        let dt = s - si0;
        let ys = &self.node_y[i * 32..i * 32 + 32];
        let (mut yr, mut yi) = ([0.0f64; 16], [0.0f64; 16]);
        yr[..n].copy_from_slice(&ys[..n]);
        yi[..n].copy_from_slice(&ys[16..16 + n]);
        if self.has_coupling {
            let mprev = &self.node_m[i * 512..i * 512 + 512];
            let (mut pr, mut pim) = ([0.0f64; 256], [0.0f64; 256]);
            for k in 0..kc {
                for pw in 0..=self.maxpow[k] {
                    let tp = s.powi(pw as i32);
                    let (h_r, h_i) = (ore[n + k] * tp, oim[n + k] * tp);
                    let gr = &self.gp_re[(k * 3 + pw) * np..(k * 3 + pw + 1) * np];
                    let gi = &self.gp_im[(k * 3 + pw) * np..(k * 3 + pw + 1) * np];
                    for ((p_r, p_i), (g_r, g_i)) in pr[..np].iter_mut().zip(pim[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                        *p_r += h_r * g_r - h_i * g_i;
                        *p_i += h_r * g_i + h_i * g_r;
                    }
                }
            }
            let (mut omr, mut omi) = ([0.0f64; 256], [0.0f64; 256]);
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                for r in 0..m {
                    let (a_r, a_i) = (ir[so + r], ii[so + r]);
                    for c in 0..m {
                        let pi = po + r * m + c;
                        let (b_r, b_i) = (er[so + c], ei[so + c]);
                        let (ur, ui) = (a_r * b_r - a_i * b_i, a_r * b_i + a_i * b_r);
                        omr[pi] = pr[pi] * ur - pim[pi] * ui - mprev[pi];
                        omi[pi] = pr[pi] * ui + pim[pi] * ur - mprev[256 + pi];
                    }
                }
            }
            if self.x2_on {
                // LIMIT_S part 5: the partial gap's Ω₂ of the regular couplings, as the walk's (`LIMS_M2X=1`)
                let (mut nr_, mut ni_) = ([0.0f64; 256], [0.0f64; 256]);
                self.x2_n_at(s, (er, ei, &ir, &ii), (&ore[n..n + kc], &oim[n..n + kc]), l.nb, &l.boff, &l.bsz, &l.poff, &mut nr_, &mut ni_);
                let ns = self.x2_small.len();
                for pi in 0..np {
                    nr_[pi] -= self.node_n[i * 512 + pi];
                    ni_[pi] -= self.node_n[i * 512 + 256 + pi];
                }
                for e in 0..ns {
                    let (pi, _, _, _, z, om) = self.x2_small[e];
                    let add = self.node_x2s[i * ns + e] * x2_gap(&z, om, si0, dt);
                    nr_[pi] += add.re;
                    ni_[pi] += add.im;
                }
                let (mut o2r, mut o2i) = ([0.0f64; 256], [0.0f64; 256]);
                let (mut mp_r, mut mp_i) = ([0.0f64; 256], [0.0f64; 256]);
                mp_r[..np].copy_from_slice(&mprev[..np]);
                mp_i[..np].copy_from_slice(&mprev[256..256 + np]);
                x2_omega2((&omr, &omi), (&mp_r, &mp_i), (&nr_, &ni_), l.nb, &l.bsz, &l.poff, &mut o2r, &mut o2i);
                for pi in 0..np {
                    omr[pi] += o2r[pi];
                    omi[pi] += o2i[pi];
                }
            }
            for si in 0..l.nsmall {
                let (pi, _la, _lb, _ki, g, omega) = l.small[si];
                let add = self.node_small[i * l.nsmall + si] * gap_integral(g, omega, si0, dt);
                omr[pi] += add.re;
                omi[pi] += add.im;
            }
            if WALK_CTL.load(std::sync::atomic::Ordering::Relaxed) {
                let mut wd = [0.0f64; 16];
                for j in 0..n {
                    wd[j] = (er[j] * er[j] + ei[j] * ei[j]).sqrt();
                }
                let ynorm = (0..n).map(|j| (yr[j] * yr[j] + yi[j] * yi[j]) * wd[j] * wd[j]).sum::<f64>().sqrt().max(1e-300);
                let target = inp.tol * ynorm * dt.abs() / inp.tau;
                for bi in 0..l.nb {
                    let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                    expm_block(&omr, &omi, po, m, &mut yr, &mut yi, so, &wd, target);
                }
            } else {
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                let (mut tr, mut tim) = ([0.0f64; 16], [0.0f64; 16]);
                tr[..m].copy_from_slice(&yr[so..so + m]);
                tim[..m].copy_from_slice(&yi[so..so + m]);
                for order in 1..=self.taylor {
                    let f = 1.0 / order as f64;
                    let (mut ur, mut ui) = ([0.0f64; 16], [0.0f64; 16]);
                    for r in 0..m {
                        let (mut accr, mut acci) = (0.0, 0.0);
                        for c in 0..m {
                            let pi = po + r * m + c;
                            accr += omr[pi] * tr[c] - omi[pi] * tim[c];
                            acci += omr[pi] * tim[c] + omi[pi] * tr[c];
                        }
                        ur[r] = accr * f;
                        ui[r] = acci * f;
                    }
                    for r in 0..m {
                        tr[r] = ur[r];
                        tim[r] = ui[r];
                        yr[so + r] += ur[r];
                        yi[so + r] += ui[r];
                    }
                }
            }
            }
        }
        let mut nrm = 0.0;
        let (mut zr, mut zi) = ([0.0f64; 16], [0.0f64; 16]);
        for j in 0..n {
            zr[j] = er[j] * yr[j] - ei[j] * yi[j];
            zi[j] = er[j] * yi[j] + ei[j] * yr[j];
        }
        for bi in 0..l.nb {
            let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
            for r in 0..m {
                let (mut accr, mut acci) = (0.0, 0.0);
                for c in 0..m {
                    let pi = po + r * m + c;
                    accr += l.vr[pi] * zr[so + c] - l.vi[pi] * zi[so + c];
                    acci += l.vr[pi] * zi[so + c] + l.vi[pi] * zr[so + c];
                }
                nrm += accr * accr + acci * acci;
                if let Some(o) = out.as_deref_mut() {
                    if o.len() != n {
                        o.clear();
                        o.resize(n, C64::ZERO);
                    }
                    o[l.perm[so + r]] = C64::new(accr, acci);
                }
            }
        }
        (nrm / self.norm0).ln()
    }

    /// LIMIT_S part 3: the error of a state at s taken from the latest stored node by a partial gap (Ω₂ left out: at
    /// most its gap's ‖Ω₂y‖, plus the gap's Taylor rest), relative; zero with the switch off.
    pub fn gap_err_at(&self, s: f64) -> f64 {
        let i = self.node_s.partition_point(|&t| t <= s).max(1) - 1;
        self.node_err.get(i + 1).copied().unwrap_or(0.0)
    }

    /// x(s) (the kernel's frame: block centres out) and ln N(s) for any s in [0, τ], from the latest stored node at or
    /// before s.
    pub fn x_at(&self, inp: &StepIn, s: f64, out: &mut Vec<C64>) -> f64 {
        let i = self.node_s.partition_point(|&t| t <= s).max(1) - 1;
        self.ln_norm_at(inp, i, s, Some(out))
    }

    /// The jump time: s* in (0, τ] with ln N(s*) = `target` (< 0), None when the step's law stays above it.
    /// ln N falls monotonically (d‖x‖²/ds = −x†Γx); the bracket from the nodes' stored values, then the Illinois
    /// false position on ln N(s) − target, each evaluation a partial gap from the bracket's left node.
    pub fn jump_time(&mut self, inp: &StepIn, target: f64, tol_s: f64) -> Option<f64> {
        self.jump_evals = 0;
        if self.law > target {
            return None;
        }
        // nodes by time: the walk's Gauss nodes ascend, τ/2 and τ come after them
        let nn = self.node_s.len();
        // the store is in time order (the walk's)
        let mut ia = 0;
        let mut ib = nn - 1;
        for w in 0..nn - 1 {
            let (a, b) = (w, w + 1);
            if self.node_ln[a] >= target && self.node_ln[b] < target {
                ia = a;
                ib = b;
                break;
            }
        }
        let (mut sa, mut fa) = (self.node_s[ia], self.node_ln[ia] - target);
        let (mut sb, mut fb) = (self.node_s[ib], self.node_ln[ib] - target);
        let mut side = 0i32;
        let mut s = sa;
        for _ in 0..40 {
            s = (sa * fb - sb * fa) / (fb - fa);
            let f = self.ln_norm_at(inp, ia, s, None) - target;
            self.jump_evals += 1;
            if f.abs() < 1e-13 || (sb - sa) < tol_s {
                break;
            }
            if f > 0.0 {
                sa = s;
                fa = f;
                if side == 1 {
                    fb *= 0.5;
                }
                side = 1;
            } else {
                sb = s;
                fb = f;
                if side == -1 {
                    fa *= 0.5;
                }
                side = -1;
            }
        }
        Some(s)
    }
}


/// ∫_{t_a}^{t_a + h} e^{iω(t − t_a)}(g₀ + g₁t + g₂t²) dt by 4-point Gauss–Legendre, e^{iωu} by its series (|ω|h small:
/// the small entries' own integral, exact to rounding for |ω|h ≤ 0.1).
fn gap_integral(g: [C64; 3], omega: C64, ta: f64, h: f64) -> C64 {
    const X: [f64; 4] = [-0.861136311594052575, -0.339981043584856265, 0.339981043584856265, 0.861136311594052575];
    const W: [f64; 4] = [0.347854845137453857, 0.652145154862546143, 0.652145154862546143, 0.347854845137453857];
    let mut acc = C64::ZERO;
    for q in 0..4 {
        let u = 0.5 * h * (1.0 + X[q]);
        let z = C64::new(-omega.im * u, omega.re * u);
        let mut e = C64::ONE;
        let mut term = C64::ONE;
        for k in 1..10 {
            term = term * z.scale(1.0 / k as f64);
            e += term;
        }
        let t = ta + u;
        acc += e * (g[0] + g[1].scale(t) + g[2].scale(t * t)).scale(W[q]);
    }
    acc.scale(0.5 * h)
}
/// LIMIT F round 26: the dressing taken out of every Filon pair's envelope (the resolved ones too: their members carry
/// the fast couplings' dressing, which the nodes alias), the cross term C only on the unresolved pairs.
pub(crate) static DRESS9_ALL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT_S part 3: the walk's error control (`LIMS_WALK=1`, default off): e^Ω by `expm_block` and the walk's rests
/// booked (`Kernel::walk_err`).
pub(crate) static WALK_CTL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 4 (diagnostic, `LIMS_KEEPALL=1`): every pair kept for the kick (none dropped by the amplitude bound).
pub(crate) static KEEP_ALL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 5 (`LIMS_M2X=1`, default off): the walk's (and the partial gaps') second Magnus term of the regular
/// couplings exactly (`Kernel::x2_prepare`), the endpoint formula kept only where a small element takes part.
pub(crate) static M2X: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 8 (`LIMS_FTZ=1`, default off): the run with subnormal results flushed to zero and subnormal inputs read as
/// zero (MXCSR FTZ|DAZ), the caller's mode restored after it. What it changes is below 2.2e-308 absolute in each
/// operation; what it saves is the microcode assist each subnormal operand or result costs (states that hold almost
/// nothing: their products with each other fall below the normal range).
pub(crate) static FTZ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 8 (`LIMS_W8=1`, default off): the exact Ω₂'s small-element series stopped by |t|² < (1e-18|μ₀|)² (the
/// same rule as |t| < 1e-18|μ₀|, without a hypot a term), the block commutators at a fixed size.
pub(crate) static W8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) struct FtzGuard(Option<u32>);
impl FtzGuard {
    #[allow(deprecated)]
    pub(crate) fn new() -> FtzGuard {
        if FTZ.load(std::sync::atomic::Ordering::Relaxed) {
            unsafe {
                let old = std::arch::x86_64::_mm_getcsr();
                std::arch::x86_64::_mm_setcsr(old | 0x8040);
                FtzGuard(Some(old))
            }
        } else {
            FtzGuard(None)
        }
    }
}
impl Drop for FtzGuard {
    #[allow(deprecated)]
    fn drop(&mut self) {
        if let Some(old) = self.0 {
            unsafe { std::arch::x86_64::_mm_setcsr(old) }
        }
    }
}
/// LIMIT_S part 5 (`LIMF_DRESS9` bit 16): every Filon pair dressed (its envelope and its cross term), not only those the
/// node spacing leaves unresolved.
pub(crate) static DRESS9_EVERY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One block's matrix (m × m at po, SoA) times a vector (m).
fn blk_mv(xr: &[f64; 256], xi: &[f64; 256], po: usize, m: usize, vr: &[f64; 16], vi: &[f64; 16]) -> ([f64; 16], [f64; 16]) {
    let (mut or_, mut oi_) = ([0.0f64; 16], [0.0f64; 16]);
    for r in 0..m {
        let (mut accr, mut acci) = (0.0, 0.0);
        for c in 0..m {
            let pi = po + r * m + c;
            accr += xr[pi] * vr[c] - xi[pi] * vi[c];
            acci += xr[pi] * vi[c] + xi[pi] * vr[c];
        }
        or_[r] = accr;
        oi_[r] = acci;
    }
    (or_, oi_)
}

/// LIMIT_S part 5: Ω₂ = ½(ΔN − [Ω₁, M_prev]) per block (Ω₁ = M(s) − M(s_prev) of the regular couplings, ΔN = ∫[A, M]
/// over the gap), into `out`.
#[allow(clippy::too_many_arguments)]
fn x2_omega2(o1: (&[f64; 256], &[f64; 256]), mp: (&[f64; 256], &[f64; 256]), dn: (&[f64; 256], &[f64; 256]), nb: usize, bsz: &[usize; 4], poff: &[usize; 4], out_r: &mut [f64; 256], out_i: &mut [f64; 256]) {
    if W8.load(std::sync::atomic::Ordering::Relaxed) {
        // LIMIT_S part 8: Ω₁M and MΩ₁ as fixed-size block products
        for bi in 0..nb {
            let (m, po) = (bsz[bi], poff[bi]);
            let mm = m * m;
            let (mut ar, mut ai) = ([0.0f64; 256], [0.0f64; 256]);
            let (mut br, mut bi_) = ([0.0f64; 256], [0.0f64; 256]);
            crate::limit_s_fd8::mmul(&o1.0[po..po + mm], &o1.1[po..po + mm], &mp.0[po..po + mm], &mp.1[po..po + mm], m, &mut ar[..mm], &mut ai[..mm]);
            crate::limit_s_fd8::mmul(&mp.0[po..po + mm], &mp.1[po..po + mm], &o1.0[po..po + mm], &o1.1[po..po + mm], m, &mut br[..mm], &mut bi_[..mm]);
            for e in 0..mm {
                out_r[po + e] = 0.5 * (dn.0[po + e] - (ar[e] - br[e]));
                out_i[po + e] = 0.5 * (dn.1[po + e] - (ai[e] - bi_[e]));
            }
        }
        return;
    }
    for bi in 0..nb {
        let (m, po) = (bsz[bi], poff[bi]);
        for r in 0..m {
            for c in 0..m {
                let (mut ar, mut ai) = (0.0, 0.0);
                for q in 0..m {
                    let (x, y) = (po + r * m + q, po + q * m + c);
                    // Ω₁[r,q]·M[q,c] − M[r,q]·Ω₁[q,c]
                    ar += o1.0[x] * mp.0[y] - o1.1[x] * mp.1[y] - (mp.0[x] * o1.0[y] - mp.1[x] * o1.1[y]);
                    ai += o1.0[x] * mp.1[y] + o1.1[x] * mp.0[y] - (mp.0[x] * o1.1[y] + mp.1[x] * o1.0[y]);
                }
                let pi = po + r * m + c;
                out_r[pi] = 0.5 * (dn.0[pi] - ar);
                out_i[pi] = 0.5 * (dn.1[pi] - ai);
            }
        }
    }
}

/// LIMIT_S part 5: ∫_0^h e^{iωu} Σ_d z_d (s0 + u)^d du for a small rate (|ω|h ≲ 2): the polynomial re-expanded at s0,
/// the moments ∫_0^h e^{iωu}u^e du = h^{e+1} Σ_k (iωh)^k / (k!(k + e + 1)) summed to rounding.
fn x2_gap(z: &[C64; 5], omega: C64, s0: f64, h: f64) -> C64 {
    const BIN: [[f64; 5]; 5] = [[1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 1.0, 0.0, 0.0], [1.0, 3.0, 3.0, 1.0, 0.0], [1.0, 4.0, 6.0, 4.0, 1.0]];
    let mut q = [C64::ZERO; 5];
    let mut sp = [1.0f64; 5];
    for d in 1..5 {
        sp[d] = sp[d - 1] * s0;
    }
    for d in 0..5 {
        if z[d] == C64::ZERO {
            continue;
        }
        for e in 0..=d {
            q[e] += z[d].scale(BIN[d][e] * sp[d - e]);
        }
    }
    let top = (0..5).rev().find(|&d| z[d] != C64::ZERO).unwrap_or(0);
    let zh = C64::new(-omega.im * h, omega.re * h);
    let mut mu = [C64::ZERO; 5];
    let mut term = C64::ONE;
    if W8.load(std::sync::atomic::Ordering::Relaxed) {
        for k in 0..60 {
            let mut most = 0.0f64;
            for e in 0..=top {
                let t = term.scale(1.0 / (k + e + 1) as f64);
                mu[e] += t;
                most = most.max(t.re * t.re + t.im * t.im);
            }
            let lim = 1e-18 * mu[0].abs().max(1e-300);
            if most < lim * lim {
                break;
            }
            term = term * zh.scale(1.0 / (k + 1) as f64);
        }
        let mut acc = C64::ZERO;
        let mut hp = h;
        for e in 0..=top {
            acc += q[e] * mu[e].scale(hp);
            hp *= h;
        }
        return acc;
    }
    for k in 0..60 {
        let mut most = 0.0f64;
        for e in 0..=top {
            let t = term.scale(1.0 / (k + e + 1) as f64);
            mu[e] += t;
            most = most.max(t.abs());
        }
        if most < 1e-18 * mu[0].abs().max(1e-300) {
            break;
        }
        term = term * zh.scale(1.0 / (k + 1) as f64);
    }
    let mut acc = C64::ZERO;
    let mut hp = h;
    for e in 0..=top {
        acc += q[e] * mu[e].scale(hp);
        hp *= h;
    }
    acc
}

impl Kernel {
    /// LIMIT_S part 5: per run, the antiderivative of the regular couplings' commutator [A(s), M(s)] -- A = E⁻¹ΣH_kĜ_k(s)E
    /// (Ĝ_k quadratic), M its antiderivative (`gp`), so [A, M] = E⁻¹ Σ_{k,k'} H_kH_k' Z_{kk'}(s) E with Z a quartic of
    /// block products, constant over the run; per element its rate ω = λ_a − λ_c − ν_k − ν_k': the antiderivative
    /// e^{iωs}ΣR_d s^d by parts where |ω|·max(τ, 0.25) ≥ 2 (the kernel's own rule for a regular element), else the
    /// element kept for the gaps' quadrature (`x2_gap`).
    #[allow(clippy::too_many_arguments)]
    fn x2_prepare(&mut self, inp: &StepIn, np: usize, nb: usize, boff: &[usize; 4], bsz: &[usize; 4], poff: &[usize; 4], perm: &[usize; 16]) {
        let kc = inp.gk.len();
        self.x2_combo.clear();
        for k in 0..kc {
            for k2 in 0..kc {
                self.x2_combo.push((k, k2));
            }
        }
        let nc = self.x2_combo.len();
        self.x2_re.clear();
        self.x2_re.resize(nc * 5 * np, 0.0);
        self.x2_im.clear();
        self.x2_im.resize(nc * 5 * np, 0.0);
        self.x2_small.clear();
        let tau = inp.tau;
        let at = |k: usize, pw: usize, pi: usize| (k * 3 + pw) * np + pi;
        for ci in 0..nc {
            let (k, k2) = self.x2_combo[ci];
            let nus = inp.gk[k].1 + inp.gk[k2].1;
            for bi in 0..nb {
                let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                for r in 0..m {
                    for c in 0..m {
                        let pi = po + r * m + c;
                        let mut z = [C64::ZERO; 5];
                        for i in 0..=self.maxpow[k] {
                            for j in 0..=self.maxpow[k2] {
                                let mut acc = C64::ZERO;
                                for q in 0..m {
                                    let (x, y) = (po + r * m + q, po + q * m + c);
                                    let ga_x = C64::new(self.ga_re[at(k, i, x)], self.ga_im[at(k, i, x)]);
                                    let gp_y = C64::new(self.gp_re[at(k2, j, y)], self.gp_im[at(k2, j, y)]);
                                    let gp_x = C64::new(self.gp_re[at(k2, j, x)], self.gp_im[at(k2, j, x)]);
                                    let ga_y = C64::new(self.ga_re[at(k, i, y)], self.ga_im[at(k, i, y)]);
                                    acc += ga_x * gp_y - gp_x * ga_y;
                                }
                                z[i + j] += acc;
                            }
                        }
                        if z.iter().all(|x| *x == C64::ZERO) {
                            continue;
                        }
                        let (a, cc) = (perm[so + r], perm[so + c]);
                        let om = self.lam[a] - self.lam[cc] - C64::real(nus);
                        // LIMIT_S part 6: the small-rate rule of Ω₁ (`thr`): a constant Z loses ε/(|ω|h) by its antiderivative,
                        // a polynomial one up to ε/(|ω|h)^5 -- the series only where the antiderivative cancels
                        let thr2 = if X2THR.load(std::sync::atomic::Ordering::Relaxed) && z[1..].iter().all(|v| *v == C64::ZERO) { 0.05 } else { 2.0 };
                        if om.abs() * tau.max(0.25) < thr2 {
                            // LIMIT_S part 6: one entry a (pair, rate): the same ω and the same H_k H_k' (start phases in Ĝ)
                            let same = self.x2_small.iter().position(|e| e.0 == pi && { let (k3, k4) = self.x2_combo[e.3]; let nu2 = inp.gk[k3].1 + inp.gk[k4].1; (nu2 - nus).abs() <= 1e-12 * (1.0 + nus.abs()) });
                            match same {
                                Some(e) => {
                                    for d in 0..5 {
                                        self.x2_small[e].4[d] += z[d];
                                    }
                                }
                                None => self.x2_small.push((pi, so + r, so + c, ci, z, om)),
                            }
                        } else {
                            let zz = C64::new(-om.im, om.re);
                            let mut rr = [C64::ZERO; 5];
                            rr[4] = z[4] / zz;
                            for d in (0..4).rev() {
                                rr[d] = (z[d] - rr[d + 1].scale((d + 1) as f64)) / zz;
                            }
                            for d in 0..5 {
                                self.x2_re[(ci * 5 + d) * np + pi] = rr[d].re;
                                self.x2_im[(ci * 5 + d) * np + pi] = rr[d].im;
                            }
                        }
                    }
                }
            }
        }
        // LIMIT_S part 6: one term a rate (H_k H_k' depends on ν_k + ν_k' only, the start phases being in Ĝ), each to its
        // highest power: the same N, fewer products a node
        self.x2_grp.clear();
        self.x2_gre.clear();
        self.x2_gim.clear();
        let mut gnu: Vec<f64> = Vec::new();
        for ci in 0..nc {
            let (k, k2) = self.x2_combo[ci];
            let nus = inp.gk[k].1 + inp.gk[k2].1;
            let mut deg = None;
            for d in 0..5 {
                if self.x2_re[(ci * 5 + d) * np..(ci * 5 + d + 1) * np].iter().chain(&self.x2_im[(ci * 5 + d) * np..(ci * 5 + d + 1) * np]).any(|v| *v != 0.0) {
                    deg = Some(d);
                }
            }
            let Some(deg) = deg else { continue };
            let g = match gnu.iter().position(|&v| (v - nus).abs() <= 1e-12 * (1.0 + nus.abs())) {
                Some(g) => g,
                None => {
                    gnu.push(nus);
                    self.x2_grp.push((k, k2, 0));
                    self.x2_gre.resize(self.x2_grp.len() * 5 * np, 0.0);
                    self.x2_gim.resize(self.x2_grp.len() * 5 * np, 0.0);
                    self.x2_grp.len() - 1
                }
            };
            self.x2_grp[g].2 = self.x2_grp[g].2.max(deg);
            for d in 0..=deg {
                for pi in 0..np {
                    self.x2_gre[(g * 5 + d) * np + pi] += self.x2_re[(ci * 5 + d) * np + pi];
                    self.x2_gim[(g * 5 + d) * np + pi] += self.x2_im[(ci * 5 + d) * np + pi];
                }
            }
        }
        self.x2_prev.clear();
        self.x2_prev.resize(self.x2_small.len(), C64::ONE);
    }

    /// LIMIT_S part 5: N(s) = E⁻¹(s)[Σ_{k,k'} H_k(s)H_k'(s) Σ_d s^d R_{kk'd}]E(s) on the regular elements (the phases
    /// E, E⁻¹ in the walk's local order, H per slot, all at s).
    #[allow(clippy::too_many_arguments)]
    fn x2_n_at(&self, s: f64, e: (&[f64], &[f64], &[f64], &[f64]), h: (&[f64], &[f64]), nb: usize, boff: &[usize; 4], bsz: &[usize; 4], poff: &[usize; 4], out_r: &mut [f64; 256], out_i: &mut [f64; 256]) {
        let (er, ei, ir, ii) = e;
        let np: usize = (0..nb).map(|b| bsz[b] * bsz[b]).sum();
        let (mut pr, mut pim) = ([0.0f64; 256], [0.0f64; 256]);
        for (ci, &(k, k2, deg)) in self.x2_grp.iter().enumerate() {
            let hh = C64::new(h.0[k], h.1[k]) * C64::new(h.0[k2], h.1[k2]);
            let mut sp = 1.0;
            for d in 0..=deg {
                let (c_r, c_i) = (hh.re * sp, hh.im * sp);
                let gr = &self.x2_gre[(ci * 5 + d) * np..(ci * 5 + d + 1) * np];
                let gi = &self.x2_gim[(ci * 5 + d) * np..(ci * 5 + d + 1) * np];
                for pi in 0..np {
                    pr[pi] += c_r * gr[pi] - c_i * gi[pi];
                    pim[pi] += c_r * gi[pi] + c_i * gr[pi];
                }
                sp *= s;
            }
        }
        for bi in 0..nb {
            let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
            for r in 0..m {
                let (a_r, a_i) = (ir[so + r], ii[so + r]);
                for c in 0..m {
                    let pi = po + r * m + c;
                    let (b_r, b_i) = (er[so + c], ei[so + c]);
                    let (ur, ui) = (a_r * b_r - a_i * b_i, a_r * b_i + a_i * b_r);
                    out_r[pi] = pr[pi] * ur - pim[pi] * ui;
                    out_i[pi] = pr[pi] * ui + pim[pi] * ur;
                }
            }
        }
    }
}

/// LIMIT_S part 4/5: the pairs' amplitude bound in x, one implementation for both kernels (`LIMS_AMP`, `LIMS_GAMP`):
/// amp_a = ‖w_a‖·‖x(0)‖, w_a row a of the block's left eigenvectors -- |(E y)_a| = |(W x)_a| ≤ ‖w_a‖‖x(s)‖ at every s,
/// and the kick divides by ‖x(s)‖², so whatever the couplings do within the step (‖x(0)‖ the common scale).
pub(crate) fn amp_in_x(w: &[C64], pairs: &[(u8, u8)], n: usize, x0: &[C64], amp: &mut Vec<f64>) {
    let x0n = x0.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    amp.clear();
    amp.resize(n, 0.0);
    for &(a, p) in pairs {
        amp[a as usize] += w[a as usize * n + p as usize].norm_sqr();
    }
    for a in amp.iter_mut() {
        *a = a.sqrt() * x0n;
    }
}

/// LIMIT_S part 4 (`LIMS_AMP=1`): the pairs' amplitude bound a true bound in x, ‖w_a‖·‖x(0)‖.
pub(crate) static AMP_BOUND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// LIMIT_S part 4 (diagnostic): the same, for this thread's next runs only (the pair check `LIMS_KCHK`).
    pub(crate) static KEEP_ALL_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// e^Ω y on one block (Ω's m×m entries at po.., y's at so..), Taylor terms until the rest's bound is within `target`
/// (absolute): after the k-th term u_k the rest is at most ‖u_k‖·(r/(k+1))/(1 − r/(k+2)) with r = ‖DΩD⁻¹‖_F ≥ the
/// operator norm (r < k + 2); at most 60 terms. Every norm is the weighted one ‖Dv‖, D = diag(`w`) = |E(s)| (w at
/// so..): the state's own norm (‖E∘y‖ is x's up to V) -- in y's plain norm the decaying states' entries carry e^{Γs/2}
/// both in Ω and in y, a gap with ‖Ω‖_F in the thousands that moves x by little (LIMIT_S §22.5). The sum's rounding, ε·Σ‖u_k‖, is part of the rest (a gap with a large
/// ‖Ω‖ sums terms far larger than the result). Returns (terms, the rest's bound, r). One implementation for both
/// kernels' walks and their partial gaps.
pub(crate) fn expm_block(omr: &[f64], omi: &[f64], po: usize, m: usize, yr: &mut [f64], yi: &mut [f64], so: usize, w: &[f64], target: f64) -> (usize, f64, f64) {
    let mut r2 = 0.0;
    for row in 0..m {
        for c in 0..m {
            let e = po + row * m + c;
            let f = w[so + row] / w[so + c].max(1e-300);
            r2 += (omr[e] * omr[e] + omi[e] * omi[e]) * f * f;
        }
    }
    let r = r2.sqrt();
    let (mut tr, mut tim) = ([0.0f64; 16], [0.0f64; 16]);
    tr[..m].copy_from_slice(&yr[so..so + m]);
    tim[..m].copy_from_slice(&yi[so..so + m]);
    let mut rest = f64::INFINITY;
    let mut k = 0usize;
    let mut summed = 0.0f64;
    while k < 60 {
        k += 1;
        let f = 1.0 / k as f64;
        let (mut ur, mut ui) = ([0.0f64; 16], [0.0f64; 16]);
        let mut t2 = 0.0;
        for row in 0..m {
            let (mut accr, mut acci) = (0.0, 0.0);
            for c in 0..m {
                let pi = po + row * m + c;
                accr += omr[pi] * tr[c] - omi[pi] * tim[c];
                acci += omr[pi] * tim[c] + omi[pi] * tr[c];
            }
            ur[row] = accr * f;
            ui[row] = acci * f;
            t2 += (ur[row] * ur[row] + ui[row] * ui[row]) * w[so + row] * w[so + row];
        }
        for row in 0..m {
            tr[row] = ur[row];
            tim[row] = ui[row];
            yr[so + row] += ur[row];
            yi[so + row] += ui[row];
        }
        let kk = k as f64;
        summed += t2.sqrt();
        rest = if r < kk + 2.0 { t2.sqrt() * (r / (kk + 1.0)) / (1.0 - r / (kk + 2.0)) } else { f64::INFINITY };
        if t2 == 0.0 {
            rest = 0.0;
            break;
        }
        if rest <= target {
            break;
        }
    }
    rest += f64::EPSILON * summed;
    (k, rest, r)
}

/// LIMIT_S part 6 (`LIMS_X2THR=1`): the exact Ω₂'s small-rate series only below Ω₁'s own threshold where Z is constant.
pub(crate) static X2THR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT_S part 6 (`LIMS_FEST=2`): the Filon estimate booked only, never a run redone (diagnostic).
pub(crate) static FEST_BOOK_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
