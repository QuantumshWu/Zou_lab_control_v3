//! The known-frequency kernel: one step's propagation of the internal state on G (n ≤ 8 ground states, the generator's
//! exact blocks) at the step's middle node, with its kick, survival law and dense output (FINAL_8state_pipeline §2.4;
//! the derivation LIMIT_F_stepkernel.md §2):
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
//! The phases of all nodes in one batch (`cexp_batch`). Every buffer in the workspace, made once. A numerical failure
//! (a non-finite value, a decomposition that cannot be made) is recorded (`kernel_failed`) and the step reports it.
use motion_core::larger;
use motion_core::C64;

/// The Taylor terms of e^{Ω₁} on a gap.
const TAYLOR: usize = 3;

/// e^{a + ib} for every (a, b), branch-free: exp by 2^k·e^r (|r| ≤ ln2/2, degree 13), sin/cos by Cody–Waite reduction
/// to |r| ≤ π/4 (degrees 15/16) and the quadrant's signs as arithmetic; four values a step on 256-bit registers, the
/// rest one by one, the same operations.
pub(crate) fn cexp_batch(re: &[f64], im: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    let n = re.len().min(im.len()).min(out_re.len()).min(out_im.len());
    let n4 = n & !3;
    cexp_batch4(&re[..n4], &im[..n4], &mut out_re[..n4], &mut out_im[..n4]);
    cexp_batch3(&re[n4..n], &im[n4..n], &mut out_re[n4..n], &mut out_im[n4..n]);
}

/// `cexp_batch3` on 256-bit registers by hand (the same operations, multiplies and adds apart), four values a step;
/// the length a multiple of 4.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub(crate) fn cexp_batch4(re: &[f64], im: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    use core::arch::x86_64::*;
    const LN2: f64 = std::f64::consts::LN_2;
    const P1: f64 = 1.570_796_326_734_125_6;
    const P2: f64 = 6.077_100_506_303_966e-11;
    const P3: f64 = 2.022_266_248_795_950_7e-21;
    const MAGIC: f64 = 6755399441055744.0;
    let n = re.len();
    assert!(n % 4 == 0 && im.len() >= n && out_re.len() >= n && out_im.len() >= n);
    const EC: [f64; 14] = [1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0];
    const SC: [f64; 8] = [-1.0 / 1307674368000.0, 1.0 / 6227020800.0, -1.0 / 39916800.0, 1.0 / 362880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0, 1.0];
    const CC: [f64; 9] = [1.0 / 20922789888000.0, -1.0 / 87178291200.0, 1.0 / 479001600.0, -1.0 / 3628800.0, 1.0 / 40320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5, 1.0];
    unsafe {
        let rnd = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
        let mut i = 0;
        while i < n {
            let a = _mm256_loadu_pd(re.as_ptr().add(i));
            let k = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_div_pd(a, _mm256_set1_pd(LN2)));
            let _ = rnd;
            let r = _mm256_sub_pd(a, _mm256_mul_pd(k, _mm256_set1_pd(LN2)));
            let mut e = _mm256_set1_pd(EC[0]);
            for c in &EC[1..] {
                e = _mm256_add_pd(_mm256_mul_pd(e, r), _mm256_set1_pd(*c));
            }
            let kb = _mm256_castpd_si256(_mm256_add_pd(k, _mm256_set1_pd(MAGIC)));
            let scale = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(kb, _mm256_set1_epi64x(1023))));
            let m = _mm256_mul_pd(e, scale);
            let b = _mm256_loadu_pd(im.as_ptr().add(i));
            let q = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_div_pd(b, _mm256_set1_pd(P1)));
            let t = _mm256_sub_pd(_mm256_sub_pd(_mm256_sub_pd(b, _mm256_mul_pd(q, _mm256_set1_pd(P1))), _mm256_mul_pd(q, _mm256_set1_pd(P2))), _mm256_mul_pd(q, _mm256_set1_pd(P3)));
            let t2 = _mm256_mul_pd(t, t);
            let mut sn = _mm256_set1_pd(SC[0]);
            for c in &SC[1..] {
                sn = _mm256_add_pd(_mm256_mul_pd(sn, t2), _mm256_set1_pd(*c));
            }
            sn = _mm256_mul_pd(sn, t);
            let mut cs = _mm256_set1_pd(CC[0]);
            for c in &CC[1..] {
                cs = _mm256_add_pd(_mm256_mul_pd(cs, t2), _mm256_set1_pd(*c));
            }
            let fl = _mm256_floor_pd(_mm256_mul_pd(q, _mm256_set1_pd(0.25)));
            let j = _mm256_sub_pd(q, _mm256_mul_pd(_mm256_set1_pd(4.0), fl));
            let one = _mm256_set1_pd(1.0);
            let j0 = _mm256_and_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(j, _mm256_set1_pd(0.0)), one);
            let j1 = _mm256_and_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(j, _mm256_set1_pd(1.0)), one);
            let j2 = _mm256_and_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(j, _mm256_set1_pd(2.0)), one);
            let j3 = _mm256_and_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(j, _mm256_set1_pd(3.0)), one);
            let c02 = _mm256_sub_pd(j0, j2);
            let ccos = _mm256_add_pd(_mm256_mul_pd(cs, c02), _mm256_mul_pd(sn, _mm256_sub_pd(j3, j1)));
            let csin = _mm256_add_pd(_mm256_mul_pd(sn, c02), _mm256_mul_pd(cs, _mm256_sub_pd(j1, j3)));
            _mm256_storeu_pd(out_re.as_mut_ptr().add(i), _mm256_mul_pd(m, ccos));
            _mm256_storeu_pd(out_im.as_mut_ptr().add(i), _mm256_mul_pd(m, csin));
            i += 4;
        }
    }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
pub(crate) fn cexp_batch4(re: &[f64], im: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    cexp_batch3(re, im, out_re, out_im)
}
/// `cexp_batch` one value at a time: the nearest integers by round-half-even (the AVX rounding), the power of two by
/// the shifted-magic trick (k + 1.5·2⁵² holds k in its low bits; (bits + 1023) << 52 is 2^k).
pub(crate) fn cexp_batch3(re: &[f64], im: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    const LN2: f64 = std::f64::consts::LN_2;
    const P1: f64 = 1.570_796_326_734_125_6;
    const P2: f64 = 6.077_100_506_303_966e-11;
    const P3: f64 = 2.022_266_248_795_950_7e-21;
    const MAGIC: f64 = 6755399441055744.0;
    let n = re.len().min(im.len()).min(out_re.len()).min(out_im.len());
    let (re, im, out_re, out_im) = (&re[..n], &im[..n], &mut out_re[..n], &mut out_im[..n]);
    for i in 0..n {
        let a = re[i];
        let k = (a / LN2).round_ties_even();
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
        let scale = f64::from_bits((k + MAGIC).to_bits().wrapping_add(1023) << 52);
        let m = e * scale;
        let b = im[i];
        let q = (b / P1).round_ties_even();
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
    pub gk: Vec<(&'a [C64], f64, C64)>,
    /// The kick's forms per summed slot (0 first, then the coupling slots in order): per axis ∂_iG (n × n).
    pub grads: Vec<[&'a [C64]; 3]>,
    pub tau: f64,
    pub x0: &'a [C64],
    /// The target relative accuracy of the step's integrals.
    pub tol: f64,
}

#[derive(Default, Clone)]
pub(crate) struct Kernel {
    /// The walk's own error relative to ‖y‖, summed over the gaps: the Magnus rest by the embedded pair ‖Ω₂y‖ and the
    /// Taylor rest of e^Ω, each scaled by the decay spread e^{(max Im λ − min Im λ)τ}.
    pub walk_err: f64,
    /// The remainder piece's walk rests (relative, summed over the gaps it advances), booked as the walk's.
    pub rem_err: f64,
    pub lam: Vec<C64>,
    pub centre: Vec<f64>,
    pub v: Vec<C64>,
    pub w: Vec<C64>,
    pub pairs: Vec<(u8, u8)>,
    pub block_of: Vec<usize>,
    /// [slot][nn] Ĝ_k ⊘ iω (the regular entries)
    pub gp: Vec<C64>,
    /// the entries with |ω|τ < 0.05: (p, q, slot, g, ω)
    pub small: Vec<(u8, u8, u8, C64, C64)>,
    pub has_coupling: bool,
    pub kept: Vec<(u8, u8)>,
    pub filon: Vec<(u8, u8)>,
    pub booked: f64,
    pub times: Vec<f64>,
    pub weights: Vec<f64>,
    pub ph_re: Vec<f64>,
    pub ph_im: Vec<f64>,
    pub out_re: Vec<f64>,
    pub out_im: Vec<f64>,
    pub sums: Vec<C64>,
    pub y: Vec<C64>,
    pub om: Vec<C64>,
    pub tmp: Vec<C64>,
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
    pub table: Option<std::sync::Arc<RuleTable>>,
    pub rates: Vec<f64>,
    pub cands: Vec<f64>,
    pub gp_re: Vec<f64>,
    pub gp_im: Vec<f64>,
    pub colnorm: Vec<f64>,
    pub slab: Vec<C64>,
    pub leg: Vec<f64>,
    pub leg_m: usize,
    pub bes: Vec<f64>,
    pub lay: Lay,
    pub norm0: f64,
    pub node_s: Vec<f64>,
    pub node_ln: Vec<f64>,
    pub node_y: Vec<f64>,
    pub node_m: Vec<f64>,
    pub node_small: Vec<C64>,
    pub gap_om: Vec<f64>,
    pub gap_a: Vec<f64>,
    pub node_e: Vec<C64>,
    pub g_rho: Vec<f64>,
    pub g_hk: Vec<C64>,
    pub reuse: bool,
    pub last_ph: Vec<C64>,
    pub pwall: Vec<C64>,
    pub ga: Vec<C64>,
    pub ga_re: Vec<f64>,
    pub ga_im: Vec<f64>,
    /// A piece of the same step (reuse): keep the first run's kept pairs, Filon pairs and κ per µs (no pairs + rule).
    pub gmax: [f64; 8],
    /// Return after the decomposition (the closed form takes it from here).
    pub decomp_only: bool,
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

/// Per m the largest κ whose rule needs no more than m points (`points_for` at κ), for one tolerance; made once.
pub(crate) struct RuleTable {
    pub tol: f64,
    pub gauss: Vec<f64>,
    pub interp: Vec<f64>,
}

static RULE_TABLES: std::sync::Mutex<Vec<std::sync::Arc<RuleTable>>> = std::sync::Mutex::new(Vec::new());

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

impl Kernel {
    /// The step's kernel on `inp` (module documentation): the decomposition (or, on a reused piece, the slots'
    /// phases), the pairs and the rule, the walk, the kick, the law and the states. A numerical failure is recorded
    /// (`kernel_failed`) and the run goes on to its end on the identity in its place, its numbers read by no one.
    pub fn run(&mut self, inp: &StepIn) {
        self.walk_err = 0.0;
        let n = inp.n;
        let nn = n * n;
        let tau = inp.tau;
        let reuse = self.reuse && self.last_ph.len() == inp.gk.len();
        if !reuse {
        // 1. blocks' eigen-decomposition (centres out)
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
        {
            for block in inp.blocks {
                let m = block.len();
                let c = block.iter().map(|&p| inp.g0[p * n + p].re).sum::<f64>() / m as f64;
                let mut a = [C64::ZERO; 64];
                for (r, &p) in block.iter().enumerate() {
                    for (cc, &q) in block.iter().enumerate() {
                        a[r * m + cc] = inp.g0[p * n + q];
                    }
                    a[r * m + r] -= C64::real(c);
                }
                let (mut vals, mut rt, mut lf) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                if eig_small(&a, m, &mut vals, &mut rt, &mut lf).is_err() {
                    // the step's failure, reported (`kernel_failed`); the identity in its place
                    kernel_failed(format!("the kernel's block decomposition (block {block:?}): the QR sweeps did not converge"));
                    (vals, rt, lf) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                    for k in 0..m {
                        vals[k] = a[k * m + k];
                        rt[k * m + k] = C64::ONE;
                        lf[k * m + k] = C64::ONE;
                    }
                }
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
        }
        if self.decomp_only {
            return;
        }
        // 2. couplings Ĝ_k = W G_k V on the blocks' pairs, as Ĝ ⊘ iω (regular) or the small list
        let kc = inp.gk.len();
        let mut tmp = std::mem::take(&mut self.tmp);
        tmp.clear();
        tmp.resize(nn, C64::ZERO);
        let np = self.pairs.len();
        if reuse {
            // the same G₀ and generators: only the slots' phases at the start differ (g = −i·P_k·Ĝ_k)
            for (ki, g) in inp.gk.iter().enumerate() {
                let r = g.2 / self.last_ph[ki];
                if r == C64::ONE { continue; }
                for e in ki * np..(ki + 1) * np {
                    let (a, b) = (self.gp_re[e], self.gp_im[e]);
                    self.gp_re[e] = a * r.re - b * r.im;
                    self.gp_im[e] = a * r.im + b * r.re;
                    let (a, b) = (self.ga_re[e], self.ga_im[e]);
                    self.ga_re[e] = a * r.re - b * r.im;
                    self.ga_im[e] = a * r.im + b * r.re;
                }
                for q in 0..nn {
                    self.gp[ki * nn + q] = self.gp[ki * nn + q] * r;
                    self.ga[ki * nn + q] = self.ga[ki * nn + q] * r;
                }
                for sm in self.small.iter_mut().filter(|sm| sm.2 as usize == ki) {
                    sm.3 = sm.3 * r;
                }
            }
        } else {
        self.gp.clear();
        self.gp.resize(kc * nn, C64::ZERO);
        self.ga.clear();
        self.ga.resize(kc * nn, C64::ZERO);
        self.small.clear();
        self.has_coupling = false;
        for (ki, &(gk, nu, ph)) in inp.gk.iter().enumerate() {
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
                if s == C64::ZERO {
                    continue;
                }
                self.has_coupling = true;
                let omega = self.lam[a] - self.lam[b] - C64::real(nu);
                let g = C64::new(0.0, -1.0) * s * ph;
                if omega.abs() * tau.max(0.25) < 0.05 {
                    self.small.push((a as u8, b as u8, ki as u8, g, omega));
                } else {
                    let iw = C64::new(-omega.im, omega.re);
                    self.gp[ki * nn + a * n + b] = g / iw;
                    self.ga[ki * nn + a * n + b] = g;
                }
            }
        }
        self.gp_re.clear();
        self.gp_im.clear();
        self.ga_re.clear();
        self.ga_im.clear();
        for ki in 0..kc {
            for &(a, b) in &self.pairs {
                let g = self.gp[ki * nn + a as usize * n + b as usize];
                self.gp_re.push(g.re);
                self.gp_im.push(g.im);
                let g = self.ga[ki * nn + a as usize * n + b as usize];
                self.ga_re.push(g.re);
                self.ga_im.push(g.im);
            }
        }
        }
        self.last_ph.clear();
        self.last_ph.extend(inp.gk.iter().map(|g| g.2));
        let _ = np;
        let slots = inp.grads.len();
        self.tmp = tmp;
        // 4. y(0) = W x0; amplitudes; the pairs that matter; the cap; the rule
        let ab = |z: C64| z.norm_sqr().sqrt();
        self.y.clear();
        self.y.resize(n, C64::ZERO);
        for &(a, p) in &self.pairs {
            self.y[a as usize] = self.y[a as usize].mul_add(self.w[a as usize * n + p as usize], inp.x0[p as usize]);
        }
        let mut rates = std::mem::take(&mut self.rates);
        let m = {
        self.amp.clear();
        self.amp.extend(self.y.iter().map(|c| ab(*c)));
        for ki in 0..kc {
            for &(a, b) in &self.pairs {
                let g = self.gp[ki * nn + a as usize * n + b as usize];
                if g != C64::ZERO {
                    // |∫ĝe^{iωs}| ≤ 2|ĝ/ω|
                    self.amp[a as usize] += 2.0 * ab(g) * ab(self.y[b as usize]);
                }
            }
        }
        for &(a, b, _, g, _) in &self.small {
            self.amp[a as usize] += ab(g) * tau * ab(self.y[b as usize]);
        }
        for p in 0..n {
            self.amp[p] *= (self.lam[p].im.abs() * tau).exp().max(1.0);
        }
        let blocks = inp.blocks;
        let block_of = &self.block_of;
        let metric = |v: &[C64], a: usize, b: usize| -> f64 { blocks[block_of[a]].iter().fold(C64::ZERO, |s, &r| s.mul_add(v[r * n + a].conj(), v[r * n + b])).norm_sqr().sqrt() };
        let mut scale = 0.0f64;
        self.colnorm.clear();
        for a in 0..n {
            self.colnorm.push(blocks[block_of[a]].iter().map(|&r| ab(self.v[r * n + a])).sum::<f64>());
        }
        self.sig.clear();
        let mut gmax = [0.0f64; 8];
        if reuse {
            gmax = self.gmax;
        } else {
            for gr in &inp.grads {
                for gi in gr {
                    for &(p, q) in &self.pairs {
                        let b = block_of[p as usize];
                        gmax[b] = gmax[b].max(ab(gi[p as usize * n + q as usize]));
                    }
                }
            }
            self.gmax = gmax;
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
        rates.clear();
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            let (ai, bi) = (a as usize, b as usize);
            let ring = if ai != bi { metric(&self.v, ai, bi) * self.amp[ai] * self.amp[bi] / nscale.max(1e-300) } else { 0.0 };
            let big = self.sig[e] > inp.tol * scale;
            if big || ring > inp.tol {
                self.kept.push((a, b));
                rates.push((self.lam[ai] - self.lam[bi]).re.abs());
            } else {
                self.booked += self.sig[e] / scale.max(1e-300);
            }
        }
        let tone = inp.gk.iter().map(|g| g.1.abs()).fold(0.0, larger);
        let decay = 2.0 * (0..n).map(|p| self.lam[p].im.abs()).fold(0.0, larger);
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
        let nr = self.cands.len() - 1;
        let mut try_cap = |c: f64, spread: f64, nf: usize| {
            let kappa = 0.5 * (2.0 * (spread + tone) + tone + decay) * tau;
            let m = if nf > 0 { table.interp_points(kappa) } else { table.gauss_points(kappa) };
            let cost = m as f64 * (40.0 + (kept_len - nf) as f64 * slots as f64) + nf as f64 * (4.0 * (m * m) as f64 + (m * slots) as f64);
            if cost < best_cost {
                best_cost = cost;
                cap = c;
                m_best = m;
            }
        };
        // self.cands: the distinct rates ascending, then ∞; rates above cands[i]: those of the sorted list after it
        let mut sorted = [0.0f64; 64];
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
        m_best
        };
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
        // 5. the phases: E_p = e^{−iλ_p s}, Einv_p = e^{iλ_p s}, H_k = e^{−iν_k s}
        let rows = n + kc;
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
        }
        self.out_re.clear();
        self.out_re.resize(self.ph_re.len(), 0.0);
        self.out_im.clear();
        self.out_im.resize(self.ph_re.len(), 0.0);
        cexp_batch(&self.ph_re, &self.ph_im, &mut self.out_re, &mut self.out_im);
        // 6. walk the nodes
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        self.tmp.clear();
        self.tmp.resize(n, C64::ZERO);
        self.small_prev.clear();
        self.small_prev.resize(self.small.len(), C64::ONE);
        let nfp = self.filon.len();
        self.env.clear();
        self.env.resize(nfp * slots * (nt + 1), C64::ZERO);
        // the walk in the blocks' own order, everything on the stack, real and imaginary parts apart (SoA):
        // states j = boff[b] + r, pairs pi = poff[b] + r·m + c (the order of self.pairs)
        let np = self.pairs.len();
        assert!(n <= 8 && np <= 64 && slots <= 8);
        let nb = inp.blocks.len();
        let (mut perm, mut lpos) = ([0usize; 8], [0usize; 8]);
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
        let (mut vr, mut vi) = ([0.0f64; 64], [0.0f64; 64]);
        let mut keep = [0.0f64; 64];
        let (mut mpr, mut mpi, mut omr, mut omi) = ([0.0f64; 64], [0.0f64; 64], [0.0f64; 64], [0.0f64; 64]);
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
        let mut small_loc = [(0usize, 0usize, 0usize, 0usize, C64::ZERO, C64::ZERO); 32];
        let nsmall = self.small.len();
        assert!(nsmall <= 32, "small entries {nsmall}");
        for (e, &(a, b, ki, g, omega)) in self.small.iter().enumerate() {
            small_loc[e] = (pair_of(a as usize, b as usize), lpos[a as usize], lpos[b as usize], ki as usize, g, omega);
        }
        if self.has_coupling {
            for ki in 0..kc {
                let gr = &self.gp_re[ki * np..(ki + 1) * np];
                let gi = &self.gp_im[ki * np..(ki + 1) * np];
                for ((m_r, m_i), (g_r, g_i)) in mpr[..np].iter_mut().zip(mpi[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                    *m_r += g_r;
                    *m_i += g_i;
                }
            }
        }
        let (mut yr, mut yi) = ([0.0f64; 8], [0.0f64; 8]);
        for j in 0..n {
            yr[j] = self.y[perm[j]].re;
            yi[j] = self.y[perm[j]].im;
        }
        let (mut sr, mut sim) = ([0.0f64; 512], [0.0f64; 512]);
        let mut slot_c = [C64::ZERO; 8];
        let mut filon_loc = [(0usize, 0usize, 0.0f64); 64];
        for (fi, &(a, b)) in self.filon.iter().enumerate() {
            filon_loc[fi] = (lpos[a as usize], lpos[b as usize], self.lam[a as usize].im + self.lam[b as usize].im);
        }
        let norm0: f64 = inp.x0.iter().map(|c| c.norm_sqr()).sum();
        let mut s_prev = 0.0;
        let mut gauss_i = 0usize;
        let (mut er, mut ei, mut ir, mut ii) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
        let (mut hr, mut hi) = ([0.0f64; 32], [0.0f64; 32]);
        let (mut pr, mut pim) = ([0.0f64; 64], [0.0f64; 64]);
        // the second Magnus term on the vector, Ω₂y ≈ (h²/12)(A_b(A_a y) − A_a(A_b y)), A = dM/ds at the gap's ends
        let m2 = self.has_coupling;
        let (mut aar, mut aai, mut abr, mut abi) = ([0.0f64; 64], [0.0f64; 64], [0.0f64; 64], [0.0f64; 64]);
        if m2 {
            for ki in 0..kc {
                let gr = &self.ga_re[ki * np..(ki + 1) * np];
                let gi = &self.ga_im[ki * np..(ki + 1) * np];
                for ((a_r, a_i), (g_r, g_i)) in aar[..np].iter_mut().zip(aai[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                    *a_r += g_r;
                    *a_i += g_i;
                }
            }
            for e in 0..nsmall {
                let (pi, _, _, _, g, _) = small_loc[e];
                aar[pi] += g.re;
                aai[pi] += g.im;
            }
        }
        let (mut zr, mut zi, mut xr, mut xi) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
        let (mut rr, mut ri) = ([0.0f64; 64], [0.0f64; 64]);
        let (mut rot_r, mut rot_i) = ([0.0f64; 64], [0.0f64; 64]);
        let fixn = nb == 2 && ((bsz[0] == 3 && bsz[1] == 5) || (bsz[0] == 5 && bsz[1] == 3));
        let mut emag = [0.0f64; 8];
        let wv = fixn;
        let mut dmap = [0usize; 64];
        let wf = wv && np <= 36 && kc <= 8;
        let mut gpad = [[0.0f64; 320]; 4];
        if wf {
            for ki in 0..kc {
                gpad[0][ki * 40..ki * 40 + np].copy_from_slice(&self.gp_re[ki * np..(ki + 1) * np]);
                gpad[1][ki * 40..ki * 40 + np].copy_from_slice(&self.gp_im[ki * np..(ki + 1) * np]);
                if m2 {
                    gpad[2][ki * 40..ki * 40 + np].copy_from_slice(&self.ga_re[ki * np..(ki + 1) * np]);
                    gpad[3][ki * 40..ki * 40 + np].copy_from_slice(&self.ga_im[ki * np..(ki + 1) * np]);
                }
            }
        }
        let (mut dvr, mut dvi, mut dor, mut doi) = ([0.0f64; 64], [0.0f64; 64], [0.0f64; 64], [0.0f64; 64]);
        let (mut dar, mut dai, mut dbr, mut dbi) = ([0.0f64; 64], [0.0f64; 64], [0.0f64; 64], [0.0f64; 64]);
        if wv {
            for bi in 0..nb {
                let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                for r in 0..m {
                    for c in 0..m {
                        dmap[po + r * m + c] = (so + c) * 8 + so + r;
                    }
                }
            }
            for pi in 0..np {
                dvr[dmap[pi]] = vr[pi];
                dvi[dmap[pi]] = vi[pi];
                dar[dmap[pi]] = aar[pi];
                dai[dmap[pi]] = aai[pi];
            }
        }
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
        self.g_rho.clear();
        self.g_hk.clear();
        self.node_y.clear();
        self.node_m.clear();
        self.node_small.clear();
        let push_node = |me: &mut Kernel, s: f64, ln: f64, yr: &[f64; 8], yi: &[f64; 8], mpr: &[f64; 64], mpi: &[f64; 64]| {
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
        // per node, for the piece after a jump (`remainder`): the gap's Ω₁ (ending at the node), A there, E there
        self.gap_om.clear();
        self.gap_a.clear();
        self.node_e.clear();
        self.gap_om.extend_from_slice(&[0.0f64; 128]);
        self.gap_a.extend_from_slice(&aar[..64]);
        self.gap_a.extend_from_slice(&aai[..64]);
        for _ in 0..n {
            self.node_e.push(C64::ONE);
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
            if self.has_coupling {
                // P = Σ_k H_k·(Ĝ_k ⊘ iω) over the pairs, M = Einv_a·P·E_b, Ω₁ = M − M_prev
                if wf {
                    outer::<false>(nb, &boff, &bsz, &poff, &ir, &ii, &er, &ei, &mut rot_r, &mut rot_i);
                    fused_pma(kc, np, &hr, &hi, &gpad, &rot_r, &rot_i, &mut mpr, &mut mpi, &mut omr, &mut omi, &mut abr, &mut abi, m2);
                } else {
                pr[..np].fill(0.0);
                pim[..np].fill(0.0);
                for ki in 0..kc {
                    let (h_r, h_i) = (hr[ki], hi[ki]);
                    let gr = &self.gp_re[ki * np..(ki + 1) * np];
                    let gi = &self.gp_im[ki * np..(ki + 1) * np];
                    for ((p_r, p_i), (g_r, g_i)) in pr[..np].iter_mut().zip(pim[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                        *p_r += h_r * g_r - h_i * g_i;
                        *p_i += h_r * g_i + h_i * g_r;
                    }
                }
                if fixn {
                    // u = Einv_r E_c once a node (shared by the rotations of M and A), then M, Omega_1 and A elementwise
                    outer::<false>(nb, &boff, &bsz, &poff, &ir, &ii, &er, &ei, &mut rot_r, &mut rot_i);
                    for pi in 0..np.min(64) {
                        let (ur, ui) = (rot_r[pi], rot_i[pi]);
                        let m_r = pr[pi].mul_add(ur, -(pim[pi] * ui));
                        let m_i = pr[pi].mul_add(ui, pim[pi] * ur);
                        omr[pi] = m_r - mpr[pi];
                        omi[pi] = m_i - mpi[pi];
                        mpr[pi] = m_r;
                        mpi[pi] = m_i;
                    }
                }
                for bi in (0..nb).filter(|_| !fixn) {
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
                }
                for si in 0..nsmall {
                    let (pi, la, lb, ki, g, omega) = small_loc[si];
                    let now = C64::new(ir[la], ii[la]) * C64::new(er[lb], ei[lb]) * C64::new(hr[ki], hi[ki]);
                    let iwd = C64::new(-omega.im * dt, omega.re * dt);
                    let mut phi = C64::ONE;
                    let mut term = C64::ONE;
                    for k in 1..8 {
                        term = term * iwd.scale(1.0 / (k + 1) as f64);
                        phi += term;
                    }
                    let add = g * self.small_prev[si] * phi.scale(dt);
                    omr[pi] += add.re;
                    omi[pi] += add.im;
                    self.small_prev[si] = now;
                }
                if wv {
                    for pi in 0..np {
                        dor[dmap[pi]] = omr[pi];
                        doi[dmap[pi]] = omi[pi];
                    }
                }
                let (mut w2r, mut w2i) = ([0.0f64; 8], [0.0f64; 8]);
                if m2 && !wf {
                    abr[..np].fill(0.0);
                    abi[..np].fill(0.0);
                    for ki in 0..kc {
                        let (h_r, h_i) = (hr[ki], hi[ki]);
                        let gr = &self.ga_re[ki * np..(ki + 1) * np];
                        let gi = &self.ga_im[ki * np..(ki + 1) * np];
                        for ((a_r, a_i), (g_r, g_i)) in abr[..np].iter_mut().zip(abi[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                            *a_r += h_r * g_r - h_i * g_i;
                            *a_i += h_r * g_i + h_i * g_r;
                        }
                    }
                    if fixn {
                        for pi in 0..np.min(64) {
                            let (ur, ui, q_r, q_i) = (rot_r[pi], rot_i[pi], abr[pi], abi[pi]);
                            abr[pi] = q_r.mul_add(ur, -(q_i * ui));
                            abi[pi] = q_r.mul_add(ui, q_i * ur);
                        }
                    }
                    for bi in (0..nb).filter(|_| !fixn) {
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
                }
                if m2 {
                    for e in 0..nsmall {
                        let (pi, la, lb, ki, g, _) = small_loc[e];
                        let now = g * C64::new(ir[la], ii[la]) * C64::new(er[lb], ei[lb]) * C64::new(hr[ki], hi[ki]);
                        abr[pi] += now.re;
                        abi[pi] += now.im;
                    }
                    let f = dt * dt / 12.0;
                    if wv {
                        for pi in 0..np {
                            dbr[dmap[pi]] = abr[pi];
                            dbi[dmap[pi]] = abi[pi];
                        }
                        let (mut u1r, mut u1i, mut u2r, mut u2i) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
                        let (mut v1r, mut v1i, mut v2r, mut v2i) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
                        dmv8(&dar, &dai, &yr, &yi, &mut u1r, &mut u1i);
                        dmv8(&dbr, &dbi, &yr, &yi, &mut v1r, &mut v1i);
                        dmv8(&dbr, &dbi, &u1r, &u1i, &mut u2r, &mut u2i);
                        dmv8(&dar, &dai, &v1r, &v1i, &mut v2r, &mut v2i);
                        for j in 0..8 {
                            w2r[j] = f * (u2r[j] - v2r[j]);
                            w2i[j] = f * (u2i[j] - v2i[j]);
                        }
                        dar = dbr;
                        dai = dbi;
                    } else {
                        let (mut u1r, mut u1i, mut u2r, mut u2i) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
                        let (mut v1r, mut v1i, mut v2r, mut v2i) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
                        bmv(nb, &boff, &bsz, &poff, &aar, &aai, &yr, &yi, &mut u1r, &mut u1i);
                        bmv(nb, &boff, &bsz, &poff, &abr, &abi, &u1r, &u1i, &mut u2r, &mut u2i);
                        bmv(nb, &boff, &bsz, &poff, &abr, &abi, &yr, &yi, &mut v1r, &mut v1i);
                        bmv(nb, &boff, &bsz, &poff, &aar, &aai, &v1r, &v1i, &mut v2r, &mut v2i);
                        for j in 0..n {
                            w2r[j] = f * (u2r[j] - v2r[j]);
                            w2i[j] = f * (u2i[j] - v2i[j]);
                        }
                    }
                    aar = abr;
                    aai = abi;
                }
                // y ← (1 + Ω + Ω²/2 + Ω³/6) y, block-dense
                let ynorm2: f64 = (0..n).map(|j| yr[j] * yr[j] + yi[j] * yi[j]).sum();
                let (mut tr, mut tim) = (yr, yi);
                for order in 1..=TAYLOR {
                    let f = 1.0 / order as f64;
                    let (mut ur, mut ui) = ([0.0f64; 8], [0.0f64; 8]);
                    if wv {
                        dmv8(&dor, &doi, &tr, &tim, &mut ur, &mut ui);
                    } else {
                        bmv(nb, &boff, &bsz, &poff, &omr, &omi, &tr, &tim, &mut ur, &mut ui);
                    }
                    for j in 0..8 {
                        tr[j] = ur[j] * f;
                        tim[j] = ui[j] * f;
                        yr[j] += tr[j];
                        yi[j] += tim[j];
                    }
                }
                if m2 {
                    let w2: f64 = (0..n).map(|j| w2r[j] * w2r[j] + w2i[j] * w2i[j]).sum();
                    let r2 = (w2 / ynorm2).sqrt();
                    // the gap's rests booked: the embedded pair ‖Ω₂y‖ and the Taylor rest
                    let on = (0..np).map(|e| omr[e] * omr[e] + omi[e] * omi[e]).sum::<f64>().sqrt();
                    let (lo, hi) = self.lam.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), c| (l.min(c.im), h.max(c.im)));
                    self.walk_err += ((hi - lo) * inp.tau).exp() * (r2 + on.powi(4) / 24.0 * on.exp());
                    for j in 0..n {
                        yr[j] += w2r[j];
                        yi[j] += w2i[j];
                    }
                }
            }
            s_prev = s;
            // z = E∘y, x = V z, ‖x‖²
            for j in 0..n {
                zr[j] = er[j] * yr[j] - ei[j] * yi[j];
                zi[j] = er[j] * yi[j] + ei[j] * yr[j];
            }
            if wv {
                dmv8(&dvr, &dvi, &zr, &zi, &mut xr, &mut xi);
            } else {
                bmv(nb, &boff, &bsz, &poff, &vr, &vi, &zr, &zi, &mut xr, &mut xi);
            }
            let nrm: f64 = (0..n).map(|j| xr[j] * xr[j] + xi[j] * xi[j]).sum();
            let lnv = (nrm / norm0).ln();
            push_node(self, s, lnv, &yr, &yi, &mpr, &mpi);
            if self.has_coupling {
                self.gap_om.extend_from_slice(&omr[..64]);
                self.gap_om.extend_from_slice(&omi[..64]);
            } else {
                self.gap_om.extend_from_slice(&[0.0f64; 128]);
            }
            self.gap_a.extend_from_slice(&aar[..64]);
            self.gap_a.extend_from_slice(&aai[..64]);
            for j in 0..n {
                self.node_e.push(C64::new(er[j], ei[j]));
            }
            let wt = self.weights[ti];
            if nfp > 0 {
                for j in 0..n {
                    emag[j] = (er[j] * er[j] + ei[j] * ei[j]).sqrt();
                }
            }
            if wt > 0.0 {
                // ρ̂ = w·z z†/‖x‖² on the kept pairs, then every slot's sum gets H_k P_k ρ̂
                let f = wt / nrm;
                if fixn {
                    outer::<true>(nb, &boff, &bsz, &poff, &zr, &zi, &zr, &zi, &mut rr, &mut ri);
                    for pi in 0..np.min(64) {
                        let k = keep[pi] * f;
                        rr[pi] *= k;
                        ri[pi] *= k;
                    }
                }
                for bi in (0..nb).filter(|_| !fixn) {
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
                    let hk = if si == 0 { C64::ONE } else { C64::new(hr[si - 1], hi[si - 1]) * inp.gk[si - 1].2 };
                    slot_c[si] = hk;
                    let (cr, ci) = (hk.re, hk.im);
                    let (acc_r, acc_i) = (&mut sr[si * 64..si * 64 + np], &mut sim[si * 64..si * 64 + np]);
                    for ((s_r, s_i), (r_r, r_i)) in acc_r.iter_mut().zip(acc_i.iter_mut()).zip(rr[..np].iter().zip(&ri[..np])) {
                        *s_r += cr * r_r - ci * r_i;
                        *s_i += cr * r_i + ci * r_r;
                    }
                }
                // the Filon pairs' envelope at this node: e^{(Im λ_a + Im λ_b)s} y_a y_b* H_k P_k / ‖x‖²
                for fi in 0..nfp {
                    let (la, lb, dsum) = filon_loc[fi];
                    let _ = dsum;
                    let e = C64::new(yr[la], yi[la]) * C64::new(yr[lb], -yi[lb]) * (emag[la] * emag[lb] / nrm);
                    for si in 0..slots {
                        self.env[(fi * slots + si) * (nt + 1) + gauss_i] = e * slot_c[si];
                    }
                }
                // kept for the piece before a jump (`prefix_sums`): ρ̂ without the weight, and the slots' factors
                let iw = 1.0 / wt;
                self.g_rho.extend(rr[..np].iter().map(|v| v * iw));
                self.g_rho.extend(ri[..np].iter().map(|v| v * iw));
                self.g_hk.extend_from_slice(&slot_c[..slots]);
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
        }
        for j in 0..n {
            self.y[perm[j]] = C64::new(yr[j], yi[j]);
        }
        for si in 0..slots {
            let sm = &mut self.sums[si * nn..(si + 1) * nn];
            for (pi, &(a, b)) in self.pairs.iter().enumerate() {
                sm[a as usize * n + b as usize] = C64::new(sr[si * 64 + pi], sim[si * 64 + pi]);
            }
        }
        // 7. the Filon pairs: Ŝ_ab = (τ/2)e^{−iΔτ/2}Σ_i pw_i(−Δτ/2)·g_i, Δ = Re(λ_a − λ_b)
        if nfp > 0 {
            if self.leg_m != m {
                LEG_CACHE.with(|c| {
                    let c = c.borrow();
                    if let Some((_, t)) = c.iter().find(|(mm, _)| *mm == m) {
                        self.leg.clear();
                        self.leg.extend_from_slice(t);
                        self.leg_m = m;
                    }
                });
            }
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
                LEG_CACHE.with(|c| c.borrow_mut().push((m, self.leg.clone())));
            }
            let mut pwall = std::mem::take(&mut self.pwall);
            pwall.clear();
            pwall.resize(nfp * m, C64::ZERO);
            let mut done = [usize::MAX; 64];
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
                for si in 0..slots {
                    let env = &self.env[(fi * slots + si) * (nt + 1)..];
                    let mut acc = C64::ZERO;
                    for i in 0..m {
                        acc = acc.mul_add(pw[i], env[i]);
                    }
                    self.sums[si * nn + a * n + b] += shift * acc;
                }
            }
            self.pwall = pwall;
        }
        // 8. the kick
        self.kick_from_sums(inp, slots);
        self.rates = rates;
    }
}

/// |re| + |im|: the 1-norm the deflation tests use.
trait Abs1 {
    fn a1(self) -> f64;
}
impl Abs1 for C64 {
    #[inline]
    fn a1(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
}

/// The eigen-decomposition of one small block (m ≤ 8), row by row in `a` (its centre already removed), with
/// everything on the stack: Householder to Hessenberg, the shifted QR sweeps to the Schur form T = Q†AQ (the same
/// steps as `motion_core::eig_in`), T's right eigenvectors X (unit upper triangular, back substitution) and, in
/// place of V's LU inverse, X⁻¹ by a second back substitution (no pivots, no divisions: X has a unit diagonal):
/// V = Q·X·N (columns of unit 2-norm), W = V⁻¹ = N⁻¹·X⁻¹·Q†. Values, V and W row by row, stride m.
pub(crate) fn eig_small(a: &[C64], m: usize, vals: &mut [C64], right: &mut [C64], left: &mut [C64]) -> Result<(), ()> {
    let n = m;
    let (mut h, mut q) = eig_hess(a, n);
    if n > 1 {
        let mut st = (n - 1, 0usize, 0usize);
        while !eig_sweep(&mut h, &mut q, n, &mut st)? {}
    }
    eig_post(&h, &q, n, vals, right, left)
}

#[inline(always)]
pub(crate) fn eig_hess(a: &[C64], n: usize) -> ([C64; 64], [C64; 64]) {
    let mut h = [C64::ZERO; 64];
    let mut q = [C64::ZERO; 64]; // column by column
    h[..n * n].copy_from_slice(&a[..n * n]);
    for k in 0..n {
        q[k * n + k] = C64::ONE;
    }
    // Hessenberg
    let mut v = [C64::ZERO; 8];
    let mut s = [C64::ZERO; 8];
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
    (h, q)
}

/// One deflation search and, while the active part is not split off, one QR sweep; `st` = (i, its, total). Ok(true)
/// when the whole matrix is triangular.
#[inline(always)]
pub(crate) fn eig_sweep(h: &mut [C64; 64], q: &mut [C64; 64], n: usize, st: &mut (usize, usize, usize)) -> Result<bool, ()> {
    const ULP: f64 = f64::EPSILON;
    // Schur
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    let most = 30 * n;
    let (mut i, mut its, mut total) = *st;
    if i == 0 {
        return Ok(true);
    }
    // the principal square root (one root, one division)
    let fast_root = |z: C64| -> C64 {
        if z.re == 0.0 && z.im == 0.0 {
            return C64::ZERO;
        }
        let t = (0.5 * (z.re.abs() + z.norm_sqr().sqrt())).sqrt();
        if z.re >= 0.0 {
            C64::new(t, z.im / (2.0 * t))
        } else {
            C64::new(z.im.abs() / (2.0 * t), t.copysign(z.im))
        }
    };
    {
            let mut l = 0;
            // the split searched at every subdiagonal of the active part (the last two only leave an interior
            // negligible subdiagonal unseen: S2's blocks did not converge in 30n sweeps)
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
                *st = (i, its, total);
                return Ok(i == 0);
            }
            total += 1;
            its += 1;
            if total > most {
                return Err(());
            }
            let at = |h: &[C64; 64], r: usize, c: usize| h[r * n + c];
            let mu = if its % 20 == 0 {
                at(&h, i, i) + C64::real(0.75 * at(&h, i, i - 1).a1())
            } else if its % 10 == 0 {
                at(&h, l, l) + C64::real(0.75 * at(&h, l + 1, l).a1())
            } else {
                let t = at(&h, i, i);
                let u = fast_root(at(&h, i - 1, i) * at(&h, i, i - 1));
                let su = u.a1();
                if su == 0.0 {
                    t
                } else {
                    let x = (at(&h, i - 1, i - 1) - t).scale(0.5);
                    let sx = x.a1();
                    let mut y = fast_root(x * x + u * u);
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
                    let (x2, y2) = (x.norm_sqr(), y.norm_sqr());
                    if x2 == 0.0 {
                        (0.0, y.conj().scale(1.0 / y2.sqrt()))
                    } else {
                        let t = 1.0 / (x2 * (x2 + y2)).sqrt();
                        (x2 * t, (x * y.conj()).scale(t))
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
    *st = (i, its, total);
    Ok(i == 0)
}

#[inline(always)]
pub(crate) fn eig_post(h: &[C64; 64], q: &[C64; 64], n: usize, vals: &mut [C64], right: &mut [C64], left: &mut [C64]) -> Result<(), ()> {
    const ULP: f64 = f64::EPSILON;
    let small = f64::MIN_POSITIVE * (n as f64 / ULP);
    for k in 0..n {
        vals[k] = h[k * n + k];
    }
    // X (unit upper triangular, column k: T x = λ_k x), its inverse Y, V = Q X N, W = N⁻¹ Y Q†
    let mut xm = [C64::ZERO; 64];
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
    let mut ym = [C64::ZERO; 64];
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

thread_local! {
    /// A kernel failure of this thread's current step (the first one kept), taken by the step (`Step::attempt`) and
    /// reported as the step's failure: never a panic, never a silent fallback.
    static KERNEL_FAILURE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}
pub(crate) fn kernel_failed(why: String) {
    KERNEL_FAILURE.with(|c| {
        let mut f = c.borrow_mut();
        if f.is_none() {
            *f = Some(why);
        }
    });
}
pub(crate) fn take_kernel_failure() -> Option<String> {
    KERNEL_FAILURE.with(|c| c.borrow_mut().take())
}

/// The walk's layout kept for the partial-gap evaluations of the jump search (`Kernel::ln_norm_at`).
#[derive(Clone, Copy)]
pub(crate) struct Lay {
    pub perm: [usize; 8],
    pub boff: [usize; 4],
    pub bsz: [usize; 4],
    pub poff: [usize; 4],
    pub nb: usize,
    pub np: usize,
    pub vr: [f64; 64],
    pub vi: [f64; 64],
    pub small: [(usize, usize, usize, usize, C64, C64); 32],
    pub nsmall: usize,
}

impl Default for Lay {
    fn default() -> Lay {
        Lay { perm: [0; 8], boff: [0; 4], bsz: [0; 4], poff: [0; 4], nb: 0, np: 0, vr: [0.0; 64], vi: [0.0; 64], small: [(0, 0, 0, 0, C64::ZERO, C64::ZERO); 32], nsmall: 0 }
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
        let (mut pre, mut pim_) = ([0.0f64; 40], [0.0f64; 40]);
        for p in 0..n {
            pre[p] = self.lam[l.perm[p]].im * s;
            pim_[p] = -self.lam[l.perm[p]].re * s;
        }
        for k in 0..kc {
            pre[n + k] = 0.0;
            pim_[n + k] = -inp.gk[k].1 * s;
        }
        let (mut ore, mut oim) = ([0.0f64; 40], [0.0f64; 40]);
        cexp_batch(&pre[..n + kc], &pim_[..n + kc], &mut ore[..n + kc], &mut oim[..n + kc]);
        let (er, ei) = (&ore[..n], &oim[..n]);
        let (mut ir, mut ii) = ([0.0f64; 8], [0.0f64; 8]);
        for j in 0..n {
            let m2 = 1.0 / (er[j] * er[j] + ei[j] * ei[j]);
            ir[j] = er[j] * m2;
            ii[j] = -ei[j] * m2;
        }
        let si0 = self.node_s[i];
        let dt = s - si0;
        let ys = &self.node_y[i * 16..i * 16 + 16];
        let (mut yr, mut yi) = ([0.0f64; 8], [0.0f64; 8]);
        yr[..n].copy_from_slice(&ys[..n]);
        yi[..n].copy_from_slice(&ys[8..8 + n]);
        // at a stored node (dt = 0) the gap's Ω is zero: no Magnus part
        if self.has_coupling && dt != 0.0 {
            // M(s_i), stored
            let mprev: &[f64] = &self.node_m[i * 128..i * 128 + 128];
            let (mut pr, mut pim) = ([0.0f64; 64], [0.0f64; 64]);
            for k in 0..kc {
                let (h_r, h_i) = (ore[n + k], oim[n + k]);
                let gr = &self.gp_re[k * np..(k + 1) * np];
                let gi = &self.gp_im[k * np..(k + 1) * np];
                for ((p_r, p_i), (g_r, g_i)) in pr[..np].iter_mut().zip(pim[..np].iter_mut()).zip(gr.iter().zip(gi)) {
                    *p_r += h_r * g_r - h_i * g_i;
                    *p_i += h_r * g_i + h_i * g_r;
                }
            }
            let (mut omr, mut omi) = ([0.0f64; 64], [0.0f64; 64]);
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                for r in 0..m {
                    let (a_r, a_i) = (ir[so + r], ii[so + r]);
                    for c in 0..m {
                        let pi = po + r * m + c;
                        let (b_r, b_i) = (er[so + c], ei[so + c]);
                        let (ur, ui) = (a_r * b_r - a_i * b_i, a_r * b_i + a_i * b_r);
                        omr[pi] = pr[pi] * ur - pim[pi] * ui - mprev[pi];
                        omi[pi] = pr[pi] * ui + pim[pi] * ur - mprev[64 + pi];
                    }
                }
            }
            for si in 0..l.nsmall {
                let (pi, _la, _lb, _ki, g, omega) = l.small[si];
                let iwd = C64::new(-omega.im * dt, omega.re * dt);
                let mut phi = C64::ONE;
                let mut term = C64::ONE;
                for k in 1..8 {
                    term = term * iwd.scale(1.0 / (k + 1) as f64);
                    phi += term;
                }
                let add = g * self.node_small[i * l.nsmall + si] * phi.scale(dt);
                omr[pi] += add.re;
                omi[pi] += add.im;
            }
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                let (mut tr, mut tim) = ([0.0f64; 8], [0.0f64; 8]);
                tr[..m].copy_from_slice(&yr[so..so + m]);
                tim[..m].copy_from_slice(&yi[so..so + m]);
                for order in 1..=TAYLOR {
                    let f = 1.0 / order as f64;
                    let (mut ur, mut ui) = ([0.0f64; 8], [0.0f64; 8]);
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
        let mut nrm = 0.0;
        let (mut zr, mut zi) = ([0.0f64; 8], [0.0f64; 8]);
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

impl Kernel {
    /// The kick on the sums as they stand: S_lab = V Ŝ V† per slot (S_lab[q][p] = Σ x_q x_p*), −Σ Re Σ_pq
    /// ∂G[p][q]·S_lab[q][p].
    fn kick_from_sums(&mut self, inp: &StepIn, slots: usize) {
        let n = inp.n;
        let nn = n * n;
        self.slab.clear();
        self.slab.resize(nn, C64::ZERO);
        self.kick = [0.0; 3];
        let mut t2 = std::mem::take(&mut self.om);
        t2.clear();
        t2.resize(nn, C64::ZERO);
        for si in 0..slots {
            let sm = &self.sums[si * nn..(si + 1) * nn];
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
    }
}

impl Kernel {
    /// The sums over [0, s*] from the step's own Gauss nodes (no second walk): the Lagrange weights' integrals
    /// W_i(u) = (τ/2)·w_i Σ_{l<m} ((2l + 1)/2)·P_l(t_i)·∫_{−1}^{u} P_l, ∫_{−1}^{u} P_0 = u + 1 and
    /// ∫_{−1}^{u} P_l = (P_{l+1}(u) − P_{l−1}(u))/(2l + 1), u = 2s*/τ − 1; then the kick. Only without Filon pairs
    /// (their partial weights are not done); returns false then.
    pub fn prefix_sums(&mut self, inp: &StepIn, sstar: f64) -> bool {
        if !self.filon.is_empty() {
            return false;
        }
        let n = inp.n;
        let nn = n * n;
        let np = self.pairs.len();
        let slots = inp.grads.len();
        let m = self.points;
        let rule = crate::quadrature::rule(m);
        let tau = inp.tau;
        let u = 2.0 * sstar / tau - 1.0;
        let leg = |x: f64, out: &mut Vec<f64>, upto: usize| {
            out.clear();
            let (mut p0, mut p1) = (1.0f64, x);
            out.push(p0);
            if upto > 0 {
                out.push(p1);
            }
            for l in 1..upto {
                let p2 = ((2 * l + 1) as f64 * x * p1 - l as f64 * p0) / (l + 1) as f64;
                p0 = p1;
                p1 = p2;
                out.push(p2);
            }
        };
        let mut pu = Vec::new();
        leg(u, &mut pu, m);
        let mut il = vec![0.0f64; m];
        il[0] = u + 1.0;
        for l in 1..m {
            il[l] = (pu[l + 1] - pu[l - 1]) / (2 * l + 1) as f64;
        }
        let mut pt = Vec::new();
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        for i in 0..m {
            leg(rule.nodes[i], &mut pt, m);
            let mut wsum = 0.0;
            for l in 0..m {
                wsum += 0.5 * (2 * l + 1) as f64 * pt[l] * il[l];
            }
            let wi = 0.5 * tau * rule.weights[i] * wsum;
            let rho = &self.g_rho[i * 2 * np..(i + 1) * 2 * np];
            for si in 0..slots {
                let c = self.g_hk[i * slots + si].scale(wi);
                for (pi, &(a, b)) in self.pairs.iter().enumerate() {
                    let r = C64::new(rho[pi], rho[np + pi]);
                    self.sums[si * nn + a as usize * n + b as usize] += c * r;
                }
            }
        }
        self.kick_from_sums(inp, slots);
        true
    }

}

impl Kernel {
    /// The piece after a jump at s* from the walk's own gaps, on the stack: the state-independent
    /// Ω₁ and A of every gap carry y_new from s* to every later node and back to every earlier one (the partial gaps
    /// at s* with their own Ω₂ from A(s*)); Ω₂ from the gap's start state as the walk does; the force over [s*, τ] by
    /// the walk's Gauss nodes with W_i(1) − W_i(u*) (an interpolation: needs interp-level nodes for the kernel's
    /// accuracy); the law ln(N(τ)/N(s*)); x at τ/2 and τ. None with Filon pairs or more than 64 rule points.
    pub fn remainder(&mut self, inp: &StepIn, sstar: f64, x_new: &[C64]) -> Option<()> {
        if !self.filon.is_empty() || self.points > 64 {
            return None;
        }
        let tau = inp.tau;
        let n = inp.n;
        let nn = n * n;
        let kc = inp.gk.len();
        let slots = inp.grads.len();
        let l = self.lay;
        let np = l.np;
        let nodes = self.node_s.len();
        if nodes > 72 || slots > 8 {
            return None;
        }
        let k = self.node_s.partition_point(|&t| t <= sstar).max(1) - 1;
        let (mut pre, mut pim_) = ([0.0f64; 40], [0.0f64; 40]);
        for p in 0..n {
            pre[p] = self.lam[l.perm[p]].im * sstar;
            pim_[p] = -self.lam[l.perm[p]].re * sstar;
        }
        for q in 0..kc {
            pim_[n + q] = -inp.gk[q].1 * sstar;
        }
        let (mut ore, mut oim) = ([0.0f64; 40], [0.0f64; 40]);
        cexp_batch(&pre[..n + kc], &pim_[..n + kc], &mut ore[..n + kc], &mut oim[..n + kc]);
        let (mut ir, mut ii) = ([0.0f64; 8], [0.0f64; 8]);
        for j in 0..n {
            let m2 = 1.0 / (ore[j] * ore[j] + oim[j] * oim[j]);
            ir[j] = ore[j] * m2;
            ii[j] = -oim[j] * m2;
        }
        let m2on = self.has_coupling;
        let (mut oksr, mut oksi) = ([0.0f64; 64], [0.0f64; 64]);
        let (mut asr, mut asi) = ([0.0f64; 64], [0.0f64; 64]);
        if self.has_coupling {
            let mk = &self.node_m[k * 128..k * 128 + 128];
            let (mut pr, mut pim) = ([0.0f64; 64], [0.0f64; 64]);
            for q in 0..kc {
                let (h_r, h_i) = (ore[n + q], oim[n + q]);
                for e in 0..np {
                    let (g_r, g_i) = (self.gp_re[q * np + e], self.gp_im[q * np + e]);
                    pr[e] += h_r * g_r - h_i * g_i;
                    pim[e] += h_r * g_i + h_i * g_r;
                    if m2on {
                        let (g_r, g_i) = (self.ga_re[q * np + e], self.ga_im[q * np + e]);
                        asr[e] += h_r * g_r - h_i * g_i;
                        asi[e] += h_r * g_i + h_i * g_r;
                    }
                }
            }
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                for r in 0..m {
                    let (a_r, a_i) = (ir[so + r], ii[so + r]);
                    for c in 0..m {
                        let pi = po + r * m + c;
                        let (b_r, b_i) = (ore[so + c], oim[so + c]);
                        let (ur, ui) = (a_r * b_r - a_i * b_i, a_r * b_i + a_i * b_r);
                        oksr[pi] = pr[pi] * ur - pim[pi] * ui - mk[pi];
                        oksi[pi] = pr[pi] * ui + pim[pi] * ur - mk[64 + pi];
                        if m2on {
                            let (q_r, q_i) = (asr[pi], asi[pi]);
                            asr[pi] = q_r * ur - q_i * ui;
                            asi[pi] = q_r * ui + q_i * ur;
                        }
                    }
                }
            }
            let dt = sstar - self.node_s[k];
            for si in 0..l.nsmall {
                let (pi, la, lb, ki, g, omega) = l.small[si];
                let iwd = C64::new(-omega.im * dt, omega.re * dt);
                let (mut phi, mut term) = (C64::ONE, C64::ONE);
                for kk in 1..8 {
                    term = term * iwd.scale(1.0 / (kk + 1) as f64);
                    phi += term;
                }
                let add = g * self.node_small[k * l.nsmall + si] * phi.scale(dt);
                oksr[pi] += add.re;
                oksi[pi] += add.im;
                if m2on {
                    let now = g * C64::new(ir[la], ii[la]) * C64::new(ore[lb], oim[lb]) * C64::new(ore[n + ki], oim[n + ki]);
                    asr[pi] += now.re;
                    asi[pi] += now.im;
                }
            }
        }
        // block mat-vec on the stack
        let fix = true;
        let mv = |xr_: &[f64], xi_: &[f64], vr_: &[f64; 8], vi_: &[f64; 8], out_r: &mut [f64; 8], out_i: &mut [f64; 8]| {
            if fix {
                let (xa, xb): (&[f64; 64], &[f64; 64]) = (xr_[..64].try_into().unwrap(), xi_[..64].try_into().unwrap());
                bmv(l.nb, &l.boff, &l.bsz, &l.poff, xa, xb, vr_, vi_, out_r, out_i);
                return;
            }
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                for r in 0..m {
                    let (mut accr, mut acci) = (0.0, 0.0);
                    for c in 0..m {
                        let pi = po + r * m + c;
                        accr += xr_[pi] * vr_[so + c] - xi_[pi] * vi_[so + c];
                        acci += xr_[pi] * vi_[so + c] + xi_[pi] * vr_[so + c];
                    }
                    out_r[so + r] = accr;
                    out_i[so + r] = acci;
                }
            }
        };
        // one gap: y ← (1 + sΩ + Ω²/2 + sΩ³/6)y + sΩ₂y, Ω₂y = (h²/12)(A_b(A_a y) − A_a(A_b y)) from the start y
        let rem_acc = std::cell::Cell::new(0.0f64);
        let advance = |yr: &mut [f64; 8], yi: &mut [f64; 8], omr: &[f64], omi: &[f64], sign: f64, a: Option<(&[f64], &[f64], &[f64], &[f64], f64)>| {
            let y2 = (0..n).map(|j| yr[j] * yr[j] + yi[j] * yi[j]).sum::<f64>().max(1e-300);
            let (mut w2r, mut w2i) = ([0.0f64; 8], [0.0f64; 8]);
            let mut with2 = false;
            if let Some((aar, aai, abr, abi, h)) = a {
                if m2on {
                    with2 = true;
                    let f = sign * h * h / 12.0;
                    let (mut u1r, mut u1i, mut u2r, mut u2i) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
                    mv(aar, aai, yr, yi, &mut u1r, &mut u1i);
                    mv(abr, abi, &u1r, &u1i, &mut u2r, &mut u2i);
                    let (mut v1r, mut v1i, mut v2r, mut v2i) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
                    mv(abr, abi, yr, yi, &mut v1r, &mut v1i);
                    mv(aar, aai, &v1r, &v1i, &mut v2r, &mut v2i);
                    for j in 0..n {
                        w2r[j] = f * (u2r[j] - v2r[j]);
                        w2i[j] = f * (u2i[j] - v2i[j]);
                    }
                }
            }
            let (mut tr, mut ti) = (*yr, *yi);
            for order in 1..=TAYLOR {
                let f = sign / order as f64;
                let (mut ur, mut ui) = ([0.0f64; 8], [0.0f64; 8]);
                mv(omr, omi, &tr, &ti, &mut ur, &mut ui);
                for j in 0..n {
                    tr[j] = ur[j] * f;
                    ti[j] = ui[j] * f;
                    yr[j] += tr[j];
                    yi[j] += ti[j];
                }
            }
            if with2 {
                for j in 0..n {
                    yr[j] += w2r[j];
                    yi[j] += w2i[j];
                }
            }
            // this gap's rests, as the walk books them
            let w2 = (0..n).map(|j| w2r[j] * w2r[j] + w2i[j] * w2i[j]).sum::<f64>();
            let on = omr.iter().zip(omi).map(|(a, b)| a * a + b * b).sum::<f64>().sqrt();
            rem_acc.set(rem_acc.get() + (w2 / y2).sqrt() + on.powi(4) / 24.0 * on.exp());
        };
        // y_new(s*) = E(s*)⁻¹ ∘ W x_new (local order)
        let (mut ysr, mut ysi) = ([0.0f64; 8], [0.0f64; 8]);
        for bi in 0..l.nb {
            let (so, m) = (l.boff[bi], l.bsz[bi]);
            for r in 0..m {
                let a = l.perm[so + r];
                let mut acc = C64::ZERO;
                for c in 0..m {
                    let p = l.perm[so + c];
                    acc = acc.mul_add(self.w[a * n + p], x_new[p]);
                }
                let y = acc * C64::new(ir[so + r], ii[so + r]);
                ysr[so + r] = y.re;
                ysi[so + r] = y.im;
            }
        }
        let gom = |i: usize| -> (&[f64], &[f64]) { (&self.gap_om[i * 128..i * 128 + 64], &self.gap_om[i * 128 + 64..i * 128 + 128]) };
        let gaa = |i: usize| -> (&[f64], &[f64]) { (&self.gap_a[i * 128..i * 128 + 64], &self.gap_a[i * 128 + 64..i * 128 + 128]) };
        let mut ynode = [[0.0f64; 16]; 72];
        let put = |yn: &mut [[f64; 16]; 72], i: usize, yr: &[f64; 8], yi: &[f64; 8]| {
            yn[i][..8].copy_from_slice(yr);
            yn[i][8..].copy_from_slice(yi);
        };
        if k + 1 < nodes {
            let (g_r, g_i) = gom(k + 1);
            let (mut ofr, mut ofi) = ([0.0f64; 64], [0.0f64; 64]);
            for e in 0..np {
                ofr[e] = g_r[e] - oksr[e];
                ofi[e] = g_i[e] - oksi[e];
            }
            let (mut yr, mut yi) = (ysr, ysi);
            let (b_r, b_i) = gaa(k + 1);
            advance(&mut yr, &mut yi, &ofr, &ofi, 1.0, Some((&asr, &asi, b_r, b_i, self.node_s[k + 1] - sstar)));
            put(&mut ynode, k + 1, &yr, &yi);
            for i in k + 2..nodes {
                let (g_r, g_i) = gom(i);
                let ((a_r, a_i), (b_r, b_i)) = (gaa(i - 1), gaa(i));
                advance(&mut yr, &mut yi, g_r, g_i, 1.0, Some((a_r, a_i, b_r, b_i, self.node_s[i] - self.node_s[i - 1])));
                put(&mut ynode, i, &yr, &yi);
            }
        }
        {
            let (mut yr, mut yi) = (ysr, ysi);
            let (a_r, a_i) = gaa(k);
            advance(&mut yr, &mut yi, &oksr, &oksi, -1.0, Some((a_r, a_i, &asr, &asi, sstar - self.node_s[k])));
            put(&mut ynode, k, &yr, &yi);
            for i in (1..=k).rev() {
                let (g_r, g_i) = gom(i);
                let ((a_r, a_i), (b_r, b_i)) = (gaa(i - 1), gaa(i));
                advance(&mut yr, &mut yi, g_r, g_i, -1.0, Some((a_r, a_i, b_r, b_i, self.node_s[i] - self.node_s[i - 1])));
                put(&mut ynode, i - 1, &yr, &yi);
            }
        }
        let xs = |yr: &[f64], yi: &[f64], er: &[f64; 8], ei: &[f64; 8], zr: &mut [f64; 8], zi: &mut [f64; 8], xr: &mut [f64; 8], xi: &mut [f64; 8]| -> f64 {
            for j in 0..n {
                zr[j] = er[j] * yr[j] - ei[j] * yi[j];
                zi[j] = er[j] * yi[j] + ei[j] * yr[j];
            }
            let mut nr = 0.0;
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                for r in 0..m {
                    let (mut accr, mut acci) = (0.0, 0.0);
                    for c in 0..m {
                        let pi = po + r * m + c;
                        accr += l.vr[pi] * zr[so + c] - l.vi[pi] * zi[so + c];
                        acci += l.vr[pi] * zi[so + c] + l.vi[pi] * zr[so + c];
                    }
                    xr[so + r] = accr;
                    xi[so + r] = acci;
                    nr += accr * accr + acci * acci;
                }
            }
            nr
        };
        let (mut zr, mut zi, mut xr, mut xi) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
        let (mut esr, mut esi) = ([0.0f64; 8], [0.0f64; 8]);
        esr[..n].copy_from_slice(&ore[..n]);
        esi[..n].copy_from_slice(&oim[..n]);
        let ns = xs(&ysr, &ysi, &esr, &esi, &mut zr, &mut zi, &mut xr, &mut xi);
        // W_i(1) − W_i(u*) for the m Gauss nodes
        let m = self.points;
        let rule = crate::quadrature::rule(m);
        let u = 2.0 * sstar / tau - 1.0;
        let mut pu = [0.0f64; 80];
        {
            let (mut p0, mut p1) = (1.0f64, u);
            pu[0] = 1.0;
            pu[1] = u;
            for ll in 1..m {
                let p2 = ((2 * ll + 1) as f64 * u * p1 - ll as f64 * p0) / (ll + 1) as f64;
                p0 = p1;
                p1 = p2;
                pu[ll + 1] = p2;
            }
        }
        let mut il = [0.0f64; 80];
        il[0] = u + 1.0;
        for ll in 1..m {
            il[ll] = (pu[ll + 1] - pu[ll - 1]) / (2 * ll + 1) as f64;
        }
        let (mut sr, mut sim) = ([0.0f64; 512], [0.0f64; 512]);
        let mut gi = 0usize;
        for i in 1..nodes {
            let wt = self.weights[i - 1];
            let (mut er, mut ei) = ([0.0f64; 8], [0.0f64; 8]);
            for j in 0..n {
                let e = self.node_e[i * n + j];
                er[j] = e.re;
                ei[j] = e.im;
            }
            let yn = &ynode[i];
            let nr = xs(&yn[..8], &yn[8..], &er, &ei, &mut zr, &mut zi, &mut xr, &mut xi);
            if wt > 0.0 {
                let t = rule.nodes[gi];
                let (mut p0, mut p1) = (1.0f64, t);
                let mut wsum = 0.5 * il[0];
                for ll in 1..m {
                    wsum += 0.5 * (2 * ll + 1) as f64 * p1 * il[ll];
                    let p2 = ((2 * ll + 1) as f64 * t * p1 - ll as f64 * p0) / (ll + 1) as f64;
                    p0 = p1;
                    p1 = p2;
                }
                let f = (wt - 0.5 * tau * rule.weights[gi] * wsum) / nr;
                let (mut rr, mut ri) = ([0.0f64; 64], [0.0f64; 64]);
                for bi in 0..l.nb {
                    let (so, mb, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                    for r in 0..mb {
                        let (a_r, a_i) = (zr[so + r] * f, zi[so + r] * f);
                        for c in 0..mb {
                            let pi = po + r * mb + c;
                            let (b_r, b_i) = (zr[so + c], zi[so + c]);
                            rr[pi] = a_r * b_r + a_i * b_i;
                            ri[pi] = a_i * b_r - a_r * b_i;
                        }
                    }
                }
                for si in 0..slots {
                    let c = self.g_hk[gi * slots + si];
                    let (acc_r, acc_i) = (&mut sr[si * 64..si * 64 + np], &mut sim[si * 64..si * 64 + np]);
                    for ((s_r, s_i), (r_r, r_i)) in acc_r.iter_mut().zip(acc_i.iter_mut()).zip(rr[..np].iter().zip(&ri[..np])) {
                        *s_r += c.re * r_r - c.im * r_i;
                        *s_i += c.re * r_i + c.im * r_r;
                    }
                }
                gi += 1;
            } else {
                let out = if wt == -1.0 { &mut self.x_mid } else { &mut self.x_end };
                out.clear();
                out.resize(n, C64::ZERO);
                for j in 0..n {
                    out[l.perm[j]] = C64::new(xr[j], xi[j]);
                }
                if wt != -1.0 {
                    self.law = (nr / ns).ln();
                }
            }
        }
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        for si in 0..slots {
            let sm = &mut self.sums[si * nn..(si + 1) * nn];
            for (pi, &(a, b)) in self.pairs.iter().enumerate() {
                sm[a as usize * n + b as usize] = C64::new(sr[si * 64 + pi], sim[si * 64 + pi]);
            }
        }
        self.kick_from_sums(inp, slots);
        let (lo, hi) = self.lam.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), c| (l.min(c.im), h.max(c.im)));
        self.rem_err = ((hi - lo) * inp.tau).exp() * rem_acc.get();
        Some(())
    }

}

/// out = X v, X dense 8 x 8 stored column-major (x[c*8 + r] = X_rc), real and imaginary parts apart.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
pub(crate) fn dmv8(xr: &[f64; 64], xi: &[f64; 64], vr: &[f64; 8], vi: &[f64; 8], or_: &mut [f64; 8], oi_: &mut [f64; 8]) {
    use core::arch::x86_64::*;
    unsafe {
        let z = _mm256_setzero_pd();
        let (mut e0r, mut e0i, mut e1r, mut e1i) = (z, z, z, z);
        let (mut o0r, mut o0i, mut o1r, mut o1i) = (z, z, z, z);
        let (pr, pi) = (xr.as_ptr(), xi.as_ptr());
        let mut c = 0;
        while c < 8 {
            let br = _mm256_set1_pd(vr[c]);
            let bi = _mm256_set1_pd(vi[c]);
            let x0r = _mm256_loadu_pd(pr.add(c * 8));
            let x1r = _mm256_loadu_pd(pr.add(c * 8 + 4));
            let x0i = _mm256_loadu_pd(pi.add(c * 8));
            let x1i = _mm256_loadu_pd(pi.add(c * 8 + 4));
            e0r = _mm256_fmadd_pd(x0r, br, e0r);
            e0r = _mm256_fnmadd_pd(x0i, bi, e0r);
            e0i = _mm256_fmadd_pd(x0r, bi, e0i);
            e0i = _mm256_fmadd_pd(x0i, br, e0i);
            e1r = _mm256_fmadd_pd(x1r, br, e1r);
            e1r = _mm256_fnmadd_pd(x1i, bi, e1r);
            e1i = _mm256_fmadd_pd(x1r, bi, e1i);
            e1i = _mm256_fmadd_pd(x1i, br, e1i);
            let d = c + 1;
            let br = _mm256_set1_pd(vr[d]);
            let bi = _mm256_set1_pd(vi[d]);
            let x0r = _mm256_loadu_pd(pr.add(d * 8));
            let x1r = _mm256_loadu_pd(pr.add(d * 8 + 4));
            let x0i = _mm256_loadu_pd(pi.add(d * 8));
            let x1i = _mm256_loadu_pd(pi.add(d * 8 + 4));
            o0r = _mm256_fmadd_pd(x0r, br, o0r);
            o0r = _mm256_fnmadd_pd(x0i, bi, o0r);
            o0i = _mm256_fmadd_pd(x0r, bi, o0i);
            o0i = _mm256_fmadd_pd(x0i, br, o0i);
            o1r = _mm256_fmadd_pd(x1r, br, o1r);
            o1r = _mm256_fnmadd_pd(x1i, bi, o1r);
            o1i = _mm256_fmadd_pd(x1r, bi, o1i);
            o1i = _mm256_fmadd_pd(x1i, br, o1i);
            c += 2;
        }
        _mm256_storeu_pd(or_.as_mut_ptr(), _mm256_add_pd(e0r, o0r));
        _mm256_storeu_pd(or_.as_mut_ptr().add(4), _mm256_add_pd(e1r, o1r));
        _mm256_storeu_pd(oi_.as_mut_ptr(), _mm256_add_pd(e0i, o0i));
        _mm256_storeu_pd(oi_.as_mut_ptr().add(4), _mm256_add_pd(e1i, o1i));
    }
}
/// P = sum_k H_k gp_k and A = sum_k H_k ga_k per pair, four pairs a register, then M = P*rot, Omega_1 = M - M_prev,
/// M_prev = M, A = A*rot, in one pass (the coupling arrays padded to 40 per slot with zeros).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn fused_pma(kc: usize, np: usize, hr: &[f64; 32], hi: &[f64; 32], g: &[[f64; 320]; 4], rot_r: &[f64; 64], rot_i: &[f64; 64], mpr: &mut [f64; 64], mpi: &mut [f64; 64], omr: &mut [f64; 64], omi: &mut [f64; 64], abr: &mut [f64; 64], abi: &mut [f64; 64], with_a: bool) {
    use core::arch::x86_64::*;
    assert!(np <= 36 && kc <= 8);
    unsafe {
        let mut q = 0;
        while q < np {
            let z = _mm256_setzero_pd();
            let (mut ppr, mut ppi, mut aqr, mut aqi) = (z, z, z, z);
            for k in 0..kc {
                let h_r = _mm256_set1_pd(hr[k]);
                let h_i = _mm256_set1_pd(hi[k]);
                let o = k * 40 + q;
                let g_r = _mm256_loadu_pd(g[0].as_ptr().add(o));
                let g_i = _mm256_loadu_pd(g[1].as_ptr().add(o));
                ppr = _mm256_fmadd_pd(h_r, g_r, ppr);
                ppr = _mm256_fnmadd_pd(h_i, g_i, ppr);
                ppi = _mm256_fmadd_pd(h_r, g_i, ppi);
                ppi = _mm256_fmadd_pd(h_i, g_r, ppi);
                if with_a {
                    let a_r = _mm256_loadu_pd(g[2].as_ptr().add(o));
                    let a_i = _mm256_loadu_pd(g[3].as_ptr().add(o));
                    aqr = _mm256_fmadd_pd(h_r, a_r, aqr);
                    aqr = _mm256_fnmadd_pd(h_i, a_i, aqr);
                    aqi = _mm256_fmadd_pd(h_r, a_i, aqi);
                    aqi = _mm256_fmadd_pd(h_i, a_r, aqi);
                }
            }
            let ur = _mm256_loadu_pd(rot_r.as_ptr().add(q));
            let ui = _mm256_loadu_pd(rot_i.as_ptr().add(q));
            let m_r = _mm256_fmsub_pd(ppr, ur, _mm256_mul_pd(ppi, ui));
            let m_i = _mm256_fmadd_pd(ppr, ui, _mm256_mul_pd(ppi, ur));
            let o_r = _mm256_sub_pd(m_r, _mm256_loadu_pd(mpr.as_ptr().add(q)));
            let o_i = _mm256_sub_pd(m_i, _mm256_loadu_pd(mpi.as_ptr().add(q)));
            _mm256_storeu_pd(omr.as_mut_ptr().add(q), o_r);
            _mm256_storeu_pd(omi.as_mut_ptr().add(q), o_i);
            _mm256_storeu_pd(mpr.as_mut_ptr().add(q), m_r);
            _mm256_storeu_pd(mpi.as_mut_ptr().add(q), m_i);
            if with_a {
                _mm256_storeu_pd(abr.as_mut_ptr().add(q), _mm256_fmsub_pd(aqr, ur, _mm256_mul_pd(aqi, ui)));
                _mm256_storeu_pd(abi.as_mut_ptr().add(q), _mm256_fmadd_pd(aqr, ui, _mm256_mul_pd(aqi, ur)));
            }
            q += 4;
        }
    }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
pub(crate) fn fused_pma(_kc: usize, _np: usize, _hr: &[f64; 32], _hi: &[f64; 32], _g: &[[f64; 320]; 4], _rot_r: &[f64; 64], _rot_i: &[f64; 64], _mpr: &mut [f64; 64], _mpi: &mut [f64; 64], _omr: &mut [f64; 64], _omi: &mut [f64; 64], _abr: &mut [f64; 64], _abi: &mut [f64; 64], _with_a: bool) {
    unimplemented!()
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
pub(crate) fn dmv8(xr: &[f64; 64], xi: &[f64; 64], vr: &[f64; 8], vi: &[f64; 8], or_: &mut [f64; 8], oi_: &mut [f64; 8]) {
    for r in 0..8 {
        let (mut a, mut b) = (0.0, 0.0);
        for c in 0..8 {
            a += xr[c * 8 + r] * vr[c] - xi[c * 8 + r] * vi[c];
            b += xr[c * 8 + r] * vi[c] + xi[c * 8 + r] * vr[c];
        }
        or_[r] = a;
        oi_[r] = b;
    }
}
thread_local! {
    /// The Legendre weight tables P_l(t_i)·(2l + 1)·w_i per rule size m, made once a thread.
    static LEG_CACHE: std::cell::RefCell<Vec<(usize, Vec<f64>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline(always)]
fn outer_blk<const M: usize, const CONJ: bool>(ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64], or_: &mut [f64], oi_: &mut [f64]) {
    let (ar, ai, br, bi) = (&ar[..M], &ai[..M], &br[..M], &bi[..M]);
    let (or_, oi_) = (&mut or_[..M * M], &mut oi_[..M * M]);
    for r in 0..M {
        let (a_r, a_i) = (ar[r], ai[r]);
        for c in 0..M {
            let (b_r, b_i) = (br[c], if CONJ { -bi[c] } else { bi[c] });
            or_[r * M + c] = a_r.mul_add(b_r, -(a_i * b_i));
            oi_[r * M + c] = a_r.mul_add(b_i, a_i * b_r);
        }
    }
}

/// out[po + r m + c] = a[so + r] b[so + c] (b conjugated when CONJ), the blocks 3 + 5 or 5 + 3 (`fixn` in `run`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn outer<const CONJ: bool>(_nb: usize, boff: &[usize; 4], bsz: &[usize; 4], poff: &[usize; 4], ar: &[f64; 8], ai: &[f64; 8], br: &[f64; 8], bi: &[f64; 8], or_: &mut [f64; 64], oi_: &mut [f64; 64]) {
    for bk in 0..2 {
        let (so, po) = (boff[bk], poff[bk]);
        if bsz[bk] == 3 {
            outer_blk::<3, CONJ>(&ar[so..], &ai[so..], &br[so..], &bi[so..], &mut or_[po..], &mut oi_[po..]);
        } else {
            outer_blk::<5, CONJ>(&ar[so..], &ai[so..], &br[so..], &bi[so..], &mut or_[po..], &mut oi_[po..]);
        }
    }
}

#[inline(always)]
fn blk_mv<const M: usize>(xr: &[f64], xi: &[f64], vr: &[f64], vi: &[f64], or_: &mut [f64], oi_: &mut [f64]) {
    let (xr, xi) = (&xr[..M * M], &xi[..M * M]);
    let (vr, vi) = (&vr[..M], &vi[..M]);
    let (or_, oi_) = (&mut or_[..M], &mut oi_[..M]);
    for r in 0..M {
        let (mut a, mut b) = (0.0f64, 0.0f64);
        for c in 0..M {
            let (x_r, x_i, v_r, v_i) = (xr[r * M + c], xi[r * M + c], vr[c], vi[c]);
            a = x_r.mul_add(v_r, a);
            a = (-x_i).mul_add(v_i, a);
            b = x_r.mul_add(v_i, b);
            b = x_i.mul_add(v_r, b);
        }
        or_[r] = a;
        oi_[r] = b;
    }
}

/// One block-diagonal mat-vec out = X·v in the walk's layout (states boff, pairs poff), SoA.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn bmv(nb: usize, boff: &[usize; 4], bsz: &[usize; 4], poff: &[usize; 4], xr: &[f64; 64], xi: &[f64; 64], vr: &[f64; 8], vi: &[f64; 8], or_: &mut [f64; 8], oi_: &mut [f64; 8]) {
    if nb == 2 && bsz[0] == 3 && bsz[1] == 5 {
        blk_mv::<3>(&xr[poff[0]..], &xi[poff[0]..], &vr[boff[0]..], &vi[boff[0]..], &mut or_[boff[0]..], &mut oi_[boff[0]..]);
        blk_mv::<5>(&xr[poff[1]..], &xi[poff[1]..], &vr[boff[1]..], &vi[boff[1]..], &mut or_[boff[1]..], &mut oi_[boff[1]..]);
        return;
    }
    if nb == 2 && bsz[0] == 5 && bsz[1] == 3 {
        blk_mv::<5>(&xr[poff[0]..], &xi[poff[0]..], &vr[boff[0]..], &vi[boff[0]..], &mut or_[boff[0]..], &mut oi_[boff[0]..]);
        blk_mv::<3>(&xr[poff[1]..], &xi[poff[1]..], &vr[boff[1]..], &vi[boff[1]..], &mut or_[boff[1]..], &mut oi_[boff[1]..]);
        return;
    }
    for bi in 0..nb {
        let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
        for r in 0..m {
            let (mut a, mut b) = (0.0, 0.0);
            for c in 0..m {
                let pi = po + r * m + c;
                a += xr[pi] * vr[so + c] - xi[pi] * vi[so + c];
                b += xr[pi] * vi[so + c] + xi[pi] * vr[so + c];
            }
            or_[so + r] = a;
            oi_[so + r] = b;
        }
    }
}

