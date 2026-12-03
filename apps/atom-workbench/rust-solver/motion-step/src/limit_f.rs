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
pub(crate) fn cexp_batch(re: &[f64], im: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    if CEXP2.load(std::sync::atomic::Ordering::Relaxed) {
        return cexp_batch2(re, im, out_re, out_im);
    }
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

/// LIMIT F round 25: `cexp_batch` with the power of two made by the shifted-magic trick (no f64 → i64 conversion,
/// which AVX2 has not, so the loop vectorizes): k + 1.5·2⁵² holds k in its low bits; (bits + 1023) << 52 is 2^k.
pub(crate) fn cexp_batch2(re: &[f64], im: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    const LN2: f64 = std::f64::consts::LN_2;
    const P1: f64 = 1.570_796_326_734_125_6;
    const P2: f64 = 6.077_100_506_303_966e-11;
    const P3: f64 = 2.022_266_248_795_950_7e-21;
    const MAGIC: f64 = 6755399441055744.0;
    let n = re.len().min(im.len()).min(out_re.len()).min(out_im.len());
    let (re, im, out_re, out_im) = (&re[..n], &im[..n], &mut out_re[..n], &mut out_im[..n]);
    if CEXP3.load(std::sync::atomic::Ordering::Relaxed) {
        let n4 = n & !3;
        cexp_batch4(&re[..n4], &im[..n4], &mut out_re[..n4], &mut out_im[..n4]);
        cexp_batch3(&re[n4..], &im[n4..], &mut out_re[n4..], &mut out_im[n4..]);
        if CEXPCHK.load(std::sync::atomic::Ordering::Relaxed) {
            let (mut a, mut b) = (vec![0.0f64; n], vec![0.0f64; n]);
            CEXP3.store(false, std::sync::atomic::Ordering::Relaxed);
            cexp_batch2(re, im, &mut a, &mut b);
            CEXP3.store(true, std::sync::atomic::Ordering::Relaxed);
            let d = (0..n).map(|i| (a[i] - out_re[i]).abs().max((b[i] - out_im[i]).abs()) / (a[i].abs() + b[i].abs()).max(1e-300)).fold(0.0f64, f64::max);
            CEXPDIFF.with(|c| { let mut v = c.get(); v.0 = v.0.max(d); v.1 += n as u64; c.set(v); });
        }
        return;
    }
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
        let scale = f64::from_bits((k + MAGIC).to_bits().wrapping_add(1023) << 52);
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

/// LIMIT F round 28: `cexp_batch3` on 256-bit registers by hand (the same operations, multiplies and adds apart), four
/// values a step; the length a multiple of 4.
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
/// LIMIT F round 28: `cexp_batch2` with the nearest integers by round-half-even (`round` of f64 is round-half-away,
/// which has no single AVX instruction); the same values except at exact ties.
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

/// LIMIT F round 25: the spherical Bessels j_l(x), l < m, from sin|x| and cos|x| given (one batched cexp for all the
/// pairs), the recurrences as `spherical_bessels` with 1/|x| made once.
fn spherical_bessels_sc(x: f64, sin_ax: f64, cos_ax: f64, m: usize, out: &mut [f64]) {
    let ax = x.abs();
    for v in out.iter_mut().take(m) {
        *v = 0.0;
    }
    if ax < 1e-8 {
        out[0] = 1.0;
        return;
    }
    let inv = 1.0 / ax;
    let (j0, j1) = (sin_ax * inv, sin_ax * inv * inv - cos_ax * inv);
    if ax >= m as f64 {
        out[0] = j0;
        if m > 1 {
            out[1] = j1;
        }
        for l in 1..m.saturating_sub(1) {
            out[l + 1] = (2 * l + 1) as f64 * inv * out[l] - out[l - 1];
        }
    } else {
        let top = (m + 16 + ax as usize).min(127);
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
        for (l, v) in out.iter_mut().enumerate().take(m) {
            if l % 2 == 1 {
                *v = -*v;
            }
        }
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
    /// Force the cap (rad/µs; ∞: no Filon pair) instead of choosing it.
    pub cap: Option<f64>,
    /// The kick's expected size (1/µm, e.g. the step's predicted τ·force): the dropped pairs are then booked against
    /// it (absolute bound ≤ tol·kick_scale) instead of against the largest pair.
    pub kick_scale: Option<f64>,
    /// Way A: the beats' fundamental (rad/µs) whose multiples index the slots' sidebands; 0 none.
    pub harmonic: f64,
}

/// Per-section nanoseconds of the last runs (`Kernel::timing`).
pub(crate) const SECTIONS: [&str; 11] = ["decompose", "couplings + forms", "pairs + rule", "phases", "walk", "Filon pairs", "kick", "walk: P,M", "walk: small", "walk: taylor", "walk: x, sums"];

#[derive(Default, Clone)]
pub(crate) struct Kernel {
    /// LIMIT_S part 4 (`LIMS_GWALK=1`): the walk's own error relative to ‖y‖ in the state's norm, summed over the gaps
    /// (e^Ω's rest by `expm_block`, the Magnus rest by the embedded pair ‖Ω₂y‖), as the explicit kernel's.
    pub walk_err: f64,
    /// LIMIT_S part 7 (`LIMS_GBOOK=1`): the remainder piece's walk rests (relative, summed over the gaps it advances)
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
    pub gap_om: Vec<f64>,
    pub gap_a: Vec<f64>,
    pub node_e: Vec<C64>,
    pub g_rho: Vec<f64>,
    pub g_hk: Vec<C64>,
    pub mode_a: bool,
    pub b_scale: f64,
    pub est_a: f64,
    pub n_b: usize,
    pub n_terms_a: usize,
    pub n_bessel_a: usize,
    pub small_store: bool,
    pub reuse: bool,
    pub last_ph: Vec<C64>,
    pub mag_est: [f64; 3],
    pub warm: bool,
    pub warm_rounds: [u64; 9],
    pub prev_v: Vec<[C64; 64]>,
    pub prev_w: Vec<[C64; 64]>,
    pub prev_m: Vec<usize>,
    pub booked_abs: f64,
    pub pwall: Vec<C64>,
    pub taylor: usize,
    pub force_points: usize,
    pub magnus2: bool,
    pub ga: Vec<C64>,
    pub ga_re: Vec<f64>,
    pub ga_im: Vec<f64>,
    /// A piece of the same step (reuse): keep the first run's kept pairs, Filon pairs and κ per µs (no pairs + rule).
    pub keep_rule: bool,
    pub gmax: [f64; 8],
    pub kappa_rate: f64,
    pub interp_rule: bool,
    /// LIMIT F round 26: return after the decomposition (the closed-form limit takes it from here).
    pub decomp_only: bool,
}

thread_local! {
    /// LIMIT F round 25: per kernel call, summed: [calls, nodes nt, rule points m, pairs np, kept (on the nodes),
    /// Filon pairs, Filon pairs with their own weights (not a conjugate's), slots, calls on a reused decomposition,
    /// [16..] the piece before a jump with Filon pairs: calls, Gauss-branch points summed, ns of the D tables, the
    /// Gauss-branch q, the by-parts q, the node weights, the envelope sums, by-parts pairs;
    /// then ns of: y and amplitudes, column norms + gradient maxima + significances, the kept loop, the cap's choice,
    /// the rule and the times, Filon weights (Bessels and P·j), Filon envelope sums]
    pub(crate) static KSTAT: std::cell::Cell<[u64; 32]> = const { std::cell::Cell::new([0; 32]) };
}
#[inline(always)]
fn kst(i: usize, v: u64) {
    KSTAT.with(|c| {
        let mut a = c.get();
        a[i] += v;
        c.set(a);
    });
}
#[inline(always)]
fn ksub(on: bool, i: usize, t: &mut std::time::Instant) {
    if on {
        let now = std::time::Instant::now();
        kst(i, (now - *t).as_nanos() as u64);
        *t = now;
    }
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
        let t_call = std::time::Instant::now();
        let reused_call = self.reuse && self.last_ph.len() == inp.gk.len();
        let check = WVEC.load(std::sync::atomic::Ordering::Relaxed) && WCHECK.load(std::sync::atomic::Ordering::Relaxed);
        let twin = if check { Some(self.clone()) } else { None };
        self.run_body(inp);
        kst(if reused_call { 27 } else { 26 }, t_call.elapsed().as_nanos() as u64);
        if let Some(mut old) = twin {
            WV_OFF.with(|c| c.set(true));
            old.run_body(inp);
            WV_OFF.with(|c| c.set(false));
            let rel = |a: &[C64], b: &[C64]| -> f64 {
                let sc = b.iter().map(|z| z.abs()).fold(0.0f64, f64::max).max(1e-300);
                a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).fold(0.0f64, f64::max) / sc
            };
            let d = [
                rel(&self.y, &old.y),
                rel(&self.sums, &old.sums),
                (self.law - old.law).abs(),
                rel(&self.x_end, &old.x_end).max(rel(&self.x_mid, &old.x_mid)),
                self.node_ln.iter().zip(&old.node_ln).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max),
                if self.node_ln.len() == old.node_ln.len() { 0.0 } else { 1.0 },
            ];
            WDIFF.with(|c| {
                let mut a = c.get();
                for i in 0..6 {
                    a[i] = a[i].max(d[i]);
                }
                a[6] += 1.0;
                c.set(a);
            });
        }
    }

    fn run_body(&mut self, inp: &StepIn) {
        self.walk_err = 0.0;
        let n = inp.n;
        let nn = n * n;
        let tau = inp.tau;
        let on = self.timing;
        let mut clock = std::time::Instant::now();
        let reuse = self.reuse && self.last_ph.len() == inp.gk.len();
        kst(0, 1);
        if reuse {
            kst(8, 1);
        }
        if !reuse {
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
            // CHECK8 §6: a failure is the step's, reported (`kernel_failed`; the step is discarded, its state as it came)
            // -- the run goes on to its end on the identity in its place, its numbers read by no one.
            let (eig, _) = match motion_core::eig_blocks_in(&self.g0m, inp.blocks, motion_core::EigOptions { kappa: false, centre: true }, &mut self.scratch) {
                Ok(e) => e,
                Err(e) => {
                    kernel_failed(format!("the kernel's block decomposition: {e:?}"));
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
                self.prev_v = vec![[C64::ZERO; 64]; inp.blocks.len()];
                self.prev_w = vec![[C64::ZERO; 64]; inp.blocks.len()];
                self.prev_m = vec![0; inp.blocks.len()];
            }
            // LIMIT F round 24 (EIG_TWO): both blocks decomposed together, their QR sweeps interleaved
            let mut two: Option<[([C64; 8], [C64; 64], [C64; 64]); 2]> = None;
            if EIG_TWO.load(std::sync::atomic::Ordering::Relaxed) && inp.blocks.len() == 2 && !self.warm {
                let mut aa = [[C64::ZERO; 64]; 2];
                for (bi, block) in inp.blocks.iter().enumerate() {
                    let m = block.len();
                    let c = block.iter().map(|&p| inp.g0[p * n + p].re).sum::<f64>() / m as f64;
                    for (r, &p) in block.iter().enumerate() {
                        for (cc, &q) in block.iter().enumerate() {
                            aa[bi][r * m + cc] = inp.g0[p * n + q];
                        }
                        aa[bi][r * m + r] -= C64::real(c);
                    }
                }
                let mut out = [([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]); 2];
                let [o0, o1] = &mut out;
                if eig_two([&aa[0], &aa[1]], [inp.blocks[0].len(), inp.blocks[1].len()], [&mut o0.0, &mut o1.0], [&mut o0.1, &mut o1.1], [&mut o0.2, &mut o1.2]).is_err() {
                    // CHECK8 §6: the step's failure, reported; the identity in its place (the step is discarded)
                    kernel_failed("the kernel's block decomposition (two blocks interleaved): the QR sweeps did not converge".into());
                    for (bi, o) in out.iter_mut().enumerate() {
                        let m = inp.blocks[bi].len();
                        *o = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
                        for k in 0..m {
                            o.0[k] = aa[bi][k * m + k];
                            o.1[k * m + k] = C64::ONE;
                            o.2[k * m + k] = C64::ONE;
                        }
                    }
                }
                two = Some(out);
            }
            for (bi, block) in inp.blocks.iter().enumerate() {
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
                let mut warmed = false;
                if self.warm && self.prev_m[bi] == m {
                    rt = self.prev_v[bi];
                    lf = self.prev_w[bi];
                    match eig_warm(&a, m, &mut vals, &mut rt, &mut lf) {
                        Ok(r) => {
                            warmed = true;
                            self.warm_rounds[r.min(7)] += 1;
                        }
                        Err(()) => self.warm_rounds[8] += 1,
                    }
                }
                if let Some(t) = &two {
                    (vals, rt, lf) = t[bi];
                } else if !warmed {
                    if eig_small(&a, m, &mut vals, &mut rt, &mut lf).is_err() {
                        // CHECK8 §6: the step's failure, reported (`kernel_failed`; the step is discarded, its state as
                        // it came) -- the run goes on to its end on the identity in its place, its numbers read by no one.
                        kernel_failed(format!("the kernel's block decomposition (block {block:?}): the QR sweeps did not converge"));
                        (vals, rt, lf) = ([C64::ZERO; 8], [C64::ZERO; 64], [C64::ZERO; 64]);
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
        }
        tick(on, &mut clock, &mut self.ns[0]);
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
        if self.mode_a {
            self.walk_a(inp);
            self.kick_from_sums(inp, slots);
            return;
        }
        // 4. y(0) = W x0; amplitudes; the pairs that matter; the cap; the rule
        let fast = FAST_ABS.load(std::sync::atomic::Ordering::Relaxed);
        let ab = |z: C64| if fast { z.norm_sqr().sqrt() } else { z.abs() };
        let mut sclock = std::time::Instant::now();
        self.y.clear();
        self.y.resize(n, C64::ZERO);
        for &(a, p) in &self.pairs {
            self.y[a as usize] = self.y[a as usize].mul_add(self.w[a as usize * n + p as usize], inp.x0[p as usize]);
        }
        let light = self.keep_rule && reuse && self.kappa_rate.is_finite() && self.kappa_rate > 0.0;
        let mut rates = std::mem::take(&mut self.rates);
        let m_light = if light {
            let table = self.table.as_ref().unwrap();
            let kappa = self.kappa_rate * tau;
            Some(if self.interp_rule { table.interp_points(kappa) } else { table.gauss_points(kappa) })
        } else {
            None
        };
        let m = if let Some(ml) = m_light { ml.max(self.force_points) } else {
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
        if GAMP.load(std::sync::atomic::Ordering::Relaxed) {
            // LIMIT_S part 5: the explicit kernel's bound in x (`amp_in_x`, one implementation)
            amp_in_x(&self.w, &self.pairs, n, inp.x0, &mut self.amp);
        } else {
            for p in 0..n {
                self.amp[p] *= (self.lam[p].im.abs() * tau).exp().max(1.0);
            }
        }
        ksub(on, 9, &mut sclock);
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
        if fast && reuse {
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
        ksub(on, 10, &mut sclock);
        self.kept.clear();
        self.booked = 0.0;
        self.booked_abs = 0.0;
        // a dropped pair's share of the kick: slots × τ × sig / min‖x‖² (|Ŝ_ab| ≤ τ amp_a amp_b / min‖x‖²)
        let n_min = inp.x0.iter().map(|c| c.norm_sqr()).sum::<f64>() * (-2.0 * (0..n).map(|p| self.lam[p].im.abs()).fold(0.0, f64::max) * tau).exp();
        let per = inp.grads.len() as f64 * tau / n_min.max(1e-300);
        rates.clear();
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            let (ai, bi) = (a as usize, b as usize);
            let ring = if ai != bi { metric(&self.v, ai, bi) * self.amp[ai] * self.amp[bi] / nscale.max(1e-300) } else { 0.0 };
            let big = match inp.kick_scale {
                Some(k) => self.sig[e] * per > inp.tol * k,
                None => self.sig[e] > inp.tol * scale,
            };
            if big || ring > inp.tol {
                self.kept.push((a, b));
                rates.push((self.lam[ai] - self.lam[bi]).re.abs());
            } else {
                self.booked += self.sig[e] / scale.max(1e-300);
                self.booked_abs += self.sig[e] * per;
            }
        }
        ksub(on, 11, &mut sclock);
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
        let (mut k_best, mut i_best) = (0.0f64, false);
        let kept_len = self.kept.len();
        let nr = self.cands.len() - 1;
        let rule2 = RULE2.load(std::sync::atomic::Ordering::Relaxed);
        let fcheck_r = FCHECK.load(std::sync::atomic::Ordering::Relaxed);
        let (mut pg, mut pi_, mut last_k) = (0usize, 0usize, f64::NEG_INFINITY);
        let mut try_cap = |c: f64, spread: f64, nf: usize| {
            let kappa = 0.5 * (2.0 * (spread + tone) + tone + decay) * tau;
            let m = if rule2 {
                if kappa < last_k {
                    pg = 0;
                    pi_ = 0;
                }
                last_k = kappa;
                let m = if nf > 0 {
                    while pi_ < table.interp.len() && table.interp[pi_] < kappa {
                        pi_ += 1;
                    }
                    pi_.max(3)
                } else {
                    while pg < table.gauss.len() && table.gauss[pg] < kappa {
                        pg += 1;
                    }
                    pg.max(3)
                };
                if fcheck_r && m != if nf > 0 { table.interp_points(kappa) } else { table.gauss_points(kappa) } {
                    kst(24, 1);
                }
                m
            } else if nf > 0 { table.interp_points(kappa) } else { table.gauss_points(kappa) };
            let cost = m as f64 * (40.0 + (kept_len - nf) as f64 * slots as f64) + nf as f64 * (4.0 * (m * m) as f64 + (m * slots) as f64);
            if cost < best_cost {
                best_cost = cost;
                cap = c;
                m_best = m;
                k_best = kappa / tau;
                i_best = nf > 0;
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
        self.kappa_rate = k_best;
        self.interp_rule = i_best;
        ksub(on, 12, &mut sclock);
        m_best.max(self.force_points)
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
        ksub(on, 13, &mut sclock);
        kst(1, nt as u64);
        kst(2, m as u64);
        kst(3, self.pairs.len() as u64);
        kst(4, self.kept.len() as u64);
        kst(5, self.filon.len() as u64);
        kst(7, slots as u64);
        tick(on, &mut clock, &mut self.ns[2]);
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
        tick(on, &mut clock, &mut self.ns[3]);
        // 6. walk the nodes
        let wmode = WT.load(std::sync::atomic::Ordering::Relaxed);
        let wsec = wmode >= 2;
        let w_t0 = if wmode > 0 { rdtsc() } else { 0 };
        let w_i0 = std::time::Instant::now();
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
        let m2 = self.magnus2 && self.has_coupling;
        self.mag_est = [0.0; 3];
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
        let fixn = FIXN.load(std::sync::atomic::Ordering::Relaxed) && nb == 2 && ((bsz[0] == 3 && bsz[1] == 5) || (bsz[0] == 5 && bsz[1] == 3));
        let mut emag = [0.0f64; 8];
        let gwalk = GWALK.load(std::sync::atomic::Ordering::Relaxed);
        let wv = !gwalk && fixn && WVEC.load(std::sync::atomic::Ordering::Relaxed) && !WV_OFF.with(|c| c.get());
        let mut dmap = [0usize; 64];
        let wf = wv && WFUSE.load(std::sync::atomic::Ordering::Relaxed) && np <= 36 && kc <= 8;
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
            if !me.small_store {
                me.node_m.extend_from_slice(mpr);
                me.node_m.extend_from_slice(mpi);
            }
            let k = me.lay.nsmall;
            for e in 0..k {
                me.node_small.push(me.small_prev[e]);
            }
        };
        push_node(self, 0.0, 0.0, &yr, &yi, &mpr, &mpi);
        if LANECAP.load(std::sync::atomic::Ordering::Relaxed) && nb == 2 && bsz[0] == 3 && bsz[1] == 5 && np == 34 && n == 8 {
            CAPS.with(|c| {
                let mut c = c.borrow_mut();
                let t = CUR_TRAJ.with(|t| t.get());
                if t < 4 && c.iter().filter(|x| x.traj == t).count() < 400 {
                    let mut cap = LaneCap { traj: t, kc, slots, nodes: nt, ..Default::default() };
                    for ki in 0..kc {
                        cap.gr.extend_from_slice(&self.gp_re[ki * np..(ki + 1) * np]);
                        cap.gi.extend_from_slice(&self.gp_im[ki * np..(ki + 1) * np]);
                    }
                    cap.vr.extend_from_slice(&vr[..np]);
                    cap.vi.extend_from_slice(&vi[..np]);
                    for ti in 0..nt {
                        let base = ti * rows;
                        for j in 0..n {
                            cap.er.push(self.out_re[base + perm[j]]);
                            cap.ei.push(self.out_im[base + perm[j]]);
                        }
                        for ki in 0..kc {
                            cap.hr.push(self.out_re[base + n + ki]);
                            cap.hi.push(self.out_im[base + n + ki]);
                        }
                        cap.wt.push(self.weights[ti]);
                    }
                    cap.y0r.extend_from_slice(&yr[..n]);
                    cap.y0i.extend_from_slice(&yi[..n]);
                    c.push(cap);
                }
            });
        }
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
        let w_t1 = if wmode > 0 { rdtsc() } else { 0 };
        if wmode > 0 {
            wst(12, w_t1.wrapping_sub(w_t0));
            wst(16, nt as u64);
        }
        for ti in 0..nt {
            let mut wc = if wsec { rdtsc() } else { 0 };
            let s = self.times[ti];
            let dt = s - s_prev;
            let base = ti * rows;
            for j in 0..n {
                er[j] = self.out_re[base + perm[j]];
                ei[j] = self.out_im[base + perm[j]];
                let m2 = if ABL.load(std::sync::atomic::Ordering::Relaxed) & 8 != 0 { 1.0 } else { 1.0 / (er[j] * er[j] + ei[j] * ei[j]) };
                ir[j] = er[j] * m2;
                ii[j] = -ei[j] * m2;
            }
            for ki in 0..kc {
                hr[ki] = self.out_re[base + n + ki];
                hi[ki] = self.out_im[base + n + ki];
            }
            let mut c2 = clock;
            wsub(wsec, 0, &mut wc);
            if self.has_coupling {
                // P = Σ_k H_k·(Ĝ_k ⊘ iω) over the pairs, M = Einv_a·P·E_b, Ω₁ = M − M_prev
                if wf {
                    outer::<false>(nb, &boff, &bsz, &poff, &ir, &ii, &er, &ei, &mut rot_r, &mut rot_i);
                    wsub(wsec, 1, &mut wc);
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
                wsub(wsec, 1, &mut wc);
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
                tick(on, &mut c2, &mut self.ns[7]);
                wsub(wsec, 2, &mut wc);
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
                tick(on, &mut c2, &mut self.ns[8]);
                if wv {
                    for pi in 0..np {
                        dor[dmap[pi]] = omr[pi];
                        doi[dmap[pi]] = omi[pi];
                    }
                }
                wsub(wsec, 3, &mut wc);
                if wsec {
                    wst(17, nsmall as u64);
                    if m2 {
                        wst(18, 1);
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
                    wsub(wsec, 23, &mut wc);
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
                    } else if FIX35.load(std::sync::atomic::Ordering::Relaxed) {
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
                    } else {
                    for bi in 0..nb {
                        let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                        let mv = |xr_: &[f64; 64], xi_: &[f64; 64], vr_: &[f64; 8], vi_: &[f64; 8]| -> ([f64; 8], [f64; 8]) {
                            let (mut or_, mut oi_) = ([0.0f64; 8], [0.0f64; 8]);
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
                        let (mut tr, mut tim) = ([0.0f64; 8], [0.0f64; 8]);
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
                wsub(wsec, 4, &mut wc);
                // y ← (1 + Ω + Ω²/2 + Ω³/6) y, block-dense
                let ynorm2: f64 = (0..n).map(|j| yr[j] * yr[j] + yi[j] * yi[j]).sum();
                let mut o1 = 0.0f64;
                if gwalk {
                    // LIMIT_S part 4: the one e^Ω (expm_block) in the state's own norm ‖E∘y‖, to the gap's
                    // share of tol, its rest and the Magnus rest ‖Ω₂y‖ booked (the explicit kernel's walk, §22)
                    let mut wd = [0.0f64; 8];
                    for j in 0..n {
                        wd[j] = (er[j] * er[j] + ei[j] * ei[j]).sqrt();
                    }
                    let ynorm = (0..n).map(|j| (yr[j] * yr[j] + yi[j] * yi[j]) * wd[j] * wd[j]).sum::<f64>().sqrt().max(1e-300);
                    let target = inp.tol * ynorm * dt.abs() / inp.tau;
                    let mut rest = 0.0f64;
                    for bi in 0..nb {
                        let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                        let (_, re, _) = expm_block(&omr, &omi, po, m, &mut yr, &mut yi, so, &wd, target);
                        rest += re;
                    }
                    let w2n = if m2 { (0..n).map(|j| (w2r[j] * w2r[j] + w2i[j] * w2i[j]) * wd[j] * wd[j]).sum::<f64>().sqrt() } else { 0.0 };
                    self.walk_err += (rest + w2n) / ynorm;
                    o1 = ynorm2 * 0.0;
                } else if FIX35.load(std::sync::atomic::Ordering::Relaxed) {
                    let (mut tr, mut tim) = (yr, yi);
                    for order in 1..=self.taylor {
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
                        if order == 1 {
                            o1 = (0..n).map(|j| tr[j] * tr[j] + tim[j] * tim[j]).sum();
                        }
                    }
                } else {
                for bi in 0..nb {
                    let (so, m, po) = (boff[bi], bsz[bi], poff[bi]);
                    let (mut tr, mut tim) = ([0.0f64; 8], [0.0f64; 8]);
                    tr[..m].copy_from_slice(&yr[so..so + m]);
                    tim[..m].copy_from_slice(&yi[so..so + m]);
                    for order in 1..=self.taylor {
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
                            if order == 1 {
                                o1 += ur[r] * ur[r] + ui[r] * ui[r];
                            }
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
                    let w2: f64 = (0..n).map(|j| w2r[j] * w2r[j] + w2i[j] * w2i[j]).sum();
                    let (r1, r2) = ((o1 / ynorm2).sqrt(), (w2 / ynorm2).sqrt());
                    self.mag_est[0] += r2;
                    if !gwalk && GBOOK.load(std::sync::atomic::Ordering::Relaxed) {
                        // LIMIT_S part 7: the gap's rests booked -- the embedded pair ||Omega_2 y|| and the Taylor rest
                        let on = (0..np).map(|e| omr[e] * omr[e] + omi[e] * omi[e]).sum::<f64>().sqrt();
                        let (lo, hi) = self.lam.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), c| (l.min(c.im), h.max(c.im)));
                        self.walk_err += ((hi - lo) * inp.tau).exp() * (r2 + on.powi(4) / 24.0 * on.exp());
                    }
                    self.mag_est[1] += r1 * r2;
                    self.mag_est[2] += r2 * r2;
                    for j in 0..n {
                        yr[j] += w2r[j];
                        yi[j] += w2i[j];
                    }
                }
                tick(on, &mut c2, &mut self.ns[9]);
                wsub(wsec, 5, &mut wc);
            }
            s_prev = s;
            // z = E∘y, x = V z, ‖x‖²
            let mut nrm = 0.0;
            for j in 0..n {
                zr[j] = er[j] * yr[j] - ei[j] * yi[j];
                zi[j] = er[j] * yi[j] + ei[j] * yr[j];
            }
            if wv {
                dmv8(&dvr, &dvi, &zr, &zi, &mut xr, &mut xi);
                nrm = (0..n).map(|j| xr[j] * xr[j] + xi[j] * xi[j]).sum();
            } else if FIX35.load(std::sync::atomic::Ordering::Relaxed) {
                bmv(nb, &boff, &bsz, &poff, &vr, &vi, &zr, &zi, &mut xr, &mut xi);
                nrm = (0..n).map(|j| xr[j] * xr[j] + xi[j] * xi[j]).sum();
            } else {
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
            }
            let abl = ABL.load(std::sync::atomic::Ordering::Relaxed);
            let lnv = if abl & 4 != 0 { nrm } else { (nrm / norm0).ln() };
            wsub(wsec, 6, &mut wc);
            if abl & 1 == 0 {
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
            } else {
                self.node_ln.push(lnv);
            }
            wsub(wsec, 7, &mut wc);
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
                wsub(wsec, 8, &mut wc);
                if wsec {
                    wst(19, 1);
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
                wsub(wsec, 9, &mut wc);
                // the Filon pairs' envelope at this node: e^{(Im λ_a + Im λ_b)s} y_a y_b* H_k P_k / ‖x‖²
                for fi in (0..nfp).filter(|_| abl & 2 == 0) {
                    let (la, lb, dsum) = filon_loc[fi];
                    let _ = dsum;
                    let e = C64::new(yr[la], yi[la]) * C64::new(yr[lb], -yi[lb]) * (emag[la] * emag[lb] / nrm);
                    for si in 0..slots {
                        self.env[(fi * slots + si) * (nt + 1) + gauss_i] = e * slot_c[si];
                    }
                }
                // kept for the piece before a jump (`prefix_sums`): ρ̂ without the weight, and the slots' factors
                let iw = 1.0 / wt;
                if abl & 1 == 0 {
                self.g_rho.extend(rr[..np].iter().map(|v| v * iw));
                self.g_rho.extend(ri[..np].iter().map(|v| v * iw));
                self.g_hk.extend_from_slice(&slot_c[..slots]);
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
            wsub(wsec, 10, &mut wc);
            wsub(wsec, 11, &mut wc);
        }
        let w_t2 = if wmode > 0 { rdtsc() } else { 0 };
        for j in 0..n {
            self.y[perm[j]] = C64::new(yr[j], yi[j]);
        }
        for si in 0..slots {
            let sm = &mut self.sums[si * nn..(si + 1) * nn];
            for (pi, &(a, b)) in self.pairs.iter().enumerate() {
                sm[a as usize * n + b as usize] = C64::new(sr[si * 64 + pi], sim[si * 64 + pi]);
            }
        }
        if wmode > 0 {
            let w_t3 = rdtsc();
            wst(13, w_t2.wrapping_sub(w_t1));
            wst(14, w_t3.wrapping_sub(w_t2));
            wst(20, 1);
            wst(21, w_i0.elapsed().as_nanos() as u64);
            wst(22, rdtsc().wrapping_sub(w_t0));
        }
        tick(on, &mut clock, &mut self.ns[4]);
        // 7. the Filon pairs: Ŝ_ab = (τ/2)e^{−iΔτ/2}Σ_i pw_i(−Δτ/2)·g_i, Δ = Re(λ_a − λ_b)
        let mut sclock = std::time::Instant::now();
        if nfp > 0 {
            let legc = LEGC.load(std::sync::atomic::Ordering::Relaxed);
            if self.leg_m != m && legc {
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
                kst(25, 1);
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
                if legc {
                    LEG_CACHE.with(|c| c.borrow_mut().push((m, self.leg.clone())));
                }
            }
            let mut pwall = std::mem::take(&mut self.pwall);
            pwall.clear();
            pwall.resize(nfp * m, C64::ZERO);
            let mut done = [usize::MAX; 64];
            let (mut bre, mut bim) = ([0.0f64; 128], [0.0f64; 128]);
            let ffast = FFAST.load(std::sync::atomic::Ordering::Relaxed);
            let (mut kre, mut kim, mut kc_, mut ks_) = ([0.0f64; 64], [0.0f64; 64], [0.0f64; 64], [0.0f64; 64]);
            if ffast {
                for (fi, &(a, b)) in self.filon.iter().enumerate() {
                    kim[fi] = -(self.lam[a as usize] - self.lam[b as usize]).re * tau * 0.5;
                }
                cexp_batch2(&kre[..nfp], &kim[..nfp], &mut kc_[..nfp], &mut ks_[..nfp]);
                let _ = &mut kre;
            }
            let fcheck = FCHECK.load(std::sync::atomic::Ordering::Relaxed);
            for (fi, &(a, b)) in self.filon.iter().enumerate() {
                let (a, b) = (a as usize, b as usize);
                let delta = (self.lam[a] - self.lam[b]).re;
                if ffast && self.filon[..fi].iter().all(|&(c, d)| !(c as usize == b && d as usize == a)) {
                    kst(6, 1);
                    let kappa = kim[fi];
                    let sgn = if kappa < 0.0 { -1.0 } else { 1.0 };
                    let mut bes = [0.0f64; 128];
                    spherical_bessels_sc(kappa, sgn * ks_[fi], kc_[fi], m, &mut bes);
                    for l in 0..m {
                        let sg = if l % 4 < 2 { 1.0 } else { -1.0 };
                        if l % 2 == 0 {
                            bre[l] = sg * bes[l];
                            bim[l] = 0.0;
                        } else {
                            bre[l] = 0.0;
                            bim[l] = sg * bes[l];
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
                    if fcheck {
                        spherical_bessels(kappa, m, &mut self.bes);
                        let worst = (0..m).map(|l| (self.bes[l] - bes[l]).abs()).fold(0.0, f64::max) / self.bes.iter().fold(1e-300f64, |x, y| x.max(y.abs()));
                        let ws = (C64::new(kc_[fi], ks_[fi]) - C64::cis(-delta * tau * 0.5)).abs();
                        FCHK.with(|c| {
                            let mut v = c.get();
                            v[0] = v[0].max(worst).max(ws);
                            c.set(v);
                        });
                    }
                } else if ffast {
                    let rj = self.filon[..fi].iter().position(|&(c, d)| c as usize == b && d as usize == a).unwrap();
                    for i in 0..m {
                        pwall[fi * m + i] = pwall[rj * m + i].conj();
                    }
                    done[fi] = rj;
                } else if let Some(rj) = self.filon[..fi].iter().position(|&(c, d)| c as usize == b && d as usize == a) {
                    for i in 0..m {
                        pwall[fi * m + i] = pwall[rj * m + i].conj();
                    }
                    done[fi] = rj;
                } else if ABL.load(std::sync::atomic::Ordering::Relaxed) & 16 != 0 {
                    for i in 0..m {
                        pwall[fi * m + i] = C64::ONE;
                    }
                } else {
                    kst(6, 1);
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
                ksub(on, 14, &mut sclock);
                let pw = &pwall[fi * m..fi * m + m];
                let shift = if ffast { C64::new(kc_[fi], ks_[fi]).scale(0.5 * tau) } else { C64::cis(-delta * tau * 0.5).scale(0.5 * tau) };
                for si in 0..slots {
                    let env = &self.env[(fi * slots + si) * (nt + 1)..];
                    let mut acc = C64::ZERO;
                    for i in 0..m {
                        acc = acc.mul_add(pw[i], env[i]);
                    }
                    self.sums[si * nn + a * n + b] += shift * acc;
                }
                ksub(on, 15, &mut sclock);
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
        tick(on, &mut clock, &mut self.ns[6]);
        self.rates = rates;
    }
}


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
    if EIG_FIXED.load(std::sync::atomic::Ordering::Relaxed) {
        match m {
            3 => return eig_fixed::<3>(a, vals, right, left),
            5 => return eig_fixed::<5>(a, vals, right, left),
            _ => {}
        }
    }
    eig_body(a, m, vals, right, left)
}
/// LIMIT STUDY F: eig_small with the size a constant (the compiler unrolls the fixed loops).
pub(crate) static EIG_COUNT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static EIG_FIXED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// QR sweeps of the last decompositions (sum, calls) by size 3 / 5
    pub(crate) static EIG_SWEEPS: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
}
#[inline(never)]
fn eig_fixed<const N: usize>(a: &[C64], vals: &mut [C64], right: &mut [C64], left: &mut [C64]) -> Result<(), ()> {
    eig_body(a, N, vals, right, left)
}
#[inline(always)]
fn eig_body(a: &[C64], m: usize, vals: &mut [C64], right: &mut [C64], left: &mut [C64]) -> Result<(), ()> {
    let n = m;
    let (mut h, mut q) = eig_hess(a, n);
    if n > 1 {
        let mut st = (n - 1, 0usize, 0usize);
        while !eig_sweep(&mut h, &mut q, n, &mut st)? {}
    }
    eig_post(&h, &q, n, vals, right, left)
}

/// LIMIT F round 24: two blocks' decompositions with their QR sweeps interleaved (one sweep of each in turn), so the
/// square roots and divisions of one block's chain overlap the other's (the out-of-order window spans both).
pub(crate) fn eig_two(a: [&[C64]; 2], m: [usize; 2], vals: [&mut [C64]; 2], right: [&mut [C64]; 2], left: [&mut [C64]; 2]) -> Result<(), ()> {
    let (mut h0, mut q0) = eig_hess(a[0], m[0]);
    let (mut h1, mut q1) = eig_hess(a[1], m[1]);
    let (mut s0, mut s1) = ((m[0].max(1) - 1, 0usize, 0usize), (m[1].max(1) - 1, 0usize, 0usize));
    let (mut d0, mut d1) = (m[0] <= 1, m[1] <= 1);
    while !(d0 && d1) {
        if !d0 {
            d0 = eig_sweep(&mut h0, &mut q0, m[0], &mut s0)?;
        }
        if !d1 {
            d1 = eig_sweep(&mut h1, &mut q1, m[1], &mut s1)?;
        }
    }
    let [v0, v1] = vals;
    let [r0, r1] = right;
    let [l0, l1] = left;
    eig_post(&h0, &q0, m[0], v0, r0, l0)?;
    eig_post(&h1, &q1, m[1], v1, r1, l1)
}
pub(crate) static EIG_TWO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline(always)]
pub(crate) fn eig_hess(a: &[C64], n: usize) -> ([C64; 64], [C64; 64]) {
    const ULP: f64 = f64::EPSILON;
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
    let most = 30 * n;
    let (mut i, mut its, mut total) = *st;
    if i == 0 {
        return Ok(true);
    }
    let eigf = EIGF.load(std::sync::atomic::Ordering::Relaxed);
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
            // CHECK8 §6: the split searched at every subdiagonal of the active part (bit 2's "the last two only" left
            // an interior negligible subdiagonal unseen -- S2's blocks: no convergence in 30n sweeps).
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
            if EIG_COUNT.load(std::sync::atomic::Ordering::Relaxed) {
                EIG_SWEEPS.with(|c| {
                    let mut a = c.get();
                    a[if n == 3 { 0 } else { 2 }] += 1;
                    c.set(a);
                });
            }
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
                let u = if eigf & 4 != 0 { fast_root(at(&h, i - 1, i) * at(&h, i, i - 1)) } else { root(at(&h, i - 1, i)) * root(at(&h, i, i - 1)) };
                let su = u.a1();
                if su == 0.0 {
                    t
                } else {
                    let x = (at(&h, i - 1, i - 1) - t).scale(0.5);
                    let sx = x.a1();
                    let sc = su.max(sx);
                    let (xs, us) = (x.scale(1.0 / sc), u.scale(1.0 / sc));
                    let mut y = if eigf & 4 != 0 { fast_root(x * x + u * u) } else { root(xs * xs + us * us).scale(sc) };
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
                } else if eigf & 1 != 0 {
                    let (x2, y2) = (x.norm_sqr(), y.norm_sqr());
                    if x2 == 0.0 {
                        (0.0, y.conj().scale(1.0 / y2.sqrt()))
                    } else {
                        let t = 1.0 / (x2 * (x2 + y2)).sqrt();
                        (x2 * t, (x * y.conj()).scale(t))
                    }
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
    /// CHECK8 §6: a kernel failure of this thread's current step (the first one kept), taken by the step
    /// (`Step::attempt_mstep`) and reported as the step's failure -- never a panic, never a silent fallback.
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
        // LIMIT F round 27 (XAT0): at a stored node (dt = 0) the gap's Ω is zero: no Magnus part
        if self.has_coupling && !(dt == 0.0 && XAT0.load(std::sync::atomic::Ordering::Relaxed)) {
            // M(s_i): stored, or (small_store) made again from the phases at s_i
            let mut mbuf = [0.0f64; 128];
            let mprev: &[f64] = if self.small_store {
                let (mut p2, mut q2) = ([0.0f64; 40], [0.0f64; 40]);
                for p in 0..n {
                    p2[p] = self.lam[l.perm[p]].im * si0;
                    q2[p] = -self.lam[l.perm[p]].re * si0;
                }
                for k in 0..kc {
                    p2[n + k] = 0.0;
                    q2[n + k] = -inp.gk[k].1 * si0;
                }
                let (mut o2, mut w2) = ([0.0f64; 40], [0.0f64; 40]);
                cexp_batch(&p2[..n + kc], &q2[..n + kc], &mut o2[..n + kc], &mut w2[..n + kc]);
                let (mut pr2, mut pi2) = ([0.0f64; 64], [0.0f64; 64]);
                if si0 == 0.0 {
                    for k in 0..kc {
                        for e in 0..np {
                            pr2[e] += self.gp_re[k * np + e];
                            pi2[e] += self.gp_im[k * np + e];
                        }
                    }
                    for e in 0..np {
                        mbuf[e] = pr2[e];
                        mbuf[64 + e] = pi2[e];
                    }
                } else {
                    for k in 0..kc {
                        let (h_r, h_i) = (o2[n + k], w2[n + k]);
                        for e in 0..np {
                            let (g_r, g_i) = (self.gp_re[k * np + e], self.gp_im[k * np + e]);
                            pr2[e] += h_r * g_r - h_i * g_i;
                            pi2[e] += h_r * g_i + h_i * g_r;
                        }
                    }
                    for bi in 0..l.nb {
                        let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                        for r in 0..m {
                            let (er_a, ei_a) = (o2[so + r], w2[so + r]);
                            let m2 = 1.0 / (er_a * er_a + ei_a * ei_a);
                            let (a_r, a_i) = (er_a * m2, -ei_a * m2);
                            for c in 0..m {
                                let pi = po + r * m + c;
                                let (b_r, b_i) = (o2[so + c], w2[so + c]);
                                let (ur, ui) = (a_r * b_r - a_i * b_i, a_r * b_i + a_i * b_r);
                                mbuf[pi] = pr2[pi] * ur - pi2[pi] * ui;
                                mbuf[64 + pi] = pr2[pi] * ui + pi2[pi] * ur;
                            }
                        }
                    }
                }
                &mbuf
            } else {
                &self.node_m[i * 128..i * 128 + 128]
            };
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
            if GWALK.load(std::sync::atomic::Ordering::Relaxed) {
                // LIMIT_S part 4: the partial gap's e^Ω by the one implementation (its Ω₂ left out, as the explicit
                // kernel's search; at most its gap's share of the booked walk error)
                let mut wd = [0.0f64; 8];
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
                let (mut tr, mut tim) = ([0.0f64; 8], [0.0f64; 8]);
                tr[..m].copy_from_slice(&yr[so..so + m]);
                tim[..m].copy_from_slice(&yi[so..so + m]);
                for order in 1..=self.taylor {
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

// ---- limit study F: several trajectories through the same step's walk, lane-innermost (L = 1, 4, 8) ----

/// One trajectory set's walk data, lane-innermost: per pair / state / slot an [f64; L].
pub(crate) struct LaneWalk<const L: usize> {
    pub n: usize,
    pub np: usize,
    pub kc: usize,
    pub slots: usize,
    pub nodes: usize,
    pub blocks: Vec<(usize, usize, usize)>, // (state offset, size, pair offset)
    pub gr: Vec<[f64; L]>,                  // [kc][np]
    pub gi: Vec<[f64; L]>,
    pub vr: Vec<[f64; L]>, // [np]
    pub vi: Vec<[f64; L]>,
    pub er: Vec<[f64; L]>, // [node][n]
    pub ei: Vec<[f64; L]>,
    pub hr: Vec<[f64; L]>, // [node][kc]
    pub hi: Vec<[f64; L]>,
    pub wt: Vec<f64>, // [node]
    pub y0r: Vec<[f64; L]>,
    pub y0i: Vec<[f64; L]>,
    pub sr: Vec<[f64; L]>, // [slot][np]
    pub si: Vec<[f64; L]>,
    pub nrm: [f64; L],
}

#[inline(always)]
fn lane_walk_body<const L: usize>(w: &mut LaneWalk<L>) {
    let (n, np, kc, slots) = (w.n, w.np, w.kc, w.slots);
    let z = [0.0f64; L];
    let mut yr = [z; 8];
    let mut yi = [z; 8];
    yr[..n].copy_from_slice(&w.y0r[..n]);
    yi[..n].copy_from_slice(&w.y0i[..n]);
    let (mut mpr, mut mpi) = ([z; 64], [z; 64]);
    let (mut pr, mut pi_) = ([z; 64], [z; 64]);
    let (mut omr, mut omi) = ([z; 64], [z; 64]);
    let (mut rr, mut ri) = ([z; 64], [z; 64]);
    for s in w.sr.iter_mut().chain(w.si.iter_mut()) {
        *s = z;
    }
    for node in 0..w.nodes {
        let er = &w.er[node * n..node * n + n];
        let ei = &w.ei[node * n..node * n + n];
        let (mut ir, mut ii) = ([z; 8], [z; 8]);
        for j in 0..n {
            for l in 0..L {
                let m2 = 1.0 / (er[j][l] * er[j][l] + ei[j][l] * ei[j][l]);
                ir[j][l] = er[j][l] * m2;
                ii[j][l] = -ei[j][l] * m2;
            }
        }
        for p in 0..np {
            pr[p] = z;
            pi_[p] = z;
        }
        for k in 0..kc {
            let (h_r, h_i) = (w.hr[node * kc + k], w.hi[node * kc + k]);
            for p in 0..np {
                let (g_r, g_i) = (w.gr[k * np + p], w.gi[k * np + p]);
                for l in 0..L {
                    pr[p][l] += h_r[l] * g_r[l] - h_i[l] * g_i[l];
                    pi_[p][l] += h_r[l] * g_i[l] + h_i[l] * g_r[l];
                }
            }
        }
        for &(so, m, po) in &w.blocks {
            for r in 0..m {
                for c in 0..m {
                    let p = po + r * m + c;
                    for l in 0..L {
                        let (ur, ui) = (ir[so + r][l] * er[so + c][l] - ii[so + r][l] * ei[so + c][l], ir[so + r][l] * ei[so + c][l] + ii[so + r][l] * er[so + c][l]);
                        let (m_r, m_i) = (pr[p][l] * ur - pi_[p][l] * ui, pr[p][l] * ui + pi_[p][l] * ur);
                        omr[p][l] = m_r - mpr[p][l];
                        omi[p][l] = m_i - mpi[p][l];
                        mpr[p][l] = m_r;
                        mpi[p][l] = m_i;
                    }
                }
            }
        }
        for &(so, m, po) in &w.blocks {
            let (mut tr, mut ti) = ([z; 8], [z; 8]);
            tr[..m].copy_from_slice(&yr[so..so + m]);
            ti[..m].copy_from_slice(&yi[so..so + m]);
            for order in 1..=3 {
                let f = 1.0 / order as f64;
                let (mut ur, mut ui) = ([z; 8], [z; 8]);
                for r in 0..m {
                    let (mut ar, mut ai) = (z, z);
                    for c in 0..m {
                        let p = po + r * m + c;
                        for l in 0..L {
                            ar[l] += omr[p][l] * tr[c][l] - omi[p][l] * ti[c][l];
                            ai[l] += omr[p][l] * ti[c][l] + omi[p][l] * tr[c][l];
                        }
                    }
                    for l in 0..L {
                        ur[r][l] = ar[l] * f;
                        ui[r][l] = ai[l] * f;
                    }
                }
                for r in 0..m {
                    tr[r] = ur[r];
                    ti[r] = ui[r];
                    for l in 0..L {
                        yr[so + r][l] += ur[r][l];
                        yi[so + r][l] += ui[r][l];
                    }
                }
            }
        }
        let (mut zr, mut zi) = ([z; 8], [z; 8]);
        for j in 0..n {
            for l in 0..L {
                zr[j][l] = er[j][l] * yr[j][l] - ei[j][l] * yi[j][l];
                zi[j][l] = er[j][l] * yi[j][l] + ei[j][l] * yr[j][l];
            }
        }
        let mut nrm = z;
        for &(so, m, po) in &w.blocks {
            for r in 0..m {
                let (mut ar, mut ai) = (z, z);
                for c in 0..m {
                    let p = po + r * m + c;
                    for l in 0..L {
                        ar[l] += w.vr[p][l] * zr[so + c][l] - w.vi[p][l] * zi[so + c][l];
                        ai[l] += w.vr[p][l] * zi[so + c][l] + w.vi[p][l] * zr[so + c][l];
                    }
                }
                for l in 0..L {
                    nrm[l] += ar[l] * ar[l] + ai[l] * ai[l];
                }
            }
        }
        let wt = w.wt[node];
        let mut f = z;
        for l in 0..L {
            f[l] = wt / nrm[l];
        }
        for &(so, m, po) in &w.blocks {
            for r in 0..m {
                for c in 0..m {
                    let p = po + r * m + c;
                    for l in 0..L {
                        let (a_r, a_i) = (zr[so + r][l] * f[l], zi[so + r][l] * f[l]);
                        rr[p][l] = a_r * zr[so + c][l] + a_i * zi[so + c][l];
                        ri[p][l] = a_i * zr[so + c][l] - a_r * zi[so + c][l];
                    }
                }
            }
        }
        for s in 0..slots {
            let (cr, ci) = if s == 0 { ([1.0; L], z) } else { (w.hr[node * kc + s - 1], w.hi[node * kc + s - 1]) };
            for p in 0..np {
                for l in 0..L {
                    w.sr[s * np + p][l] += cr[l] * rr[p][l] - ci[l] * ri[p][l];
                    w.si[s * np + p][l] += cr[l] * ri[p][l] + ci[l] * rr[p][l];
                }
            }
        }
        w.nrm = nrm;
    }
}

pub(crate) fn lane_walk_plain<const L: usize>(w: &mut LaneWalk<L>) {
    lane_walk_body(w)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn lane_walk_avx2<const L: usize>(w: &mut LaneWalk<L>) {
    lane_walk_body(w)
}

/// The block's share of one node with the block size a constant (loops unrolled): M and Ω, the Taylor update,
/// z, x and its norm, ρ̂. `y*`, `e*`, `ie*` are the block's own states; `p*` its pairs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn lane_block<const M: usize, const L: usize>(
    yr: &mut [[f64; L]], yi: &mut [[f64; L]], er: &[[f64; L]], ei: &[[f64; L]], ir: &[[f64; L]], ii: &[[f64; L]],
    pr: &[[f64; L]], pi_: &[[f64; L]], mpr: &mut [[f64; L]], mpi: &mut [[f64; L]], vr: &[[f64; L]], vi: &[[f64; L]],
    rr: &mut [[f64; L]], ri: &mut [[f64; L]], nrm: &mut [f64; L], wt: f64, coupled: bool, last: bool,
) {
    let z = [0.0f64; L];
    let (yr, yi) = (&mut yr[..M], &mut yi[..M]);
    let (er, ei, ir, ii) = (&er[..M], &ei[..M], &ir[..M], &ii[..M]);
    if coupled {
        let mut omr = [[z; M]; M];
        let mut omi = [[z; M]; M];
        for r in 0..M {
            for c in 0..M {
                let p = r * M + c;
                for l in 0..L {
                    let (ur, ui) = (ir[r][l] * er[c][l] - ii[r][l] * ei[c][l], ir[r][l] * ei[c][l] + ii[r][l] * er[c][l]);
                    let (m_r, m_i) = (pr[p][l] * ur - pi_[p][l] * ui, pr[p][l] * ui + pi_[p][l] * ur);
                    omr[r][c][l] = m_r - mpr[p][l];
                    omi[r][c][l] = m_i - mpi[p][l];
                    mpr[p][l] = m_r;
                    mpi[p][l] = m_i;
                }
            }
        }
        let mut tr = [z; M];
        let mut ti = [z; M];
        tr.copy_from_slice(yr);
        ti.copy_from_slice(yi);
        for order in 1..=3 {
            let f = 1.0 / order as f64;
            let mut ur = [z; M];
            let mut ui = [z; M];
            for r in 0..M {
                for c in 0..M {
                    for l in 0..L {
                        ur[r][l] += omr[r][c][l] * tr[c][l] - omi[r][c][l] * ti[c][l];
                        ui[r][l] += omr[r][c][l] * ti[c][l] + omi[r][c][l] * tr[c][l];
                    }
                }
            }
            for r in 0..M {
                for l in 0..L {
                    tr[r][l] = ur[r][l] * f;
                    ti[r][l] = ui[r][l] * f;
                    yr[r][l] += tr[r][l];
                    yi[r][l] += ti[r][l];
                }
            }
        }
    }
    let mut zr = [z; M];
    let mut zi = [z; M];
    for j in 0..M {
        for l in 0..L {
            zr[j][l] = er[j][l] * yr[j][l] - ei[j][l] * yi[j][l];
            zi[j][l] = er[j][l] * yi[j][l] + ei[j][l] * yr[j][l];
        }
    }
    for r in 0..M {
        let (mut ar, mut ai) = (z, z);
        for c in 0..M {
            let p = r * M + c;
            for l in 0..L {
                ar[l] += vr[p][l] * zr[c][l] - vi[p][l] * zi[c][l];
                ai[l] += vr[p][l] * zi[c][l] + vi[p][l] * zr[c][l];
            }
        }
        for l in 0..L {
            nrm[l] += ar[l] * ar[l] + ai[l] * ai[l];
        }
    }
    if last {
        // ρ̂ needs the whole norm: the caller has summed every block's share first (wt/‖x‖² folded in by the caller)
        for r in 0..M {
            for c in 0..M {
                let p = r * M + c;
                for l in 0..L {
                    let (a_r, a_i) = (zr[r][l] * wt, zi[r][l] * wt);
                    rr[p][l] = a_r * zr[c][l] + a_i * zi[c][l];
                    ri[p][l] = a_i * zr[c][l] - a_r * zi[c][l];
                }
            }
        }
    }
}

#[inline(always)]
fn lane_walk2_body<const L: usize>(w: &mut LaneWalk<L>) {
    let (n, np, kc, slots) = (w.n, w.np, w.kc, w.slots);
    assert!(n == 8 && np == 34 && w.blocks == [(0, 3, 0), (3, 5, 9)]);
    let z = [0.0f64; L];
    let mut yr = [z; 8];
    let mut yi = [z; 8];
    yr.copy_from_slice(&w.y0r[..8]);
    yi.copy_from_slice(&w.y0i[..8]);
    let (mut mpr, mut mpi) = ([z; 34], [z; 34]);
    let (mut rr, mut ri) = ([z; 34], [z; 34]);
    for s in w.sr.iter_mut().chain(w.si.iter_mut()) {
        *s = z;
    }
    let coupled = kc > 0;
    for node in 0..w.nodes {
        let er = &w.er[node * 8..node * 8 + 8];
        let ei = &w.ei[node * 8..node * 8 + 8];
        let (mut ir, mut ii) = ([z; 8], [z; 8]);
        if coupled {
            for j in 0..8 {
                for l in 0..L {
                    let m2 = 1.0 / (er[j][l] * er[j][l] + ei[j][l] * ei[j][l]);
                    ir[j][l] = er[j][l] * m2;
                    ii[j][l] = -ei[j][l] * m2;
                }
            }
        }
        let (mut pr, mut pi_) = ([z; 34], [z; 34]);
        for k in 0..kc {
            let (h_r, h_i) = (w.hr[node * kc + k], w.hi[node * kc + k]);
            let (gr, gi) = (&w.gr[k * 34..k * 34 + 34], &w.gi[k * 34..k * 34 + 34]);
            for p in 0..34 {
                for l in 0..L {
                    pr[p][l] += h_r[l] * gr[p][l] - h_i[l] * gi[p][l];
                    pi_[p][l] += h_r[l] * gi[p][l] + h_i[l] * gr[p][l];
                }
            }
        }
        // the norm first (both blocks), then ρ̂ with wt/‖x‖²: two passes over z are cheaper than keeping z apart
        let mut nrm = z;
        let (y3r, y5r) = yr.split_at_mut(3);
        let (y3i, y5i) = yi.split_at_mut(3);
        let (mp3r, mp5r) = mpr.split_at_mut(9);
        let (mp3i, mp5i) = mpi.split_at_mut(9);
        let (rr3, rr5) = rr.split_at_mut(9);
        let (ri3, ri5) = ri.split_at_mut(9);
        lane_block::<3, L>(y3r, y3i, &er[..3], &ei[..3], &ir[..3], &ii[..3], &pr[..9], &pi_[..9], mp3r, mp3i, &w.vr[..9], &w.vi[..9], rr3, ri3, &mut nrm, 0.0, coupled, false);
        lane_block::<5, L>(y5r, y5i, &er[3..], &ei[3..], &ir[3..], &ii[3..], &pr[9..], &pi_[9..], mp5r, mp5i, &w.vr[9..], &w.vi[9..], rr5, ri5, &mut nrm, 0.0, coupled, false);
        let wt = w.wt[node];
        let mut f = z;
        for l in 0..L {
            f[l] = wt / nrm[l];
        }
        // ρ̂ = f·z z† (z recomputed per block from y: 8 products)
        for &(so, m) in &[(0usize, 3usize), (3, 5)] {
            let po = if so == 0 { 0 } else { 9 };
            let (mut zr, mut zi) = ([z; 8], [z; 8]);
            for j in 0..m {
                for l in 0..L {
                    zr[j][l] = er[so + j][l] * yr[so + j][l] - ei[so + j][l] * yi[so + j][l];
                    zi[j][l] = er[so + j][l] * yi[so + j][l] + ei[so + j][l] * yr[so + j][l];
                }
            }
            for r in 0..m {
                for c in 0..m {
                    let p = po + r * m + c;
                    for l in 0..L {
                        let (a_r, a_i) = (zr[r][l] * f[l], zi[r][l] * f[l]);
                        rr[p][l] = a_r * zr[c][l] + a_i * zi[c][l];
                        ri[p][l] = a_i * zr[c][l] - a_r * zi[c][l];
                    }
                }
            }
        }
        for s in 0..slots {
            let (cr, ci) = if s == 0 { ([1.0; L], z) } else { (w.hr[node * kc + s - 1], w.hi[node * kc + s - 1]) };
            let (sr, si) = (&mut w.sr[s * 34..s * 34 + 34], &mut w.si[s * 34..s * 34 + 34]);
            for p in 0..34 {
                for l in 0..L {
                    sr[p][l] += cr[l] * rr[p][l] - ci[l] * ri[p][l];
                    si[p][l] += cr[l] * ri[p][l] + ci[l] * rr[p][l];
                }
            }
        }
        w.nrm = nrm;
    }
}

pub(crate) fn lane_walk2_plain<const L: usize>(w: &mut LaneWalk<L>) {
    lane_walk2_body(w)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn lane_walk2_avx2<const L: usize>(w: &mut LaneWalk<L>) {
    lane_walk2_body(w)
}

/// The eigen-decomposition of a block refined from the previous step's (`v`, `w` hold it on entry, block-local, row by
/// row, stride m): A = W(G − cI)V, X_pq = A_pq/(A_qq − A_pp), V ← V(1 + X), W ← (1 − X + X²)W, until the largest
/// off-diagonal |A_pq| is at the rounding of A; one Newton–Schulz step W ← W(2 − VW) at the end. Err (the caller
/// falls back to `eig_small`) where some |A_pq| ≥ 0.3·|A_qq − A_pp| or after 6 rounds. Returns the rounds.
pub(crate) fn eig_warm(a: &[C64], m: usize, vals: &mut [C64], v: &mut [C64], w: &mut [C64]) -> Result<usize, ()> {
    let mm = m * m;
    let mut t = [C64::ZERO; 64];
    let mut ah = [C64::ZERO; 64];
    let mat = |x: &[C64], y: &[C64], out: &mut [C64]| {
        for r in 0..m {
            for c in 0..m {
                let mut s = C64::ZERO;
                for k in 0..m {
                    s = s.mul_add(x[r * m + k], y[k * m + c]);
                }
                out[r * m + c] = s;
            }
        }
    };
    let scale = a[..mm].iter().map(|z| z.abs()).fold(0.0, f64::max).max(1e-300);
    for round in 0..7 {
        mat(&a[..mm], &v[..mm], &mut t[..mm]);
        mat(&w[..mm], &t[..mm], &mut ah[..mm]);
        let mut off = 0.0f64;
        let mut ratio = 0.0f64;
        for p in 0..m {
            for q in 0..m {
                if p != q {
                    let gap = (ah[q * m + q] - ah[p * m + p]).abs();
                    off = off.max(ah[p * m + q].abs());
                    ratio = ratio.max(ah[p * m + q].abs() / gap.max(1e-300));
                }
            }
        }
        if off <= 64.0 * f64::EPSILON * scale {
            for p in 0..m {
                vals[p] = ah[p * m + p];
            }
            // W ← W(2 − VW)
            mat(&v[..mm], &w[..mm], &mut t[..mm]);
            for p in 0..m {
                for q in 0..m {
                    t[p * m + q] = -t[p * m + q] + if p == q { C64::real(2.0) } else { C64::ZERO };
                }
            }
            mat(&w[..mm], &t[..mm], &mut ah[..mm]);
            w[..mm].copy_from_slice(&ah[..mm]);
            return Ok(round);
        }
        if ratio >= 0.3 || round == 6 {
            return Err(());
        }
        let mut x = [C64::ZERO; 64];
        for p in 0..m {
            for q in 0..m {
                if p != q {
                    x[p * m + q] = ah[p * m + q] / (ah[q * m + q] - ah[p * m + p]);
                }
            }
        }
        // V ← V(1 + X)
        mat(&v[..mm], &x[..mm], &mut t[..mm]);
        for e in 0..mm {
            v[e] += t[e];
        }
        // W ← (1 − X + X²)W
        let mut x2 = [C64::ZERO; 64];
        mat(&x[..mm], &x[..mm], &mut x2[..mm]);
        for e in 0..mm {
            x2[e] -= x[e];
        }
        mat(&x2[..mm], &w[..mm], &mut t[..mm]);
        for e in 0..mm {
            w[e] += t[e];
        }
    }
    Err(())
}

// ---- limit study F, way A: the beats folded (the secular second order into a slow generator), the force by its
// sideband components, each integrated analytically (Filon on a slow envelope) ----

impl Kernel {
    /// Way A after the decomposition and the couplings (`run`'s steps 1–2): y = (1 + K(t))u with K the first-order
    /// micromotion of the regular entries (K = Σ ĝ e^{iωt}/(iω)); u under the slow generator A_s + B, A_s the small
    /// entries and B the secular part of A_f·K (pairs of entries whose harmonic indices add to 0); the dropped
    /// oscillating second order booked by its first-order size (the two-layer estimate). The force: z_a = Σ_α c_α
    /// H_{kα}E_{jα}u_{jα}, so H_s z_a z̄_b/N = Σ_{α,β} c_α c̄_β e^{−iΔt} g_{jl}(t) with Δ = ν_s + ν_{kα} − ν_{kβ} +
    /// Re(λ_j − λ_l) and g_{jl} = u_j ū_l |E_j||E_l|/‖x‖² slow; each term by its Legendre coefficients and j_l(−Δτ/2).
    pub(crate) fn walk_a(&mut self, inp: &StepIn) {
        let n = inp.n;
        let nn = n * n;
        let tau = inp.tau;
        let kc = inp.gk.len();
        let slots = inp.grads.len();
        let om0 = inp.harmonic;
        let idx: Vec<i64> = inp.gk.iter().map(|g| if om0 > 0.0 { (g.1 / om0).round() as i64 } else { 0 }).collect();
        // the regular entries (a, b, k, c = ĝ/(iω), g = ĝ, ω)
        let mut reg: Vec<(usize, usize, usize, C64, C64, C64)> = Vec::new();
        for ki in 0..kc {
            for &(a, b) in &self.pairs {
                let (a, b) = (a as usize, b as usize);
                let c = self.gp[ki * nn + a * n + b];
                if c != C64::ZERO {
                    let omega = self.lam[a] - self.lam[b] - C64::real(inp.gk[ki].1);
                    reg.push((a, b, ki, c, self.ga[ki * nn + a * n + b], omega));
                }
            }
        }
        // y0 = W x0; u0 = (1 + K(0))⁻¹ y0
        let mut y0 = vec![C64::ZERO; n];
        for &(a, p) in &self.pairs {
            y0[a as usize] = y0[a as usize].mul_add(self.w[a as usize * n + p as usize], inp.x0[p as usize]);
        }
        let mut k0 = vec![C64::ZERO; nn];
        for p in 0..n {
            k0[p * n + p] = C64::ONE;
        }
        for &(a, b, _, c, _, _) in &reg {
            k0[a * n + b] += c;
        }
        let u0 = solve(&k0, &y0, n);
        // the slow generator's entries: (a, c, coef, ω) -- the small entries, then B
        let mut slow: Vec<(usize, usize, C64, C64)> = self.small.iter().map(|&(a, b, _, g, om)| (a as usize, b as usize, g, om)).collect();
        let nsmall = slow.len();
        let mut est = 0.0f64;
        for &(a, b, k1, _, g1, w1) in &reg {
            for &(b2, c, k2, c2, _, w2) in &reg {
                if b2 != b {
                    continue;
                }
                let coef = g1 * c2;
                let om = w1 + w2;
                if idx[k1] + idx[k2] == 0 {
                    slow.push((a, c, coef.scale(self.b_scale), om));
                } else {
                    // oscillating second order: its integral's size, |coef|·2/|ω| (relative to the amplitude below)
                    est += coef.abs() * 2.0 / om.abs().max(1e-300) * u0[c].abs();
                }
            }
            // [A_s, K]: the small entries times this one
            for &(sa, sb, _, sg, sw) in &self.small {
                if sb as usize == a {
                    est += (sg * self.gp[k1 * nn + a * n + b]).abs() * 2.0 / (sw + w1).abs().max(1e-300) * u0[b].abs();
                }
                if sa as usize == b {
                    est += (self.gp[k1 * nn + a * n + b] * sg).abs() * 2.0 / (sw + w1).abs().max(1e-300) * u0[sb as usize].abs();
                }
            }
        }
        let unorm = u0.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        self.est_a = est / unorm.max(1e-300);
        self.n_b = slow.len() - nsmall;
        // the rule: the envelope's own rate -- the decay and the slow entries' size; no beat in it
        let decay = 2.0 * (0..n).map(|p| self.lam[p].im.abs()).fold(0.0, f64::max);
        let rate: f64 = (0..n).map(|a| slow.iter().filter(|e| e.0 == a).map(|e| e.2.abs()).sum::<f64>()).fold(0.0, f64::max);
        if self.table.as_ref().map_or(true, |t| t.tol != inp.tol) {
            self.table = Some(RuleTable::shared(inp.tol));
        }
        let kappa = 0.5 * (decay + 2.0 * rate) * tau;
        let m = self.table.as_ref().unwrap().interp_points(kappa).max(self.force_points);
        self.points = m;
        let rule = crate::quadrature::rule(m);
        let mut times: Vec<f64> = rule.nodes.iter().map(|t| 0.5 * tau * (t + 1.0)).collect();
        let ng = times.len();
        times.push(0.5 * tau);
        times.push(tau);
        // order of the walk: by time
        let mut order: Vec<usize> = (0..times.len()).collect();
        order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
        // the walk of u; at each time y = (1 + K)u, z = E∘y, x = V z
        let mut u = u0.clone();
        let mut t_prev = 0.0;
        let mut us = vec![C64::ZERO; times.len() * n];
        let mut nrm_at = vec![0.0f64; times.len()];
        let mut emag = vec![0.0f64; times.len() * n];
        let norm0: f64 = inp.x0.iter().map(|c| c.norm_sqr()).sum();
        let mut om = vec![C64::ZERO; nn];
        let mut tmp = vec![C64::ZERO; n];
        let mut tmp2 = vec![C64::ZERO; n];
        let e_at = |p: usize, t: f64| C64::new(self.lam[p].im * t, -self.lam[p].re * t).exp();
        let eiw = |w: C64, t: f64| C64::new(-w.im * t, w.re * t).exp();
        for &ti in &order {
            let t = times[ti];
            let h = t - t_prev;
            if h != 0.0 {
                // Ω₁ of the slow entries over [t_prev, t], exactly
                for e in om.iter_mut() {
                    *e = C64::ZERO;
                }
                for &(a, c, coef, w) in &slow {
                    let z = C64::new(-w.im * h, w.re * h);
                    let phi = if z.abs() < 0.05 {
                        let (mut s, mut term) = (C64::ONE, C64::ONE);
                        for k in 1..10 {
                            term = term * z.scale(1.0 / (k + 1) as f64);
                            s += term;
                        }
                        s.scale(h)
                    } else {
                        (z.exp() - C64::ONE) / C64::new(-w.im, w.re)
                    };
                    om[a * n + c] += coef * eiw(w, t_prev) * phi;
                }
                tmp.copy_from_slice(&u);
                for order_t in 1..=3 {
                    for p in 0..n {
                        tmp2[p] = C64::ZERO;
                    }
                    for &(a, c) in &self.pairs {
                        let (a, c) = (a as usize, c as usize);
                        tmp2[a] = tmp2[a].mul_add(om[a * n + c], tmp[c]);
                    }
                    let f = 1.0 / order_t as f64;
                    for p in 0..n {
                        tmp[p] = tmp2[p].scale(f);
                        u[p] += tmp[p];
                    }
                }
            }
            t_prev = t;
            // y = (1 + K(t))u, x = V E y
            let mut y = u.clone();
            for &(a, b, _, c, _, w) in &reg {
                y[a] = y[a].mul_add(c * eiw(w, t), u[b]);
            }
            let z: Vec<C64> = (0..n).map(|p| e_at(p, t) * y[p]).collect();
            let mut x = vec![C64::ZERO; n];
            for &(r, a) in &self.pairs {
                x[r as usize] = x[r as usize].mul_add(self.v[r as usize * n + a as usize], z[a as usize]);
            }
            let nr: f64 = x.iter().map(|c| c.norm_sqr()).sum();
            us[ti * n..ti * n + n].copy_from_slice(&u);
            nrm_at[ti] = nr;
            for p in 0..n {
                emag[ti * n + p] = (self.lam[p].im * t).exp();
            }
            if ti == ng {
                self.x_mid = x.clone();
            } else if ti == ng + 1 {
                self.x_end = x.clone();
                self.law = (nr / norm0).ln();
            }
        }
        // the Legendre coefficients of the envelopes g_jl (j, l in one block) on the Gauss nodes
        if self.leg_m != m {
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
        let mut coefs = vec![C64::ZERO; nn * m];
        for &(j, l) in &self.pairs {
            let (j, l) = (j as usize, l as usize);
            for i in 0..ng {
                let g = us[i * n + j] * us[i * n + l].conj() * (emag[i * n + j] * emag[i * n + l] / nrm_at[i]);
                for ll in 0..m {
                    coefs[(j * n + l) * m + ll] += g.scale(self.leg[i * m + ll]);
                }
            }
        }
        // the components of each state: (j, the sideband's slot or none, c)
        let mut comps: Vec<Vec<(usize, Option<usize>, C64)>> = (0..n).map(|a| vec![(a, None, C64::ONE)]).collect();
        for &(a, b, k, c, _, _) in &reg {
            comps[a].push((b, Some(k), c));
        }
        // the screen: a term's bound against tol·|kick| (booked), as the pairs' (§12.3)
        let amp: Vec<f64> = (0..n).map(|p| u0[p].abs() * (self.lam[p].im.abs() * tau).exp().max(1.0)).collect();
        let colnorm: Vec<f64> = (0..n).map(|a| inp.blocks[self.block_of[a]].iter().map(|&r| self.v[r * n + a].abs()).sum::<f64>()).collect();
        let mut gmax = 0.0f64;
        for gr in &inp.grads {
            for gi in gr {
                for &(p, q) in &self.pairs {
                    gmax = gmax.max(gi[p as usize * n + q as usize].abs());
                }
            }
        }
        let n_min = norm0 * (-decay * tau).exp();
        let kscale = inp.kick_scale.unwrap_or(1.0);
        let per = slots as f64 * tau / n_min * gmax;
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        let mut bcache: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
        let mut bvals: Vec<f64> = Vec::new();
        let mut bes = Vec::new();
        let (mut nterms, mut booked) = (0usize, 0.0f64);
        for &(a, b) in &self.pairs {
            let (a, b) = (a as usize, b as usize);
            for &(j, ka, ca) in &comps[a] {
                for &(l, kb, cb) in &comps[b] {
                    let size = per * colnorm[a] * colnorm[b] * ca.abs() * cb.abs() * amp[j] * amp[l];
                    if size <= inp.tol * kscale && !(ka.is_none() && kb.is_none()) {
                        booked += size;
                        continue;
                    }
                    let base = (j * n + l) * m;
                    let cab = ca * cb.conj();
                    let nu_a = ka.map_or(0.0, |k| inp.gk[k].1);
                    let nu_b = kb.map_or(0.0, |k| inp.gk[k].1);
                    for si in 0..slots {
                        let (nu_s, ps) = if si == 0 { (0.0, C64::ONE) } else { (inp.gk[si - 1].1, inp.gk[si - 1].2) };
                        let delta = nu_s + nu_a - nu_b + (self.lam[j] - self.lam[l]).re;
                        let kappa = -delta * tau * 0.5;
                        let key = kappa.to_bits();
                        let at = *bcache.entry(key).or_insert_with(|| {
                            spherical_bessels(kappa, m, &mut bes);
                            let at = bvals.len();
                            bvals.extend_from_slice(&bes[..m]);
                            at
                        });
                        let jl = &bvals[at..at + m];
                        let (mut sr, mut si_) = (0.0f64, 0.0f64);
                        let mut acc = C64::ZERO;
                        for ll in 0..m {
                            let v = coefs[base + ll].scale(jl[ll]);
                            // i^l
                            acc += match ll % 4 {
                                0 => v,
                                1 => C64::new(-v.im, v.re),
                                2 => -v,
                                _ => C64::new(v.im, -v.re),
                            };
                        }
                        let _ = (&mut sr, &mut si_);
                        let shift = C64::cis(-delta * tau * 0.5).scale(0.5 * tau);
                        self.sums[si * nn + a * n + b] += ps * cab * shift * acc;
                        nterms += 1;
                    }
                }
            }
        }
        self.n_terms_a = nterms;
        self.n_bessel_a = bvals.len() / m.max(1);
        self.booked_abs = booked;
    }
}

/// x = A⁻¹ b for a small dense A (n × n, row by row), Gaussian elimination with partial pivots.
fn solve(a: &[C64], b: &[C64], n: usize) -> Vec<C64> {
    let mut m = a.to_vec();
    let mut x = b.to_vec();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| m[i * n + k].abs().total_cmp(&m[j * n + k].abs())).unwrap();
        if p != k {
            for c in 0..n {
                m.swap(k * n + c, p * n + c);
            }
            x.swap(k, p);
        }
        let d = m[k * n + k];
        for i in k + 1..n {
            let f = m[i * n + k] / d;
            if f == C64::ZERO {
                continue;
            }
            for c in k..n {
                let v = m[k * n + c];
                m[i * n + c] -= f * v;
            }
            let v = x[k];
            x[i] -= f * v;
        }
    }
    for k in (0..n).rev() {
        let mut s = x[k];
        for c in k + 1..n {
            s -= m[k * n + c] * x[c];
        }
        x[k] = s / m[k * n + k];
    }
    x
}

impl Kernel {
    /// `run`'s step 8 on the sums as they stand.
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
        FILON_SKIP.with(|c| c.set(c.get() + if self.filon.is_empty() { 1 << 32 } else { 1 << 48 }));
        if !self.filon.is_empty() && !FILON_PARTIAL.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        if !self.filon.is_empty() {
            // the Filon pairs' partial integrals by parts need |κ| well above the polynomial's degree
            let m = self.points;
            let tau = inp.tau;
            let least = self.filon.iter().map(|&(a, b)| ((self.lam[a as usize] - self.lam[b as usize]).re * tau * 0.5).abs()).fold(f64::INFINITY, f64::min);
            if least < (m * m) as f64 * FILON_MARGIN.with(|c| c.get()) || m > 64 || self.filon.len() > 64 {
                FILON_SKIP.with(|c| c.set(c.get() + 1));
                return false;
            }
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
        if !self.filon.is_empty() {
            self.filon_prefix(inp, u);
        }
        self.kick_from_sums(inp, slots);
        true
    }

    /// The Filon pairs' sums over [−1, u] (LIMIT F round 15): the envelope g's interpolant on the walk's Gauss nodes,
    /// g = Σ_l a_l P_l, integrated against e^{iκt} by parts -- exact for the polynomial:
    /// ∫_{−1}^{u} g e^{iκt} dt = [e^{iκt} Σ_j (−1)^j g^{(j)}(t)/(iκ)^{j+1}]_{−1}^{u}, P_l^{(j)} by
    /// P_{l+1}^{(j)} = P_{l−1}^{(j)} + (2l + 1)P_l^{(j−1)}; per pair the node weights W_i = ½Σ_l leg_il q_l.
    fn filon_prefix(&mut self, inp: &StepIn, u: f64) {
        let n = inp.n;
        let nn = n * n;
        let slots = inp.grads.len();
        let m = self.points;
        let tau = inp.tau;
        let nt = self.times.len();
        // D[j][l] = P_l^{(j)}(x) at x = u and x = −1, j, l < m
        let dtab = |x: f64, d: &mut [f64]| {
            for v in d.iter_mut().take(m * m) {
                *v = 0.0;
            }
            let (mut p0, mut p1) = (1.0f64, x);
            d[0] = 1.0;
            if m > 1 {
                d[1] = x;
            }
            for l in 1..m.saturating_sub(1) {
                let p2 = ((2 * l + 1) as f64 * x * p1 - l as f64 * p0) / (l + 1) as f64;
                p0 = p1;
                p1 = p2;
                d[l + 1] = p2;
            }
            for j in 1..m {
                if j == 1 && m > 1 {
                    d[j * m + 1] = 1.0;
                }
                for l in 1..m - 1 {
                    d[j * m + l + 1] = d[j * m + l - 1] + (2 * l + 1) as f64 * d[(j - 1) * m + l];
                }
            }
        };
        let on = self.timing;
        let mut sclock = std::time::Instant::now();
        kst(16, 1);
        let small = PFAST.load(std::sync::atomic::Ordering::Relaxed);
        let (mut du, mut dl, mut wts) = if small { PBUF.with(|b| std::mem::take(&mut *b.borrow_mut())) } else { (Vec::new(), Vec::new(), Vec::new()) };
        du.clear();
        dl.clear();
        wts.clear();
        // without PFAST: the sizes the stack arrays had (4096 numbers each, 64 pairs), zeroed as they were
        du.resize(if small { m * m } else { 4096 }, 0.0);
        dl.resize(if small { m * m } else { 4096 }, 0.0);
        wts.resize(if small { self.filon.len() } else { 64 }, [C64::ZERO; 64]);
        dtab(u, &mut du);
        dtab(-1.0, &mut dl);
        // PFAST: the Gauss-branch pairs on one node table of the most points any of them needs (more points only
        // resolve e^{iκt} better): nodes on [−1, u], weights, P_l there (reciprocals, no division) -- once a call
        let pfast = PFAST.load(std::sync::atomic::Ordering::Relaxed);
        let fcheck = FCHECK.load(std::sync::atomic::Ordering::Relaxed);
        let half = 0.5 * (u + 1.0);
        let mut kmax = 0usize;
        for &(a, b) in &self.filon {
            let kappa = -(self.lam[a as usize] - self.lam[b as usize]).re * tau * 0.5;
            if kappa.abs() < (m * m) as f64 {
                kmax = kmax.max((((kappa.abs() * half + m as f64) * 0.5) as usize + 8).min(KCAP_Q));
            }
        }
        let (mut gt, mut gw, mut gp) = (Vec::new(), Vec::new(), Vec::new());
        if pfast && kmax > 0 {
            let r = crate::quadrature::rule(kmax);
            for (t0, w0) in r.nodes.iter().zip(&r.weights) {
                gt.push(-1.0 + half * (t0 + 1.0));
                gw.push(w0 * half);
            }
            // gp[l * kmax + k] = P_l(t_k)
            gp.resize(m * kmax, 0.0);
            let mut rec = [0.0f64; 66];
            for l in 1..m {
                rec[l] = 1.0 / (l + 1) as f64;
            }
            for k in 0..kmax {
                let t = gt[k];
                let (mut p0, mut p1) = (1.0f64, t);
                gp[k] = 1.0;
                if m > 1 {
                    gp[kmax + k] = t;
                }
                for l in 1..m.saturating_sub(1) {
                    let p2 = ((2 * l + 1) as f64 * t * p1 - l as f64 * p0) * rec[l];
                    p0 = p1;
                    p1 = p2;
                    gp[(l + 1) * kmax + k] = p2;
                }
            }
        }
        let (mut er_, mut ei_) = (vec![0.0f64; kmax], vec![0.0f64; kmax]);
        let zeros = vec![0.0f64; kmax];
        let mut targ = vec![0.0f64; kmax];
        ksub(on, 18, &mut sclock);
        for (fi, &(a, b)) in self.filon.iter().enumerate() {
            let (a, b) = (a as usize, b as usize);
            let delta = (self.lam[a] - self.lam[b]).re;
            if let Some(rj) = self.filon[..fi].iter().position(|&(c, d)| c as usize == b && d as usize == a) {
                for i in 0..m {
                    wts[fi][i] = wts[rj][i].conj();
                }
            } else {
                let kappa = -delta * tau * 0.5;
                let mut q = [C64::ZERO; 64];
                if pfast && kappa.abs() < (m * m) as f64 {
                    for k in 0..kmax {
                        targ[k] = kappa * gt[k];
                    }
                    cexp_batch2(&zeros, &targ, &mut er_, &mut ei_);
                    for l in 0..m {
                        let row = &gp[l * kmax..(l + 1) * kmax];
                        let (mut sr, mut si_) = (0.0f64, 0.0f64);
                        for k in 0..kmax {
                            let wp = gw[k] * row[k];
                            sr += wp * er_[k];
                            si_ += wp * ei_[k];
                        }
                        q[l] = C64::new(sr, si_);
                    }
                    kst(17, kmax as u64);
                    FILON_QUAD.with(|c| c.set(c.get() + 1));
                    if fcheck {
                        let kk = (((kappa.abs() * half + m as f64) * 0.5) as usize + 8).min(KCAP_Q);
                        let r = crate::quadrature::rule(kk);
                        let mut q0 = [C64::ZERO; 64];
                        for (t0, w0) in r.nodes.iter().zip(&r.weights) {
                            let t = -1.0 + half * (t0 + 1.0);
                            let e = C64::cis(kappa * t).scale(w0 * half);
                            let (mut p0, mut p1) = (1.0f64, t);
                            q0[0] += e;
                            if m > 1 {
                                q0[1] += e.scale(t);
                            }
                            for l in 1..m.saturating_sub(1) {
                                let p2 = ((2 * l + 1) as f64 * t * p1 - l as f64 * p0) / (l + 1) as f64;
                                p0 = p1;
                                p1 = p2;
                                q0[l + 1] += e.scale(p2);
                            }
                        }
                        let sc = q0[..m].iter().fold(1e-300f64, |x, z| x.max(z.abs()));
                        let worst = (0..m).map(|l| (q[l] - q0[l]).abs()).fold(0.0, f64::max) / sc;
                        FCHK.with(|c| {
                            let mut v = c.get();
                            v[1] = v[1].max(worst);
                            c.set(v);
                        });
                    }
                    ksub(on, 19, &mut sclock);
                } else if kappa.abs() < (m * m) as f64 {
                    // by parts is ill-conditioned here: q_l = ∫_{−1}^{u} P_l e^{iκt} by a Gauss rule on [−1, u] that
                    // resolves e^{iκt} (its own tail below the round-off: K ≥ (|κ|(1 + u)/2 + m)/2 + 8)
                    let half = 0.5 * (u + 1.0);
                    let kk = (((kappa.abs() * half + m as f64) * 0.5) as usize + 8).min(KCAP_Q);
                    let r = crate::quadrature::rule(kk);
                    for (t0, w0) in r.nodes.iter().zip(&r.weights) {
                        let t = -1.0 + half * (t0 + 1.0);
                        let e = C64::cis(kappa * t).scale(w0 * half);
                        let (mut p0, mut p1) = (1.0f64, t);
                        q[0] += e;
                        if m > 1 {
                            q[1] += e.scale(t);
                        }
                        for l in 1..m.saturating_sub(1) {
                            let p2 = ((2 * l + 1) as f64 * t * p1 - l as f64 * p0) / (l + 1) as f64;
                            p0 = p1;
                            p1 = p2;
                            q[l + 1] += e.scale(p2);
                        }
                    }
                    FILON_QUAD.with(|c| c.set(c.get() + 1));
                    kst(17, ((((kappa.abs() * half + m as f64) * 0.5) as usize + 8).min(KCAP_Q)) as u64);
                    ksub(on, 19, &mut sclock);
                } else {
                // c_j(x) = e^{iκx}(−1)^j/(iκ)^{j+1}
                let ik = C64::new(0.0, kappa);
                let inv = C64::ONE / ik;
                let (eu, el) = (C64::cis(kappa * u), C64::cis(-kappa));
                let mut cj = inv;
                for j in 0..m {
                    let (cu, cl) = (eu * cj, el * cj);
                    for l in 0..m {
                        q[l] += cu.scale(du[j * m + l]) - cl.scale(dl[j * m + l]);
                    }
                    cj = -(cj * inv);
                }
                kst(23, 1);
                ksub(on, 20, &mut sclock);
                }
                for i in 0..m {
                    let row = &self.leg[i * m..(i + 1) * m];
                    let mut acc = C64::ZERO;
                    for l in 0..m {
                        acc += q[l].scale(0.5 * row[l]);
                    }
                    wts[fi][i] = acc;
                }
                ksub(on, 21, &mut sclock);
            }
            let shift = C64::cis(-delta * tau * 0.5).scale(0.5 * tau);
            for si in 0..slots {
                let env = &self.env[(fi * slots + si) * (nt + 1)..];
                let mut acc = C64::ZERO;
                for i in 0..m {
                    acc = acc.mul_add(wts[fi][i], env[i]);
                }
                self.sums[si * nn + a * n + b] += shift * acc;
            }
            ksub(on, 22, &mut sclock);
        }
        if small {
            PBUF.with(|b| *b.borrow_mut() = (du, dl, wts));
        }
    }

    /// LIMIT F: the Filon pairs' partial weights W_i(u) (∫ over [−1, u]) per pair, as `filon_prefix` makes them.
    pub(crate) fn filon_wts(&self, tau: f64, u: f64, wts: &mut [[C64; 64]; 64]) {
        let m = self.points;

        // D[j][l] = P_l^{(j)}(x) at x = u and x = −1, j, l < m
        let dtab = |x: f64, d: &mut [f64; 4096]| {
            for v in d.iter_mut().take(m * m) {
                *v = 0.0;
            }
            let (mut p0, mut p1) = (1.0f64, x);
            d[0] = 1.0;
            if m > 1 {
                d[1] = x;
            }
            for l in 1..m.saturating_sub(1) {
                let p2 = ((2 * l + 1) as f64 * x * p1 - l as f64 * p0) / (l + 1) as f64;
                p0 = p1;
                p1 = p2;
                d[l + 1] = p2;
            }
            for j in 1..m {
                if j == 1 && m > 1 {
                    d[j * m + 1] = 1.0;
                }
                for l in 1..m - 1 {
                    d[j * m + l + 1] = d[j * m + l - 1] + (2 * l + 1) as f64 * d[(j - 1) * m + l];
                }
            }
        };
        let (mut du, mut dl) = ([0.0f64; 4096], [0.0f64; 4096]);
        dtab(u, &mut du);
        dtab(-1.0, &mut dl);
        for (fi, &(a, b)) in self.filon.iter().enumerate() {
            let (a, b) = (a as usize, b as usize);
            let delta = (self.lam[a] - self.lam[b]).re;
            if let Some(rj) = self.filon[..fi].iter().position(|&(c, d)| c as usize == b && d as usize == a) {
                for i in 0..m {
                    wts[fi][i] = wts[rj][i].conj();
                }
            } else {
                let kappa = -delta * tau * 0.5;
                let mut q = [C64::ZERO; 64];
                if kappa.abs() < (m * m) as f64 {
                    // by parts is ill-conditioned here: q_l = ∫_{−1}^{u} P_l e^{iκt} by a Gauss rule on [−1, u] that
                    // resolves e^{iκt} (its own tail below the round-off: K ≥ (|κ|(1 + u)/2 + m)/2 + 8)
                    let half = 0.5 * (u + 1.0);
                    let kk = (((kappa.abs() * half + m as f64) * 0.5) as usize + 8).min(KCAP_Q);
                    let r = crate::quadrature::rule(kk);
                    for (t0, w0) in r.nodes.iter().zip(&r.weights) {
                        let t = -1.0 + half * (t0 + 1.0);
                        let e = C64::cis(kappa * t).scale(w0 * half);
                        let (mut p0, mut p1) = (1.0f64, t);
                        q[0] += e;
                        if m > 1 {
                            q[1] += e.scale(t);
                        }
                        for l in 1..m.saturating_sub(1) {
                            let p2 = ((2 * l + 1) as f64 * t * p1 - l as f64 * p0) / (l + 1) as f64;
                            p0 = p1;
                            p1 = p2;
                            q[l + 1] += e.scale(p2);
                        }
                    }
                    FILON_QUAD.with(|c| c.set(c.get() + 1));
                } else {
                // c_j(x) = e^{iκx}(−1)^j/(iκ)^{j+1}
                let ik = C64::new(0.0, kappa);
                let inv = C64::ONE / ik;
                let (eu, el) = (C64::cis(kappa * u), C64::cis(-kappa));
                let mut cj = inv;
                for j in 0..m {
                    let (cu, cl) = (eu * cj, el * cj);
                    for l in 0..m {
                        q[l] += cu.scale(du[j * m + l]) - cl.scale(dl[j * m + l]);
                    }
                    cj = -(cj * inv);
                }
                }
                for i in 0..m {
                    let row = &self.leg[i * m..(i + 1) * m];
                    let mut acc = C64::ZERO;
                    for l in 0..m {
                        acc += q[l].scale(0.5 * row[l]);
                    }
                    wts[fi][i] = acc;
                }
            }
        }
    }
}

impl Kernel {
    /// The piece after a jump at s* from the walk's own gaps, on the stack (LIMIT F round 14): the state-independent
    /// Ω₁ and A of every gap carry y_new from s* to every later node and back to every earlier one (the partial gaps
    /// at s* with their own Ω₂ from A(s*)); Ω₂ from the gap's start state as the walk does; the force over [s*, τ] by
    /// the walk's Gauss nodes with W_i(1) − W_i(u*) (an interpolation: needs interp-level nodes for the kernel's
    /// accuracy, `REM_GATE`); the law ln(N(τ)/N(s*)); x at τ/2 and τ. None with Filon pairs or the small store.
    pub fn remainder(&mut self, inp: &StepIn, sstar: f64, x_new: &[C64]) -> Option<()> {
        let with_filon = !self.filon.is_empty();
        if (with_filon && !FILON_PARTIAL.load(std::sync::atomic::Ordering::Relaxed)) || self.small_store || self.points > 64 || self.filon.len() > 64 {
            return None;
        }
        let tau = inp.tau;
        if REM_GATE.load(std::sync::atomic::Ordering::Relaxed) {
            let table = self.table.as_ref()?;
            if self.points < table.interp_points(self.kappa_rate * tau) {
                return None;
            }
        }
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
        let m2on = self.magnus2 && self.has_coupling;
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
        let fix = FIX35.load(std::sync::atomic::Ordering::Relaxed);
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
        let taylor = self.taylor;
        // one gap: y ← (1 + sΩ + Ω²/2 + sΩ³/6)y + sΩ₂y, Ω₂y = (h²/12)(A_b(A_a y) − A_a(A_b y)) from the start y
        let gbook = GBOOK.load(std::sync::atomic::Ordering::Relaxed);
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
            for order in 1..=taylor {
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
            if gbook {
                // LIMIT_S part 7: this gap's rests, as the walk books them
                let w2 = (0..n).map(|j| w2r[j] * w2r[j] + w2i[j] * w2i[j]).sum::<f64>();
                let on = omr.iter().zip(omi).map(|(a, b)| a * a + b * b).sum::<f64>().sqrt();
                rem_acc.set(rem_acc.get() + (w2 / y2).sqrt() + on.powi(4) / 24.0 * on.exp());
            }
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
        // the Filon pairs: local places, the weights over [u, 1] = full − partial, the sums per (pair, slot)
        let nfp = self.filon.len();
        let mut isf = [1.0f64; 64];
        let mut floc = [(0usize, 0usize, 0usize); 64];
        let mut wpart = [[C64::ZERO; 64]; 64];
        let mut facc = [[C64::ZERO; 8]; 64];
        if with_filon {
            let mut lpos = [0usize; 8];
            for j in 0..n {
                lpos[l.perm[j]] = j;
            }
            for (fi, &(fa, fb)) in self.filon.iter().enumerate() {
                let (la, lb) = (lpos[fa as usize], lpos[fb as usize]);
                let bi = (0..l.nb).find(|&b| la >= l.boff[b] && la < l.boff[b] + l.bsz[b]).unwrap();
                let pi = l.poff[bi] + (la - l.boff[bi]) * l.bsz[bi] + (lb - l.boff[bi]);
                isf[pi] = 0.0;
                floc[fi] = (pi, la, lb);
            }
            self.filon_wts(tau, u, &mut wpart);
        }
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
                            rr[pi] = (a_r * b_r + a_i * b_i) * isf[pi];
                            ri[pi] = (a_i * b_r - a_r * b_i) * isf[pi];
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
                if with_filon {
                    for fi in 0..nfp {
                        let (_, la, lb) = floc[fi];
                        let emag = (er[la] * er[la] + ei[la] * ei[la]).sqrt() * (er[lb] * er[lb] + ei[lb] * ei[lb]).sqrt();
                        let e = C64::new(yn[la], yn[8 + la]) * C64::new(yn[lb], -yn[8 + lb]) * (emag / nr);
                        let w = (self.pwall[fi * m + gi] - wpart[fi][gi]) * e;
                        for si in 0..slots {
                            facc[fi][si] += w * self.g_hk[gi * slots + si];
                        }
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
        for (fi, &(fa, fb)) in self.filon.iter().enumerate() {
            let (fa, fb) = (fa as usize, fb as usize);
            let delta = (self.lam[fa] - self.lam[fb]).re;
            let shift = C64::cis(-delta * tau * 0.5).scale(0.5 * tau);
            for si in 0..slots {
                self.sums[si * nn + fa * n + fb] += shift * facc[fi][si];
            }
        }
        self.kick_from_sums(inp, slots);
        let (lo, hi) = self.lam.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), c| (l.min(c.im), h.max(c.im)));
        self.rem_err = if gbook { ((hi - lo) * inp.tau).exp() * rem_acc.get() } else { 0.0 };
        Some(())
    }

    /// The piece after a jump at s* from the new state `x_new` (the kernel's frame, original order), without a second
    /// kernel: the gaps' Ω₁ and A (state independent, kept by the walk) carry y_new from s* forward to every later node
    /// and backward to every earlier one (the integrand's smooth continuation); the force over [s*, τ] by the same
    /// Gauss nodes with the weights W_i(1) − W_i(u*); the law ln(N(τ)/N(s*)); x at τ/2 (if after s*) and τ. Only
    /// without Filon pairs and with the M store (not `small_store`); None otherwise. Sets kick, law, x_end, x_mid.
    pub fn remainder_old(&mut self, inp: &StepIn, sstar: f64, x_new: &[C64]) -> Option<()> {
        if !self.filon.is_empty() || self.small_store {
            return None;
        }
        let n = inp.n;
        let nn = n * n;
        let kc = inp.gk.len();
        let slots = inp.grads.len();
        let l = self.lay;
        let np = l.np;
        let tau = inp.tau;
        let nodes = self.node_s.len();
        let k = self.node_s.partition_point(|&t| t <= sstar).max(1) - 1;
        // phases at s*: E (local order), H
        let (mut pre, mut pim_) = ([0.0f64; 40], [0.0f64; 40]);
        for p in 0..n {
            pre[p] = self.lam[l.perm[p]].im * sstar;
            pim_[p] = -self.lam[l.perm[p]].re * sstar;
        }
        for q in 0..kc {
            pre[n + q] = 0.0;
            pim_[n + q] = -inp.gk[q].1 * sstar;
        }
        let (mut ore, mut oim) = ([0.0f64; 40], [0.0f64; 40]);
        cexp_batch(&pre[..n + kc], &pim_[..n + kc], &mut ore[..n + kc], &mut oim[..n + kc]);
        let es: Vec<C64> = (0..n).map(|p| C64::new(ore[p], oim[p])).collect();
        // Ω from node k to s*: M(s*) − M(t_k) and the small entries' piece
        let mut om_ks = vec![C64::ZERO; 64];
        if self.has_coupling {
            let mprev = &self.node_m[k * 128..k * 128 + 128];
            let mut p = vec![C64::ZERO; np];
            for q in 0..kc {
                let h = C64::new(ore[n + q], oim[n + q]);
                for e in 0..np {
                    p[e] += h * C64::new(self.gp_re[q * np + e], self.gp_im[q * np + e]);
                }
            }
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                for r in 0..m {
                    for c in 0..m {
                        let pi = po + r * m + c;
                        let u = es[so + c] / es[so + r];
                        om_ks[pi] = p[pi] * u - C64::new(mprev[pi], mprev[64 + pi]);
                    }
                }
            }
            let dt = sstar - self.node_s[k];
            for si in 0..l.nsmall {
                let (pi, _, _, _, g, omega) = l.small[si];
                let iwd = C64::new(-omega.im * dt, omega.re * dt);
                let (mut phi, mut term) = (C64::ONE, C64::ONE);
                for kk in 1..8 {
                    term = term * iwd.scale(1.0 / (kk + 1) as f64);
                    phi += term;
                }
                om_ks[pi] += g * self.node_small[k * l.nsmall + si] * phi.scale(dt);
            }
        }
        let gap = |i: usize| -> Vec<C64> { (0..64).map(|e| C64::new(self.gap_om[i * 128 + e], self.gap_om[i * 128 + 64 + e])).collect() };
        let a_at = |i: usize| -> Vec<C64> { (0..64).map(|e| C64::new(self.gap_a[i * 128 + e], self.gap_a[i * 128 + 64 + e])).collect() };
        let matvec = |om: &[C64], y: &[C64]| -> Vec<C64> {
            let mut out = vec![C64::ZERO; n];
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                for r in 0..m {
                    let mut acc = C64::ZERO;
                    for c in 0..m {
                        acc = acc.mul_add(om[po + r * m + c], y[so + c]);
                    }
                    out[so + r] = acc;
                }
            }
            out
        };
        // y ← (1 + Ω + Ω²/2 + Ω³/6) y (sign −1: the inverse to the same order), plus Ω₂ from A at both ends
        let step = |om: &[C64], sign: f64, y: &mut Vec<C64>, a0: Option<(&[C64], &[C64], f64)>| {
            let oms: Vec<C64> = om.iter().map(|z| z.scale(sign)).collect();
            let mut t = y.clone();
            for order in 1..=3 {
                let u = matvec(&oms, &t);
                let f = 1.0 / order as f64;
                for p in 0..n {
                    t[p] = u[p].scale(f);
                    y[p] += t[p];
                }
            }
            if let Some((aa, ab, h)) = a0 {
                if self.magnus2 && self.has_coupling {
                    let f = sign * h * h / 12.0;
                    let y0 = y.clone();
                    let u2 = matvec(ab, &matvec(aa, &y0));
                    let v2 = matvec(aa, &matvec(ab, &y0));
                    for p in 0..n {
                        y[p] += (u2[p] - v2[p]).scale(f);
                    }
                }
            }
        };
        // y_new(s*) = E(s*)⁻¹ ∘ W x_new, local order
        let mut ys = vec![C64::ZERO; n];
        for bi in 0..l.nb {
            let (so, m) = (l.boff[bi], l.bsz[bi]);
            for r in 0..m {
                let a = l.perm[so + r];
                let mut acc = C64::ZERO;
                for c in 0..m {
                    let p = l.perm[so + c];
                    acc = acc.mul_add(self.w[a * n + p], x_new[p]);
                }
                ys[so + r] = acc / es[so + r];
            }
        }
        let mut ynode: Vec<Vec<C64>> = vec![Vec::new(); nodes];
        // forward
        if k + 1 < nodes {
            let g = gap(k + 1);
            let om_f: Vec<C64> = (0..64).map(|e| g[e] - om_ks[e]).collect();
            let mut y = ys.clone();
            step(&om_f, 1.0, &mut y, None);
            ynode[k + 1] = y;
            for i in k + 2..nodes {
                let mut y = ynode[i - 1].clone();
                let h = self.node_s[i] - self.node_s[i - 1];
                let (aa, ab) = (a_at(i - 1), a_at(i));
                step(&gap(i), 1.0, &mut y, Some((&aa, &ab, h)));
                ynode[i] = y;
            }
        }
        // backward
        {
            let mut y = ys.clone();
            step(&om_ks, -1.0, &mut y, None);
            ynode[k] = y;
            for i in (1..=k).rev() {
                let mut y = ynode[i].clone();
                let h = self.node_s[i] - self.node_s[i - 1];
                let (aa, ab) = (a_at(i - 1), a_at(i));
                step(&gap(i), -1.0, &mut y, Some((&aa, &ab, h)));
                ynode[i - 1] = y;
            }
        }
        // z, x, N at every node; the norm at s*
        let xs_of = |y: &[C64], e: &[C64]| -> (Vec<C64>, Vec<C64>, f64) {
            let z: Vec<C64> = (0..n).map(|p| e[p] * y[p]).collect();
            let mut x = vec![C64::ZERO; n];
            for bi in 0..l.nb {
                let (so, m, po) = (l.boff[bi], l.bsz[bi], l.poff[bi]);
                for r in 0..m {
                    let mut acc = C64::ZERO;
                    for c in 0..m {
                        acc = acc.mul_add(C64::new(l.vr[po + r * m + c], l.vi[po + r * m + c]), z[so + c]);
                    }
                    x[so + r] = acc;
                }
            }
            let nr = x.iter().map(|c| c.norm_sqr()).sum();
            (z, x, nr)
        };
        let (_, _, ns) = xs_of(&ys, &es);
        // the weights over [s*, τ]: W_i(1) − W_i(u*)
        let m = self.points;
        let rule = crate::quadrature::rule(m);
        let u = 2.0 * sstar / tau - 1.0;
        let legv = |x: f64| -> Vec<f64> {
            let mut out = vec![1.0, x];
            for ll in 1..m {
                let p2 = ((2 * ll + 1) as f64 * x * out[ll] - ll as f64 * out[ll - 1]) / (ll + 1) as f64;
                out.push(p2);
            }
            out
        };
        let pu = legv(u);
        let mut il = vec![0.0f64; m];
        il[0] = u + 1.0;
        for ll in 1..m {
            il[ll] = (pu[ll + 1] - pu[ll - 1]) / (2 * ll + 1) as f64;
        }
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        let mut gi = 0usize;
        for i in 1..nodes {
            let wt = self.weights[i - 1];
            let e = &self.node_e[i * n..i * n + n];
            let (z, x, nr) = xs_of(&ynode[i], e);
            if wt > 0.0 {
                let pt = legv(rule.nodes[gi]);
                let mut wsum = 0.0;
                for ll in 0..m {
                    wsum += 0.5 * (2 * ll + 1) as f64 * pt[ll] * il[ll];
                }
                let w_rem = wt - 0.5 * tau * rule.weights[gi] * wsum;
                for si in 0..slots {
                    let c = self.g_hk[gi * slots + si].scale(w_rem / nr);
                    for bi in 0..l.nb {
                        let (so, mb) = (l.boff[bi], l.bsz[bi]);
                        for r in 0..mb {
                            for cc in 0..mb {
                                let (a, b) = (l.perm[so + r], l.perm[so + cc]);
                                self.sums[si * nn + a * n + b] += c * z[so + r] * z[so + cc].conj();
                            }
                        }
                    }
                }
                gi += 1;
            } else {
                let mut xo = vec![C64::ZERO; n];
                for j in 0..n {
                    xo[l.perm[j]] = x[j];
                }
                if wt == -1.0 {
                    self.x_mid = xo;
                } else {
                    self.x_end = xo;
                    self.law = (nr / ns).ln();
                }
            }
        }
        self.kick_from_sums(inp, slots);
        Some(())
    }
}

/// LIMIT STUDY F: `remainder` only where the walk's nodes interpolate to the rule's own tolerance (else a kernel).
pub(crate) static REM_GATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT STUDY F: the piece before a jump by partial weights also on steps with Filon pairs (`filon_prefix`).
pub(crate) static FILON_PARTIAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// |κ| ≥ margin·m² for the partial integrals by parts (LIMF_FMARGIN)
    pub(crate) static FILON_MARGIN: std::cell::Cell<f64> = std::cell::Cell::new(std::env::var("LIMF_FMARGIN").ok().map_or(1.0, |v| v.parse().unwrap()));
    pub(crate) static FILON_QUAD: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(crate) static FILON_SKIP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// LIMIT STUDY F: the rule's sizes by √(re² + im²) (no hypot) and the gradients' block maxima once a step.
pub(crate) static FAST_ABS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT STUDY F: the walk's block mat-vecs with the block sizes constants (3 + 5 or 5 + 3), fused multiply-adds.
/// LIMIT_S part 5 (`LIMS_GAMP=1`, default off): the G kernel's pair amplitudes by the bound in x (`amp_in_x`).
pub(crate) static GAMP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 4 (`LIMS_GWALK=1`, default off): the G kernel's walk by `expm_block` with its rests booked.
pub(crate) static GWALK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 7 (`LIMS_GBOOK=1`, default off): the G kernel's own walk (any of its forms, arithmetic unchanged) booked by
/// the embedded pair ||Omega_2 y|| and the Taylor rest per gap, the remainder piece likewise (`Kernel::rem_err`).
pub(crate) static GBOOK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static FIX35: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 24: the walk's per-node block work in fixed sizes 3 + 5: one outer product Einv x E a node shared by the
/// rotations of M and A, those and Omega_1 elementwise over the pairs, rho-hat by a fixed-size outer product.
pub(crate) static FIXN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 24: the cap on the Gauss points of the Filon pairs' q_l on a part (was 200; κ ≈ 480 at m² > κ needs ~260).
const KCAP_Q: usize = 1000;
/// LIMIT F round 25: the vectorizable cexp; the Filon weights with one batched cexp for all pairs (Bessels' sin/cos
/// and the shift from it); the piece before a jump's Gauss-branch pairs on one shared node table (Legendre values
/// once a call, without divisions; e^{iκt} by the batched cexp); the Filon weights checked against the old ones.
/// LIMIT F round 25: timing ablations (results wrong; timing only, the hot kernel test): bit 1 the walk's node
/// store (node_y/m/small, gaps, E, ρ̂ kept), 2 the Filon envelopes, 4 the node's ln, 8 the 1/E division, 16 the
/// Filon pairs' Bessels and weights.
pub(crate) static ABL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// LIMIT F round 28: the walk's own cycle counts (rdtsc): 0 off, 1 the walk's total only (setup, loop, tail), 2 also
/// the loop's sections per node (and one empty tick per node, the tick's own price).
pub(crate) static WT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// LIMIT F round 28: the walk's block mat-vecs (Taylor, Omega_2, x) as one dense 8 x 8 column-major complex mat-vec on
/// 256-bit registers (the blocks 3 + 5 with their zeros; Omega and A scattered into that layout once a node, V once a
/// call); WCHECK runs the old walk on a clone of the kernel each call and keeps the largest differences.
pub(crate) static WVEC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 28: with WVEC, P, M, Omega_1 and A in one register pass (`fused_pma`).
pub(crate) static WFUSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static WCHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    pub(crate) static WV_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// largest differences new vs old: y, sums, law, x ends, node ln, node count differs; [6] calls checked
    pub(crate) static WDIFF: std::cell::Cell<[f64; 8]> = const { std::cell::Cell::new([0.0; 8]) };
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
    /// [0..12] loop sections in TSC ticks: prologue (E, 1/E, H), P, rotation + M + Ω₁, small, Ω₂, Taylor, z + x + ln,
    /// node store, ρ̂, slot sums, kept ρ̂ + Filon + ends, empty tick; [12] setup, [13] loop total, [14] tail;
    /// [16] nodes, [17] small entries summed over nodes, [18] Ω₂ nodes, [19] weighted nodes, [20] walks,
    /// [21] ns of the walks (Instant, mode 1), [22] ticks of the same.
    pub(crate) static WSTAT: std::cell::Cell<[u64; 24]> = const { std::cell::Cell::new([0; 24]) };
}
#[inline(always)]
pub(crate) fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}
#[inline(always)]
fn wst(i: usize, v: u64) {
    WSTAT.with(|c| {
        let mut a = c.get();
        a[i] += v;
        c.set(a);
    });
}
#[inline(always)]
fn wsub(on: bool, i: usize, t: &mut u64) {
    if on {
        let now = rdtsc();
        wst(i, now.wrapping_sub(*t));
        *t = now;
    }
}
/// LIMIT F round 25: the cap's search with two monotone pointers into the rule table (the candidates' κ ascend);
/// the Legendre weight table cached per m; the gaps' Ω₁ and A not stored where no remainder reads them.
pub(crate) static RULE2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static LEGC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static STORE2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    static LEG_CACHE: std::cell::RefCell<Vec<(usize, Vec<f64>)>> = const { std::cell::RefCell::new(Vec::new()) };
    static PBUF: std::cell::RefCell<(Vec<f64>, Vec<f64>, Vec<[C64; 64]>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}
/// LIMIT F round 25: the walk's inputs of the first four trajectories captured (blocks 3 + 5) for the lanes' replay.
pub(crate) static LANECAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[derive(Default, Clone)]
pub(crate) struct LaneCap {
    pub traj: usize,
    pub kc: usize,
    pub slots: usize,
    pub nodes: usize,
    pub gr: Vec<f64>,
    pub gi: Vec<f64>,
    pub vr: Vec<f64>,
    pub vi: Vec<f64>,
    pub er: Vec<f64>,
    pub ei: Vec<f64>,
    pub hr: Vec<f64>,
    pub hi: Vec<f64>,
    pub wt: Vec<f64>,
    pub y0r: Vec<f64>,
    pub y0i: Vec<f64>,
}
thread_local! {
    pub(crate) static CAPS: std::cell::RefCell<Vec<LaneCap>> = const { std::cell::RefCell::new(Vec::new()) };
    pub(crate) static CUR_TRAJ: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}
/// LIMIT F round 25: a lane walk from captured inputs (one per lane; equal node counts).
pub(crate) fn lane_from<const L: usize>(caps: &[&LaneCap]) -> LaneWalk<L> {
    let c0 = caps[0];
    let (np, n, kc, nodes) = (34usize, 8usize, c0.kc, c0.nodes);
    let pack = |f: &dyn Fn(&LaneCap) -> &Vec<f64>, len: usize| -> Vec<[f64; L]> { (0..len).map(|i| std::array::from_fn(|l| f(caps[l])[i])).collect() };
    LaneWalk {
        n,
        np,
        kc,
        slots: c0.slots,
        nodes,
        blocks: vec![(0, 3, 0), (3, 5, 9)],
        gr: pack(&|c| &c.gr, kc * np),
        gi: pack(&|c| &c.gi, kc * np),
        vr: pack(&|c| &c.vr, np),
        vi: pack(&|c| &c.vi, np),
        er: pack(&|c| &c.er, nodes * n),
        ei: pack(&|c| &c.ei, nodes * n),
        hr: pack(&|c| &c.hr, nodes * kc),
        hi: pack(&|c| &c.hi, nodes * kc),
        wt: c0.wt.clone(),
        y0r: pack(&|c| &c.y0r, n),
        y0i: pack(&|c| &c.y0i, n),
        sr: vec![[0.0; L]; c0.slots * np],
        si: vec![[0.0; L]; c0.slots * np],
        nrm: [0.0; L],
    }
}
/// LIMIT F round 25: the Givens rotations with one root and one division (bit 1); the shift from one complex root of
/// the product (bit 4). (Bit 2, the convergence check on the last two subdiagonals only, is gone: CHECK8 §6.)
pub(crate) static EIGF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static CEXP2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT F round 28: `cexp_batch3` in place of `cexp_batch2`.
pub(crate) static CEXP3: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static CEXPCHK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    pub(crate) static CEXPDIFF: std::cell::Cell<(f64, u64)> = const { std::cell::Cell::new((0.0, 0)) };
}
pub(crate) static FFAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static PFAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static FCHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// LIMIT F round 25: the largest relative differences (new vs old) of the Filon weights and shifts [kernel, prefix].
    pub(crate) static FCHK: std::cell::Cell<[f64; 2]> = const { std::cell::Cell::new([0.0; 2]) };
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

/// out[po + r m + c] = a[so + r] b[so + c] (b conjugated when CONJ), the blocks 3 + 5 or 5 + 3 (the guard of FIXN).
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

/// LIMIT F round 27: `ln_norm_at` at a stored node skips the gap's Magnus part (Ω = 0 there).
pub(crate) static XAT0: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LIMIT F round 27: the four-lane walk of `lane_walk2_body` (blocks 3 + 5) written on 256-bit registers by hand, the
/// intermediates kept in registers where they are used at once: per pair the coupling sum over the slots in two
/// registers, at once multiplied into M and Ω (no M, P arrays); the Taylor vectors in registers; ρ̂ per pair added at
/// once into every slot's sums (no ρ̂ array); the sums in a local array stored once at the end. The same operations in
/// the same order as the generic body (separate multiplies and adds), so the sums agree bit for bit.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub(crate) unsafe fn lane_walk4v(w: &mut LaneWalk<4>) {
    use std::arch::x86_64::*;
    assert!(w.n == 8 && w.np == 34 && w.blocks == [(0, 3, 0), (3, 5, 9)] && w.kc <= 8 && w.slots <= 9 && w.slots <= w.kc + 1);
    #[inline(always)]
    unsafe fn ld(a: &[f64; 4]) -> __m256d {
        _mm256_loadu_pd(a.as_ptr())
    }
    #[inline(always)]
    unsafe fn add(a: __m256d, b: __m256d) -> __m256d {
        _mm256_add_pd(a, b)
    }
    #[inline(always)]
    unsafe fn sub(a: __m256d, b: __m256d) -> __m256d {
        _mm256_sub_pd(a, b)
    }
    #[inline(always)]
    unsafe fn mul(a: __m256d, b: __m256d) -> __m256d {
        _mm256_mul_pd(a, b)
    }
    let (kc, slots) = (w.kc, w.slots);
    let zero = _mm256_setzero_pd();
    let neg = _mm256_set1_pd(-0.0);
    let one = _mm256_set1_pd(1.0);
    let mut yr = [zero; 8];
    let mut yi = [zero; 8];
    for j in 0..8 {
        yr[j] = ld(&w.y0r[j]);
        yi[j] = ld(&w.y0i[j]);
    }
    let mut mpr = [zero; 34];
    let mut mpi = [zero; 34];
    let mut sr = [zero; 9 * 34];
    let mut si = [zero; 9 * 34];
    let coupled = kc > 0;
    let mut nrm = zero;
    for node in 0..w.nodes {
        let mut er = [zero; 8];
        let mut ei = [zero; 8];
        for j in 0..8 {
            er[j] = ld(&w.er[node * 8 + j]);
            ei[j] = ld(&w.ei[node * 8 + j]);
        }
        let mut hr = [zero; 8];
        let mut hi = [zero; 8];
        for k in 0..kc {
            hr[k] = ld(&w.hr[node * kc + k]);
            hi[k] = ld(&w.hi[node * kc + k]);
        }
        nrm = zero;
        for &(so, m, po) in &[(0usize, 3usize, 0usize), (3, 5, 9)] {
            if coupled {
                let mut omr = [zero; 25];
                let mut omi = [zero; 25];
                for r in 0..m {
                    let (a, b) = (er[so + r], ei[so + r]);
                    let m2 = _mm256_div_pd(one, add(mul(a, a), mul(b, b)));
                    let (irr, iri) = (mul(a, m2), mul(_mm256_xor_pd(b, neg), m2));
                    for c in 0..m {
                        let p = po + r * m + c;
                        let (mut pr, mut pi) = (zero, zero);
                        for k in 0..kc {
                            let (gr, gi) = (ld(&w.gr[k * 34 + p]), ld(&w.gi[k * 34 + p]));
                            pr = add(pr, sub(mul(hr[k], gr), mul(hi[k], gi)));
                            pi = add(pi, add(mul(hr[k], gi), mul(hi[k], gr)));
                        }
                        let (ec, fc) = (er[so + c], ei[so + c]);
                        let ur = sub(mul(irr, ec), mul(iri, fc));
                        let ui = add(mul(irr, fc), mul(iri, ec));
                        let m_r = sub(mul(pr, ur), mul(pi, ui));
                        let m_i = add(mul(pr, ui), mul(pi, ur));
                        omr[r * m + c] = sub(m_r, mpr[p]);
                        omi[r * m + c] = sub(m_i, mpi[p]);
                        mpr[p] = m_r;
                        mpi[p] = m_i;
                    }
                }
                let mut tr = [zero; 5];
                let mut ti = [zero; 5];
                tr[..m].copy_from_slice(&yr[so..so + m]);
                ti[..m].copy_from_slice(&yi[so..so + m]);
                for order in 1..=3 {
                    let f = _mm256_set1_pd(1.0 / order as f64);
                    let mut ur = [zero; 5];
                    let mut ui = [zero; 5];
                    for r in 0..m {
                        for c in 0..m {
                            let (o_r, o_i) = (omr[r * m + c], omi[r * m + c]);
                            ur[r] = add(ur[r], sub(mul(o_r, tr[c]), mul(o_i, ti[c])));
                            ui[r] = add(ui[r], add(mul(o_r, ti[c]), mul(o_i, tr[c])));
                        }
                    }
                    for r in 0..m {
                        tr[r] = mul(ur[r], f);
                        ti[r] = mul(ui[r], f);
                        yr[so + r] = add(yr[so + r], tr[r]);
                        yi[so + r] = add(yi[so + r], ti[r]);
                    }
                }
            }
            let mut zr = [zero; 5];
            let mut zi = [zero; 5];
            for j in 0..m {
                zr[j] = sub(mul(er[so + j], yr[so + j]), mul(ei[so + j], yi[so + j]));
                zi[j] = add(mul(er[so + j], yi[so + j]), mul(ei[so + j], yr[so + j]));
            }
            for r in 0..m {
                let (mut ar, mut ai) = (zero, zero);
                for c in 0..m {
                    let p = po + r * m + c;
                    let (vr, vi) = (ld(&w.vr[p]), ld(&w.vi[p]));
                    ar = add(ar, sub(mul(vr, zr[c]), mul(vi, zi[c])));
                    ai = add(ai, add(mul(vr, zi[c]), mul(vi, zr[c])));
                }
                nrm = add(nrm, add(mul(ar, ar), mul(ai, ai)));
            }
        }
        let f = _mm256_div_pd(_mm256_set1_pd(w.wt[node]), nrm);
        for &(so, m, po) in &[(0usize, 3usize, 0usize), (3, 5, 9)] {
            let mut zr = [zero; 5];
            let mut zi = [zero; 5];
            for j in 0..m {
                zr[j] = sub(mul(er[so + j], yr[so + j]), mul(ei[so + j], yi[so + j]));
                zi[j] = add(mul(er[so + j], yi[so + j]), mul(ei[so + j], yr[so + j]));
            }
            for r in 0..m {
                let (a_r, a_i) = (mul(zr[r], f), mul(zi[r], f));
                for c in 0..m {
                    let p = po + r * m + c;
                    let rr = add(mul(a_r, zr[c]), mul(a_i, zi[c]));
                    let ri = sub(mul(a_i, zr[c]), mul(a_r, zi[c]));
                    for s in 0..slots {
                        let (cr, ci) = if s == 0 { (one, zero) } else { (hr[s - 1], hi[s - 1]) };
                        let q = s * 34 + p;
                        sr[q] = add(sr[q], sub(mul(cr, rr), mul(ci, ri)));
                        si[q] = add(si[q], add(mul(cr, ri), mul(ci, rr)));
                    }
                }
            }
        }
    }
    for q in 0..slots * 34 {
        _mm256_storeu_pd(w.sr[q].as_mut_ptr(), sr[q]);
        _mm256_storeu_pd(w.si[q].as_mut_ptr(), si[q]);
    }
    _mm256_storeu_pd(w.nrm.as_mut_ptr(), nrm);
}

/// LIMIT F round 27: `lane_walk4v` with fused multiply-adds (to rounding, not bit for bit).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub(crate) unsafe fn lane_walk4f(w: &mut LaneWalk<4>) {
    use std::arch::x86_64::*;
    assert!(w.n == 8 && w.np == 34 && w.blocks == [(0, 3, 0), (3, 5, 9)] && w.kc <= 8 && w.slots <= 9 && w.slots <= w.kc + 1);
    #[inline(always)]
    unsafe fn ld(a: &[f64; 4]) -> __m256d {
        _mm256_loadu_pd(a.as_ptr())
    }
    #[inline(always)]
    unsafe fn add(a: __m256d, b: __m256d) -> __m256d {
        _mm256_add_pd(a, b)
    }
    #[inline(always)]
    unsafe fn sub(a: __m256d, b: __m256d) -> __m256d {
        _mm256_sub_pd(a, b)
    }
    #[inline(always)]
    unsafe fn mul(a: __m256d, b: __m256d) -> __m256d {
        _mm256_mul_pd(a, b)
    }
    #[inline(always)]
    unsafe fn cma(acc: __m256d, a: __m256d, b: __m256d, c: __m256d, d: __m256d) -> __m256d {
        _mm256_fnmadd_pd(c, d, _mm256_fmadd_pd(a, b, acc))
    }
    #[inline(always)]
    unsafe fn cpa(acc: __m256d, a: __m256d, b: __m256d, c: __m256d, d: __m256d) -> __m256d {
        _mm256_fmadd_pd(c, d, _mm256_fmadd_pd(a, b, acc))
    }
    let (kc, slots) = (w.kc, w.slots);
    let zero = _mm256_setzero_pd();
    let neg = _mm256_set1_pd(-0.0);
    let one = _mm256_set1_pd(1.0);
    let mut yr = [zero; 8];
    let mut yi = [zero; 8];
    for j in 0..8 {
        yr[j] = ld(&w.y0r[j]);
        yi[j] = ld(&w.y0i[j]);
    }
    let mut mpr = [zero; 34];
    let mut mpi = [zero; 34];
    let mut sr = [zero; 9 * 34];
    let mut si = [zero; 9 * 34];
    let coupled = kc > 0;
    let mut nrm = zero;
    for node in 0..w.nodes {
        let mut er = [zero; 8];
        let mut ei = [zero; 8];
        for j in 0..8 {
            er[j] = ld(&w.er[node * 8 + j]);
            ei[j] = ld(&w.ei[node * 8 + j]);
        }
        let mut hr = [zero; 8];
        let mut hi = [zero; 8];
        for k in 0..kc {
            hr[k] = ld(&w.hr[node * kc + k]);
            hi[k] = ld(&w.hi[node * kc + k]);
        }
        nrm = zero;
        for &(so, m, po) in &[(0usize, 3usize, 0usize), (3, 5, 9)] {
            if coupled {
                let mut omr = [zero; 25];
                let mut omi = [zero; 25];
                for r in 0..m {
                    let (a, b) = (er[so + r], ei[so + r]);
                    let m2 = _mm256_div_pd(one, add(mul(a, a), mul(b, b)));
                    let (irr, iri) = (mul(a, m2), mul(_mm256_xor_pd(b, neg), m2));
                    for c in 0..m {
                        let p = po + r * m + c;
                        let (mut pr, mut pi) = (zero, zero);
                        for k in 0..kc {
                            let (gr, gi) = (ld(&w.gr[k * 34 + p]), ld(&w.gi[k * 34 + p]));
                            pr = cma(pr, hr[k], gr, hi[k], gi);
                            pi = cpa(pi, hr[k], gi, hi[k], gr);
                        }
                        let (ec, fc) = (er[so + c], ei[so + c]);
                        let ur = sub(mul(irr, ec), mul(iri, fc));
                        let ui = add(mul(irr, fc), mul(iri, ec));
                        let m_r = sub(mul(pr, ur), mul(pi, ui));
                        let m_i = add(mul(pr, ui), mul(pi, ur));
                        omr[r * m + c] = sub(m_r, mpr[p]);
                        omi[r * m + c] = sub(m_i, mpi[p]);
                        mpr[p] = m_r;
                        mpi[p] = m_i;
                    }
                }
                let mut tr = [zero; 5];
                let mut ti = [zero; 5];
                tr[..m].copy_from_slice(&yr[so..so + m]);
                ti[..m].copy_from_slice(&yi[so..so + m]);
                for order in 1..=3 {
                    let f = _mm256_set1_pd(1.0 / order as f64);
                    let mut ur = [zero; 5];
                    let mut ui = [zero; 5];
                    for r in 0..m {
                        for c in 0..m {
                            let (o_r, o_i) = (omr[r * m + c], omi[r * m + c]);
                            ur[r] = cma(ur[r], o_r, tr[c], o_i, ti[c]);
                            ui[r] = cpa(ui[r], o_r, ti[c], o_i, tr[c]);
                        }
                    }
                    for r in 0..m {
                        tr[r] = mul(ur[r], f);
                        ti[r] = mul(ui[r], f);
                        yr[so + r] = add(yr[so + r], tr[r]);
                        yi[so + r] = add(yi[so + r], ti[r]);
                    }
                }
            }
            let mut zr = [zero; 5];
            let mut zi = [zero; 5];
            for j in 0..m {
                zr[j] = sub(mul(er[so + j], yr[so + j]), mul(ei[so + j], yi[so + j]));
                zi[j] = add(mul(er[so + j], yi[so + j]), mul(ei[so + j], yr[so + j]));
            }
            for r in 0..m {
                let (mut ar, mut ai) = (zero, zero);
                for c in 0..m {
                    let p = po + r * m + c;
                    let (vr, vi) = (ld(&w.vr[p]), ld(&w.vi[p]));
                    ar = cma(ar, vr, zr[c], vi, zi[c]);
                    ai = cpa(ai, vr, zi[c], vi, zr[c]);
                }
                nrm = cpa(nrm, ar, ar, ai, ai);
            }
        }
        let f = _mm256_div_pd(_mm256_set1_pd(w.wt[node]), nrm);
        for &(so, m, po) in &[(0usize, 3usize, 0usize), (3, 5, 9)] {
            let mut zr = [zero; 5];
            let mut zi = [zero; 5];
            for j in 0..m {
                zr[j] = sub(mul(er[so + j], yr[so + j]), mul(ei[so + j], yi[so + j]));
                zi[j] = add(mul(er[so + j], yi[so + j]), mul(ei[so + j], yr[so + j]));
            }
            for r in 0..m {
                let (a_r, a_i) = (mul(zr[r], f), mul(zi[r], f));
                for c in 0..m {
                    let p = po + r * m + c;
                    let rr = add(mul(a_r, zr[c]), mul(a_i, zi[c]));
                    let ri = sub(mul(a_i, zr[c]), mul(a_r, zi[c]));
                    for s in 0..slots {
                        let (cr, ci) = if s == 0 { (one, zero) } else { (hr[s - 1], hi[s - 1]) };
                        let q = s * 34 + p;
                        sr[q] = cma(sr[q], cr, rr, ci, ri);
                        si[q] = cpa(si[q], cr, ri, ci, rr);
                    }
                }
            }
        }
    }
    for q in 0..slots * 34 {
        _mm256_storeu_pd(w.sr[q].as_mut_ptr(), sr[q]);
        _mm256_storeu_pd(w.si[q].as_mut_ptr(), si[q]);
    }
    _mm256_storeu_pd(w.nrm.as_mut_ptr(), nrm);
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
