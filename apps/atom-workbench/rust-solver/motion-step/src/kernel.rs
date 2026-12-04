//! The known-frequency kernel: one step's propagation of the internal state on G (the generator's exact blocks, any
//! number of states and blocks of any sizes) at the step's middle node, with its kick, survival law and dense output
//! (FINAL_8state_pipeline §2.4; the derivation LIMIT_F_stepkernel.md §2, §53.14):
//! 1. the rest generator's eigen-decomposition per block, its centre out (a common phase per block cancels in every
//!    within-block form), by the one implementation (`motion_core::eig_in`);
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
//!    the states at any time from the node store.
//!
//! **One walk, its pieces.** The walk from the step's start state (`run`) stores, per node, what does not depend on
//! the state -- the gap's Ω₁, A = dM/ds, M, the phases -- and what does -- y, ln N, and on the rule's nodes ρ̂ and the
//! Filon pairs' envelopes. A piece [s_a, s_e] of the step is read from that store: the jump time (`jump_time`), the
//! sums by the partial integration weights W_i(u_e) − W_i(u_a) of the same nodes (`sums_on`; the whole step,
//! u_a = −1 and u_e = 1, gives the plain Gauss weights bit for bit), the states and the law (`x_at`). After a jump at
//! s_a the same gaps carry the new state forward and back over every node (`restart`) and the next piece is read the
//! same way. Every piece of every step goes this one way, whatever the number of jumps, states, blocks, pairs, slots
//! or nodes: no piece is walked again by a second kernel, and no size is refused.
//!
//! **Layout.** The blocks in order, each padded to a multiple of `LANES` rows; a block's matrices column-major, its
//! vectors contiguous (`Lay`). Every per-node operation is a loop over blocks and columns with the rows as whole
//! 4-wide vectors, or a pass over the contiguous pair arrays: one code for any block structure. Every buffer is the
//! thread's kernel's own, sized to the step at hand and reused step after step.
//!
//! A numerical failure (a non-finite value, a decomposition that cannot be made) is recorded (`kernel_failed`) and the
//! step reports it.
use motion_core::larger;
use motion_core::C64;

/// The Taylor terms of e^{Ω₁} on a gap: y ← Σ_{k≤3} Ω^k y/k!, in the walk (`run`), the walk after a jump (`restart`)
/// and the dense output (`ln_norm_at`: the readings, the middle state, the jump-time search), all by `advance`.
/// - The rest: ‖(e^Ω − Σ_{k≤3} Ω^k/k!)y‖ ≤ Σ_{k≥4} ‖Ω‖^k/k!·‖y‖ = ‖Ω‖⁴·Σ_{j≥0} ‖Ω‖^j/(j+4)!·‖y‖
///   ≤ (‖Ω‖⁴/4!)·e^{‖Ω‖}·‖y‖, with ‖Ω‖₂ ≤ ‖Ω‖_F, the norm the code takes (`on`).
/// - Why three: the walk is second order per gap -- Ω₁ + Ω₂, its own error the embedded pair's ‖Ω₂y‖ = O(h³) on a gap
///   h --, and three terms leave O(‖Ω‖⁴) = O(h⁴), one order above it, so the truncation never sets the walk's error
///   order; two would leave ‖Ω‖³/6 = O(h³), the Magnus rest's own order. Each further term costs a block mat-vec a gap.
/// - Booked: the walk adds (on⁴/24)·e^{on} a gap to `walk_err`, the walk after a jump to `rem_err` (each scaled by the
///   decay spread e^{(max Im λ − min Im λ)τ}); the step books walk_err·length (after a jump (rem_err + b)·length) into
///   its ∫ε ds, added linearly to max(`booked`, b)·length, not inside the max (`step.rs`): the truncation is in the
///   account explicitly, not covered by b. On a gap ‖Ω₁‖ is a coupling times a fraction of τ, so the rest is far
///   below b = 4.1e-4 there (at ‖Ω‖ = 0.3 it would be 4.6e-4).
/// - Not booked separately: the dense output's partial gap [s_i, s] (first Magnus term, three Taylor terms, no Ω₂).
///   Its rest is that of a sub-gap of a booked gap -- smaller where the rule resolves the gap (its points set by the
///   turn κ) --, but not bounded by the booked rest in general; the readings it serves are bystanders, while the
///   middle state (the diffusion) and the jump time take it as it is.
const TAYLOR: usize = 3;

/// The turn |ω|τ over the step below which a coupling entry is integrated by its own series rather than as Ĝ ⊘ iω
/// (dimensionless). Basis: the series φ(x) = Σ_{k<8} x^k/(k+1)!, x = iω·dt with dt ≤ τ, is cut at |x|⁸/9! ≤ 1.1·10⁻¹⁶
/// below it; above it the regular form's difference M(s_b) − M(s_a) loses u/(|ω|·dt) ≤ u·τ/(0.05·dt) to cancellation,
/// far below the kernel's tolerance for any node gap the rule lays. The switch moves no error past round-off.
const SMALL_TURN: f64 = 0.05;

/// The f64 lanes of one 256-bit register: the layout pads each block's rows to a multiple of it, so a column and the
/// pair arrays are whole registers (`Lay`). A width, not a capacity: any block size, any number of blocks.
const LANES: usize = 4;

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
        let mut i = 0;
        while i < n {
            let a = _mm256_loadu_pd(re.as_ptr().add(i));
            let k = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_div_pd(a, _mm256_set1_pd(LN2)));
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

/// The walk's layout (module documentation): block b's m_b states at `soff[b]..soff[b] + m_b` of a padded vector
/// (`pad[b]` = m_b rounded up to `LANES`), its matrix entry (r, c) at `poff[b] + c·pad[b] + r` (column-major, the
/// padded rows zero). `ns`, `npp` the padded vector's and pair arrays' lengths, both multiples of `LANES`.
#[derive(Clone, Default)]
pub(crate) struct Lay {
    pub nb: usize,
    pub size: Vec<usize>,
    pub pad: Vec<usize>,
    pub soff: Vec<usize>,
    pub poff: Vec<usize>,
    pub ns: usize,
    pub npp: usize,
    /// The model's state at each padded place (`usize::MAX` on the padding).
    pub perm: Vec<usize>,
    /// Each model state's padded place.
    pub lpos: Vec<usize>,
    /// Each pair of `Kernel::pairs`, in its order, at its padded place.
    pub pidx: Vec<usize>,
}

impl Lay {
    /// The layout of `blocks` (n states), in place: its vectors reused.
    fn set(&mut self, blocks: &[Vec<usize>], n: usize) {
        self.nb = blocks.len();
        for v in [&mut self.size, &mut self.pad, &mut self.soff, &mut self.poff, &mut self.perm, &mut self.pidx] {
            v.clear();
        }
        self.lpos.clear();
        self.lpos.resize(n, 0);
        let (mut so, mut po) = (0, 0);
        for blk in blocks {
            let m = blk.len();
            let mp = m.div_ceil(LANES) * LANES;
            self.size.push(m);
            self.pad.push(mp);
            self.soff.push(so);
            self.poff.push(po);
            for (r, &p) in blk.iter().enumerate() {
                self.lpos[p] = so + r;
            }
            self.perm.extend(blk.iter().copied());
            self.perm.extend(std::iter::repeat_n(usize::MAX, mp - m));
            so += mp;
            po += m * mp;
        }
        self.ns = so;
        self.npp = po;
    }
    /// The padded place of the pair (a, b) of block `block`: row a, column b.
    fn pair(&self, block: usize, a: usize, b: usize) -> usize {
        let (so, mp) = (self.soff[block], self.pad[block]);
        self.poff[block] + (self.lpos[b] - so) * mp + (self.lpos[a] - so)
    }
}

/// A coupling entry with |ω|τ below `SMALL_TURN`, integrated by its own series: its pair's padded place, its row's
/// and column's padded places, its slot, g = −i·P_k·Ĝ_k[a][b], ω.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Small {
    pub pi: usize,
    pub la: usize,
    pub lb: usize,
    pub ki: usize,
    pub g: C64,
    pub omega: C64,
}

/// `advance`'s own vectors (padded states).
#[derive(Clone, Default)]
struct AdvScratch {
    tr: Vec<f64>,
    ti: Vec<f64>,
    ur: Vec<f64>,
    ui: Vec<f64>,
    w2r: Vec<f64>,
    w2i: Vec<f64>,
    v1r: Vec<f64>,
    v1i: Vec<f64>,
    v2r: Vec<f64>,
    v2i: Vec<f64>,
}

/// The walk's working vectors: per padded state, per slot, per padded pair, one time's phases.
#[derive(Clone, Default)]
struct Work {
    er: Vec<f64>,
    ei: Vec<f64>,
    ir: Vec<f64>,
    ii: Vec<f64>,
    yr: Vec<f64>,
    yi: Vec<f64>,
    ya_r: Vec<f64>,
    ya_i: Vec<f64>,
    zr: Vec<f64>,
    zi: Vec<f64>,
    xr: Vec<f64>,
    xi: Vec<f64>,
    hr: Vec<f64>,
    hi: Vec<f64>,
    rot_r: Vec<f64>,
    rot_i: Vec<f64>,
    mc_r: Vec<f64>,
    mc_i: Vec<f64>,
    mp_r: Vec<f64>,
    mp_i: Vec<f64>,
    om_r: Vec<f64>,
    om_i: Vec<f64>,
    ac_r: Vec<f64>,
    ac_i: Vec<f64>,
    ap_r: Vec<f64>,
    ap_i: Vec<f64>,
    ks_r: Vec<f64>,
    ks_i: Vec<f64>,
    rho_r: Vec<f64>,
    rho_i: Vec<f64>,
    pre: Vec<f64>,
    pim: Vec<f64>,
    ore: Vec<f64>,
    oim: Vec<f64>,
}

fn fit(v: &mut Vec<f64>, len: usize) {
    v.clear();
    v.resize(len, 0.0);
}

impl AdvScratch {
    fn fit(&mut self, ns: usize) {
        for v in [&mut self.tr, &mut self.ti, &mut self.ur, &mut self.ui, &mut self.w2r, &mut self.w2i, &mut self.v1r, &mut self.v1i, &mut self.v2r, &mut self.v2i] {
            fit(v, ns);
        }
    }
}

impl Work {
    fn fit(&mut self, ns: usize, npp: usize, kc: usize) {
        for v in [&mut self.er, &mut self.ei, &mut self.ir, &mut self.ii, &mut self.yr, &mut self.yi, &mut self.ya_r, &mut self.ya_i, &mut self.zr, &mut self.zi, &mut self.xr, &mut self.xi] {
            fit(v, ns);
        }
        for v in [&mut self.hr, &mut self.hi] {
            fit(v, kc);
        }
        for v in [
            &mut self.rot_r, &mut self.rot_i, &mut self.mc_r, &mut self.mc_i, &mut self.mp_r, &mut self.mp_i, &mut self.om_r, &mut self.om_i, &mut self.ac_r, &mut self.ac_i, &mut self.ap_r, &mut self.ap_i, &mut self.ks_r, &mut self.ks_i, &mut self.rho_r,
            &mut self.rho_i,
        ] {
            fit(v, npp);
        }
        for v in [&mut self.pre, &mut self.pim, &mut self.ore, &mut self.oim] {
            fit(v, ns + kc);
        }
    }
}

/// out = X·v, X block-diagonal in the layout, v and out padded vectors (X's padded rows zero, so out's padding is
/// zero): per block and per four rows, the columns' contributions in two registers.
#[inline]
fn bmv(l: &Lay, xr: &[f64], xi: &[f64], vr: &[f64], vi: &[f64], or_: &mut [f64], oi: &mut [f64]) {
    for b in 0..l.nb {
        let (m, mp, so, po) = (l.size[b], l.pad[b], l.soff[b], l.poff[b]);
        let (bxr, bxi) = (&xr[po..po + m * mp], &xi[po..po + m * mp]);
        let (bvr, bvi) = (&vr[so..so + m], &vi[so..so + m]);
        for r0 in (0..mp).step_by(LANES) {
            let (mut ar, mut ai) = ([0.0f64; LANES], [0.0f64; LANES]);
            for c in 0..m {
                let (br, bi) = (bvr[c], bvi[c]);
                let cr: &[f64; LANES] = bxr[c * mp + r0..c * mp + r0 + LANES].try_into().unwrap();
                let ci: &[f64; LANES] = bxi[c * mp + r0..c * mp + r0 + LANES].try_into().unwrap();
                for t in 0..LANES {
                    ar[t] = cr[t].mul_add(br, ar[t]);
                    ar[t] = (-ci[t]).mul_add(bi, ar[t]);
                    ai[t] = cr[t].mul_add(bi, ai[t]);
                    ai[t] = ci[t].mul_add(br, ai[t]);
                }
            }
            or_[so + r0..so + r0 + LANES].copy_from_slice(&ar);
            oi[so + r0..so + r0 + LANES].copy_from_slice(&ai);
        }
    }
}

/// out(r, c) = a_r·b_c per block (b_c conjugated when CONJ), the padded rows included (they read a's padding).
#[inline]
fn outer<const CONJ: bool>(l: &Lay, ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64], or_: &mut [f64], oi: &mut [f64]) {
    for b in 0..l.nb {
        let (m, mp, so, po) = (l.size[b], l.pad[b], l.soff[b], l.poff[b]);
        let (bar, bai) = (&ar[so..so + mp], &ai[so..so + mp]);
        for c in 0..m {
            let (b_r, b_i) = (br[so + c], if CONJ { -bi[so + c] } else { bi[so + c] });
            let (cor, coi) = (&mut or_[po + c * mp..po + (c + 1) * mp], &mut oi[po + c * mp..po + (c + 1) * mp]);
            for r in 0..mp {
                cor[r] = bar[r].mul_add(b_r, -(bai[r] * b_i));
                coi[r] = bar[r].mul_add(b_i, bai[r] * b_r);
            }
        }
    }
}

/// M = rot ∘ Σ_k H_k·gp_k and, given `ga`, A = rot ∘ Σ_k H_k·ga_k over the pair arrays: four pairs a register, the
/// slots' sums in registers, one pass.
#[allow(clippy::too_many_arguments)]
#[inline]
fn pma(npp: usize, hr: &[f64], hi: &[f64], gp: (&[f64], &[f64]), ga: Option<(&[f64], &[f64])>, rot: (&[f64], &[f64]), m_out: (&mut [f64], &mut [f64]), a_out: (&mut [f64], &mut [f64])) {
    let kc = hr.len();
    let (gpr, gpi) = gp;
    let (rr, ri) = rot;
    let (mr, mi) = m_out;
    let (ar_, ai_) = a_out;
    for q in (0..npp).step_by(LANES) {
        let (mut pr, mut pi, mut qr, mut qi) = ([0.0f64; LANES], [0.0f64; LANES], [0.0f64; LANES], [0.0f64; LANES]);
        for k in 0..kc {
            let (h_r, h_i) = (hr[k], hi[k]);
            let o = k * npp + q;
            let g_r: &[f64; LANES] = gpr[o..o + LANES].try_into().unwrap();
            let g_i: &[f64; LANES] = gpi[o..o + LANES].try_into().unwrap();
            for t in 0..LANES {
                pr[t] = h_r.mul_add(g_r[t], pr[t]);
                pr[t] = (-h_i).mul_add(g_i[t], pr[t]);
                pi[t] = h_r.mul_add(g_i[t], pi[t]);
                pi[t] = h_i.mul_add(g_r[t], pi[t]);
            }
            if let Some((gar, gai)) = ga {
                let a_r: &[f64; LANES] = gar[o..o + LANES].try_into().unwrap();
                let a_i: &[f64; LANES] = gai[o..o + LANES].try_into().unwrap();
                for t in 0..LANES {
                    qr[t] = h_r.mul_add(a_r[t], qr[t]);
                    qr[t] = (-h_i).mul_add(a_i[t], qr[t]);
                    qi[t] = h_r.mul_add(a_i[t], qi[t]);
                    qi[t] = h_i.mul_add(a_r[t], qi[t]);
                }
            }
        }
        let u_r: &[f64; LANES] = rr[q..q + LANES].try_into().unwrap();
        let u_i: &[f64; LANES] = ri[q..q + LANES].try_into().unwrap();
        for t in 0..LANES {
            mr[q + t] = pr[t].mul_add(u_r[t], -(pi[t] * u_i[t]));
            mi[q + t] = pr[t].mul_add(u_i[t], pi[t] * u_r[t]);
        }
        if ga.is_some() {
            for t in 0..LANES {
                ar_[q + t] = qr[t].mul_add(u_r[t], -(qi[t] * u_i[t]));
                ai_[q + t] = qr[t].mul_add(u_i[t], qi[t] * u_r[t]);
            }
        }
    }
}

/// φ(iω·dt)·dt, φ(x) = Σ_{k<8} x^k/(k+1)!: a small entry's ∫_0^{dt} e^{iωs} ds (`SMALL_TURN`).
#[inline]
fn small_series(omega: C64, dt: f64) -> C64 {
    let iwd = C64::new(-omega.im * dt, omega.re * dt);
    let mut phi = C64::ONE;
    let mut term = C64::ONE;
    for k in 1..8 {
        term = term * iwd.scale(1.0 / (k + 1) as f64);
        phi += term;
    }
    phi.scale(dt)
}

/// One gap from y: y ← (1 + sΩ + Ω²/2 + sΩ³/6)y [+ Ω₂y, Ω₂y = s·(h²/12)(A_b(A_a y) − A_a(A_b y)) from the start y],
/// s = `sign` (+1 forward, −1 backward). Returns the gap's rest relative to ‖y‖, unscaled: the embedded pair's
/// ‖Ω₂y‖/‖y‖ and the Taylor rest (on⁴/24)·e^{on} (`TAYLOR`).
#[allow(clippy::type_complexity)]
fn advance(l: &Lay, yr: &mut [f64], yi: &mut [f64], om: (&[f64], &[f64]), sign: f64, a2: Option<(&[f64], &[f64], &[f64], &[f64], f64)>, sc: &mut AdvScratch) -> f64 {
    let ns = l.ns;
    let y2 = yr.iter().zip(yi.iter()).map(|(a, b)| a * a + b * b).sum::<f64>().max(1e-300);
    let mut w2 = 0.0;
    if let Some((aar, aai, abr, abi, h)) = a2 {
        let f = sign * h * h / 12.0;
        // w2 = A_b(A_a y), v2 = A_a(A_b y), then w2 = f(w2 − v2)
        bmv(l, aar, aai, yr, yi, &mut sc.v1r, &mut sc.v1i);
        bmv(l, abr, abi, &sc.v1r, &sc.v1i, &mut sc.w2r, &mut sc.w2i);
        bmv(l, abr, abi, yr, yi, &mut sc.v1r, &mut sc.v1i);
        bmv(l, aar, aai, &sc.v1r, &sc.v1i, &mut sc.v2r, &mut sc.v2i);
        for j in 0..ns {
            sc.w2r[j] = f * (sc.w2r[j] - sc.v2r[j]);
            sc.w2i[j] = f * (sc.w2i[j] - sc.v2i[j]);
            w2 += sc.w2r[j] * sc.w2r[j] + sc.w2i[j] * sc.w2i[j];
        }
    }
    sc.tr.copy_from_slice(yr);
    sc.ti.copy_from_slice(yi);
    for order in 1..=TAYLOR {
        let f = sign / order as f64;
        bmv(l, om.0, om.1, &sc.tr, &sc.ti, &mut sc.ur, &mut sc.ui);
        for j in 0..ns {
            sc.tr[j] = sc.ur[j] * f;
            sc.ti[j] = sc.ui[j] * f;
            yr[j] += sc.tr[j];
            yi[j] += sc.ti[j];
        }
    }
    if a2.is_some() {
        for j in 0..ns {
            yr[j] += sc.w2r[j];
            yi[j] += sc.w2i[j];
        }
    }
    let on = om.0.iter().zip(om.1).map(|(a, b)| a * a + b * b).sum::<f64>().sqrt();
    (w2 / y2).sqrt() + on.powi(4) / 24.0 * on.exp()
}

/// E(s) = e^{−iλs} on the padded places (1 on the padding), its inverse, and H_k(s) = e^{−iν_k s}, into `wk`.
fn phases_at(l: &Lay, lam: &[C64], inp: &StepIn, s: f64, wk: &mut Work) {
    let ns = l.ns;
    for (j, &p) in l.perm.iter().enumerate() {
        if p == usize::MAX {
            (wk.pre[j], wk.pim[j]) = (0.0, 0.0);
        } else {
            (wk.pre[j], wk.pim[j]) = (lam[p].im * s, -lam[p].re * s);
        }
    }
    for (k, g) in inp.gk.iter().enumerate() {
        (wk.pre[ns + k], wk.pim[ns + k]) = (0.0, -g.1 * s);
    }
    cexp_batch(&wk.pre, &wk.pim, &mut wk.ore, &mut wk.oim);
    wk.er.copy_from_slice(&wk.ore[..ns]);
    wk.ei.copy_from_slice(&wk.oim[..ns]);
    wk.hr.copy_from_slice(&wk.ore[ns..]);
    wk.hi.copy_from_slice(&wk.oim[ns..]);
    inverse(wk);
}

/// E⁻¹ = Ē/|E|² on the padded places.
fn inverse(wk: &mut Work) {
    for j in 0..wk.er.len() {
        let m2 = 1.0 / (wk.er[j] * wk.er[j] + wk.ei[j] * wk.ei[j]);
        wk.ir[j] = wk.er[j] * m2;
        wk.ii[j] = -wk.ei[j] * m2;
    }
}

/// The smallest Legendre degree L with Σ_{l ≥ L}(2l + 1)|j_l(κ)| ≤ tol (`quadrature::tail`): how far e^{iκt} on
/// [−1, 1] reaches in Legendre degree at that accuracy.
pub(crate) fn tail_degree(kappa: f64, tol: f64) -> usize {
    let mut l = (kappa - 0.5).ceil().max(0.0) as usize;
    if kappa > 0.0 {
        while crate::quadrature::tail(kappa, l) > tol {
            l += 1;
        }
    }
    l
}

/// P_0 … P_{m−1}(x) into `out` (the three-term recurrence).
fn legendre(x: f64, m: usize, out: &mut Vec<f64>) {
    out.clear();
    let (mut p0, mut p1) = (1.0f64, x);
    for l in 0..m {
        if l == 0 {
            out.push(p0);
        } else if l == 1 {
            out.push(p1);
        } else {
            let p2 = ((2 * l - 1) as f64 * x * p1 - (l - 1) as f64 * p0) / l as f64;
            p0 = p1;
            p1 = p2;
            out.push(p2);
        }
    }
}

/// ∫_{−1}^{u} P_l for l < m into `out` (∫P_0 = u + 1, ∫P_l = (P_{l+1}(u) − P_{l−1}(u))/(2l + 1)); `pl` a buffer.
fn legendre_integrals(u: f64, m: usize, pl: &mut Vec<f64>, out: &mut Vec<f64>) {
    legendre(u, m + 1, pl);
    out.clear();
    for l in 0..m {
        out.push(if l == 0 { u + 1.0 } else { (pl[l + 1] - pl[l - 1]) / (2 * l + 1) as f64 });
    }
}

/// q_l = ∫_{ua}^{ue} P_l(t)·e^{iκt} dt for l < m into `q`, by the K-point Gauss rule on [ua, ue]: the integrand is a
/// polynomial of degree ≤ m − 1 times e^{iκ'x}, κ' = |κ|(ue − ua)/2 on the rule's [−1, 1], whose Legendre series past
/// degree L = `tail_degree`(κ', tol) is within tol; K = ⌈(m + L)/2⌉ + 1 points integrate the rest exactly (2K − 1 ≥
/// m − 1 + L). The whole interval's q_l is 2i^l j_l(κ) to that accuracy.
fn filon_moments(kappa: f64, ua: f64, ue: f64, m: usize, tol: f64, q: &mut Vec<C64>, pl: &mut Vec<f64>) {
    q.clear();
    q.resize(m, C64::ZERO);
    let (hw, c) = (0.5 * (ue - ua), 0.5 * (ue + ua));
    if hw <= 0.0 {
        return;
    }
    let k = (m + tail_degree(kappa.abs() * hw, tol)).div_ceil(2) + 1;
    let rule = crate::quadrature::rule(k);
    for (x, w) in rule.nodes.iter().zip(&rule.weights) {
        let t = c + hw * x;
        let e = C64::cis(kappa * t).scale(hw * w);
        legendre(t, m, pl);
        for l in 0..m {
            q[l] += e.scale(pl[l]);
        }
    }
}

/// Per m the largest κ whose rule needs no more than m points (`points_for` at κ), for one tolerance; made once. A κ
/// past the table's last entry takes the same count computed directly (`gauss_points`, `interp_points`).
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
    /// The Gauss rule's points for a turn κ: exact past the integrand's Legendre tail plus degree 4.
    fn gauss_for(kappa: f64, tol: f64) -> usize {
        ((tail_degree(kappa, tol) + 4 + 1) / 2).max(3)
    }
    /// The interpolation's points for a turn κ (the Filon pairs' envelopes).
    fn interp_for(kappa: f64, tol: f64) -> usize {
        (tail_degree(kappa, tol) + 2).max(3)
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
        let g = |k: f64| RuleTable::gauss_for(k, tol);
        let i = |k: f64| RuleTable::interp_for(k, tol);
        RuleTable { tol, gauss: (0..400).map(|m| last(&g, m)).collect(), interp: (0..400).map(|m| last(&i, m)).collect() }
    }
    pub fn gauss_points(&self, kappa: f64) -> usize {
        if kappa > *self.gauss.last().unwrap() {
            return RuleTable::gauss_for(kappa, self.tol);
        }
        self.gauss.partition_point(|&k| k < kappa).max(3)
    }
    pub fn interp_points(&self, kappa: f64) -> usize {
        if kappa > *self.interp.last().unwrap() {
            return RuleTable::interp_for(kappa, self.tol);
        }
        self.interp.partition_point(|&k| k < kappa).max(3)
    }
}

#[derive(Default, Clone)]
pub(crate) struct Kernel {
    /// The walk's own error relative to ‖y‖, summed over the gaps: the Magnus rest by the embedded pair ‖Ω₂y‖ and the
    /// Taylor rest of e^Ω, each scaled by the decay spread e^{(max Im λ − min Im λ)τ}.
    pub walk_err: f64,
    /// The latest walk after a jump's rests (relative, summed over the gaps it advances, scaled the same way), booked
    /// as the walk's.
    pub rem_err: f64,
    pub lam: Vec<C64>,
    pub centre: Vec<f64>,
    pub v: Vec<C64>,
    pub w: Vec<C64>,
    pub pairs: Vec<(usize, usize)>,
    pub block_of: Vec<usize>,
    pub lay: Lay,
    /// V in the layout, real and imaginary parts apart.
    v_r: Vec<f64>,
    v_i: Vec<f64>,
    /// Ĝ_k ⊘ iω (the regular entries) and Ĝ_k (for A), [slot][padded pair], real and imaginary parts apart.
    gp_re: Vec<f64>,
    gp_im: Vec<f64>,
    ga_re: Vec<f64>,
    ga_im: Vec<f64>,
    /// The entries with |ω|τ < 0.05.
    pub small: Vec<Small>,
    pub has_coupling: bool,
    pub kept: Vec<(usize, usize)>,
    pub filon: Vec<(usize, usize)>,
    pub booked: f64,
    pub points: usize,
    pub kick: [f64; 3],
    /// ln N(τ)/N(s_from) of the node store as it stands.
    pub law: f64,
    /// The node times after s = 0, in order, and their kinds: a Gauss node's weight (> 0), −1 the middle, −2 the end.
    times: Vec<f64>,
    weights: Vec<f64>,
    /// Per stored node (0 the start) its Gauss node's number, `usize::MAX` for the others.
    gauss_of: Vec<usize>,
    /// The rule's nodes and weights on [−1, 1], and its Legendre table L[i·m + l] = w_i·(2l + 1)/2·P_l(t_i).
    g_t: Vec<f64>,
    g_w: Vec<f64>,
    leg: Vec<f64>,
    ph_re: Vec<f64>,
    ph_im: Vec<f64>,
    out_re: Vec<f64>,
    out_im: Vec<f64>,
    /// The pairs on the nodes (1) or not (0), per padded pair: the kept ones in the walk from x0; after a jump every
    /// pair but the Filon ones (`restart`).
    keep: Vec<f64>,
    /// e^{(max Im λ − min Im λ)τ}
    spread: f64,
    /// The piece the node store's states belong to: its start, ‖x(s_from)‖².
    s_from: f64,
    norm0: f64,
    // The node store (module documentation): per node its time, ln N/N(s_from), y (padded, real then imaginary
    // parts), M, the small entries' last phase factors, the gap's Ω₁ (the gap ending at the node), A, E; per Gauss
    // node ρ̂ (real then imaginary parts) and the slots' factors; per Filon pair and Gauss node the envelope.
    node_s: Vec<f64>,
    node_ln: Vec<f64>,
    node_y: Vec<f64>,
    node_m: Vec<f64>,
    node_small: Vec<C64>,
    gap_om: Vec<f64>,
    gap_a: Vec<f64>,
    node_e: Vec<f64>,
    g_rho: Vec<f64>,
    g_hk: Vec<C64>,
    env: Vec<C64>,
    /// Per Filon pair its row's and column's padded places.
    filon_loc: Vec<(usize, usize)>,
    small_prev: Vec<C64>,
    sums: Vec<C64>,
    sp_r: Vec<f64>,
    sp_i: Vec<f64>,
    slab: Vec<C64>,
    tmp: Vec<C64>,
    y: Vec<C64>,
    amp: Vec<f64>,
    sig: Vec<f64>,
    colnorm: Vec<f64>,
    gmax: Vec<f64>,
    rates: Vec<f64>,
    cands: Vec<f64>,
    sorted: Vec<f64>,
    pw: Vec<C64>,
    q: Vec<C64>,
    pl: Vec<f64>,
    il_a: Vec<f64>,
    il_e: Vec<f64>,
    wpart: Vec<f64>,
    wk: Work,
    ad: AdvScratch,
    pub table: Option<std::sync::Arc<RuleTable>>,
    /// The decomposition's block, working memory and result (`motion_core::eig_in`, about the block's centre).
    pub block: motion_core::Mat,
    pub eig_scratch: motion_core::EigScratch,
    pub eig: motion_core::Eig,
}

impl Kernel {
    /// The blocks' eigen-decomposition (centres out) and the pairs: what the closed form takes too
    /// (`closed::Closed::prepare`). A failed block is recorded (`kernel_failed`) and the identity stands in its place.
    pub fn decompose(&mut self, inp: &StepIn) {
        let n = inp.n;
        let nn = n * n;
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
        for block in inp.blocks {
            let m = block.len();
            let a = &mut self.block;
            (a.rows, a.cols) = (m, m);
            a.data.clear();
            for &p in block {
                a.data.extend(block.iter().map(|&q| inp.g0[p * n + q]));
            }
            let e = &mut self.eig;
            if let Err(err) = motion_core::eig_in(&self.block, motion_core::EigOptions { kappa: false, centre: true }, &mut self.eig_scratch, e) {
                // the step's failure, reported (`kernel_failed`); the identity, values 0 about centre 0, in its
                // place for the rest of this step, whose numbers no one reads
                kernel_failed(format!("内核的分块本征分解失败（块 {block:?}）：{err:?}"));
                e.values.clear();
                e.values.resize(m, C64::ZERO);
                e.centre = 0.0;
                for (k, (r, l)) in e.right.data.iter_mut().zip(e.left.data.iter_mut()).enumerate() {
                    let one = if k % (m + 1) == 0 { C64::ONE } else { C64::ZERO };
                    (*r, *l) = (one, one);
                }
            }
            for (kk, &i) in block.iter().enumerate() {
                self.lam[i] = e.values[kk];
                self.centre[i] = e.centre;
                for (l, &j) in block.iter().enumerate() {
                    self.v[j * n + i] = e.right.data[l * m + kk];
                    self.w[i * n + j] = e.left.data[kk * m + l];
                }
            }
            for &a in block {
                for &b in block {
                    self.pairs.push((a, b));
                }
            }
        }
    }

    /// The walk's layout of the decomposed blocks (`Lay`): the pairs' padded places, V in it.
    fn layout(&mut self, inp: &StepIn) {
        let n = inp.n;
        self.lay.set(inp.blocks, n);
        for &(a, b) in &self.pairs {
            let p = self.lay.pair(self.block_of[a], a, b);
            self.lay.pidx.push(p);
        }
        fit(&mut self.v_r, self.lay.npp);
        fit(&mut self.v_i, self.lay.npp);
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            let q = self.lay.pidx[e];
            (self.v_r[q], self.v_i[q]) = (self.v[a * n + b].re, self.v[a * n + b].im);
        }
    }

    /// The step's walk from x0 over [0, τ] (module documentation): the decomposition, the couplings, the pairs and
    /// the rule, the phases, the walk and its node store; the pieces are then read from it (`jump_time`, `sums_on`,
    /// `x_at`). A numerical failure is recorded (`kernel_failed`, the step then fails) and the run goes on to its end
    /// on the identity in its place, its numbers read by no one.
    pub fn run(&mut self, inp: &StepIn) {
        self.walk_err = 0.0;
        self.rem_err = 0.0;
        self.decompose(inp);
        self.layout(inp);
        let n = inp.n;
        let nn = n * n;
        let tau = inp.tau;
        let kc = inp.gk.len();
        let slots = inp.grads.len();
        let (ns, npp) = (self.lay.ns, self.lay.npp);
        // 2. couplings Ĝ_k = W G_k V on the blocks' pairs, as Ĝ ⊘ iω (regular) or the small list
        let mut tmp = std::mem::take(&mut self.tmp);
        tmp.clear();
        tmp.resize(nn, C64::ZERO);
        for v in [&mut self.gp_re, &mut self.gp_im, &mut self.ga_re, &mut self.ga_im] {
            fit(v, kc * npp);
        }
        self.small.clear();
        self.has_coupling = false;
        for (ki, &(gk, nu, ph)) in inp.gk.iter().enumerate() {
            for &(p, b) in &self.pairs {
                let mut s = C64::ZERO;
                for &q in &inp.blocks[self.block_of[p]] {
                    s = s.mul_add(gk[p * n + q], self.v[q * n + b]);
                }
                tmp[p * n + b] = s;
            }
            for (e, &(a, b)) in self.pairs.iter().enumerate() {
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
                let pi = self.lay.pidx[e];
                if omega.abs() * tau < SMALL_TURN {
                    self.small.push(Small { pi, la: self.lay.lpos[a], lb: self.lay.lpos[b], ki, g, omega });
                } else {
                    let iw = C64::new(-omega.im, omega.re);
                    let gq = g / iw;
                    (self.gp_re[ki * npp + pi], self.gp_im[ki * npp + pi]) = (gq.re, gq.im);
                    (self.ga_re[ki * npp + pi], self.ga_im[ki * npp + pi]) = (g.re, g.im);
                }
            }
        }
        self.tmp = tmp;
        // 4. y(0) = W x0; amplitudes; the pairs that matter; the cap; the rule
        let ab = |z: C64| z.norm_sqr().sqrt();
        self.y.clear();
        self.y.resize(n, C64::ZERO);
        for &(a, p) in &self.pairs {
            self.y[a] = self.y[a].mul_add(self.w[a * n + p], inp.x0[p]);
        }
        let mut rates = std::mem::take(&mut self.rates);
        self.amp.clear();
        self.amp.extend(self.y.iter().map(|c| ab(*c)));
        for ki in 0..kc {
            for (e, &(a, b)) in self.pairs.iter().enumerate() {
                let pi = ki * npp + self.lay.pidx[e];
                let g = C64::new(self.gp_re[pi], self.gp_im[pi]);
                if g != C64::ZERO {
                    // |∫ĝe^{iωs}| ≤ 2|ĝ/ω|
                    self.amp[a] += 2.0 * ab(g) * ab(self.y[b]);
                }
            }
        }
        for sm in &self.small {
            let (a, b) = (self.lay.perm[sm.la], self.lay.perm[sm.lb]);
            self.amp[a] += ab(sm.g) * tau * ab(self.y[b]);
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
        self.gmax.clear();
        self.gmax.resize(blocks.len(), 0.0);
        for gr in &inp.grads {
            for gi in gr {
                for &(p, q) in &self.pairs {
                    let b = block_of[p];
                    self.gmax[b] = self.gmax[b].max(ab(gi[p * n + q]));
                }
            }
        }
        for &(a, b) in &self.pairs {
            let s = self.gmax[block_of[a]] * self.colnorm[a] * self.colnorm[b] * self.amp[a] * self.amp[b];
            scale = scale.max(s);
            self.sig.push(s);
        }
        let nscale: f64 = (0..n).map(|a| self.amp[a] * self.amp[a] * metric(&self.v, a, a)).sum();
        self.kept.clear();
        self.booked = 0.0;
        rates.clear();
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            let ring = if a != b { metric(&self.v, a, b) * self.amp[a] * self.amp[b] / nscale.max(1e-300) } else { 0.0 };
            let big = self.sig[e] > inp.tol * scale;
            if big || ring > inp.tol {
                self.kept.push((a, b));
                rates.push((self.lam[a] - self.lam[b]).re.abs());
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
        self.sorted.clear();
        self.sorted.extend_from_slice(&rates);
        self.sorted.sort_by(f64::total_cmp);
        let nk = rates.len();
        let mut j = 0;
        for (i, &c) in self.cands.iter().enumerate() {
            while j < nk && self.sorted[j] <= c {
                j += 1;
            }
            let spread = if i < nr { c } else if nk > 0 { self.sorted[nk - 1] } else { 0.0 };
            try_cap(c, spread, nk - j);
        }
        self.filon.clear();
        let mut on_nodes = 0;
        for i in 0..self.kept.len() {
            let (a, b) = self.kept[i];
            if rates[i] > cap {
                self.filon.push((a, b));
            } else {
                self.kept[on_nodes] = (a, b);
                on_nodes += 1;
            }
        }
        self.kept.truncate(on_nodes);
        self.rates = rates;
        let m = m_best;
        self.points = m;
        {
            let rule = crate::quadrature::rule(m);
            self.g_t.clear();
            self.g_t.extend_from_slice(&rule.nodes);
            self.g_w.clear();
            self.g_w.extend_from_slice(&rule.weights);
        }
        self.leg.clear();
        for i in 0..m {
            legendre(self.g_t[i], m, &mut self.pl);
            for l in 0..m {
                self.leg.push(self.g_w[i] * (0.5 * (2 * l + 1) as f64) * self.pl[l]);
            }
        }
        self.times.clear();
        self.weights.clear();
        for (t, wt) in self.g_t.iter().zip(&self.g_w) {
            self.times.push(0.5 * tau * (t + 1.0));
            self.weights.push(0.5 * tau * wt);
        }
        let mid_at = self.times.partition_point(|&t| t < 0.5 * tau);
        self.times.insert(mid_at, 0.5 * tau);
        self.weights.insert(mid_at, -1.0);
        self.times.push(tau);
        self.weights.push(-2.0);
        let nt = self.times.len();
        self.gauss_of.clear();
        self.gauss_of.push(usize::MAX);
        let mut gi = 0;
        for &wt in &self.weights {
            if wt > 0.0 {
                self.gauss_of.push(gi);
                gi += 1;
            } else {
                self.gauss_of.push(usize::MAX);
            }
        }
        let (lo, hi) = self.lam.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), c| (l.min(c.im), h.max(c.im)));
        self.spread = ((hi - lo) * tau).exp();
        // 5. the phases at every node: E_p = e^{−iλ_p s} (1 on the padding), H_k = e^{−iν_k s}
        let rows = ns + kc;
        self.ph_re.clear();
        self.ph_im.clear();
        for &s in &self.times {
            for &p in &self.lay.perm {
                if p == usize::MAX {
                    self.ph_re.push(0.0);
                    self.ph_im.push(0.0);
                } else {
                    self.ph_re.push(self.lam[p].im * s);
                    self.ph_im.push(-self.lam[p].re * s);
                }
            }
            for g in &inp.gk {
                self.ph_re.push(0.0);
                self.ph_im.push(-g.1 * s);
            }
        }
        fit(&mut self.out_re, self.ph_re.len());
        fit(&mut self.out_im, self.ph_re.len());
        cexp_batch(&self.ph_re, &self.ph_im, &mut self.out_re, &mut self.out_im);
        // 6. the pairs on the nodes, the Filon pairs' places
        fit(&mut self.keep, npp);
        for &(a, b) in &self.kept {
            let p = self.lay.pair(self.block_of[a], a, b);
            self.keep[p] = 1.0;
        }
        self.filon_loc.clear();
        for &(a, b) in &self.filon {
            self.filon_loc.push((self.lay.lpos[a], self.lay.lpos[b]));
        }
        // 7. the walk
        self.wk.fit(ns, npp, kc);
        self.ad.fit(ns);
        let (l, wk, ad) = (&self.lay, &mut self.wk, &mut self.ad);
        for j in 0..ns {
            let p = l.perm[j];
            if p != usize::MAX {
                (wk.yr[j], wk.yi[j]) = (self.y[p].re, self.y[p].im);
            }
        }
        self.small_prev.clear();
        self.small_prev.resize(self.small.len(), C64::ONE);
        // M and A at s = 0 (E = 1, H = 1)
        if self.has_coupling {
            wk.rot_r.fill(1.0);
            wk.hr.fill(1.0);
            pma(npp, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), Some((&self.ga_re, &self.ga_im)), (&wk.rot_r, &wk.rot_i), (&mut wk.mp_r, &mut wk.mp_i), (&mut wk.ap_r, &mut wk.ap_i));
            for sm in &self.small {
                wk.ap_r[sm.pi] += sm.g.re;
                wk.ap_i[sm.pi] += sm.g.im;
            }
        }
        let norm0: f64 = inp.x0.iter().map(|c| c.norm_sqr()).sum();
        self.norm0 = norm0;
        self.s_from = 0.0;
        for v in [&mut self.node_s, &mut self.node_ln, &mut self.node_y, &mut self.node_m, &mut self.gap_om, &mut self.gap_a, &mut self.node_e, &mut self.g_rho] {
            v.clear();
        }
        self.node_small.clear();
        self.g_hk.clear();
        self.env.clear();
        self.env.resize(self.filon.len() * m, C64::ZERO);
        // node 0
        self.node_s.push(0.0);
        self.node_ln.push(0.0);
        self.node_y.extend_from_slice(&wk.yr);
        self.node_y.extend_from_slice(&wk.yi);
        self.node_m.extend_from_slice(&wk.mp_r);
        self.node_m.extend_from_slice(&wk.mp_i);
        self.node_small.extend_from_slice(&self.small_prev);
        self.gap_om.extend(std::iter::repeat_n(0.0, 2 * npp));
        self.gap_a.extend_from_slice(&wk.ap_r);
        self.gap_a.extend_from_slice(&wk.ap_i);
        self.node_e.extend(std::iter::repeat_n(1.0, ns));
        self.node_e.extend(std::iter::repeat_n(0.0, ns));
        let mut s_prev = 0.0;
        let mut gauss_i = 0usize;
        for ti in 0..nt {
            let s = self.times[ti];
            let dt = s - s_prev;
            let base = ti * rows;
            wk.er.copy_from_slice(&self.out_re[base..base + ns]);
            wk.ei.copy_from_slice(&self.out_im[base..base + ns]);
            wk.hr.copy_from_slice(&self.out_re[base + ns..base + rows]);
            wk.hi.copy_from_slice(&self.out_im[base + ns..base + rows]);
            inverse(wk);
            if self.has_coupling {
                // M = Einv_r·[Σ_k H_k·(Ĝ_k ⊘ iω)]·E_c and A = Einv_r·[Σ_k H_k·Ĝ_k]·E_c; Ω₁ = M − M_prev
                outer::<false>(l, &wk.ir, &wk.ii, &wk.er, &wk.ei, &mut wk.rot_r, &mut wk.rot_i);
                pma(npp, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), Some((&self.ga_re, &self.ga_im)), (&wk.rot_r, &wk.rot_i), (&mut wk.mc_r, &mut wk.mc_i), (&mut wk.ac_r, &mut wk.ac_i));
                for q in 0..npp {
                    wk.om_r[q] = wk.mc_r[q] - wk.mp_r[q];
                    wk.om_i[q] = wk.mc_i[q] - wk.mp_i[q];
                }
                std::mem::swap(&mut wk.mc_r, &mut wk.mp_r);
                std::mem::swap(&mut wk.mc_i, &mut wk.mp_i);
                for (si, sm) in self.small.iter().enumerate() {
                    let now = C64::new(wk.ir[sm.la], wk.ii[sm.la]) * C64::new(wk.er[sm.lb], wk.ei[sm.lb]) * C64::new(wk.hr[sm.ki], wk.hi[sm.ki]);
                    let add = sm.g * self.small_prev[si] * small_series(sm.omega, dt);
                    wk.om_r[sm.pi] += add.re;
                    wk.om_i[sm.pi] += add.im;
                    self.small_prev[si] = now;
                    let a = sm.g * now;
                    wk.ac_r[sm.pi] += a.re;
                    wk.ac_i[sm.pi] += a.im;
                }
                let rest = advance(l, &mut wk.yr, &mut wk.yi, (&wk.om_r, &wk.om_i), 1.0, Some((&wk.ap_r, &wk.ap_i, &wk.ac_r, &wk.ac_i, dt)), ad);
                self.walk_err += self.spread * rest;
                // A at this node, the next gap's start
                std::mem::swap(&mut wk.ac_r, &mut wk.ap_r);
                std::mem::swap(&mut wk.ac_i, &mut wk.ap_i);
            }
            s_prev = s;
            // z = E∘y, x = V z, ‖x‖²
            for j in 0..ns {
                wk.zr[j] = wk.er[j] * wk.yr[j] - wk.ei[j] * wk.yi[j];
                wk.zi[j] = wk.er[j] * wk.yi[j] + wk.ei[j] * wk.yr[j];
            }
            bmv(l, &self.v_r, &self.v_i, &wk.zr, &wk.zi, &mut wk.xr, &mut wk.xi);
            let nrm: f64 = wk.xr.iter().zip(&wk.xi).map(|(a, b)| a * a + b * b).sum();
            self.node_s.push(s);
            self.node_ln.push((nrm / norm0).ln());
            self.node_y.extend_from_slice(&wk.yr);
            self.node_y.extend_from_slice(&wk.yi);
            self.node_m.extend_from_slice(&wk.mp_r);
            self.node_m.extend_from_slice(&wk.mp_i);
            self.node_small.extend_from_slice(&self.small_prev);
            if self.has_coupling {
                self.gap_om.extend_from_slice(&wk.om_r);
                self.gap_om.extend_from_slice(&wk.om_i);
            } else {
                self.gap_om.extend(std::iter::repeat_n(0.0, 2 * npp));
            }
            self.gap_a.extend_from_slice(&wk.ap_r);
            self.gap_a.extend_from_slice(&wk.ap_i);
            self.node_e.extend_from_slice(&wk.er);
            self.node_e.extend_from_slice(&wk.ei);
            if self.weights[ti] > 0.0 {
                // ρ̂ = z z†/‖x‖² on the pairs on the nodes, the slots' factors H_k P_k, the Filon pairs' envelopes
                gauss_node(l, wk, &self.keep, nrm, &self.filon_loc, m, gauss_i, &mut self.g_rho, &mut self.env);
                self.g_hk.push(C64::ONE);
                for k in 1..slots {
                    self.g_hk.push(C64::new(wk.hr[k - 1], wk.hi[k - 1]) * inp.gk[k - 1].2);
                }
                gauss_i += 1;
            }
        }
        self.law = *self.node_ln.last().unwrap();
    }
}

/// A Gauss node's state-dependent part, at the node's z = E∘y (in `wk.zr`, `wk.zi`) and y: ρ̂ = mask·z z†/‖x‖² into
/// the store at node `gi` (appended when the store is that short, else overwritten), the Filon pairs' envelopes
/// e^{(Im λ_a + Im λ_b)s}y_a ȳ_b/‖x‖² = y_a ȳ_b|E_a||E_b|/‖x‖².
#[allow(clippy::too_many_arguments)]
fn gauss_node(l: &Lay, wk: &mut Work, mask: &[f64], nrm: f64, filon_loc: &[(usize, usize)], m: usize, gi: usize, g_rho: &mut Vec<f64>, env: &mut [C64]) {
    let npp = l.npp;
    let f = 1.0 / nrm;
    outer::<true>(l, &wk.zr, &wk.zi, &wk.zr, &wk.zi, &mut wk.rho_r, &mut wk.rho_i);
    for q in 0..npp {
        let k = mask[q] * f;
        wk.rho_r[q] *= k;
        wk.rho_i[q] *= k;
    }
    let at = gi * 2 * npp;
    if g_rho.len() == at {
        g_rho.extend_from_slice(&wk.rho_r);
        g_rho.extend_from_slice(&wk.rho_i);
    } else {
        g_rho[at..at + npp].copy_from_slice(&wk.rho_r);
        g_rho[at + npp..at + 2 * npp].copy_from_slice(&wk.rho_i);
    }
    for (fi, &(la, lb)) in filon_loc.iter().enumerate() {
        let ea = (wk.er[la] * wk.er[la] + wk.ei[la] * wk.ei[la]).sqrt();
        let eb = (wk.er[lb] * wk.er[lb] + wk.ei[lb] * wk.ei[lb]).sqrt();
        env[fi * m + gi] = C64::new(wk.yr[la], wk.yi[la]) * C64::new(wk.yr[lb], -wk.yi[lb]) * (ea * eb / nrm);
    }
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

impl Kernel {
    /// ln N(s) = ln(‖x(s)‖²/‖x(s_from)‖²) for s at or after the stored node `i`: the same Magnus step from node i to
    /// s -- the phases at s (the padded states and the slots), M(s) − M(s_i) exactly, the small entries' series, three
    /// Taylor terms (`advance`, no Ω₂), x = V·E∘y -- the cost of one node. x(s) into `out` when given.
    pub fn ln_norm_at(&mut self, inp: &StepIn, i: usize, s: f64, out: Option<&mut Vec<C64>>) -> f64 {
        let (ns, npp) = (self.lay.ns, self.lay.npp);
        phases_at(&self.lay, &self.lam, inp, s, &mut self.wk);
        let (l, wk) = (&self.lay, &mut self.wk);
        wk.yr.copy_from_slice(&self.node_y[i * 2 * ns..i * 2 * ns + ns]);
        wk.yi.copy_from_slice(&self.node_y[i * 2 * ns + ns..(i + 1) * 2 * ns]);
        let dt = s - self.node_s[i];
        // at a stored node (dt = 0) the gap's Ω is zero: no Magnus part
        if self.has_coupling && dt != 0.0 {
            let mprev = &self.node_m[i * 2 * npp..(i + 1) * 2 * npp];
            outer::<false>(l, &wk.ir, &wk.ii, &wk.er, &wk.ei, &mut wk.rot_r, &mut wk.rot_i);
            pma(npp, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), None, (&wk.rot_r, &wk.rot_i), (&mut wk.mc_r, &mut wk.mc_i), (&mut wk.ac_r, &mut wk.ac_i));
            for q in 0..npp {
                wk.om_r[q] = wk.mc_r[q] - mprev[q];
                wk.om_i[q] = wk.mc_i[q] - mprev[npp + q];
            }
            let nsm = self.small.len();
            for (si, sm) in self.small.iter().enumerate() {
                let add = sm.g * self.node_small[i * nsm + si] * small_series(sm.omega, dt);
                wk.om_r[sm.pi] += add.re;
                wk.om_i[sm.pi] += add.im;
            }
            advance(l, &mut wk.yr, &mut wk.yi, (&wk.om_r, &wk.om_i), 1.0, None, &mut self.ad);
        }
        for j in 0..ns {
            wk.zr[j] = wk.er[j] * wk.yr[j] - wk.ei[j] * wk.yi[j];
            wk.zi[j] = wk.er[j] * wk.yi[j] + wk.ei[j] * wk.yr[j];
        }
        bmv(l, &self.v_r, &self.v_i, &wk.zr, &wk.zi, &mut wk.xr, &mut wk.xi);
        let nrm: f64 = wk.xr.iter().zip(&wk.xi).map(|(a, b)| a * a + b * b).sum();
        if let Some(o) = out {
            o.clear();
            o.resize(inp.n, C64::ZERO);
            for (j, &p) in l.perm.iter().enumerate() {
                if p != usize::MAX {
                    o[p] = C64::new(wk.xr[j], wk.xi[j]);
                }
            }
        }
        (nrm / self.norm0).ln()
    }

    /// x(s) (the kernel's frame: block centres out) into `out` and ln N(s)/N(s_from) for any s in [s_from, τ], from
    /// the latest stored node at or before s.
    pub fn x_at(&mut self, inp: &StepIn, s: f64, out: &mut Vec<C64>) -> f64 {
        let i = self.node_s.partition_point(|&t| t <= s).max(1) - 1;
        self.ln_norm_at(inp, i, s, Some(out))
    }

    /// The jump time: s* in (s_from, τ] with ln N(s*)/N(s_from) = `target` (≤ 0), None when the law stays above it.
    /// ln N falls monotonically (d‖x‖²/ds = −x†Γx); the bracket from s_from and the stored nodes after it, then the
    /// Illinois false position on ln N(s) − target, each evaluation a partial gap from the bracket's left node.
    pub fn jump_time(&mut self, inp: &StepIn, target: f64, tol_s: f64) -> Option<f64> {
        if self.law > target {
            return None;
        }
        let nodes = self.node_s.len();
        let k = self.node_s.partition_point(|&t| t <= self.s_from).max(1) - 1;
        let (mut ia, mut sa, mut fa) = (k, self.s_from, -target);
        let mut ib = nodes - 1;
        for i in k + 1..nodes {
            let f = self.node_ln[i] - target;
            if f < 0.0 {
                ib = i;
                break;
            }
            (ia, sa, fa) = (i, self.node_s[i], f);
        }
        if ia >= ib {
            // the law meets the target exactly at the end
            return Some(self.node_s[ib]);
        }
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

    /// The walk again from a new state at s_a (after a jump; `x` in the kernel's frame at s_a): the state-independent
    /// store -- the gaps' Ω₁ and A, M and the phases at the nodes -- carries y_new from s_a to every later node and
    /// back to every earlier one (the partial gaps at s_a with their own Ω₂ from A(s_a)), Ω₂ from the gap's start state
    /// as the walk does; the nodes' y, ln N/N(s_a), and on the Gauss nodes ρ̂ (every pair but the Filon ones) and the
    /// Filon envelopes are the new state's. Its rests into `rem_err`. The next piece is then read as the first was.
    pub fn restart(&mut self, inp: &StepIn, sa: f64, x: &[C64]) {
        let n = inp.n;
        let (ns, npp) = (self.lay.ns, self.lay.npp);
        let m = self.points;
        let nodes = self.node_s.len();
        let k = self.node_s.partition_point(|&t| t <= sa).max(1) - 1;
        self.s_from = sa;
        phases_at(&self.lay, &self.lam, inp, sa, &mut self.wk);
        let (l, wk) = (&self.lay, &mut self.wk);
        // y(s_a) = E(s_a)⁻¹ ∘ W x
        for b in 0..l.nb {
            let (mb, so) = (l.size[b], l.soff[b]);
            for r in 0..mb {
                let a = l.perm[so + r];
                let mut acc = C64::ZERO;
                for c in 0..mb {
                    let p = l.perm[so + c];
                    acc = acc.mul_add(self.w[a * n + p], x[p]);
                }
                let y = acc * C64::new(wk.ir[so + r], wk.ii[so + r]);
                (wk.ya_r[so + r], wk.ya_i[so + r]) = (y.re, y.im);
            }
        }
        // ‖x(s_a)‖², the new law's base
        for j in 0..ns {
            wk.zr[j] = wk.er[j] * wk.ya_r[j] - wk.ei[j] * wk.ya_i[j];
            wk.zi[j] = wk.er[j] * wk.ya_i[j] + wk.ei[j] * wk.ya_r[j];
        }
        bmv(l, &self.v_r, &self.v_i, &wk.zr, &wk.zi, &mut wk.xr, &mut wk.xi);
        self.norm0 = wk.xr.iter().zip(&wk.xi).map(|(a, b)| a * a + b * b).sum();
        // the partial gap [s_k, s_a]: Ω₁ = M(s_a) − M(s_k) (with the small entries' series), A(s_a)
        if self.has_coupling {
            let mk = &self.node_m[k * 2 * npp..(k + 1) * 2 * npp];
            outer::<false>(l, &wk.ir, &wk.ii, &wk.er, &wk.ei, &mut wk.rot_r, &mut wk.rot_i);
            pma(npp, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), Some((&self.ga_re, &self.ga_im)), (&wk.rot_r, &wk.rot_i), (&mut wk.mc_r, &mut wk.mc_i), (&mut wk.ap_r, &mut wk.ap_i));
            for q in 0..npp {
                wk.ks_r[q] = wk.mc_r[q] - mk[q];
                wk.ks_i[q] = wk.mc_i[q] - mk[npp + q];
            }
            let dt = sa - self.node_s[k];
            let nsm = self.small.len();
            for (si, sm) in self.small.iter().enumerate() {
                let add = sm.g * self.node_small[k * nsm + si] * small_series(sm.omega, dt);
                wk.ks_r[sm.pi] += add.re;
                wk.ks_i[sm.pi] += add.im;
                let now = sm.g * C64::new(wk.ir[sm.la], wk.ii[sm.la]) * C64::new(wk.er[sm.lb], wk.ei[sm.lb]) * C64::new(wk.hr[sm.ki], wk.hi[sm.ki]);
                wk.ap_r[sm.pi] += now.re;
                wk.ap_i[sm.pi] += now.im;
            }
        }
        // the pairs on the nodes from here on: every pair but the Filon ones
        fit(&mut self.keep, npp);
        for &q in &l.pidx {
            self.keep[q] = 1.0;
        }
        for &(a, b) in &self.filon {
            self.keep[l.pair(self.block_of[a], a, b)] = 0.0;
        }
        let mut rest = 0.0;
        let gom = |i: usize| (&self.gap_om[i * 2 * npp..i * 2 * npp + npp], &self.gap_om[i * 2 * npp + npp..(i + 1) * 2 * npp]);
        let gaa = |i: usize| (&self.gap_a[i * 2 * npp..i * 2 * npp + npp], &self.gap_a[i * 2 * npp + npp..(i + 1) * 2 * npp]);
        let store = StoreAt { l, keep: &self.keep, filon_loc: &self.filon_loc, m, ns, node_e: &self.node_e, v_r: &self.v_r, v_i: &self.v_i, gauss_of: &self.gauss_of, norm0: self.norm0 };
        // forward from s_a
        wk.yr.copy_from_slice(&wk.ya_r);
        wk.yi.copy_from_slice(&wk.ya_i);
        if k + 1 < nodes {
            if self.has_coupling {
                let (g_r, g_i) = gom(k + 1);
                for q in 0..npp {
                    wk.om_r[q] = g_r[q] - wk.ks_r[q];
                    wk.om_i[q] = g_i[q] - wk.ks_i[q];
                }
                let (b_r, b_i) = gaa(k + 1);
                rest += advance(l, &mut wk.yr, &mut wk.yi, (&wk.om_r, &wk.om_i), 1.0, Some((&wk.ap_r, &wk.ap_i, b_r, b_i, self.node_s[k + 1] - sa)), &mut self.ad);
            }
            store.at(k + 1, wk, &mut self.node_y, &mut self.node_ln, &mut self.g_rho, &mut self.env);
            for i in k + 2..nodes {
                if self.has_coupling {
                    let ((a_r, a_i), (b_r, b_i)) = (gaa(i - 1), gaa(i));
                    rest += advance(l, &mut wk.yr, &mut wk.yi, gom(i), 1.0, Some((a_r, a_i, b_r, b_i, self.node_s[i] - self.node_s[i - 1])), &mut self.ad);
                }
                store.at(i, wk, &mut self.node_y, &mut self.node_ln, &mut self.g_rho, &mut self.env);
            }
        }
        // back from s_a
        wk.yr.copy_from_slice(&wk.ya_r);
        wk.yi.copy_from_slice(&wk.ya_i);
        if self.has_coupling {
            let (a_r, a_i) = gaa(k);
            rest += advance(l, &mut wk.yr, &mut wk.yi, (&wk.ks_r, &wk.ks_i), -1.0, Some((a_r, a_i, &wk.ap_r, &wk.ap_i, sa - self.node_s[k])), &mut self.ad);
        }
        store.at(k, wk, &mut self.node_y, &mut self.node_ln, &mut self.g_rho, &mut self.env);
        for i in (1..=k).rev() {
            if self.has_coupling {
                let ((a_r, a_i), (b_r, b_i)) = (gaa(i - 1), gaa(i));
                rest += advance(l, &mut wk.yr, &mut wk.yi, gom(i), -1.0, Some((a_r, a_i, b_r, b_i, self.node_s[i] - self.node_s[i - 1])), &mut self.ad);
            }
            store.at(i - 1, wk, &mut self.node_y, &mut self.node_ln, &mut self.g_rho, &mut self.env);
        }
        self.rem_err = self.spread * rest;
        self.law = *self.node_ln.last().unwrap();
    }
}

/// What `restart` writes at a node: y, ln N/N(s_a), and on a Gauss node ρ̂ and the Filon envelopes (`gauss_node`).
struct StoreAt<'a> {
    l: &'a Lay,
    keep: &'a [f64],
    filon_loc: &'a [(usize, usize)],
    m: usize,
    ns: usize,
    node_e: &'a [f64],
    v_r: &'a [f64],
    v_i: &'a [f64],
    gauss_of: &'a [usize],
    norm0: f64,
}

impl StoreAt<'_> {
    fn at(&self, i: usize, wk: &mut Work, node_y: &mut [f64], node_ln: &mut [f64], g_rho: &mut Vec<f64>, env: &mut [C64]) {
        let ns = self.ns;
        wk.er.copy_from_slice(&self.node_e[i * 2 * ns..i * 2 * ns + ns]);
        wk.ei.copy_from_slice(&self.node_e[i * 2 * ns + ns..(i + 1) * 2 * ns]);
        for j in 0..ns {
            wk.zr[j] = wk.er[j] * wk.yr[j] - wk.ei[j] * wk.yi[j];
            wk.zi[j] = wk.er[j] * wk.yi[j] + wk.ei[j] * wk.yr[j];
        }
        bmv(self.l, self.v_r, self.v_i, &wk.zr, &wk.zi, &mut wk.xr, &mut wk.xi);
        let nrm: f64 = wk.xr.iter().zip(&wk.xi).map(|(a, b)| a * a + b * b).sum();
        node_y[i * 2 * ns..i * 2 * ns + ns].copy_from_slice(&wk.yr);
        node_y[i * 2 * ns + ns..(i + 1) * 2 * ns].copy_from_slice(&wk.yi);
        node_ln[i] = (nrm / self.norm0).ln();
        let gi = self.gauss_of[i];
        if gi != usize::MAX {
            gauss_node(self.l, wk, self.keep, nrm, self.filon_loc, self.m, gi, g_rho, env);
        }
    }
}

impl Kernel {
    /// The sums over the piece [s_a, s_e] from the store's Gauss nodes and its kick (`kick`): the pairs on the nodes
    /// by the Lagrange weights' integrals W_i(u_e) − W_i(u_a), W_i(u) = (τ/2)·w_i Σ_{l<m} ((2l + 1)/2)·P_l(t_i)·
    /// ∫_{−1}^{u} P_l, u = 2s/τ − 1 (the whole step: the Gauss weights); the Filon pairs by the same interpolation
    /// against their own phase, Ŝ_ab = (τ/2)e^{−iΔτ/2} Σ_i pw_i·g_i, pw_i = Σ_l w_i((2l + 1)/2)P_l(t_i)·q_l,
    /// q_l = ∫_{u_a}^{u_e} P_l e^{iκt} (`filon_moments`), κ = −Δτ/2, Δ = Re(λ_a − λ_b).
    pub fn sums_on(&mut self, inp: &StepIn, sa: f64, se: f64) {
        let n = inp.n;
        let nn = n * n;
        let npp = self.lay.npp;
        let slots = inp.grads.len();
        let m = self.points;
        let tau = inp.tau;
        let (ua, ue) = (2.0 * sa / tau - 1.0, 2.0 * se / tau - 1.0);
        legendre_integrals(ua, m, &mut self.pl, &mut self.il_a);
        legendre_integrals(ue, m, &mut self.pl, &mut self.il_e);
        for l in 0..m {
            self.il_e[l] -= self.il_a[l];
        }
        self.wpart.clear();
        for i in 0..m {
            let row = &self.leg[i * m..(i + 1) * m];
            let mut w = 0.0;
            for l in 0..m {
                w += row[l] * self.il_e[l];
            }
            self.wpart.push(0.5 * tau * w);
        }
        fit(&mut self.sp_r, slots * npp);
        fit(&mut self.sp_i, slots * npp);
        for i in 0..m {
            let (rr, ri) = (&self.g_rho[i * 2 * npp..i * 2 * npp + npp], &self.g_rho[i * 2 * npp + npp..(i + 1) * 2 * npp]);
            for si in 0..slots {
                let c = self.g_hk[i * slots + si].scale(self.wpart[i]);
                let (acc_r, acc_i) = (&mut self.sp_r[si * npp..(si + 1) * npp], &mut self.sp_i[si * npp..(si + 1) * npp]);
                for q in 0..npp {
                    acc_r[q] = c.re.mul_add(rr[q], acc_r[q]);
                    acc_r[q] = (-c.im).mul_add(ri[q], acc_r[q]);
                    acc_i[q] = c.re.mul_add(ri[q], acc_i[q]);
                    acc_i[q] = c.im.mul_add(rr[q], acc_i[q]);
                }
            }
        }
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        for si in 0..slots {
            for (e, &(a, b)) in self.pairs.iter().enumerate() {
                let q = si * npp + self.lay.pidx[e];
                self.sums[si * nn + a * n + b] = C64::new(self.sp_r[q], self.sp_i[q]);
            }
        }
        // the Filon pairs
        let nfp = self.filon.len();
        if nfp > 0 {
            self.pw.clear();
            self.pw.resize(nfp * m, C64::ZERO);
            for fi in 0..nfp {
                let (a, b) = self.filon[fi];
                let delta = (self.lam[a] - self.lam[b]).re;
                if let Some(rj) = self.filon[..fi].iter().position(|&(c, d)| c == b && d == a) {
                    // the opposite pair turns the other way: its weights conjugate
                    for i in 0..m {
                        self.pw[fi * m + i] = self.pw[rj * m + i].conj();
                    }
                } else {
                    filon_moments(-delta * tau * 0.5, ua, ue, m, inp.tol, &mut self.q, &mut self.pl);
                    for i in 0..m {
                        let row = &self.leg[i * m..(i + 1) * m];
                        let mut acc = C64::ZERO;
                        for l in 0..m {
                            acc += self.q[l].scale(row[l]);
                        }
                        self.pw[fi * m + i] = acc;
                    }
                }
                let shift = C64::cis(-delta * tau * 0.5).scale(0.5 * tau);
                for si in 0..slots {
                    let mut acc = C64::ZERO;
                    for i in 0..m {
                        acc = acc.mul_add(self.pw[fi * m + i], self.env[fi * m + i] * self.g_hk[i * slots + si]);
                    }
                    self.sums[si * nn + a * n + b] += shift * acc;
                }
            }
        }
        self.kick_from_sums(inp, slots);
    }

    /// The kick on the sums as they stand: S_lab = V Ŝ V† per slot (S_lab[q][p] = Σ x_q x_p*), −Σ Re Σ_pq
    /// ∂G[p][q]·S_lab[q][p].
    fn kick_from_sums(&mut self, inp: &StepIn, slots: usize) {
        let n = inp.n;
        let nn = n * n;
        self.slab.clear();
        self.slab.resize(nn, C64::ZERO);
        self.kick = [0.0; 3];
        let mut t2 = std::mem::take(&mut self.tmp);
        t2.clear();
        t2.resize(nn, C64::ZERO);
        for si in 0..slots {
            let sm = &self.sums[si * nn..(si + 1) * nn];
            for &(q, b) in &self.pairs {
                let mut acc = C64::ZERO;
                for &a in &inp.blocks[self.block_of[q]] {
                    acc = acc.mul_add(self.v[q * n + a], sm[a * n + b]);
                }
                t2[q * n + b] = acc;
            }
            for &(q, p) in &self.pairs {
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
                    f += (gm[p * n + q] * self.slab[q * n + p]).re;
                }
                self.kick[i] -= f;
            }
        }
        self.tmp = t2;
    }
}

#[cfg(test)]
mod tests;
