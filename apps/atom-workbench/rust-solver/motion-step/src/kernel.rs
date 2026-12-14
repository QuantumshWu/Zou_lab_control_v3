//! The known-frequency kernel: one step's propagation of the internal state on G (the generator's exact blocks, any
//! number of states and blocks of any sizes) at the step's middle node, with its kick, survival law and dense output
//! (FINAL_8state_pipeline §2.4; the derivation LIMIT_F_stepkernel.md §2, §53.14):
//! 1. the rest generator's eigen-decomposition per block, its centre out (a common phase per block cancels in every
//!    within-block form), by the one implementation (`motion_core::eig_in`);
//! 2. in the eigen-basis each coupling entry turns at its own known frequency ω = λ_p − λ_q − ν_k;
//! 3. the interaction picture y (x = V e^{−i(Λ−C)s} y) carried node to node by the first Magnus term integrated
//!    exactly at those frequencies, M(s) = E⁻¹(s)·[Σ_k H_k(s)·(Ĝ_k ⊘ iω)]·E(s), Ω₁ = M(s_b) − M(s_a); an entry with
//!    |ω|τ small by its own series; e^{Ω₁} by three Taylor terms;
//! 4. one Gauss–Legendre rule over the step and one table of terms (`terms`): every coupling entry (a, b, k) at its
//!    frequency, every pair's kick form and its ring in ‖x‖². One cap c: entries turning faster than it leave the walk,
//!    pairs turning faster leave the nodes (Filon weights on the same nodes, exact moments, for those that stay in the
//!    kick: the envelope e^{(Im λ_a + Im λ_b)s}y_a y_b*H_k/‖x‖² is slow), and pairs leave the kick smallest first. The
//!    norm's entries off the nodes (the components of 1/‖x‖² the rule does not resolve) are booked, or, where their
//!    first order does not fit, carried to first order (1/N = 1/N_s − N_f/N_s² + O(ε²), LIMIT_F §52.1.3): each one's
//!    resonant term with its own pair exactly on the nodes, its cross terms and ε² by their bounds. Each by one bound
//!    (`term_bound`, integration by parts on the state's own amplitudes and their variation, no a priori norm), all in
//!    one room b; the cap the cheapest open one. The bounds are assumed from x0 (`predict`) and checked on what the
//!    walk saw, from the step's start and after every jump from the new state (`account`); where they do not fit the
//!    same walk goes again with the cap raised or fewer drops (`settle`): the rule's order is set by the account.
//!    Where no term stays on the walk (no coupling slot, or every entry off) y is constant: the states and the law
//!    exact (LIMIT_F §52.1.1). With no term in the table at all the walk lays no nodes, and each piece's own rule is
//!    laid on the piece when it is read (`walk`, `sums_on`);
//! 5. the kick contracted with V†∂G_kV once; the survival law the norm's log (an identity of the no-jump evolution);
//!    the states at any time from the node store.
//!
//! **One walk, its pieces.** The walk from the step's start state (`run`) stores, per node, what does not depend on
//! the state -- the gap's Ω₁, A = dM/ds, M, the phases -- and what does -- y, ln N, and on the rule's nodes ρ̂ and the
//! Filon pairs' envelopes. A piece [s_a, s_e] of the step is read from that store: the jump time (`jump_time`), the
//! sums by the partial integration weights W_i(u_e) − W_i(u_a) of the same nodes (`sums_on`; the whole step,
//! u_a = −1 and u_e = 1, gives the plain Gauss weights bit for bit), the states and the law (`x_at`). After a jump at
//! s_a the same gaps carry the new state forward and back over every node (`restart`) and the next piece is read the
//! same way; where y is constant the store is laid on the piece itself, the same walk on [s_a, s_e]. Every piece of
//! every step goes this one way, whatever the number of jumps, states, blocks, pairs, slots or nodes: no piece is
//! walked again by a second kernel, and no size is refused.
//!
//! **Layout.** The states block after block, a block's matrices column-major and the blocks' matrices one after
//! another (`Lay`). Every per-node operation is a loop over blocks and columns with the rows four at a time (`F4`;
//! a block's last group its remaining rows, its register's other lanes landing on places written after it or on the
//! `LANES` spare places after every vector), or a pass four at a time over the contiguous pair arrays: one code for
//! any block structure. Every buffer is the thread's kernel's own, sized to the step at hand and reused step after
//! step; the walk writes each node's M, Ω₁, A and ρ̂ in its place in the store.
//!
//! A numerical failure (a non-finite value, a decomposition that cannot be made) is recorded (`kernel_failed`) and the
//! step reports it.
use motion_core::{larger, smaller};
use motion_core::C64;
use motion_core::{COMPLEX, DIVISION, ELEMENTARY};

/// The Taylor terms of e^{Ω₁} on a gap: y ← Σ_{k≤3} Ω^k y/k!, in the walk (`run`), the walk after a jump (`restart`)
/// and the dense output (`ln_norm_at`: the readings, the middle state, the jump-time search), all by `advance`.
/// - Why three: the walk is second order per gap -- Ω₁ + Ω₂ --, and three terms leave O(‖Ω‖⁴) = O(h⁴), one order
///   above the Magnus layer's O(h³), so the truncation never sets the walk's error order; two would leave ‖Ω‖³/6 =
///   O(h³). Each further term costs a block mat-vec a gap.
/// - Booked by the two-layer estimate (LIMIT_F §16.1, LIMIT_H), on the state itself: per gap the next layer of each
///   truncation as a vector -- the Taylor layer Ω⁴y/24 (one more mat-vec on the third term) and the Magnus layer
///   Ω₂y (the second term against the first) --, summed with their signs from the walk's start, and at every node
///   taken to the state's own norm x = V·E∘y (`node_rest`: 2‖δx‖/‖x‖, ρ̂'s error); the walk books the largest over
///   its nodes (`walk_err`), the walk after a jump its own, forward and back (`rem_err`). No norm of Ω and no decay
///   spread enter: Ω's entries are graded by e^{(Im λ_p − Im λ_q)s}, so ‖Ω‖_F and e^{(max − min Im λ)τ} measure the
///   interaction picture, not the state (they gave rests to 10¹²⁸ at 100 G where the state's own were 10⁻⁴).
///   The step books (`booked` + `rule` + rest)·length (`step.rs`).
/// - The dense output's partial gap [s_i, s] (first Magnus term, three Taylor terms) leaves out its second Magnus
///   term. Booked by the whole gap's: with A resolved over the gap -- the assumption of the walk's own two-ended Ω₂,
///   (h²/12)[A_b, A_a] = (h³/12)[A', A_a] --, the partial gap's term is (h'/h)³ of the whole gap's. So a dense reading
///   inside a gap carries its start node's rest plus the whole gap's 2‖V(E∘Ω₂y)‖/‖x‖ (`second_term`, `node_rest`),
///   and `walk_err` is the largest of these and of the nodes' rests; after a jump `rem_err` the same from the node
///   at or before s_a on, that gap's term on the new state. The readings, the middle state (the diffusion) and the
///   jump time are what they were; only the account takes the partial gaps in.
const TAYLOR: usize = 3;

/// The turn |ω|τ over the step below which a coupling entry is integrated by its own series rather than as Ĝ ⊘ iω
/// (dimensionless). Basis: the series φ(x) = Σ_{k<8} x^k/(k+1)!, x = iω·dt with dt ≤ τ, is cut at |x|⁸/9! ≤ 1.1·10⁻¹⁶
/// below it; above it the regular form's difference M(s_b) − M(s_a) loses u/(|ω|·dt) ≤ u·τ/(0.05·dt) to cancellation,
/// far below the kernel's tolerance for any node gap the rule lays. The switch moves no error past round-off.
const SMALL_TURN: f64 = 0.05;

/// The cap's cost model (`Kernel::walk`), in cycles, measured on one pinned core (100 G 2°, the rung-1 run): the walk
/// takes 12.1 cycles a unit of m·(40 + pairs on the nodes·slots), a piece's weights about one cycle per m², and a Filon
/// pair FILON_M2 cycles per m² a piece (measured as 1.15 + 1.18 per m² a pair and its conjugate, m = 675, cap 100 turns
/// forced, when every frequency made its own moments and weights; now a pair's envelope coefficients and their move to
/// the piece, `envelope_coefficients`, `to_piece`, at most that), plus FILON_PAIR cycles a pair whatever m: the part
/// of a pair's Filon sum that does not grow as m² -- its envelope on the nodes, its frequency's Bessel factors or
/// moments, its entry's phases --, which at m = 675 hid under the m² term and at the few points of a small step is all
/// of it (PGC3D, m ≈ 5: 0.43 µs a pair in the Filon block, about 1570 cycles, against 2·FILON_M2·m² ≈ 67;
/// IMPL_kernel_tolerance §10.9). Without it the caps that put entries off the nodes looked 20 times cheaper than they
/// are. Constants of the machine's arithmetic, not of a scene: they only rank the caps the bounds leave open, never
/// open one.
const WALK_CYCLES: f64 = 12.1;
const FILON_M2: f64 = 1.2;
const FILON_PAIR: f64 = 1500.0;

/// The f64 lanes of one 256-bit register: rows four at a time, the pair arrays rounded up to whole registers, and every
/// state or pair vector with this many places after it (`Lay`, `Work`). A width, not a capacity: any block size, any
/// number of blocks.
const LANES: usize = 4;

/// Four f64 lanes: one 256-bit register where the build has AVX2 and FMA (the solver's builds do,
/// `apps/atom-workbench/.cargo/config.toml`), else four reals. The same operations either way, each fused
/// multiply-add rounded once, so both give the same bits. Loads and stores check their bounds.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod lanes {
    use core::arch::x86_64::*;
    #[derive(Clone, Copy)]
    pub(super) struct F4(__m256d);
    impl F4 {
        #[inline(always)]
        pub fn zero() -> F4 {
            unsafe { F4(_mm256_setzero_pd()) }
        }
        #[inline(always)]
        pub fn splat(x: f64) -> F4 {
            unsafe { F4(_mm256_set1_pd(x)) }
        }
        #[inline(always)]
        pub fn load(s: &[f64], i: usize) -> F4 {
            assert!(i + 4 <= s.len());
            unsafe { F4(_mm256_loadu_pd(s.as_ptr().add(i))) }
        }
        #[inline(always)]
        pub fn store(self, s: &mut [f64], i: usize) {
            assert!(i + 4 <= s.len());
            unsafe { _mm256_storeu_pd(s.as_mut_ptr().add(i), self.0) }
        }
        /// The first k lanes from s[i..i + k] (k ≤ 4); the others s's next values where s has them, else zero: a
        /// caller keeps only the first k lanes of what it makes of them. Past s's end the values one by one (no
        /// masked load: a later load of a masked store's values cannot be forwarded).
        #[inline(always)]
        pub fn load_n(s: &[f64], i: usize, k: usize) -> F4 {
            if i + 4 <= s.len() {
                return F4::load(s, i);
            }
            assert!(k <= 4 && i + k <= s.len());
            let mut a = [0.0; 4];
            for (t, v) in a.iter_mut().enumerate() {
                if i + t < s.len() {
                    *v = s[i + t];
                }
            }
            unsafe { F4(_mm256_loadu_pd(a.as_ptr())) }
        }
        /// The first k lanes into s[i..i + k] (k ≤ 4); where s has room the other lanes land on s's next places, which
        /// the caller writes later (`bmv`, `outer`: the next rows or columns of the same pass). At s's end the k lanes
        /// one by one.
        #[inline(always)]
        pub fn store_n(self, s: &mut [f64], i: usize, k: usize) {
            if i + 4 <= s.len() {
                return self.store(s, i);
            }
            let mut a = [0.0; 4];
            unsafe { _mm256_storeu_pd(a.as_mut_ptr(), self.0) }
            for (t, v) in a.into_iter().enumerate() {
                if t < k {
                    s[i + t] = v;
                }
            }
        }
        /// self·b + c
        #[inline(always)]
        pub fn fma(self, b: F4, c: F4) -> F4 {
            unsafe { F4(_mm256_fmadd_pd(self.0, b.0, c.0)) }
        }
        /// self·b − c
        #[inline(always)]
        pub fn fms(self, b: F4, c: F4) -> F4 {
            unsafe { F4(_mm256_fmsub_pd(self.0, b.0, c.0)) }
        }
        /// c − self·b
        #[inline(always)]
        pub fn fnma(self, b: F4, c: F4) -> F4 {
            unsafe { F4(_mm256_fnmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        pub fn mul(self, b: F4) -> F4 {
            unsafe { F4(_mm256_mul_pd(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn add(self, b: F4) -> F4 {
            unsafe { F4(_mm256_add_pd(self.0, b.0)) }
        }
        #[inline(always)]
        pub fn broadcast(self, lane: usize) -> F4 {
            unsafe {
                F4(match lane {
                    0 => _mm256_permute4x64_pd::<0x00>(self.0),
                    1 => _mm256_permute4x64_pd::<0x55>(self.0),
                    2 => _mm256_permute4x64_pd::<0xaa>(self.0),
                    _ => _mm256_permute4x64_pd::<0xff>(self.0),
                })
            }
        }
        #[inline(always)]
        pub fn sub(self, b: F4) -> F4 {
            unsafe { F4(_mm256_sub_pd(self.0, b.0)) }
        }
    }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
mod lanes {
    #[derive(Clone, Copy)]
    pub(super) struct F4([f64; 4]);
    impl F4 {
        #[inline(always)]
        pub fn zero() -> F4 {
            F4([0.0; 4])
        }
        #[inline(always)]
        pub fn splat(x: f64) -> F4 {
            F4([x; 4])
        }
        #[inline(always)]
        pub fn load(s: &[f64], i: usize) -> F4 {
            F4(s[i..i + 4].try_into().unwrap())
        }
        #[inline(always)]
        pub fn store(self, s: &mut [f64], i: usize) {
            s[i..i + 4].copy_from_slice(&self.0);
        }
        #[inline(always)]
        pub fn load_n(s: &[f64], i: usize, k: usize) -> F4 {
            assert!(k <= 4 && i + k <= s.len());
            let mut a = [0.0; 4];
            for (t, v) in a.iter_mut().enumerate() {
                if i + t < s.len() {
                    *v = s[i + t];
                }
            }
            F4(a)
        }
        #[inline(always)]
        pub fn store_n(self, s: &mut [f64], i: usize, k: usize) {
            if i + 4 <= s.len() {
                return self.store(s, i);
            }
            for (t, v) in self.0.into_iter().enumerate() {
                if t < k {
                    s[i + t] = v;
                }
            }
        }
        #[inline(always)]
        pub fn fma(self, b: F4, c: F4) -> F4 {
            F4(std::array::from_fn(|t| self.0[t].mul_add(b.0[t], c.0[t])))
        }
        #[inline(always)]
        pub fn fms(self, b: F4, c: F4) -> F4 {
            F4(std::array::from_fn(|t| self.0[t].mul_add(b.0[t], -c.0[t])))
        }
        #[inline(always)]
        pub fn fnma(self, b: F4, c: F4) -> F4 {
            F4(std::array::from_fn(|t| (-self.0[t]).mul_add(b.0[t], c.0[t])))
        }
        #[inline(always)]
        pub fn mul(self, b: F4) -> F4 {
            F4(std::array::from_fn(|t| self.0[t] * b.0[t]))
        }
        #[inline(always)]
        pub fn sub(self, b: F4) -> F4 {
            F4(std::array::from_fn(|t| self.0[t] - b.0[t]))
        }
    }
}
use lanes::F4;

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
    /// The coupling slots (k ≥ 1 with a number), those with a gradient number first: generator, rate ν_k in time from
    /// the step's start, phase P_k at s = 0.
    pub gk: Vec<(&'a [C64], f64, C64)>,
    /// The kick's forms per summed slot (0 first, then the coupling slots with a gradient number, the first
    /// `grads.len() − 1` of `gk`; a slot whose gradient is all zero has no kick entry): per axis ∂_iG (n × n).
    pub grads: Vec<[&'a [C64]; 3]>,
    pub tau: f64,
    pub x0: &'a [C64],
    /// The target relative accuracy of the step's integrals.
    pub tol: f64,
}

/// The walk's layout (module documentation): the states block after block, block b's m_b states at
/// `soff[b]..soff[b] + m_b`; its matrix entry (r, c) at `poff[b] + c·m_b + r` (column-major), the blocks' matrices one
/// after another. `ns` = n; `npp` the pair arrays' length, Σ m_b² rounded up to `LANES` (the rest zero).
#[derive(Clone, Default)]
pub(crate) struct Lay {
    pub nb: usize,
    pub size: Vec<usize>,
    pub soff: Vec<usize>,
    pub poff: Vec<usize>,
    pub ns: usize,
    pub npp: usize,
    /// The model's state at each place.
    pub perm: Vec<usize>,
    /// Each model state's place.
    pub lpos: Vec<usize>,
    /// Each pair of `Kernel::pairs`, in its order, at its place.
    pub pidx: Vec<usize>,
    /// ‖v_p‖ of the state at each place (column p of V in its block, `Kernel::layout`): the rests' bound (`node_rest`).
    pub cn: Vec<f64>,
}

impl Lay {
    /// The layout of `blocks` (n states), in place: its vectors reused.
    fn set(&mut self, blocks: &[Vec<usize>], n: usize) {
        self.nb = blocks.len();
        for v in [&mut self.size, &mut self.soff, &mut self.poff, &mut self.perm, &mut self.pidx] {
            v.clear();
        }
        self.lpos.clear();
        self.lpos.resize(n, 0);
        let (mut so, mut po) = (0, 0);
        for blk in blocks {
            let m = blk.len();
            self.size.push(m);
            self.soff.push(so);
            self.poff.push(po);
            for (r, &p) in blk.iter().enumerate() {
                self.lpos[p] = so + r;
            }
            self.perm.extend(blk.iter().copied());
            so += m;
            po += m * m;
        }
        self.ns = so;
        self.npp = po.div_ceil(LANES) * LANES;
    }
    /// The place of the pair (a, b) of block `block`: row a, column b.
    fn pair(&self, block: usize, a: usize, b: usize) -> usize {
        let (so, m) = (self.soff[block], self.size[block]);
        self.poff[block] + (self.lpos[b] - so) * m + (self.lpos[a] - so)
    }
}

/// A coupling entry with |ω|τ below `SMALL_TURN`, integrated by its own series: its pair's place, its row's
/// and column's places, its slot, g = −i·P_k·Ĝ_k[a][b], ω.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Small {
    pub pi: usize,
    pub la: usize,
    pub lb: usize,
    pub ki: usize,
    pub g: C64,
    pub omega: C64,
}

/// `advance`'s own vectors (per state, `LANES` places after them as `Work`'s).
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
    /// The walk's rests summed with their signs, in y, from the walk's start (`advance` with `book`).
    acc_r: Vec<f64>,
    acc_i: Vec<f64>,
}

/// The walk's working vectors: per state, per slot, per pair place, one time's phases. A state or pair vector has
/// `LANES` places after its ns or npp: a register read or written at a block's last rows stays in it (the extra
/// places' values are of no use and never read as values).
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
    om_r: Vec<f64>,
    om_i: Vec<f64>,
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

/// v to `len` places, the places it had kept as they are (no pass over them): for a store whose every place is
/// written before it is read.
fn size(v: &mut Vec<f64>, len: usize) {
    v.resize(len, 0.0);
}

impl AdvScratch {
    fn fit(&mut self, ns: usize) {
        let ns = ns + LANES;
        for v in [&mut self.tr, &mut self.ti, &mut self.ur, &mut self.ui, &mut self.w2r, &mut self.w2i, &mut self.v1r, &mut self.v1i, &mut self.v2r, &mut self.v2i, &mut self.acc_r, &mut self.acc_i] {
            fit(v, ns);
        }
    }
}

impl Work {
    fn fit(&mut self, ns: usize, npp: usize, kc: usize) {
        for v in [&mut self.er, &mut self.ei, &mut self.ir, &mut self.ii, &mut self.yr, &mut self.yi, &mut self.ya_r, &mut self.ya_i, &mut self.zr, &mut self.zi, &mut self.xr, &mut self.xi] {
            fit(v, ns + LANES);
        }
        for v in [&mut self.hr, &mut self.hi] {
            fit(v, kc);
        }
        for v in [
            &mut self.rot_r, &mut self.rot_i, &mut self.mc_r, &mut self.mc_i, &mut self.om_r, &mut self.om_i, &mut self.ap_r, &mut self.ap_i, &mut self.ks_r, &mut self.ks_i, &mut self.rho_r, &mut self.rho_i,
        ] {
            fit(v, npp + LANES);
        }
        for v in [&mut self.pre, &mut self.pim, &mut self.ore, &mut self.oim] {
            fit(v, ns + kc);
        }
    }
}

/// out = X·v, X block-diagonal in the layout: per block and per four rows (the last group the block's remaining
/// rows), the columns' contributions in two registers.
#[inline]
fn bmv(l: &Lay, xr: &[f64], xi: &[f64], vr: &[f64], vi: &[f64], or_: &mut [f64], oi: &mut [f64]) {
    for b in 0..l.nb {
        let (m, so, po) = (l.size[b], l.soff[b], l.poff[b]);
        let (bvr, bvi) = (&vr[so..so + m], &vi[so..so + m]);
        for r0 in (0..m).step_by(LANES) {
            let k = (m - r0).min(LANES);
            let (mut ar, mut ai) = (F4::zero(), F4::zero());
            for c in 0..m {
                let (br, bi) = (F4::splat(bvr[c]), F4::splat(bvi[c]));
                let (cr, ci) = (F4::load_n(xr, po + c * m + r0, k), F4::load_n(xi, po + c * m + r0, k));
                ar = cr.fma(br, ar);
                ar = ci.fnma(bi, ar);
                ai = cr.fma(bi, ai);
                ai = ci.fma(br, ai);
            }
            ar.store_n(or_, so + r0, k);
            ai.store_n(oi, so + r0, k);
        }
    }
}

/// Two independent `bmv`s side by side, o1 = X1·v1 and o2 = X2·v2: each register's sums the one `bmv` makes, in its
/// order (the same numbers); the two chains interleaved, so each waits less on its own last multiply-add.
#[inline]
#[allow(clippy::too_many_arguments)]
fn bmv2(l: &Lay, x1: (&[f64], &[f64]), v1: (&[f64], &[f64]), o1: (&mut [f64], &mut [f64]), x2: (&[f64], &[f64]), v2: (&[f64], &[f64]), o2: (&mut [f64], &mut [f64])) {
    for b in 0..l.nb {
        let (m, so, po) = (l.size[b], l.soff[b], l.poff[b]);
        let (avr, avi) = (&v1.0[so..so + m], &v1.1[so..so + m]);
        let (bvr, bvi) = (&v2.0[so..so + m], &v2.1[so..so + m]);
        for r0 in (0..m).step_by(LANES) {
            let k = (m - r0).min(LANES);
            let (mut ar, mut ai, mut br_, mut bi_) = (F4::zero(), F4::zero(), F4::zero(), F4::zero());
            for c in 0..m {
                let (pr, pi) = (F4::splat(avr[c]), F4::splat(avi[c]));
                let (qr, qi) = (F4::splat(bvr[c]), F4::splat(bvi[c]));
                let (cr, ci) = (F4::load_n(x1.0, po + c * m + r0, k), F4::load_n(x1.1, po + c * m + r0, k));
                let (dr, di) = (F4::load_n(x2.0, po + c * m + r0, k), F4::load_n(x2.1, po + c * m + r0, k));
                ar = cr.fma(pr, ar);
                br_ = dr.fma(qr, br_);
                ar = ci.fnma(pi, ar);
                br_ = di.fnma(qi, br_);
                ai = cr.fma(pi, ai);
                bi_ = dr.fma(qi, bi_);
                ai = ci.fma(pr, ai);
                bi_ = di.fma(qr, bi_);
            }
            ar.store_n(o1.0, so + r0, k);
            ai.store_n(o1.1, so + r0, k);
            br_.store_n(o2.0, so + r0, k);
            bi_.store_n(o2.1, so + r0, k);
        }
    }
}

/// out(r, c) = a_r·b_c per block (b_c conjugated when CONJ), four rows at a time, each four rows' a once for every
/// column. The rows' groups from the last: a last group's extra lanes land on the next column's first rows, which the
/// first group writes after it (`F4::store_n`).
#[inline]
fn outer<const CONJ: bool>(l: &Lay, ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64], or_: &mut [f64], oi: &mut [f64]) {
    for b in 0..l.nb {
        let (m, so, po) = (l.size[b], l.soff[b], l.poff[b]);
        for r in (0..m).step_by(LANES).rev() {
            let k = (m - r).min(LANES);
            let (a_r, a_i) = (F4::load_n(ar, so + r, k), F4::load_n(ai, so + r, k));
            for c in 0..m {
                let (b_r, b_i) = (F4::splat(br[so + c]), F4::splat(if CONJ { -bi[so + c] } else { bi[so + c] }));
                a_r.fms(b_r, a_i.mul(b_i)).store_n(or_, po + c * m + r, k);
                a_r.fma(b_i, a_i.mul(b_r)).store_n(oi, po + c * m + r, k);
            }
        }
    }
}

/// M = rot ∘ Σ_k H_k·gp_k and, given `ga`, A = rot ∘ Σ_k H_k·ga_k over the pair arrays: four pairs a register, the
/// slots' sums in registers, one pass; given the earlier M, Ω₁ = M − M_prev in the same pass. The sums over the slots
/// with an entry on the walk (`walked`: gp's and ga's rows in their order, row j the slot walked[j]); every other
/// slot's rows are zero and add nothing.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[inline]
fn pma(npp: usize, walked: &[usize], hr: &[f64], hi: &[f64], gp: (&[f64], &[f64]), ga: Option<(&[f64], &[f64])>, rot: (&[f64], &[f64]), m_out: (&mut [f64], &mut [f64]), a_out: (&mut [f64], &mut [f64]), om: Option<((&[f64], &[f64]), (&mut [f64], &mut [f64]))>) {
    let none: (&[f64], &[f64]) = (&[], &[]);
    match (ga, om) {
        (Some(ga), Some((prev, om))) => pma_pass::<true, true>(npp, walked, hr, hi, gp, ga, rot, m_out, a_out, prev, om),
        (Some(ga), None) => pma_pass::<true, false>(npp, walked, hr, hi, gp, ga, rot, m_out, a_out, none, (&mut [], &mut [])),
        (None, Some((prev, om))) => pma_pass::<false, true>(npp, walked, hr, hi, gp, none, rot, m_out, a_out, prev, om),
        (None, None) => pma_pass::<false, false>(npp, walked, hr, hi, gp, none, rot, m_out, a_out, none, (&mut [], &mut [])),
    }
}

/// `pma`'s pass, with A (WITH_A) and Ω₁ (WITH_OM) or without.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[inline(always)]
fn pma_pass<const WITH_A: bool, const WITH_OM: bool>(npp: usize, walked: &[usize], hr: &[f64], hi: &[f64], gp: (&[f64], &[f64]), ga: (&[f64], &[f64]), rot: (&[f64], &[f64]), m_out: (&mut [f64], &mut [f64]), a_out: (&mut [f64], &mut [f64]), prev: (&[f64], &[f64]), om: (&mut [f64], &mut [f64])) {
    let kc = walked.len();
    let (gpr, gpi) = (&gp.0[..kc * npp], &gp.1[..kc * npp]);
    let (gar, gai) = if WITH_A { (&ga.0[..kc * npp], &ga.1[..kc * npp]) } else { ga };
    let (rr, ri) = (&rot.0[..npp], &rot.1[..npp]);
    let (mr, mi) = (&mut m_out.0[..npp], &mut m_out.1[..npp]);
    let (ar_, ai_) = if WITH_A { (&mut a_out.0[..npp], &mut a_out.1[..npp]) } else { a_out };
    let (p_r, p_i, o_r, o_i) = if WITH_OM { (&prev.0[..npp], &prev.1[..npp], &mut om.0[..npp], &mut om.1[..npp]) } else { (prev.0, prev.1, om.0, om.1) };
    for q in (0..npp).step_by(LANES) {
        let (mut pr, mut pi, mut qr, mut qi) = (F4::zero(), F4::zero(), F4::zero(), F4::zero());
        for (j, &k) in walked.iter().enumerate() {
            let (h_r, h_i) = (F4::splat(hr[k]), F4::splat(hi[k]));
            let o = j * npp + q;
            let (g_r, g_i) = (F4::load(gpr, o), F4::load(gpi, o));
            pr = h_r.fma(g_r, pr);
            pr = h_i.fnma(g_i, pr);
            pi = h_r.fma(g_i, pi);
            pi = h_i.fma(g_r, pi);
            if WITH_A {
                let (a_r, a_i) = (F4::load(gar, o), F4::load(gai, o));
                qr = h_r.fma(a_r, qr);
                qr = h_i.fnma(a_i, qr);
                qi = h_r.fma(a_i, qi);
                qi = h_i.fma(a_r, qi);
            }
        }
        let (u_r, u_i) = (F4::load(rr, q), F4::load(ri, q));
        let (m_r, m_i) = (pr.fms(u_r, pi.mul(u_i)), pr.fma(u_i, pi.mul(u_r)));
        m_r.store(mr, q);
        m_i.store(mi, q);
        if WITH_OM {
            m_r.sub(F4::load(p_r, q)).store(o_r, q);
            m_i.sub(F4::load(p_i, q)).store(o_i, q);
        }
        if WITH_A {
            qr.fms(u_r, qi.mul(u_i)).store(ar_, q);
            qr.fma(u_i, qi.mul(u_r)).store(ai_, q);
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

/// The occupied 3- and 5-state blocks, packed in one or two groups of four.
/// During a gap the intermediate vectors stay in this layout: a column
/// broadcasts its input directly from the preceding product. Columns and
/// multiply-adds follow bmv exactly. No inactive lane feeds a live row.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod short_gap {
    use super::{AdvScratch, F4, LANES, TAYLOR};

    #[derive(Clone, Copy)]
    struct V<const M: usize> {
        r: [F4; 2],
        i: [F4; 2],
    }

    impl<const M: usize> V<M> {
        const ROWS: usize = M.div_ceil(LANES);

        #[inline(always)]
        fn read(r: &[f64], i: &[f64]) -> Self {
            let mut y = Self { r: [F4::zero(); 2], i: [F4::zero(); 2] };
            for q in 0..Self::ROWS {
                let off = q * LANES;
                let n = (M - off).min(LANES);
                y.r[q] = F4::load_n(r, off, n);
                y.i[q] = F4::load_n(i, off, n);
            }
            y
        }

        #[inline(always)]
        fn write(self, r: &mut [f64], i: &mut [f64]) {
            for q in 0..Self::ROWS {
                let off = q * LANES;
                let n = (M - off).min(LANES);
                self.r[q].store_n(r, off, n);
                self.i[q].store_n(i, off, n);
            }
        }

        #[inline(always)]
        fn map(mut self, b: Self, op: impl Fn(F4, F4) -> F4) -> Self {
            for q in 0..Self::ROWS {
                self.r[q] = op(self.r[q], b.r[q]);
                self.i[q] = op(self.i[q], b.i[q]);
            }
            self
        }

        #[inline(always)]
        fn scale(self, f: f64) -> Self {
            self.map(self, |a, _| a.mul(F4::splat(f)))
        }

        #[inline(always)]
        fn product(self, m: (&[f64], &[f64])) -> Self {
            // The last vector load of the last column may read only padding.
            let len = M * M + Self::ROWS * LANES - M;
            let (r, i) = (&m.0[..len], &m.1[..len]);
            let mut z = Self { r: [F4::zero(); 2], i: [F4::zero(); 2] };
            for c in 0..M {
                let x = self.r[c / LANES].broadcast(c % LANES);
                let y = self.i[c / LANES].broadcast(c % LANES);
                for q in 0..Self::ROWS {
                    let off = c * M + q * LANES;
                    let a = F4::load(r, off);
                    let b = F4::load(i, off);
                    z.r[q] = b.fnma(y, a.fma(x, z.r[q]));
                    z.i[q] = b.fma(x, a.fma(y, z.i[q]));
                }
            }
            z
        }
    }

    /// A full gap with both Taylor and Magnus remainders booked. Keep
    /// scale and addition separate, just as in the generic path.
    pub(super) fn apply<const M: usize>(yr: &mut [f64], yi: &mut [f64], om: (&[f64], &[f64]), sign: f64,
            a: (&[f64], &[f64]), b: (&[f64], &[f64]), h: f64, sc: &mut AdvScratch) {
        let y = V::<M>::read(yr, yi);
        let ab = y.product(a).product(b);
        let ba = y.product(b).product(a);
        let w2 = ab.map(ba, F4::sub).scale(sign * h * h / 12.0);
        w2.write(&mut sc.w2r, &mut sc.w2i);
        let mut term = y;
        let mut sum = y;
        for order in 1..=TAYLOR {
            term = term.product(om).scale(sign / order as f64);
            sum = sum.map(term, F4::add);
        }
        sum.map(w2, F4::add).write(yr, yi);
        let tail = term.product(om).scale(sign / (TAYLOR + 1) as f64);
        let acc = V::<M>::read(&sc.acc_r, &sc.acc_i);
        acc.map(tail, F4::add).map(w2, F4::add).write(&mut sc.acc_r, &mut sc.acc_i);
    }
}

/// One gap from y: y ← (1 + sΩ + Ω²/2 + sΩ³/6)y [+ Ω₂y, Ω₂y = s·(h²/12)(A_b(A_a y) − A_a(A_b y)) from the start y],
/// s = `sign` (+1 forward, −1 backward). With `book`, the gap's rests by the two-layer estimate (`TAYLOR`) added with
/// their signs to the scratch's sum: the Magnus layer Ω₂y (the second term against the first) and the Taylor layer
/// sΩ⁴y/24 (the fourth term against the first three), one more block mat-vec.
#[allow(clippy::type_complexity)]
fn advance(l: &Lay, yr: &mut [f64], yi: &mut [f64], om: (&[f64], &[f64]), sign: f64, a2: Option<(&[f64], &[f64], &[f64], &[f64], f64)>, book: bool, sc: &mut AdvScratch) {
    let ns = l.ns;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    if l.nb == 1 && book {
        if let Some((ar, ai, br, bi, h)) = a2 {
            match ns {
                3 => return short_gap::apply::<3>(yr, yi, om, sign, (ar, ai), (br, bi), h, sc),
                5 => return short_gap::apply::<5>(yr, yi, om, sign, (ar, ai), (br, bi), h, sc),
                _ => {}
            }
        }
    }
    let (yr, yi) = (&mut yr[..ns], &mut yi[..ns]);
    if let Some((aar, aai, abr, abi, h)) = a2 {
        second_term(l, (aar, aai), (abr, abi), sign * h * h / 12.0, yr, yi, sc);
    }
    let AdvScratch { tr, ti, ur, ui, w2r, w2i, acc_r, acc_i, .. } = sc;
    let (tr, ti) = (&mut tr[..ns], &mut ti[..ns]);
    tr.copy_from_slice(yr);
    ti.copy_from_slice(yi);
    for order in 1..=TAYLOR {
        let f = sign / order as f64;
        bmv(l, om.0, om.1, tr, ti, ur, ui);
        for j in 0..ns {
            tr[j] = ur[j] * f;
            ti[j] = ui[j] * f;
            yr[j] += tr[j];
            yi[j] += ti[j];
        }
    }
    if a2.is_some() {
        for j in 0..ns {
            yr[j] += w2r[j];
            yi[j] += w2i[j];
        }
    }
    if book {
        let f = sign / (TAYLOR + 1) as f64;
        bmv(l, om.0, om.1, tr, ti, ur, ui);
        for j in 0..ns {
            acc_r[j] += ur[j] * f;
            acc_i[j] += ui[j] * f;
        }
        if a2.is_some() {
            for j in 0..ns {
                acc_r[j] += w2r[j];
                acc_i[j] += w2i[j];
            }
        }
    }
}

/// A gap's second Magnus term on y into the scratch's w2: w2 = f·(A_b(A_a y) − A_a(A_b y)), f = s·h²/12 (`advance`;
/// the dense output's booking of its partial gaps, `TAYLOR`).
fn second_term(l: &Lay, a: (&[f64], &[f64]), b: (&[f64], &[f64]), f: f64, yr: &[f64], yi: &[f64], sc: &mut AdvScratch) {
    let ns = l.ns;
    let AdvScratch { w2r, w2i, v1r, v1i, v2r, v2i, ur, ui, .. } = sc;
    // w2 = A_b(A_a y), v2 = A_a(A_b y), then w2 = f(w2 − v2): the two inner products side by side (A_b y in u, which
    // the Taylor terms after write before they read), then the two outer ones
    bmv2(l, a, (yr, yi), (v1r, v1i), b, (yr, yi), (ur, ui));
    bmv2(l, b, (v1r, v1i), (w2r, w2i), a, (ur, ui), (v2r, v2i));
    for j in 0..ns {
        w2r[j] = f * (w2r[j] - v2r[j]);
        w2i[j] = f * (w2i[j] - v2i[j]);
    }
}

/// The walk's rest at a node, in the state's own norm: a bound of 2‖V(E∘acc)‖/‖x‖ (E the node's phases in `wk`, acc
/// the rests summed from the walk's start, ‖x‖² = `nrm`) by the columns of V, ‖V u‖ ≤ Σ_j ‖v_j‖·|u_j| (`Lay::cn`:
/// one pass over the states, no product by V; at most √m_b of the norm itself in a block of m_b states); twice the
/// relative state error bounds the error of ρ̂ = x x†/‖x‖², the kick's and the law's form. The rests move from their
/// gap to the node with the walk, which in y is the identity to the walk's own first order (the interaction
/// picture's slow part). With `gap` the same bound of the latest gap's second Magnus term w2 instead (the partial
/// gaps, `TAYLOR`).
fn node_rest(l: &Lay, wk: &Work, nrm: f64, sc: &AdvScratch, gap: bool) -> f64 {
    let (acc_r, acc_i) = if gap { (&sc.w2r, &sc.w2i) } else { (&sc.acc_r, &sc.acc_i) };
    rest_bound(l, wk, acc_r, acc_i, nrm)
}

/// 2·Σ_j ‖v_j‖·|E_j|·|u_j| over ‖x‖ (`node_rest`).
fn rest_bound(l: &Lay, wk: &Work, ur: &[f64], ui: &[f64], nrm: f64) -> f64 {
    let d: f64 = (0..l.ns).map(|j| l.cn[j] * ((wk.er[j] * wk.er[j] + wk.ei[j] * wk.ei[j]) * (ur[j] * ur[j] + ui[j] * ui[j])).sqrt()).sum();
    2.0 * d / nrm.max(f64::MIN_POSITIVE).sqrt()
}

/// out = a − b over the pair arrays.
#[inline]
fn difference(a: &[f64], b: &[f64], out: &mut [f64]) {
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        *o = x - y;
    }
}

/// `node_rest` without and with `gap`.
fn node_rests(l: &Lay, wk: &Work, nrm: f64, sc: &AdvScratch) -> (f64, f64) {
    (rest_bound(l, wk, &sc.acc_r, &sc.acc_i, nrm), rest_bound(l, wk, &sc.w2r, &sc.w2i, nrm))
}

/// Node i's pair arrays in a pair store (2·npp a node, `LANES` places after the last): its real and imaginary parts,
/// each with the `LANES` places after it.
#[inline]
fn pairs_at(v: &[f64], i: usize, npp: usize) -> (&[f64], &[f64]) {
    let o = i * 2 * npp;
    (&v[o..o + npp + LANES], &v[o + npp..o + 2 * npp + LANES])
}

/// z = E∘y and x = V z from `wk`'s E and y into its z and x; ‖x‖².
#[inline]
fn state_at(l: &Lay, v_r: &[f64], v_i: &[f64], wk: &mut Work) -> f64 {
    let ns = l.ns;
    let (er, ei, yr, yi) = (&wk.er[..ns], &wk.ei[..ns], &wk.yr[..ns], &wk.yi[..ns]);
    let (zr, zi) = (&mut wk.zr[..ns], &mut wk.zi[..ns]);
    for j in 0..ns {
        zr[j] = er[j] * yr[j] - ei[j] * yi[j];
        zi[j] = er[j] * yi[j] + ei[j] * yr[j];
    }
    bmv(l, v_r, v_i, zr, zi, &mut wk.xr, &mut wk.xi);
    wk.xr[..ns].iter().zip(&wk.xi[..ns]).map(|(a, b)| a * a + b * b).sum()
}

/// E(s) = e^{−iλs} in the layout's order, its inverse, and H_k(s) = e^{−iν_k s}, into `wk`.
fn phases_at(l: &Lay, lam: &[C64], inp: &StepIn, s: f64, wk: &mut Work) {
    let ns = l.ns;
    for (j, &p) in l.perm.iter().enumerate() {
        (wk.pre[j], wk.pim[j]) = (lam[p].im * s, -lam[p].re * s);
    }
    for (k, g) in inp.gk.iter().enumerate() {
        (wk.pre[ns + k], wk.pim[ns + k]) = (0.0, -g.1 * s);
    }
    cexp_batch(&wk.pre, &wk.pim, &mut wk.ore, &mut wk.oim);
    wk.er[..ns].copy_from_slice(&wk.ore[..ns]);
    wk.ei[..ns].copy_from_slice(&wk.oim[..ns]);
    wk.hr.copy_from_slice(&wk.ore[ns..]);
    wk.hi.copy_from_slice(&wk.oim[ns..]);
    inverse(ns, wk);
}

/// E⁻¹ = Ē/|E|².
fn inverse(ns: usize, wk: &mut Work) {
    for j in 0..ns {
        let m2 = 1.0 / (wk.er[j] * wk.er[j] + wk.ei[j] * wk.ei[j]);
        wk.ir[j] = wk.er[j] * m2;
        wk.ii[j] = -wk.ei[j] * m2;
    }
}

/// The step's force scale: the largest entry of its kick's forms ∂_iG_k over the summed slots and the axes (1/µm per
/// µs). The kick's errors are booked in its unit times the piece's length -- the kernel's pairs off the nodes
/// (`Kernel::booked`, `Kernel::off_booked`) --, the unit the node's own x_T takes
/// (its gradients' bounds over the largest gradient, `13_node.md` §4): both go into the same deviation, so a kick error
/// of ε·force·length weighs what a node whose forms are off by ε of their largest entry for that length weighs. A
/// kick near zero (forces that cancel) changes nothing in it: the unit is the forms', not the kick's.
///
/// The largest |z|² is taken in `LANES` running maxima, not one: a single chain waits on every comparison in turn. A
/// maximum is the same value in any order, and NaN where any entry is NaN, as `larger` gives.
pub(crate) fn force_scale(grads: &[[&[C64]; 3]]) -> f64 {
    let mut top = [0.0f64; LANES];
    let mut flags = [0u64; LANES];
    for m in grads.iter().flat_map(|g| g.iter()) {
        let mut chunks = m.chunks_exact(LANES);
        for c in &mut chunks {
            for i in 0..LANES {
                let q = c[i].norm_sqr();
                flags[i] |= q.is_nan() as u64;
                top[i] = top[i].max(q);
            }
        }
        for (i,z) in chunks.remainder().iter().enumerate() {
            let q = z.norm_sqr();
            flags[i] |= q.is_nan() as u64;
            top[i] = top[i].max(q);
        }
    }
    if flags.into_iter().any(|f| f != 0) { f64::NAN } else { top.into_iter().fold(0.0, larger).sqrt() }
}

/// The smallest Legendre degree L with Σ_{l ≥ L}(2l + 1)|j_l(κ)| ≤ tol (`quadrature::tail`): how far e^{iκt} on
/// [−1, 1] reaches in Legendre degree at that accuracy. The bound falls with L past κ (its first term and its ratio
/// both do), so the first L within tol is found by doubling the step from κ − ½ and halving back: O(log) bounds
/// rather than one per degree (a fast turn needs ~κ^{1/3} degrees past κ).
pub(crate) fn tail_degree(kappa: f64, tol: f64) -> usize {
    let lo0 = (kappa - 0.5).ceil().max(0.0) as usize;
    if !(kappa > 0.0) || crate::quadrature::tail(kappa, lo0) <= tol {
        return lo0;
    }
    // tail(lo) > tol ≥ tail(hi)
    let (mut lo, mut step) = (lo0, 1usize);
    let mut hi = lo0 + step;
    while crate::quadrature::tail(kappa, hi) > tol {
        lo = hi;
        step *= 2;
        hi = lo0 + step;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if crate::quadrature::tail(kappa, mid) > tol {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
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

/// Σ_{l<m} w_i·((2l + 1)/2)·P_l(t_i)·c_l at every node t_i of a rule into `re`: the Lagrange basis of the m nodes
/// against the coefficients c_l, P_l(t_i) by the three-term recurrence degree by degree, all nodes side by side in two
/// rows -- m² multiply-adds and O(m) memory, no table of P_l(t_i).
fn lagrange_sums(t: &[f64], w: &[f64], cr: &[f64], rows: &mut Vec<f64>, re: &mut Vec<f64>) {
    let m = t.len();
    size(rows, 2 * m);
    re.clear();
    re.resize(m, 0.5 * cr[0]);
    let (p0, p1) = rows.split_at_mut(m);
    let p1 = &mut p1[..m];
    p0.fill(1.0);
    p1.copy_from_slice(t);
    if m > 1 {
        let f = 1.5 * cr[1];
        for (r, x) in re.iter_mut().zip(t.iter()) {
            *r += f * x;
        }
    }
    for l in 2..m {
        let (a, b, inv) = ((2 * l - 1) as f64, (l - 1) as f64, 1.0 / l as f64);
        let f = 0.5 * (2 * l + 1) as f64 * cr[l];
        for i in 0..m {
            let p2 = (a * t[i] * p1[i] - b * p0[i]) * inv;
            p0[i] = p1[i];
            p1[i] = p2;
            re[i] += f * p2;
        }
    }
    for i in 0..m {
        re[i] *= w[i];
    }
}

/// c_l = Σ_i w_i·((2l + 1)/2)·P_l(t_i)·f_i·g_i for l < m into row `fi` of `out` (m apiece), g row `fi` of `env`, for
/// every `fi` with `own[fi]`: the Legendre coefficients of the interpolant through f·g at the m nodes of the rule.
/// P_l(t_i) by the three-term recurrence over all nodes once (m² for all rows), then 2m² multiply-adds a row.
fn envelope_coefficients(t: &[f64], w: &[f64], f: &[f64], env: &[C64], own: &[bool], rows: &mut Vec<f64>, out: &mut Vec<C64>) {
    let m = t.len();
    out.clear();
    out.resize(own.len() * m, C64::ZERO);
    size(rows, 3 * m);
    let (p0, rest) = rows.split_at_mut(m);
    let (p1, r) = rest.split_at_mut(m);
    let r = &mut r[..m];
    for l in 0..m {
        match l {
            0 => p1.fill(1.0),
            1 => {
                p0.copy_from_slice(p1);
                p1.copy_from_slice(t);
            }
            _ => {
                let (a, b, inv) = ((2 * l - 1) as f64, (l - 1) as f64, 1.0 / l as f64);
                for i in 0..m {
                    let p2 = (a * t[i] * p1[i] - b * p0[i]) * inv;
                    p0[i] = p1[i];
                    p1[i] = p2;
                }
            }
        }
        let s = 0.5 * (2 * l + 1) as f64;
        for i in 0..m {
            r[i] = s * p1[i] * w[i] * f[i];
        }
        for (fi, _) in own.iter().enumerate().filter(|o| *o.1) {
            let g = &env[fi * m..(fi + 1) * m];
            let (mut re, mut im) = (0.0, 0.0);
            for (x, c) in r.iter().zip(g) {
                re += x * c.re;
                im += x * c.im;
            }
            out[fi * m + l] = C64::new(re, im);
        }
    }
}

/// P_l(c + h·x) for l < m in the Legendre basis of x into `a`, row l (its l + 1 coefficients) at l(l + 1)/2: the
/// three-term recurrence on coefficient vectors, y = c + h·x, x·P_k = ((k + 1)P_{k+1} + k·P_{k−1})/(2k + 1). A piece
/// [c − h, c + h] of [−1, 1] keeps |P_l(y)| ≤ 1, so the coefficients stay within 2j + 1. ~3m² multiply-adds, once per
/// piece for all its Filon pairs.
fn shifted_legendre(c: f64, h: f64, m: usize, a: &mut Vec<f64>) {
    let at = |l: usize| l * (l + 1) / 2;
    a.clear();
    a.resize(at(m), 0.0);
    if m == 0 {
        return;
    }
    a[0] = 1.0;
    if m == 1 {
        return;
    }
    a[1] = c;
    a[2] = h;
    for l in 1..m - 1 {
        let (p, q, r) = (at(l - 1), at(l), at(l + 1));
        let (f, g, d) = ((2 * l + 1) as f64, l as f64, 1.0 / (l + 1) as f64);
        let (lo, hi) = a.split_at_mut(r);
        let cur = |k: usize| if k <= l { lo[q + k] } else { 0.0 };
        for j in 0..=l + 1 {
            let xa = if j >= 1 { cur(j - 1) * j as f64 / (2 * j - 1) as f64 } else { 0.0 } + cur(j + 1) * (j + 1) as f64 / (2 * j + 3) as f64;
            let prev = if j < l { lo[p + j] } else { 0.0 };
            hi[j] = (f * (c * cur(j) + h * xa) - g * prev) * d;
        }
    }
}

/// j_0 … j_{m−1}(x), x > 0, into `out`: Miller's backward recurrence j_{n−1} = (2n + 1)/x·j_n − j_{n+1} from a degree
/// past which Σ(2n + 1)|j_n| is below 1e-20 (`tail_degree`), normalised by Σ(2n + 1)j_n² = 1 and signed by j_0 or j_1
/// (the larger). Neutral where n < x, decaying beyond: accurate to rounding for every x; O(max(m, x)). Where every
/// degree asked is below x − 1 (a fast turn on a short piece), the upward recurrence j_{n+1} = (2n + 1)/x·j_n − j_{n−1}
/// from j_0 = sin x/x, j_1 = sin x/x² − cos x/x instead: neutral in that range too, and O(m) rather than O(x).
pub(crate) fn spherical_bessel(x: f64, m: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(m, 0.0);
    if x > m as f64 + 1.0 {
        let (sn, cs) = x.sin_cos();
        if m > 0 {
            out[0] = sn / x;
        }
        if m > 1 {
            out[1] = sn / (x * x) - cs / x;
        }
        for n in 1..m.saturating_sub(1) {
            out[n + 1] = (2 * n + 1) as f64 / x * out[n] - out[n - 1];
        }
        return;
    }
    let top = m.max(tail_degree(x, 1e-20)) + 8;
    let (mut next, mut cur, mut sum) = (0.0f64, 1.0f64, 0.0f64);
    let mut f1 = 0.0;
    for n in (0..=top).rev() {
        sum += (2 * n + 1) as f64 * cur * cur;
        if n < m {
            out[n] = cur;
        }
        if n == 1 {
            f1 = cur;
        }
        if n == 0 {
            break;
        }
        let prev = (2 * n + 1) as f64 / x * cur - next;
        next = cur;
        cur = prev;
        if cur.abs() > 1e100 {
            let s = 1e-100;
            cur *= s;
            next *= s;
            f1 *= s;
            sum *= s * s;
            for o in out[n.min(m)..].iter_mut() {
                *o *= s;
            }
        }
    }
    let f0 = cur;
    let (j0, j1) = (x.sin() / x, x.sin() / (x * x) - x.cos() / x);
    let sign = if j0.abs() >= j1.abs() { j0 * f0 } else { j1 * f1 };
    let norm = sum.sqrt().recip().copysign(sign);
    for o in out.iter_mut() {
        *o *= norm;
    }
}

/// 2(i·sgn κ)^j·j_j(|κ|h) for j < m into `bc` (at κ = 0, 2δ_j0): ∫_{−1}^{1} P_j(x)e^{iκhx}dx, the moments of a piece
/// of half-width h in the piece's own Legendre basis (`spherical_bessel`, O(max(m, |κ|h))).
fn bessel_factors(kappa: f64, h: f64, m: usize, bes: &mut Vec<f64>, bc: &mut Vec<C64>) {
    let x = kappa.abs() * h;
    bc.clear();
    if x > 0.0 {
        spherical_bessel(x, m, bes);
        let s = kappa.signum();
        let mut ph = C64::real(2.0);
        for &b in bes.iter() {
            bc.push(ph.scale(b));
            ph = C64::new(-s * ph.im, s * ph.re);
        }
    } else {
        bc.resize(m, C64::ZERO);
        if m > 0 {
            bc[0] = C64::real(2.0);
        }
    }
}

/// q_l = ∫_{c−h}^{c+h} P_l(t)·e^{iκt} dt for l < m into `q`, exactly to rounding: t = c + h·x turns it into
/// h·e^{iκc}·Σ_j A_lj·∫_{−1}^{1} P_j(x)e^{iκhx}dx, A the piece's `shifted_legendre` and the integrals
/// `bessel_factors`. O(max(m, |κ|h)) for the Bessel values and m²/2 for the sums, whatever κ.
#[allow(clippy::too_many_arguments)]
fn filon_moments(kappa: f64, c: f64, h: f64, m: usize, a: &[f64], bes: &mut Vec<f64>, bc: &mut Vec<C64>, q: &mut Vec<C64>) {
    q.clear();
    q.resize(m, C64::ZERO);
    if h <= 0.0 {
        return;
    }
    bessel_factors(kappa, h, m, bes, bc);
    let unit = C64::cis(kappa * c).scale(h);
    for l in 0..m {
        let row = &a[l * (l + 1) / 2..l * (l + 1) / 2 + l + 1];
        let mut acc = C64::ZERO;
        for (r, b) in row.iter().zip(bc.iter()) {
            acc += b.scale(*r);
        }
        q[l] = unit * acc;
    }
}

/// d_j = Σ_{l≥j} A_lj·c_l for j < m into `d`: coefficients c in the step's Legendre basis taken to the piece's
/// (A the piece's `shifted_legendre`), m²/2 multiply-adds.
fn to_piece(a: &[f64], c: &[C64], d: &mut [C64]) {
    d.fill(C64::ZERO);
    for (l, cl) in c.iter().enumerate() {
        let row = &a[l * (l + 1) / 2..l * (l + 1) / 2 + l + 1];
        for (dj, r) in d.iter_mut().zip(row) {
            *dj += cl.scale(*r);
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

/// The bound of a rule of m points chosen for the Gauss turn `gauss` and the interpolation turns `interp` (zero where
/// none): per turn its Legendre tail (`quadrature::tail`) from the degree the m points reach -- the Gauss rule's
/// tail degree 2m − 4 (`gauss_for`: m = ⌊(L + 5)/2⌋), the interpolation's m − 2 (`interp_for`) --, the largest.
/// ≤ b wherever m came from the table at b (each turn's tail at its own degree is ≤ b, and the m taken is at least
/// each turn's); zero for a turn of zero (a constant is integrated exactly).
pub(crate) fn rule_bound(m: usize, gauss: f64, interp: &[f64]) -> f64 {
    let tail = |kappa: f64, degree: usize| if kappa > 0.0 { crate::quadrature::tail(kappa, degree) } else { 0.0 };
    interp.iter().map(|&k| tail(k, m.saturating_sub(2))).fold(tail(gauss, (2 * m).saturating_sub(4)), larger)
}

/// One entry of the term table (`Kernel::terms`): the walk's coupling entry (a, b, k), g = −i·P_k·Ĝ_k[a][b]
/// (Ĝ_k = W G_k V), its frequency ω = λ_a − λ_b − ν_k, its pair's number.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Term {
    pub e: usize,
    pub a: usize,
    pub b: usize,
    pub ki: usize,
    pub g: C64,
    /// |g|, once per term (the bounds read it on every pass)
    pub gabs: f64,
    pub omega: C64,
}

/// What the account reads of the state over a piece, per state in the model's order (`seen_node`): Z the largest
/// |z_b| over ‖x(s_from)‖; D the variation Σ|Δζ_b| of ζ_b = z_b·e^{i Re λ_b s} over ‖x(s_from)‖ from node to node;
/// ẑ the largest |z_b|/‖x‖; c the largest ‖(Σ_a ẑ_a·k_ai)_i‖ (`Kernel::colk`).
#[derive(Clone, Default)]
struct Seen {
    z: Vec<f64>,
    d: Vec<f64>,
    zh: Vec<f64>,
    c: f64,
}

impl Seen {
    fn reset(&mut self, n: usize) {
        for v in [&mut self.z, &mut self.d, &mut self.zh] {
            fit(v, n);
        }
        self.c = 0.0;
    }
}

/// The one bound (`Kernel::account`, module documentation step 4): over a span L from s_from, the change of z_a when
/// the entry (a, b, k) leaves the walk, over ‖x(s_from)‖. The entry adds to z_a(s) the integral
/// ∫₀ˢ e^{−iλ_a(s−t)}·g·e^{−iν_k t}·z_b(t) dt = e^{−i Re λ_a s}·g·∫₀ˢ e^{i Re ω t}·u(t) dt with
/// u(t) = e^{Im λ_a (s−t)}·ζ_b(t), |u| ≤ |ζ_b| = |z_b|; directly it is at most |g|·L·Z_b, and by parts at most
/// |g|·(|u(0)| + |u(s)| + ∫|u'|)/|Re ω| ≤ |g|·(2Z_b + D_b + L·|Im λ_a|·Z_b)/|Re ω|, D_b ≥ ∫|ζ_b'|. No a priori
/// norm: Z and D are the state's own, read on the walk (`seen_node`) or bounded before it (`Kernel::allocate`).
#[inline]
fn term_bound(g: f64, re_omega: f64, im_la: f64, zb: f64, db: f64, span: f64) -> f64 {
    g * (span * zb).min((2.0 * zb + db + span * im_la * zb) / re_omega)
}

/// Opposite rates identify candidates. Sharing requires exact conjugate
/// entries in all three gradients on every occupied block. Both signs of
/// complex zero are skipped by form_rank1's caller. No approximate test.
fn pair_gradients(inp: &StepIn, pairs: &[(usize, usize)], adjoint: &mut Vec<usize>) -> usize {
    let n = inp.n;
    let slots = inp.grads.len();
    adjoint.clear();
    adjoint.extend(0..slots);
    let mut shared = 0;
    for i in 1..slots {
        if adjoint[i] != i {
            continue;
        }
        let other = (i + 1..slots).find(|&j| {
            adjoint[j] == j && inp.gk[i - 1].1 == -inp.gk[j - 1].1 &&
                inp.grads[i].iter().zip(&inp.grads[j]).all(|(g, h)| {
                    pairs.iter().all(|&(p, q)| {
                        let (x, y) = (g[p * n + q], h[q * n + p]);
                        (x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == (-y.im).to_bits())
                            || (x == C64::ZERO && y == C64::ZERO)
                    })
                })
        });
        if let Some(j) = other {
            adjoint[i] = j;
            adjoint[j] = i;
            shared += 1;
        }
    }
    shared
}

/// The term table's forms (`Kernel::terms`), one entry x = ∂G_pq of a block of size mb: row p of T = ∂G·V takes
/// x·(row q of V) and row q of T_d = ∂G†·V takes x̄·(row p of V), each element `t.mul_add(x, v)` -- with AVX two
/// complex numbers a register, the product's four multiplies, its subtraction and addition (`addsub`) and the sum in
/// `C64`'s own order (no fused operation): the same numbers.
#[inline]
fn form_rank1(t: &mut [C64], td: &mut [C64], v: &[C64], mb: usize, pi: usize, qi: usize, x: C64) {
    let (tp, tq) = (&mut t[pi * mb..(pi + 1) * mb], &mut td[qi * mb..(qi + 1) * mb]);
    let (vq, vp) = (&v[qi * mb..(qi + 1) * mb], &v[pi * mb..(pi + 1) * mb]);
    row_axpy(tp, vq, x);
    row_axpy(tq, vp, x.conj());
}

/// One row update used by both the gradient forms and W·G_k·V.
#[inline(always)]
fn row_axpy(y: &mut [C64], v: &[C64], x: C64) {
    assert_eq!(y.len(), v.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    // SAFETY: equal lengths above, C64 is two f64, re first; AVX in the build.
    unsafe { form_axpy(y.as_mut_ptr(), v.as_ptr(), y.len(), x) };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    for (a, &c) in y.iter_mut().zip(v) {
        *a = a.mul_add(x, c);
    }
}


/// y_i += x·v_i, i < n, as `C64::mul_add`: two complex numbers a register (`form_rank1`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn form_axpy(y: *mut C64, v: *const C64, n: usize, x: C64) {
    use core::arch::x86_64::*;
    let (y, v) = (y as *mut f64, v as *const f64);
    let (xr, xi) = (_mm256_set1_pd(x.re), _mm256_set1_pd(x.im));
    let mut i = 0;
    while i + 2 <= n {
        let a = _mm256_loadu_pd(v.add(2 * i));
        // [x.re·v.re, x.re·v.im] ∓ [x.im·v.im, x.im·v.re]
        let p = _mm256_addsub_pd(_mm256_mul_pd(xr, a), _mm256_mul_pd(xi, _mm256_permute_pd(a, 0b0101)));
        _mm256_storeu_pd(y.add(2 * i), _mm256_add_pd(_mm256_loadu_pd(y.add(2 * i)), p));
        i += 2;
    }
    if i < n {
        let a = _mm_loadu_pd(v.add(2 * i));
        let p = _mm_addsub_pd(_mm_mul_pd(_mm256_castpd256_pd128(xr), a), _mm_mul_pd(_mm256_castpd256_pd128(xi), _mm_shuffle_pd(a, a, 0b01)));
        _mm_storeu_pd(y.add(2 * i), _mm_add_pd(_mm_loadu_pd(y.add(2 * i)), p));
    }
}

/// The term table's forms: (V†T)_ba for every b of column a of T into `out` (mb numbers), each the sum over p from
/// zero of conj(V_pb)·T_pa in p's order, as `C64::mul_add` (with AVX two b a register, `form_rank1`'s products).
#[inline]
fn form_column(v: &[C64], t: &[C64], mb: usize, ai: usize, out: &mut [C64]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    // SAFETY: v and t hold mb·mb numbers, out mb (asserted); C64 is two f64, re first; AVX in the build.
    unsafe {
        use core::arch::x86_64::*;
        assert!(v.len() >= mb * mb && t.len() >= mb * mb && out.len() >= mb);
        let (vp, tp, op) = (v.as_ptr() as *const f64, t.as_ptr() as *const f64, out.as_mut_ptr() as *mut f64);
        let flip = _mm256_setr_pd(1.0, -1.0, 1.0, -1.0);
        let mut b0 = 0;
        while b0 + 2 <= mb {
            let mut s = _mm256_setzero_pd();
            for pi in 0..mb {
                // conj of V_pb, V_p(b+1); T_pa twice
                let c = _mm256_mul_pd(_mm256_loadu_pd(vp.add(2 * (pi * mb + b0))), flip);
                let t1 = _mm_loadu_pd(tp.add(2 * (pi * mb + ai)));
                let tt = _mm256_set_m128d(t1, t1);
                let p = _mm256_addsub_pd(_mm256_mul_pd(_mm256_movedup_pd(c), tt), _mm256_mul_pd(_mm256_permute_pd(c, 0b1111), _mm256_permute_pd(tt, 0b0101)));
                s = _mm256_add_pd(s, p);
            }
            _mm256_storeu_pd(op.add(2 * b0), s);
            b0 += 2;
        }
        if b0 < mb {
            let mut s = _mm_setzero_pd();
            let flip1 = _mm256_castpd256_pd128(flip);
            for pi in 0..mb {
                let c = _mm_mul_pd(_mm_loadu_pd(vp.add(2 * (pi * mb + b0))), flip1);
                let tt = _mm_loadu_pd(tp.add(2 * (pi * mb + ai)));
                let p = _mm_addsub_pd(_mm_mul_pd(_mm_movedup_pd(c), tt), _mm_mul_pd(_mm_shuffle_pd(c, c, 0b11), _mm_shuffle_pd(tt, tt, 0b01)));
                s = _mm_add_pd(s, p);
            }
            _mm_storeu_pd(op.add(2 * b0), s);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    for (bi, o) in out[..mb].iter_mut().enumerate() {
        *o = (0..mb).fold(C64::ZERO, |s, pi| s.mul_add(v[pi * mb + bi].conj(), t[pi * mb + ai]));
    }
}

/// A sort's count on k entries: k·⌈log₂ k⌉.
fn sorted(k: usize) -> f64 {
    k as f64 * (k.max(1) as f64).log2().ceil()
}

/// Order a table by the exact key and then the entry index. Put the
/// leading key bits and the index together in one machine word. Only
/// equal prefixes can need a full comparison. Equal full keys already
/// have their original order from the low bits of the word.
fn ordered(n: usize, key: impl Fn(usize) -> u64, order: &mut Vec<usize>) {
    let mask = n.next_power_of_two() - 1;
    order.clear();
    order.extend((0..n).map(|i| ((key(i) >> (64 - usize::BITS)) as usize & !mask) | i));
    order.sort_unstable();
    for group in order.chunk_by_mut(|a, b| (a ^ b) & !mask == 0) {
        for i in &mut *group {
            *i &= mask;
        }
        if group.len() > 1 && !group.is_sorted_by_key(|&i| key(i)) {
            group.sort_unstable_by_key(|&i| (key(i), i));
        }
    }
}

/// The key of f64 as an unsigned integer in `f64::total_cmp`'s order: negatives (sign set) inverted whole, the rest
/// with the sign bit set.
#[inline]
fn total_key(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 {
        !b
    } else {
        b | (1 << 63)
    }
}

/// One-based rank in the stable ordering of kick bounds. Earlier equal
/// entries count, later equal entries do not. Preserve total_cmp even at
/// signed zero. The Fenwick sums then have exactly the same addition order.
#[inline]
fn kick_rank(values: &[f64], i: usize) -> usize {
    let x = total_key(values[i]);
    let before = values[..i].iter().map(|&v| (total_key(v) <= x) as usize).sum::<usize>();
    let after = values[i + 1..].iter().map(|&v| (total_key(v) < x) as usize).sum::<usize>();
    1 + before + after
}

/// The most entries of `order`, smallest `sig` first, whose sum fits `left`: moved to the front of `order`, their
/// count and sum returned. The greedy smallest-first prefix, found by selection on halves (expected linear) rather
/// than a sort.
fn smallest_within(order: &mut [usize], sig: &[f64], mut left: f64) -> (usize, f64) {
    let (mut lo, mut hi, mut sum) = (0usize, order.len(), 0.0f64);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        order[lo..hi].select_nth_unstable_by(mid - lo, |&i, &j| sig[i].total_cmp(&sig[j]));
        let s: f64 = order[lo..=mid].iter().map(|&i| sig[i]).sum();
        if s <= left {
            left -= s;
            sum += s;
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    (lo, sum)
}

/// Per pair (a, b), a ≠ b, the bound its norm entry leaves when carried to first order (`Kernel::account`, LIMIT_F
/// §52.1.3), over the force scale per unit time: 1/N = 1/N_s − N_f/N_s² + N_f²/(N_s²N), N_f the carried entries
/// Σ (z̄_a M_ab z_b), each at most ε = Σ |M_ab|·ẑ_aẑ_b of N. Its resonant term with its own pair (the frequencies
/// cancel) is carried on the nodes (`sums_on`); left are its cross terms with every kick entry (p, k), each turning at
/// ϖ_pk − Re(λ_a − λ_b) and so taken over the span L at most min(1, 2/(|ϖ'|·L)) of its size `sig`·|M_ab|ẑ_aẑ_b, and
/// its share of the second order, 2c·|M_ab|ẑ_aẑ_b·ε (the ring's own reading c); both over (1 − ε)². Infinite where ε ≥
/// 1/2 (no expansion), on the diagonal and on the pairs not `off` the nodes (not computed).
#[allow(clippy::too_many_arguments)]
fn carried_residuals(out: &mut Vec<f64>, pairs: &[(usize, usize)], off: impl Fn(usize) -> bool, lam: &[C64], metric: &[f64], kfreq: &[f64], sig: &[f64], zh: &[f64], ringc: f64, eps: f64, span: f64) {
    out.clear();
    let slots = kfreq.len() / pairs.len().max(1);
    let open = eps < 0.5;
    let g = 1.0 / ((1.0 - eps) * (1.0 - eps));
    for (e, &(a, b)) in pairs.iter().enumerate() {
        if a == b || !open || !off(e) {
            out.push(f64::INFINITY);
            continue;
        }
        let d = (lam[a] - lam[b]).re;
        // min(1, 2/x) = 2/max(x, 2), four lanes apart; the pair's own entry (e, 0) out after
        let share = |w: f64, sg: f64| sg * 2.0 / ((w - d).abs() * span).max(2.0);
        let mut acc = [0.0f64; 4];
        let (wc, sc) = (kfreq.chunks_exact(4), sig.chunks_exact(4));
        let (wr, sr) = (wc.remainder(), sc.remainder());
        for (w4, s4) in wc.zip(sc) {
            for j in 0..4 {
                acc[j] += share(w4[j], s4[j]);
            }
        }
        let rest: f64 = wr.iter().zip(sr).map(|(&w, &sg)| share(w, sg)).sum();
        let cross = (acc[0] + acc[1] + acc[2] + acc[3] + rest - share(kfreq[e * slots], sig[e * slots])).max(0.0);
        out.push(metric[e] * zh[a] * zh[b] * (cross + ringc * eps) * g);
    }
}

/// One node's reading for the account into `seen`: ζ = y·|E| over ‖x(s_from)‖ (`inv0` = 1/‖x(s_from)‖), its modulus
/// and its change from the previous node (none at the piece's first, `first`), |z|/‖x‖ and c.
#[allow(clippy::too_many_arguments)]
fn seen_node(seen: &mut Seen, prev: &mut [C64], l: &Lay, y: (&[f64], &[f64]), e: (&[f64], &[f64]), nrm: f64, inv0: f64, colsum: &[f64], first: bool) {
    let to_hat = 1.0 / (inv0 * nrm.sqrt());
    let mut c = [0.0f64; 3];
    for (j, &p) in l.perm.iter().enumerate() {
        let m = (e.0[j] * e.0[j] + e.1[j] * e.1[j]).sqrt() * inv0;
        let zeta = C64::new(y.0[j] * m, y.1[j] * m);
        // magnitudes of order one over ‖x(s_from)‖: the plain square roots, no hypot
        let a = zeta.norm_sqr().sqrt();
        if !first {
            seen.d[p] += (zeta - prev[j]).norm_sqr().sqrt();
        }
        prev[j] = zeta;
        seen.z[p] = seen.z[p].max(a);
        let h = a * to_hat;
        seen.zh[p] = seen.zh[p].max(h);
        for (i, ci) in c.iter_mut().enumerate() {
            *ci += h * colsum[j * 3 + i];
        }
    }
    seen.c = seen.c.max((c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt());
}

#[derive(Default, Clone)]
pub(crate) struct Kernel {
    /// The walk's own error on ρ̂, the largest over its nodes of 2‖δx‖/‖x‖, δx the gaps' rests summed from the start
    /// (`TAYLOR`, `node_rest`).
    pub walk_err: f64,
    /// The walk after the latest jump's own, the same way from s_a forward and back.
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
    /// Ĝ_k ⊘ iω (the regular entries) and Ĝ_k (for A), [slot][pair place], real and imaginary parts apart.
    gp_re: Vec<f64>,
    gp_im: Vec<f64>,
    ga_re: Vec<f64>,
    ga_im: Vec<f64>,
    /// The entries with |ω|τ < 0.05.
    pub small: Vec<Small>,
    pub has_coupling: bool,
    pub kept: Vec<(usize, usize)>,
    pub filon: Vec<(usize, usize)>,
    /// The account of the piece the store holds (`account`), the part read in ‖x‖ at each time: the pairs off the
    /// kick and the norm's turns off the nodes, a rate in the kick's unit (`force_scale`); the step books
    /// (booked + off_booked·e^{−ln N/2} + rule) times a piece's length.
    pub booked: f64,
    /// The step's force scale (`force_scale`), the kick's unit per unit time.
    pub force: f64,
    /// The account's part read in ‖x(s_from)‖: the entries off the walk, a rate like `booked` (the step books it
    /// times e^{−ln N/2} at the piece's end).
    pub off_booked: f64,
    /// The term table (`terms`): every coupling entry of the walk, and per entry whether it is off the nodes.
    pub terms: Vec<Term>,
    off: Vec<bool>,
    /// The cap: entries and pairs turning faster than it are off the nodes (`allocate`); at it the fastest kick entry
    /// on the nodes and the decay spread (a piece's own rule, `piece_points`).
    pub cap: f64,
    ck: f64,
    decay: f64,
    /// The turns the allocation chose its points for over τ (`allocate`): the Gauss rule's, the kick entries'
    /// interpolation, the Filon envelopes' (zero where not asked); a piece's rule takes them times its length over τ
    /// (`piece_rule`).
    turns: [f64; 3],
    /// The new state's y at s_a, while the walk is laid on [s_a, τ] (`relay`).
    y_at: Vec<C64>,
    /// What the last `restart` chose its way by, in passes over the blocks' pairs: the carry's 9 per stored node (the
    /// rule's points, the middle and the end), or the walk laid again on [s_a, τ], k + 4 per point of its rule, k
    /// every slot (the walk itself goes over the slots with an entry on it alone, `walked`, and is counted so in
    /// `spent`: the choice is the kernel's own, and changing it changes every trajectory's rounding); with y constant
    /// (`restart_constant`) the two block mat-vecs of the new state. Every restart sets it: the kernel is the
    /// thread's, and what it restarted last is no part of a step.
    pub restart_units: usize,
    /// The counted work (`motion_core::Work`'s units) of what the kernel did since it was last taken (`take_spent`),
    /// each part where it is done, on the sizes it is done on: the decomposition and the term table's products on the
    /// blocks given (8 + 2 per slot + 9 per gradient slot, times Σ m_b³); the table's lists and their sorts (`terms`);
    /// the allocation's bounds, its ranking and its caps (`allocate`), every time it is made; the walk's nodes, each
    /// the slots on the walk + 2 passes over the blocks' pairs and one over the states (`walk_nodes`), every time it is laid; a carry's 9
    /// passes per stored node. Reader: `step.rs`, into the step's work.
    spent: f64,
    /// The rule's own bound at the points it took (`rule_bound`): the largest Legendre tail of the turns the points
    /// were chosen for, at the degree those points reach -- what the floor b stood for, read at its value.
    pub rule: f64,
    /// No term in the table: each piece's nodes laid on the piece (`walk`).
    on_piece: bool,
    /// The span [s0, s1] the store's rule is laid on (`walk_nodes`).
    span: (f64, f64),
    /// What the account reads of the walk (`seen_node`), and what the allocation assumes (`predict`).
    seen: Seen,
    seen_a: Seen,
    prev: Vec<C64>,
    /// Per state a, slot k and axis i: (‖∂_iG_k v_a‖ + ‖∂_iG_k† v_a‖)/2; in the layout's order summed over the slots.
    colk: Vec<f64>,
    colsum: Vec<f64>,
    /// Per pair (V†V)_ab and its size, its ring in ‖x‖².
    mab: Vec<C64>,
    metric: Vec<f64>,
    /// The norm entries off the nodes carried to first order (`account`): their pairs, and per pair the residual's
    /// bound where carried (`allocate`, `account`).
    pub(crate) carried: Vec<usize>,
    rw2: Vec<f64>,
    fac: Vec<f64>,
    /// Per slot: an entry on the nodes (its node sums made), an entry in the kick at all (`sums_on`).
    slot_on: Vec<bool>,
    slot_live: Vec<bool>,
    /// Per slot k, axis i and pair (a, b): (V†∂_iG_kV)_ba (`terms`), the kick's forms.
    fk: Vec<C64>,
    dvar: Vec<f64>,
    tw: Vec<f64>,
    rw: Vec<f64>,
    /// The terms by |Re ω| and the pairs by their rate, fastest first.
    tord: Vec<usize>,
    pord: Vec<usize>,
    pub points: usize,
    pub kick: [f64; 3],
    /// ln N(τ)/N(s_from) of the node store as it stands.
    pub law: f64,
    /// The node times after s = 0, in order, and their kinds: a Gauss node's weight (> 0), −1 the middle, −2 the end.
    times: Vec<f64>,
    weights: Vec<f64>,
    /// Per stored node (0 the start) its Gauss node's number, `usize::MAX` for the others.
    gauss_of: Vec<usize>,
    /// The rule's nodes and weights on [−1, 1].
    g_t: Vec<f64>,
    g_w: Vec<f64>,
    /// The rows of P_l(t_i) (`lagrange_sums`, `envelope_coefficients`).
    lrow: Vec<f64>,
    ph_re: Vec<f64>,
    ph_im: Vec<f64>,
    out_re: Vec<f64>,
    out_im: Vec<f64>,
    /// The pairs on the nodes (1) or not (0), per pair place: the kept ones, the same after a jump (`restart`).
    keep: Vec<f64>,
    /// The piece the node store's states belong to: its start, ‖x(s_from)‖².
    s_from: f64,
    norm0: f64,
    // The node store (module documentation): per node its time, ln N/N(s_from), y (real then imaginary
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
    /// ‖x‖² on the Gauss nodes and each Gauss node's place among the nodes.
    g_nrm: Vec<f64>,
    gnode: Vec<usize>,
    /// The Filon pairs' envelopes on the Gauss nodes, made where a pair is in the kick (`sums_on`).
    env: Vec<C64>,
    /// Per Filon pair its row's and column's places.
    filon_loc: Vec<(usize, usize)>,
    small_prev: Vec<C64>,
    sums: Vec<C64>,
    sp_r: Vec<f64>,
    sp_i: Vec<f64>,
    /// A slot's factors at the Gauss nodes, w_i·1/N_s·H_k P_k (`node_sums`).
    cw_r: Vec<f64>,
    cw_i: Vec<f64>,
    y: Vec<C64>,
    /// Per pair its bound off the kick per unit time over the force scale (`allocate`), and the pairs' order, smallest
    /// first.
    sig: Vec<f64>,
    order: Vec<usize>,
    /// Per pair its rate |Re(λ_a − λ_b)|. Per kick entry (pair e, slot k) -- the kick's terms of the table, at
    /// e·slots + k --: its form |(V†∂G_kV)_ba| (over the axes), its frequency Re(λ_a − λ_b) + ν_k (ν_0 = 0), and the
    /// entries by |frequency|, fastest first. The kick entries off the nodes (`koff`: Filon pair, slot, entry) and
    /// whether each left the kick (`kdrop`, `account`).
    rate: Vec<f64>,
    kf: Vec<f64>,
    kfreq: Vec<f64>,
    kord: Vec<usize>,
    /// Per pair its fastest kick entry |ϖ|, and the pairs by it, fastest first (the Filon pairs' price).
    pkey: Vec<f64>,
    pkord: Vec<usize>,
    koff: Vec<(usize, usize, usize)>,
    kdrop: Vec<bool>,
    /// The allocation's Fenwick sums over the kick entries ranked by their bound (`allocate`).
    krank: Vec<usize>,
    fen_n: Vec<f64>,
    fen_s: Vec<f64>,
    /// The slots with an entry on the walk, ascending: gp's and ga's rows (`allocate`, `pma`).
    walked: Vec<usize>,
    /// The rows a slot's G_k·V reaches (`terms`).
    reached: Vec<bool>,
    /// ‖v_a‖, column a of V in its block (`decompose`).
    colnorm: Vec<f64>,
    /// ‖w_a‖, row a of W = V⁻¹ in its block: |z_a| = |(W x)_a| ≤ ‖w_a‖·‖x‖ at every s.
    wnorm: Vec<f64>,
    /// A block's ∂G·V and ∂G†·V, and V in the block (`terms`).
    form_t: Vec<C64>,
    /// Matching adjoint gradients among the occupied blocks, self otherwise.
    adjoint: Vec<usize>,
    form_v: Vec<C64>,
    cands: Vec<f64>,
    keyed: Vec<usize>,
    /// Per Filon pair the earlier pair turning the other way (its envelope the conjugate), else usize::MAX; `fpos` a
    /// pair place's Filon pair while it is made (`allocate`).
    filon_opp: Vec<usize>,
    fpos: Vec<usize>,
    /// Per Filon pair: in the kick on this piece, and its envelope's coefficients made here rather than conjugated.
    fneed: Vec<bool>,
    fown: Vec<bool>,
    /// The Filon pairs' envelope coefficients on the step (`envelope_coefficients`), then on the piece (`fd`).
    fc: Vec<C64>,
    fd: Vec<C64>,
    /// Per frequency of the piece (`fcache`: frequency, place) its Bessel factors or its moments.
    pw: Vec<C64>,
    fcache: Vec<(f64, usize)>,
    q: Vec<C64>,
    /// The Filon pieces' `shifted_legendre` table, Bessel values and the moments' factors.
    shift: Vec<f64>,
    bes: Vec<f64>,
    bc: Vec<C64>,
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
    /// The blocks' eigen-decomposition (centres out) and the pairs. A failed block is recorded (`kernel_failed`) and the identity stands in its place.
    pub fn decompose(&mut self, inp: &StepIn) {
        self.spent += 8.0 * COMPLEX * inp.blocks.iter().map(|b| b.len().pow(3)).sum::<usize>() as f64;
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
        self.off_booked = 0.0;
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
        // ‖v_a‖ (column a of V) and ‖w_a‖ (row a of W = V⁻¹) in their block
        self.colnorm.clear();
        self.wnorm.clear();
        for a in 0..n {
            let b = &inp.blocks[self.block_of[a]];
            self.colnorm.push(b.iter().map(|&r| self.v[r * n + a].norm_sqr()).sum::<f64>().sqrt());
            self.wnorm.push(b.iter().map(|&p| self.w[a * n + p].norm_sqr()).sum::<f64>().sqrt());
        }
    }

    /// The walk's layout of the decomposed blocks (`Lay`): the pairs' places, V in it.
    fn layout(&mut self, inp: &StepIn) {
        let n = inp.n;
        self.lay.set(inp.blocks, n);
        self.lay.cn.clear();
        self.lay.cn.extend(self.lay.perm.iter().map(|&p| self.colnorm[p]));
        for &(a, b) in &self.pairs {
            let p = self.lay.pair(self.block_of[a], a, b);
            self.lay.pidx.push(p);
        }
        fit(&mut self.v_r, self.lay.npp + LANES);
        fit(&mut self.v_i, self.lay.npp + LANES);
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            let q = self.lay.pidx[e];
            (self.v_r[q], self.v_i[q]) = (self.v[a * n + b].re, self.v[a * n + b].im);
        }
    }

    /// All kick frequencies in one sorted table. Its zero slot yields the
    /// pair rates. The first entry of each pair yields the fastest slot,
    /// ordered by pair index on ties. For a full set of couplings, reversing
    /// a pair gives |Re(λ_b − λ_a) + ν_k| = |Re(λ_a − λ_b) − ν_k|.
    /// Subtraction under a common sign change is exact in round-to-nearest
    /// up to the sign of zero, removed by abs. Preserve the old tord tie
    /// order too, since its weighted prefix sums determine the budget.
    /// Return the work of ranking the entries, including the tie runs.
    fn frequency_orders(&mut self, slots: usize, couplings: usize) -> f64 {
        ordered(self.kfreq.len(), |i| !total_key(self.kfreq[i].abs()), &mut self.kord);
        let np = self.pairs.len();
        self.pkey.clear();
        if couplings + 1 != slots || self.terms.len() != np * couplings || !self.kfreq.iter().all(|f| f.is_finite()) {
            ordered(self.terms.len(), |i| !total_key(self.terms[i].omega.re.abs()), &mut self.tord);
            ordered(self.rate.len(), |i| !total_key(self.rate[i]), &mut self.pord);
            self.pkey.extend(self.kfreq.chunks_exact(slots).map(|fr| fr.iter().fold(0.0f64, |a, f| a.max(f.abs()))));
            ordered(self.pkey.len(), |i| !total_key(self.pkey[i]), &mut self.pkord);
            return 2.0 * (sorted(self.terms.len()) + 2.0 * sorted(np) + sorted(self.kfreq.len()));
        }
        let mut work = 2.0 * sorted(self.kfreq.len()) + 3.0 * self.kfreq.len() as f64;
        self.tord.clear();
        self.pord.clear();
        self.pkord.clear();
        self.pkey.resize(np, -1.0);
        let (mut first, mut previous) = (0, -1.0);
        for &index in &self.kord {
            let (e, k) = (index / slots, index % slots);
            let key = self.kfreq[index].abs();
            if self.pkey[e] < 0.0 {
                self.pkey[e] = key;
                self.pkord.push(e);
            }
            if k == 0 {
                self.pord.push(e);
            } else {
                if key != previous {
                    if self.tord.len() - first > 1 {
                        work += 2.0 * sorted(self.tord.len() - first);
                        self.tord[first..].sort_unstable();
                    }
                    first = self.tord.len();
                    previous = key;
                }
                // pidx is column-major in each block. In the row-major
                // pair list this is exactly the index of (b, a).
                self.tord.push((k - 1) * np + self.lay.pidx[e]);
            }
        }
        self.tord[first..].sort_unstable();
        work + 2.0 * sorted(self.tord.len() - first)
    }

    /// W·(G_k·V) within a block. Each row update handles all columns b
    /// together. The order of q in G_k·V, of p in the return, and of the
    /// emitted (slot, a, b) terms stays the scalar order. M=0 takes any size.
    fn coupling_block<const M: usize>(&mut self, inp: &StepIn, block: &[usize], at: usize, ki: usize) {
        let (gk, nu, ph) = inp.gk[ki];
        let n = inp.n;
        let m = if M == 0 { block.len() } else { M };
        assert_eq!(m, block.len());
        let nn = m * m;
        let v = &self.form_v[at..at + nn];
        self.form_t.resize(nn + m, C64::ZERO);
        let (t, sums) = self.form_t.split_at_mut(nn);
        let reached = &mut self.reached[..m];
        for (pi, &p) in block.iter().enumerate() {
            let row = &mut t[pi * m..(pi + 1) * m];
            let mut any = false;
            for (qi, &q) in block.iter().enumerate() {
                let g = gk[p * n + q];
                if g != C64::ZERO {
                    if !any {
                        row.fill(C64::ZERO);
                        any = true;
                    }
                    row_axpy(row, &v[qi * m..(qi + 1) * m], g);
                }
            }
            reached[pi] = any;
        }
        for (ai, &a) in block.iter().enumerate() {
            sums.fill(C64::ZERO);
            for (pi, &p) in block.iter().enumerate() {
                if reached[pi] {
                    row_axpy(sums, &t[pi * m..(pi + 1) * m], self.w[a * n + p]);
                }
            }
            for (bi, &b) in block.iter().enumerate() {
                let s = sums[bi];
                if s == C64::ZERO {
                    continue;
                }
                let e = at + ai * m + bi;
                let omega = self.lam[a] - self.lam[b] - C64::real(nu);
                let g = C64::new(0.0, -1.0) * s * ph;
                self.terms.push(Term { e, a, b, ki, g, gabs: g.abs(), omega });
            }
        }
    }

    /// The term table of a decomposed step (`decompose`; module documentation step 4): the walk's layout; every
    /// coupling entry (a, b, k) with its g and ω (`Term`), the terms by |Re ω| and the pairs by their rate, fastest
    /// first; per pair its form F_ab = max_i Σ_k |(V†∂_iG_kV)_ba| (off the kick) and its ring |(V†V)_ab| (in ‖x‖²);
    /// per state and slot the columns (‖∂_iG_k v_a‖ + ‖∂_iG_k† v_a‖)/2 (the kick's reading of a state's error,
    /// `account`); the force scale. What depends on the step's generator alone: the walk reads it, before and after
    /// any jump.
    pub fn terms(&mut self, inp: &StepIn) {
        self.layout(inp);
        let n = inp.n;
        let blocks = inp.blocks;
        let slots = inp.grads.len();
        self.form_v.clear();
        self.form_v.extend(self.pairs.iter().map(|&(q, a)| self.v[q * n + a]));
        self.reached.resize(n, false);
        self.terms.clear();
        for ki in 0..inp.gk.len() {
            let mut at = 0;
            for block in blocks {
                match block.len() {
                    3 => self.coupling_block::<3>(inp, block, at, ki),
                    5 => self.coupling_block::<5>(inp, block, at, ki),
                    _ => self.coupling_block::<0>(inp, block, at, ki),
                }
                at += block.len() * block.len();
            }
        }

        self.rate.clear();
        self.mab.clear();
        self.metric.clear();
        let block_of = &self.block_of;
        for &(a, b) in &self.pairs {
            self.rate.push((self.lam[a] - self.lam[b]).re.abs());
            let m = if a == b { C64::ZERO } else { blocks[block_of[a]].iter().fold(C64::ZERO, |s, &r| s.mul_add(self.v[r * n + a].conj(), self.v[r * n + b])) };
            self.mab.push(m);
            self.metric.push(m.abs());
        }
        // the kick entries' forms block by block (the pairs: per block, a then b over the block), T = ∂G·V then V†T,
        // and the columns ‖∂G v_a‖ (T's) and ‖∂G† v_a‖: 3·m_b³ per slot and axis
        let np = self.pairs.len();
        fit(&mut self.kf, np * slots);
        fit(&mut self.colk, slots * n * 3);
        self.fk.clear();
        self.fk.resize(slots * 3 * np, C64::ZERO);
        let shared = pair_gradients(inp, &self.pairs, &mut self.adjoint);
        // over ∂G's nonzero entries only (a block, slot or axis without one adds nothing)
        let mut at = 0;
        for block in blocks {
            let mb = block.len();
            let v = &self.form_v[at..at + mb * mb];
            for ax in 0..3 {
                for (si, gr) in inp.grads.iter().enumerate() {
                    let other = self.adjoint[si];
                    if other < si {
                        continue;
                    }
                    let g = &gr[ax];
                    self.form_t.clear();
                    self.form_t.resize(2 * mb * mb + mb, C64::ZERO);
                    let (t, td) = self.form_t.split_at_mut(mb * mb);
                    let (td, column) = td.split_at_mut(mb * mb);
                    let mut any = false;
                    for (pi, &p) in block.iter().enumerate() {
                        for (qi, &q) in block.iter().enumerate() {
                            let x = g[p * n + q];
                            if x == C64::ZERO {
                                continue;
                            }
                            any = true;
                            // (∂G V)_pa += G_pq V_qa; (∂G† V)_qa += conj(G_pq) V_pa
                            form_rank1(t, td, v, mb, pi, qi, x);
                        }
                    }
                    if !any {
                        continue;
                    }
                    for (ai, &a) in block.iter().enumerate() {
                        let (mut gv, mut gdv) = (0.0, 0.0);
                        for pi in 0..mb {
                            gv += t[pi * mb + ai].norm_sqr();
                            gdv += td[pi * mb + ai].norm_sqr();
                        }
                        let bound = 0.5 * (gv.sqrt() + gdv.sqrt());
                        let mut fill = |slot: usize, product: &[C64]| {
                            self.colk[(slot * n + a) * 3 + ax] = bound;
                            form_column(v, product, mb, ai, column);
                            for (bi, &mba) in column.iter().enumerate() {
                                self.kf[(at + ai * mb + bi) * slots + slot] += mba.norm_sqr();
                                self.fk[(slot * 3 + ax) * np + at + ai * mb + bi] = mba;
                            }
                        };
                        fill(si, t);
                        if other != si {
                            // td accumulates a row in p order, exactly as
                            // the other slot's t. Its two norms swap roles.
                            // Keep the final V† product in its original order.
                            fill(other, td);
                        }
                    }
                }
            }
            at += mb * mb;
        }
        for f in self.kf.iter_mut() {
            *f = f.sqrt();
        }
        self.kfreq.clear();
        for &(a, b) in &self.pairs {
            let d = (self.lam[a] - self.lam[b]).re;
            self.kfreq.push(d);
            self.kfreq.extend(inp.gk[..slots - 1].iter().map(|g| d + g.1));
        }
        let ranking = self.frequency_orders(slots, inp.gk.len());
        fit(&mut self.colsum, self.lay.ns * 3);
        for (j, &p) in self.lay.perm.iter().enumerate() {
            for si in 0..slots {
                for i in 0..3 {
                    self.colsum[j * 3 + i] += self.colk[(si * n + p) * 3 + i];
                }
            }
        }
        self.force = force_scale(&inp.grads);
        // the couplings W·G_k·V (2·m_b³ per slot), the forms and columns (9·m_b³ per gradient slot) and the ring
        // (m_b³). A matched pair saves two products for each axis. The
        // terms and the frequency lists are still made for every slot.
        let cubes: usize = blocks.iter().map(|b| b.len().pow(3)).sum();
        let (nt, nk) = (self.terms.len(), self.kfreq.len());
        self.spent += COMPLEX * ((2 * inp.gk.len() + 9 * slots - 6 * shared + 1) * cubes) as f64
            + (COMPLEX + DIVISION) * nt as f64
            + ranking
            + (nk + 3 * slots * self.lay.ns) as f64;
        if self.table.as_ref().map_or(true, |t| t.tol != inp.tol) {
            self.table = Some(RuleTable::shared(inp.tol));
        }
    }

    /// The step's walk from x0 over [0, τ] (module documentation): the decomposition, the term table, the walk and
    /// its node store, its account; the pieces are then read from it (`jump_time`, `sums_on`, `x_at`). A numerical
    /// failure is recorded (`kernel_failed`, the step then fails) and the run goes on to its end on the identity in
    /// its place, its numbers read by no one.
    #[cfg(test)]
    pub fn run(&mut self, inp: &StepIn) {
        self.decompose(inp);
        self.terms(inp);
        self.walk(inp);
    }

    /// `run` on a step already decomposed and tabled (`decompose`, `terms`): the account's assumptions from x0
    /// (`predict`), the allocation (`allocate`), the walk (`walk_nodes`), the account on what it saw (`settle`) --
    /// again with the allocation widened until the account fits the room b.
    /// With no term in the table y is constant and x(s) = V·E(s)·y is closed form at any s: the walk has nothing to
    /// carry, so it lays no nodes (`open`), and each piece's nodes are laid on the piece itself when it is read
    /// (`sums_on`), its rule the Gauss rule of its own length.
    pub fn walk(&mut self, inp: &StepIn) {
        self.predict(inp);
        self.on_piece = self.terms.is_empty();
        let mut floor = f64::NEG_INFINITY;
        loop {
            self.allocate(inp, floor);
            self.from_start(inp);
            if self.on_piece {
                self.wk.fit(self.lay.ns, self.lay.npp, inp.gk.len());
                self.open(inp);
                return;
            }
            self.walk_nodes(inp, 0.0, inp.tau);
            if self.settle(inp, inp.tau, &mut floor) {
                break;
            }
        }
    }

    /// The walk's start: the state x0 at s = 0 (y from `predict`), its ‖x0‖².
    fn from_start(&mut self, inp: &StepIn) {
        self.s_from = 0.0;
        self.norm0 = inp.x0.iter().map(|c| c.norm_sqr()).sum();
    }

    /// The store of a step whose y is constant (`walk`), from s_from on: the start and the end, ln N(τ)/N(s_from)
    /// closed form (the jump time's bracket, `jump_time`); no rests.
    fn open(&mut self, inp: &StepIn) {
        let ns = self.lay.ns;
        self.walk_err = 0.0;
        self.rem_err = 0.0;
        for (j, &p) in self.lay.perm.iter().enumerate() {
            (self.wk.yr[j], self.wk.yi[j]) = (self.y[p].re, self.y[p].im);
        }
        size(&mut self.node_y, 4 * ns);
        for i in 0..2 {
            self.node_y[i * 2 * ns..i * 2 * ns + ns].copy_from_slice(&self.wk.yr[..ns]);
            self.node_y[i * 2 * ns + ns..(i + 1) * 2 * ns].copy_from_slice(&self.wk.yi[..ns]);
        }
        self.node_s.clear();
        self.node_s.extend([self.s_from, inp.tau]);
        self.node_ln.clear();
        self.node_ln.push(0.0);
        self.node_small.clear();
        let law = self.ln_norm_at(inp, 0, inp.tau, None);
        self.node_ln.push(law);
        self.law = law;
    }

    /// The rule of a piece of half-length `half` laid on the piece itself (`on_piece`): the Gauss rule of the kick
    /// entries on the nodes and the decay, 0.5L·(c_k + decay), and for the Filon entries their envelopes'
    /// interpolation, 0.5L·decay (`allocate`, its cap).
    fn piece_points(&mut self, half: f64) -> usize {
        let table = self.table.as_ref().unwrap();
        let turns = [half * (self.ck + self.decay), if self.koff.is_empty() { 0.0 } else { half * self.decay }];
        let m = table.gauss_points(turns[0]);
        let m = if self.koff.is_empty() { m } else { m.max(table.interp_points(turns[1])) };
        self.rule = rule_bound(m, turns[0], &turns[1..]);
        m
    }

    /// What the allocation assumes before the walk, from x0 alone: Z_b = min(‖w_b‖, |z_b(0)| + Σ_{(b, c)} |g|·
    /// min(τ, 2/|Re ω|)·|z_c(0)|) over ‖x0‖ (the first-order reach of b's row), ẑ = Z, c on ẑ. An estimate: the
    /// account is checked on the walk itself (`settle`), never on it.
    fn predict(&mut self, inp: &StepIn) {
        let n = inp.n;
        let tau = inp.tau;
        self.y.clear();
        self.y.resize(n, C64::ZERO);
        for &(a, p) in &self.pairs {
            self.y[a] = self.y[a].mul_add(self.w[a * n + p], inp.x0[p]);
        }
        let inv0 = 1.0 / inp.x0.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        let sa = &mut self.seen_a;
        sa.reset(n);
        // |y_p| once per state (in z until z is made of it)
        for (z, y) in sa.z.iter_mut().zip(&self.y) {
            *z = y.abs();
        }
        for t in &self.terms {
            sa.d[t.a] += t.gabs * tau.min(2.0 / t.omega.re.abs()) * sa.z[t.b] * inv0;
        }
        let mut c = [0.0f64; 3];
        for p in 0..n {
            sa.z[p] = self.wnorm[p].min(sa.z[p] * inv0 + sa.d[p]);
            sa.zh[p] = sa.z[p];
            let j = self.lay.lpos[p];
            for (i, ci) in c.iter_mut().enumerate() {
                *ci += sa.zh[p] * self.colsum[j * 3 + i];
            }
        }
        sa.c = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    }

    /// The allocation (module documentation step 4) on the assumed readings (`seen_a`), with the cap above `floor`.
    /// The table's three kinds of terms, each by its bound, a rate in the kick's unit (`force_scale`), all in the
    /// one room b:
    /// - a walk entry (a, b, k) off the walk: ‖v_a‖·`term_bound` with D_b = τ(|Im λ_b|·Z_b + Σ_{(b, c)} |g|·Z_c) (the
    ///   variation of ζ_b, any cap), read by the kick as 2·max(c/force, 1) (the state's and the law's own errors
    ///   2ε inside, whatever the kick: with every gradient zero, force = c = 0, it is 2, where 2·max(c, force)/force
    ///   was 0 and the entries left the walk unbooked);
    /// - a norm entry (a, b), a ≠ b, off the nodes: the rule then integrates 1/‖x‖² unresolved, 2c·|(V†V)_ab|·ẑ_aẑ_b;
    /// - a kick entry (a, b, k) off the nodes and off the kick: |(V†∂G_kV)_ba|·ẑ_aẑ_b.
    /// The cap c puts every term whose frequency exceeds it off the nodes: the walk entries out of the walk, the norm
    /// entries booked, the kick entries by Filon (exact moments at their own frequency on the slow envelope) unless
    /// they leave the kick, smallest first in what is left. A cap is open where the walk's and the norm's terms fit
    /// b. The rule's points: the integrand's turn 0.5τ·(c_k + 2W + decay) -- c_k the fastest kick entry on the nodes,
    /// W the fastest walk entry (y's own turn, twice in ρ̂), the decay spread --; the interpolation of the kick
    /// entries' own phases, 0.5τ·(c_k + decay) (a piece after a jump integrates the interpolant over part of the
    /// step, where the Gauss rule's exactness does not hold, and those phases come at full size); and for the Filon
    /// entries their envelopes' interpolation, 0.5τ·(2W + decay). Among the open caps the cheapest by the measured
    /// costs (`WALK_CYCLES`, `FILON_M2` a Filon pair, 2m an entry in the kick): the bounds open the caps, the costs
    /// only choose. The drops are chosen again on what
    /// the walk saw (`account`); here they only price the cap (a Fenwick sum over the entries ranked by bound).
    fn allocate(&mut self, inp: &StepIn, floor: f64) {
        let n = inp.n;
        let tau = inp.tau;
        let kc = inp.gk.len();
        let slots = inp.grads.len();
        let npp = self.lay.npp;
        let np = self.pairs.len();
        let nt = self.terms.len();
        let nk = self.kfreq.len();
        let unit = 1.0 / self.force.max(f64::MIN_POSITIVE);
        let sa = &self.seen_a;
        fit(&mut self.dvar, n);
        for t in &self.terms {
            self.dvar[t.a] += t.gabs * sa.z[t.b];
        }
        for p in 0..n {
            self.dvar[p] = tau * (self.lam[p].im.abs() * sa.z[p] + self.dvar[p]);
        }
        let conv = 2.0 * (sa.c * unit).max(1.0);
        self.tw.clear();
        for t in &self.terms {
            self.tw.push(conv * self.colnorm[t.a] * term_bound(t.gabs, t.omega.re.abs(), self.lam[t.a].im.abs(), sa.z[t.b], self.dvar[t.b], tau));
        }
        let ringc = 2.0 * sa.c * unit;
        self.rw.clear();
        self.sig.clear();
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            let zz = sa.zh[a] * sa.zh[b];
            self.rw.push(ringc * self.metric[e] * zz);
            for k in 0..slots {
                self.sig.push(self.kf[e * slots + k] * zz * unit);
            }
        }
        // where the ring of every norm entry does not fit, each may be carried to first order (`account`): it books the
        // smaller of its ring and its carried residual, the residual with every cross term in and ε of every norm entry
        // (a bound at any cap)
        let ring_all: f64 = self.rw.iter().sum();
        if !(ring_all <= inp.tol) {
            let eps_all: f64 = self.pairs.iter().enumerate().map(|(e, &(a, b))| self.metric[e] * sa.zh[a] * sa.zh[b]).sum();
            carried_residuals(&mut self.rw2, &self.pairs, |_| true, &self.lam, &self.metric, &self.kfreq, &self.sig, &sa.zh, ringc, eps_all, tau);
            for (r, c) in self.rw.iter_mut().zip(&self.rw2) {
                *r = r.min(*c);
            }
        }
        // Most caps close after a few frequencies. Resolve just the ranks
        // queried by the Fenwick tree, falling back to a full stable ranking
        // before linear scans would cost more than a sort.
        let cutoff = (nk.max(1).ilog2() as usize + 1) * 2;
        fit(&mut self.fen_n, nk + 1);
        fit(&mut self.fen_s, nk + 1);
        let terms = &self.terms;
        // On every slot with a gradient the zero kick slot already gives
        // all pair rates, and (b, a, k) has the absolute frequency of the
        // walk term (a, b, k). With no gradient-free drives, the sorted
        // kick entries alone thus contain the entire union, even for sparse
        // walk slots. Keep the original three-way merge otherwise.
        self.cands.clear();
        let combined = kc + 1 == slots && self.kfreq.iter().all(|v| v.is_finite());
        if combined {
            for &entry in &self.kord {
                let v = self.kfreq[entry].abs();
                if self.cands.last() != Some(&v) {
                    self.cands.push(v);
                }
            }
        } else {
            let (tf, rf, kf) = (|i: usize| terms[self.tord[i]].omega.re.abs(), |i: usize| self.rate[self.pord[i]], |i: usize| self.kfreq[self.kord[i]].abs());
            let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
            loop {
                let a = if i < nt { tf(i) } else { f64::NEG_INFINITY };
                let b = if j < np { rf(j) } else { f64::NEG_INFINITY };
                let c = if k < nk { kf(k) } else { f64::NEG_INFINITY };
                let v = a.max(b).max(c);
                if v == f64::NEG_INFINITY {
                    break;
                }
                if a == v {
                    i += 1;
                } else if b == v {
                    j += 1;
                } else {
                    k += 1;
                }
                if self.cands.last() != Some(&v) {
                    self.cands.push(v);
                }
            }
        }
        if self.cands.last() != Some(&0.0) {
            self.cands.push(0.0);
        }
        let top = self.cands[0];
        self.cands.retain(|&c| c > floor);
        if self.cands.is_empty() {
            self.cands.push(top);
        }
        // The decay spread: the rule integrates quotients over ‖x‖² (ρ̂ = z z†/‖x‖² on the nodes, the Filon pairs'
        // envelopes), where a decay common to every state cancels exactly; shifted by the decays' midpoint γ, every
        // Im λ_a + Im λ_b − 2γ (the pairs' and the norm's own rates) lies in [−spread, spread]. The law and the states
        // are not the rule's: they take the full eigenvalues on the walk (`advance`, `ln_norm_at`).
        // Over the states the walk takes (`Lay::perm`: the blocks given, which may leave out a block with no amplitude).
        let decay = self.lay.perm.iter().map(|&p| self.lam[p].im).fold(f64::NEG_INFINITY, larger) - self.lay.perm.iter().map(|&p| self.lam[p].im).fold(f64::INFINITY, smaller);
        let table = self.table.as_ref().unwrap();
        let room = inp.tol;
        let (mut ti, mut pi, mut ki, mut pk, mut wsum, mut rsum) = (0usize, 0usize, 0usize, 0usize, 0.0f64, 0.0f64);
        let (mut best_cost, mut cap, mut m_best, mut ck_best) = (f64::INFINITY, self.cands[0], 3usize, 0.0f64);
        let mut turns_best = [0.0f64; 3];
        for &c in &self.cands {
            while ti < nt && terms[self.tord[ti]].omega.re.abs() > c {
                wsum += self.tw[self.tord[ti]];
                ti += 1;
            }
            while pi < np && self.rate[self.pord[pi]] > c {
                rsum += self.rw[self.pord[pi]];
                pi += 1;
            }
            if !(wsum + rsum <= room) {
                break;
            }
            while ki < nk && self.kfreq[self.kord[ki]].abs() > c {
                if ki == cutoff {
                    ordered(nk, |i| total_key(self.sig[i]), &mut self.keyed);
                    self.krank.clear();
                    self.krank.resize(nk, 0);
                    for (r, &k) in self.keyed.iter().enumerate() {
                        self.krank[k] = r + 1;
                    }
                }
                let i = self.kord[ki];
                let r = if ki >= cutoff { self.krank[i] } else { kick_rank(&self.sig[..nk], i) };
                let v = self.sig[i];
                let mut j = r;
                while j <= nk {
                    self.fen_n[j] += 1.0;
                    self.fen_s[j] += v;
                    j += j & j.wrapping_neg();
                }
                ki += 1;
            }
            let w = if ti < nt { terms[self.tord[ti]].omega.re.abs() } else { 0.0 };
            let ck = if ki < nk { self.kfreq[self.kord[ki]].abs() } else { 0.0 };
            while pk < np && self.pkey[self.pkord[pk]] > c {
                pk += 1;
            }
            // the cost without the Filon entries (each part of the cost below at least its part here, the parts
            // nonnegative): a cap it does not undercut is passed over before the Filon count is made
            let mut m0 = table.gauss_points(0.5 * tau * (ck + 2.0 * w + decay));
            if !self.on_piece {
                m0 = m0.max(table.interp_points(0.5 * tau * (ck + decay)));
            }
            let m0f = m0 as f64;
            if !(WALK_CYCLES * m0f * (40.0 + (nk - ki) as f64) + m0f * m0f < best_cost) {
                continue;
            }
            // the kick entries off the nodes that leave the kick: the most, smallest first, whose sum fits what is
            // left (binary lifting on the Fenwick sums)
            let (mut left, mut pos, mut k) = (room - wsum - rsum, 0usize, 0.0f64);
            let mut step = (nk + 1).next_power_of_two();
            while step > 0 {
                let nx = pos + step;
                if nx <= nk && self.fen_s[nx] <= left {
                    pos = nx;
                    left -= self.fen_s[nx];
                    k += self.fen_n[nx];
                }
                step >>= 1;
            }
            let nf = ki as f64 - k;
            // a piece read from the walk by partial weights needs the kick entries' phases interpolated; a piece with
            // its own rule (`on_piece`) the Gauss rule alone
            let turns = [0.5 * tau * (ck + 2.0 * w + decay), if !self.on_piece { 0.5 * tau * (ck + decay) } else { 0.0 }, if nf > 0.0 { 0.5 * tau * (2.0 * w + decay) } else { 0.0 }];
            // the Gauss turn's and the kick phases' points are m0's
            let mut m = m0;
            if nf > 0.0 {
                m = m.max(table.interp_points(turns[2]));
            }
            let mf = m as f64;
            // the Filon pairs at most those with an entry off the nodes, and no more than the entries left in the kick
            let npf = (pk as f64).min(nf);
            let cost = WALK_CYCLES * mf * (40.0 + (nk - ki) as f64) + mf * mf + npf * (2.0 * FILON_M2 * mf * mf + FILON_PAIR) + nf * 2.0 * mf;
            if cost < best_cost {
                (best_cost, cap, m_best, ck_best, turns_best) = (cost, c, m, ck, turns);
            }
        }
        self.cap = cap;
        self.points = m_best;
        self.rule = rule_bound(m_best, turns_best[0], &turns_best[1..]);
        (self.ck, self.decay, self.turns) = (ck_best, decay, turns_best);
        // every pair's ρ̂ on the nodes; the pairs with a kick entry off them, their envelopes stored (`koff`)
        self.kept.clear();
        self.kept.extend_from_slice(&self.pairs);
        self.filon.clear();
        self.koff.clear();
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            let fi = self.filon.len();
            for k in 0..slots {
                if self.kfreq[e * slots + k].abs() > cap {
                    self.koff.push((fi, k, e * slots + k));
                }
            }
            if self.koff.last().is_some_and(|o| o.0 == fi) {
                self.filon.push((a, b));
            }
        }
        self.fpos.clear();
        self.fpos.resize(npp, usize::MAX);
        self.filon_opp.clear();
        for (fi, &(a, b)) in self.filon.iter().enumerate() {
            let bl = self.block_of[a];
            self.filon_opp.push(self.fpos[self.lay.pair(bl, b, a)]);
            self.fpos[self.lay.pair(bl, a, b)] = fi;
        }
        // the entries on the walk: Ĝ ⊘ iω (regular) and Ĝ (for A), or the small list (|ω|τ < SMALL_TURN)
        for v in [&mut self.gp_re, &mut self.gp_im, &mut self.ga_re, &mut self.ga_im] {
            fit(v, kc * npp);
        }
        self.small.clear();
        self.off.clear();
        self.has_coupling = false;
        for t in terms {
            let off = t.omega.re.abs() > cap;
            self.off.push(off);
            if off {
                continue;
            }
            self.has_coupling = true;
            let pi = self.lay.pidx[t.e];
            if t.omega.abs() * tau < SMALL_TURN {
                self.small.push(Small { pi, la: self.lay.lpos[t.a], lb: self.lay.lpos[t.b], ki: t.ki, g: t.g, omega: t.omega });
            } else {
                let gq = t.g / C64::new(-t.omega.im, t.omega.re);
                (self.gp_re[t.ki * npp + pi], self.gp_im[t.ki * npp + pi]) = (gq.re, gq.im);
                (self.ga_re[t.ki * npp + pi], self.ga_im[t.ki * npp + pi]) = (t.g.re, t.g.im);
            }
        }
        // The allocation's count: the terms' and the pairs' bounds, the carried residuals where made (every pair
        // against every kick entry), the kick entries ranked, the three lists merged, per cap its Fenwick sums and its
        // rule, the entries laid on the walk.
        let levels = ((nk + 1) as f64).log2().ceil();
        let ranking = (ki.min(cutoff) * nk) as f64 + if ki > cutoff { 2.0 * sorted(nk) } else { 0.0 };
        let merged = if combined { nk } else { nt + np + nk };
        self.spent += (2.0 + 2.0 * DIVISION) * nt as f64
            + 3.0 * nk as f64
            + if ring_all <= inp.tol { 0.0 } else { DIVISION * (np * nk) as f64 }
            + ranking + 2.0 * merged as f64
            + levels * (2.0 * ki as f64 + self.cands.len() as f64)
            + 2.0 * ELEMENTARY * self.cands.len() as f64
            + (4 * kc * npp) as f64;
        // the slots with an entry on the walk, their rows first in the same order: the walk's sums go over them alone
        self.walked.clear();
        for k in 0..kc {
            let row = k * npp..(k + 1) * npp;
            if self.gp_re[row.clone()].iter().chain(&self.gp_im[row.clone()]).chain(&self.ga_re[row.clone()]).chain(&self.ga_im[row]).any(|x| *x != 0.0) {
                let j = self.walked.len();
                if j != k {
                    for v in [&mut self.gp_re, &mut self.gp_im, &mut self.ga_re, &mut self.ga_im] {
                        v.copy_within(k * npp..(k + 1) * npp, j * npp);
                    }
                }
                self.walked.push(k);
            }
        }
    }

    /// The account of the store as it stands, on what the walk saw (`seen`) over the span L from s_from: the entries
    /// off the walk by `term_bound` with D_b = Σ|Δζ_b| on the nodes + L·Σ_{(b, c) off} |g|·Z_c (the nodes resolve every
    /// entry on the walk; the entries off it move ζ_b by at most that), read by the kick as 2·max(c/force, 1) (`allocate`);
    /// the norm entries off the nodes, 2c·|(V†V)_ab|·ẑ_aẑ_b; over the force scale. In what is left of b the kick
    /// entries off the nodes leave the kick smallest first, each by |(V†∂G_kV)_ba|·ẑ_aẑ_b over the force scale
    /// (`kdrop`; the rest by Filon). The entries' part into `off_booked` (over ‖x(s_from)‖), the rest into `booked`. Returns the entries'
    /// and the ring's part.
    fn account(&mut self, span: f64, tol: f64) -> f64 {
        let n = self.lam.len();
        let unit = 1.0 / self.force.max(f64::MIN_POSITIVE);
        let s = &self.seen;
        fit(&mut self.dvar, n);
        for (t, &off) in self.terms.iter().zip(&self.off) {
            if off {
                self.dvar[t.a] += t.gabs * s.z[t.b];
            }
        }
        let mut walk = 0.0;
        for (t, &off) in self.terms.iter().zip(&self.off) {
            if off {
                walk += self.colnorm[t.a] * term_bound(t.gabs, t.omega.re.abs(), self.lam[t.a].im.abs(), s.z[t.b], s.d[t.b] + span * self.dvar[t.b], span);
            }
        }
        let walk = 2.0 * (s.c * unit).max(1.0) * walk;
        let ringc = 2.0 * s.c * unit;
        let (mut ring, mut eps) = (0.0, 0.0);
        for (e, &(a, b)) in self.pairs.iter().enumerate() {
            if self.rate[e] > self.cap {
                eps += self.metric[e] * s.zh[a] * s.zh[b];
            }
        }
        ring += ringc * eps;
        // where the norm entries off the nodes do not fit at first order, those that gain most carried to first order
        // (`carried_residuals`, their resonant terms in `sums_on`) until the rest fits
        self.carried.clear();
        if !(walk + ring <= tol) {
            let slots = self.kf.len() / self.pairs.len().max(1);
            self.sig.clear();
            for (e, &(a, b)) in self.pairs.iter().enumerate() {
                for k in 0..slots {
                    self.sig.push(self.kf[e * slots + k] * s.zh[a] * s.zh[b] * unit);
                }
            }
            let (rate, cap) = (&self.rate, self.cap);
            carried_residuals(&mut self.rw2, &self.pairs, |e| rate[e] > cap, &self.lam, &self.metric, &self.kfreq, &self.sig, &s.zh, ringc, eps, span);
            self.rw.clear();
            for (e, &(a, b)) in self.pairs.iter().enumerate() {
                self.rw.push(if self.rate[e] > self.cap { ringc * self.metric[e] * s.zh[a] * s.zh[b] - self.rw2[e] } else { f64::NEG_INFINITY });
            }
            self.order.clear();
            self.order.extend((0..self.pairs.len()).filter(|&e| self.rw[e] > 0.0));
            {
                let gain = &self.rw;
                self.order.sort_by(|&i, &j| gain[j].total_cmp(&gain[i]));
            }
            for &e in &self.order {
                if walk + ring <= tol {
                    break;
                }
                ring -= self.rw[e];
                self.carried.push(e);
            }
        }
        // the drops among the kick entries off the nodes
        let slots = self.kf.len() / self.pairs.len().max(1);
        self.sig.clear();
        for &(_, _, ke) in &self.koff {
            let (a, b) = self.pairs[ke / slots];
            self.sig.push(self.kf[ke] * s.zh[a] * s.zh[b] * unit);
        }
        let nf = self.koff.len();
        self.order.clear();
        self.order.extend(0..nf);
        let left = tol - walk - ring;
        let (taken, drops) = smallest_within(&mut self.order, &self.sig, left);
        self.kdrop.clear();
        self.kdrop.resize(nf, false);
        for &f in &self.order[..taken] {
            self.kdrop[f] = true;
        }
        self.off_booked = walk;
        self.booked = ring + drops;
        walk + ring
    }

    /// The account checked (`account`): where the entries' and the ring's part fit b it stands (true; the drops then
    /// take what is left). Else the allocation assumes the larger of what it assumed and what the walk saw, the cap
    /// moves above the present one, and the walk goes again: the loop ends, at the top cap the part is zero.
    fn settle(&mut self, inp: &StepIn, span: f64, floor: &mut f64) -> bool {
        if self.account(span, inp.tol) <= inp.tol {
            return true;
        }
        *floor = self.cap;
        let (sa, s) = (&mut self.seen_a, &self.seen);
        for (a, b) in sa.z.iter_mut().zip(&s.z) {
            *a = a.max(*b);
        }
        for (a, b) in sa.zh.iter_mut().zip(&s.zh) {
            *a = a.max(*b);
        }
        sa.c = sa.c.max(s.c);
        false
    }

    /// The walk over the nodes of [s0, s1] from y at s0 (`y`, ‖x(s0)‖² = `norm0`, s_from = s0) on the allocation as it
    /// stands (`allocate`): the rule laid on [s0, s1], the phases, the node store, the walk's rests and what the account
    /// reads (`seen_node`).
    fn walk_nodes(&mut self, inp: &StepIn, s0: f64, s1: f64) {
        self.walk_err = 0.0;
        self.rem_err = 0.0;
        let tau = inp.tau;
        let half = 0.5 * (s1 - s0);
        self.span = (s0, s1);
        let kc = inp.gk.len();
        let slots = inp.grads.len();
        let (ns, npp) = (self.lay.ns, self.lay.npp);
        let m = self.points;
        // every node laid: the rule's points, the middle and the end; a node's rests one pass over the states
        {
            let rule = crate::quadrature::rule(m);
            self.g_t.clear();
            self.g_t.extend_from_slice(&rule.nodes);
            self.g_w.clear();
            self.g_w.extend_from_slice(&rule.weights);
        }
        self.times.clear();
        self.weights.clear();
        for (t, wt) in self.g_t.iter().zip(&self.g_w) {
            self.times.push(s0 + half * (t + 1.0));
            self.weights.push(half * wt);
        }
        if s0 < 0.5 * tau && 0.5 * tau < s1 {
            let mid_at = self.times.partition_point(|&t| t < 0.5 * tau);
            // An odd Gauss rule often samples the exact midpoint. Keep its
            // quadrature weight and take the state there from the same node.
            if self.times.get(mid_at) != Some(&(0.5 * tau)) {
                self.times.insert(mid_at, 0.5 * tau);
                self.weights.insert(mid_at, -1.0);
            }
        }
        self.times.push(s1);
        self.weights.push(-2.0);
        let nt = self.times.len();
        self.spent += COMPLEX * (nt * ((self.walked.len() + 2) * npp + ns)) as f64;
        self.gauss_of.clear();
        self.gauss_of.push(usize::MAX);
        self.gnode.clear();
        let mut gi = 0;
        for &wt in &self.weights {
            if wt > 0.0 {
                self.gnode.push(self.gauss_of.len());
                self.gauss_of.push(gi);
                gi += 1;
            } else {
                self.gauss_of.push(usize::MAX);
            }
        }
        // 5. the phases at every node: E_p = e^{−iλ_p s} in the layout's order, H_k = e^{−iν_k s}
        let rows = ns + kc;
        self.ph_re.clear();
        self.ph_im.clear();
        for &s in &self.times {
            for &p in &self.lay.perm {
                self.ph_re.push(self.lam[p].im * s);
                self.ph_im.push(-self.lam[p].re * s);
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
        for (j, &p) in l.perm.iter().enumerate() {
            (wk.yr[j], wk.yi[j]) = (self.y[p].re, self.y[p].im);
        }
        self.small_prev.clear();
        self.small_prev.resize(self.small.len(), C64::ONE);
        let norm0 = self.norm0;
        self.s_from = s0;
        // the store, every node's place made once: node i's M, the gap (s_{i−1}, s_i]'s Ω₁, A at node i, y, E; the pair
        // stores with `LANES` places after the last node's, so that every node's pairs read as `Work`'s (`pairs_at`)
        let (w2, nodes) = (2 * npp, nt + 1);
        for v in [&mut self.node_m, &mut self.gap_om, &mut self.gap_a] {
            size(v, nodes * w2 + LANES);
            v[nodes * w2..].fill(0.0);
        }
        size(&mut self.node_y, nodes * 2 * ns);
        size(&mut self.node_e, nodes * 2 * ns);
        size(&mut self.g_rho, m * w2);
        for v in [&mut self.node_s, &mut self.node_ln] {
            v.clear();
        }
        self.node_small.clear();
        self.g_hk.clear();
        size(&mut self.g_nrm, m);
        // node 0: M and A at s = 0 (E = 1, H = 1), or at s0 from the phases there (a walk laid on [s_a, τ], `relay`)
        if self.has_coupling && s0 == 0.0 {
            wk.rot_r.fill(1.0);
            wk.hr.fill(1.0);
            let (m0, a0) = (self.node_m[..w2].split_at_mut(npp), self.gap_a[..w2].split_at_mut(npp));
            pma(npp, &self.walked, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), Some((&self.ga_re, &self.ga_im)), (&wk.rot_r, &wk.rot_i), m0, a0, None);
            for sm in &self.small {
                self.gap_a[sm.pi] += sm.g.re;
                self.gap_a[npp + sm.pi] += sm.g.im;
            }
        }
        if s0 != 0.0 {
            phases_at(l, &self.lam, inp, s0, wk);
        }
        if self.has_coupling && s0 != 0.0 {
            outer::<false>(l, &wk.ir, &wk.ii, &wk.er, &wk.ei, &mut wk.rot_r, &mut wk.rot_i);
            let (m0, a0) = (self.node_m[..w2].split_at_mut(npp), self.gap_a[..w2].split_at_mut(npp));
            pma(npp, &self.walked, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), Some((&self.ga_re, &self.ga_im)), (&wk.rot_r, &wk.rot_i), m0, a0, None);
            for (si, sm) in self.small.iter().enumerate() {
                let now = C64::new(wk.ir[sm.la], wk.ii[sm.la]) * C64::new(wk.er[sm.lb], wk.ei[sm.lb]) * C64::new(wk.hr[sm.ki], wk.hi[sm.ki]);
                self.small_prev[si] = now;
                let a = sm.g * now;
                self.gap_a[sm.pi] += a.re;
                self.gap_a[npp + sm.pi] += a.im;
            }
        }
        self.node_s.push(s0);
        self.node_ln.push(0.0);
        self.node_y[..ns].copy_from_slice(&wk.yr[..ns]);
        self.node_y[ns..2 * ns].copy_from_slice(&wk.yi[..ns]);
        self.node_small.extend_from_slice(&self.small_prev);
        if s0 == 0.0 {
            self.node_e[..ns].fill(1.0);
            self.node_e[ns..2 * ns].fill(0.0);
        } else {
            // a store laid on a piece (`on_piece`, or the walk again after a jump, `relay`): the phases at s0 (above)
            self.node_e[..ns].copy_from_slice(&wk.er[..ns]);
            self.node_e[ns..2 * ns].copy_from_slice(&wk.ei[..ns]);
        }
        let inv0 = 1.0 / norm0.sqrt();
        self.seen.reset(inp.n);
        self.prev.clear();
        self.prev.resize(ns, C64::ZERO);
        seen_node(&mut self.seen, &mut self.prev, l, (&wk.yr, &wk.yi), (&self.node_e[..ns], &self.node_e[ns..2 * ns]), norm0, inv0, &self.colsum, true);
        let mut s_prev = s0;
        let mut gauss_i = 0usize;
        let mut prev_rest = 0.0f64;
        for ti in 0..nt {
            let s = self.times[ti];
            let dt = s - s_prev;
            let base = ti * rows;
            let i = ti + 1;
            wk.er[..ns].copy_from_slice(&self.out_re[base..base + ns]);
            wk.ei[..ns].copy_from_slice(&self.out_im[base..base + ns]);
            wk.hr.copy_from_slice(&self.out_re[base + ns..base + rows]);
            wk.hi.copy_from_slice(&self.out_im[base + ns..base + rows]);
            inverse(ns, wk);
            if self.has_coupling {
                // M = Einv_r·[Σ_k H_k·(Ĝ_k ⊘ iω)]·E_c and A = Einv_r·[Σ_k H_k·Ĝ_k]·E_c at node i, written in its place;
                // Ω₁ = M − M_{i−1} into the gap's
                outer::<false>(l, &wk.ir, &wk.ii, &wk.er, &wk.ei, &mut wk.rot_r, &mut wk.rot_i);
                let (m_before, m_here) = self.node_m.split_at_mut(i * w2);
                let (mp, mc) = (m_before[(i - 1) * w2..].split_at(npp), m_here[..w2].split_at_mut(npp));
                let ac = self.gap_a[i * w2..(i + 1) * w2].split_at_mut(npp);
                let om = self.gap_om[i * w2..(i + 1) * w2].split_at_mut(npp);
                pma(npp, &self.walked, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), Some((&self.ga_re, &self.ga_im)), (&wk.rot_r, &wk.rot_i), mc, (&mut *ac.0, &mut *ac.1), Some((mp, (&mut *om.0, &mut *om.1))));
                for (si, sm) in self.small.iter().enumerate() {
                    let now = C64::new(wk.ir[sm.la], wk.ii[sm.la]) * C64::new(wk.er[sm.lb], wk.ei[sm.lb]) * C64::new(wk.hr[sm.ki], wk.hi[sm.ki]);
                    let add = sm.g * self.small_prev[si] * small_series(sm.omega, dt);
                    om.0[sm.pi] += add.re;
                    om.1[sm.pi] += add.im;
                    self.small_prev[si] = now;
                    let a = sm.g * now;
                    ac.0[sm.pi] += a.re;
                    ac.1[sm.pi] += a.im;
                }
                let (ap, ac, om) = (pairs_at(&self.gap_a, i - 1, npp), pairs_at(&self.gap_a, i, npp), pairs_at(&self.gap_om, i, npp));
                advance(l, &mut wk.yr, &mut wk.yi, om, 1.0, Some((ap.0, ap.1, ac.0, ac.1, dt)), true, ad);
            }
            s_prev = s;
            // z = E∘y, x = V z, ‖x‖²; the walk's rest at the node
            let nrm = state_at(l, &self.v_r, &self.v_i, wk);
            if self.has_coupling {
                // the node's rest, and that of a dense reading inside the gap before it: the gap's start node's rest
                // and the gap's second Magnus term, which a partial gap leaves out (`TAYLOR`)
                let (r, o2) = node_rests(l, wk, nrm, ad);
                self.walk_err = self.walk_err.max(r).max(prev_rest + o2);
                prev_rest = r;
            }
            seen_node(&mut self.seen, &mut self.prev, l, (&wk.yr, &wk.yi), (&wk.er, &wk.ei), nrm, inv0, &self.colsum, false);
            self.node_s.push(s);
            self.node_ln.push((nrm / norm0).ln());
            self.node_y[i * 2 * ns..i * 2 * ns + ns].copy_from_slice(&wk.yr[..ns]);
            self.node_y[i * 2 * ns + ns..(i + 1) * 2 * ns].copy_from_slice(&wk.yi[..ns]);
            self.node_small.extend_from_slice(&self.small_prev);
            self.node_e[i * 2 * ns..i * 2 * ns + ns].copy_from_slice(&wk.er[..ns]);
            self.node_e[i * 2 * ns + ns..(i + 1) * 2 * ns].copy_from_slice(&wk.ei[..ns]);
            if self.weights[ti] > 0.0 {
                // ρ̂ = z z†/‖x‖² on the pairs on the nodes, the slots' factors H_k P_k, the Filon pairs' envelopes
                gauss_node(l, wk, &self.keep, nrm, gauss_i, &mut self.g_rho, &mut self.g_nrm);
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
/// the store's place of Gauss node `gi`, the Filon pairs' envelopes e^{(Im λ_a + Im λ_b)s}y_a ȳ_b/‖x‖² =
/// y_a ȳ_b|E_a||E_b|/‖x‖².
#[allow(clippy::too_many_arguments)]
fn gauss_node(l: &Lay, wk: &mut Work, mask: &[f64], nrm: f64, gi: usize, g_rho: &mut [f64], g_nrm: &mut [f64]) {
    let npp = l.npp;
    let f = 1.0 / nrm;
    outer::<true>(l, &wk.zr, &wk.zi, &wk.zr, &wk.zi, &mut wk.rho_r, &mut wk.rho_i);
    let (rho_r, rho_i) = g_rho[gi * 2 * npp..(gi + 1) * 2 * npp].split_at_mut(npp);
    for ((((r, i), z_r), z_i), m) in rho_r.iter_mut().zip(rho_i.iter_mut()).zip(&wk.rho_r[..npp]).zip(&wk.rho_i[..npp]).zip(&mask[..npp]) {
        let k = m * f;
        *r = z_r * k;
        *i = z_i * k;
    }
    g_nrm[gi] = nrm;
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
    /// s -- the phases at s (the states and the slots), M(s) − M(s_i) exactly, the small entries' series, three
    /// Taylor terms (`advance`, no Ω₂: booked by the whole gap's, `TAYLOR`), x = V·E∘y -- the cost of one node. x(s)
    /// into `out` when given.
    pub fn ln_norm_at(&mut self, inp: &StepIn, i: usize, s: f64, out: Option<&mut Vec<C64>>) -> f64 {
        let (ns, npp) = (self.lay.ns, self.lay.npp);
        phases_at(&self.lay, &self.lam, inp, s, &mut self.wk);
        let (l, wk) = (&self.lay, &mut self.wk);
        wk.yr[..ns].copy_from_slice(&self.node_y[i * 2 * ns..i * 2 * ns + ns]);
        wk.yi[..ns].copy_from_slice(&self.node_y[i * 2 * ns + ns..(i + 1) * 2 * ns]);
        let dt = s - self.node_s[i];
        // at a stored node (dt = 0) the gap's Ω is zero: no Magnus part
        if self.has_coupling && dt != 0.0 {
            let mprev = &self.node_m[i * 2 * npp..(i + 1) * 2 * npp];
            outer::<false>(l, &wk.ir, &wk.ii, &wk.er, &wk.ei, &mut wk.rot_r, &mut wk.rot_i);
            pma(npp, &self.walked, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), None, (&wk.rot_r, &wk.rot_i), (&mut wk.mc_r, &mut wk.mc_i), (&mut [], &mut []), Some((mprev.split_at(npp), (&mut wk.om_r, &mut wk.om_i))));
            let nsm = self.small.len();
            for (si, sm) in self.small.iter().enumerate() {
                let add = sm.g * self.node_small[i * nsm + si] * small_series(sm.omega, dt);
                wk.om_r[sm.pi] += add.re;
                wk.om_i[sm.pi] += add.im;
            }
            advance(l, &mut wk.yr, &mut wk.yi, (&wk.om_r, &wk.om_i), 1.0, None, false, &mut self.ad);
        }
        let nrm = state_at(l, &self.v_r, &self.v_i, wk);
        if let Some(o) = out {
            o.clear();
            o.resize(inp.n, C64::ZERO);
            for (j, &p) in l.perm.iter().enumerate() {
                o[p] = C64::new(wk.xr[j], wk.xi[j]);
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
        // the bracket shrinks every round (Illinois); the search ends within the tolerances, or where the round-off
        // leaves the bracket no point inside
        let s = loop {
            let s = (sa * fb - sb * fa) / (fb - fa);
            if !(s > sa && s < sb) {
                break s;
            }
            let f = self.ln_norm_at(inp, ia, s, None) - target;
            if f.abs() < 1e-13 || (sb - sa) < tol_s {
                break s;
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
        };
        Some(s)
    }

    /// The walk again from a new state at s_a (after a jump; `x` in the kernel's frame at s_a): the state-independent
    /// store -- the gaps' Ω₁ and A, M and the phases at the nodes -- carries y_new from s_a to every later node and
    /// back to every earlier one (the partial gaps at s_a with their own Ω₂ from A(s_a)), Ω₂ from the gap's start state
    /// as the walk does; the nodes' y, ln N/N(s_a), and on the Gauss nodes ρ̂ (the pairs on the nodes) and the
    /// Filon envelopes are the new state's. Its rests into `rem_err`. The next piece is then read as the first was.
    /// The account is the new state's, on what the carry saw from s_a on (`settle`); where it does not fit b the
    /// allocation is widened and the same walk goes again (`allocate`, `walk_nodes`), then the carry.
    /// With y constant (`on_piece`) there is nothing to carry: the new state's y and ‖x(s_a)‖², the store from s_a
    /// on (`open`); its piece's nodes and account come when it is read (`sums_on`).
    /// The work counted since the last take (`spent`), and the count cleared.
    pub fn take_spent(&mut self) -> f64 {
        std::mem::take(&mut self.spent)
    }

    pub fn restart(&mut self, inp: &StepIn, sa: f64, x: &[C64]) {
        if self.on_piece {
            self.restart_constant(inp, sa, x);
            return;
        }
        // Of the two ways, the one with less counted work (`restart_units`): the carry over the store, 9 per stored
        // node (and, after the allocation was widened, the walk of [0, τ] it carries over first, k + 4 per point), or
        // the walk laid again on [s_a, τ] on its own rule, k + 4 per point of it (`relay`).
        let per = inp.gk.len() + 4;
        let mut floor = f64::NEG_INFINITY;
        let mut stored = true;
        loop {
            let (m, rule) = self.piece_rule(inp.tau - sa, inp.tau);
            let carry = 9 * (self.points + 2) + if stored { 0 } else { self.points * per };
            let relay = m * per;
            if relay < carry {
                self.relay(inp, sa, x, m, rule);
                self.restart_units = relay;
            } else {
                if !stored {
                    self.from_start(inp);
                    self.walk_nodes(inp, 0.0, inp.tau);
                }
                self.carry(inp, sa, x);
                self.spent += COMPLEX * (9 * (self.node_s.len() - 1) * self.lay.npp) as f64;
                self.restart_units = carry;
            }
            if self.settle(inp, inp.tau - sa, &mut floor) {
                break;
            }
            self.allocate(inp, floor);
            stored = false;
        }
    }

    /// The rule of the allocation as it stands laid on a piece of length `len` of the step τ: its turns times len/τ,
    /// the points the same table gives them (`allocate`), and its bound.
    fn piece_rule(&self, len: f64, tau: f64) -> (usize, f64) {
        let table = self.table.as_ref().unwrap();
        let t = self.turns.map(|v| v * len / tau);
        let mut m = table.gauss_points(t[0]).max(table.interp_points(t[1]));
        if self.turns[2] > 0.0 {
            m = m.max(table.interp_points(t[2]));
        }
        (m, rule_bound(m, t[0], &t[1..]))
    }

    /// The walk laid again on [s_a, τ] from the new state (after a jump; `x` in the kernel's frame at s_a): y(s_a) =
    /// E(s_a)⁻¹∘W x, ‖x(s_a)‖², the allocation as it stands on the piece's own rule (`piece_rule`), the walk over its
    /// nodes (`walk_nodes`), its rests the piece's (`rem_err`). The store is then the piece's: the readings, the jump
    /// time and a later jump's restart take it as they take the step's.
    fn relay(&mut self, inp: &StepIn, sa: f64, x: &[C64], m: usize, rule: f64) {
        let n = inp.n;
        let (ns, npp, kc) = (self.lay.ns, self.lay.npp, inp.gk.len());
        self.wk.fit(ns, npp, kc);
        phases_at(&self.lay, &self.lam, inp, sa, &mut self.wk);
        self.y_at.clear();
        self.y_at.resize(n, C64::ZERO);
        let (l, wk) = (&self.lay, &mut self.wk);
        for (j, &a) in l.perm.iter().enumerate() {
            let b = &inp.blocks[self.block_of[a]];
            let acc = b.iter().fold(C64::ZERO, |s, &p| s.mul_add(self.w[a * n + p], x[p]));
            self.y_at[a] = acc * C64::new(wk.ir[j], wk.ii[j]);
            (wk.yr[j], wk.yi[j]) = (self.y_at[a].re, self.y_at[a].im);
        }
        self.norm0 = state_at(l, &self.v_r, &self.v_i, wk);
        (self.points, self.rule) = (m, rule);
        std::mem::swap(&mut self.y, &mut self.y_at);
        self.walk_nodes(inp, sa, inp.tau);
        std::mem::swap(&mut self.y, &mut self.y_at);
        self.rem_err = self.walk_err;
    }

    /// `restart` with y constant: y = E(s_a)⁻¹∘W x, ‖x(s_a)‖² = ‖V·E(s_a)∘y‖², s_from = s_a, the store from s_a on.
    fn restart_constant(&mut self, inp: &StepIn, sa: f64, x: &[C64]) {
        let n = inp.n;
        // W·x and V·E∘y, two block mat-vecs: the count is this restart's own, not the thread's last one's.
        self.restart_units = 2;
        self.spent += COMPLEX * (2 * self.lay.npp) as f64;
        self.s_from = sa;
        let (ns, npp, kc) = (self.lay.ns, self.lay.npp, inp.gk.len());
        self.wk.fit(ns, npp, kc);
        phases_at(&self.lay, &self.lam, inp, sa, &mut self.wk);
        let (l, wk) = (&self.lay, &mut self.wk);
        for (j, &a) in l.perm.iter().enumerate() {
            let b = &inp.blocks[self.block_of[a]];
            let acc = b.iter().fold(C64::ZERO, |s, &p| s.mul_add(self.w[a * n + p], x[p]));
            self.y[a] = acc * C64::new(wk.ir[j], wk.ii[j]);
            (wk.yr[j], wk.yi[j]) = (self.y[a].re, self.y[a].im);
        }
        self.norm0 = state_at(l, &self.v_r, &self.v_i, wk);
        self.open(inp);
    }

    /// `restart`'s carry of the new state over the store.
    fn carry(&mut self, inp: &StepIn, sa: f64, x: &[C64]) {
        let n = inp.n;
        let (ns, npp) = (self.lay.ns, self.lay.npp);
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
        self.norm0 = wk.xr[..ns].iter().zip(&wk.xi[..ns]).map(|(a, b)| a * a + b * b).sum();
        let inv0 = 1.0 / self.norm0.sqrt();
        self.seen.reset(n);
        self.prev.clear();
        self.prev.resize(ns, C64::ZERO);
        seen_node(&mut self.seen, &mut self.prev, l, (&wk.ya_r, &wk.ya_i), (&wk.er, &wk.ei), self.norm0, inv0, &self.colsum, true);
        // the partial gap [s_k, s_a]: Ω₁ = M(s_a) − M(s_k) (with the small entries' series), A(s_a)
        if self.has_coupling {
            let mk = &self.node_m[k * 2 * npp..(k + 1) * 2 * npp];
            outer::<false>(l, &wk.ir, &wk.ii, &wk.er, &wk.ei, &mut wk.rot_r, &mut wk.rot_i);
            pma(npp, &self.walked, &wk.hr, &wk.hi, (&self.gp_re, &self.gp_im), Some((&self.ga_re, &self.ga_im)), (&wk.rot_r, &wk.rot_i), (&mut wk.mc_r, &mut wk.mc_i), (&mut wk.ap_r, &mut wk.ap_i), Some((mk.split_at(npp), (&mut wk.ks_r, &mut wk.ks_i))));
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
        // the pairs on the nodes: the walk's (`keep`); the account is the new state's (`restart`)
        let (mut rest, mut prev) = (0.0f64, 0.0f64);
        let gom = |i: usize| pairs_at(&self.gap_om, i, npp);
        let gaa = |i: usize| pairs_at(&self.gap_a, i, npp);
        let store = StoreAt { l, keep: &self.keep, ns, node_e: &self.node_e, v_r: &self.v_r, v_i: &self.v_i, gauss_of: &self.gauss_of, norm0: self.norm0 };
        let ad = &mut self.ad;
        // forward from s_a, the rests summed from s_a
        wk.yr.copy_from_slice(&wk.ya_r);
        wk.yi.copy_from_slice(&wk.ya_i);
        ad.acc_r.fill(0.0);
        ad.acc_i.fill(0.0);
        if k + 1 < nodes {
            if self.has_coupling {
                let (g_r, g_i) = gom(k + 1);
                difference(&g_r[..npp], &wk.ks_r[..npp], &mut wk.om_r[..npp]);
                difference(&g_i[..npp], &wk.ks_i[..npp], &mut wk.om_i[..npp]);
                let (b_r, b_i) = gaa(k + 1);
                advance(l, &mut wk.yr, &mut wk.yi, (&wk.om_r, &wk.om_i), 1.0, Some((&wk.ap_r, &wk.ap_i, b_r, b_i, self.node_s[k + 1] - sa)), true, ad);
            }
            let nrm = store.at(k + 1, wk, &mut self.node_y, &mut self.node_ln, &mut self.g_rho, &mut self.g_nrm);
            if self.has_coupling {
                prev = node_rest(l, wk, nrm, ad, false);
                rest = rest.max(prev);
            }
            seen_node(&mut self.seen, &mut self.prev, l, (&wk.yr, &wk.yi), (&wk.er, &wk.ei), nrm, inv0, &self.colsum, false);
            for i in k + 2..nodes {
                if self.has_coupling {
                    let ((a_r, a_i), (b_r, b_i)) = (gaa(i - 1), gaa(i));
                    advance(l, &mut wk.yr, &mut wk.yi, gom(i), 1.0, Some((a_r, a_i, b_r, b_i, self.node_s[i] - self.node_s[i - 1])), true, ad);
                }
                let nrm = store.at(i, wk, &mut self.node_y, &mut self.node_ln, &mut self.g_rho, &mut self.g_nrm);
                if self.has_coupling {
                    // the node's rest, and a dense reading's inside the gap before it (`TAYLOR`)
                    let (r, o2) = node_rests(l, wk, nrm, ad);
                    rest = rest.max(r).max(prev + o2);
                    prev = r;
                }
                seen_node(&mut self.seen, &mut self.prev, l, (&wk.yr, &wk.yi), (&wk.er, &wk.ei), nrm, inv0, &self.colsum, false);
            }
        }
        // back from s_a, its own sum
        wk.yr.copy_from_slice(&wk.ya_r);
        wk.yi.copy_from_slice(&wk.ya_i);
        ad.acc_r.fill(0.0);
        ad.acc_i.fill(0.0);
        if self.has_coupling {
            let (a_r, a_i) = gaa(k);
            advance(l, &mut wk.yr, &mut wk.yi, (&wk.ks_r, &wk.ks_i), -1.0, Some((a_r, a_i, &wk.ap_r, &wk.ap_i, sa - self.node_s[k])), true, ad);
        }
        let nrm = store.at(k, wk, &mut self.node_y, &mut self.node_ln, &mut self.g_rho, &mut self.g_nrm);
        if self.has_coupling {
            let r = node_rest(l, wk, nrm, ad, false);
            rest = rest.max(r);
            // a dense reading after s_a starts at node k: its rest and the whole gap's second Magnus term on the new
            // state there (`TAYLOR`)
            if k + 1 < nodes {
                let h = self.node_s[k + 1] - self.node_s[k];
                second_term(l, gaa(k), gaa(k + 1), h * h / 12.0, &wk.yr, &wk.yi, ad);
                rest = rest.max(r + node_rest(l, wk, nrm, ad, true));
            }
        }
        for i in (1..=k).rev() {
            if self.has_coupling {
                let ((a_r, a_i), (b_r, b_i)) = (gaa(i - 1), gaa(i));
                advance(l, &mut wk.yr, &mut wk.yi, gom(i), -1.0, Some((a_r, a_i, b_r, b_i, self.node_s[i] - self.node_s[i - 1])), true, ad);
            }
            let nrm = store.at(i - 1, wk, &mut self.node_y, &mut self.node_ln, &mut self.g_rho, &mut self.g_nrm);
            if self.has_coupling {
                rest = rest.max(node_rest(l, wk, nrm, ad, false));
            }
        }
        self.rem_err = rest;
        self.law = *self.node_ln.last().unwrap();
    }
}

/// Σ_i c_i·ρ̂_i on every pair place (ρ̂_i the Gauss node i's pairs in `rho`, real parts then imaginary, 2·npp
/// apiece) into `out`: four registers of places at a time held over all the nodes (`node_sums_k`), the nodes in
/// their order for each place.
fn node_sums(rho: &[f64], npp: usize, c_r: &[f64], c_i: &[f64], out_r: &mut [f64], out_i: &mut [f64]) {
    let mut q = 0;
    while q + 4 * LANES <= npp {
        node_sums_k::<4>(rho, npp, q, c_r, c_i, out_r, out_i);
        q += 4 * LANES;
    }
    while q < npp {
        node_sums_k::<1>(rho, npp, q, c_r, c_i, out_r, out_i);
        q += LANES;
    }
}

#[inline(always)]
fn node_sums_k<const K: usize>(rho: &[f64], npp: usize, q0: usize, c_r: &[f64], c_i: &[f64], out_r: &mut [f64], out_i: &mut [f64]) {
    let (mut ar, mut ai) = ([F4::zero(); K], [F4::zero(); K]);
    for (i, (&cr, &ci)) in c_r.iter().zip(c_i).enumerate() {
        let (cr, ci) = (F4::splat(cr), F4::splat(ci));
        let base = i * 2 * npp + q0;
        for k in 0..K {
            let (r_r, r_i) = (F4::load(rho, base + k * LANES), F4::load(rho, base + npp + k * LANES));
            ar[k] = ci.fnma(r_i, cr.fma(r_r, ar[k]));
            ai[k] = ci.fma(r_r, cr.fma(r_i, ai[k]));
        }
    }
    for k in 0..K {
        ar[k].store(out_r, q0 + k * LANES);
        ai[k].store(out_i, q0 + k * LANES);
    }
}

/// What `restart` writes at a node: y, ln N/N(s_a), and on a Gauss node ρ̂ and ‖x‖² (`gauss_node`); it returns
/// ‖x‖² there.
struct StoreAt<'a> {
    l: &'a Lay,
    keep: &'a [f64],
    ns: usize,
    node_e: &'a [f64],
    v_r: &'a [f64],
    v_i: &'a [f64],
    gauss_of: &'a [usize],
    norm0: f64,
}

impl StoreAt<'_> {
    fn at(&self, i: usize, wk: &mut Work, node_y: &mut [f64], node_ln: &mut [f64], g_rho: &mut [f64], g_nrm: &mut [f64]) -> f64 {
        let ns = self.ns;
        wk.er[..ns].copy_from_slice(&self.node_e[i * 2 * ns..i * 2 * ns + ns]);
        wk.ei[..ns].copy_from_slice(&self.node_e[i * 2 * ns + ns..(i + 1) * 2 * ns]);
        let nrm = state_at(self.l, self.v_r, self.v_i, wk);
        node_y[i * 2 * ns..i * 2 * ns + ns].copy_from_slice(&wk.yr[..ns]);
        node_y[i * 2 * ns + ns..(i + 1) * 2 * ns].copy_from_slice(&wk.yi[..ns]);
        node_ln[i] = (nrm / self.norm0).ln();
        let gi = self.gauss_of[i];
        if gi != usize::MAX {
            gauss_node(self.l, wk, self.keep, nrm, gi, g_rho, g_nrm);
        }
        nrm
    }
}

impl Kernel {
    /// The sums over the piece [s_a, s_e] from the store's Gauss nodes and its kick (`kick`): the pairs on the nodes
    /// by the Lagrange weights' integrals W_i(u_e) − W_i(u_a), W_i(u) = (τ/2)·w_i Σ_{l<m} ((2l + 1)/2)·P_l(t_i)·
    /// ∫_{−1}^{u} P_l, u = 2s/τ − 1 (the whole step: the Gauss weights); a kick entry off them by the same
    /// interpolation of its pair's envelope g against its own phase, Ŝ = (τ/2)e^{−iϖτ/2}·P_k·Σ_l c_l·q_l, c the
    /// envelope's Legendre coefficients (`envelope_coefficients`), q_l = ∫_{u_a}^{u_e} P_l e^{iκt} (`filon_moments`),
    /// κ = −ϖτ/2 -- or, with fewer pairs than frequencies on the piece, the same sum in the piece's own basis,
    /// h·e^{iκc}·Σ_j d_j·∫_{−1}^{1} P_j e^{iκhx}, d the coefficients taken to the piece (`to_piece`, `bessel_factors`).
    /// With y constant (`on_piece`) the piece's own rule is laid on it first, the state closed form at its nodes, and the
    /// account is the piece's (`settle`, the allocation widened where it does not fit b).
    pub fn sums_on(&mut self, inp: &StepIn, sa: f64, se: f64) {
        if self.on_piece {
            let mut floor = f64::NEG_INFINITY;
            loop {
                self.points = self.piece_points(0.5 * (se - sa));
                self.walk_nodes(inp, sa, se);
                if self.settle(inp, se - sa, &mut floor) {
                    break;
                }
                self.allocate(inp, floor);
            }
        }
        let n = inp.n;
        let nn = n * n;
        let npp = self.lay.npp;
        let slots = inp.grads.len();
        let m = self.points;
        let (s0, s1) = self.span;
        let (len, half) = (s1 - s0, 0.5 * (s1 - s0));
        let (ua, ue) = (2.0 * (sa - s0) / len - 1.0, 2.0 * (se - s0) / len - 1.0);
        let whole = sa == s0 && se == s1;
        fit(&mut self.wpart, m);
        if whole {
            // the whole span: ∫_{−1}^{1} P_l = 2δ_l0, the Gauss weights themselves
            for (w, gw) in self.wpart.iter_mut().zip(&self.g_w[..m]) {
                *w = half * gw;
            }
        } else {
            // W_i = (τ/2)·w_i Σ_l ((2l + 1)/2)·P_l(t_i)·(I_l(u_e) − I_l(u_a)), degree by degree over the nodes
            legendre_integrals(ua, m, &mut self.pl, &mut self.il_a);
            legendre_integrals(ue, m, &mut self.pl, &mut self.il_e);
            for l in 0..m {
                self.il_e[l] -= self.il_a[l];
            }
            lagrange_sums(&self.g_t[..m], &self.g_w[..m], &self.il_e, &mut self.lrow, &mut self.wpart);
            for w in self.wpart.iter_mut() {
                *w *= half;
            }
        }
        // the norm entries carried to first order (`account`): at each node 1/N_s = 1/(N − N_f), N_f/N = Σ Re(M_ab·ρ̂_ab*)
        // over them, the sums on 1/N_s (`fac`)
        self.fac.clear();
        for i in 0..m {
            let (rr, ri) = (&self.g_rho[i * 2 * npp..i * 2 * npp + npp], &self.g_rho[i * 2 * npp + npp..(i + 1) * 2 * npp]);
            let mut phi = 0.0;
            for &e in &self.carried {
                let q = self.lay.pidx[e];
                phi += self.mab[e].re * rr[q] + self.mab[e].im * ri[q];
            }
            self.fac.push(1.0 / (1.0 - phi));
        }
        // the slots with an entry on the nodes (their node sums), and those with one in the kick at all
        self.slot_on.clear();
        self.slot_on.resize(slots, false);
        for fr in self.kfreq.chunks_exact(slots) {
            for (on, w) in self.slot_on.iter_mut().zip(fr) {
                *on |= w.abs() <= self.cap;
            }
        }
        self.slot_live.clear();
        self.slot_live.extend_from_slice(&self.slot_on);
        for (o, &d) in self.koff.iter().zip(&self.kdrop) {
            if !d {
                self.slot_live[o.1] = true;
            }
        }
        if !self.carried.is_empty() {
            self.slot_live[0] = true;
        }
        fit(&mut self.sp_r, slots * npp);
        fit(&mut self.sp_i, slots * npp);
        for si in 0..slots {
            if !self.slot_on[si] {
                continue;
            }
            self.cw_r.clear();
            self.cw_i.clear();
            for i in 0..m {
                let c = self.g_hk[i * slots + si].scale(self.wpart[i] * self.fac[i]);
                self.cw_r.push(c.re);
                self.cw_i.push(c.im);
            }
            let (out_r, out_i) = (&mut self.sp_r[si * npp..(si + 1) * npp], &mut self.sp_i[si * npp..(si + 1) * npp]);
            node_sums(&self.g_rho, npp, &self.cw_r, &self.cw_i, out_r, out_i);
        }
        self.sums.clear();
        self.sums.resize(slots * nn, C64::ZERO);
        for si in 0..slots {
            if !self.slot_on[si] {
                continue;
            }
            for (e, &(a, b)) in self.pairs.iter().enumerate() {
                let q = si * npp + self.lay.pidx[e];
                self.sums[si * nn + a * n + b] = C64::new(self.sp_r[q], self.sp_i[q]);
            }
        }
        // the kick entries off the nodes: their node sums out; those in the kick by Filon at their own frequency
        // ϖ = Re(λ_a − λ_b) + ν_k on the pair's envelope, the slot's phase P_k a constant (nothing more where every
        // such entry left the kick)
        let nfp = self.filon.len();
        self.fneed.clear();
        self.fneed.resize(nfp, false);
        for (&(fi, k, _), &d) in self.koff.iter().zip(&self.kdrop) {
            let (a, b) = self.filon[fi];
            self.sums[k * nn + a * n + b] = C64::ZERO;
            if !d {
                self.fneed[fi] = true;
            }
        }
        if self.fneed.iter().any(|&x| x) {
            // the envelopes' coefficients, an opposite pair's conjugated
            self.fown.clear();
            self.fown.extend((0..nfp).map(|fi| self.fneed[fi] && (self.filon_opp[fi] == usize::MAX || !self.fneed[self.filon_opp[fi]])));
            // the envelopes g_i = z_a z_b*/‖x‖² = y_a y_b*·|E_a||E_b|/‖x‖² on the Gauss nodes, of the pairs made here
            let ns = self.lay.ns;
            self.env.clear();
            self.env.resize(nfp * m, C64::ZERO);
            for gi in 0..m {
                let i = self.gnode[gi];
                let (y, e) = (&self.node_y[i * 2 * ns..(i + 1) * 2 * ns], &self.node_e[i * 2 * ns..(i + 1) * 2 * ns]);
                let inv = 1.0 / self.g_nrm[gi];
                for (fi, &(la, lb)) in self.filon_loc.iter().enumerate() {
                    if self.fown[fi] {
                        let ea = (e[la] * e[la] + e[ns + la] * e[ns + la]).sqrt();
                        let eb = (e[lb] * e[lb] + e[ns + lb] * e[ns + lb]).sqrt();
                        self.env[fi * m + gi] = C64::new(y[la], y[ns + la]) * C64::new(y[lb], -y[ns + lb]) * (ea * eb * inv);
                    }
                }
            }
            envelope_coefficients(&self.g_t[..m], &self.g_w[..m], &self.fac, &self.env, &self.fown, &mut self.lrow, &mut self.fc);
            let own = self.fown.iter().filter(|&&o| o).count();
            // the frequencies on the piece, a frequency and its opposite one (conjugate moments)
            self.fcache.clear();
            for (&(_, _, ke), &d) in self.koff.iter().zip(&self.kdrop) {
                let om = self.kfreq[ke];
                if !d && !self.fcache.iter().any(|q| q.0 == om || q.0 == -om) {
                    self.fcache.push((om, 0));
                }
            }
            let (c, h) = (0.5 * (ue + ua), 0.5 * (ue - ua));
            // moments per frequency (m²/2 each), or the coefficients per pair taken to the piece (m²/2 each)
            let per_pair = whole || own < self.fcache.len();
            if !whole {
                shifted_legendre(c, h, m, &mut self.shift);
            }
            if per_pair && !whole {
                self.fd.clear();
                self.fd.resize(nfp * m, C64::ZERO);
                for fi in 0..nfp {
                    if self.fown[fi] {
                        to_piece(&self.shift, &self.fc[fi * m..(fi + 1) * m], &mut self.fd[fi * m..(fi + 1) * m]);
                    }
                }
                std::mem::swap(&mut self.fc, &mut self.fd);
            }
            for fi in 0..nfp {
                let o = self.filon_opp[fi];
                if self.fneed[fi] && !self.fown[fi] {
                    for l in 0..m {
                        self.fc[fi * m + l] = self.fc[o * m + l].conj();
                    }
                }
            }
            self.pw.clear();
            for f in 0..self.fcache.len() {
                let kappa = -self.fcache[f].0 * half;
                self.fcache[f].1 = self.pw.len();
                if per_pair {
                    bessel_factors(kappa, h, m, &mut self.bes, &mut self.bc);
                    self.pw.extend_from_slice(&self.bc);
                } else {
                    filon_moments(kappa, c, h, m, &self.shift, &mut self.bes, &mut self.bc, &mut self.q);
                    self.pw.extend_from_slice(&self.q);
                }
            }
            for (&(fi, k, ke), &d) in self.koff.iter().zip(&self.kdrop) {
                if d {
                    continue;
                }
                let (a, b) = self.filon[fi];
                let om = self.kfreq[ke];
                let &(w, at) = self.fcache.iter().find(|q| q.0 == om || q.0 == -om).unwrap();
                let conj = w != om;
                let mut acc = C64::ZERO;
                for (v, cl) in self.pw[at..at + m].iter().zip(&self.fc[fi * m..(fi + 1) * m]) {
                    acc = acc.mul_add(if conj { v.conj() } else { *v }, *cl);
                }
                if per_pair {
                    acc = acc * C64::cis(-om * half * c).scale(h);
                }
                let ph = if k == 0 { C64::ONE } else { inp.gk[k - 1].2 };
                self.sums[k * nn + a * n + b] += C64::cis(-om * (s0 + half)).scale(half) * acc * ph;
            }
        }
        // each carried norm entry's resonant term with its own pair (slot 0, unless that kick entry left the kick):
        // Ŝ_ab −= M_ab ∫ |z_a|²|z_b|²/N_s², on the nodes (the frequencies cancel)
        for &e in &self.carried {
            let (a, b) = self.pairs[e];
            if self.koff.iter().zip(&self.kdrop).any(|(o, &d)| d && o.2 == e * slots) {
                continue;
            }
            let (qa, qb) = (self.lay.pair(self.block_of[a], a, a), self.lay.pair(self.block_of[b], b, b));
            let mut r = 0.0;
            for i in 0..m {
                let rr = &self.g_rho[i * 2 * npp..i * 2 * npp + npp];
                r += self.wpart[i] * self.fac[i] * self.fac[i] * rr[qa] * rr[qb];
            }
            self.sums[a * n + b] -= self.mab[e].scale(r);
        }
        self.kick_from_sums(inp, slots);
    }

    /// The kick on the sums as they stand: −Re tr(∂G_k V Ŝ_k V†) = −Re Σ_ab (V†∂G_kV)_ba·Ŝ_k,ab per slot and axis, the
    /// forms stored by `terms` (`fk`); the slots with no entry in the kick skipped.
    fn kick_from_sums(&mut self, inp: &StepIn, slots: usize) {
        let n = inp.n;
        let nn = n * n;
        let np = self.pairs.len();
        self.kick = [0.0; 3];
        for si in 0..slots {
            if !self.slot_live[si] {
                continue;
            }
            let sm = &self.sums[si * nn..(si + 1) * nn];
            for i in 0..3 {
                let f = &self.fk[(si * 3 + i) * np..(si * 3 + i + 1) * np];
                let mut acc = 0.0;
                for (fe, &(a, b)) in f.iter().zip(&self.pairs) {
                    acc += (*fe * sm[a * n + b]).re;
                }
                self.kick[i] -= acc;
            }
        }
    }
}

#[cfg(test)]
mod tests;
