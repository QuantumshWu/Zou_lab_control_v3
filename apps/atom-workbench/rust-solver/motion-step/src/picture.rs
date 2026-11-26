//! The internal state's propagation B (spec `14_step.md` §2; owner of "内态传播、跟随与跳步" and of the judgement
//! "一步跟随还是跳步" (`route`), `20_ownership.md` §1–§2).
//!
//! - The position rests at r_h; the internal state walks the straight path r_h + v(t − t_m), the path's phase exact.
//!   In the Doppler frame ψ_s = e^{iK_s·v(t − t_m)}·x_s (ψ the state in the node's frame, `motion_model::Node`), x
//!   evolving under Ĥ(t): the rest generator gains the diagonal K_s·v, a slot of beat Ω_k and wave vector K_k turns at
//!   e^{−iΩ_k t}·e^{iK_k·v(t − t_m)} (the time-phase convention of the crates: a slot's Ĝ_k·e^{−iΩ_k t}).
//! - **Decomposition**: Ĥ(s) = Ĥ₀ + D(s), Ĥ₀ the step middle node's rest group with the Doppler diagonal, D(s) the
//!   change along the path and the model's exact tones, written as terms (C + sA + s²B)·e^{−iΩ t_m}·e^{−iν τ s},
//!   ν = Ω − K·v, s ∈ [−½, ½] the step fraction.
//! - **Ĥ₀ exactly**: the block decomposition (`motion_core::eig_blocks_in` about each block's centre, on the thread's
//!   workspace); in the eigenbasis z = W x phases and decays
//!   are factors.
//! - **D in the interaction picture**: Magnus's first term over a hop [a, u], its elements' rotation integrated exactly
//!   (`moments`: polynomial times exponential in closed form), exp(Ω̃) applied by `motion_core::expmv`. The skips run
//!   between the nodes (−½, 0, ½) and restart at a jump on the same decomposition.
//! - **Dense output** (spec §2; PLAN_FINAL l.284; prototype impl-t spectral.rs l.125–134; judgement round 14): a skip
//!   over [a, b] hops twice, from a to its middle and to b; the interaction picture's coordinate m is taken at the
//!   three stops with its true rate ṁ = (D̃(u) − i·shift)m there, and between them as the quintic Hermite of those six,
//!   so that a state at any u is x = V·(e^{−iτΛ(u − a)} ⊙ (1 + X(u))m(u)): n exponentials and two n² products. The
//!   followed elements are not hopped: their first order is the dressing X(u), each element's exact antiderivative
//!   e^{zt}(c/z − c′/z² + c″/z³) of its c(t)e^{zt} (its phase from the states' own, no exponential of its own), their
//!   second order the shift, so m holds only the hopped entries' slow change (the prototype's R(1 + X(u))e^{−iΛ(u −
//!   u₀)}m(u); m(a) = (1 + X(a))⁻¹z(a), one factorization a skip). The quintic errs by at most
//!   (4/27)/720·h⁶·|m⁽⁶⁾|, h the stops' spacing (spec §2 "插值余项按元素记账", judgement round 16): the hopped part
//!   split into single terms c_{e,j}t^j e^{z_e t} of amplitude a = τ|e_j|w^j e^{max(Re z, 0)w} and rate ρ = |z_e| + j/w
//!   (|(t^j e^{zt})⁽ᵏ⁾| ≤ w^j(|z| + j/w)^k e^{Re z·t}); m′ = Am is majorised by y′ = a(t)y, y⁽⁶⁾ = Σ_π Π_B a^{(|B|−1)}
//!   over the partitions of {1…6} (Faà di Bruno), and each product given to its fastest single term bounds the rest by
//!   D (every candidate's largest row, independent of the routes), so |m⁽⁶⁾| ≤ max_row Σ_e a_e·P(ρ_e, D), P(ρ, D) =
//!   Σ_k k·S(6, k)ρ^{6−k}D^{k−1}: a sum over the elements, q_e = (4/27)/720·h⁶·Σ_j a_{e,j}P(ρ_{e,j}, D).
//! - **Booking** (judgement round 16): each element books its route's total -- the skip's Magnus remainder and q_e,
//!   or the follow's remainder and its shift's q (a diagonal single term of rate 0) --, a row the sum, the skip the
//!   largest row: `Skip::bound`, booked by the step into its deviation over the skip's width. Both totals are
//!   continuous in the element's parameters, so the smaller is, and the booking with it.
//! - **Follow or skip**, per element (p, q, term) by cost: following adds the element's secular second order
//!   d_pq·d′_qp/β_pq (β = λ_p − λ_q − ν, d′ the opposite beat's element), the eigenvector of the generator along the
//!   path to the order the skip misses; skipping leaves Magnus's second term and its quintic. `route` compares the two
//!   totals: skip |d|²h·min(h/2, 1/|β|) + q_e, follow (|d|/|β|)² + (|Δd|/|β|)² ((k·v·h·V/ω)², Δd the envelope's
//!   change over the skip) + its shift's q. No fixed number.
//! - **Order**: three nodes are Simpson; a skip leaves Magnus's second term; a followed pair (k·v·h·V/ω)². The global
//!   order is the splitting's second.
//!
//! # Where the step is refused
//! (AUDIT2_FINAL D1; the prototype's `Refusal::Radius` and `Refusal::Growth`, impl-t-angle spectral.rs l.163–200.)
//! Each series is taken only within its radius, and a skip neither series converges on is refused, the step halved
//! (`StepError::Refused`):
//! - the following converges where r = |X| < 1 on the element, r its antiderivative's modulus at the skip's two ends;
//! - the hops' Magnus series converges where ∫‖Ã‖ dt < π (Moan and Niesen): per element its hop ∫|c(t)|e^{|Re z|t}dt,
//!   a pair the geometric mean of its two members' (the balanced pair's 2-norm), and the whole hopped operator -- its
//!   moduli bounded entrywise by the hopped elements' and the followed shift's -- by Collatz and Wielandt's bound of
//!   its 2-norm (`norm2_bound`, √(‖·‖₁‖·‖_∞) first);
//! - both converge: the totals compare (`route`); one: that one; neither: refused;
//! - **growth**: a dissipative flow contracts, so the propagation's norm at the stops past the launch (the middle and
//!   the end) above the launch's beyond its rounding through the eigenbasis, 2γ_{2n}·‖V‖₁‖W‖₁, is the propagation's
//!   error, not the flow's: refused.

use motion_core::units::{rounding, UNIT_ROUNDOFF};
use motion_core::{expmv, Mat, Work, C64, COMPLEX, ELEMENTARY, MOVED};
use motion_core::{eig_blocks_in, EigOptions, EigScratch};
use std::cell::RefCell;

thread_local! {
    /// The block decomposition's workspace, kept by the thread from step to step (`eig_blocks_in`).
    static EIG_SCRATCH: RefCell<EigScratch> = RefCell::new(EigScratch::new());
}

/// One element's way through a skip (spec §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Follow the change: the element's secular second order added (the generator's eigenvectors along the path).
    Follow,
    /// The interaction picture's skip (Magnus's first term) alone.
    Skip,
}

/// The two ways' remaining error terms for one element (the input of `route`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RouteEntry {
    /// The error following leaves, (|d|/|β|)² + (|Δd|/|β|)².
    pub follow: f64,
    /// The error skipping leaves, Magnus's second term |d|²h·min(h/2, 1/|β|).
    pub skip: f64,
}

/// The route of one element (spec §2; judgement "一步跟随还是跳步"). Guarantee: Follow iff its remaining error is no
/// more than the skip's; no fixed number. Work: 1.
pub(crate) fn route(entry: &RouteEntry) -> Route {
    if entry.follow <= entry.skip {
        Route::Follow
    } else {
        Route::Skip
    }
}

/// The two remaining errors of an element: envelope d (rad/µs) at the skip's middle, its change Δd over the skip,
/// the skip's length h (µs) and the rotation β (rad/µs, complex modulus). Work: 8.
pub(crate) fn route_entry(d: f64, change: f64, h: f64, beta: f64) -> RouteEntry {
    let skip = d * d * h * if beta > 0.0 { (0.5 * h).min(1.0 / beta) } else { 0.5 * h };
    let follow = if beta > 0.0 { (d / beta).powi(2) + (change / beta).powi(2) } else { f64::INFINITY };
    RouteEntry { follow, skip }
}

/// One term of D: (c₀ + c₁s + c₂s²)·e^{−iΩ t_m}·e^{−iντs} (spec §2).
#[derive(Clone, Debug)]
pub(crate) struct Term {
    /// The polynomial's coefficients (rad/µs, n × n each); none where zero.
    pub coefficients: [Option<Mat>; 3],
    /// e^{−iΩ t_m}, the beat's phase at the step's middle.
    pub phase: C64,
    /// ν = Ω − K·v (rad/µs), the rate in the step fraction's frame.
    pub nu: f64,
    /// The term of the opposite beat (−ν), the partner of a followed element's second order.
    pub partner: Option<usize>,
}

/// The integrals M_j(z, w) = ∫₀^w u^j e^{zu} du, j = 0, 1, 2 (spec §2, "元素转动的积分精确"): the series
/// Σ_n z^n w^{n+j+1}/(n!(n + j + 1)) to round-off where |zw| ≤ 1, else the closed recursion M₀ = (e^{zw} − 1)/z,
/// M_j = (w^j e^{zw} − j M_{j−1})/z, whose rounding grows by at most j!/|zw|^j ≤ 2 there. Work: about 3 `COMPLEX`
/// per series term, or `ELEMENTARY` + 6 `COMPLEX`.
pub(crate) fn moments(z: C64, w: f64) -> ([C64; 3], f64) {
    let zw = C64::new(z.re * w, z.im * w);
    if zw.abs() <= 1.0 {
        let mut out = [C64::ZERO; 3];
        let mut work = 0.0;
        for (j, m) in out.iter_mut().enumerate() {
            // term_n = (zw)^n/n!·w^{j+1}/(n + j + 1).
            let scale = w.powi(j as i32 + 1);
            let (mut power, mut n) = (C64::ONE, 0usize);
            loop {
                let term = power.scale(scale / (n + j + 1) as f64);
                *m += term;
                work += 3.0 * COMPLEX;
                n += 1;
                power = (power * zw).scale(1.0 / n as f64);
                if power.abs() * scale <= UNIT_ROUNDOFF * m.abs() {
                    break;
                }
            }
        }
        (out, work)
    } else {
        let e = zw.exp();
        let m0 = (e - C64::ONE) / z;
        let m1 = (e.scale(w) - m0) / z;
        let m2 = (e.scale(w * w) - m1.scale(2.0)) / z;
        ([m0, m1, m2], ELEMENTARY + 6.0 * COMPLEX)
    }
}

/// One step's propagator of x: Ĥ₀'s block decomposition with D's interaction-picture terms (spec §2).
#[derive(Clone, Debug)]
pub(crate) struct Picture {
    /// The step's length (µs).
    pub tau: f64,
    /// n.
    pub n: usize,
    /// Ĥ₀'s eigenvalues λ (rad/µs).
    pub lambda: Vec<C64>,
    /// V (columns the right eigenvectors) and W = V⁻¹, block-diagonal, n × n.
    pub right: Mat,
    /// Per state its block's states, ascending: V's nonzero columns of its row (V·z by them, the dense order's bits).
    members: Vec<Vec<usize>>,
    pub left: Mat,
    /// D's terms, their coefficients in the eigenbasis W·c·V.
    pub terms: Vec<Term>,
    /// ‖V‖₁·‖W‖₁: a state's norm through the eigenbasis rounds within γ times it (the growth refusal's allowance).
    pub condition: f64,
}

/// A skip's start: its start a, the state z = W·x at a and the routes' secular second order per state; where the
/// picture has terms, the dense output's three stops (module documentation).
#[derive(Clone, Debug)]
pub(crate) struct Skip {
    pub a: f64,
    pub z: Vec<C64>,
    /// Per state the followed elements' second order Σ d_pq d′_qp/β_pq (rad/µs).
    pub shift: Vec<C64>,
    /// The stops' quintic, none where the picture has no term (m is z throughout).
    pub stops: Option<Stops>,
    /// Per (term, p, q), term·n² + p·n + q, whether the element is followed (not hopped).
    pub follow: Vec<bool>,
    /// The followed elements' dressing (module documentation).
    pub followed: Vec<Followed>,
    /// The routes' booked error relative to m (module documentation, "Booking"); zero without terms.
    pub bound: f64,
}

/// A followed element (p, q) of a term: its rate c(t)e^{zt} in m's equation, c = −iτ·e^{−iΩt_m}e^{−iντa}·(e₀ + e₁t +
/// e₂t²), z = iτβ_pq, t = s − a; ν its term's beat.
#[derive(Clone, Debug)]
pub(crate) struct Followed {
    pub p: usize,
    pub q: usize,
    /// g's coefficients in t, g(t) = g₀ + g₁t + g₂t² (`Followed::new`).
    pub g: [C64; 3],
    pub nu: f64,
}

impl Followed {
    /// The element (p, q) of beat ν whose c(t) = c₀ + c₁t + c₂t² turns at e^{zt}: X_pq(t) = g(t)·e^{zt} with
    /// g = c(t)/z − c′(t)/z² + c″/z³, the exact antiderivative's polynomial part, its coefficients made once a skip
    /// (g₀ = c₀/z − c₁/z² + 2c₂/z³, g₁ = c₁/z − 2c₂/z², g₂ = c₂/z; AUDIT2_FINAL E13: the prototype's coefficients a
    /// segment, not the divisions at every point). Work: one division and 8 products.
    fn new(p: usize, q: usize, c: [C64; 3], z: C64, nu: f64) -> Followed {
        let w = C64::ONE / z;
        let g2 = c[2] * w;
        let g1 = (c[1] - g2.scale(2.0)) * w;
        let g0 = (c[0] - g1) * w;
        Followed { p, q, g: [g0, g1, g2], nu }
    }

    /// g(t) (`new`). Work: two products.
    fn g(&self, t: f64) -> C64 {
        self.g[0] + (self.g[1] + self.g[2].scale(t)).scale(t)
    }
}

/// A bound of the 2-norm of the nonnegative n × n matrix M (row-major), read against `limit`: first √(‖M‖₁‖M‖_∞),
/// returned where it is below the limit; else Collatz and Wielandt's square root of max_i (MᵀMv)_i/v_i at the power
/// iterates of MᵀM from v = 1, kept while it falls by more than its rounding (it holds at every iterate). Work: 2n²,
/// and 4n² a round of the iterates.
fn norm2_bound(m: &[f64], n: usize, limit: f64) -> (f64, f64) {
    let rows = (0..n).map(|a| m[a * n..(a + 1) * n].iter().sum::<f64>()).fold(0.0_f64, f64::max);
    let cols = (0..n).map(|b| (0..n).map(|a| m[a * n + b]).sum::<f64>()).fold(0.0_f64, f64::max);
    let first = (rows * cols).sqrt();
    if first < limit {
        return (first, (2 * n * n) as f64);
    }
    let mut v = vec![1.0_f64; n];
    let (mut w, mut u) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    let mut best = f64::INFINITY;
    let mut work = (2 * n * n) as f64;
    for _ in 0..4 * n.max(2) {
        for a in 0..n {
            w[a] = (0..n).map(|b| m[a * n + b] * v[b]).sum();
        }
        for b in 0..n {
            u[b] = (0..n).map(|a| m[a * n + b] * w[a]).sum();
        }
        work += (4 * n * n) as f64;
        let bound = (0..n).fold(0.0_f64, |most, i| most.max(if v[i] > 0.0 { u[i] / v[i] } else if u[i] > 0.0 { f64::INFINITY } else { 0.0 }));
        let top = u.iter().copied().fold(0.0_f64, f64::max);
        if !(bound < best * (1.0 - rounding(2 * n))) || !(top > 0.0) {
            best = best.min(bound);
            break;
        }
        best = bound;
        for i in 0..n {
            v[i] = u[i] / top;
        }
    }
    (best.sqrt().min(first), work)
}

/// P(ρ, D) = Σ_{k=1}^{6} k·S(6, k)·ρ^{6−k}·D^{k−1} (spec §2 "插值余项按元素记账"): the sixth derivative's share of a
/// single term of rate ρ when every factor of a Faà di Bruno product is given to its fastest single term, D the
/// largest row of every amplitude; S the Stirling numbers of the second kind.
fn remainder_polynomial(rate: f64, big_d: f64) -> f64 {
    const S6: [f64; 6] = [1.0, 31.0, 90.0, 65.0, 15.0, 1.0];
    (1..=6).map(|k| k as f64 * S6[k - 1] * rate.powi(6 - k as i32) * big_d.powi(k as i32 - 1)).sum()
}

/// The dense output's stops of a skip: their offsets 0, h, 2h from a (step fractions), m at each (the hops' values),
/// and per component the Hermite interpolant's Newton coefficients on the nodes 0, 0, h, h, 2h, 2h.
#[derive(Clone, Debug)]
pub(crate) struct Stops {
    pub h: f64,
    pub m: [Vec<C64>; 3],
    pub coefficients: Vec<[C64; 6]>,
}

impl Picture {
    /// The picture of Ĥ₀ on its blocks and D's terms (spec §2). Precondition: Ĥ₀ n × n with no element between the
    /// blocks; every term's coefficients n × n, with no element between the blocks. Each block is decomposed about its
    /// own centre c_b, the mean of its diagonal's real parts (a real shift moves no eigenvector), and c_b is added back
    /// to its values: the QR's deflation and the eigenpairs' residual then stand at the round-off of the block's own
    /// spread, not of the frame's offset (the prototype's traceless Ĥ₀, impl-t spectral.rs l.1390–1410; on PGC3D's
    /// blocks at −4.3e4 rad/µs with a spread of 1.2, |AV − VΛ| 1.8e-11 uncentred, 3.6e-16 centred). Err: the
    /// decomposition did not converge. The centre is `EigOptions::centre`'s; the workspace the thread's. Work:
    /// `eig_blocks_in`'s (the centring with it), the blocks' assembly and 2n³ `COMPLEX` per coefficient.
    pub fn new(g0: &Mat, blocks: &[Vec<usize>], terms: Vec<Term>, tau: f64) -> Result<(Picture, Work), String> {
        let _p = crate::prof::section(crate::prof::Id::Picture);
        let n = g0.rows;
        let options = EigOptions { kappa: false, centre: true };
        let (eig, w) = EIG_SCRATCH
            .with(|scratch| eig_blocks_in(g0, blocks, options, &mut scratch.borrow_mut()))
            .map_err(|e| format!("the rest group has no eigen-decomposition ({e:?})"))?;
        let mut work = w.0;
        let mut lambda = vec![C64::ZERO; n];
        let (mut right, mut left) = (Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] }, Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] });
        for (block, e) in eig.blocks.iter().zip(&eig.eigs) {
            for (k, &i) in block.iter().enumerate() {
                lambda[i] = e.values[k];
                for (l, &j) in block.iter().enumerate() {
                    right[(j, i)] = e.right[(l, k)];
                    left[(i, j)] = e.left[(k, l)];
                }
            }
        }
        work += MOVED * 2.0 * (n * n) as f64;
        let mut transformed = Vec::with_capacity(terms.len());
        for term in terms {
            let mut coefficients: [Option<Mat>; 3] = [None, None, None];
            for (j, c) in term.coefficients.iter().enumerate() {
                if let Some(c) = c {
                    let (wc, w1) = Mat::mul(&left, c);
                    let (wcv, w2) = Mat::mul(&wc, &right);
                    work += w1.0 + w2.0;
                    coefficients[j] = Some(wcv);
                }
            }
            transformed.push(Term { coefficients, ..term });
        }
        let norm1 = |m: &Mat| (0..n).map(|c| (0..n).map(|r| m[(r, c)].abs()).sum::<f64>()).fold(0.0, f64::max);
        let condition = norm1(&right) * norm1(&left);
        work += 4.0 * (n * n) as f64;
        let mut members = vec![Vec::new(); n];
        for b in blocks {
            let mut sorted = b.clone();
            sorted.sort_unstable();
            for &p in b {
                members[p] = sorted.clone();
            }
        }
        Ok((Picture { tau, n, lambda, right, left, terms: transformed, condition, members }, Work(work)))
    }

    /// The counted work of one dense-output point (`state_at`): per element and term the moments' closed form and four
    /// `COMPLEX`, the exponential's action (counted as its Chebyshev terms of the skip, about ten n² products) and the
    /// basis change. Used as the cut's fixed work per point (`quadrature::lay`). Work: none counted.
    pub fn point_work(&self) -> f64 {
        let n2 = (self.n * self.n) as f64;
        if self.active() == 0 {
            return n2 * COMPLEX + self.n as f64 * (ELEMENTARY + COMPLEX);
        }
        // The quintic's Horner (five complex products a component), the phases, V, and the dressing at most n² elements
        // a term.
        n2 * COMPLEX + self.n as f64 * (ELEMENTARY + 6.0 * COMPLEX) + (self.active() as f64) * n2 * 8.0 * COMPLEX
    }

    /// The terms that hold a coefficient: where there are none, Ω̃ and the followed shift are zero and the dense
    /// output is the eigenvalues' phases alone (`eigen_at`).
    fn active(&self) -> usize {
        self.terms.iter().filter(|t| t.coefficients.iter().any(|c| c.is_some())).count()
    }

    /// The quotients' forms' elementwise bound in the eigenbasis: B_pq = max over the forms O of |(V†OV)_pq|, the
    /// metric V†V among them (the denominator ‖x‖² = z†V†Vz). Precondition: the forms n × n on P (∇H per axis, slot
    /// and node; Γ per slot and node). Work: per form two n³ `COMPLEX` products and n² comparisons.
    pub fn form_bound(&self, forms: &[&[C64]]) -> (Vec<f64>, Work) {
        let n = self.n;
        let mut bound = vec![0.0_f64; n * n];
        let (metric, w) = Mat::adjoint_mul(&self.right, &self.right);
        let mut work = w.0;
        for (e, b) in metric.data.iter().zip(bound.iter_mut()) {
            *b = b.max(e.abs());
        }
        for o in forms {
            let m = Mat { rows: n, cols: n, data: o.to_vec() };
            let (vo, w1) = Mat::adjoint_mul(&self.right, &m);
            let (f, w2) = Mat::mul(&vo, &self.right);
            work += w1.0 + w2.0 + 4.0 * (n * n) as f64;
            for (e, b) in f.data.iter().zip(bound.iter_mut()) {
                *b = b.max(e.abs());
            }
        }
        (bound, Work(work))
    }

    /// The envelope bound of a skip's quotients' bandwidth ν_Q (rad/µs, spec §3), warm-started within the step. Each
    /// component's amplitude bound a_p over the skip's width w: its own at both ends with its decay (the ratio of two
    /// exponentials is monotone), and what D's terms can feed it from the others to first order,
    /// Σ_q |d_pq|·a_q·min(h, 2/|β_pq|) (|d| ≤ |c₀| + |c₁|/2 + |c₂|/4, h = τw), twice over. A pair (p, q) puts its
    /// oscillation λ_p − λ_q into the quotients by at most B_pq·a_p·a_q (`form_bound`; zero between exact blocks); the
    /// pairs above the round-off of the quotients' size Σ B_pq a_p a_q count, the rest sit below it unresolved. ν_Q =
    /// 2(spread + max|ν|) + max|ν| over the counting pairs. `amplitudes` carries the step's earlier skips' bounds (the
    /// largest kept: warm within the step, never carried across steps). Work: n² per pass and term, n² `ELEMENTARY`.
    pub fn envelope(&self, z: &[C64], w: f64, amplitudes: &mut [f64], bound: &[f64]) -> (f64, Work) {
        let _p = crate::prof::section(crate::prof::Id::Envelope);
        let (n, tau) = (self.n, self.tau);
        let h = tau * w;
        let mut work = 4.0 * ELEMENTARY * n as f64;
        for p in 0..n {
            let decay = (self.lambda[p].im * h).exp().max(1.0);
            amplitudes[p] = amplitudes[p].max(z[p].abs() * decay);
        }
        for _ in 0..2 {
            let fed: Vec<f64> = (0..n)
                .map(|p| {
                    let mut s = 0.0;
                    for term in &self.terms {
                        for q in (0..n).filter(|&q| q != p && amplitudes[q] > 0.0) {
                            let c = |j: usize| term.coefficients[j].as_ref().map_or(0.0, |m| m[(p, q)].abs());
                            let d = c(0) + 0.5 * c(1) + 0.25 * c(2);
                            if d > 0.0 {
                                let beta = (self.lambda[p] - self.lambda[q] - C64::real(term.nu)).abs();
                                s += d * amplitudes[q] * if beta > 0.0 { h.min(2.0 / beta) } else { h };
                            }
                        }
                    }
                    s
                })
                .collect();
            work += (self.terms.len() * n * n * 8) as f64;
            for p in 0..n {
                amplitudes[p] = amplitudes[p].max(fed[p]);
            }
        }
        let size: f64 = (0..n).map(|p| (0..n).map(|q| bound[p * n + q] * amplitudes[p] * amplitudes[q]).sum::<f64>()).sum();
        let mut spread = 0.0_f64;
        for p in 0..n {
            for q in 0..n {
                if bound[p * n + q] * amplitudes[p] * amplitudes[q] > UNIT_ROUNDOFF * size {
                    spread = spread.max((self.lambda[p] - self.lambda[q]).abs());
                }
            }
        }
        let tone = self.terms.iter().map(|t| t.nu.abs()).fold(0.0, f64::max);
        (2.0 * (spread + tone) + tone, Work(work + 6.0 * (n * n) as f64))
    }

    /// The envelope of term `t`'s element (p, q) re-expanded about the skip's start a: (e₀, e₁, e₂) with
    /// e₀ = c₀ + c₁a + c₂a², e₁ = c₁ + 2c₂a, e₂ = c₂.
    fn expanded(&self, t: usize, p: usize, q: usize, a: f64) -> [C64; 3] {
        let c = |j: usize| self.terms[t].coefficients[j].as_ref().map_or(C64::ZERO, |m| m[(p, q)]);
        let (c0, c1, c2) = (c(0), c(1), c(2));
        [c0 + c1.scale(a) + c2.scale(a * a), c1 + c2.scale(2.0 * a), c2]
    }

    /// A skip from x at a toward b (spec §2): z = W·x, the routes of every element and the followed second order.
    /// Work: n² `COMPLEX` and per element and term the routes' 8 + 12.
    pub fn begin(&self, a: f64, b: f64, x: &[C64]) -> Result<(Skip, Work), String> {
        let _p = crate::prof::section(crate::prof::Id::Begin);
        let (z, w) = self.left.apply(x);
        let mut work = w.0;
        let (n, tau, w_s) = (self.n, self.tau, b - a);
        let h = tau * w_s;
        let mut shift = vec![C64::ZERO; n];
        let mut follow = vec![false; self.terms.len() * n * n];
        let mut followed = Vec::new();
        if self.active() == 0 {
            return Ok((Skip { a, z, shift, stops: None, bound: 0.0, follow, followed }, Work(work)));
        }
        let minus_i_tau = C64::new(0.0, -tau);
        // The elements (term, p, q) with their envelopes about a, middle values, rotations and the single terms'
        // amplitudes and rates (spec §2 "插值余项按元素记账"), and each candidate's shift d_pq·d′_qp/β.
        struct Element {
            t: usize,
            p: usize,
            q: usize,
            e: [C64; 3],
            d: f64,
            change: f64,
            beta: C64,
            single: [(f64, f64); 3],
            shift: Option<C64>,
            partner: Option<usize>,
            hop: f64,
            r: f64,
            dressing: Option<Followed>,
        }
        let mut elements = Vec::new();
        let mut rows = vec![0.0_f64; n];
        let mid = 0.5 * (a + b);
        for (t, term) in self.terms.iter().enumerate() {
            if term.coefficients.iter().all(|c| c.is_none()) {
                continue;
            }
            let start = term.phase * C64::cis(-term.nu * tau * a);
            work += ELEMENTARY + COMPLEX;
            for p in 0..n {
                for q in 0..n {
                    let e = self.expanded(t, p, q, a);
                    if e.iter().all(|c| *c == C64::ZERO) {
                        continue;
                    }
                    let dpq = e[0] + e[1].scale(0.5 * w_s) + e[2].scale(0.25 * w_s * w_s);
                    let beta = self.lambda[p] - self.lambda[q] - C64::real(term.nu);
                    let zr = C64::new(-beta.im * tau, beta.re * tau);
                    let growth = (zr.re.max(0.0) * w_s).exp();
                    let single: [(f64, f64); 3] = std::array::from_fn(|j| (tau * start.abs() * e[j].abs() * w_s.powi(j as i32) * growth, zr.abs() + j as f64 / w_s));
                    let shift = match term.partner {
                        Some(partner) if p != q => {
                            let back = self.expanded(partner, q, p, a);
                            let dqp = back[0] + back[1].scale(mid - a) + back[2].scale((mid - a) * (mid - a));
                            Some(dpq * dqp * term.phase * self.terms[partner].phase / beta)
                        }
                        _ => None,
                    };
                    rows[p] += single.iter().map(|s| s.0).sum::<f64>() + shift.map_or(0.0, |c| tau * c.abs());
                    // The hop's exponent on the element over the skip, ∫|c(t)|e^{|Re z|t} dt (Moan and Niesen's quantity,
                    // the element's own), and the following's size r = |X| at the skip's two ends (module documentation,
                    // # Where the step is refused).
                    let size = (0..3).map(|j| e[j].abs() * w_s.powi(j as i32 + 1) / (j + 1) as f64).sum::<f64>();
                    let hop = tau * start.abs() * size * (zr.re.abs() * w_s).exp();
                    let dressing = shift.map(|_| {
                        let lead = minus_i_tau * start;
                        Followed::new(p, q, [lead * e[0], lead * e[1], lead * e[2]], zr, term.nu)
                    });
                    let r = dressing.as_ref().map_or(f64::INFINITY, |f| f.g(0.0).abs().max(f.g(w_s).abs() * (zr.re * w_s).exp()));
                    elements.push(Element { t, p, q, e, d: dpq.abs(), change: e[1].abs() * w_s + e[2].abs() * w_s * w_s, beta, single, shift, partner: term.partner, hop, r, dressing });
                    work += 30.0 + 4.0 * COMPLEX + ELEMENTARY;
                }
            }
        }
        // D: every candidate's amplitude (both routes), the largest row: independent of the routes chosen below.
        let big_d = rows.iter().copied().fold(0.0, f64::max);
        let quintic = 4.0 / 27.0 / 720.0 * (0.5 * w_s).powi(6);
        let q_of = |single: &[(f64, f64)]| quintic * single.iter().map(|&(amp, rate)| if amp > 0.0 { amp * remainder_polynomial(rate, big_d) } else { 0.0 }).sum::<f64>();
        // Per element: the skip's total (Magnus's second term and its quintic), the follow's (its remainder and its
        // shift's quintic, a diagonal single term of rate 0); the smaller taken (spec §2 "route 比较总误差").
        let mut skipped_rows = vec![0.0_f64; n];
        let mut booked_rows = vec![0.0_f64; n];
        // The pair's hop size, the geometric mean of the element's and its partner's (the balanced pair's 2-norm).
        let mut hops = vec![0.0_f64; self.terms.len() * n * n];
        for el in &elements {
            hops[(el.t * n + el.p) * n + el.q] = el.hop;
        }
        let hop_of = |t: usize, p: usize, q: usize| hops[(t * n + p) * n + q];
        let pi = std::f64::consts::PI;
        let mut hopped = vec![0.0_f64; n * n];
        for el in &elements {
            let entry = route_entry(el.d, el.change, h, el.beta.abs());
            let skip_total = entry.skip + q_of(&el.single);
            skipped_rows[el.p] += skip_total;
            let pair = match (el.shift, el.partner) {
                (Some(_), Some(partner)) => (el.hop * hop_of(partner, el.q, el.p)).sqrt(),
                _ => el.hop,
            };
            let (follows, hops) = (el.r < 1.0, pair < pi);
            let Some(c) = el.shift else {
                if !hops {
                    return Err(format!("an element's hops leave their radius ({pair:.3e} not below pi) and it cannot be followed"));
                }
                booked_rows[el.p] += skip_total;
                hopped[el.p * n + el.q] += el.hop;
                continue;
            };
            let follow_total = entry.follow + q_of(&[(tau * c.abs(), 0.0)]);
            let take = match (follows, hops) {
                (true, true) => route(&RouteEntry { follow: follow_total, skip: skip_total }),
                (true, false) => Route::Follow,
                (false, true) => Route::Skip,
                (false, false) => return Err(format!("neither the following (r = {:.3e}) nor the hops ({pair:.3e}) converge on an element", el.r)),
            };
            if take == Route::Skip {
                booked_rows[el.p] += skip_total;
                hopped[el.p * n + el.q] += el.hop;
                continue;
            }
            booked_rows[el.p] += follow_total;
            shift[el.p] += c;
            follow[(el.t * n + el.p) * n + el.q] = true;
            followed.push(el.dressing.clone().expect("a followable element has its dressing"));
            work += 4.0 * COMPLEX + ELEMENTARY;
        }
        work += 40.0 * elements.len() as f64;
        // The whole hopped operator's radius, the integral of its 2-norm below pi (Moan and Niesen): its moduli bounded
        // entrywise by the hopped elements' and the followed shift's, its 2-norm by Collatz and Wielandt's bound.
        for p in 0..n {
            hopped[p * n + p] += tau * shift[p].abs() * w_s;
        }
        let (whole, w) = norm2_bound(&hopped, n, pi);
        work += w;
        if !(whole < pi) {
            return Err(format!("the hops' Magnus series leaves its radius on the whole hopped operator ({whole:.3e})"));
        }
        // A singular dressing 1 + X(a) (no followed element is that large: |X| ≈ |d|/|β| ≪ 1 where following pays)
        // leaves every element hopped, as the shift's second order then is too, and books the skips.
        let made = match self.stops(a, b, &z, &shift, &follow, &followed) {
            Ok(made) => made,
            Err(_) => {
                follow.fill(false);
                followed.clear();
                shift.fill(C64::ZERO);
                booked_rows = skipped_rows;
                self.stops(a, b, &z, &shift, &follow, &followed).expect("no dressing, no factorization")
            }
        };
        let (stops, w) = made;
        work += w;
        let bound = booked_rows.iter().copied().fold(0.0, f64::max);
        let skip = Skip { a, z, shift, stops: Some(stops), bound, follow, followed };
        // The propagation's norm at the stops past the launch, the skip's middle and end: a dissipative flow contracts
        // (the norm's rate is minus the decay's form), so a norm above the launch's beyond the state's rounding through
        // the eigenbasis is the propagation's, not the flow's (module documentation, # Where the step is refused).
        let launch: f64 = x.iter().map(|c| c.norm_sqr()).sum();
        let allowance = 1.0 + 2.0 * rounding(2 * n) * self.condition;
        for s in [0.5 * (a + b), b] {
            let (y, w) = self.state_at(&skip, s);
            work += w.0 + 2.0 * n as f64;
            let norm: f64 = y.iter().map(|c| c.norm_sqr()).sum();
            if !(norm <= launch * allowance) {
                return Err(format!("the propagation's map grows (the norm {:.6e} times the launch's)", norm / launch));
            }
        }
        Ok((skip, Work(work)))
    }

    /// Ω̃ of a hop from a over t (step fractions): −iτ Σ_terms e^{−iΩt_m}e^{−iντa} Σ_j e_j M_j(iτβ_pq, t) and the followed
    /// second order −iτt·shift on the diagonal. Work: per element and term `moments`' and 4 `COMPLEX`.
    fn exponent(&self, a: f64, shift: &[C64], follow: &[bool], t: f64) -> (Mat, f64) {
        let (n, tau) = (self.n, self.tau);
        let mut omega = Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
        let mut work = 0.0;
        let minus_i_tau = C64::new(0.0, -tau);
        for (k, term) in self.terms.iter().enumerate() {
            if term.coefficients.iter().all(|c| c.is_none()) {
                continue;
            }
            let start = term.phase * C64::cis(-term.nu * tau * a);
            work += ELEMENTARY + COMPLEX;
            for p in 0..n {
                for q in 0..n {
                    let e = self.expanded(k, p, q, a);
                    if follow[(k * n + p) * n + q] || e.iter().all(|c| *c == C64::ZERO) {
                        continue;
                    }
                    let beta = self.lambda[p] - self.lambda[q] - C64::real(term.nu);
                    let z = C64::new(-beta.im * tau, beta.re * tau);
                    let (m, w) = moments(z, t);
                    work += w + 4.0 * COMPLEX;
                    let integral = e[0] * m[0] + e[1] * m[1] + e[2] * m[2];
                    omega[(p, q)] += minus_i_tau * start * integral;
                }
            }
        }
        for p in 0..n {
            omega[(p, p)] += (minus_i_tau * shift[p]).scale(t);
        }
        (omega, work + 2.0 * (n * n) as f64)
    }

    /// m's true rate at t after a: dm/dt = (−iτ Σ_terms start·(e₀ + e₁t + e₂t²)·e^{iτβ_pq t} − iτ·shift)·m over the
    /// hopped elements. Work: per element and term one `ELEMENTARY` and 6 `COMPLEX`.
    fn rate(&self, a: f64, shift: &[C64], follow: &[bool], t: f64, m: &[C64]) -> (Vec<C64>, f64) {
        let (n, tau) = (self.n, self.tau);
        let mut out: Vec<C64> = (0..n).map(|p| C64::new(0.0, -tau) * shift[p] * m[p]).collect();
        let mut work = 0.0;
        let minus_i_tau = C64::new(0.0, -tau);
        for (k, term) in self.terms.iter().enumerate() {
            if term.coefficients.iter().all(|c| c.is_none()) {
                continue;
            }
            let start = term.phase * C64::cis(-term.nu * tau * a);
            work += ELEMENTARY + COMPLEX;
            for p in 0..n {
                for q in 0..n {
                    let e = self.expanded(k, p, q, a);
                    if follow[(k * n + p) * n + q] || e.iter().all(|c| *c == C64::ZERO) {
                        continue;
                    }
                    let beta = self.lambda[p] - self.lambda[q] - C64::real(term.nu);
                    let z = C64::new(-beta.im * tau, beta.re * tau);
                    let d = minus_i_tau * start * (e[0] + e[1].scale(t) + e[2].scale(t * t));
                    out[p] += d * (z.scale(t)).exp() * m[q];
                    work += ELEMENTARY + 6.0 * COMPLEX;
                }
            }
        }
        (out, work)
    }

    /// The dense output's stops of a skip from a to b (module documentation): the hops to a + h and a + 2h (h = (b −
    /// a)/2), the rates at the three stops, the quintic's Newton coefficients, and its error bound relative to m.
    /// Work: two `exponent`s and `expmv`s, three `rate`s, 16n `COMPLEX` for the differences.
    fn stops(&self, a: f64, b: f64, z: &[C64], shift: &[C64], follow: &[bool], followed: &[Followed]) -> Result<(Stops, f64), motion_core::Singular> {
        let n = self.n;
        let h = 0.5 * (b - a);
        let mut work = 0.0;
        // m(a) = (1 + X(a))⁻¹ z(a).
        let m0 = if followed.is_empty() {
            z.to_vec()
        } else {
            let mut dressing = Mat::identity(n);
            for f in followed {
                dressing[(f.p, f.q)] += f.g(0.0);
            }
            let (lu, w) = motion_core::Lu::factor(&dressing)?;
            let (m, w1) = lu.solve(&Mat { rows: n, cols: 1, data: z.to_vec() });
            work += w.0 + w1.0 + (followed.len() as f64) * 3.0 * COMPLEX;
            m.data
        };
        let mut hop = |t: f64| -> Vec<C64> {
            let (omega, w) = self.exponent(a, shift, follow, t);
            let (y, w1) = expmv(&omega, 1.0, &m0);
            work += w + w1.0;
            y
        };
        let (m1, m2) = (hop(h), hop(2.0 * h));
        let (r0, w0) = self.rate(a, shift, follow, 0.0, &m0);
        let (r1, w1) = self.rate(a, shift, follow, h, &m1);
        let (r2, w2) = self.rate(a, shift, follow, 2.0 * h, &m2);
        work += w0 + w1 + w2;
        let coefficients = (0..n)
            .map(|p| {
                if h == 0.0 {
                    return [m0[p], C64::ZERO, C64::ZERO, C64::ZERO, C64::ZERO, C64::ZERO];
                }
                let (i1, i2) = (1.0 / h, 0.5 / h);
                let d01 = (m1[p] - m0[p]).scale(i1);
                let d12 = (m2[p] - m1[p]).scale(i1);
                let d001 = (d01 - r0[p]).scale(i1);
                let d011 = (r1[p] - d01).scale(i1);
                let d112 = (d12 - r1[p]).scale(i1);
                let d122 = (r2[p] - d12).scale(i1);
                let d0011 = (d011 - d001).scale(i1);
                let d0112 = (d112 - d011).scale(i2);
                let d1122 = (d122 - d112).scale(i1);
                let d00112 = (d0112 - d0011).scale(i2);
                let d01122 = (d1122 - d0112).scale(i2);
                let d001122 = (d01122 - d00112).scale(i2);
                [m0[p], r0[p], d001, d0011, d00112, d001122]
            })
            .collect();
        work += 16.0 * COMPLEX * n as f64;
        Ok((Stops { h, m: [m0, m1, m2], coefficients }, work))
    }

    /// x at the step fraction s ∈ [a, b] of a skip (dense output, spec §2): z(s) = e^{−iτλ(s − a)} ⊙ m(s), x = V·z, m
    /// the stops' quintic (at a stop its hop's own value; z(a) throughout where there are no terms). Guarantee: the
    /// step's order and the quintic's `Skip::bound` (module documentation). Work: `point_work`.
    pub fn state_at(&self, skip: &Skip, s: f64) -> (Vec<C64>, Work) {
        let (z, w) = self.eigen_at(skip, s);
        let n = self.n;
        let x: Vec<C64> = (0..n).map(|i| self.members[i].iter().fold(C64::ZERO, |s, &j| s.mul_add(self.right.data[i * n + j], z[j]))).collect();
        let pairs: usize = self.members.iter().map(|m| m.len()).sum();
        (x, Work(w.0 + COMPLEX * pairs as f64))
    }

    /// The eigen-coordinates z(s) of `state_at` (x = V·z). Work: `state_at`'s but the n² of V.
    pub fn eigen_at(&self, skip: &Skip, s: f64) -> (Vec<C64>, Work) {
        let _p = crate::prof::section(crate::prof::Id::StateAt);
        let (n, tau) = (self.n, self.tau);
        let w_s = s - skip.a;
        let turn = |p: usize| C64::new(self.lambda[p].im * tau * w_s, -self.lambda[p].re * tau * w_s).exp();
        if self.active() == 0 {
            // No term: Ω̃ = 0 and no followed shift (`begin` follows terms only), exp(Ω̃) the identity.
            let z = (0..n).map(|p| turn(p) * skip.z[p]).collect();
            return (z, Work(n as f64 * (ELEMENTARY + COMPLEX)));
        }
        let stops = skip.stops.as_ref().expect("a picture with terms has its stops");
        let h = stops.h;
        let turns: Vec<C64> = (0..n).map(turn).collect();
        let slow: Vec<C64> = if w_s == 0.0 || w_s == h || w_s == 2.0 * h {
            let k = if w_s == 0.0 { 0 } else if w_s == h { 1 } else { 2 };
            stops.m[k].clone()
        } else {
            let (t0, t1, t2) = (w_s, w_s - h, w_s - 2.0 * h);
            (0..n)
                .map(|p| {
                    let c = &stops.coefficients[p];
                    let mut v = c[5];
                    v = c[4] + v.scale(t2);
                    v = c[3] + v.scale(t1);
                    v = c[2] + v.scale(t1);
                    v = c[1] + v.scale(t0);
                    c[0] + v.scale(t0)
                })
                .collect()
        };
        // z_p = e^{−iτλ_p t}(m_p + Σ_q X_pq m_q), X_pq = g·e^{zt} = g·e^{iτλ_p t}e^{−iτλ_q t}e^{−iντt}: the turn of q.
        // y = e^{−iτΛt}m once; each beat's run of followed elements summed on y, its phase once a run.
        let y: Vec<C64> = (0..n).map(|p| turns[p] * slow[p]).collect();
        let mut z = y.clone();
        let mut work = n as f64 * (ELEMENTARY + 6.0 * COMPLEX);
        let mut run = vec![C64::ZERO; n];
        let mut beat = f64::NAN;
        let mut close = |run: &mut Vec<C64>, nu: f64, z: &mut Vec<C64>| {
            let phase = C64::cis(-nu * tau * w_s);
            for (zp, r) in z.iter_mut().zip(run.iter_mut()) {
                if *r != C64::ZERO {
                    *zp += phase * *r;
                    *r = C64::ZERO;
                }
            }
        };
        for f in &skip.followed {
            if f.nu != beat {
                if !beat.is_nan() {
                    close(&mut run, beat, &mut z);
                }
                beat = f.nu;
                work += ELEMENTARY + n as f64 * COMPLEX;
            }
            run[f.p] += f.g(w_s) * y[f.q];
            work += 3.0 * COMPLEX;
        }
        if !beat.is_nan() {
            close(&mut run, beat, &mut z);
        }
        (z, Work(work))
    }
}

#[cfg(test)]
mod tests;
