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
//! - **Ĥ₀ exactly**: the block decomposition (`motion_model::decompose`); in the eigenbasis z = W x phases and decays
//!   are factors.
//! - **D in the interaction picture**: Magnus's first term over a skip [a, s], its elements' rotation integrated exactly
//!   (`moments`: polynomial times exponential in closed form), exp(Ω̃) applied by `motion_core::expmv`. The skips run
//!   between the nodes (−½, 0, ½) and restart at a jump on the same decomposition.
//! - **Follow or skip**, per element (p, q, term) by cost: following adds the element's secular second order
//!   d_pq·d′_qp/β_pq (β = λ_p − λ_q − ν, d′ the opposite beat's element), the eigenvector of the generator along the
//!   path to the order the skip misses; skipping leaves Magnus's second term. `route` compares the two remaining errors:
//!   skip |d|²h·min(h/2, 1/|β|), follow (|d|/|β|)² + (|Δd|/|β|)² ((k·v·h·V/ω)², Δd the envelope's change over the
//!   skip). No fixed number.
//! - **Order**: three nodes are Simpson; a skip leaves Magnus's second term; a followed pair (k·v·h·V/ω)². The global
//!   order is the splitting's second.

use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{expmv, Mat, Work, C64, COMPLEX, ELEMENTARY, MOVED};
use motion_model::decompose;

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
    pub left: Mat,
    /// D's terms, their coefficients in the eigenbasis W·c·V.
    pub terms: Vec<Term>,
}

/// A skip's start: its start a, the state z = W·x at a and the routes' secular second order per state.
#[derive(Clone, Debug)]
pub(crate) struct Skip {
    pub a: f64,
    pub z: Vec<C64>,
    /// Per state the followed elements' second order Σ d_pq d′_qp/β_pq (rad/µs).
    pub shift: Vec<C64>,
}

impl Picture {
    /// The picture of Ĥ₀ on its blocks and D's terms (spec §2). Precondition: Ĥ₀ n × n with no element between the
    /// blocks; every term's coefficients n × n, with no element between the blocks. Each block is decomposed about its
    /// own centre c_b, the mean of its diagonal's real parts (a real shift moves no eigenvector), and c_b is added back
    /// to its values: the QR's deflation and the eigenpairs' residual then stand at the round-off of the block's own
    /// spread, not of the frame's offset (the prototype's traceless Ĥ₀, impl-t spectral.rs l.1390–1410; on PGC3D's
    /// blocks at −4.3e4 rad/µs with a spread of 1.2, |AV − VΛ| 1.8e-11 uncentred, 3.6e-16 centred). Err: the
    /// decomposition did not converge. Work: `decompose`'s, the centring (n), the blocks' assembly and 2n³ `COMPLEX`
    /// per coefficient.
    pub fn new(g0: &Mat, blocks: &[Vec<usize>], terms: Vec<Term>, tau: f64) -> Result<(Picture, Work), String> {
        let _p = crate::prof::section(crate::prof::Id::Picture);
        let n = g0.rows;
        let mut centred = g0.clone();
        let mut centre = vec![0.0; n];
        for block in blocks {
            let c = block.iter().map(|&i| g0[(i, i)].re).sum::<f64>() / block.len().max(1) as f64;
            for &i in block {
                centred[(i, i)] -= C64::real(c);
                centre[i] = c;
            }
        }
        let (eig, w) = decompose(&centred, blocks).map_err(|e| format!("the rest group has no eigen-decomposition ({e:?})"))?;
        let mut work = w.0 + (2 * n) as f64;
        let mut lambda = vec![C64::ZERO; n];
        let (mut right, mut left) = (Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] }, Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] });
        for (block, e) in eig.eig.blocks.iter().zip(&eig.eig.eigs) {
            for (k, &i) in block.iter().enumerate() {
                lambda[i] = e.values[k] + C64::real(centre[i]);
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
        Ok((Picture { tau, n, lambda, right, left, terms: transformed }, Work(work)))
    }

    /// The counted work of one dense-output point (`state_at`): per element and term the moments' closed form and four
    /// `COMPLEX`, the exponential's action (counted as its Chebyshev terms of the skip, about ten n² products) and the
    /// basis change. Used as the cut's fixed work per point (`quadrature::lay`). Work: none counted.
    pub fn point_work(&self) -> f64 {
        let n2 = (self.n * self.n) as f64;
        let terms = self.active();
        if terms == 0 {
            return n2 * COMPLEX + self.n as f64 * (ELEMENTARY + COMPLEX);
        }
        terms as f64 * n2 * (ELEMENTARY + 10.0 * COMPLEX) + 11.0 * n2 * COMPLEX + self.n as f64 * (ELEMENTARY + COMPLEX)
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
    pub fn begin(&self, a: f64, b: f64, x: &[C64]) -> (Skip, Work) {
        let _p = crate::prof::section(crate::prof::Id::Begin);
        let (z, w) = self.left.apply(x);
        let mut work = w.0;
        let (n, tau, w_s) = (self.n, self.tau, b - a);
        let h = tau * w_s;
        let mut shift = vec![C64::ZERO; n];
        for (t, term) in self.terms.iter().enumerate() {
            let Some(partner) = term.partner else { continue };
            for p in 0..n {
                for q in 0..n {
                    if p == q {
                        continue;
                    }
                    let e = self.expanded(t, p, q, a);
                    let d = (e[0] + e[1].scale(0.5 * w_s) + e[2].scale(0.25 * w_s * w_s)).abs();
                    if d == 0.0 {
                        continue;
                    }
                    let change = e[1].abs() * w_s + e[2].abs() * w_s * w_s;
                    let beta = self.lambda[p] - self.lambda[q] - C64::real(term.nu);
                    work += 20.0;
                    if route(&route_entry(d, change, h, beta.abs())) == Route::Skip {
                        continue;
                    }
                    let mid = 0.5 * (a + b);
                    let back = self.expanded(partner, q, p, a);
                    let dpq = e[0] + e[1].scale(0.5 * w_s) + e[2].scale(0.25 * w_s * w_s);
                    let dqp = back[0] + back[1].scale(mid - a) + back[2].scale((mid - a) * (mid - a));
                    let phases = term.phase * self.terms[partner].phase;
                    shift[p] += (dpq * dqp * phases) / beta;
                    work += 4.0 * COMPLEX;
                }
            }
        }
        (Skip { a, z, shift }, Work(work))
    }

    /// x at the step fraction s ∈ [a, b] of a skip (dense output, spec §2): Ω̃ = −iτ Σ_terms e^{−iΩt_m}e^{−iντa}
    /// Σ_j e_j M_j(iτ(λ_p − λ_q − ν), s − a), the followed second order −iτ(s − a)·shift on the diagonal,
    /// z(s) = e^{−iτλ(s − a)} ⊙ exp(Ω̃)·z(a), x = V·z. Guarantee: the step's order (module documentation). Work: per
    /// element and term `moments`' and 3 `COMPLEX`, `expmv`'s, n `ELEMENTARY` and n² `COMPLEX`.
    pub fn state_at(&self, skip: &Skip, s: f64) -> (Vec<C64>, Work) {
        let (z, w) = self.eigen_at(skip, s);
        let (x, w1) = self.right.apply(&z);
        (x, Work(w.0 + w1.0))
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
        let mut omega = Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
        let mut work = 0.0;
        let minus_i_tau = C64::new(0.0, -tau);
        for (t, term) in self.terms.iter().enumerate() {
            if term.coefficients.iter().all(|c| c.is_none()) {
                continue;
            }
            let start = term.phase * C64::cis(-term.nu * tau * skip.a);
            work += ELEMENTARY + COMPLEX;
            for p in 0..n {
                for q in 0..n {
                    let e = self.expanded(t, p, q, skip.a);
                    if e.iter().all(|c| *c == C64::ZERO) {
                        continue;
                    }
                    let beta = self.lambda[p] - self.lambda[q] - C64::real(term.nu);
                    let z = C64::new(-beta.im * tau, beta.re * tau);
                    let (m, w) = moments(z, w_s);
                    work += w + 4.0 * COMPLEX;
                    let integral = e[0] * m[0] + e[1] * m[1] + e[2] * m[2];
                    omega[(p, q)] += minus_i_tau * start * integral;
                }
            }
        }
        for p in 0..n {
            omega[(p, p)] += (minus_i_tau * skip.shift[p]).scale(w_s);
        }
        let (y, w) = expmv(&omega, 1.0, &skip.z);
        work += w.0;
        let z: Vec<C64> = (0..n).map(|p| turn(p) * y[p]).collect();
        work += n as f64 * (ELEMENTARY + COMPLEX);
        (z, Work(work))
    }
}

#[cfg(test)]
mod tests;
