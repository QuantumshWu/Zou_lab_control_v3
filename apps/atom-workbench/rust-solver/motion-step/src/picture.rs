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
    /// Per state its exact block (an index into the blocks): the forms the quotients read hold no element between
    /// two blocks, so a pair of different blocks puts no oscillation in them.
    pub block_of: Vec<usize>,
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
    /// blocks; every term's coefficients n × n, with no element between the blocks. Err: the decomposition did not
    /// converge. Work: `decompose`'s, the blocks' assembly and 2n³ `COMPLEX` per coefficient.
    pub fn new(g0: &Mat, blocks: &[Vec<usize>], terms: Vec<Term>, tau: f64) -> Result<(Picture, Work), String> {
        let _p = crate::prof::section("picture: decompose + transform");
        let n = g0.rows;
        let (eig, w) = decompose(g0, blocks).map_err(|e| format!("the rest group has no eigen-decomposition ({e:?})"))?;
        let mut work = w.0;
        let mut lambda = vec![C64::ZERO; n];
        let mut block_of = vec![0usize; n];
        let (mut right, mut left) = (Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] }, Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] });
        for (b, (block, e)) in eig.eig.blocks.iter().zip(&eig.eig.eigs).enumerate() {
            for (k, &i) in block.iter().enumerate() {
                lambda[i] = e.values[k];
                block_of[i] = b;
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
        Ok((Picture { tau, n, lambda, right, left, terms: transformed, block_of }, Work(work)))
    }

    /// The counted work of one dense-output point (`state_at`): per element and term the moments' closed form and four
    /// `COMPLEX`, the exponential's action (counted as its Chebyshev terms of the skip, about ten n² products) and the
    /// basis change. Used as the cut's fixed work per point (`quadrature::lay`). Work: none counted.
    pub fn point_work(&self) -> f64 {
        let n2 = (self.n * self.n) as f64;
        let terms = self.terms.iter().filter(|t| t.coefficients.iter().any(|c| c.is_some())).count() as f64;
        terms * n2 * (ELEMENTARY + 10.0 * COMPLEX) + 11.0 * n2 * COMPLEX + self.n as f64 * (ELEMENTARY + COMPLEX)
    }

    /// The envelope bound of a skip's quotients' bandwidth ν_Q (rad/µs, spec §3), warm-started within the step: the
    /// components that reach the quotients above round-off are those whose amplitude, with its decay relative to the
    /// largest over the skip's width w (both ends: the ratio of two exponentials is monotone), stands above u of the
    /// largest, and every component D's terms couple to them (the closure of D's graph, which is what can feed an empty
    /// component). `reached` carries the components of the step's earlier skips: the set only grows within the step and
    /// is never carried across steps. ν_Q = 2(spread + max|ν|) + max|ν| on the reached set's pairs within a block: a pair
    /// of two blocks counts for nothing, the quotients' forms (∇H, Γ, the lift) holding no element between them. Work: n² + n per term's coupling
    /// scan, 4n `ELEMENTARY`.
    pub fn envelope(&self, z: &[C64], w: f64, reached: &mut [bool]) -> (f64, Work) {
        let _p = crate::prof::section("quadrature: envelope");
        let (n, tau) = (self.n, self.tau);
        let mut work = 4.0 * ELEMENTARY * n as f64;
        for end in [0.0, w] {
            let size: Vec<f64> = (0..n).map(|p| z[p].abs() * (self.lambda[p].im * tau * end).exp()).collect();
            let largest = size.iter().copied().fold(0.0, f64::max);
            for p in 0..n {
                if size[p] > UNIT_ROUNDOFF * largest {
                    reached[p] = true;
                }
            }
        }
        // The closure under D's couplings.
        loop {
            let mut grew = false;
            for term in &self.terms {
                for c in term.coefficients.iter().flatten() {
                    for p in 0..n {
                        for q in 0..n {
                            if reached[p] != reached[q] && (c[(p, q)] != C64::ZERO || c[(q, p)] != C64::ZERO) {
                                reached[p] = true;
                                reached[q] = true;
                                grew = true;
                            }
                        }
                    }
                    work += (n * n) as f64;
                }
            }
            if !grew {
                break;
            }
        }
        let mut spread = 0.0_f64;
        for p in (0..n).filter(|&p| reached[p]) {
            for q in (0..n).filter(|&q| reached[q] && self.block_of[q] == self.block_of[p]) {
                spread = spread.max((self.lambda[p] - self.lambda[q]).abs());
            }
        }
        let tone = self.terms.iter().map(|t| t.nu.abs()).fold(0.0, f64::max);
        (2.0 * (spread + tone) + tone, Work(work + (n * n) as f64))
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
        let _p = crate::prof::section("propagate: begin (routes)");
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
        let _p = crate::prof::section("propagate: state_at");
        let (n, tau) = (self.n, self.tau);
        let w_s = s - skip.a;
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
        let z: Vec<C64> = (0..n)
            .map(|p| {
                let phase = C64::new(self.lambda[p].im * tau * w_s, -self.lambda[p].re * tau * w_s).exp();
                phase * y[p]
            })
            .collect();
        work += n as f64 * (ELEMENTARY + COMPLEX);
        let (x, w) = self.right.apply(&z);
        (x, Work(work + w.0))
    }
}

#[cfg(test)]
mod tests;
