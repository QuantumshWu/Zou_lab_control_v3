//! The ensemble average of the step at a node the atom is held at (spec `14_step.md` §12; `18_solve.md` §8): the
//! motion's special case in which r, κ and the node never change.
//!
//! **What it is.** A trajectory's step propagates x under the node's Ĝ(t) = Σ_k Ĝ_k·e^{−iΩ_k t} and jumps by the
//! node's channels L_c(t) = Σ_k L_c⁽ᵏ⁾·e^{−iΩ_k t} at random times. Averaged over every jump history, ρ = E[x x†]
//! obeys dρ/dt = −i(Ĝρ − ρĜ†) + Σ_c L_c ρ L_c† (Ĝ holds −(i/2)ΣL†L). Where the atom does not move the node is one for
//! the whole run, so the average is taken once, exactly, instead of sampled: no trajectory, no random number, no
//! statistical error. The node, its slots and its channels are the step's own, and the rest generator is decomposed
//! by the kernel's block eigen-decomposition (`motion_core::eig_blocks`).
//!
//! **Frame.** Use the model frame throughout. All elements of a drive then share a displacement,
//! and a pair of jump components has just one relative displacement. The states' frame rates
//! enter only when an element is read in the laboratory.
//!
//! **The harmonics.** ρ(t) = Σ_v ρ_v(t)·e^{−iω_v t}, one ρ_v per frequency: v the integer vectors the displacements
//! generate (a node whose elements all stand still has v = 0 alone), taken modulo the combinations whose frequency is
//! exactly zero -- the quotient by the equal-axis relations described below. Two vectors apart by such a combination turn alike for
//! all time, so they are one Fourier component of ρ(t): kept apart they would be the problem at every relative phase
//! of the beams at once, where the scene has one. The combinations are read from the request's numbers exactly, never
//! by comparing frequencies: two frequency axes with the same value bit for bit (`Model::same_frequency_axes`) make
//! e_i − e_j, and a vector is written with each such group's sum on its first axis. Every element keeps its complex
//! value, which holds the beam's phase at the focus, so the elements that meet on one harmonic add at the scene's
//! phases. The field X = (ρ_v) obeys a constant equation dX/dt = A·X:
//!   (A X)_v = iω_v ρ_v − i(Ĝ₀ρ_v − ρ_vĜ₀†) + Σ_{d ≠ 0} [−iĜ_d ρ_{v − d} + iρ_{v + d}Ĝ_d†]
//!             + Σ_c Σ_{e, e′} L_c⁽ᵉ⁾ ρ_{v − d_e + d_e′} L_c⁽ᵉ′⁾†,
//! Ĝ_d the elements of displacement d in that frame, e the elements of a channel's components, each on its own
//! displacement; X(0) = ρ(0) on v = 0. The populations are p_s(t) = Re Σ_v (ρ_v)_ss·e^{−iω_v t}.
//! A field stores its nonzero blocks. A shifted solve enlarges the trial support from its
//! ground response. For a real positive shift and a physical density the opposite
//! harmonics are adjoints, so the inner iteration stores one block per pair over
//! the reals. Its first two images identify the trial support (see `paired`).
//! Every positive solve checks the defect on both signs, including outside the
//! trial support. The Galerkin projection always applies the original operator.
//!
//! **The subspace and the reduced equation.** X(t) is taken in a subspace with the orthonormal basis Q: the reduced
//! equation dy/dt = H·y, H = Q†AQ, y(0) = Q†X(0), with A applied to every basis vector exactly (the node's elements
//! as they lie, in the model basis). Whatever the subspace, this is the Galerkin projection of the exact equation;
//! the subspace decides only how fast it converges. Its vectors: X(0), then the resolvents (σ − A)⁻¹ at the real shifts
//! σ = 1/T, on the decades from the longest mean horizon to the shortest, in turn (a
//! rational Krylov space: each shift resolves the evolution at its own time scale). Where the outputs are read the
//! trace's carrier (the identity on v = 0) joins the basis: A maps into the traceless fields, so H's carrier row is
//! zero and the trace is conserved exactly.
//!
//! **Resolvents.** The first right hand side is the initial state. From each subsequent vector
//! subtract its trace times that state. This leaves the conserved part in the subspace and
//! avoids solving for another copy amplified by 1/σ. On coupled harmonics GMRES works on the
//! left-preconditioned equations (`coarse`). The trace of block h in a solve with right hand
//! side b is Tr(b_h)/(σ − iω_h). Adding a multiple of that identity to the system on both
//! sides moves the trace pole out of the way without assuming a unique steady state.
//!
//! **An uncoupled block.** With Ĝ₀ = VΛW (W = V⁻¹) and ρ̃ = WρW†, the part of A without
//! jumps is diagonal on each harmonic: (σ − A_free)_ab = σ − iω_v + i(λ_a − λ̄_b), its real part σ + (γ_a + γ_b)/2
//! > 0. The jumps of one harmonic land on the rows R the channels land on (r of them): J = E·U, U the map of ρ̃ to
//! the r × r landed block, E its embedding, so by the Woodbury identity (σ − A_free − J)⁻¹b = K b + K E M⁻¹ U K b,
//! M = 1 − U K E an r² × r² matrix (K the diagonal inverse), factored once per shift and harmonic.
//!
//! **The outputs.** H = SΘS⁻¹ (`motion_core::eig_no_kappa`): y(t) = S·e^{Θt}·S⁻¹y(0). A Ritz value with a positive
//! real part is an artefact of the projection (the average is a contraction): it is reflected, Re θ → −Re θ, so
//! that it cannot grow to a long time. The long-time mean p̄(T) is the state at T with each element's turning in
//! the laboratory averaged over the run [0, T]: the element (s, s′) of the harmonic v turns at Ω = ω_v + f_s − f_s′
//! (f the states' frame rates in the model), and its weight is (1/T)∫₀ᵀ e^{−iΩt} dt =
//! e^{−iΩT/2}·sinc(ΩT/2). An element that turns slowly against 1/T is read as it stands at T -- where beats are
//! commensurate and a combination does not turn, its harmonics add at the scene's phases, as the trajectory sums
//! them --, one that turns fast is averaged away, O(1/(ΩT)); between, the mean goes over continuously, with no
//! judgement of which frequency is zero.
//!
//! **One response for all requested outputs.** The same horizons determine the subspace even
//! when the caller has already cached the means. The window above reads every mode. For
//! pointwise samples, split the projected initial condition with the same longest-horizon
//! resolvent, B = σ(σ − H)⁻¹ y(0). In the full equation this is an exponential average of the
//! lifted state and keeps the conserved modes. Read Q exp(Ht) B with all phases intact, then
//! propagate the missing initial density at the scene's phase (see `transient`). The split is
//! linear and does not assume that any nonzero beat or relaxation rate vanishes.
//! A sum of decaying harmonic modes can finish the transient only when its full matrix
//! mismatch and integrated defect fit the unspent transient tolerance (see `modes`).
//!
//! **The error.** The outputs are the Galerkin projection of the exact operator on whatever space
//! the solves built (the images are A applied to each basis vector), so a solve's residual changes
//! only the space, and the readings measure what that does. Estimate projection error from the
//! larger of two successive changes of the full mean density, including its coherences. Changes
//! of the filtered initial density also participate in the decision. Compare the same statistic at
//! half the space to detect stagnation (see `projection_trend`). An invariant space has no reading to
//! compare: its error is the solves' residual estimate.
//! The reduced decomposition adds rounding, per mode u times its condition
//! ‖s_k‖‖l_k‖ times what the populations hold of it. Both are booked by the caller.

mod band;
mod coarse;
mod paired;
mod transient;
mod modes;

use motion_core::units::{KERNEL_TOLERANCE, UNIT_ROUNDOFF};
use motion_core::{eig_blocks, eig_no_kappa, larger, Lu, Mat, Vector, C64};
use motion_model::Node;
use rayon::prelude::*;
use std::collections::HashMap;

/// A field: per registered harmonic its n × n block (row-major, the model basis), empty where zero; harmonics past
/// its length are zero.
type Field = Vec<Vec<C64>>;

/// The blocks below `share` of the field's norm made zero, the trailing zero blocks let go.
fn trim(x: &mut Field, share: f64, folded: bool) {
    // Sum block norms in index order so thread scheduling cannot change support.
    let norms: Vec<f64> = x.par_iter().map(|row| row.iter().map(|z| z.norm_sqr()).sum()).collect();
    let total: f64 = norms.iter().sum();
    let mass = if folded { total + norms.iter().skip(1).sum::<f64>() } else { total };
    let floor = share * share * mass;
    for (b, norm) in x.iter_mut().zip(norms) {
        if !b.is_empty() && norm <= floor {
            *b = Vec::new();
        }
    }
    while x.last().is_some_and(|b| b.is_empty()) {
        x.pop();
    }
}

/// The run's average of a turning e^{−iΩt} read at T (module documentation, "the outputs"): (1/T)∫₀ᵀ e^{−iΩt} dt =
/// e^{−iΩT/2}·sinc(ΩT/2); 1 where it does not turn.
fn window(omega: f64, t: f64) -> C64 {
    let x = 0.5 * omega * t;
    let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
    C64::cis(-x).scale(sinc)
}

/// One row of −iG and the ranges of the other index that contribute. The same
/// coefficients conjugated give the column of iG† for the right product.
struct ProductRow {
    index: usize,
    coefficients: Vec<(usize, C64)>,
    spans: Vec<std::ops::Range<usize>>,
}

/// G as read by the preconditioner and transient, and the products used in A.
struct Rows {
    n: usize,
    rows: Vec<Vec<(usize, C64)>>,
    /// On the stationary part only, −i(G_ii − G_jj*) in place of the two
    /// diagonal products. The original rows remain available to the solvers.
    free: Vec<C64>,
    full: Vec<ProductRow>,
    optical: Vec<ProductRow>,
}

impl Rows {
    fn of(data: &[C64], ground: &[bool]) -> Rows {
        let n = ground.len();
        let rows: Vec<Vec<_>> = data.chunks_exact(n).map(|row| row.iter().copied().enumerate().filter(|&(_, z)| z != C64::ZERO).collect()).collect();
        // The optical leg of the Schur preconditioner supplies only GE and EG
        // and reads only GG and EE. Thus G must cross between sets, and the
        // free index must belong to the same set as the output row of G.
        let products = |optical: bool| {
            let mut products = Vec::new();
            for (index, row) in rows.iter().enumerate() {
                let coefficients: Vec<_> = row.iter()
                    .filter(|&&(k, _)| !optical || ground[k] != ground[index])
                    .map(|&(k, z)| (k, -C64::I * z))
                    .collect();
                if coefficients.is_empty() {
                    continue;
                }
                let mut spans = Vec::new();
                let mut start = 0;
                for group in ground.chunk_by(|a, b| !optical || a == b) {
                    let end = start + group.len();
                    if !optical || group[0] == ground[index] {
                        spans.push(start..end);
                    }
                    start = end;
                }
                products.push(ProductRow { index, coefficients, spans });
            }
            products
        };
        Rows { n, full: products(false), optical: products(true), rows, free: Vec::new() }
    }
    /// In the stationary part, combine the diagonal left and right products
    /// before multiplication. Equal real energies cancel even for a large
    /// common offset. Both decay rates add. A displaced drive cannot do this:
    /// its two products arrive at different harmonics.
    fn rest(data: &[C64], ground: &[bool]) -> Self {
        let mut r = Self::of(data, ground);
        for row in &mut r.full {
            row.coefficients.retain(|&(k, _)| k != row.index);
        }
        r.full.retain(|row| !row.coefficients.is_empty());
        let diagonal = data.iter().step_by(r.n + 1);
        r.free = diagonal.clone().flat_map(|&a| diagonal.clone().map(move |&b| -C64::I * (a - b.conj()))).collect();
        r
    }

    /// out += −i·G·X, excluding the diagonal when stored in `free`.
    fn left(&self, optical: bool, x: &[C64], out: &mut [C64]) {
        let n = self.n;
        for row in if optical { &self.optical } else { &self.full } {
            for span in &row.spans {
                let at = row.index * n + span.start;
                let dst = &mut out[at..at + span.len()];
                let mut first = 0;
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                for panel in dst.chunks_exact_mut(8) {
                    use std::arch::x86_64::*;
                    // Accumulate eight consecutive columns in four registers,
                    // loading and storing each output once. Products and sums
                    // follow the scalar row's source order without fusion.
                    // SAFETY: panel and input each contain eight C64 values,
                    // each laid out as two f64. No pointer accesses an odd tail.
                    unsafe {
                        let out = panel.as_mut_ptr().cast::<f64>();
                        let mut acc: [__m256d; 4] = std::array::from_fn(|j| _mm256_loadu_pd(out.add(j * 4)));
                        for &(k, a) in &row.coefficients {
                            let at = k * n + span.start + first;
                            let input = x[at..at + 8].as_ptr().cast::<f64>();
                            let (re, im) = (_mm256_set1_pd(a.re), _mm256_set1_pd(a.im));
                            for (j, y) in acc.iter_mut().enumerate() {
                                let src = _mm256_loadu_pd(input.add(j * 4));
                                let product = _mm256_addsub_pd(_mm256_mul_pd(re, src), _mm256_mul_pd(im, _mm256_permute_pd::<5>(src)));
                                *y = _mm256_add_pd(*y, product);
                            }
                        }
                        for (j, y) in acc.into_iter().enumerate() {
                            _mm256_storeu_pd(out.add(j * 4), y);
                        }
                    }
                    first += 8;
                }
                if first < dst.len() {
                    for &(k, a) in &row.coefficients {
                        let src = k * n + span.start;
                        for (y, &v) in dst[first..].iter_mut().zip(&x[src + first..src + span.len()]) {
                            *y = y.mul_add(a, v);
                        }
                    }
                }
            }
        }
    }
    /// out += i·X·G†, with the same diagonal convention. Visit X a row at a time, accumulating each output in
    /// source-index order before writing it back.
    fn right_adjoint(&self, optical: bool, x: &[C64], out: &mut [C64]) {
        let n = self.n;
        for row in if optical { &self.optical } else { &self.full } {
            for span in &row.spans {
                let cols = span.start * n..span.end * n;
                let mut src = x[cols.clone()].chunks_exact(n);
                let mut dst = out[cols].chunks_exact_mut(n);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                while src.len() >= 4 {
                    use std::arch::x86_64::*;
                    let [a, b, c, d] = std::array::from_fn(|_| src.next().unwrap());
                    let [u, v, w, z] = std::array::from_fn(|_| dst.next().unwrap());
                    let j = row.index;
                    // SAFETY: every load/store is one complete C64 (two f64, re
                    // first) at a checked index in a row. Output rows are disjoint.
                    // Four independent sums share the coefficient broadcasts.
                    unsafe {
                        let mut uv = _mm256_loadu2_m128d((&v[j] as *const C64).cast(), (&u[j] as *const C64).cast());
                        let mut wz = _mm256_loadu2_m128d((&z[j] as *const C64).cast(), (&w[j] as *const C64).cast());
                        for &(k, t) in &row.coefficients {
                            let re = _mm256_set1_pd(t.re);
                            let im = _mm256_set1_pd(-t.im);
                            let ab = _mm256_loadu2_m128d((&b[k] as *const C64).cast(), (&a[k] as *const C64).cast());
                            let cd = _mm256_loadu2_m128d((&d[k] as *const C64).cast(), (&c[k] as *const C64).cast());
                            // Keep C64::mul_add's separate products and additions.
                            let mul = |x| _mm256_addsub_pd(_mm256_mul_pd(re, x), _mm256_mul_pd(im, _mm256_permute_pd::<5>(x)));
                            uv = _mm256_add_pd(uv, mul(ab));
                            wz = _mm256_add_pd(wz, mul(cd));
                        }
                        _mm256_storeu2_m128d((&mut v[j] as *mut C64).cast(), (&mut u[j] as *mut C64).cast(), uv);
                        _mm256_storeu2_m128d((&mut z[j] as *mut C64).cast(), (&mut w[j] as *mut C64).cast(), wz);
                    }
                }
                for (src, dst) in src.zip(dst) {
                    let mut sum = dst[row.index];
                    for &(k, a) in &row.coefficients {
                        sum = sum.mul_add(a.conj(), src[k]);
                    }
                    dst[row.index] = sum;
                }
            }
        }
    }
}

#[cfg(test)]
mod product_tests {
    use super::*;

    /// The adjoint gather and left updates retain the original source order
    /// in full rows, optical spans, unaligned starts and short tails.
    #[test]
    fn harmonic_rows_match_scalar_products_bit_for_bit() {
        for n in [1, 3, 4, 5, 8, 9, 17, 32] {
            let ground: Vec<_> = (0..n).map(|i| (2..7).contains(&i) || i >= 16).collect();
            let value = |i: usize| C64::new((i * 23 % 47) as f64 / 11. - 1.3, (i * 13 % 29) as f64 / 9. - 2.1);
            let g: Vec<_> = (0..n * n).map(|i| if i % 3 == 1 { C64::ZERO } else { value(i) }).collect();
            let x: Vec<_> = (0..n * n).map(|i| value(i + 23)).collect();
            let rows = Rows::of(&g, &ground);
            for optical in [false, true] {
                let mut got: Vec<_> = (0..n * n).map(|i| value(i + 51)).collect();
                let mut want = got.clone();
                rows.left(optical, &x, &mut got);
                rows.right_adjoint(optical, &x, &mut got);
                for row in if optical { &rows.optical } else { &rows.full } {
                    for span in &row.spans {
                        for i in span.clone() {
                            for &(k, a) in &row.coefficients {
                                want[row.index * n + i] += a * x[k * n + i];
                            }
                        }
                    }
                }
                for row in if optical { &rows.optical } else { &rows.full } {
                    for span in &row.spans {
                        for i in span.clone() {
                            for &(k, a) in &row.coefficients {
                                want[i * n + row.index] += a.conj() * x[i * n + k];
                            }
                        }
                    }
                }
                for (a, b) in got.iter().zip(&want) {
                    assert_eq!([a.re.to_bits(), a.im.to_bits()], [b.re.to_bits(), b.im.to_bits()], "n={n}, optical={optical}");
                }
            }
        }
    }

    #[test]
    fn search_preserves_the_jump_matrix_to_roundoff_in_norm() {
        let tiny = C64::real(UNIT_ROUNDOFF / 4.0);
        let entries = [(0, 0, C64::ONE), (1, 1, tiny), (1, 2, C64::I), (1, 3, tiny)];
        let kept = search_terms(&entries);
        assert_eq!(kept, vec![entries[0], entries[2]]);
        // Scale matters. The same small terms stay if the whole matrix is weak.
        assert_eq!(search_terms(&entries[1..2]), &entries[1..2]);
    }

    #[test]
    fn projected_optical_products_match_the_full_generator_on_both_diagonal_blocks() {
        // Multiple spans of each kind, complex coefficients, zeros and a non-Hermitian source.
        let ground = [false, true, true, false, true, false, false];
        let n = ground.len();
        let value = |k: usize| C64::new((k % 7) as f64 / 3.0, (k % 11) as f64 / 5.0);
        let g: Vec<_> = (0..n * n).map(|k| if k % 3 == 0 { C64::ZERO } else { value(k) }).collect();
        let rows = Rows::of(&g, &ground);
        for optical in [false, true] {
            let keep = |k: usize| ground[k / n] == ground[k % n];
            let x: Vec<_> = (0..n * n).map(|k| if optical && keep(k) { C64::ZERO } else { value(k + 13) }).collect();
            let mut actual: Vec<_> = (0..n * n).map(|k| value(k + 19)).collect();
            let mut expected = actual.clone();
            rows.left(optical, &x, &mut actual);
            rows.right_adjoint(optical, &x, &mut actual);
            for (o, y) in expected.iter_mut().enumerate() {
                if optical && !keep(o) {
                    continue;
                }
                let (i, j) = (o / n, o % n);
                for k in 0..n {
                    *y = y.mul_add(-C64::I * g[i * n + k], x[k * n + j]);
                }
                for k in 0..n {
                    *y = y.mul_add(C64::I * g[j * n + k].conj(), x[i * n + k]);
                }
            }
            assert_eq!(actual, expected);
        }
    }
}

/// The harmonics registered so far and the displacements the node's elements make between them.
struct Lattice {
    index: HashMap<Vec<i32>, usize>,
    coordinates: Vec<Vec<i32>>,
    /// ω_v (rad/µs): exactly 0 for v = 0.
    omega: Vec<f64>,
    /// Register ±h together. The earlier of the two represents the pair.
    opposite: Vec<usize>,
    /// The displacements (vector, frequency); the first is zero.
    moves: Vec<(Vec<i32>, f64)>,
    /// Per harmonic and displacement the harmonic it reaches, once asked.
    next: Vec<Vec<Option<usize>>>,
    /// Per axis the first axis of the same frequency (`Model::same_frequency_axes`).
    same: Vec<usize>,
}

impl Lattice {
    fn representative(&self, h: usize) -> bool {
        h <= self.opposite[h]
    }

    fn new(same: &[usize]) -> Lattice {
        let zero = vec![0; same.len()];
        Lattice { index: HashMap::from([(zero.clone(), 0)]), coordinates: vec![zero.clone()], omega: vec![0.0], opposite: vec![0], moves: vec![(zero, 0.0)], next: vec![vec![Some(0)]], same: same.to_vec() }
    }
    /// The displacement's index, registered where new; the vector taken modulo the zero-frequency combinations (each
    /// group of axes of one frequency summed on its first axis: a linear map, so every harmonic reached from v = 0 by
    /// such moves is written the same way).
    fn a_move(&mut self, raw: Vec<i32>, frequency: f64) -> usize {
        let mut vector = vec![0; raw.len()];
        for (i, c) in raw.into_iter().enumerate() {
            vector[self.same[i]] += c;
        }
        match self.moves.iter().position(|m| m.0 == vector) {
            Some(d) => d,
            None => {
                self.moves.push((vector, frequency));
                self.moves.len() - 1
            }
        }
    }
    /// Register both signs on first encounter. Use opposite frequencies exactly,
    /// even when later paths would add their increments in a different order.
    fn reach(&mut self, h: usize, d: usize) -> usize {
        if self.next[h].len() < self.moves.len() {
            self.next[h].resize(self.moves.len(), None);
        }
        if let Some(t) = self.next[h][d] {
            return t;
        }
        let vector: Vec<i32> = self.coordinates[h].iter().zip(&self.moves[d].0).map(|(a, b)| a + b).collect();
        let t = match self.index.get(&vector) {
            Some(&t) => t,
            None => {
                let t = self.coordinates.len();
                let minus = vector.iter().map(|x| -x).collect::<Vec<_>>();
                let omega = self.omega[h] + self.moves[d].1;
                self.index.insert(vector.clone(), t);
                self.index.insert(minus.clone(), t + 1);
                self.coordinates.extend([vector, minus]);
                self.omega.extend([omega, -omega]);
                self.opposite.extend([t + 1, t]);
                self.next.extend([Vec::new(), Vec::new()]);
                t
            }
        };
        self.next[h][d] = Some(t);
        t
    }
}

/// One long-time mean (module documentation).
#[derive(Clone, Debug)]
pub struct Mean {
    /// T (µs).
    pub time: f64,
    /// p̄_s(T).
    pub populations: Vec<f64>,
    /// The state at T without the laboratory frame's oscillations (n × n).
    pub density: Mat,
    /// Larger of the last two density changes (an invariant space: the solves' residual estimate).
    pub change: f64,
    /// The reduced decomposition's rounding at T.
    pub rounding: f64,
}

/// The average's outputs (module documentation).
#[derive(Clone, Debug)]
pub struct Averaged {
    /// Per output time the populations p_s(t).
    pub rows: Vec<Vec<f64>>,
    /// Per output time the harmonic solution and transient error estimates before rounding.
    pub changes: Vec<f64>,
    /// Per output time the reduced decomposition's rounding.
    pub roundings: Vec<f64>,
    pub means: Vec<Mean>,
    /// The slowest decay (1/µs) among the Ritz modes the populations hold above `KERNEL_TOLERANCE`; none where
    /// none decays.
    pub slowest: Option<f64>,
    /// The basis' vectors, the harmonics registered, the passes over the shifts, the inner iterations in all (run
    /// record).
    pub columns: usize,
    pub harmonics: usize,
    pub passes: usize,
    pub inner: usize,
    /// Whether the space became invariant (the reduced equation exact).
    pub invariant: bool,
}

/// The node's average (module documentation).
pub struct Average {
    n: usize,
    rest: Rows,
    /// Per slot k ≥ 1 with an element: the displacements +c_k and −c_k, Ĝ_k.
    slots: Vec<(usize, usize, Rows)>,
    /// Per displacement the jumps' elements (target element, source element, Σ L·L̄).
    jumps: Vec<(usize, Vec<Jump>)>,
    /// Per displacement, the terms used only to generate search directions.
    search_jumps: Vec<Vec<Jump>>,
    /// R, the rows the channels land on.
    landed: Vec<usize>,
    lambda: Vec<C64>,
    v: Mat,
    w: Mat,
    v_adjoint: Mat,
    w_adjoint: Mat,
    /// U in the eigenbasis: r² × n², the jumps of one harmonic.
    u: Vec<C64>,
    lattice: Lattice,
    /// Per (shift, harmonic) the factored M.
    factors: HashMap<(usize, usize), Lu>,
    /// The states' frame rates f_s with the model frame (rad/µs).
    rates: Vec<f64>,
    inner: usize,
}

type Jump = (u32, u32, C64);

/// Keep the aggregate Frobenius norm of omitted coefficients at or below one
/// unit roundoff of this displacement's jump matrix. The matrix has one entry
/// per (output, input) after summing channels. The untrimmed defect check and
/// every Galerkin projection still use the complete operator.
fn search_terms(terms: &[Jump]) -> Vec<Jump> {
    if terms.is_empty() {
        return Vec::new();
    }
    let sum = terms.iter().map(|entry| entry.2.norm_sqr()).sum::<f64>();
    if !sum.is_finite() {
        return terms.to_vec();
    }
    let floor = sum / terms.len() as f64 * UNIT_ROUNDOFF.powi(2);
    terms.iter().copied().filter(|entry| entry.2.norm_sqr() >= floor).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Action {
    Full,
    Search,
    Optical,
}

/// One term of A between two harmonics: the rest's own action, a slot's left or right action, a displacement's
/// jumps (indices into `Average::slots` and `Average::jumps`).
#[derive(Clone, Copy)]
enum Term {
    Rest,
    Left(usize),
    Right(usize),
    Jump(usize),
}

/// A · B for n × n row-major slices.
fn product(n: usize, a: &[C64], b: &[C64], out: &mut [C64]) {
    out.fill(C64::ZERO);
    for i in 0..n {
        for k in 0..n {
            let x = a[i * n + k];
            if x == C64::ZERO {
                continue;
            }
            for j in 0..n {
                out[i * n + j] = out[i * n + j].mul_add(x, b[k * n + j]);
            }
        }
    }
}

impl Average {
    /// The average of `node` (module documentation); `rates`: the states' frame rates (`Model::state_lab_rates`);
    /// `same`: per frequency axis the first axis of the same frequency (`Model::same_frequency_axes`), one entry per
    /// axis of the node's beats. Err where the rest generator's decomposition fails.
    pub fn of(node: &Node, rates: Vec<f64>, same: &[usize]) -> Result<Average, String> {
        let n = node.dimension();
        let nn = n * n;
        let beats = node.beats();
        let mut lattice = Lattice::new(same);
        let mut parts: Vec<Vec<C64>> = vec![vec![C64::ZERO; nn]];
        for (k, beat) in beats.iter().enumerate() {
            let d = lattice.a_move(beat.coordinates.clone(), beat.value);
            if parts.len() <= d {
                parts.resize(d + 1, vec![C64::ZERO; nn]);
            }
            for (out, &x) in parts[d].iter_mut().zip(node.generator(k)) {
                *out += x;
            }
        }
        let mut slot_moves = Vec::new();
        for (d, part) in parts.iter().enumerate().skip(1) {
            if part.iter().all(|&z| z == C64::ZERO) {
                continue;
            }
            let (vector, rate) = lattice.moves[d].clone();
            let minus = lattice.a_move(vector.iter().map(|c| -c).collect(), -rate);
            slot_moves.push((d, minus));
        }
        // The jumps: per channel (class, emission axis) every pair of its components' elements, each element on its
        // own beat in that frame.
        let mut sums: Vec<HashMap<(u32, u32), C64>> = vec![HashMap::new()];
        let mut landed = vec![false; n];
        for (ci, class) in node.classes().iter().enumerate() {
            for (ka, a) in class.components.iter().enumerate() {
                let (_, la, _) = node.component(ci, ka);
                for (kb, b) in class.components.iter().enumerate() {
                    if a.axis != b.axis {
                        continue;
                    }
                    let (_, lb, _) = node.component(ci, kb);
                    let (p, q) = (&beats[a.slot as usize], &beats[b.slot as usize]);
                    let vector = p.coordinates.iter().zip(&q.coordinates).map(|(a, b)| a - b).collect();
                    let d = lattice.a_move(vector, p.value - q.value);
                    if sums.len() <= d {
                        sums.resize(d + 1, HashMap::new());
                    }
                    for (&(row_a, col_a), &x) in a.entries.iter().zip(la) {
                        if x == C64::ZERO {
                            continue;
                        }
                        landed[row_a as usize] = true;
                        for (&(row_b, col_b), &y) in b.entries.iter().zip(lb) {
                            if y == C64::ZERO {
                                continue;
                            }
                            let key = ((row_a as usize * n + row_b as usize) as u32, (col_a as usize * n + col_b as usize) as u32);
                            let at = sums[d].entry(key).or_insert(C64::ZERO);
                            *at = at.mul_add(x, y.conj());
                        }
                    }
                }
            }
        }
        let mut jumps: Vec<(usize, Vec<Jump>)> = Vec::new();
        for (d, sum) in sums.into_iter().enumerate() {
            let mut list: Vec<(u32, u32, C64)> = sum.into_iter().filter(|(_, z)| *z != C64::ZERO).map(|((o, i), z)| (o, i, z)).collect();
            list.sort_unstable_by_key(|e| (e.0, e.1));
            if !list.is_empty() {
                jumps.push((d, list));
            }
        }
        let search_jumps = jumps.iter().map(|(_, list)| search_terms(list)).collect();
        let rest = Rows::rest(&parts[0], &landed);
        let slots = slot_moves.into_iter().map(|(d, minus)| (d, minus, Rows::of(&parts[d], &landed))).collect();
        let landed: Vec<usize> = (0..n).filter(|&s| landed[s]).collect();
        let r = landed.len();
        // The kernel's decomposition of the rest generator, block by block: the blocks are the states its elements
        // tie.
        let mut block_of: Vec<usize> = (0..n).collect();
        for b in 0..n {
            for a in 0..n {
                if parts[0][b * n + a] != C64::ZERO && block_of[a] != block_of[b] {
                    let (from, to) = (block_of[a].max(block_of[b]), block_of[a].min(block_of[b]));
                    block_of.iter_mut().filter(|x| **x == from).for_each(|x| *x = to);
                }
            }
        }
        let blocks: Vec<Vec<usize>> = (0..n).filter(|&s| block_of[s] == s).map(|s| (0..n).filter(|&x| block_of[x] == s).collect()).collect();
        let g0 = Mat { rows: n, cols: n, data: parts[0].clone() };
        let (decomposed, _) = eig_blocks(&g0, &blocks).map_err(|e| format!("静止生成元的分块本征分解失败（{} 维，{} 次迭代）", e.dimension, e.iterations))?;
        let mut lambda = vec![C64::ZERO; n];
        let (mut v, mut w) = (Mat::zeros(n, n), Mat::zeros(n, n));
        for (block, e) in decomposed.blocks.iter().zip(&decomposed.eigs) {
            let m = block.len();
            for (kk, &i) in block.iter().enumerate() {
                lambda[i] = e.values[kk] + C64::real(e.centre);
                for (l, &j) in block.iter().enumerate() {
                    v.data[j * n + i] = e.right.data[l * m + kk];
                    w.data[i * n + j] = e.left.data[kk * m + l];
                }
            }
        }
        // U in the eigenbasis: the landed element (p, q) of Σ L ρ L† from ρ = V ρ̃ V†, row (p, q) = Vᵀ·U_pq·V̄.
        let mut u = vec![C64::ZERO; r * r * nn];
        if let Some((_, own)) = jumps.iter().find(|(d, _)| *d == 0) {
            let place: Vec<Option<usize>> = (0..n).map(|s| landed.iter().position(|&x| x == s)).collect();
            let mut plain = vec![C64::ZERO; r * r * nn];
            for &(o, i, z) in own {
                let (p, q) = (place[o as usize / n].expect("a landed row"), place[o as usize % n].expect("a landed row"));
                plain[(p * r + q) * nn + i as usize] = z;
            }
            let v_transpose: Vec<C64> = (0..nn).map(|k| v.data[(k % n) * n + k / n]).collect();
            let v_conj: Vec<C64> = v.data.iter().map(|z| z.conj()).collect();
            let mut half = vec![C64::ZERO; nn];
            for j in 0..r * r {
                product(n, &v_transpose, &plain[j * nn..(j + 1) * nn], &mut half);
                product(n, &half, &v_conj, &mut u[j * nn..(j + 1) * nn]);
            }
        }
        Ok(Average { n, rest, slots, jumps, search_jumps, landed, lambda, v_adjoint: v.adjoint(), w_adjoint: w.adjoint(), v, w, u, lattice, factors: HashMap::new(), rates, inner: 0 })
    }

    /// Diagonal of the constant drive in the model frame, including optical decay.
    fn diagonal(&self) -> Vec<C64> {
        self.rest.rows.iter().enumerate().map(|(i, row)| row.iter().find(|e| e.0 == i).map_or(C64::ZERO, |e| e.1)).collect()
    }

    /// A·x (module documentation), every element as it lies; the harmonics reached are made one by one, each from
    /// the harmonics that reach it.
    fn apply(&mut self, x: &Field) -> Field {
        self.action(x, Action::Full, false)
    }

    /// In optical mode the caller supplies GE/EG and only needs the GG/EE
    /// response to the generator. The diagonal harmonic rotation stays in GE/EG.
    fn action(&mut self, x: &[impl AsRef<[C64]> + Sync], mode: Action, folded: bool) -> Field {
        let optical = mode == Action::Optical;
        let n = self.n;
        let nn = n * n;
        // Per harmonic reached: (the harmonic it comes from, the term).
        let mut reached: Vec<Vec<(usize, Term)>> = vec![Vec::new(); x.len()];
        let mut reach = |lattice: &mut Lattice, h: usize, d: usize, term: Term| {
            let t = lattice.reach(h, d);
            if reached.len() <= t {
                reached.resize(t + 1, Vec::new());
            }
            reached[t].push((h, term));
        };
        for (h, xb) in x.iter().enumerate() {
            if xb.as_ref().is_empty() {
                continue;
            }
            reach(&mut self.lattice, h, 0, Term::Rest);
            for (k, (plus, minus, _)) in self.slots.iter().enumerate() {
                reach(&mut self.lattice, h, *plus, Term::Left(k));
                reach(&mut self.lattice, h, *minus, Term::Right(k));
            }
            if optical {
                continue;
            }
            for (k, (d, _)) in self.jumps.iter().enumerate() {
                reach(&mut self.lattice, h, *d, Term::Jump(k));
            }
        }
        let this = &*self;
        reached
            .par_iter()
            .enumerate()
            .map(|(h, terms)| {
                if terms.is_empty() || folded && !this.lattice.representative(h) {
                    return Vec::new();
                }
                let mut out = vec![C64::ZERO; nn];
                for &(h, term) in terms {
                    let xb = x[h].as_ref();
                    match term {
                        Term::Rest => {
                            if !optical {
                                let turn = C64::new(0.0, this.lattice.omega[h]);
                                debug_assert_eq!(this.rest.free.len(), nn);
                                for ((o, i), &z) in out.iter_mut().zip(xb).zip(&this.rest.free) {
                                    *o = o.mul_add(turn + z, *i);
                                }
                            }
                            this.rest.left(optical, xb, &mut out);
                            this.rest.right_adjoint(optical, xb, &mut out);
                        }
                        Term::Left(k) => this.slots[k].2.left(optical, xb, &mut out),
                        Term::Right(k) => this.slots[k].2.right_adjoint(optical, xb, &mut out),
                        Term::Jump(k) => {
                            let terms = if mode == Action::Search { &this.search_jumps[k] } else { &this.jumps[k].1 };
                            for &(o, i, z) in terms {
                                out[o as usize] = out[o as usize].mul_add(z, xb[i as usize]);
                            }
                        }
                    }
                }
                out
            })
            .collect()
    }

    /// 1/(σ − iω_h + i(λ_a − λ̄_b)) per (a, b).
    fn inverse_diagonal(&self, sigma: f64, h: usize) -> Vec<C64> {
        let n = self.n;
        let shift = C64::new(sigma, -self.lattice.omega[h]);
        let mut k = Vec::with_capacity(n * n);
        for a in 0..n {
            for b in 0..n {
                k.push(C64::ONE / (shift + C64::I * (self.lambda[a] - self.lambda[b].conj())));
            }
        }
        k
    }

    /// The factored M = 1 − U·K·E of one harmonic at one shift (module documentation): E the landed block's
    /// embedding in the eigenbasis, E[ab][(p, q)] = W[a, R_p]·W̄[b, R_q].
    fn factor(&self, sigma: f64, h: usize) -> Result<Lu, String> {
        let n = self.n;
        let nn = n * n;
        let r = self.landed.len();
        let k = self.inverse_diagonal(sigma, h);
        let mut m = Mat::identity(r * r);
        let mut column = vec![C64::ZERO; nn];
        for p in 0..r {
            for q in 0..r {
                for a in 0..n {
                    let wa = self.w.data[a * n + self.landed[p]];
                    for bq in 0..n {
                        column[a * n + bq] = k[a * n + bq] * wa * self.w.data[bq * n + self.landed[q]].conj();
                    }
                }
                let j = p * r + q;
                for i in 0..r * r {
                    let row = &self.u[i * nn..(i + 1) * nn];
                    let s = row.iter().zip(&column).fold(C64::ZERO, |s, (a, b)| s.mul_add(*a, *b));
                    m.data[i * r * r + j] = m.data[i * r * r + j] - s;
                }
            }
        }
        Lu::factor(&m).map(|(lu, _)| lu).map_err(|e| format!("预解的小矩阵奇异（第 {} 列）", e.column))
    }

    /// (σ − A_hh)⁻¹ on one harmonic's block; `lu` its factored M (none where no channel lands).
    fn own_block(&self, sigma: f64, h: usize, lu: Option<&Lu>, bb: &[C64]) -> Vec<C64> {
        let n = self.n;
        let nn = n * n;
        let r = self.landed.len();
        let k = self.inverse_diagonal(sigma, h);
        let (mut t1, mut t2) = (vec![C64::ZERO; nn], vec![C64::ZERO; nn]);
        // b̃ = W b W†, z̃ = K b̃.
        product(n, &self.w.data, bb, &mut t1);
        product(n, &t1, &self.w_adjoint.data, &mut t2);
        for (z, kk) in t2.iter_mut().zip(&k) {
            *z = *z * *kk;
        }
        if let Some(lu) = lu {
            let mut landed = Mat::zeros(r * r, 1);
            for i in 0..r * r {
                let row = &self.u[i * nn..(i + 1) * nn];
                landed.data[i] = row.iter().zip(&t2).fold(C64::ZERO, |s, (a, b)| s.mul_add(*a, *b));
            }
            let (y, _) = lu.solve(&landed);
            for a in 0..n {
                for bq in 0..n {
                    let mut s = C64::ZERO;
                    for p in 0..r {
                        let wa = self.w.data[a * n + self.landed[p]];
                        if wa == C64::ZERO {
                            continue;
                        }
                        let mut inner = C64::ZERO;
                        for q in 0..r {
                            inner = inner.mul_add(y.data[p * r + q], self.w.data[bq * n + self.landed[q]].conj());
                        }
                        s = s.mul_add(wa, inner);
                    }
                    t2[a * n + bq] = t2[a * n + bq].mul_add(k[a * n + bq], s);
                }
            }
        }
        // x = V z̃ V†.
        product(n, &self.v.data, &t2, &mut t1);
        let mut out = vec![C64::ZERO; nn];
        product(n, &t1, &self.v_adjoint.data, &mut out);
        out
    }

    /// The resolvent of one harmonic's own part, (σ − A_hh)⁻¹ on every block of b (module documentation); `pole`
    /// names the shift for the factors' store.
    fn own_resolvent(&mut self, pole: usize, sigma: f64, b: &Field) -> Result<Field, String> {
        if !self.landed.is_empty() {
            let missing: Vec<usize> = (0..b.len()).filter(|&h| !b[h].is_empty() && !self.factors.contains_key(&(pole, h))).collect();
            // Each factor made is work done (`motion_core::alive`): a long average sends no message of its own.
            let made: Vec<Result<Lu, String>> = missing.par_iter().map(|&h| { let lu = self.factor(sigma, h); motion_core::alive::worked(); lu }).collect();
            for (h, lu) in missing.into_iter().zip(made) {
                self.factors.insert((pole, h), lu?);
            }
        }
        let this = &*self;
        Ok(b.par_iter().enumerate().map(|(h, bb)| if bb.is_empty() { Vec::new() } else { this.own_block(sigma, h, this.factors.get(&(pole, h)), bb) }).collect())
    }

    /// The populations at `times` and the means at `horizons` of the state that starts as `rho0` (n × n row-major,
    /// the model basis) (module documentation). Err where a decomposition fails.
    pub fn run(&mut self, rho0: &[C64], times: &[f64], horizons: &[f64]) -> Result<Averaged, String> {
        // A cached mean suppresses its output only. Every request from the app
        // resolves the same pair of horizons, regardless of trajectory duration.
        let anchors = if horizons.is_empty() { &motion_atom::MEAN_HORIZONS_US[..] } else { horizons };
        let shortest = anchors.iter().copied().fold(f64::INFINITY, f64::min);
        let longest = anchors.iter().copied().fold(0.0, f64::max);
        let mut poles = Vec::new();
        let mut t = shortest;
        while t < longest {
            poles.push(1.0 / t);
            t *= 10.0;
        }
        poles.push(1.0 / longest);
        let mut support = 0;
        let coupled = !self.slots.is_empty() || self.jumps.iter().any(|(d, _)| *d != 0);
        let links = coupled.then(|| coarse::Couplings::new(self));
        poles.reverse();
        let mut refined = false;
        let mut count = 0;
        let mut inner_error = 0.0_f64;
        let mut space = Space { basis: Vec::new(), images: Vec::new(), h: Vec::new() };
        let start: Field = vec![rho0.to_vec()];
        space.push(self, start.clone());
        let mut previous: Option<Outputs> = None;
        let (mut passes, mut invariant) = (0, false);
        // The next size the outputs are read at: each reading decomposes H (m³), so the sizes grow by 2^{1/3}, the
        // growth that makes the readings' work in all, against that of the size that turns out to be needed, least
        // in the worst case (x²/(x − 1) at x = growth³ is least at x = 2).
        let mut due = 0usize;
        let mut share = 1.0;
        // The readings that have a change: (the space's size, the outputs' largest change).
        let mut readings: Vec<(usize, f64)> = Vec::new();
        let mut outputs = loop {
            let mut grew = false;
            // Two readings can first be compared once every time scale has been sampled.
            let steps = if count == 0 { poles.len().saturating_sub(1).max(1) } else { 1 };
            for (pole, &sigma) in poles.iter().enumerate().cycle().skip(count % poles.len().max(1)).take(poles.len()) {
                count += 1;
                let mut last = space.basis.last().expect("the start").clone();
                if space.basis.len() > 1 && !last[0].is_empty() {
                    let tr = (0..self.n).fold(C64::ZERO, |x, i| x + last[0][i * self.n + i]);
                    last[0].axpy(-tr, &start[0]);
                }
                // A vector is solved to the tolerance of what it adds to the space: of the share the last one added
                // (what a solve leaves wrong beyond that is all the next vector would be made of), no finer than
                // the share `push` takes as rounding.
                // |Tr X| ≤ √n ‖X‖_F. Reserve this factor for the diagonal readout.
                let floor = UNIT_ROUNDOFF.sqrt();
                let tolerance = if refined { floor } else { larger(KERNEL_TOLERANCE * share / (self.n as f64).sqrt(), floor) };
                let mut x = if let Some(links) = &links {
                    let (solution, estimate) = links.solve(self, sigma, &last, tolerance, &mut support, space.basis.len() == 1)?;
                    inner_error = inner_error.max(estimate);
                    solution
                } else {
                    self.inner += 1;
                    motion_core::alive::worked();
                    self.own_resolvent(pole, sigma, &last)?
                };
                // A traceless correction is preserved by the full operator. Restore the known trace
                // before projection so that the reduced basis cannot mix scalar carriers from
                // different harmonics, even at extremely small nonzero beats.
                for (h, u) in x.iter_mut().enumerate().filter(|(_, u)| !u.is_empty()) {
                    let known = if h == 0 && space.basis.len() == 1 {
                        (0..self.n).fold(C64::ZERO, |a, i| a + last[0][i * self.n + i]).scale(1.0 / sigma)
                    } else { C64::ZERO };
                    let tr = (0..self.n).fold(C64::ZERO, |a, i| a + u[i * self.n + i]);
                    u.axpy(known - tr, &start[0]);
                }
                trim(&mut x, KERNEL_TOLERANCE * tolerance, false);
                let added = space.push(self, x);
                if added > 0.0 {
                    grew = true;
                    share = added;
                }
                if grew && count >= steps {
                    break;
                }
            }
            if grew && space.basis.len() < due {
                continue;
            }
            due = ((space.basis.len() as f64) * 2f64.cbrt()).ceil() as usize;
            passes += 1;
            let mut out = space.outputs(self, &start, times, anchors)?;
            if !grew {
                // No shift adds a vector: the space is invariant to the solves' accuracy, the one error no
                // reading measures.
                invariant = true;
                for mean in &mut out.means {
                    mean.change = inner_error;
                }
                out.changes.fill(inner_error);
                break out;
            }
            if let Some(p) = &previous {
                out.changes_from(p, self.n);
                let change = out.means.iter().fold(out.initial_change, |a, b| larger(a, b.change));
                let size = space.basis.len();
                readings.push((size, change));
                let trend = projection_trend(&readings);
                if trend == Trend::Stalled && coupled && !refined {
                    // A solve's error joins the basis as a direction of its own and moves the slow
                    // Ritz values, which a long mean multiplies by its horizon; no larger space
                    // removes it. Rebuild at the resolution of the orthogonalization itself before
                    // reporting stagnation. Keep the measured harmonic support.
                    refined = true;
                    count = 0;
                    inner_error = 0.0;
                    space = Space { basis: Vec::new(), images: Vec::new(), h: Vec::new() };
                    space.push(self, start.clone());
                    readings.clear();
                    previous = None;
                    due = 0;
                    continue;
                }
                // Solved at the space's resolution, a stall is the projection's own: return it with its change.
                if trend != Trend::Continue {
                    out.cover_previous(p);
                    break out;
                }
            }
            previous = Some(out);
        };
        if horizons.is_empty() {
            outputs.means.clear();
        }
        // A trial mode may touch further neighbours in its defect check. Keep
        // the response statistics independent of the requested readouts.
        let harmonics = self.lattice.coordinates.len();
        if !times.is_empty() {
            let mut remainder = rho0.to_vec();
            remainder.axpy(-C64::ONE, &outputs.filtered);
            let error = transient::correct(self, &remainder, times, &mut outputs.rows, links.as_ref(), support)?;
            for (change, extra) in outputs.changes.iter_mut().zip(error) {
                *change += extra;
            }
            for (i, &t) in times.iter().enumerate() {
                if t == 0.0 {
                    outputs.rows[i] = (0..self.n).map(|s| rho0[s * (self.n + 1)].re).collect();
                    outputs.changes[i] = 0.0;
                    outputs.roundings[i] = 0.0;
                }
            }
        }
        Ok(Averaged {
            rows: outputs.rows,
            changes: outputs.changes,
            roundings: outputs.roundings,
            means: outputs.means,
            slowest: outputs.slowest,
            columns: space.basis.len(),
            harmonics,
            passes,
            inner: self.inner,
            invariant,
        })
    }
}

#[derive(Debug, PartialEq)]
enum Trend { Continue, Settled, Stalled }

/// Two projections can agree at a crossing while a slowly rotating coherence
/// is still unresolved. Require confirmation and compare like with like at
/// half the dimension. An isolated small change is neither convergence nor a
/// baseline against which to declare the next change a stall.
fn projection_trend(readings: &[(usize, f64)]) -> Trend {
    let [.., (_, previous), (size, current)] = readings else { return Trend::Continue };
    let peak = larger(*previous, *current);
    if peak <= KERNEL_TOLERANCE {
        return Trend::Settled;
    }
    let half = readings.windows(2).rev().find(|pair| 2 * pair[1].0 <= *size);
    if *current > KERNEL_TOLERANCE && half.is_some_and(|pair| peak >= larger(pair[0].1, pair[1].1)) {
        return Trend::Stalled;
    }
    Trend::Continue
}

/// The subspace: its orthonormal basis, A's images of it and H = Q†AQ (row-major over the basis, grown with it).
struct Space {
    basis: Vec<Field>,
    images: Vec<Field>,
    h: Vec<Vec<C64>>,
}

/// One pass's outputs.
struct Outputs {
    filtered: Vec<C64>,
    initial_change: f64,
    rows: Vec<Vec<f64>>,
    changes: Vec<f64>,
    roundings: Vec<f64>,
    means: Vec<Mean>,
    slowest: Option<f64>,
}

impl Outputs {
    /// Sets the changes from the pass before.
    fn changes_from(&mut self, before: &Outputs, n: usize) {
        let change = |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0.0, |m, (x, y)| larger(m, (x - y).abs()));
        // A change in B also changes the initial value of the transient. Its
        // contribution to every later observation is bounded by contraction.
        let mut delta = self.filtered.clone();
        delta.axpy(-C64::ONE, &before.filtered);
        let allowance = transient::tail(&delta, n);
        self.initial_change = allowance;
        for ((c, row), old) in self.changes.iter_mut().zip(&self.rows).zip(&before.rows) {
            *c = change(row, old) + allowance;
        }
        for (m, old) in self.means.iter_mut().zip(&before.means) {
            // The diagonal alone misses changing coherences. This also
            // covers the population change in a rotated readout basis.
            let mut delta = m.density.data.clone();
            delta.axpy(-C64::ONE, &old.density.data);
            m.change = transient::tail(&delta, n);
        }
    }

    /// Report the same two changes that decided the projection, separately
    /// for each requested quantity. Keep raw changes until the final read.
    fn cover_previous(&mut self, before: &Outputs) {
        for (m, old) in self.means.iter_mut().zip(&before.means) {
            m.change = larger(m.change, old.change);
        }
        for (c, &old) in self.changes.iter_mut().zip(&before.changes) {
            *c = larger(*c, old);
        }
    }
}

impl Space {
    /// Adds x made orthogonal to the basis (twice) and its image; returns the share of x that was new, zero where
    /// nothing of x is left (less than √u of it: what remains is rounding) and nothing is added.
    fn push(&mut self, average: &mut Average, mut x: Field) -> f64 {
        let before = x.norm();
        if !(before > 0.0) {
            return 0.0;
        }
        for _ in 0..2 {
            for q in &self.basis {
                let c = q.dot(&x);
                x.axpy(-c, q);
            }
        }
        let after = x.norm();
        if !(after > UNIT_ROUNDOFF.sqrt() * before) {
            return 0.0;
        }
        x.scale(1.0 / after);
        let image = average.apply(&x);
        let m = self.basis.len();
        for (row, q) in self.h.iter_mut().zip(&self.basis) {
            row.push(q.dot(&image));
        }
        let mut new: Vec<C64> = self.images.iter().map(|a| x.dot(a)).collect();
        new.push(x.dot(&image));
        debug_assert_eq!(new.len(), m + 1);
        self.h.push(new);
        self.basis.push(x);
        self.images.push(image);
        after / before
    }

    /// The outputs of the reduced equation (module documentation); the changes zero until set. The trace's carrier
    /// joins the basis here, made orthogonal to it (left out where the basis holds it already to rounding).
    fn outputs(&self, average: &mut Average, start: &Field, times: &[f64], horizons: &[f64]) -> Result<Outputs, String> {
        let n = average.n;
        let mut carrier: Field = vec![vec![C64::ZERO; n * n]];
        for s in 0..n {
            carrier[0][s * n + s] = C64::ONE;
        }
        let whole = carrier.norm();
        for _ in 0..2 {
            for q in &self.basis {
                let c = q.dot(&carrier);
                carrier.axpy(-c, q);
            }
        }
        let left = carrier.norm();
        let with_carrier = left > UNIT_ROUNDOFF.sqrt() * whole;
        let mut basis: Vec<&Field> = self.basis.iter().collect();
        let mut h_rows = self.h.clone();
        if with_carrier {
            carrier.scale(1.0 / left);
            let image = average.apply(&carrier);
            for (row, q) in h_rows.iter_mut().zip(&self.basis) {
                row.push(q.dot(&image));
            }
            let mut new: Vec<C64> = self.images.iter().map(|a| carrier.dot(a)).collect();
            new.push(carrier.dot(&image));
            h_rows.push(new);
            basis.push(&carrier);
        }
        let m = basis.len();
        let mut h = Mat::zeros(m, m);
        for (i, row) in h_rows.iter().enumerate() {
            h.data[i * m..(i + 1) * m].copy_from_slice(row);
        }
        let (h_norm, _) = h.norm_frobenius();
        let (e, _) = eig_no_kappa(&h).map_err(|e| format!("约化方程的本征分解失败（{} 维，{} 次迭代）", e.dimension, e.iterations))?;
        // y(0) = Q†X(0); c = S⁻¹y(0).
        let y0: Vec<C64> = basis.iter().map(|q| q.dot(start)).collect();
        let (c, _) = e.left.apply(&y0);
        // A growing Ritz value reflected.
        let theta: Vec<C64> = e.values.iter().map(|z| if z.re > 0.0 { C64::new(-z.re, z.im) } else { *z }).collect();
        // Per harmonic that holds a diagonal: B_v[s][h] = Σ_j (q_j)_v[s, s]·S[j][h]·c_h.
        let harmonics = basis.iter().map(|q| q.len()).max().unwrap_or(0);
        let mut readouts: Vec<(f64, Vec<C64>)> = Vec::new();
        for v in 0..harmonics {
            if basis.iter().all(|q| q.get(v).is_none_or(|b| b.is_empty())) {
                continue;
            }
            let mut b = vec![C64::ZERO; n * m];
            for (j, q) in basis.iter().enumerate() {
                let Some(block) = q.get(v).filter(|b| !b.is_empty()) else { continue };
                for s in 0..n {
                    let d = block[s * n + s];
                    if d == C64::ZERO {
                        continue;
                    }
                    for k in 0..m {
                        b[s * m + k] = b[s * m + k].mul_add(d, e.right.data[j * m + k]);
                    }
                }
            }
            for s in 0..n {
                for k in 0..m {
                    b[s * m + k] = b[s * m + k] * c[k];
                }
            }
            if b.iter().any(|z| *z != C64::ZERO) {
                readouts.push((average.lattice.omega[v], b));
            }
        }
        let weights = |t: f64| -> Vec<C64> { theta.iter().map(|z| z.scale(t).exp()).collect() };
        // The low-pass factor is sigma/(sigma-theta). Its complement has zero trace
        // and is the only part whose pointwise transient needs resolving.
        let sigma = 1.0 / horizons.iter().copied().fold(0.0, f64::max);
        let low: Vec<_> = theta.iter().map(|&z| C64::real(sigma) / (C64::real(sigma) - z)).collect();
        let mut filtered = vec![C64::ZERO; n * n];
        {
            let modes: Vec<_> = low.iter().zip(&c).map(|(&x, &y)| x * y).collect();
            let (state, _) = e.right.apply(&modes);
            for (q, &z) in basis.iter().zip(&state) {
                for block in q.iter().filter(|v| !v.is_empty()) {
                    filtered.axpy(z, block);
                }
            }
        }
        let rows: Vec<Vec<f64>> = times
            .par_iter()
            .map(|&t| {
                let mut w = weights(t);
                for (y, &u) in w.iter_mut().zip(&low) {
                    *y = *y * u;
                }
                let mut p = vec![0.0; n];
                for (omega, b) in &readouts {
                    let phase = C64::cis(-omega * t);
                    for s in 0..n {
                        let sum = b[s * m..(s + 1) * m].iter().zip(&w).fold(C64::ZERO, |a, (x, y)| a.mul_add(*x, *y));
                        p[s] += (phase * sum).re;
                    }
                }
                p
            })
            .collect();
        // The decomposition's rounding: a mode's value moves by u·‖H‖ times its condition ‖s_k‖‖l_k‖, so at t what
        // the populations hold of it moves by that times t; its vectors by u times the condition.
        let condition: Vec<f64> = (0..m)
            .map(|k| {
                let right: f64 = (0..m).map(|j| e.right.data[j * m + k].norm_sqr()).sum();
                let left: f64 = e.left.data[k * m..(k + 1) * m].iter().map(|z| z.norm_sqr()).sum();
                (right * left).sqrt()
            })
            .collect();
        let held: Vec<f64> = (0..m).map(|k| readouts.iter().map(|(_, b)| (0..n).fold(0.0, |a, s| larger(a, b[s * m + k].abs()))).fold(0.0, larger)).collect();
        let rounding = |t: f64| UNIT_ROUNDOFF * (0..m).map(|k| condition[k] * held[k] * (1.0 + h_norm * t) * (theta[k].re * t).exp()).sum::<f64>();
        // The means: the state at T, each element's laboratory turning averaged over the run.
        let means = horizons
            .iter()
            .map(|&t| {
                let w = weights(t);
                // The basis' coefficients at T: y = S·(e^{θT}∘c).
                let scaled: Vec<C64> = w.iter().zip(&c).map(|(a, b)| *a * *b).collect();
                let (y, _) = e.right.apply(&scaled);
                // Every harmonic's element (s, s′) at T, its turning in the laboratory, ω_h + f_s − f_s′, averaged
                // over the run (module documentation, "the outputs").
                let mut density = Mat::zeros(n, n);
                let blocks = basis.iter().map(|q| q.len()).max().unwrap_or(0);
                for hb in 0..blocks {
                    let mut sum = vec![C64::ZERO; n * n];
                    let mut any = false;
                    for (q, yj) in basis.iter().zip(&y) {
                        if let Some(block) = q.get(hb).filter(|b| !b.is_empty()) {
                            any = true;
                            for (x, z) in sum.iter_mut().zip(block) {
                                *x = x.mul_add(*z, *yj);
                            }
                        }
                    }
                    if !any {
                        continue;
                    }
                    let omega = average.lattice.omega[hb];
                    for s in 0..n {
                        for s2 in 0..n {
                            let z = sum[s * n + s2];
                            if z != C64::ZERO {
                                let turning = omega + (average.rates[s] - average.rates[s2]);
                                density.data[s * n + s2] = density.data[s * n + s2].mul_add(z, window(turning, t));
                            }
                        }
                    }
                }
                let populations = (0..n).map(|s| density.data[s * n + s].re).collect();
                Mean { time: t, populations, density, change: 0.0, rounding: rounding(t) }
            })
            .collect();
        // The slowest decay among the modes the populations hold above the tolerance; a mode whose decay over the
        // longest asked time moves no population by the tolerance is conserved over the run, not a relaxation.
        let longest = horizons.iter().copied().fold(0.0, larger);
        let own = readouts.iter().find(|(omega, _)| *omega == 0.0).map(|(_, b)| b);
        let slowest = own.and_then(|b| {
            (0..m)
                .filter(|&k| (0..n).any(|s| b[s * m + k].abs() >= KERNEL_TOLERANCE && -theta[k].re * longest * b[s * m + k].abs() >= KERNEL_TOLERANCE))
                .map(|k| -theta[k].re)
                .min_by(f64::total_cmp)
        });
        Ok(Outputs { filtered, initial_change: 0., changes: vec![0.0; rows.len()], roundings: times.iter().map(|&t| rounding(t)).collect(), rows, means, slowest })
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;

    #[test]
    fn slow_coherences_cannot_settle_at_one_population_crossing() {
        let make = |off: f64| {
            let mut density = Mat::zeros(2, 2);
            density[(0, 0)] = C64::real(0.5);
            density[(1, 1)] = C64::real(0.5);
            density[(0, 1)] = C64::I.scale(off);
            density[(1, 0)] = density[(0, 1)].conj();
            let mean = Mean { time: 1e5, populations: vec![0.5; 2], density, change: 0.0, rounding: 0.0 };
            Outputs {
                filtered: vec![C64::ZERO; 4], initial_change: 0.0, means: vec![mean], slowest: None,
                rows: Vec::new(), changes: Vec::new(), roundings: Vec::new(),
            }
        };
        let first = make(0.0);
        let mut second = make(2.0 * KERNEL_TOLERANCE);
        let mut last = make(2.0 * KERNEL_TOLERANCE);
        second.changes_from(&first, 2);
        last.changes_from(&second, 2);
        assert_eq!(second.means[0].change, 2.0 * KERNEL_TOLERANCE);
        assert_eq!(last.means[0].change, 0.0);
        last.cover_previous(&second);
        assert_eq!(last.means[0].change, second.means[0].change);
    }

    #[test]
    fn projection_needs_confirmation_for_convergence_and_stagnation() {
        let k = KERNEL_TOLERANCE;
        let mut history = vec![(3, 8.0 * k), (4, 0.1 * k)];
        assert_eq!(projection_trend(&history), Trend::Continue);
        // A newly resolved direction is larger than the isolated dip at half size.
        history.extend([(6, 2.0 * k), (8, 3.0 * k)]);
        assert_eq!(projection_trend(&history), Trend::Continue);
        history.push((11, k / 3.0));
        assert_eq!(projection_trend(&history), Trend::Continue);
        history.push((14, k / 2.0));
        assert_eq!(projection_trend(&history), Trend::Settled);
        assert_eq!(projection_trend(&[(3, 2.0 * k), (4, 3.0 * k), (6, 2.0 * k), (8, 3.0 * k)]), Trend::Stalled);
    }
}
