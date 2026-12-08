//! The momentum diffusion (spec `14_step.md` §7; owner of "动量扩散的二次型", `20_ownership.md` §1).
//!
//! - **The quadratic form**, read each step on the middle state x_m and added to κ along the trajectory's own Brownian
//!   path (`brownian.rs`). Per jump source (class, and part on a split model) with u_a = L_{c,a}x and its gradient:
//!   the rate r = Σ‖u_a‖², the absorption's mean m_i = Σ Im⟨u_a|∂_iu_a⟩ and second moment C_ij = Σ Re⟨∂_iu_a|∂_ju_a⟩.
//!   A jump carries the conditional mean k = m/r as far as one photon's momentum goes (`photon.rs`), so the step
//!   carries the rest: the force F_s = m − r·k and the second moment's rate C − r·kkᵀ (positive semidefinite by
//!   Cauchy–Schwarz). G's models are all-ground: no fast part K_f 【R3 §2.2】.
//! - The rate is factored (`factor`) and put through the step's Brownian increment and first moment in the reference's
//!   flow (`spreading`).

use motion_core::larger;
use crate::photon::{ChannelLayout, StateArea, StateSide};
use crate::reference::{dot, stumpff, stumpff3, Reference};
use motion_core::units::rounding;
use motion_core::{Mat3, Vec3, Work, C64, DIVISION};
use motion_model::Class;

thread_local! {
    /// The diffusion pass's work area on this thread (`diffusion`): one channel's u = Lx and its three gradients ∂_iu,
    /// 8 numbers a state (`LANES`); the sources met, ((class, part, landing part), Σ‖u‖², Σ Im⟨u|∂_iu⟩); and every slot's phase times
    /// every x_a (slot k, state a at k·n + a) -- sized by the step at hand and kept from step to step (no fixed
    /// capacity, no allocation once grown). No number carries from one call to the next.
    #[allow(clippy::type_complexity)]
    static AREA: std::cell::RefCell<(Vec<f64>, Vec<((usize, Option<usize>, Option<usize>), f64, [f64; 3])>, Vec<C64>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Where a state b's numbers lie in the work area, from 8b: the real parts of (u, ∂_yu, ∂_xu, ∂_zu), then their
/// imaginary parts -- the order a pair of vectors (u, ∂_xu), (∂_yu, ∂_zu) unpacks into, so the element pass needs no
/// lane crossing; LANES[w] is the lane of u (w = 0) and ∂_wu (w = 1, 2, 3 for x, y, z).
const LANES: [usize; 4] = [0, 2, 1, 3];

/// The step's momentum diffusion on the middle state x (spec §7), in one pass over the jump elements of the middle
/// node (`jumps`, `Node::jumps`): per channel u = Lx and ∂_iu summed straight from the elements, each by its slot's
/// phase times x_a (each such product made once a call, not once an element: the same number)
/// (`ChannelLayout::elements`; no channels gathered first -- LIMIT_F §37.2, the research's
/// `diffusion_gathered` on its fused pass), r, m and C_ij = Σ Re⟨∂_iu|∂_ju⟩/‖x‖² from the same numbers, on this thread's
/// work area (`AREA`), sized by n and the sources met; the element and state passes four numbers a vector where the
/// build has AVX2, each lane the scalar operators' own products and sums in their order (the same numbers either
/// way). Owner: "动量扩散的二次型". Precondition: `layout` the model's, `jumps` a node of it, `phases[k]` slot k's
/// phase at the middle, x on P (every element's b and a below n). Returns the second moment's rate C = 2D (1/µm²/µs,
/// symmetric positive semidefinite to round-off), the force F_s the jumps do not carry (1/µm/µs), and the size its
/// entries are summed from (for `factor`'s rounding). Work: counted by the step (its end's).
pub(crate) fn diffusion(layout: &ChannelLayout, jumps: (&[C64], &[[C64; 3]]), phases: &[C64], classes: &[Class], x: &[C64], state: StateSide) -> (Mat3, Vec3, f64) {
    AREA.with(|area| {
        let (u, srcs, times) = &mut *area.borrow_mut();
        diffusion_in(layout, jumps, phases, classes, x, (u, srcs, times), state)
    })
}

thread_local! {
    /// A split model's dressed state per part (`StateChannels::dressed`).
    static STATE: std::cell::RefCell<StateArea> = std::cell::RefCell::new(StateArea::default());
}

/// `diffusion` on the work area (u, the sources, the phases times x).
#[allow(clippy::type_complexity)]
fn diffusion_in(layout: &ChannelLayout, jumps: (&[C64], &[[C64; 3]]), phases: &[C64], classes: &[Class], x: &[C64], area: (&mut Vec<f64>, &mut Vec<((usize, Option<usize>, Option<usize>), f64, [f64; 3])>, &mut Vec<C64>), state: StateSide) -> (Mat3, Vec3, f64) {
    let (u, srcs, times) = area;
    let n = x.len();
    let (values, gradients) = jumps;
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    // C's six entries in the state pass's order: (01, 11, 00, 22) and (02, 12).
    let mut sums = [0.0f64; 6];
    let mut drift = [0.0; 3];
    srcs.clear();
    u.clear();
    u.resize(8 * n, 0.0);
    times.clear();
    times.extend(phases.iter().flat_map(|&phase| x.iter().map(move |&xa| phase * xa)));
    if let Some((sc, s, ds)) = state {
        STATE.with(|area| {
            let dressed = &mut *area.borrow_mut();
            for b in 0..sc.parts {
                sc.dressed(b, (s, ds), phases, x, dressed);
                for ((class, _, r), list) in &sc.groups {
                    u.fill(0.0);
                    for &(j, slot, row, a) in list {
                        if !dressed.live[a as usize] {
                            continue;
                        }
                        let at = slot as usize * n + a as usize;
                        let row = row as usize;
                        let v = values[j as usize];
                        if dressed.turned[a as usize] {
                            gather_turned(&mut u[8 * row..8 * row + 8], dressed.ty[at], v, &gradients[j as usize], &dressed.tz[at]);
                        } else {
                            gather(&mut u[8 * row..8 * row + 8], dressed.ty[at], v, &gradients[j as usize]);
                        }
                    }
                    let (rr, m) = moments(u, n, norm, &mut sums);
                    let source = (*class, Some(b), Some(*r));
                    let k = srcs.iter().position(|q| q.0 == source).unwrap_or_else(|| {
                        srcs.push((source, 0.0, [0.0; 3]));
                        srcs.len() - 1
                    });
                    srcs[k].1 += rr;
                    for i in 0..3 {
                        srcs[k].2[i] += m[i];
                    }
                }
            }
        });
    }
    for o in (0..layout.count()).filter(|_| state.is_none()) {
        let (source, _, list) = layout.elements(o);
        u.fill(0.0);
        for &(j, slot, b, a) in list {
            debug_assert!((a as usize) < n, "an element's source {a} beyond the {n} states");
            let t = times[slot as usize * n + a as usize];
            let b = b as usize;
            gather(&mut u[8 * b..8 * b + 8], t, values[j as usize], &gradients[j as usize]);
        }
        let (r, m) = moments(u, n, norm, &mut sums);
        let k = srcs.iter().position(|q| q.0 == source).unwrap_or_else(|| {
            srcs.push((source, 0.0, [0.0; 3]));
            srcs.len() - 1
        });
        srcs[k].1 += r;
        for i in 0..3 {
            srcs[k].2[i] += m[i];
        }
    }
    let [s01, s11, s00, s22, s02, s12] = sums;
    let mut c2 = [[s00, s01, s02], [s01, s11, s12], [s02, s12, s22]];
    let mut scale = (0..3).map(|a| c2[a][a].abs()).fold(0.0_f64, larger);
    for &((class, _, _), r, m) in srcs.iter() {
        if r == 0.0 {
            continue;
        }
        let (r, m) = (r / norm, m.map(|v| v / norm));
        let mut k = m.map(|v| v / r);
        let size = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
        let cap = classes[class].absorbed;
        if size > cap {
            k = k.map(|v| v * cap / size);
        }
        for i in 0..3 {
            drift[i] += m[i] - r * k[i];
            for j in 0..3 {
                c2[i][j] -= r * k[i] * k[j];
                scale = scale.max(r * k[i] * k[i]);
            }
        }
    }
    (c2, drift, scale)
}

/// One element into a state's 8 numbers `u` (`LANES`): u += t·value, ∂_wu += t·g_w.
#[inline(always)]
fn gather(u: &mut [f64], t: C64, value: C64, g: &[C64; 3]) {
    assert!(u.len() == 8);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: u holds 8 numbers (above); C64 is two f64 side by side (`repr(C)`), g three of them; the build has AVX2.
    unsafe {
        simd::gather(u.as_mut_ptr(), t, value, g)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    gather_by_numbers(u, t, value, g)
}

/// One element of a split model's channel into a state's 8 numbers `u` (`LANES`), where S reaches the element's
/// column: u += t·value, ∂_wu += t·g_w + value·z_w (t = phase·y, z = phase·(−∂S P_b x), `StateChannels::dressed`),
/// summed before the one addition to `u`.
#[inline(always)]
fn gather_turned(u: &mut [f64], t: C64, value: C64, g: &[C64; 3], z: &[C64; 3]) {
    assert!(u.len() == 8);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: u holds 8 numbers (above); C64 is two f64 side by side (`repr(C)`), g and z three of them; AVX2 in the build.
    unsafe {
        simd::gather_turned(u.as_mut_ptr(), t, value, g, z)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        gather_by_numbers(u, t, value, g);
        gather_by_numbers(u, value, C64::ZERO, z);
    }
}

/// `gather` number by number (the build without AVX2, and the vector pass's reference).
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2", not(test)), allow(dead_code))]
fn gather_by_numbers(u: &mut [f64], t: C64, value: C64, g: &[C64; 3]) {
    for (w, s) in [value, g[0], g[1], g[2]].into_iter().enumerate() {
        let l = LANES[w];
        let v = C64::new(u[l], u[4 + l]).mul_add(t, s);
        (u[l], u[4 + l]) = (v.re, v.im);
    }
}

/// One channel's state pass on its u (`LANES`, n states): its r = Σ‖u‖² and m_i = Σ Im⟨u|∂_iu⟩, and Re⟨∂_iu|∂_ju⟩/‖x‖²
/// added state by state to `sums` (C's entries in (01, 11, 00, 22, 02, 12)).
#[inline]
fn moments(u: &[f64], n: usize, norm: f64, sums: &mut [f64; 6]) -> (f64, [f64; 3]) {
    assert!(u.len() >= 8 * n);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: u holds 8n numbers (above); the build has AVX2.
    unsafe {
        simd::moments(u.as_ptr(), n, norm, sums)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    moments_by_numbers(u, n, norm, sums)
}

/// `moments` number by number (the build without AVX2, and the vector pass's reference).
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2", not(test)), allow(dead_code))]
fn moments_by_numbers(u: &[f64], n: usize, norm: f64, sums: &mut [f64; 6]) -> (f64, [f64; 3]) {
    let (mut r, mut m) = (0.0, [0.0; 3]);
    for p in 0..n {
        let at = |w: usize| C64::new(u[8 * p + LANES[w]], u[8 * p + 4 + LANES[w]]);
        let (a, d) = (at(0), [at(1), at(2), at(3)]);
        r += a.norm_sqr();
        for i in 0..3 {
            m[i] += (a.conj() * d[i]).im;
        }
        let c = |i: usize, j: usize| (d[i].conj() * d[j]).re / norm;
        for (s, (i, j)) in sums.iter_mut().zip([(0, 1), (1, 1), (0, 0), (2, 2), (0, 2), (1, 2)]) {
            *s += c(i, j);
        }
    }
    (r, m)
}

/// The element and state passes on 256-bit vectors, each lane the scalar operators' products and sums in their order:
/// a product t·s is (t.re·s.re − t.im·s.im, t.re·s.im + t.im·s.re), `C64`'s; Re(ā·b) = a.re·b.re + a.im·b.im and
/// Im(ā·b) = a.re·b.im − a.im·b.re, what `C64`'s conjugate and product give (a negated product added is the product
/// subtracted, exactly); products commute exactly.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod simd {
    use motion_core::C64;
    use std::arch::x86_64::*;

    /// u (8 numbers, `super::LANES`) += t·(value, g₀, g₁, g₂).
    #[inline(always)]
    pub(super) unsafe fn gather(u: *mut f64, t: C64, value: C64, g: &[C64; 3]) {
        let g = g.as_ptr() as *const f64;
        let first = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(&value as *const C64 as *const f64)), _mm_loadu_pd(g));
        let second = _mm256_loadu_pd(g.add(2));
        let (re, im) = (_mm256_unpacklo_pd(first, second), _mm256_unpackhi_pd(first, second));
        let (tr, ti) = (_mm256_set1_pd(t.re), _mm256_set1_pd(t.im));
        let pr = _mm256_sub_pd(_mm256_mul_pd(tr, re), _mm256_mul_pd(ti, im));
        let pi = _mm256_add_pd(_mm256_mul_pd(tr, im), _mm256_mul_pd(ti, re));
        _mm256_storeu_pd(u, _mm256_add_pd(_mm256_loadu_pd(u), pr));
        _mm256_storeu_pd(u.add(4), _mm256_add_pd(_mm256_loadu_pd(u.add(4)), pi));
    }

    /// u (8 numbers, `super::LANES`) += t·(value, g₀, g₁, g₂) + value·(0, z₀, z₁, z₂).
    #[inline(always)]
    pub(super) unsafe fn gather_turned(u: *mut f64, t: C64, value: C64, g: &[C64; 3], z: &[C64; 3]) {
        let (g, z) = (g.as_ptr() as *const f64, z.as_ptr() as *const f64);
        let first = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(&value as *const C64 as *const f64)), _mm_loadu_pd(g));
        let second = _mm256_loadu_pd(g.add(2));
        let (re, im) = (_mm256_unpacklo_pd(first, second), _mm256_unpackhi_pd(first, second));
        let (tr, ti) = (_mm256_set1_pd(t.re), _mm256_set1_pd(t.im));
        let pr = _mm256_sub_pd(_mm256_mul_pd(tr, re), _mm256_mul_pd(ti, im));
        let pi = _mm256_add_pd(_mm256_mul_pd(tr, im), _mm256_mul_pd(ti, re));
        let first = _mm256_insertf128_pd::<1>(_mm256_setzero_pd(), _mm_loadu_pd(z));
        let second = _mm256_loadu_pd(z.add(2));
        let (re, im) = (_mm256_unpacklo_pd(first, second), _mm256_unpackhi_pd(first, second));
        let (vr, vi) = (_mm256_set1_pd(value.re), _mm256_set1_pd(value.im));
        let qr = _mm256_sub_pd(_mm256_mul_pd(vr, re), _mm256_mul_pd(vi, im));
        let qi = _mm256_add_pd(_mm256_mul_pd(vr, im), _mm256_mul_pd(vi, re));
        _mm256_storeu_pd(u, _mm256_add_pd(_mm256_loadu_pd(u), _mm256_add_pd(pr, qr)));
        _mm256_storeu_pd(u.add(4), _mm256_add_pd(_mm256_loadu_pd(u.add(4)), _mm256_add_pd(pi, qi)));
    }

    /// `super::moments` on n states of u: per state the real parts re = (a, y, x, z) and imaginary parts im; lanes 1–3
    /// of re·re + im·im are yy, xx, zz, of the in-lane swap's product lane 2 is xz, of (·, x, ·, y)'s lanes 1, 3 are xy,
    /// yz; divided by ‖x‖² in one vector (xy, yy, xx, zz) and one pair (xz, yz).
    #[inline]
    pub(super) unsafe fn moments(u: *const f64, n: usize, norm: f64, sums: &mut [f64; 6]) -> (f64, [f64; 3]) {
        let by = _mm256_set1_pd(norm);
        let mut wide = _mm256_loadu_pd(sums.as_ptr());
        let mut pair = _mm_loadu_pd(sums.as_ptr().add(4));
        let (mut r, mut m) = (_mm256_setzero_pd(), _mm256_setzero_pd());
        for p in 0..n {
            let at = u.add(8 * p);
            let (re, im) = (_mm256_loadu_pd(at), _mm256_loadu_pd(at.add(4)));
            let squares = _mm256_add_pd(_mm256_mul_pd(re, re), _mm256_mul_pd(im, im));
            r = _mm256_add_pd(r, squares);
            m = _mm256_add_pd(m, _mm256_sub_pd(_mm256_mul_pd(_mm256_broadcast_sd(&*at), im), _mm256_mul_pd(_mm256_broadcast_sd(&*at.add(4)), re)));
            let (sr, si) = (_mm256_permute_pd::<0b0101>(re), _mm256_permute_pd::<0b0101>(im));
            let swapped = _mm256_add_pd(_mm256_mul_pd(re, sr), _mm256_mul_pd(im, si));
            let (qr, qi) = (_mm256_permute4x64_pd::<0b01_10_10_00>(re), _mm256_permute4x64_pd::<0b01_10_10_00>(im));
            let crossed = _mm256_blend_pd::<0b0100>(_mm256_add_pd(_mm256_mul_pd(re, qr), _mm256_mul_pd(im, qi)), swapped);
            let first = _mm256_blend_pd::<0b0001>(squares, _mm256_permute_pd::<0b0101>(crossed));
            wide = _mm256_add_pd(wide, _mm256_div_pd(first, by));
            pair = _mm_add_pd(pair, _mm_div_pd(_mm256_extractf128_pd::<1>(crossed), _mm256_castpd256_pd128(by)));
        }
        _mm256_storeu_pd(sums.as_mut_ptr(), wide);
        _mm_storeu_pd(sums.as_mut_ptr().add(4), pair);
        let (mut rl, mut ml) = ([0.0; 4], [0.0; 4]);
        _mm256_storeu_pd(rl.as_mut_ptr(), r);
        _mm256_storeu_pd(ml.as_mut_ptr(), m);
        (rl[0], [ml[2], ml[1], ml[3]])
    }
}

/// A factor Λ of a second-moment rate C, ΛΛᵀ = C (positive semidefinite): the Cholesky factor with complete
/// pivoting, ended at a pivot within its rounding -- C's entries err by at most γ_N·S (S = `scale`, N = `links` the
/// operations behind an entry), so ‖ΔC‖₂ ≤ 3γ_N S, and after r columns a pivot moves by at most ‖ΔC‖₂(1 + ‖W‖₂²),
/// ‖W‖₂² ≤ (3 − r)(4^r − 1)/3 (Higham, Accuracy and Stability, Lemma 10.13): a largest pivot within that is no
/// direction of C, nor the rest. Work: about 30 + 3 `DIVISION`.
pub(crate) fn factor(rate: &Mat3, scale: f64, links: usize) -> (Mat3, Work) {
    let mut c = *rate;
    let (mut order, mut l) = ([0usize, 1, 2], [[0.0; 3]; 3]);
    for r in 0..3 {
        let largest = (r..3).max_by(|&x, &y| c[order[x]][order[x]].total_cmp(&c[order[y]][order[y]])).expect("an axis");
        order.swap(r, largest);
        let p = order[r];
        let moved = 3.0 * rounding(links) * scale * (1.0 + ((3 - r) * (4_usize.pow(r as u32) - 1)) as f64 / 3.0);
        if c[p][p].is_nan() || moved.is_nan() {
            return ([[f64::NAN; 3]; 3], Work(30.0));
        }
        if !(c[p][p] > moved) {
            break;
        }
        let root = c[p][p].sqrt();
        l[p][r] = root;
        for &i in &order[r + 1..] {
            l[i][r] = c[i][p] / root;
        }
        for &i in &order[r + 1..] {
            for &k in &order[r + 1..] {
                c[i][k] -= l[i][r] * l[k][r];
            }
        }
    }
    (l, Work(30.0 + 3.0 * DIVISION))
}

/// A diffusion's part of a step in the reference's flow: from ΛΔW and ΛΔZ (lab axes) the kick and the displacement
/// over ħ/m at the step's middle that end the step as the force Λ dW/ds spread over it does -- per principal axis,
/// x = (ħ/m)λτ², the increment by √((1 + c₁(x))/2) and the first moment by √(6c₃(x)); both 1 in free flight and
/// valid on a hyperbolic axis (c₁, c₃ entire). The energy the diffusion puts in is then (ħ/m)tr(C)τ/2 in the mean at
/// any ωτ, as a white force's in a harmonic well. Work: 3 Stumpff evaluations + 40.
pub(crate) fn spreading(reference: &Reference, hbar_over_mass: f64, tau: f64, increment: &Vec3, moment: &Vec3) -> (Vec3, Vec3) {
    let (mut push, mut shift) = ([0.0; 3], [0.0; 3]);
    for (e, lambda) in reference.axes.iter().zip(&reference.curvatures) {
        let x = hbar_over_mass * lambda * tau * tau;
        let kick = (0.5 * (1.0 + stumpff(x).1)).sqrt() * dot(e, increment);
        let lever = (6.0 * stumpff3(x)).sqrt() * dot(e, moment);
        for a in 0..3 {
            push[a] += kick * e[a];
            shift[a] += lever * e[a];
        }
    }
    (push, shift)
}

/// Λ·v.
pub(crate) fn through(l: &Mat3, v: &Vec3) -> Vec3 {
    std::array::from_fn(|a| l[a][0] * v[0] + l[a][1] * v[1] + l[a][2] * v[2])
}

#[cfg(test)]
mod tests;
