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
use crate::photon::ChannelLayout;
use crate::reference::{dot, stumpff, stumpff3, Reference};
use motion_core::units::rounding;
use motion_core::{Mat3, Vec3, Work, C64, DIVISION};
use motion_model::Class;

/// The step's momentum diffusion on the middle state x (spec §7), in one pass over the jump elements of the middle
/// node (`jumps`, `Node::jumps`): per channel u = Lx and ∂_iu summed straight from the elements, each by its slot's
/// phase times x_a (`ChannelLayout::elements`; no channels gathered first -- LIMIT_F §37.2, the research's
/// `diffusion_gathered` on its fused pass), r, m and C_ij = Σ Re⟨∂_iu|∂_ju⟩/‖x‖² from the same numbers. Owner:
/// "动量扩散的二次型". Precondition: `layout` the model's, `jumps` a node of it, `phases[k]` slot k's phase at the
/// middle, at most 16 states and 16 sources. Returns the second moment's rate C = 2D (1/µm²/µs, symmetric positive
/// semidefinite to round-off), the force F_s the jumps do not carry (1/µm/µs), and the size its entries are summed from
/// (for `factor`'s rounding). Work: counted by the step (its end's).
pub(crate) fn diffusion(layout: &ChannelLayout, jumps: (&[C64], &[[C64; 3]]), phases: &[C64], classes: &[Class], x: &[C64]) -> (Mat3, Vec3, f64) {
    let n = x.len();
    let (values, gradients) = jumps;
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let mut c2 = [[0.0f64; 3]; 3];
    let mut drift = [0.0; 3];
    let mut srcs: [(usize, Option<usize>, f64, [f64; 3]); 16] = [(usize::MAX, None, 0.0, [0.0; 3]); 16];
    let mut ns = 0usize;
    for o in 0..layout.count() {
        let (class, part, _, list) = layout.elements(o);
        let mut u = [[C64::ZERO; 16]; 4];
        for &(j, slot, b, a) in list {
            let t = phases[slot as usize] * x[a as usize];
            let (j, b) = (j as usize, b as usize);
            u[0][b] = u[0][b].mul_add(t, values[j]);
            let g = &gradients[j];
            for w in 0..3 {
                u[1 + w][b] = u[1 + w][b].mul_add(t, g[w]);
            }
        }
        let (mut r, mut m) = (0.0, [0.0; 3]);
        for p in 0..n {
            r += u[0][p].norm_sqr();
            for i in 0..3 {
                m[i] += (u[0][p].conj() * u[1 + i][p]).im;
                for j in i..3 {
                    c2[i][j] += (u[1 + i][p].conj() * u[1 + j][p]).re / norm;
                }
            }
        }
        let k = (0..ns).position(|q| srcs[q].0 == class && srcs[q].1 == part).unwrap_or_else(|| {
            srcs[ns] = (class, part, 0.0, [0.0; 3]);
            ns += 1;
            ns - 1
        });
        srcs[k].2 += r;
        for i in 0..3 {
            srcs[k].3[i] += m[i];
        }
    }
    for i in 0..3 {
        for j in 0..i {
            c2[i][j] = c2[j][i];
        }
    }
    let mut scale = (0..3).map(|a| c2[a][a].abs()).fold(0.0_f64, larger);
    for &(class, _, r, m) in &srcs[..ns] {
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
