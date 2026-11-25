//! The lattice step, one way for the slow block and the whole sector (spec `16_refold_paths.md` §9): over a cell of
//! length c the generator is G(t) = G_m + (t − t_m)·Ġ about the cell's middle t_m. The frozen part G_m exactly by its
//! eigen-decomposition G_m = V·diag(λ)·V⁻¹; the rest, δ·Ġ, in its eigenbasis's interaction picture by Magnus's first
//! term, the oscillatory integrals elementwise in closed form. The sub-steps split the cell, each with its own middle;
//! their number is read by h/2h (spec §11, e_steps).
//!
//! **The cell's propagator** is taken to the first Magnus term's own order: U = V·(diag(e^{λc}) + Ê)·V⁻¹,
//! Ê_ij = (V⁻¹ĠV)_ij·∫_{−c/2}^{c/2} τ·e^{λ_i(c/2 − τ) + λ_j(c/2 + τ)} dτ, the term Ω₁ carried between the two frozen
//! halves. Written so, each element's integrand is e^{λ_i(c − s) + λ_j s}, s ∈ [0, c], bounded by the slower of the two
//! decays: the factor e^{max(Re λ_i, Re λ_j)·c} is taken out and the rest κ(w) = ∫₀¹ (x − ½)e^{wx}dx has Re w ≤ 0. The
//! exponential e^{Ω₁} of the interaction picture's own term is not formed: its elements grow as e^{|Re(λ_j − λ_i)|c/2}
//! while U stays bounded, so in floating point it overflows, or loses e^{|Re Δλ|c/2} of its digits, wherever the slow
//! block's decays spread over the cell (a long cell, or a stiff block) -- the R1_TWEEZER failure of 2026-11-25. The
//! two differ by ½Ω₁² = O(c⁴Ġ²) a cell, beyond the scheme's second order; h/2h books it (e_steps).
//!
//! Also the path's tangent map on one lab axis (`17_select.md` §2.3): ẏ = (ħ/m)κ, κ̇ = −λy over a stretch of constant
//! curvature λ = ∂²V_loss/∂y² (rad/µs/µm²), in closed form.

use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{eig, Mat, Work, C64, ELEMENTARY};

/// κ(w) = ∫₀¹ (x − ½)·e^{wx} dx = (e^w(w − 2) + w + 2)/(2w²), for Re w ≤ 0 (so |e^w| ≤ 1). The series
/// Σ_{n≥1} wⁿ·n/(2·(n + 2)·(n + 1)·n!) summed to round-off where |w| ≤ 1 (the closed form's cancellation is w²/12 of
/// its terms there); the closed form beyond. Work: a few `ELEMENTARY` or the series' terms.
fn kappa(w: C64) -> C64 {
    if w.abs() <= 1.0 {
        let mut sum = C64::ZERO;
        let mut power = C64::ONE; // wⁿ/n!
        let mut n = 1.0;
        loop {
            power = (power * w).scale(1.0 / n);
            let add = power.scale(n / (2.0 * (n + 1.0) * (n + 2.0)));
            sum += add;
            if add.abs() <= UNIT_ROUNDOFF * sum.abs() {
                return sum;
            }
            n += 1.0;
        }
    }
    let e = w.exp();
    (e * (w - C64::real(2.0)) + w + C64::real(2.0)) / (w * w).scale(2.0)
}

/// κ₂(w) = ∫₀¹ (x − ½)²·e^{wx} dx for Re w ≤ 0: the series Σ_{n≥0} wⁿ/n!·(1/(n + 3) − 1/(n + 2) + 1/(4(n + 1)))
/// summed to round-off where |w| ≤ 1, the closed form ∫(x² − x + ¼)e^{wx} beyond. Work: a few `ELEMENTARY`.
fn kappa2(w: C64) -> C64 {
    if w.abs() <= 1.0 {
        let mut sum = C64::ZERO;
        let mut power = C64::ONE; // wⁿ/n!
        let mut n = 0.0;
        loop {
            let add = power.scale(1.0 / (n + 3.0) - 1.0 / (n + 2.0) + 0.25 / (n + 1.0));
            sum += add;
            if add.abs() <= UNIT_ROUNDOFF * sum.abs() && n > 0.0 {
                return sum;
            }
            n += 1.0;
            power = (power * w).scale(1.0 / n);
        }
    }
    let e = w.exp();
    let one = C64::ONE;
    let inv = one / w;
    let (i0, i1, i2) = {
        let i0 = (e - one) * inv;
        let i1 = (e - i0) * inv;
        let i2 = (e - i1.scale(2.0)) * inv;
        (i0, i1, i2)
    };
    i2 - i1 + i0.scale(0.25)
}

/// ∫_{−c/2}^{c/2} τ²·e^{a(c/2 − τ) + b(c/2 + τ)} dτ with the slower decay taken out: e^{bc}·c³κ₂((a − b)c) where
/// Re b ≥ Re a, e^{ac}·c³κ₂((b − a)c) otherwise. Work: `ELEMENTARY`s, a few.
fn carried2(a: C64, b: C64, c: f64) -> C64 {
    if b.re >= a.re {
        (b.scale(c).exp() * kappa2((a - b).scale(c))).scale(c * c * c)
    } else {
        (a.scale(c).exp() * kappa2((b - a).scale(c))).scale(c * c * c)
    }
}

/// ∫_{−c/2}^{c/2} τ·e^{a(c/2 − τ) + b(c/2 + τ)} dτ with the slower decay taken out: e^{bc}·(−c²κ((a − b)c)) where
/// Re b ≥ Re a, e^{ac}·c²κ((b − a)c) otherwise; bounded by c²·e^{max(Re a, Re b)·c}. Work: `ELEMENTARY`s, a few.
fn carried(a: C64, b: C64, c: f64) -> C64 {
    if b.re >= a.re {
        -(b.scale(c).exp() * kappa((a - b).scale(c))).scale(c * c)
    } else {
        (a.scale(c).exp() * kappa((b - a).scale(c))).scale(c * c)
    }
}

/// The propagator of one cell [t_m − c/2, t_m + c/2] for G(t_m + τ) = G_m + τĠ + ½τ²G̈ (k × k each), by `substeps`
/// equal sub-steps (spec §9: "余下的 δ·一阶 + ½δ²·二阶"). Each sub-step about its own middle: the frozen part's
/// decomposition, U = V·(diag(e^{λc′}) + Ê)·V⁻¹, Ê_ij = (V⁻¹ĠV)_ij·∫τ e^{…} + ½(V⁻¹G̈V)_ij·∫τ² e^{…} (module text).
/// Guarantee: exact for Ġ = G̈ = 0; Magnus's first term to its order otherwise; every element bounded by the cell's
/// slowest decay, for any cell length. Work: per sub-step one eigen-decomposition, the products, counted.
pub(crate) fn propagator(g_mid: &Mat, g_dot: &Mat, g_ddot: &Mat, c: f64, substeps: usize) -> Result<(Mat, Work), String> {
    let k = g_mid.rows;
    let mut work = Work::default();
    let mut u = Mat::identity(k);
    let sub = c / substeps as f64;
    for j in 0..substeps {
        // The sub-step's middle relative to the cell's.
        let offset = -0.5 * c + (j as f64 + 0.5) * sub;
        let mut g = g_mid.clone();
        work += g.add_scaled(C64::real(offset), g_dot);
        work += g.add_scaled(C64::real(0.5 * offset * offset), g_ddot);
        let mut gd = g_dot.clone();
        work += gd.add_scaled(C64::real(offset), g_ddot);
        let (e, w) = eig(&g).map_err(|e| format!("a cell's decomposition did not converge ({e:?})"))?;
        work += w;
        let (a, w1) = Mat::mul(&e.left, &gd);
        let (mut m, w2) = Mat::mul(&a, &e.right);
        let (a2, w3) = Mat::mul(&e.left, g_ddot);
        let (m2, w4) = Mat::mul(&a2, &e.right);
        work += w1 + w2 + w3 + w4;
        for i in 0..k {
            for l in 0..k {
                let (x, y) = (e.values[i], e.values[l]);
                m[(i, l)] = m[(i, l)] * carried(x, y, sub) + (m2[(i, l)] * carried2(x, y, sub)).scale(0.5);
            }
            m[(i, i)] += e.values[i].scale(sub).exp();
        }
        work += Work((k * k) as f64 * 2.0 * ELEMENTARY);
        let (vm, w1) = Mat::mul(&e.right, &m);
        let (step, w2) = Mat::mul(&vm, &e.left);
        let (next, w3) = Mat::mul(&step, &u);
        work += w1 + w2 + w3;
        u = next;
    }
    Ok((u, work))
}

/// The tangent map Φ = [[∂y/∂y, ∂y/∂κ], [∂κ/∂y, ∂κ/∂κ]] of a stretch t at constant curvature λ (rad/µs/µm²) on one
/// axis: x = (ħ/m)λt², Φ = [[C(x), (ħ/m)t·S(x)], [−λt·S(x), C(x)]], C = cos √x, S = sin √x/√x (cosh, sinh for x < 0),
/// entire in x. Guarantee: det Φ = 1 to round-off. Work: a few `ELEMENTARY`.
pub(crate) fn tangent(lambda: f64, t: f64, hbar_over_mass: f64) -> [[f64; 2]; 2] {
    let x = hbar_over_mass * lambda * t * t;
    let (c, s) = if x.abs() <= 1.0 {
        // Σ (−x)^k/(2k)! and Σ (−x)^k/(2k+1)! to round-off.
        let (mut c, mut s, mut tc, mut ts, mut k): (f64, f64, f64, f64, f64) = (0.0, 0.0, 1.0, 1.0, 0.0);
        loop {
            c += tc;
            s += ts;
            if tc.abs() <= UNIT_ROUNDOFF * c.abs() && ts.abs() <= UNIT_ROUNDOFF * s.abs() {
                break;
            }
            k += 1.0;
            tc *= -x / ((2.0 * k - 1.0) * (2.0 * k));
            ts *= -x / ((2.0 * k) * (2.0 * k + 1.0));
        }
        (c, s)
    } else if x > 0.0 {
        let r = x.sqrt();
        (r.cos(), r.sin() / r)
    } else {
        let r = (-x).sqrt();
        (r.cosh(), r.sinh() / r)
    };
    [[c, hbar_over_mass * t * s], [-lambda * t * s, c]]
}

/// The 2 × 2 product A·B.
pub(crate) fn times(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

#[cfg(test)]
mod tests;
