//! The lattice step, one way for the slow block and the whole sector (spec `16_refold_paths.md` §9): over a cell of
//! length c the generator is G(t) = G_m + (t − t_m)·Ġ about the cell's middle t_m. The frozen part G_m exactly by its
//! eigen-decomposition G_m = V·diag(λ)·V⁻¹; the rest in the interaction picture about t_m by Magnus's first term,
//! Ω̂_ij = (V⁻¹ĠV)_ij·g(λ_j − λ_i), g(a) = ∫_{−c/2}^{c/2} τe^{aτ}dτ elementwise in closed form; the cell's propagator
//! U = V·e^{λc/2}·e^{Ω̂}·e^{λc/2}·V⁻¹. The sub-steps split the cell, each with its own middle; their number is read by
//! h/2h (spec §11, e_steps).
//!
//! Also the path's tangent map on one lab axis (`17_select.md` §2.3): ẏ = (ħ/m)κ, κ̇ = −λy over a stretch of constant
//! curvature λ = ∂²V_loss/∂y² (rad/µs/µm²), in closed form.

use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{eig, expm_eig, Mat, Work, C64, ELEMENTARY};

/// h(z) = ∫_{−1}^{1} x e^{zx} dx = 2(z cosh z − sinh z)/z² (so g(a) = (c/2)²·h(ac/2)). The series Σ_{n odd}
/// 2zⁿ/(n!(n + 2)) summed to round-off where |z| ≤ 1 (the closed form's cancellation is z²/3 of its terms there);
/// the closed form beyond. Work: a few `ELEMENTARY` or the series' terms.
fn h(z: C64) -> C64 {
    let m = z.abs();
    if m <= 1.0 {
        let z2 = z * z;
        let mut term = z; // zⁿ/n! at n = 1
        let mut sum = C64::ZERO;
        let mut n = 1.0;
        loop {
            let add = term.scale(2.0 / (n + 2.0));
            sum += add;
            if add.abs() <= UNIT_ROUNDOFF * sum.abs() {
                return sum;
            }
            term = term * z2;
            term = term.scale(1.0 / ((n + 1.0) * (n + 2.0)));
            n += 2.0;
        }
    }
    let ep = z.exp();
    let em = (-z).exp();
    let cosh = (ep + em).scale(0.5);
    let sinh = (ep - em).scale(0.5);
    (z * cosh - sinh).scale(2.0) / (z * z)
}

/// The propagator of one cell [t_m − c/2, t_m + c/2] for G_m and Ġ (k × k each), by `substeps` equal sub-steps
/// (spec §9). Guarantee: exact for Ġ = 0; Magnus's first term otherwise. Work: per sub-step one eigen-decomposition
/// of G_m′ and one of Ω̂, the products, counted.
pub(crate) fn propagator(g_mid: &Mat, g_dot: &Mat, c: f64, substeps: usize) -> Result<(Mat, Work), String> {
    let k = g_mid.rows;
    let mut work = Work::default();
    let mut u = Mat::identity(k);
    let sub = c / substeps as f64;
    for j in 0..substeps {
        // The sub-step's middle relative to the cell's.
        let offset = -0.5 * c + (j as f64 + 0.5) * sub;
        let mut g = g_mid.clone();
        work += g.add_scaled(C64::real(offset), g_dot);
        let (e, w) = eig(&g).map_err(|e| format!("a cell's decomposition did not converge ({e:?})"))?;
        work += w;
        let (a, w1) = Mat::mul(&e.left, g_dot);
        let (mut omega, w2) = Mat::mul(&a, &e.right);
        work += w1 + w2;
        for i in 0..k {
            for l in 0..k {
                let z = (e.values[l] - e.values[i]).scale(0.5 * sub);
                omega[(i, l)] = omega[(i, l)] * h(z).scale(0.25 * sub * sub);
            }
        }
        work += Work((k * k) as f64 * 2.0 * ELEMENTARY);
        let (oe, w) = eig(&omega).map_err(|e| format!("a cell's Magnus term did not decompose ({e:?})"))?;
        work += w;
        let (mut m, w) = expm_eig(&oe, 1.0);
        work += w;
        // e^{λ sub/2} on both sides, in the eigenbasis.
        let half: Vec<C64> = e.values.iter().map(|l| l.scale(0.5 * sub).exp()).collect();
        for i in 0..k {
            for l in 0..k {
                m[(i, l)] = half[i] * m[(i, l)] * half[l];
            }
        }
        work += Work(k as f64 * ELEMENTARY);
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
