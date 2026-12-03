//! The dipole basis D_q and the frame's map (spec `11_atom_scene.md` §2.1; the parent module's # The dipole, # The
//! emission's fill).

use motion_core::larger;
use super::from_fn;
use crate::request::{Request, GROUND, STATES};
use motion_core::units::rounding;
use motion_core::{eigh, Lu, Mat, Work, COMPLEX, C64, DIVISION};
use std::f64::consts::FRAC_1_SQRT_2;

/// The light's fit of the dipole.
pub(crate) struct Fit {
    /// D's spanned part: Σ_k v_k·c_k over the spanned directions (32 × 32 each, excited ← ground).
    pub(crate) dipole: [Mat; 3],
    /// The largest misfit over each beam's largest coupling (X and R).
    pub(crate) residual: f64,
    /// The spanned directions v_k (unit vectors over q) and D's coordinates c_k = Σ_q v_kq*·D_q along them.
    pub(crate) spanned: Vec<([C64; 3], Mat)>,
    /// The directions no beam spans (unit vectors over q).
    pub(crate) unspanned: Vec<[C64; 3]>,
}

/// The rows of a beam's two equations: its co-rotating field E_q and its counter-rotating (−1)^q E*_{−q}
/// ((E*)_q = (−1)^q (E_{−q})*).
pub(crate) fn rows_of(field: &[C64; 3]) -> [[C64; 3]; 2] {
    [*field, [-field[2].conj(), field[1].conj(), -field[0].conj()]]
}

/// The decomposition's failure as the request's refusal (a model defect).
fn diverged(what: &str) -> String {
    format!("The {what} decomposition did not converge (a defect of the model)")
}

/// D fitted to the beams `beams` (indices into the request's), entry by entry, by least squares on the beams' fields:
/// each beam's two rows over its field's norm; the normal equations' 3 × 3 Gram matrix decomposed (`eigh`), each of
/// its directions' singular value measured as ‖A v‖; a direction whose singular value is within the rounding of the
/// design's largest, γ_{2L+3}, is spanned by no light. On the spanned directions the normal equations are solved
/// exactly (on all three, the normal equations' solution). Work: the Gram matrix, its decomposition, 3 × 2L `COMPLEX`
/// per entry and the residual's 3 × 2L per entry.
pub(crate) fn fit(request: &Request, beams: &[usize]) -> Result<(Fit, Work), String> {
    let mut design: Vec<([C64; 3], usize, bool, f64)> = Vec::new();
    for &l in beams {
        let b = &request.beams[l];
        let norm = b.field.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let [x, r] = rows_of(&b.field);
        design.push((x.map(|z| z * (1.0 / norm)), l, false, norm));
        design.push((r.map(|z| z * (1.0 / norm)), l, true, norm));
    }
    let rows = design.len();
    let gram = from_fn(3, 3, |p, q| design.iter().fold(C64::ZERO, |s, (a, ..)| s + a[p].conj() * a[q]));
    let (eigen, mut work) = eigh(&gram).map_err(|_| diverged("dipole fit's"))?;
    work += Work(9.0 * rows as f64 * COMPLEX);
    let directions: Vec<([C64; 3], Vec<C64>, f64)> = (0..3)
        .map(|k| {
            let v: [C64; 3] = std::array::from_fn(|q| eigen.vectors[(q, k)]);
            let av: Vec<C64> = design.iter().map(|(a, ..)| (0..3).fold(C64::ZERO, |s, q| s + a[q] * v[q])).collect();
            let sigma = av.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            (v, av, sigma)
        })
        .collect();
    let most = directions.iter().map(|d| d.2).fold(0.0, larger);
    let floor = rounding(2 * rows + 3) * most;
    let mut fit = Fit { dipole: std::array::from_fn(|_| Mat::zeros(STATES, STATES)), residual: 0.0, spanned: vec![], unspanned: vec![] };
    for (v, av, sigma) in &directions {
        if !(*sigma > floor) {
            fit.unspanned.push(*v);
            continue;
        }
        let mut c = Mat::zeros(STATES, STATES);
        for e in GROUND..STATES {
            for g in 0..GROUND {
                let mut sum = C64::ZERO;
                for (a, (_, l, counter, norm)) in av.iter().zip(&design) {
                    let b = &request.beams[*l];
                    let y = if *counter { b.counter_coupling[(e, g)] } else { b.coupling[(e, g)] };
                    sum += a.conj() * y * (1.0 / norm);
                }
                c[(e, g)] = sum * (1.0 / (sigma * sigma));
                for q in 0..3 {
                    fit.dipole[q][(e, g)] += v[q] * c[(e, g)];
                }
            }
        }
        work += Work((GROUND * (STATES - GROUND)) as f64 * (rows as f64 + 3.0) * COMPLEX);
        fit.spanned.push((*v, c));
    }
    for &l in beams {
        let b = &request.beams[l];
        let [x, r] = rows_of(&b.field);
        for (m, row) in [(&b.coupling, x), (&b.counter_coupling, r)] {
            let top = super::max_abs(m);
            if top == 0.0 {
                continue;
            }
            for e in GROUND..STATES {
                for g in 0..GROUND {
                    let model = (0..3).fold(C64::ZERO, |s, q| s + row[q] * fit.dipole[q][(e, g)]);
                    fit.residual = fit.residual.max((m[(e, g)] - model).abs() / top);
                }
            }
        }
        work += Work(2.0 * (GROUND * (STATES - GROUND)) as f64 * 3.0 * COMPLEX);
    }
    Ok((fit, work))
}

/// The map of the request's spherical components to the lab axes and κ_C (the parent module's # The emission's fill).
pub(crate) struct Frame {
    /// W_aq (a the lab axis, q = −1, 0, +1): E_q = Σ_b W_bq*·E_b, Λ_a = κ_C Σ_q W_aq·D_q†. W = Q·E with Q a rotation
    /// and E's columns the standard spherical vectors e_{−1} = (1, −i, 0)/√2, e_0 = (0, 0, 1), e_{+1} = −(1, i, 0)/√2.
    pub(crate) w: [[C64; 3]; 3],
    /// κ_C.
    pub(crate) kappa: f64,
    /// The model's misfit on the spanned directions (the tests' check of the fill; read by nothing else), max_k ‖c_k − κ_C⁻¹ Σ_a (W v_k*)_a Λ_a†‖_max / ‖c_k‖_max.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) misfit: f64,
}

/// The standard spherical vectors' components, `[c][q]` (c the frame axis x, y, z; q = −1, 0, +1).
fn spherical() -> [[C64; 3]; 3] {
    let r = FRAC_1_SQRT_2;
    [[C64::real(r), C64::ZERO, C64::real(-r)], [C64::new(0.0, -r), C64::ZERO, C64::new(0.0, -r)], [C64::ZERO, C64::ONE, C64::ZERO]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = dot(&a, &a).sqrt();
    a.map(|x| x / n)
}

/// The frame's map from the light's spanned directions and the emission (the parent module's # The emission's fill).
/// Each spanned coordinate c_k = Σ_q v_kq*·D_q is the dipole along W v_k*: c_k = κ⁻¹ Σ_a β_ka·Λ_a†, β_k = W v_k* =
/// Q b_k, b_k = E·v_k*. The β_k are fitted to the Λ_a† by their 3 × 3 normal equations (LU); Q is the rotation nearest
/// Σ_k Re(β_k b_k†) (orthogonal Procrustes, the polar factor from the decomposition of MᵀM) on the frame directions the
/// b_k span (their real span's rank, from their own Gram matrix within γ₉), completed right-handed where they span
/// two and by the rotation of least angle where they span one -- only π light reads no turning about its axis, which
/// changes no structure; κ the least-squares scale. Work: the normal equations and the three small decompositions.
pub(crate) fn frame(fit: &Fit, reduced: &[Mat; 3]) -> Result<(Frame, Work), String> {
    let mut work = Work(0.0);
    // Λ_a† on the excited × ground elements, and their Gram matrix.
    let raised: [Mat; 3] = std::array::from_fn(|a| reduced[a].adjoint());
    let elements: Vec<(usize, usize)> = (GROUND..STATES).flat_map(|e| (0..GROUND).map(move |g| (e, g))).collect();
    let inner = |x: &Mat, y: &Mat| elements.iter().fold(C64::ZERO, |s, &(e, g)| s + x[(e, g)].conj() * y[(e, g)]);
    let gram = from_fn(3, 3, |a, b| inner(&raised[a], &raised[b]));
    let rhs = from_fn(3, fit.spanned.len(), |a, k| inner(&raised[a], &fit.spanned[k].1));
    work += Work((9 + 3 * fit.spanned.len()) as f64 * elements.len() as f64 * COMPLEX);
    let (lu, w) = Lu::factor(&gram).map_err(|_| "The emission spans fewer than three directions".to_string())?;
    let (beta, w2) = lu.solve(&rhs);
    work += w + w2;
    let e = spherical();
    let b: Vec<[C64; 3]> = fit.spanned.iter().map(|(v, _)| std::array::from_fn(|c| (0..3).fold(C64::ZERO, |s, q| s + e[c][q] * v[q].conj()))).collect();
    let beta_of = |k: usize| -> [C64; 3] { std::array::from_fn(|a| beta[(a, k)]) };
    // The frame directions the b_k span: the real span of their real and imaginary parts.
    let span = from_fn(3, 3, |i, j| C64::real(b.iter().map(|x| x[i].re * x[j].re + x[i].im * x[j].im).sum()));
    let (spanned, w) = eigh(&span).map_err(|_| diverged("frame's"))?;
    work += w;
    let top = spanned.values[2];
    let rank = spanned.values.iter().filter(|&&l| l > rounding(9) * top).count();
    let projector: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (3 - rank..3).map(|k| spanned.vectors[(i, k)].re * spanned.vectors[(j, k)].re).sum()));
    // M = Σ_k Re(β_k b_k†) on the spanned frame directions.
    let raw: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (0..b.len()).map(|k| (beta_of(k)[i] * b[k][j].conj()).re).sum()));
    let m: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|c| raw[i][c] * projector[c][j]).sum()));
    let mtm = from_fn(3, 3, |i, j| C64::real((0..3).map(|c| m[c][i] * m[c][j]).sum()));
    let (polar, w) = eigh(&mtm).map_err(|_| diverged("frame's"))?;
    work += w;
    // The frame directions v (descending) and their images u = M v/σ on the lab axes.
    let v: Vec<[f64; 3]> = (0..3).rev().map(|k| std::array::from_fn(|i| polar.vectors[(i, k)].re)).collect();
    let u: Vec<[f64; 3]> = v.iter().take(rank).map(|vk| unit(std::array::from_fn(|i| (0..3).map(|j| m[i][j] * vk[j]).sum()))).collect();
    let outer = |pairs: &[([f64; 3], [f64; 3])]| -> [[f64; 3]; 3] { std::array::from_fn(|i| std::array::from_fn(|j| pairs.iter().map(|(u, v)| u[i] * v[j]).sum())) };
    let rotation = match rank {
        3 => outer(&[(u[0], v[0]), (u[1], v[1]), (u[2], v[2])]),
        2 => outer(&[(u[0], v[0]), (u[1], v[1]), (cross(u[0], u[1]), cross(v[0], v[1]))]),
        1 => {
            // The rotation of least angle taking v to u: Q = I + K + K²/(1 + c), K = [v × u]×, c = v·u.
            let (axis, c) = (cross(v[0], u[0]), dot(&v[0], &u[0]));
            let k: [[f64; 3]; 3] = [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]];
            if c > -1.0 + rounding(9) {
                std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as i32 as f64 + k[i][j] + (0..3).map(|l| k[i][l] * k[l][j]).sum::<f64>() / (1.0 + c)))
            } else {
                // Opposite: a half turn about a direction across v.
                let across = unit(if v[0][0].abs() < 0.9 { cross(v[0], [1.0, 0.0, 0.0]) } else { cross(v[0], [0.0, 1.0, 0.0]) });
                std::array::from_fn(|i| std::array::from_fn(|j| 2.0 * across[i] * across[j] - (i == j) as i32 as f64))
            }
        }
        _ => return Err("No beam spans a direction of the dipole".into()),
    };
    // κ: the least-squares scale of Q b_k = κ β_k.
    let along: f64 = (0..3).map(|i| (0..3).map(|j| rotation[i][j] * raw[i][j]).sum::<f64>()).sum();
    let size: f64 = (0..b.len()).map(|k| beta_of(k).iter().map(|z| z.norm_sqr()).sum::<f64>()).sum();
    let kappa = along / size;
    let w_map: [[C64; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|q| (0..3).fold(C64::ZERO, |s, c| s + e[c][q] * rotation[a][c])));
    // The model's misfit on the spanned directions.
    let mut misfit: f64 = 0.0;
    for (vk, ck) in &fit.spanned {
        let coefficient: [C64; 3] = std::array::from_fn(|a| (0..3).fold(C64::ZERO, |s, q| s + w_map[a][q] * vk[q].conj()) * (1.0 / kappa));
        let top = super::max_abs(ck);
        let miss = elements.iter().map(|&(e, g)| (ck[(e, g)] - (0..3).fold(C64::ZERO, |s, a| s + coefficient[a] * raised[a][(e, g)])).abs()).fold(0.0, larger);
        misfit = misfit.max(if top > 0.0 { miss / top } else { 0.0 });
    }
    work += Work(fit.spanned.len() as f64 * elements.len() as f64 * 3.0 * COMPLEX + DIVISION);
    Ok((Frame { w: w_map, kappa, misfit }, work))
}

/// The complete dipole: the light's spanned part, and along every direction no beam spans the emission's,
/// D_q = κ_C⁻¹ Σ_a W_aq·Λ_a† projected on it. Work: 9 `COMPLEX` per entry and per unspanned direction 6.
pub(crate) fn complete(fit: &Fit, frame: &Frame, reduced: &[Mat; 3]) -> ([Mat; 3], Work) {
    let mut dipole = fit.dipole.clone();
    if fit.unspanned.is_empty() {
        return (dipole, Work(0.0));
    }
    let raised: [Mat; 3] = std::array::from_fn(|a| reduced[a].adjoint());
    let entries = (GROUND * (STATES - GROUND)) as f64;
    for e in GROUND..STATES {
        for g in 0..GROUND {
            let emitted: [C64; 3] = std::array::from_fn(|q| (0..3).fold(C64::ZERO, |s, a| s + frame.w[a][q] * raised[a][(e, g)]) * (1.0 / frame.kappa));
            for u in &fit.unspanned {
                let along = (0..3).fold(C64::ZERO, |s, q| s + u[q].conj() * emitted[q]);
                for q in 0..3 {
                    dipole[q][(e, g)] += u[q] * along;
                }
            }
        }
    }
    (dipole, Work(entries * (9.0 + 6.0 * fit.unspanned.len() as f64) * COMPLEX))
}
