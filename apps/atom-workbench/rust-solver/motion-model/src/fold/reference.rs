//! The full reference's unit fold (spec `12_structure_fold.md` §5.3, `11_atom_scene.md` §2.2): all 32 states kept,
//! the tweezer's sidebands (n_tw ≠ 0) folded at unit amplitude, the denominators the request's H0 diagonal with the
//! physical decay, fixed and not differentiated.
//!
//! The tweezer's components are a_tw·X_tw (key c_tw, n_tw = +1), a_tw*·R_tw (the counter key, n_tw = −1) and their
//! adjoints. Every pair with total n_tw = 0 that the selection rules leave is a member and its adjoint
//! (X_tw†·R·X_tw, X_tw·R·X_tw†, R_tw†·R·R_tw, R_tw·R·R_tw†; a cross pair is either n_tw = ±2 or zero by the
//! couplings' excited ← ground form), so the pair part is |a_tw|² times the unit fold
//!   T = ½(A + A†),  A = Σ_c H⁽ᶜ⁾†·R(E_a + f_c)·H⁽ᶜ⁾ over the four components, column a at its own E_a.
//! The channels on n_tw = +1, one per emission axis â, the reduced emission's three terms at unit amplitude (times a_tw
//! at a point): the co-rotating Λ_â·R(E_a + f_tw)·X_tw; the Kramers–Heisenberg second term
//! Λ⁽²⁾_â[b, a] = [Λ_â·(E_b + f̄ − G₀†)⁻¹·R_tw]†[b, a]; the outside scattering κ_C·Σ_b α^O_{âb}·Ê_b on the ground
//! block. The Doppler shifts of the tweezer's keys are the point's (`Rs`), here at rest.

use motion_core::larger;
use super::bounds::resolvent_moduli;
use super::dense::{from_fn, nonzero, times, zeros, Spectrum};
use crate::structure::zero;
use motion_atom::{Atom, Depths, Scene, GROUND, STATES};
use motion_core::{Mat, Work, C64, COMPLEX, DIVISION};

/// The unit fold of the tweezer (crate-internal; `Tweezer` holds it).
#[derive(Clone, Debug)]
pub(crate) struct Unit {
    /// The tweezer beam (an index into the beams and the generators).
    pub tw: usize,
    /// The co-rotating and counter-rotating keys over the generators (`Coupling::frequency`).
    pub co_key: Vec<i32>,
    pub counter_key: Vec<i32>,
    /// T at unit amplitude and rest (rad/µs, 32 × 32, Hermitian): the pair part, times |a_tw|² = s at a point.
    pub pair: Mat,
    /// Λ^{tw}_â at unit amplitude (reduced: before W, 32 × 32 with the ground block alone), on the co-rotating key.
    pub channels: [Mat; 3],
    /// The physical decay Γ = Σ_a C_a†C_a (1/µs, 32 × 32).
    pub decay: Mat,
    /// The bound Σ_c ‖H⁽ᶜ⁾‖²·max_a ‖R(E_a ± f_c)²‖ of T's change per unit Doppler shift (rad/µs per rad/µs): the
    /// tweezer pair's Doppler dependence the s axis leaves to ΔG (`13_node.md` §2.2).
    pub doppler_slope: f64,
    /// The Doppler powers (spec 12 §5.2, B3; the prototype's `ORDERS`, impl-n model/rs.rs l.44–47, l.751–754): T_j and
    /// Λ^tw_{â,j} for j = 1 … POWERS − 1, the j-th of (z − w_c)⁻¹ = Σ_j w_c^j R^{j+1}, w_c = s_c·δ (s_c the sign of the
    /// component's tweezer coordinate, δ = w(c_tw) the co-rotating key's Doppler shift at the point).
    pub pair_powers: Vec<Mat>,
    pub channel_powers: Vec<[Mat; 3]>,
    /// r_tw = max over the folded columns of max_i |1/(z − λ_i)| (µs/rad): the series' radius is 1/r_tw.
    pub radius: f64,
    /// The strict truncation's coefficients per power j < POWERS (spec 12 §5.2): the pair's A_j = Σ_c ‖H_c†‖₂‖Y_{c,j}‖_F
    /// (Y_{c,j} = R^{j+1}H_c column by column; ½ and h.c. together coefficient 1), and the channels' max over the axes
    /// â of ‖Λ_â‖₂(‖Y_{X,j}‖_F + ‖Y^{KH}_j‖_F) (the co-rotating term's ground columns and Kramers–Heisenberg's second
    /// term's (E_b + f̄ − G₀†)^{−(j+1)}R_tw columns). Absolute, in the node's units per unit intensity (amplitude).
    pub coefficients: [Vec<f64>; 2],
}

/// The Doppler powers the unit fold makes (j < POWERS); B3 keeps the first J_tw of them.
pub(crate) const POWERS: usize = 8;

/// The input side's zero rule on a coupling element (spec §2): the first-order amplitude
/// |M_ij|/|E_i − E_j − f + i(Γ_i + Γ_j)/2| within the format's rounding is zero (`structure::zero` at one operation,
/// scale the denominator's modulus); a coupling at its resonance always counts. Work: `DIVISION` + 4.
pub(crate) fn input_zero(x: C64, energy_i: f64, energy_j: f64, f: f64, width_i: f64, width_j: f64) -> bool {
    let d = C64::new(energy_i - energy_j - f, 0.5 * (width_i + width_j));
    zero(x, d.re.hypot(d.im), 2)
}

/// A coupling matrix with its input-side zeros zeroed (rows i, columns j at the frequency f).
pub(crate) fn judged(m: &Mat, f: f64, energy: &[f64], width: &[f64]) -> Mat {
    from_fn(m.rows, m.cols, |i, j| {
        let x = m[(i, j)];
        if x != C64::ZERO && input_zero(x, energy[i], energy[j], f, width[i], width[j]) { C64::ZERO } else { x }
    })
}

/// The emission with its input-side zeros (spec §2): a jump C_a[g, e] whose share of its state's decay amplitude
/// |C_a[g, e]|/√Γ_e is within the rounding is zero.
pub(crate) fn judged_emission(c: &[Mat; 3]) -> [Mat; 3] {
    let n = c[0].cols;
    let decay: Vec<f64> = (0..n).map(|e| c.iter().map(|m| (0..m.rows).map(|g| m[(g, e)].re.powi(2) + m[(g, e)].im.powi(2)).sum::<f64>()).sum()).collect();
    std::array::from_fn(|a| from_fn(c[a].rows, c[a].cols, |g, e| if zero(c[a][(g, e)], decay[e].sqrt(), 2) { C64::ZERO } else { c[a][(g, e)] }))
}

/// The spherical field E_q (q = −1, 0, +1) on the lab axes by the atom's one map (`Atom::lab_map`):
/// E_a = Σ_q W_aq·E_q.
pub(crate) fn cartesian(w: &[[C64; 3]; 3], e: [C64; 3]) -> [C64; 3] {
    std::array::from_fn(|a| (0..3).fold(C64::ZERO, |s, q| s + w[a][q] * e[q]))
}

/// Σ_a A_a†·A_a of three matrices.
/// Its algebraic zeros -- the axes' products cancelling where the polarizations do (the Cartesian axes' Δm = 2 terms) --
/// by γ_K·S, S = Σ_a |A_a|†|A_a| the terms' moduli, K = 3n + 2 (`structure::zero`).
pub(crate) fn decay_of(c: &[Mat; 3]) -> (Mat, Work) {
    let n = c[0].cols;
    let mut out = zeros(n, n);
    let mut scale = vec![0.0_f64; n * n];
    let mut work = Work::default();
    for m in c {
        work += Mat::mul_add(&mut out, C64::ONE, &m.adjoint(), m);
        for i in 0..n {
            for j in 0..n {
                scale[i * n + j] += (0..m.rows).map(|k| m[(k, i)].abs() * m[(k, j)].abs()).sum::<f64>();
            }
        }
    }
    for (x, s) in out.data.iter_mut().zip(&scale) {
        if *x != C64::ZERO && zero(*x, *s, 3 * n + 2) {
            *x = C64::ZERO;
        }
    }
    (out, work + Work((3 * n * n * n) as f64))
}

impl Unit {
    /// The tweezer's unit fold of the scene (module documentation). Work: the spectrum of G₀, the columns'
    /// resolvent applications and the products, counted.
    pub(crate) fn of(scene: &Scene, atom: &Atom) -> Result<(Unit, Work), String> {
        let mut work = Work::default();
        let tw = scene.light().trap_beam;
        let co = scene.couplings().iter().find(|c| c.beam == tw && !c.counter).ok_or("the scene has no tweezer coupling")?;
        let counter = scene.couplings().iter().find(|c| c.beam == tw && c.counter).ok_or("the scene has no tweezer counter coupling")?;
        let emission = judged_emission(&atom.emission);
        let (decay, w) = decay_of(&emission);
        work += w;
        let energy: Vec<f64> = atom.energies.clone();
        let width: Vec<f64> = (0..STATES).map(|s| decay[(s, s)].re).collect();
        // G₀ = diag E − (i/2)Γ, fixed.
        let g0 = from_fn(STATES, STATES, |i, j| {
            let e = if i == j { C64::real(energy[i]) } else { C64::ZERO };
            e - C64::new(0.0, 0.5) * decay[(i, j)]
        });
        let (spectrum, w) = Spectrum::of(&g0).map_err(|e| format!("the tweezer fold's spectrum did not converge ({e:?})"))?;
        work += w;
        let f_co = scene.frequency(&co.frequency);
        let f_counter = scene.frequency(&counter.frequency);
        let x = judged(&co.matrix, f_co, &energy, &width);
        let r = judged(&counter.matrix, f_counter, &energy, &width);
        let xh = x.adjoint();
        let rh = r.adjoint();
        // A = Σ_c H⁽ᶜ⁾†·R(E_a + f_c)·H⁽ᶜ⁾ over the four components (c, f_c): X at f_co, X† at −f_co, R at f̄, R† at −f̄.
        let mut a = zeros(STATES, STATES);
        // The sum of the terms' moduli of every element the unit fold makes, Σ|H†||R||H|: its algebraic zeros (the
        // polarizations' and the paths' cancellations) are the elements within γ_K of it (`structure::zero`).
        let mut a_scale = vec![0.0_f64; STATES * STATES];
        let mut slope = 0.0_f64;
        let mut powers: Vec<Mat> = (1..POWERS).map(|_| zeros(STATES, STATES)).collect();
        let mut radius = 0.0_f64;
        let mut pair_coefficients = vec![0.0_f64; POWERS];
        for (h, f, sign) in [(&x, f_co, 1.0), (&xh, -f_co, -1.0), (&r, f_counter, -1.0), (&rh, -f_counter, 1.0)] {
            if !nonzero(h) {
                continue;
            }
            let hd = h.adjoint();
            let mut largest_r2 = 0.0_f64;
            // Σ over the columns of ‖Y_{c,j}[:, col]‖², per power.
            let mut y2 = vec![0.0_f64; POWERS];
            for col in 0..STATES {
                let v: Vec<C64> = (0..STATES).map(|i| h[(i, col)]).collect();
                if v.iter().all(|z| *z == C64::ZERO) {
                    continue;
                }
                let (rho, w) = spectrum.rho(C64::real(energy[col] + f));
                work += w;
                let (m, w) = resolve(&spectrum, &rho, &v);
                work += w;
                y2[0] += m.iter().map(|z| z.norm_sqr()).sum::<f64>();
                let (out, w) = hd.apply(&m);
                work += w;
                for i in 0..STATES {
                    a[(i, col)] += out[i];
                }
                radius = radius.max(rho.iter().map(|z| z.abs()).fold(0.0, larger));
                let mut rho_j = rho.clone();
                for j in 1..POWERS {
                    for (r, base) in rho_j.iter_mut().zip(&rho) {
                        *r *= *base;
                    }
                    let (m, w) = resolve(&spectrum, &rho_j, &v);
                    work += w;
                    y2[j] += m.iter().map(|z| z.norm_sqr()).sum::<f64>();
                    let (out, w) = hd.apply(&m);
                    work += w;
                    let s = sign_power(sign, j);
                    for i in 0..STATES {
                        powers[j - 1][(i, col)] += out[i].scale(s);
                    }
                }
                let (rm, w) = resolvent_moduli(&spectrum.eig.right, &spectrum.eig.left, &rho);
                work += w;
                add_scale(&mut a_scale, col, &moduli_rows(&hd), &rm, &v);
                largest_r2 = largest_r2.max(rho.iter().map(|z| z.re * z.re + z.im * z.im).fold(0.0, larger));
            }
            let (hn, w) = h.norm2_bound();
            work += w;
            slope += hn * hn * largest_r2 * spectrum.eig.kappa2;
            for (c, y) in pair_coefficients.iter_mut().zip(&y2) {
                *c += hn * y.sqrt();
            }
        }
        // T_j = ½(A_j + A_j†), an element zero where T_0's is (the selection rules are the same at every power).
        let pair_powers: Vec<Mat> = powers
            .iter()
            .map(|aj| {
                let h = aj.adjoint();
                from_fn(STATES, STATES, |i, j| if a_scale[i * STATES + j] == 0.0 { C64::ZERO } else { (aj[(i, j)] + h[(i, j)]) * 0.5 })
            })
            .collect();
        let mut channel_power: Vec<[Mat; 3]> = (1..POWERS).map(|_| std::array::from_fn(|_| zeros(STATES, STATES))).collect();
        let ah = a.adjoint();
        let terms = 2 * STATES + 3;
        let pair = from_fn(STATES, STATES, |i, j| {
            let x = (a[(i, j)] + ah[(i, j)]) * 0.5;
            let scale = 0.5 * (a_scale[i * STATES + j] + a_scale[j * STATES + i]);
            if zero(x, scale, terms) { C64::ZERO } else { x }
        });
        work += Work(COMPLEX * (STATES * STATES) as f64);
        // The channels at unit amplitude, per axis.
        let lambda = &atom.reduced_emission;
        let e_tw = cartesian(atom.lab_map(), scene.light().field.beams()[tw].field);
        let mut channels: [Mat; 3] = std::array::from_fn(|_| zeros(STATES, STATES));
        let mut channel_scales: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; STATES * STATES]);
        let mut channel_coefficients = vec![0.0_f64; POWERS];
        for (axis, l) in lambda.iter().enumerate() {
            let l = from_fn(l.rows, l.cols, |g, e| if emission[axis][(g, e)] == C64::ZERO { C64::ZERO } else { l[(g, e)] });
            // Σ over the columns of ‖Y_{X,j}‖² and ‖Y^{KH}_j‖², per power.
            let (mut yx, mut ykh) = (vec![0.0_f64; POWERS], vec![0.0_f64; POWERS]);
            // Co-rotating: Λ_â·R(E_a + f_tw)·X_tw[:, a], a ground.
            for col in 0..GROUND {
                let v: Vec<C64> = (0..STATES).map(|i| x[(i, col)]).collect();
                if v.iter().all(|z| *z == C64::ZERO) {
                    continue;
                }
                let (rho, w) = spectrum.rho(C64::real(energy[col] + f_co));
                work += w;
                let (m, w) = resolve(&spectrum, &rho, &v);
                work += w;
                yx[0] += m.iter().map(|z| z.norm_sqr()).sum::<f64>();
                let (out, w) = l.apply(&m);
                work += w;
                for i in 0..GROUND {
                    channels[axis][(i, col)] += out[i];
                }
                let mut rho_j = rho.clone();
                for j in 1..POWERS {
                    for (r, base) in rho_j.iter_mut().zip(&rho) {
                        *r *= *base;
                    }
                    let (m, w) = resolve(&spectrum, &rho_j, &v);
                    work += w;
                    yx[j] += m.iter().map(|z| z.norm_sqr()).sum::<f64>();
                    let (out, w) = l.apply(&m);
                    work += w;
                    for i in 0..GROUND {
                        channel_power[j - 1][axis][(i, col)] += out[i];
                    }
                }
                let (rm, w) = resolvent_moduli(&spectrum.eig.right, &spectrum.eig.left, &rho);
                work += w;
                add_scale(&mut channel_scales[axis], col, &moduli_rows(&l), &rm, &v);
            }
            // Kramers–Heisenberg's second term: Λ⁽²⁾[b, a] = conj((Λ·(E_b + f̄ − G₀†)⁻¹·R_tw)[a, b]), b ground, the
            // resolvent of G₀† through G₀'s spectrum: (z − G₀†)⁻¹ = W†·diag(1/(z − λ̄))·V†.
            for b in 0..GROUND {
                let u: Vec<C64> = (0..STATES).map(|i| r[(i, b)]).collect();
                if u.iter().all(|z| *z == C64::ZERO) {
                    continue;
                }
                let z = C64::real(energy[b] + f_counter);
                let (vu, w) = spectrum.eig.right.adjoint().apply(&u);
                work += w;
                let scaled: Vec<C64> = vu.iter().zip(&spectrum.eig.values).map(|(&x, &l)| times(x, C64::ONE / (z - l.conj()))).collect();
                // Its powers: the counter-rotating component's shift −δ, (z − G₀†)^{−(j+1)} with the sign (−1)^j.
                for j in 1..POWERS {
                    let sc: Vec<C64> = vu.iter().zip(&spectrum.eig.values).map(|(&x, &l)| {
                        let r = C64::ONE / (z - l.conj());
                        let mut p = r;
                        for _ in 0..j {
                            p = p * r;
                        }
                        times(x, p)
                    }).collect();
                    let (y, w) = spectrum.eig.left.adjoint().apply(&sc);
                    work += w;
                    ykh[j] += y.iter().map(|z| z.norm_sqr()).sum::<f64>();
                    let (out, w) = l.apply(&y);
                    work += w;
                    let s = sign_power(-1.0, j);
                    for a in 0..GROUND {
                        channel_power[j - 1][axis][(b, a)] += out[a].conj().scale(s);
                    }
                }
                work += Work((DIVISION + 2.0 * COMPLEX) * STATES as f64);
                let (y, w) = spectrum.eig.left.adjoint().apply(&scaled);
                work += w;
                ykh[0] += y.iter().map(|z| z.norm_sqr()).sum::<f64>();
                let (out, w) = l.apply(&y);
                work += w;
                for a in 0..GROUND {
                    channels[axis][(b, a)] += out[a].conj();
                }
                // Its terms' moduli: |Λ[a, x]|·|R(z_b)[y, x]|·|R_tw[y, b]| (z real: |(z − G₀†)⁻¹| = |R(z)|ᵀ).
                let rho_b: Vec<C64> = spectrum.eig.values.iter().map(|&l| C64::ONE / (z - l)).collect();
                let (rm, w) = resolvent_moduli(&spectrum.eig.right, &spectrum.eig.left, &rho_b);
                work += w;
                let lm = moduli_rows(&l);
                for a in 0..GROUND {
                    let mut sum = 0.0;
                    for x in 0..STATES {
                        let la = lm[a * STATES + x];
                        if la == 0.0 {
                            continue;
                        }
                        for y in 0..STATES {
                            sum += la * rm[y * STATES + x] * u[y].abs();
                        }
                    }
                    channel_scales[axis][b * STATES + a] += sum;
                }
            }
            let (ln, w) = l.norm2_bound();
            work += w;
            for (c, (x, k)) in channel_coefficients.iter_mut().zip(yx.iter().zip(&ykh)) {
                *c = c.max(ln * (x.sqrt() + k.sqrt()));
            }
            // The outside scattering: κ_C·Σ_b α^O_{âb}·Ê_b on the ground block.
            for (bax, alpha) in atom.outside_polarizability[axis].iter().enumerate() {
                let c = e_tw[bax] * atom.kappa_c;
                for i in 0..GROUND {
                    for j in 0..GROUND {
                        channels[axis][(i, j)] += alpha[(i, j)] * c;
                        channel_scales[axis][i * STATES + j] += alpha[(i, j)].abs() * c.abs();
                    }
                }
                work += Work(COMPLEX * (GROUND * GROUND) as f64);
            }
        }
        for (c, s) in channels.iter_mut().zip(&channel_scales) {
            for (k, x) in c.data.iter_mut().enumerate() {
                if *x != C64::ZERO && zero(*x, s[k], terms) {
                    *x = C64::ZERO;
                }
            }
        }
        let unit = Unit {
            tw,
            co_key: co.frequency.clone(),
            counter_key: counter.frequency.clone(),
            pair,
            channels,
            decay,
            doppler_slope: slope,
            pair_powers,
            channel_powers: channel_power,
            radius,
            coefficients: [pair_coefficients, channel_coefficients],
        };
        Ok((unit, work))
    }

    /// Every ground state's light shift at unit intensity: Re T_gg (`Tweezer::still`).
    pub(crate) fn still(&self) -> Depths {
        Depths(std::array::from_fn(|g| self.pair[(g, g)].re))
    }
}

/// s^j for s = ±1.
fn sign_power(s: f64, j: usize) -> f64 {
    if s < 0.0 && j % 2 == 1 { -1.0 } else { 1.0 }
}

/// |M| elementwise, row-major.
fn moduli_rows(m: &Mat) -> Vec<f64> {
    m.data.iter().map(|z| z.abs()).collect()
}

/// scale[i, col] += Σ_{x,y} |left[i, x]|·|R[x, y]|·|v[y]| (left 32 × 32 moduli, R 32 × 32 moduli, v the column).
fn add_scale(scale: &mut [f64], col: usize, left: &[f64], r: &[f64], v: &[C64]) {
    let y: Vec<f64> = (0..STATES).map(|x| (0..STATES).map(|k| r[x * STATES + k] * v[k].abs()).sum()).collect();
    for i in 0..STATES {
        scale[i * STATES + col] += (0..STATES).map(|x| left[i * STATES + x] * y[x]).sum::<f64>();
    }
}

/// V·diag(ρ)·W·v: the resolvent at the ρ's z applied to v through the spectrum. Work: 2n² + n `COMPLEX`.
pub(crate) fn resolve(spectrum: &Spectrum, rho: &[C64], v: &[C64]) -> (Vec<C64>, Work) {
    let (wv, w1) = spectrum.eig.left.apply(v);
    let scaled: Vec<C64> = wv.iter().zip(rho).map(|(&x, &r)| times(x, r)).collect();
    let (out, w2) = spectrum.eig.right.apply(&scaled);
    (out, w1 + w2 + Work(COMPLEX * rho.len() as f64))
}
