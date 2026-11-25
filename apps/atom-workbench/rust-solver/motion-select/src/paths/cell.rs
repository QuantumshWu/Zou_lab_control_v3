//! The lattice step, one way for the slow block and the whole sector (spec `16_refold_paths.md` §9.5): a cell is the
//! times nearer its node than any neighbour, the node at its middle. About the node the generator is
//! G(δ) = Λ̃₀ + δΛ̃₁ + ½δ²Λ̃₂ (δ the offset from the node). Λ̃₀ is decomposed once, Λ̃₀ = W·diag(λ)·W⁻¹, with
//! R̃₁ = W⁻¹Λ̃₁W and R̃₂ = W⁻¹Λ̃₂W. A stretch a → b is taken in sub-steps [s₀, s₀ + h′], all on that one decomposition
//! with the offsets measured from the node and no matrix exponential:
//! x̂ ← (diag(e^{λh′}) + Ê)·x̂, Ê_ij = R̃₁_ij·I₁ + ½R̃₂_ij·I₂, I_m = ∫₀^{h′} (s₀ + τ)^m e^{λ_i(h′ − τ) + λ_jτ} dτ.
//! The frozen part is exact; the rest is Magnus's first term in the eigenbasis's interaction picture, its oscillatory
//! integrals elementwise in closed form. The slower of the two decays is taken out of each integral, so what is left
//! is bounded for any cell length (e^{Ω₁} is not formed: its elements grow as e^{|Re Δλ|h′} and overflow on a stiff
//! block, the R1_TWEEZER failure of 2026-11-25). The two differ by ½Ω₁², which e_steps books (h/2h on the sub-steps).
//!
//! Also the path's tangent map on one lab axis (`17_select.md` §2.3): ẏ = (ħ/m)κ, κ̇ = −λy over a stretch of constant
//! curvature λ = ∂²V_loss/∂y² (rad/µs/µm²), in closed form.

use motion_core::units::{rounding, UNIT_ROUNDOFF};
use motion_core::{eig, Eig, Mat, Work, C64, COMPLEX, ELEMENTARY};

/// A cell's decomposition (spec §9.5): λ, W (the right eigenvectors), W⁻¹, R̃₁ = W⁻¹Λ̃₁W, R̃₂ = W⁻¹Λ̃₂W, and κ₂(W).
#[derive(Clone, Debug)]
pub(crate) struct Cell {
    pub lambda: Vec<C64>,
    w: Mat,
    w_inv: Mat,
    r1: Mat,
    r2: Mat,
    kappa2: f64,
}

/// φ_m(w) = ∫₀¹ x^m e^{wx} dx and ψ_m(w) = ∫₀¹ (1 − x)^m e^{wx} dx for m = 0, 1, 2 and Re w ≤ 0: the series
/// φ_m = Σ wⁿ/(n!(n + m + 1)), ψ_m = Σ wⁿ·m!/(n + m + 1)! summed to round-off where |w| ≤ 1; beyond, the recursions
/// φ₀ = ψ₀ = (e^w − 1)/w, φ_m = (e^w − m·φ_{m−1})/w, ψ_m = (m·ψ_{m−1} − 1)/w, whose leading terms do not cancel there.
/// Work: a few `ELEMENTARY`, or the series' terms.
pub(crate) fn kernels(w: C64) -> ([C64; 3], [C64; 3]) {
    if w.abs() <= 1.0 {
        let mut phi = [C64::ZERO; 3];
        let mut psi = [C64::ZERO; 3];
        // wⁿ/n!
        let mut power = C64::ONE;
        let mut n = 0.0f64;
        let factorial = [1.0, 1.0, 2.0];
        loop {
            let mut largest: f64 = 0.0;
            for m in 0..3 {
                let a = power.scale(1.0 / (n + m as f64 + 1.0));
                // n!·m!/(n + m + 1)! = m!/((n + 1)…(n + m + 1)).
                let mut ratio = factorial[m];
                for j in 1..=(m + 1) {
                    ratio /= n + j as f64;
                }
                let b = power.scale(ratio);
                phi[m] += a;
                psi[m] += b;
                largest = largest.max(a.abs()).max(b.abs());
            }
            let least = phi.iter().chain(psi.iter()).map(|x| x.abs()).fold(f64::INFINITY, f64::min);
            if largest <= UNIT_ROUNDOFF * least {
                break;
            }
            n += 1.0;
            power = power * w.scale(1.0 / n);
        }
        (phi, psi)
    } else {
        let e = w.exp();
        let p0 = (e - C64::ONE) / w;
        let p1 = (e - p0) / w;
        let p2 = (e - p1.scale(2.0)) / w;
        let q1 = (p0 - C64::ONE) / w;
        let q2 = (q1.scale(2.0) - C64::ONE) / w;
        ([p0, p1, p2], [p0, q1, q2])
    }
}

/// J_m = ∫₀^h τ^m e^{a(h − τ) + bτ} dτ, m = 0, 1, 2, the slower decay taken out: e^{ah}h^{m+1}φ_m((b − a)h) where
/// Re b ≤ Re a, e^{bh}h^{m+1}ψ_m((a − b)h) otherwise. Work: `ELEMENTARY`s, a few.
pub(crate) fn moments(a: C64, b: C64, h: f64) -> [C64; 3] {
    let (e, k) = if b.re <= a.re { ((a.scale(h)).exp(), kernels((b - a).scale(h)).0) } else { ((b.scale(h)).exp(), kernels((a - b).scale(h)).1) };
    [e * k[0].scale(h), e * k[1].scale(h * h), e * k[2].scale(h * h * h)]
}

/// W⁻¹·M·W. Work: two products, counted.
fn similar(e: &Eig, m: &Mat, work: &mut Work) -> Mat {
    let (a, w1) = Mat::mul(&e.left, m);
    let (b, w2) = Mat::mul(&a, &e.right);
    *work += w1 + w2;
    b
}

/// The cell of a node (spec §9.5) from Λ̃₀, Λ̃₁, Λ̃₂ (k × k each), Λ̃₀ decomposed here. Err where it does not decompose
/// or Ω̃ is not finite. Work: the decomposition and the four products, counted.
pub(crate) fn cells(g0: &Mat, g1: &Mat, g2: &Mat) -> Result<(Cell, Work), String> {
    let (e, mut work) = eig(g0).map_err(|e| format!("the cell's generator does not decompose ({e:?})"))?;
    let (c, w) = cell_of(&e, g1, g2)?;
    work += w;
    Ok((c, work))
}

/// The cell on a decomposition at hand (N's Λ_k, decomposed once at F9, spec §9.3 F11). Err where Ω̃ is not finite.
/// Work: the four products, counted.
pub(crate) fn cell_of(e: &Eig, g1: &Mat, g2: &Mat) -> Result<(Cell, Work), String> {
    let mut work = Work::default();
    let r1 = similar(e, g1, &mut work);
    let r2 = similar(e, g2, &mut work);
    let finite = |v: &[C64]| v.iter().all(|x| x.re.is_finite() && x.im.is_finite());
    if !finite(&r1.data) || !finite(&r2.data) || !finite(&e.values) {
        return Err("the cell's Ω̃ is not finite".into());
    }
    Ok((Cell { lambda: e.values.clone(), w: e.right.clone(), w_inv: e.left.clone(), r1, r2, kappa2: e.kappa2 }, work))
}

impl Cell {
    /// The cell's dimension.
    pub(crate) fn dim(&self) -> usize {
        self.lambda.len()
    }

    /// x advanced from the offset a to b (a ≤ b, offsets from the node) in `substeps` equal sub-steps (module text),
    /// and the rounding estimate κ₂(W)·u·(1 + |b − a|·spread Re λ). Work: per sub-step k² moments and products, the
    /// two basis changes, counted.
    pub(crate) fn advance(&self, x: &[C64], a: f64, b: f64, substeps: usize) -> (Vec<C64>, f64, Work) {
        let k = self.dim();
        let mut work = Work::default();
        let (mut xh, w) = self.w_inv.apply(x);
        work += w;
        let n = substeps.max(1);
        let hp = (b - a) / n as f64;
        for step in 0..n {
            let s0 = a + hp * step as f64;
            let mut next = vec![C64::ZERO; k];
            for (i, o) in next.iter_mut().enumerate() {
                let mut acc = (self.lambda[i].scale(hp)).exp() * xh[i];
                for j in 0..k {
                    let m = moments(self.lambda[i], self.lambda[j], hp);
                    let i1 = m[0].scale(s0) + m[1];
                    let i2 = m[0].scale(s0 * s0) + m[1].scale(2.0 * s0) + m[2];
                    let e = self.r1[(i, j)] * i1 + self.r2[(i, j)] * i2.scale(0.5);
                    acc = acc.mul_add(e, xh[j]);
                }
                *o = acc;
            }
            work += Work((4.0 * ELEMENTARY + 6.0 * COMPLEX) * (k * k) as f64);
            xh = next;
        }
        let (out, w) = self.w.apply(&xh);
        work += w;
        (out, self.rounding(a, b), work)
    }

    /// The rounding of a stretch a → b relative to the state (spec §9.5): κ₂(W)·u·(1 + |b − a|·spread Re λ), u the
    /// unit round-off at the cell's dimension. Work: k comparisons.
    pub(crate) fn rounding(&self, a: f64, b: f64) -> f64 {
        let re = self.lambda.iter().map(|l| l.re);
        let spread = re.clone().fold(f64::NEG_INFINITY, f64::max) - re.fold(f64::INFINITY, f64::min);
        self.kappa2 * rounding(self.dim()) * (1.0 + (b - a).abs() * spread.max(0.0))
    }

    /// The stretch's map a → b (k × k): `advance` on the unit vectors. Work: k advances, counted.
    pub(crate) fn map(&self, a: f64, b: f64, substeps: usize) -> (Mat, Work) {
        let k = self.dim();
        let mut work = Work::default();
        let mut m = Mat::zeros(k, k);
        for j in 0..k {
            let mut e = vec![C64::ZERO; k];
            e[j] = C64::ONE;
            let (col, _, w) = self.advance(&e, a, b, substeps);
            work += w;
            for (i, v) in col.into_iter().enumerate() {
                m[(i, j)] = v;
            }
        }
        (m, work)
    }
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
