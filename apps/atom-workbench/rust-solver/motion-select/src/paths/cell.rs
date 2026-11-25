//! The lattice step, one way for the slow block and the whole sector (spec `16_refold_paths.md` §9.5, the coordinator's
//! rulings of 2026-11-25). By default the prototype's cell (impl-s paths.rs l.1236–1289): Λ̃₀ frozen at the node and
//! decomposed once, each sub-step e^{Λh′/2}·e^{Ω̃}·e^{Λh′/2} with Ω̃ the Magnus first term of δΛ̃₁ + ½δ²Λ̃₂ about the
//! sub-step's middle in that eigenbasis (closed form), e^{Ω̃} by Taylor in ⌈‖Ω̃‖₁⌉ segments; measured on PGC3D's
//! probe at h = 0.95 µs: A's e_steps 2.7e-6 (rows), 8.9e-6 (rate and force) on one sub-step, the probe 9.7 s against
//! 21.0 s. Where Ω̃ is not finite or its Taylor costs more than the form below (a stiff block: the R1_TWEEZER
//! failure), the stretch takes the form below instead. The form below, the fallback: a cell is the times nearer its node than any
//! neighbour, the node at its middle. About the node the generator is G(δ) = Λ̃₀ + δΛ̃₁ + ½δ²Λ̃₂ (δ the offset from
//! the node). A stretch a → b is taken in sub-steps [s₀, s₀ + h′], each frozen at its own middle δ_c = s₀ + h′/2:
//! G_c = G(δ_c) decomposed there, G_c = W·diag(λ)·W⁻¹, the rest δ′·Ġ_c + ½δ′²·Λ̃₂ (δ′ ∈ [−h′/2, h′/2], Ġ_c = Λ̃₁ + δ_c·Λ̃₂)
//! in its eigenbasis's interaction picture by Magnus's first term, no matrix exponential:
//! x̂ ← (diag(e^{λh′}) + Ê)·x̂, Ê_ij = R₁_ij·I₁ + ½R₂_ij·I₂, R₁ = W⁻¹Ġ_cW, R₂ = W⁻¹Λ̃₂W,
//! I_m = ∫₀^{h′} (τ − h′/2)^m e^{λ_i(h′ − τ) + λ_jτ} dτ. The frozen part is exact; each sub-step's perturbation holds
//! only its ±h′/2, so the sub-steps converge at second order (e_steps by h/2h, its order checked). The slower of the
//! two decays is taken out of each integral, so what is left is bounded for any length (e^{Ω₁} is not formed: its
//! elements grow as e^{|Re Δλ|h′} and overflow on a stiff block, the R1_TWEEZER failure of 2026-11-25). Frozen at the
//! node alone, the perturbation held the offset from the node, and the advance left the densities on PGC3D's paths
//! at h = 1–10 µs (the coordinator's ruling restores the per-sub-step freeze).
//!
//! Also the path's tangent map on one lab axis (`17_select.md` §2.3): ẏ = (ħ/m)κ, κ̇ = −λy over a stretch of constant
//! curvature λ = ∂²V_loss/∂y² (rad/µs/µm²), in closed form.

use motion_core::units::{rounding, UNIT_ROUNDOFF};
use motion_core::{eig, Mat, Work, C64, COMPLEX, ELEMENTARY};
use std::sync::{Arc, Mutex};

/// A cell (spec §9.5): Λ̃₀, Λ̃₁, Λ̃₂ (k × k), and its sub-steps' decompositions as the stretches ask them, kept for
/// the variants and the maps that take the same stretch again.
#[derive(Debug)]
pub(crate) struct Cell {
    g0: Mat,
    g1: Mat,
    g2: Mat,
    steps: Mutex<Vec<((u64, u64, usize), Arc<Vec<Sub>>)>>,
    /// The node-frozen form's one decomposition (the prototype's cell, impl-s paths.rs l.1236–1289), made on demand.
    frozen: std::sync::OnceLock<Result<Frozen, String>>,
}

/// Λ̃₀ decomposed once at the node: λ, W, W⁻¹, R̃₁ = W⁻¹Λ̃₁W, R̃₂ = W⁻¹Λ̃₂W, κ₂(W).
#[derive(Debug)]
struct Frozen {
    lambda: Vec<C64>,
    w: Mat,
    w_inv: Mat,
    r1: Mat,
    r2: Mat,
    kappa2: f64,
    /// The decomposition's counted work (a sub-step's in the other form: the fallback's measure), and whether it
    /// was booked yet.
    made: Work,
    booked: std::sync::atomic::AtomicBool,
}


impl Clone for Cell {
    fn clone(&self) -> Cell {
        Cell { g0: self.g0.clone(), g1: self.g1.clone(), g2: self.g2.clone(), steps: Mutex::new(Vec::new()), frozen: std::sync::OnceLock::new() }
    }
}

/// One sub-step frozen at its middle: λ, W, W⁻¹, R₁, R₂, κ₂(W), its length h′.
#[derive(Debug)]
struct Sub {
    lambda: Vec<C64>,
    w: Mat,
    w_inv: Mat,
    r1: Mat,
    r2: Mat,
    kappa2: f64,
    h: f64,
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

/// W⁻¹·M·W of a decomposition (W its right vectors, W⁻¹ its left). Work: two products, counted.
fn similar(left: &Mat, right: &Mat, m: &Mat, work: &mut Work) -> Mat {
    let (a, w1) = Mat::mul(left, m);
    let (b, w2) = Mat::mul(&a, right);
    *work += w1 + w2;
    b
}

/// The cell of a node from Λ̃₀, Λ̃₁, Λ̃₂ (k × k each). Err where one is not finite. Work: none counted (the sub-steps'
/// decompositions are counted where a stretch makes them).
pub(crate) fn cells(g0: &Mat, g1: &Mat, g2: &Mat) -> Result<(Cell, Work), String> {
    let finite = |m: &Mat| m.data.iter().all(|x| x.re.is_finite() && x.im.is_finite());
    if !finite(g0) || !finite(g1) || !finite(g2) {
        return Err("the cell's generator is not finite".into());
    }
    Ok((Cell { g0: g0.clone(), g1: g1.clone(), g2: g2.clone(), steps: Mutex::new(Vec::new()), frozen: std::sync::OnceLock::new() }, Work::default()))
}

/// A frozen decomposition's dimension.
fn k_of(f: &Frozen) -> usize {
    f.lambda.len()
}

impl Cell {
    /// The cell's dimension.
    pub(crate) fn dim(&self) -> usize {
        self.g0.rows
    }

    /// The sub-steps of a → b, decomposed at their middles (made once per stretch). Err where a sub-step's generator
    /// does not decompose or its interaction picture is not finite. Work: per sub-step one decomposition and four
    /// products, counted where made.
    fn subs(&self, a: f64, b: f64, substeps: usize, work: &mut Work) -> Result<Arc<Vec<Sub>>, String> {
        let key = (a.to_bits(), b.to_bits(), substeps);
        if let Some((_, v)) = self.steps.lock().expect("the cell's steps").iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let n = substeps.max(1);
        let hp = (b - a) / n as f64;
        let mut out = Vec::with_capacity(n);
        for step in 0..n {
            let c = a + hp * (step as f64 + 0.5);
            let mut g = self.g0.clone();
            *work += g.add_scaled(C64::real(c), &self.g1);
            *work += g.add_scaled(C64::real(0.5 * c * c), &self.g2);
            let mut gd = self.g1.clone();
            *work += gd.add_scaled(C64::real(c), &self.g2);
            let (e, w) = eig(&g).map_err(|e| format!("a sub-step's generator does not decompose ({e:?})"))?;
            *work += w;
            let r1 = similar(&e.left, &e.right, &gd, work);
            let r2 = similar(&e.left, &e.right, &self.g2, work);
            let finite = |v: &[C64]| v.iter().all(|x| x.re.is_finite() && x.im.is_finite());
            if !finite(&r1.data) || !finite(&r2.data) || !finite(&e.values) {
                return Err("a sub-step's Ω̃ is not finite".into());
            }
            out.push(Sub { lambda: e.values, w: e.right, w_inv: e.left, r1, r2, kappa2: e.kappa2, h: hp });
        }
        let v = Arc::new(out);
        self.steps.lock().expect("the cell's steps").push((key, v.clone()));
        Ok(v)
    }

    /// The rounding of a stretch's sub-steps relative to the state: Σ κ₂(W)·u·(1 + h′·spread Re λ).
    fn rounding_of(subs: &[Sub]) -> f64 {
        subs.iter()
            .map(|s| {
                let re = s.lambda.iter().map(|l| l.re);
                let spread = re.clone().fold(f64::NEG_INFINITY, f64::max) - re.fold(f64::INFINITY, f64::min);
                s.kappa2 * rounding(s.lambda.len()) * (1.0 + s.h.abs() * spread.max(0.0))
            })
            .sum()
    }

    /// One sub-step on columns (k × m), its moments formed once. Work: k² moments, k²·m products, the basis changes.
    fn step(sub: &Sub, x: &Mat, work: &mut Work) -> Mat {
        let k = sub.lambda.len();
        let (xh, w) = Mat::mul(&sub.w_inv, x);
        *work += w;
        let hp = sub.h;
        let s0 = -0.5 * hp;
        // E = diag(e^{λh′}) + Ê.
        let mut e = Mat::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let m = moments(sub.lambda[i], sub.lambda[j], hp);
                let i1 = m[0].scale(s0) + m[1];
                let i2 = m[0].scale(s0 * s0) + m[1].scale(2.0 * s0) + m[2];
                e[(i, j)] = sub.r1[(i, j)] * i1 + sub.r2[(i, j)] * i2.scale(0.5);
            }
            e[(i, i)] += (sub.lambda[i].scale(hp)).exp();
        }
        *work += Work((4.0 * ELEMENTARY + 6.0 * COMPLEX) * (k * k) as f64);
        let (y, w1) = Mat::mul(&e, &xh);
        let (out, w2) = Mat::mul(&sub.w, &y);
        *work += w1 + w2;
        out
    }

    /// The node-frozen decomposition (made once). Work: counted where made.
    fn frozen(&self, work: &mut Work) -> Result<&Frozen, String> {
        let made = self.frozen.get_or_init(|| {
            let mut w = Work::default();
            let (e, wk) = eig(&self.g0).map_err(|e| format!("the cell's generator does not decompose ({e:?})"))?;
            w += wk;
            let r1 = similar(&e.left, &e.right, &self.g1, &mut w);
            let r2 = similar(&e.left, &e.right, &self.g2, &mut w);
            Ok(Frozen { lambda: e.values, w: e.right, w_inv: e.left, r1, r2, kappa2: e.kappa2, made: w, booked: std::sync::atomic::AtomicBool::new(false) })
        });
        let f = made.as_ref().map_err(|e| e.clone())?;
        if !f.booked.swap(true, std::sync::atomic::Ordering::Relaxed) {
            *work += f.made;
        }
        Ok(f)
    }

    /// One sub-step [s0, s0 + h′] in the node-frozen form on columns x̂ (eigenbasis): e^{Λh′/2}·e^{Ω̃}·e^{Λh′/2},
    /// Ω̃_ij = ∫_{−a}^{a} V_ij(c + τ)·e^{−(λ_i − λ_j)τ} dτ, V(δ) = δR̃₁ + ½δ²R̃₂, c the sub-step's middle, a = h′/2; e^{Ω̃}
    /// by Taylor in ⌈‖Ω̃‖₁⌉ segments. Work: the k² moments, the Taylor products, counted.
    fn frozen_step(f: &Frozen, x: &Mat, s0: f64, hp: f64, budget: f64, work: &mut Work) -> Option<Mat> {
        let k = f.lambda.len();
        let a = 0.5 * hp;
        let c = s0 + a;
        let mut om = Mat::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let d = f.lambda[i] - f.lambda[j];
                // J_m = ∫_{−a}^{a} τ^m e^{−dτ} dτ = e^{da}(2a)^{m+1}∫₀¹(u − ½)^m e^{wu} du, w = −2ad.
                let w = d.scale(-2.0 * a);
                let (phi, psi) = kernels(if w.re <= 0.0 { w } else { -w });
                let ik: [C64; 3] = if w.re <= 0.0 { phi } else { let e = w.exp(); [e * psi[0], e * psi[1], e * psi[2]] };
                let k0 = ik[0];
                let k1 = ik[1] - ik[0].scale(0.5);
                let k2 = ik[2] - ik[1] + ik[0].scale(0.25);
                let pre = (d.scale(a)).exp();
                let l = 2.0 * a;
                let j0 = pre * k0.scale(l);
                let j1 = pre * k1.scale(l * l);
                let j2 = pre * k2.scale(l * l * l);
                om[(i, j)] = f.r1[(i, j)] * (j0.scale(c) + j1) + f.r2[(i, j)] * (j0.scale(c * c) + j1.scale(2.0 * c) + j2).scale(0.5);
            }
        }
        *work += Work((6.0 * ELEMENTARY + 10.0 * COMPLEX) * (k * k) as f64);
        let half = |m: &Mat| -> Mat {
            let mut out = m.clone();
            for i in 0..k {
                let e = (f.lambda[i].scale(a)).exp();
                for jc in 0..m.cols {
                    out[(i, jc)] = out[(i, jc)] * e;
                }
            }
            out
        };
        let mut y = half(x);
        // e^{Ω̃}·y by Taylor in segments.
        let norm = (0..k).map(|i| (0..k).map(|j| om[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
        // The Taylor's least counted work, a segment's first product: past the other form's budget, none.
        let segments_f = norm.ceil().max(1.0);
        if !norm.is_finite() || segments_f * COMPLEX * (k * k * x.cols) as f64 > budget {
            return None;
        }
        let segments = segments_f as usize;
        let scaled = Mat { rows: k, cols: k, data: om.data.iter().map(|z| z.scale(1.0 / segments as f64)).collect() };
        for _ in 0..segments {
            let mut term = y.clone();
            let mut sum = y.clone();
            let mut n = 1.0;
            loop {
                let (t, w) = Mat::mul(&scaled, &term);
                *work += w;
                term = Mat { rows: t.rows, cols: t.cols, data: t.data.iter().map(|z| z.scale(1.0 / n)).collect() };
                let tn: f64 = term.data.iter().map(|z| z.abs()).fold(0.0, f64::max);
                let sn: f64 = sum.data.iter().map(|z| z.abs()).fold(0.0, f64::max);
                for (o, t) in sum.data.iter_mut().zip(&term.data) {
                    *o += *t;
                }
                if tn <= UNIT_ROUNDOFF * sn || n > 60.0 {
                    break;
                }
                n += 1.0;
            }
            y = sum;
        }
        Some(half(&y))
    }

    /// The node-frozen form where it stands (spec 16 §9.5, the coordinator's ruling of 2026-11-25; the prototype's cell):
    /// none where it fails, Ω̃ or its result is not finite, or its Taylor's counted work is more than the per-sub-step
    /// form's (a decomposition and four products a sub-step) -- the stiff block's way, by cost, no number set.
    fn frozen_or_not(&self, x: &Mat, a: f64, b: f64, substeps: usize) -> Option<(Mat, f64, Work)> {
        let (m, r, w) = self.frozen_map(x, a, b, substeps).ok()?;
        if !m.data.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            return None;
        }
        let f = self.frozen.get()?.as_ref().ok()?;
        let k = self.dim();
        let per_sub = f.made.0 + 4.0 * COMPLEX * (k * k * k) as f64;
        let other = substeps.max(1) as f64 * per_sub;
        (w.0 <= other + f.made.0).then_some((m, r, w))
    }

    /// The node-frozen form of `map`/`advance` on columns x (k × m). Work: counted.
    fn frozen_map(&self, x: &Mat, a: f64, b: f64, substeps: usize) -> Result<(Mat, f64, Work), String> {
        let mut work = Work::default();
        let f = self.frozen(&mut work)?;
        let k = self.dim();
        let budget = f.made.0 + 4.0 * COMPLEX * (k * k * k) as f64;
        let (xh, w) = Mat::mul(&f.w_inv, x);
        work += w;
        let n = substeps.max(1);
        let hp = (b - a) / n as f64;
        let mut y = xh;
        for step in 0..n {
            y = Cell::frozen_step(f, &y, a + hp * step as f64, hp, budget, &mut work).ok_or("the frozen form costs more than the per-sub-step one")?;
        }
        let (out, w) = Mat::mul(&f.w, &y);
        work += w;
        let re = f.lambda.iter().map(|l| l.re);
        let spread = re.clone().fold(f64::NEG_INFINITY, f64::max) - re.fold(f64::INFINITY, f64::min);
        Ok((out, f.kappa2 * rounding(k_of(f)) * (1.0 + (b - a).abs() * spread.max(0.0)), work))
    }

    /// The stretch's map a → b (k × k) in `substeps` sub-steps, and its rounding (relative). Err as `subs`. Work: the
    /// sub-steps' decompositions where made, their steps, counted.
    pub(crate) fn map(&self, a: f64, b: f64, substeps: usize) -> Result<(Mat, f64, Work), String> {
        if let Some(done) = self.frozen_or_not(&Mat::identity(self.dim()), a, b, substeps) {
            return Ok(done);
        }
        let mut work = Work::default();
        let subs = self.subs(a, b, substeps, &mut work)?;
        let mut m = Mat::identity(self.dim());
        for sub in subs.iter() {
            m = Cell::step(sub, &m, &mut work);
        }
        Ok((m, Cell::rounding_of(&subs), work))
    }

    /// x advanced from the offset a to b (a ≤ b, offsets from the node) in `substeps` sub-steps, and the rounding
    /// (relative). Err as `subs`. Work: as `map` on one column.
    pub(crate) fn advance(&self, x: &[C64], a: f64, b: f64, substeps: usize) -> Result<(Vec<C64>, f64, Work), String> {
        if let Some((m, r, w)) = self.frozen_or_not(&Mat { rows: x.len(), cols: 1, data: x.to_vec() }, a, b, substeps) {
            return Ok((m.data, r, w));
        }
        let mut work = Work::default();
        let subs = self.subs(a, b, substeps, &mut work)?;
        let mut v = Mat { rows: x.len(), cols: 1, data: x.to_vec() };
        for sub in subs.iter() {
            v = Cell::step(sub, &v, &mut work);
        }
        Ok((v.data, Cell::rounding_of(&subs), work))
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
