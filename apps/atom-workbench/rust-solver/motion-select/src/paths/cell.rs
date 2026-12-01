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
use motion_core::{eig, Mat, Work, C64, COMPLEX, DIVISION, ELEMENTARY, MOVED};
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
    /// The node-frozen form's sub-steps by (start, length) (the coordinator's ruling of 2026-11-25, round 12): each
    /// one's Ω̃ made once, for every map and advance over it; none where Ω̃ is not finite or its Taylor costs more.
    omegas: Mutex<Vec<((u64, u64), Arc<Option<Omega>>)>>,
    /// LIMIT-B prototype: the whole sector advanced directly, diag(mu) + B C frozen at the node (ETDRK4).
    direct: Option<Arc<Direct>>,
}

/// LIMIT-B prototype: the dressed sector generator diag(mu) + B C.
#[derive(Debug)]
pub(crate) struct Direct {
    pub mu: Vec<C64>,
    pub b: Mat,
    pub c: Mat,
}

/// e^z, phi1, phi2, phi3 (series for small |z|).
fn phis(z: C64) -> (C64, C64, C64, C64) {
    let ez = z.exp();
    if z.norm_sqr() < 0.25 {
        let mut p = [C64::ZERO; 3];
        for k in 1..=3usize {
            let mut fact = 1.0f64;
            for i in 1..=k {
                fact *= i as f64;
            }
            let mut sum = C64::ZERO;
            let mut zn = C64::ONE;
            for n in 0..18usize {
                if n > 0 {
                    fact *= (n + k) as f64;
                    zn = zn * z;
                }
                sum = sum + zn.scale(1.0 / fact);
            }
            p[k - 1] = sum;
        }
        (ez, p[0], p[1], p[2])
    } else {
        let p1 = (ez - C64::ONE) / z;
        let p2 = (ez - C64::ONE - z) / (z * z);
        let p3 = (ez - C64::ONE - z - (z * z).scale(0.5)) / (z * z * z);
        (ez, p1, p2, p3)
    }
}

impl Direct {
    fn n(&self, y: &[C64], work: &mut Work) -> Vec<C64> {
        let (cy, w1) = self.c.apply(y);
        let (bc, w2) = self.b.apply(&cy);
        *work += w1 + w2;
        bc
    }
    /// ETDRK4 (Cox--Matthews) over h in n sub-steps.
    fn advance(&self, x: &[C64], h: f64, n: usize, work: &mut Work) -> Vec<C64> {
        let n = n.max(1);
        let dt = h / n as f64;
        let d = self.mu.len();
        let co: Vec<(C64, C64, C64, C64, C64, C64)> = self
            .mu
            .iter()
            .map(|&m| {
                let (e2, p1h, _, _) = phis(m.scale(0.5 * dt));
                let (e, p1, p2, p3) = phis(m.scale(dt));
                let f1 = p1 - p2.scale(3.0) + p3.scale(4.0);
                let f2 = p2 - p3.scale(2.0);
                let f3 = p3.scale(4.0) - p2;
                (e2, p1h.scale(0.5 * dt), e, f1.scale(dt), f2.scale(2.0 * dt), f3.scale(dt))
            })
            .collect();
        *work += Work(motion_core::ELEMENTARY * 4.0 * d as f64);
        let mut y = x.to_vec();
        for _ in 0..n {
            let ny = self.n(&y, work);
            let a: Vec<C64> = (0..d).map(|i| co[i].0 * y[i] + co[i].1 * ny[i]).collect();
            let na = self.n(&a, work);
            let b: Vec<C64> = (0..d).map(|i| co[i].0 * y[i] + co[i].1 * na[i]).collect();
            let nb = self.n(&b, work);
            let c: Vec<C64> = (0..d).map(|i| co[i].0 * a[i] + co[i].1 * (nb[i].scale(2.0) - ny[i])).collect();
            let nc = self.n(&c, work);
            y = (0..d).map(|i| co[i].2 * y[i] + co[i].3 * ny[i] + co[i].4 * (na[i] + nb[i]) + co[i].5 * nc[i]).collect();
            *work += Work(motion_core::COMPLEX * 12.0 * d as f64);
        }
        y
    }
}

impl Direct {
    fn l(&self, y: &[C64], work: &mut Work) -> Vec<C64> {
        let n = self.n(y, work);
        (0..y.len()).map(|i| self.mu[i] * y[i] + n[i]).collect()
    }
}

/// LIMIT-G: ETDRK4 from node a to node b on a's coordinates, the generator linear in time from a's to b's (b's taken to
/// a's coordinates through the transfers): L(s) = D_a + N_a + (s/T)(T_ba L_b T_ab − L_a), the change in the remainder.
#[allow(clippy::too_many_arguments)]
pub(crate) fn interp_advance(ca: &Cell, cb: &Cell, ab: &dyn Fn(&[C64], &mut Work) -> Vec<C64>, ba: &dyn Fn(&[C64], &mut Work) -> Vec<C64>, x: &[C64], total: f64, n: usize, work: &mut Work) -> Option<Vec<C64>> {
    let (da, db) = (ca.direct.as_ref()?, cb.direct.as_ref()?);
    let n = n.max(1);
    let dt = total / n as f64;
    let d = da.mu.len();
    let co: Vec<(C64, C64, C64, C64, C64, C64)> = da
        .mu
        .iter()
        .map(|&m| {
            let (e2, p1h, _, _) = phis(m.scale(0.5 * dt));
            let (e, p1, p2, p3) = phis(m.scale(dt));
            let f1 = p1 - p2.scale(3.0) + p3.scale(4.0);
            let f2 = p2 - p3.scale(2.0);
            let f3 = p3.scale(4.0) - p2;
            (e2, p1h.scale(0.5 * dt), e, f1.scale(dt), f2.scale(2.0 * dt), f3.scale(dt))
        })
        .collect();
    let rem = |s: f64, y: &[C64], work: &mut Work| -> Vec<C64> {
        let na = da.n(y, work);
        let frac = s / total;
        if frac == 0.0 {
            return na;
        }
        let la: Vec<C64> = (0..d).map(|i| da.mu[i] * y[i] + na[i]).collect();
        let yb = ab(y, work);
        let lb = db.l(&yb, work);
        let lba = ba(&lb, work);
        (0..d).map(|i| na[i] + (lba[i] - la[i]).scale(frac)).collect()
    };
    let mut y = x.to_vec();
    for k in 0..n {
        let s0 = k as f64 * dt;
        let ny = rem(s0, &y, work);
        let a: Vec<C64> = (0..d).map(|i| co[i].0 * y[i] + co[i].1 * ny[i]).collect();
        let na = rem(s0 + 0.5 * dt, &a, work);
        let b: Vec<C64> = (0..d).map(|i| co[i].0 * y[i] + co[i].1 * na[i]).collect();
        let nb = rem(s0 + 0.5 * dt, &b, work);
        let c: Vec<C64> = (0..d).map(|i| co[i].0 * a[i] + co[i].1 * (nb[i].scale(2.0) - ny[i])).collect();
        let nc = rem(s0 + dt, &c, work);
        y = (0..d).map(|i| co[i].2 * y[i] + co[i].3 * ny[i] + co[i].4 * (na[i] + nb[i]) + co[i].5 * nc[i]).collect();
    }
    Some(y)
}

/// LIMIT-B prototype: a direct whole-sector cell.
pub(crate) fn direct_cell(mu: Vec<C64>, b: Mat, c: Mat) -> Cell {
    let d = mu.len();
    Cell { g0: Mat::zeros(d, 1), g1: Mat::zeros(1, 1), g2: Mat::zeros(1, 1), steps: Mutex::new(Vec::new()), frozen: std::sync::OnceLock::new(), omegas: Mutex::new(Vec::new()), direct: Some(Arc::new(Direct { mu, b, c })) }
}

/// One node-frozen sub-step: Ω̃ over its Taylor segments, their count, and e^{λh′/2}.
#[derive(Debug)]
struct Omega {
    scaled: Mat,
    segments: usize,
    half: Vec<C64>,
}

thread_local! {
    /// The Taylor series' term and next term, kept per thread: the products write into them (`Mat::mul_into`), no
    /// allocation a term.
    static TAYLOR: std::cell::RefCell<(Mat, Mat)> = std::cell::RefCell::new((Mat::default(), Mat::default()));
}

/// LIMIT-M6 (research): `frozen_step` on a map's columns by e^{Ω̃} made once (ZLC_M6EXPM).
fn m6expm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M6EXPM").is_ok())
}

/// e^{Ω̃}·y by its Taylor series in `segments` segments of Ω̃/segments (`Omega::scaled`), each summed until a term is
/// within the round-off of the sum (`UNIT_ROUNDOFF`, the largest moduli; at most 60 terms), the terms on the thread's
/// buffers (`TAYLOR`). Work: per term the product (`Mat::mul_into`), its scaling, the two moduli and the sum, counted.
fn taylor(o: &Omega, y: &Mat, work: &mut Work) -> Mat {
    let mut sum = y.clone();
    TAYLOR.with(|cell| {
        let mut buffers = cell.borrow_mut();
        let (term, next) = &mut *buffers;
        for _ in 0..o.segments {
            let _kt = motion_core::kt::enter(if sum.cols > 1 { motion_core::kt::ADV_SEG_MAT } else { motion_core::kt::ADV_SEG_VEC });
            (term.rows, term.cols) = (sum.rows, sum.cols);
            term.data.clear();
            term.data.extend_from_slice(&sum.data);
            let mut n = 1.0;
            loop {
                *work += Mat::mul_into(&o.scaled, term, next);
                let inv = 1.0 / n;
                let (mut tn, mut sn) = (0.0f64, 0.0f64);
                for (s, t) in sum.data.iter_mut().zip(next.data.iter_mut()) {
                    *t = t.scale(inv);
                    tn = tn.max(t.abs());
                    sn = sn.max(s.abs());
                    *s += *t;
                }
                // The term's scaling, the two moduli and the sum.
                *work += Work((0.5 * COMPLEX + 2.0 * DIVISION + MOVED) * next.data.len() as f64);
                std::mem::swap(term, next);
                if tn <= UNIT_ROUNDOFF * sn || n > 60.0 {
                    break;
                }
                n += 1.0;
            }
        }
    });
    sum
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
        Cell { g0: self.g0.clone(), g1: self.g1.clone(), g2: self.g2.clone(), steps: Mutex::new(Vec::new()), frozen: std::sync::OnceLock::new(), omegas: Mutex::new(Vec::new()), direct: self.direct.clone() }
    }
}

/// One sub-step frozen at its middle: λ, W, W⁻¹, R₁, R₂, κ₂(W), its length h′.
#[derive(Debug)]
#[derive(Clone)]
struct Sub {
    lambda: Vec<C64>,
    w: Mat,
    w_inv: Mat,
    r1: Mat,
    r2: Mat,
    kappa2: f64,
    h: f64,
    /// LIMIT-M8: the sub-step's middle offset (its generator's), for `subs`' reuse by middle and length.
    c: f64,
}


/// The series' coefficients of `kernels_counted`, φ_m: 1/(n!(n + m + 1)), ψ_m: m!/(n + m + 1)!, n = 0 … N, and N:
/// the least with 2/(N + 1)! ≤ u·cos(1)/(3e). For |w| ≤ 1 and Re w ≤ 0 each term is at most 1/n!, so the tail past N
/// is at most 2/(N + 1)!; and |φ_m|, |ψ_m| ≥ cos(1)/(e(m + 1)) there (an average of e^{wx}, of modulus ≥ 1/e and
/// phase within 1 rad, against a weight of mass 1/(m + 1)): the truncation is within the round-off of the least of
/// the six values, as the summation to round-off was.
fn kernel_series() -> &'static [[[f64; 3]; 2]] {
    static SERIES: std::sync::OnceLock<Vec<[[f64; 3]; 2]>> = std::sync::OnceLock::new();
    SERIES.get_or_init(|| {
        let bound = UNIT_ROUNDOFF * 1.0f64.cos() / (3.0 * std::f64::consts::E);
        let (mut n, mut factorial) = (0usize, 1.0f64);
        while 2.0 / (factorial * (n + 1) as f64) > bound {
            n += 1;
            factorial *= n as f64;
        }
        let mut c = Vec::with_capacity(n + 1);
        let mut nf = 1.0f64;
        for k in 0..=n {
            if k > 0 {
                nf *= k as f64;
            }
            let mut row = [[0.0; 3]; 2];
            for m in 0..3 {
                row[0][m] = 1.0 / (nf * (k + m + 1) as f64);
                // m!/(k + m + 1)! = (m!/k!)/((k + 1)…(k + m + 1)).
                let mut r = [1.0, 1.0, 2.0][m] / nf;
                for j in 1..=(m + 1) {
                    r /= (k + j) as f64;
                }
                row[1][m] = r;
            }
            c.push(row);
        }
        c
    })
}

/// The recursions' branch of `kernels_counted`: one exp, five complex divisions (a real division and two products
/// each), five subtractions, two scalings.
const KERNEL_RECURSION: f64 = ELEMENTARY + 5.0 * (DIVISION + 2.0 * COMPLEX) + 5.0 * MOVED + COMPLEX;

/// φ_m(w) = ∫₀¹ x^m e^{wx} dx and ψ_m(w) = ∫₀¹ (1 − x)^m e^{wx} dx for m = 0, 1, 2 and Re w ≤ 0: the series
/// φ_m = Σ wⁿ/(n!(n + m + 1)), ψ_m = Σ wⁿ·m!/(n + m + 1)! to round-off where |w| ≤ 1 (`kernel_series`); beyond, the recursions
/// φ₀ = ψ₀ = (e^w − 1)/w, φ_m = (e^w − m·φ_{m−1})/w, ψ_m = (m·ψ_{m−1} − 1)/w, whose leading terms do not cancel there.
/// The six series by Horner on `kernel_series`'s coefficients where |w| ≤ 1, else the recursions. Work: counted as
/// performed (six Horner steps a coefficient, or the recursions').
pub(crate) fn kernels_counted(w: C64) -> ([C64; 3], [C64; 3], Work) {
    if w.abs() <= 1.0 {
        let c = kernel_series();
        let mut phi = [C64::ZERO; 3];
        let mut psi = [C64::ZERO; 3];
        for row in c.iter().rev() {
            for m in 0..3 {
                phi[m] = phi[m] * w + C64::real(row[0][m]);
                psi[m] = psi[m] * w + C64::real(row[1][m]);
            }
        }
        (phi, psi, Work((6 * c.len()) as f64 * (COMPLEX + 0.5 * MOVED) + DIVISION))
    } else {
        let e = w.exp();
        let p0 = (e - C64::ONE) / w;
        let p1 = (e - p0) / w;
        let p2 = (e - p1.scale(2.0)) / w;
        let q1 = (p0 - C64::ONE) / w;
        let q2 = (q1.scale(2.0) - C64::ONE) / w;
        ([p0, p1, p2], [p0, q1, q2], Work(KERNEL_RECURSION))
    }
}

/// LIMIT-M6 (research, ZLC_M6KER): `kernels_counted`'s φ (psi false) or ψ alone -- the three chains a caller reads,
/// each with the same arithmetic as there; the work counted as `kernels_counted` counts it (the decisions that read
/// counted work stay as they were).
pub(crate) fn kernels_one(w: C64, psi: bool) -> ([C64; 3], Work) {
    if !m6ker() {
        let (p, q, wk) = kernels_counted(w);
        return (if psi { q } else { p }, wk);
    }
    if w.abs() <= 1.0 {
        let c = kernel_series();
        let mut out = [C64::ZERO; 3];
        let col = psi as usize;
        for row in c.iter().rev() {
            for m in 0..3 {
                out[m] = out[m] * w + C64::real(row[col][m]);
            }
        }
        (out, Work((6 * c.len()) as f64 * (COMPLEX + 0.5 * MOVED) + DIVISION))
    } else {
        let e = w.exp();
        let p0 = (e - C64::ONE) / w;
        let out = if psi {
            let q1 = (p0 - C64::ONE) / w;
            let q2 = (q1.scale(2.0) - C64::ONE) / w;
            [p0, q1, q2]
        } else {
            let p1 = (e - p0) / w;
            let p2 = (e - p1.scale(2.0)) / w;
            [p0, p1, p2]
        };
        (out, Work(KERNEL_RECURSION))
    }
}

/// LIMIT-M7 (ZLC_M7OMEGA): `Cell::omega_of_m7`.
fn m7omega() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7OMEGA").is_ok())
}

fn m6ker() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M6KER").is_ok())
}

/// J_m = ∫₀^h τ^m e^{a(h − τ) + bτ} dτ, m = 0, 1, 2, the slower decay taken out: e^{ah}h^{m+1}φ_m((b − a)h) where
/// Re b ≤ Re a, e^{bh}h^{m+1}ψ_m((a − b)h) otherwise. Work: the kernels' as performed, one exp, three products and
/// scalings, counted.
pub(crate) fn moments(a: C64, b: C64, h: f64, work: &mut Work) -> [C64; 3] {
    let (e, k, w) = if b.re <= a.re {
        let (phi, w) = kernels_one((b - a).scale(h), false);
        ((a.scale(h)).exp(), phi, w)
    } else {
        let (psi, w) = kernels_one((a - b).scale(h), true);
        ((b.scale(h)).exp(), psi, w)
    };
    *work += w + Work(ELEMENTARY + 4.5 * COMPLEX + 2.0 * MOVED);
    [e * k[0].scale(h), e * k[1].scale(h * h), e * k[2].scale(h * h * h)]
}

/// W⁻¹·M·W of a decomposition (W its right vectors, W⁻¹ its left). Work: two products, counted.
fn similar(left: &Mat, right: &Mat, m: &Mat, work: &mut Work) -> Mat {
    // LIMIT-K round 6 (item 2): W⁻¹·0·W is the zero matrix exactly (a frozen node's Λ̃₁ and Λ̃₂): not multiplied.
    // The counted work stays the two products' (the selection's work account is unchanged).
    if m.data.iter().all(|z| *z == C64::ZERO) {
        *work += Work((left.rows * left.cols * m.cols + left.rows * m.cols * right.cols) as f64 * COMPLEX);
        return Mat::zeros(left.rows, right.cols);
    }
    let (a, w1) = Mat::mul(left, m);
    let (b, w2) = Mat::mul(&a, right);
    *work += w1 + w2;
    b
}

/// LIMIT-K: a cell's Λ̃₀ and Λ̃₁ (the research checks).
impl Cell {
    pub(crate) fn study_g(&self) -> (&Mat, &Mat) {
        (&self.g0, &self.g1)
    }
    pub(crate) fn study_g2(&self) -> &Mat {
        &self.g2
    }
}

/// The cell of a node from Λ̃₀, Λ̃₁, Λ̃₂ (k × k each). Err where one is not finite. Work: none counted (the sub-steps'
/// decompositions are counted where a stretch makes them).
pub(crate) fn cells(g0: &Mat, g1: &Mat, g2: &Mat) -> Result<(Cell, Work), String> {
    let finite = |m: &Mat| m.data.iter().all(|x| x.re.is_finite() && x.im.is_finite());
    if !finite(g0) || !finite(g1) || !finite(g2) {
        return Err("the cell's generator is not finite".into());
    }
    Ok((Cell { g0: g0.clone(), g1: g1.clone(), g2: g2.clone(), steps: Mutex::new(Vec::new()), frozen: std::sync::OnceLock::new(), omegas: Mutex::new(Vec::new()), direct: None }, Work::default()))
}

/// The cell of a node whose Λ̃₀ = `g0` is decomposed already (`made` that decomposition, `cost` its counted work,
/// booked where it was made): the node-frozen form reads it, no second decomposition (the selection's N cell on F9's
/// eig(Λ_k), the coordinator's ruling of 2026-11-25, round 12). Err where one is not finite. Work: R̃₁, R̃₂'s
/// products, counted.
pub(crate) fn cells_on(g0: &Mat, g1: &Mat, g2: &Mat, made: &motion_core::Eig, cost: Work) -> Result<(Cell, Work), String> {
    let (c, _) = cells(g0, g1, g2)?;
    let mut w = Work::default();
    let r1 = similar(&made.left, &made.right, g1, &mut w);
    let r2 = similar(&made.left, &made.right, g2, &mut w);
    // `made` holds the decomposition's own work (the fallback's measure), booked already where it was made.
    let f = Frozen { lambda: made.values.clone(), w: made.right.clone(), w_inv: made.left.clone(), r1, r2, kappa2: made.kappa2, made: cost, booked: std::sync::atomic::AtomicBool::new(true) };
    let _ = c.frozen.set(Ok(f));
    Ok((c, w))
}

/// A frozen decomposition's dimension.
fn k_of(f: &Frozen) -> usize {
    f.lambda.len()
}

impl Cell {
    /// The cell's dimension.
    /// LIMIT-Y2 research: bytes held, its sub-steps' and Ω̃ caches included.
    pub(crate) fn study_bytes(&self) -> usize {
        let m = |x: &Mat| 16 * x.data.len();
        let mut b = m(&self.g0) + m(&self.g1) + m(&self.g2);
        for (_, subs) in self.steps.lock().unwrap().iter() {
            for s in subs.iter() {
                b += 16 * s.lambda.len() + m(&s.w) + m(&s.w_inv) + m(&s.r1) + m(&s.r2);
            }
        }
        if let Some(Ok(f)) = self.frozen.get() {
            b += 16 * f.lambda.len() + m(&f.w) + m(&f.w_inv) + m(&f.r1) + m(&f.r2);
        }
        for (_, o) in self.omegas.lock().unwrap().iter() {
            if let Some(o) = o.as_ref() {
                b += m(&o.scaled) + 16 * o.half.len();
            }
        }
        if let Some(d) = &self.direct {
            b += 16 * d.mu.len() + m(&d.b) + m(&d.c);
        }
        b
    }
    pub(crate) fn dim(&self) -> usize {
        self.g0.rows
    }

    /// LIMIT-M7 (ZLC_M7COMPACT): the stretches' caches let go (sub-steps' decompositions and Ω̃ by (start, length):
    /// they depend on the spacing; a kept node's cell at another spacing makes its own).
    pub(crate) fn drop_caches(&self) {
        self.steps.lock().expect("the cell's steps").clear();
        self.omegas.lock().expect("the cell's sub-steps").clear();
    }

    /// The counted work of one step of this cell's e^{Ω̃} by its Taylor series from the node to the offset b (the
    /// prototype's `taylor_work`, impl-s paths.rs l.1291–1302; spec 16 l.128): ⌈‖Ω̃(0, b)‖₁⌉ segments of K terms, K the
    /// least with 1/K! ≤ the unit round-off, each term Ω̃ on a vector, k² complex multiply-adds; Ω̃'s own entries beside,
    /// k² moments. Without bound where the node-frozen form does not decompose or Ω̃ is not finite. Work: the
    /// decomposition (once a cell) and Ω̃'s kernels, counted.
    pub(crate) fn taylor_work(&self, b: f64, work: &mut Work) -> f64 {
        let Ok(f) = self.frozen(work) else { return f64::INFINITY };
        let (_, norm) = Cell::omega_of(f, 0.0, b, work);
        if !norm.is_finite() {
            return f64::INFINITY;
        }
        let (mut terms, mut inverse) = (1usize, 1.0_f64);
        while inverse > UNIT_ROUNDOFF {
            terms += 1;
            inverse /= terms as f64;
        }
        let entries = (self.dim() * self.dim()) as f64;
        COMPLEX * entries * norm.ceil().max(1.0) * terms as f64 + ELEMENTARY * entries
    }

    /// The counted work of a whole sector's cell of dimension d at least (the prototype's `whole_work`, impl-s
    /// paths.rs l.1311–1318): its decomposition's eigenvectors and their inverse, 2d³, and the remainder's two
    /// transforms, 4d³.
    pub(crate) fn whole_work(d: usize) -> f64 {
        COMPLEX * 6.0 * (d * d * d) as f64
    }

    /// The sub-steps of a → b, decomposed at their middles (made once per stretch). Err where a sub-step's generator
    /// does not decompose or its interaction picture is not finite. Work: per sub-step one decomposition and four
    /// products, counted where made.
    fn subs(&self, a: f64, b: f64, substeps: usize, work: &mut Work) -> Result<Arc<Vec<Sub>>, String> {
        let key = (a.to_bits(), b.to_bits(), substeps);
        if let Some((_, v)) = self.steps.lock().expect("the cell's steps").iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let _kt = motion_core::kt::enter(motion_core::kt::ADV_SUBS);
        let n = substeps.max(1);
        let hp = (b - a) / n as f64;
        let mut out = Vec::with_capacity(n);
        for step in 0..n {
            let c = a + hp * (step as f64 + 0.5);
            // LIMIT-M8 (item 2): a sub-step of the same middle and length made already in another stretch of this cell
            // is the same generator, the same decomposition (counted under ZLC_M8EIGT; taken under ZLC_M8SUBREUSE).
            if m8_on() || m8subreuse() {
                let found = self.steps.lock().expect("the cell's steps").iter().find_map(|(_, v)| v.iter().find(|x| x.c.to_bits() == c.to_bits() && x.h.to_bits() == hp.to_bits()).cloned());
                if let Some(x) = found {
                    M8EIG[0][2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if m8subreuse() {
                        out.push(x);
                        continue;
                    }
                }
            }
            let mut g = self.g0.clone();
            *work += g.add_scaled(C64::real(c), &self.g1);
            *work += g.add_scaled(C64::real(0.5 * c * c), &self.g2);
            let mut gd = self.g1.clone();
            *work += gd.add_scaled(C64::real(c), &self.g2);
            m8_dump(&g);
            let t8 = m8_on().then(std::time::Instant::now);
            let (e, w) = eig(&g).map_err(|e| format!("a sub-step's generator does not decompose ({e:?})"))?;
            m8_count(0, t8);
            *work += w;
            let r1 = similar(&e.left, &e.right, &gd, work);
            let r2 = similar(&e.left, &e.right, &self.g2, work);
            let finite = |v: &[C64]| v.iter().all(|x| x.re.is_finite() && x.im.is_finite());
            if !finite(&r1.data) || !finite(&r2.data) || !finite(&e.values) {
                return Err("a sub-step's Ω̃ is not finite".into());
            }
            out.push(Sub { lambda: e.values, w: e.right, w_inv: e.left, r1, r2, kappa2: e.kappa2, h: hp, c });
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
        let _kt = motion_core::kt::enter(motion_core::kt::ADV_STEP);
        let k = sub.lambda.len();
        let (xh, w) = Mat::mul(&sub.w_inv, x);
        *work += w;
        let hp = sub.h;
        let s0 = -0.5 * hp;
        // E = diag(e^{λh′}) + Ê.
        let mut e = Mat::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let m = moments(sub.lambda[i], sub.lambda[j], hp, work);
                let i1 = m[0].scale(s0) + m[1];
                let i2 = m[0].scale(s0 * s0) + m[1].scale(2.0 * s0) + m[2];
                e[(i, j)] = sub.r1[(i, j)] * i1 + sub.r2[(i, j)] * i2.scale(0.5);
            }
            e[(i, i)] += (sub.lambda[i].scale(hp)).exp();
        }
        // Beside the moments: per element the I's scalings and sums, the two products; per row its exp.
        *work += Work((3.5 * COMPLEX + 4.0 * MOVED) * (k * k) as f64 + ELEMENTARY * k as f64);
        let (y, w1) = Mat::mul(&e, &xh);
        let (out, w2) = Mat::mul(&sub.w, &y);
        *work += w1 + w2;
        out
    }

    /// The node-frozen decomposition (made once). Work: counted where made.
    fn frozen(&self, work: &mut Work) -> Result<&Frozen, String> {
        let made = self.frozen.get_or_init(|| {
            let _kt = motion_core::kt::enter(motion_core::kt::ADV_FROZEN);
            let mut w = Work::default();
            let t8 = m8_on().then(std::time::Instant::now);
            let (e, wk) = eig(&self.g0).map_err(|e| format!("the cell's generator does not decompose ({e:?})"))?;
            m8_count(1, t8);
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

    /// Ω̃ of the sub-step [s0, s0 + h′] in the node-frozen form and its largest absolute row sum ‖Ω̃‖₁, the norm its
    /// Taylor segments are counted by (`omega`, `taylor_work`). Work: the k² kernels and moments as performed, counted.
    fn omega_of(f: &Frozen, s0: f64, hp: f64, work: &mut Work) -> (Mat, f64) {
        if m7omega() && m6ker() {
            return Cell::omega_of_m7(f, s0, hp, work);
        }
        let k = f.lambda.len();
        let a = 0.5 * hp;
        let c = s0 + a;
        let mut om = Mat::zeros(k, k);
        let mut w_kernels = Work::default();
        let mut turned = 0usize;
        for i in 0..k {
            for j in 0..k {
                let d = f.lambda[i] - f.lambda[j];
                // J_m = ∫_{−a}^{a} τ^m e^{−dτ} dτ = e^{da}(2a)^{m+1}∫₀¹(u − ½)^m e^{wu} du, w = −2ad.
                let w = d.scale(-2.0 * a);
                let (one, wk) = kernels_one(if w.re <= 0.0 { w } else { -w }, w.re > 0.0);
                w_kernels += wk;
                let ik: [C64; 3] = if w.re <= 0.0 {
                    one
                } else {
                    turned += 1;
                    let e = w.exp();
                    [e * one[0], e * one[1], e * one[2]]
                };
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
        // Beside the kernels, per element: d, w, k1, k2 (four sums, three scalings), e^{da}, the three J's (products and
        // scalings), Ω̃'s two products, five scalings and three sums; e^{w} and its three products where turned.
        *work += w_kernels
            + Work((ELEMENTARY + 8.0 * COMPLEX + 7.0 * MOVED) * (k * k) as f64 + (ELEMENTARY + 3.0 * COMPLEX) * turned as f64);
        let norm = (0..k).map(|i| (0..k).map(|j| om[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
        *work += Work((DIVISION + MOVED) * (k * k) as f64);
        (om, norm)
    }

    /// LIMIT-M7 (research, ZLC_M7OMEGA with ZLC_M6KER): `omega_of` with the kernels' series (|w| ≤ 1, the Horner
    /// chains) four elements at a time -- each lane the very operations of `kernels_one` on its own element, so the
    /// same bits; the four chains' latencies overlap instead of one element's three chains waiting on each other. The
    /// rest element by element as `omega_of`, the counted work summed in the same order.
    fn omega_of_m7(f: &Frozen, s0: f64, hp: f64, work: &mut Work) -> (Mat, f64) {
        let k = f.lambda.len();
        let a = 0.5 * hp;
        let c = s0 + a;
        let kk = k * k;
        // Per element: its kernel argument (Re ≤ 0), which chains, and its kernels where the series takes them.
        let mut arg = vec![C64::ZERO; kk];
        let mut col = vec![0usize; kk];
        let mut one = vec![[C64::ZERO; 3]; kk];
        let mut series: Vec<usize> = Vec::with_capacity(kk);
        for i in 0..k {
            for j in 0..k {
                let e = i * k + j;
                let d = f.lambda[i] - f.lambda[j];
                let w = d.scale(-2.0 * a);
                arg[e] = if w.re <= 0.0 { w } else { -w };
                col[e] = (w.re > 0.0) as usize;
                if arg[e].abs() <= 1.0 {
                    series.push(e);
                } else {
                    one[e] = kernels_one(arg[e], col[e] == 1).0;
                }
            }
        }
        let coef = kernel_series();
        let mut g = 0;
        while g < series.len() {
            let lanes = (series.len() - g).min(4);
            let idx: [usize; 4] = std::array::from_fn(|l| series[g + l.min(lanes - 1)]);
            let mut out = [[C64::ZERO; 3]; 4];
            for row in coef.iter().rev() {
                for l in 0..4 {
                    let (w, cl) = (arg[idx[l]], col[idx[l]]);
                    for m in 0..3 {
                        out[l][m] = out[l][m] * w + C64::real(row[cl][m]);
                    }
                }
            }
            for l in 0..lanes {
                one[idx[l]] = out[l];
            }
            g += lanes;
        }
        let series_work = Work((6 * coef.len()) as f64 * (COMPLEX + 0.5 * MOVED) + DIVISION);
        let mut om = Mat::zeros(k, k);
        let mut w_kernels = Work::default();
        let mut turned = 0usize;
        for i in 0..k {
            for j in 0..k {
                let e = i * k + j;
                let d = f.lambda[i] - f.lambda[j];
                let w = d.scale(-2.0 * a);
                w_kernels += if arg[e].abs() <= 1.0 { series_work } else { Work(KERNEL_RECURSION) };
                let ik: [C64; 3] = if w.re <= 0.0 {
                    one[e]
                } else {
                    turned += 1;
                    let ex = w.exp();
                    [ex * one[e][0], ex * one[e][1], ex * one[e][2]]
                };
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
        *work += w_kernels
            + Work((ELEMENTARY + 8.0 * COMPLEX + 7.0 * MOVED) * (k * k) as f64 + (ELEMENTARY + 3.0 * COMPLEX) * turned as f64);
        let norm = (0..k).map(|i| (0..k).map(|j| om[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
        *work += Work((DIVISION + MOVED) * (k * k) as f64);
        (om, norm)
    }

    /// The sub-step [s0, s0 + h′]'s Ω̃ in the node-frozen form (made once a sub-step, kept in the cell):
    /// Ω̃_ij = ∫_{−a}^{a} V_ij(c + τ)·e^{−(λ_i − λ_j)τ} dτ, V(δ) = δR̃₁ + ½δ²R̃₂, c the sub-step's middle, a = h′/2, over
    /// its ⌈‖Ω̃‖₁⌉ Taylor segments. None where Ω̃ is not finite or a segment's first product on k columns is past
    /// `budget` (the same verdict for a map and for one state, so every variant of a stretch takes one form). Work:
    /// the k² kernels and moments as performed, counted where made.
    fn omega(&self, f: &Frozen, s0: f64, hp: f64, budget: f64, work: &mut Work) -> Arc<Option<Omega>> {
        let key = (s0.to_bits(), hp.to_bits());
        if let Some((_, o)) = self.omegas.lock().expect("the cell's sub-steps").iter().find(|(k, _)| *k == key) {
            return o.clone();
        }
        let _kt = motion_core::kt::enter(motion_core::kt::ADV_OMEGA);
        let (k, a) = (f.lambda.len(), 0.5 * hp);
        let (om, norm) = Cell::omega_of(f, s0, hp, work);
        let segments_f = norm.ceil().max(1.0);
        let made = if !norm.is_finite() || segments_f * COMPLEX * (k * k * k) as f64 > budget {
            None
        } else {
            let segments = segments_f as usize;
            let scaled = Mat { rows: k, cols: k, data: om.data.iter().map(|z| z.scale(1.0 / segments as f64)).collect() };
            let half: Vec<C64> = f.lambda.iter().map(|l| (l.scale(a)).exp()).collect();
            *work += Work(0.5 * COMPLEX * (k * k) as f64 + ELEMENTARY * k as f64);
            Some(Omega { scaled, segments, half })
        };
        let made = Arc::new(made);
        self.omegas.lock().expect("the cell's sub-steps").push((key, made.clone()));
        made
    }

    /// One node-frozen sub-step on columns x̂ (eigenbasis): e^{Λh′/2}·e^{Ω̃}·e^{Λh′/2}, e^{Ω̃} by Taylor in its
    /// segments. Work: the halves' and the Taylor's products, counted.
    fn frozen_step(o: &Omega, x: &Mat, work: &mut Work) -> Mat {
        let _kt = motion_core::kt::enter(motion_core::kt::ADV_TAYLOR);
        let k = o.half.len();
        let half = |m: &Mat, work: &mut Work| -> Mat {
            let mut out = m.clone();
            for i in 0..k {
                for jc in 0..m.cols {
                    out[(i, jc)] = out[(i, jc)] * o.half[i];
                }
            }
            *work += Work(COMPLEX * (k * m.cols) as f64);
            out
        };
        let y = half(x, work);
        // LIMIT-M6 (research, ZLC_M6EXPM): on many columns (a stretch's map) e^{Ω̃} made once as a matrix -- one
        // segment's Taylor on the identity, then raised to the segments' power by products -- and applied, instead of
        // every segment's Taylor on all the columns (the same series to round-off; segments·terms·k³ → (terms +
        // segments)·k³).
        let y = if x.cols > 1 && o.segments > 1 && m6expm() {
            let one = Omega { scaled: o.scaled.clone(), segments: 1, half: Vec::new() };
            let e1 = taylor(&one, &Mat::identity(k), work);
            let mut e = e1.clone();
            for _ in 1..o.segments {
                let (p, w) = Mat::mul(&e1, &e);
                *work += w;
                e = p;
            }
            let (p, w) = Mat::mul(&e, &y);
            *work += w;
            p
        } else {
            taylor(o, &y, work)
        };
        half(&y, work)
    }

    /// The node-frozen form where it stands (spec 16 §9.5, the coordinator's ruling of 2026-11-25; the prototype's cell):
    /// none where it fails, Ω̃ or its result is not finite, or its Taylor's counted work is more than the per-sub-step
    /// form's (a decomposition and four products a sub-step) -- the stiff block's way, by cost, no number set.
    fn frozen_or_not(&self, x: &Mat, a: f64, b: f64, substeps: usize) -> Option<(Mat, f64, Work)> {
        let (m, r, w) = self.frozen_map(x, a, b, substeps).ok()?;
        if !m.data.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            return None;
        }
        Some((m, r, w))
    }

    /// The node-frozen form of `map`/`advance` on columns x (k × m). Work: counted.
    fn frozen_map(&self, x: &Mat, a: f64, b: f64, substeps: usize) -> Result<(Mat, f64, Work), String> {
        let mut work = Work::default();
        let f = self.frozen(&mut work)?;
        let k = self.dim();
        if crate::study::lean() && f.r1.data.iter().chain(&f.r2.data).all(|z| *z == C64::ZERO) {
            // LIMIT-G round 4: a frozen cell with no derivative (no order solved): e^{Λ(b−a)} in its eigenbasis, exact.
            let (mut xh, w) = Mat::mul(&f.w_inv, x);
            work += w;
            let e: Vec<C64> = f.lambda.iter().map(|l| l.scale(b - a).exp()).collect();
            for i in 0..k {
                for j in 0..xh.cols {
                    xh[(i, j)] = xh[(i, j)] * e[i];
                }
            }
            work += Work(COMPLEX * (k * xh.cols) as f64 + ELEMENTARY * k as f64);
            let (out, w) = Mat::mul(&f.w, &xh);
            work += w;
            let re = f.lambda.iter().map(|l| l.re);
            let spread = re.clone().fold(f64::NEG_INFINITY, f64::max) - re.fold(f64::INFINITY, f64::min);
            return Ok((out, f.kappa2 * rounding(k_of(f)) * (1.0 + (b - a).abs() * spread.max(0.0)), work));
        }
        let budget = f.made.0 + 4.0 * COMPLEX * (k * k * k) as f64;
        let (xh, w) = Mat::mul(&f.w_inv, x);
        work += w;
        let n = substeps.max(1);
        let hp = (b - a) / n as f64;
        let mut y = xh;
        for step in 0..n {
            let o = self.omega(f, a + hp * step as f64, hp, budget, &mut work);
            let o = o.as_ref().as_ref().ok_or("the frozen form costs more than the per-sub-step one")?;
            y = Cell::frozen_step(o, &y, &mut work);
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
        if self.direct.is_some() {
            return Err("LIMIT-B: a direct cell has no map".into());
        }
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
        if let Some(dc) = &self.direct {
            let mut work = Work::default();
            let y = dc.advance(x, b - a, substeps, &mut work);
            return Ok((y, 0.0, work));
        }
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

/// LIMIT-M8 (measurement only, ZLC_M8EIGT): the cells' decompositions counted and timed -- [0] a stretch's sub-steps,
/// [1] the node-frozen form's -- (calls, nanoseconds, dimension summed).
pub(crate) static M8EIG: [[std::sync::atomic::AtomicU64; 3]; 2] = [
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)],
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)],
];
pub(crate) fn m8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M8EIGT").is_ok())
}
fn m8_count(i: usize, t: Option<std::time::Instant>) {
    if let Some(t) = t {
        use std::sync::atomic::Ordering::Relaxed;
        M8EIG[i][0].fetch_add(1, Relaxed);
        M8EIG[i][1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}
/// LIMIT-M8 (measurement only, ZLC_M8EIGDUMP=<file>): the first 400 sub-step generators written (n, then re, im of
/// each element as little-endian f64), for the isolated decomposition benchmark.
fn m8_dump(g: &Mat) {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<(std::fs::File, usize)>>> = std::sync::OnceLock::new();
    let f = F.get_or_init(|| std::env::var("ZLC_M8EIGDUMP").ok().and_then(|p| std::fs::File::create(p).ok()).map(|f| std::sync::Mutex::new((f, 0))));
    if let Some(f) = f {
        use std::io::Write;
        let mut f = f.lock().unwrap();
        if f.1 < 400 {
            f.1 += 1;
            let mut b: Vec<u8> = (g.rows as u64).to_le_bytes().to_vec();
            for z in &g.data {
                b.extend_from_slice(&z.re.to_le_bytes());
                b.extend_from_slice(&z.im.to_le_bytes());
            }
            let _ = f.0.write_all(&b);
        }
    }
}

/// LIMIT-M8 (item 2, research): `subs` takes a sub-step of the same middle and length from the cell's other stretches.
fn m8subreuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M8SUBREUSE").is_ok())
}
