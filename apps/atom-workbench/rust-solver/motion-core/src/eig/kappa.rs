//! κ₂ = ‖V‖₂‖V⁻¹‖₂ as a strict upper bound (spec `10_core.md` §3.3a, "κ₂'s bound"; 【判定 第十四轮】 scheme A).
//!
//! κ₂ is made by `eig` and `kappa2_up` (in the 8-state path: motion-model's `Spectrum::of`, for the fold's plan and
//! the tweezer reference, and the tables' fit); no code of the solve reads the value now (its readers were the fold's
//! plan and reference and the removed selection's cells). It is made as a bound, so a reader may use it as one:
//! every rounding of the computation is counted and the result rounded up by the count.
//!
//! 1. **‖M‖₂ for M = V and M = Ŵ** (`norm2_up`): ‖M‖₂² = λ_max(G), G = M†M Hermitian positive semi-definite.
//!    - Ĝ = fl(M†M) (`Mat::adjoint_mul`, each element's r terms summed in order): |G − Ĝ| ≤ γ_{r+1}·CᵀC elementwise,
//!      C_ij = |Re M_ij| + |Im M_ij| (Higham §3.5–§3.6: a complex product's parts each within γ₂ of the sum of their
//!      two products' moduli, the r-term sums within γ_{r−1}; §3.4 Lemma 3.3), plus 4rθ for underflow (θ = 2^-1074).
//!    - λ_max(G) = ρ(G) ≤ ρ(|G|) (Wielandt: |G| dominates G) ≤ ρ(B), B = |Ĝ| + γ_{r+1}·ttᵀ + 4rθ·J ≥ |G|, t_i =
//!      ‖C e_i‖₂ (CᵀC ≤ ttᵀ elementwise by Cauchy–Schwarz; Perron–Frobenius: ρ grows with a non-negative matrix's
//!      elements) ≤ max_i (Bx)_i / x_i for any x > 0 (Collatz–Wielandt). Bx = |Ĝ|x + γ_{r+1}·t(tᵀx) + 4rθ·Σx:
//!      2n² + O(n) a step, B never formed.
//!    - x from the ones by the power iteration on N = B − sI, s = max(0, min_i |Ĝ_ii| − max_i Σ_{j≠i} |Ĝ_ij|) (B is
//!      symmetric, its eigenvalues ≥ s by Weyl and Gershgorin, so N ≥ 0 has them in [0, ρ(B) − s]):
//!      x ← Nx / max (an element below u lifted to u, so x > 0). The quotient max_i (Bx)_i/x_i = s +
//!      max_i (Nx)_i/x_i does not increase along it (exactly: Nx ≤ q·x ⇒ N(Nx) ≤ q·Nx for N ≥ 0); the shift takes
//!      B's diagonal, near 1 for every column of V, out of the convergence ratio, and leaves no negative eigenvalue to
//!      alternate the quotient. It stops where the quotient no
//!      longer decreases, or decreases by no more than its own rounding; the least quotient met is the bound. Its
//!      steps are no fixed number; any x > 0 gives a bound, the iteration only tightens it.
//! 2. **W = V⁻¹ computed by LU** (Ŵ): E = ŴV − I, ‖E‖₂ ≤ √(‖E‖₁‖E‖∞) with |E| ≤ |fl(ŴV) − I| + γ_{n+1}·C_Ŵ·C_V + 4nθ,
//!    ‖C_Ŵ C_V‖ ≤ ‖C_Ŵ‖‖C_V‖ in the 1- and ∞-norms. Where ‖E‖₂ < 1, I + E is invertible and V⁻¹ = (I + E)⁻¹Ŵ, so
//!    ‖V⁻¹‖₂ ≤ ‖Ŵ‖₂ / (1 − ‖E‖₂) (the Neumann series); otherwise κ₂ = ∞. The bound covers ‖V‖₂‖Ŵ‖₂ as well.
//! 3. **Rounding upward**: every quantity here is non-negative and carries its count k of roundings, the true value at
//!    most the computed one times (1 − u)^-k (`Up`; Higham §3.1, Lemma 3.1: (1 − u)^-k ≤ 1 + γ_k). A product adds θ
//!    before its rounding (a product loses at most θ/2 to underflow, Higham §2.1); a root halves the count. The result
//!    is rounded up once at the end by the factor 1 + 2(k + 1)u ≥ (1 − u)^-(k+1), exactly representable.
//!
//! Work: the three n³ products (Ĝ of V, of Ŵ, and ŴV) and the power iterations' O(n²) steps.

use crate::larger;
use crate::complex::C64;
use crate::dense::Mat;
use crate::units::UNIT_ROUNDOFF;
use crate::work::{Work, DIVISION};

const U: f64 = UNIT_ROUNDOFF;
/// The smallest subnormal, 2^-1074: a product of non-negative numbers loses at most θ/2 to underflow.
const THETA: f64 = f64::MIN_POSITIVE * f64::EPSILON;

/// A non-negative computed value `v` and its count `k` of roundings: the true value ≤ v·(1 − u)^-k.
#[derive(Clone, Copy, Debug)]
pub(super) struct Up {
    pub v: f64,
    pub k: u32,
}

impl Up {
    /// A value computed exactly (or an upper bound already).
    fn exact(v: f64) -> Up {
        Up { v, k: 0 }
    }
    /// The sum: one rounding past the larger count.
    fn add(self, o: Up) -> Up {
        Up { v: self.v + o.v, k: self.k.max(o.k) + 1 }
    }
    /// The product: θ added to cover underflow, two roundings past the counts' sum (ab ≤ (fl(ab) + θ/2)/(1 − u) ≤
    /// fl(fl(ab) + θ)/(1 − u)²).
    fn mul(self, o: Up) -> Up {
        Up { v: self.v * o.v + THETA, k: self.k + o.k + 2 }
    }
    /// The root: √((1 − u)^-k) ≤ (1 − u)^-⌈k/2⌉, and the root's own rounding.
    fn sqrt(self) -> Up {
        Up { v: self.v.sqrt(), k: self.k.div_ceil(2) + 1 }
    }
    /// A float at least the true value: v·(1 + 2(k + 1)u), the factor exact (a multiple of 2^-52 above 1) and at least
    /// (1 − u)^-(k+1) while (k + 1)u ≤ 1/2 (1 + γ_m ≤ 1 + 2mu there), so its rounded product is ≥ v·(1 − u)^-k. NaN
    /// (an input not finite) gives ∞.
    pub fn upper(self) -> f64 {
        let m = self.k as f64 + 1.0;
        assert!(m * U <= 0.5, "a rounding count {} past 1/(2u)", self.k);
        let up = self.v * (1.0 + 2.0 * m * U);
        if up >= 0.0 {
            up
        } else {
            f64::INFINITY
        }
    }
}

/// γ_m = mu/(1 − mu) as computed: mu and 1 − mu exact (multiples of 2^-53 in [1/2, 1]), the quotient one rounding.
fn gamma(m: usize) -> Up {
    let mu = m as f64 * U;
    Up { v: mu / (1.0 - mu), k: 1 }
}

/// |z| from above: √(a² + b²) where its parts lose nothing to overflow or underflow (2^-511 ≤ max(a, b) ≤ 2^511: a² at
/// least 2^-1022, so b²'s underflow, ≤ θ/2, is within u·a²; 2a² below 2^1023) -- |z| ≤ m̂·(1 − u)^-3 -- else |a| + |b|
/// ≥ |z|, |z| ≤ m̂·(1 − u)^-1. Count 3 for both (`norm2_up`'s counts).
fn modulus_up(z: C64, low: f64, high: f64) -> f64 {
    let (a, b) = (z.re.abs(), z.im.abs());
    let m = a.max(b);
    if m >= low && m <= high {
        (a * a + b * b).sqrt()
    } else {
        a + b
    }
}

/// An upper bound of ‖M‖₂ (M r × n) and the power iteration's steps (spec §3.3a, item 1). Work: Ĝ's r·n² `COMPLEX`,
/// the moduli, and per step 2n² + 10n.
pub(super) fn norm2_up(m: &Mat) -> (Up, Work, usize) {
    let (r, n) = (m.rows, m.cols);
    if n == 0 || r == 0 {
        return (Up::exact(0.0), Work(0.0), 0);
    }
    let (g, mut work) = Mat::adjoint_mul(m, m);
    let (low, high) = (2f64.powi(-511), 2f64.powi(511));
    let a: Vec<f64> = g.data.iter().map(|&z| modulus_up(z, low, high)).collect();
    // t_i = ‖C e_i‖₂ from above, C_ki = |Re M_ki| + |Im M_ki|: (CᵀC)_ij ≤ t_i t_j (Cauchy–Schwarz), so the rounding
    // term γ_{r+1}CᵀC is bounded by the rank one γ_{r+1}ttᵀ, O(n) a step. Counts: C 1, its square 3, the r − 1 sums
    // r + 2, the squares' underflow (≤ θ/2 each, ≤ rθ after the sums) added r + 3, the root ⌈(r + 3)/2⌉ + 1.
    let mut t = vec![0.0; n];
    for row in m.data.chunks_exact(n) {
        for (ti, z) in t.iter_mut().zip(row) {
            let c = z.re.abs() + z.im.abs();
            *ti += c * c;
        }
    }
    let under = r as f64 * THETA;
    for ti in t.iter_mut() {
        *ti = (*ti + under).sqrt();
    }
    let kt = (r as u32 + 3).div_ceil(2) + 1;
    let tmax = t.iter().fold(0.0, |s: f64, &x| larger(s, x));
    let gm = gamma(r + 1);
    // The underflow allowance per element of Bx, an upper bound of: Ĝ's 4rθ times Σx ≤ n; |Ĝ|x's n products, ≤ nθ
    // after their sums; tᵀx's nθ times t_i, and the product's own θ/2, both doubled by the roundings and times γ;
    // the last product's θ/2. All doubled for the rounding of this sum (a few u) and of its product by θ (θ/2 at
    // most, the allowance ≥ θ).
    let allowance = THETA * (4.0 * (4.0 * (r * n) as f64 + n as f64 + 2.0 * gm.v * (2.0 * tmax * n as f64 + 1.0) + 1.0));
    // Counts (spec §3.3a): |Ĝ|x: modulus 3, product 1, the n − 1 sums (the first sum onto 0 exact) → n + 3; tᵀx:
    // kt + 1 + (n − 1) = kt + n; t_i·tᵀx: 2kt + n + 1; times γ (count 1): 2kt + n + 3; the sum of the two
    // 2kt + n + 4, the allowance's sum 2kt + n + 5, the quotient by x 2kt + n + 6.
    let count = 2 * kt + n as u32 + 6;
    // The iteration's shift s = max(0, min_i |Ĝ_ii| − max_i Σ_{j≠i} |Ĝ_ij|): B is symmetric (Ĝ is Hermitian bit for
    // bit) and B = D + O, so by Weyl its eigenvalues are ≥ min D − ρ(O) ≥ s (Gershgorin's row sums bound ρ(O)), and
    // N = B − sI ≥ 0 has its eigenvalues in [0, ρ(B) − s]: no sign-alternating part to stall the quotient, the
    // convergence ratio (λ₂(B) − s)/(ρ(B) − s) -- for a V near unitary (|Ĝ| near I) far below B's own, near 1. The
    // quotient is still max_i (Bx)_i/x_i: any x > 0 gives a bound, the shift only chooses the x.
    let shift = (0..n)
        .map(|i| {
            let row = &a[i * n..(i + 1) * n];
            (row[i], row.iter().sum::<f64>() - row[i])
        })
        .fold((f64::INFINITY, 0.0f64), |(d, o), (di, oi)| (d.min(di), o.max(oi)));
    let shift = (shift.0 - shift.1).max(0.0);
    let mut x = vec![1.0; n];
    let mut y = vec![0.0; n];
    let mut best = f64::INFINITY;
    let mut steps = 0;
    loop {
        let tx = t.iter().zip(&x).fold(0.0, |s, (ti, xj)| s + ti * xj);
        for ((yi, row), ti) in y.iter_mut().zip(a.chunks_exact(n)).zip(&t) {
            let first = row.iter().zip(&x).fold(0.0, |s, (aij, xj)| s + aij * xj);
            *yi = (first + gm.v * (ti * tx)) + allowance;
        }
        steps += 1;
        let q = y.iter().zip(&x).fold(0.0, |s: f64, (yi, xi)| s.max(yi / xi));
        // NaN (not finite input): no bound below ∞.
        if !(q >= 0.0) {
            best = f64::INFINITY;
            break;
        }
        let drop = best - q;
        if !(drop > 0.0) {
            break;
        }
        best = q;
        // The decrease within the quotient's own rounding, q·((1 − u)^-count − 1) ≤ 2·count·u·q: no further step pays.
        if drop <= 2.0 * count as f64 * U * q {
            break;
        }
        // The next x: (B − sI)x, normalized, an element below u lifted to u.
        for (xi, yi) in x.iter_mut().zip(&y) {
            *xi = yi - shift * *xi;
        }
        let top = x.iter().fold(0.0, |s: f64, &v| larger(s, v));
        for xi in x.iter_mut() {
            *xi = (*xi / top).max(U);
        }
    }
    work.0 += (n * n) as f64 * (DIVISION + 4.0) + (r * n) as f64 * 5.0 + n as f64 * DIVISION + steps as f64 * (2.0 * (n * n) as f64 + 10.0 * n as f64);
    (Up { v: best, k: count }.sqrt(), work, steps)
}

/// The strict upper bound of κ₂(V) = ‖V‖₂‖V⁻¹‖₂ from V and its LU inverse Ŵ (both n × n), and the two power
/// iterations' steps (spec §3.3a). ∞ where ‖ŴV − I‖₂'s bound reaches 1. Work: three n³ `COMPLEX` products, the moduli
/// and the steps.
pub(super) fn kappa2_steps(v: &Mat, w: &Mat) -> (f64, Work, [usize; 2]) {
    let n = v.rows;
    let (vn, mut work, sv) = norm2_up(v);
    let (wn, wk, sw) = norm2_up(w);
    work += wk;
    // E = ŴV − I: |E_ij| ≤ |Ê_ij|·(1 − u)^-2 (|re| + |im| one rounding; the diagonal's subtraction one more; off it the
    // count is 1, taken as 2) + γ_{n+1}(C_Ŵ C_V)_ij + 4nθ.
    let (p, pw) = Mat::mul(w, v);
    work += pw;
    let mut col = vec![0.0; n];
    let mut row_max: f64 = 0.0;
    for i in 0..n {
        let mut row = 0.0;
        for j in 0..n {
            let e = p.data[i * n + j] - if i == j { C64::ONE } else { C64::ZERO };
            let size = e.re.abs() + e.im.abs();
            row += size;
            col[j] += size;
        }
        row_max = row_max.max(row);
    }
    let col_max = col.iter().fold(0.0, |s: f64, &x| larger(s, x));
    // Column and row sums of n entries: count 2 + (n − 1).
    let sums = n as u32 + 1;
    let norms = |m: &Mat| {
        let mut col = vec![0.0; n];
        let mut row_max: f64 = 0.0;
        for i in 0..n {
            let mut row = 0.0;
            for j in 0..n {
                let z = m.data[i * n + j];
                let size = z.re.abs() + z.im.abs();
                row += size;
                col[j] += size;
            }
            row_max = row_max.max(row);
        }
        // |re| + |im| one rounding, n − 1 sums.
        (Up { v: col.iter().fold(0.0, |s: f64, &x| larger(s, x)), k: n as u32 }, Up { v: row_max, k: n as u32 })
    };
    let ((v1, vinf), (w1, winf)) = (norms(v), norms(w));
    let gm = gamma(n + 1);
    // The underflow's 4nθ per element, summed over n: 4n²θ exactly (an integer times θ below 2^53θ).
    let under = Up::exact(THETA * (4 * n * n) as f64);
    let e1 = Up { v: col_max, k: sums }.add(gm.mul(w1.mul(v1))).add(under);
    let einf = Up { v: row_max, k: sums }.add(gm.mul(winf.mul(vinf))).add(under);
    let e = e1.mul(einf).sqrt().upper();
    work.0 += (n * n) as f64 * 3.0 * 4.0 + 40.0;
    if !(e < 1.0) {
        return (f64::INFINITY, work, [sv, sw]);
    }
    // 1/(1 − ‖E‖₂) ≤ 1/(1 − e) = (1 + δ)/fl(1 − e) ≤ (1 − u)^-1/fl(1 − e); the quotient one more rounding.
    let num = vn.mul(wn);
    let kappa = Up { v: num.v / (1.0 - e), k: num.k + 2 };
    (kappa.upper(), work, [sv, sw])
}
