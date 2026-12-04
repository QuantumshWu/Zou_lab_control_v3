//! Quadrature rules and special functions (spec `10_core.md` §4; owner of "Gauss–Legendre 规则",
//! `20_ownership.md` §1).
//!
//! - Gauss–Legendre on [−1, 1]: n ≤ 100 by Newton's method on the three-term recurrence's P_n from Tricomi's initial
//!   values, to round-off; n > 100 by Bogaert's FastGL asymptotics (`fastgl.rs`), O(1) per node. The Newton rules
//!   are cached per n in a process-wide table, bounded by the orders (at most 100 rules, 5050 nodes); the FastGL rules
//!   are made at each call and not kept (they iterate nothing, and a cache of them grows with every order asked: 3.6 GB
//!   on R5_PUMP's old runs).
//! - The regularized incomplete Γ: the lower series (A&S 6.5.29) and the upper continued fraction (A&S 6.5.31), as
//!   Numerical Recipes §6.2's gser and gcf, each summed to round-off. Used for the normal's tails, the χ² quantiles
//!   (`15_stats.md`) and the lowered isothermal distribution's moments (`15_stats.md` §1).
//! - Chebyshev interpolation on [a, b] at the Chebyshev points of the second kind, with the coefficients' transform
//!   and Bernstein's ellipse bound 4Mρ⁻ⁿ/(ρ − 1). Used by the node tables (`13_node.md`).
//!
//! # Newton's method for n ≤ 100
//! Node k = 1 … ⌈n/2⌉ (from x = 1 inwards; the others by x → −x, exactly) is sought at x = cos θ, θ = θ⁰ + δ,
//! θ⁰ = π(k − ¼)/(n + ½), from Tricomi's δ⁰ = (1 − 1/n)/(8n²)·cot θ⁰; each step δ ← δ − P_n/(dP_n/dθ), P_n and its
//! derivative by the three-term recurrence carried in the differences D_k = P_k − P_{k−1} (Reinsch's form, no
//! cancellation near x = 1). Newton's step s = f/f′ of f(θ) = P_n(cos θ) leaves the node's error f″s²/(2f′), and
//! Legendre's equation f″ = −cot θ f′ − N f (N = n(n + 1)) makes it (|cot θ| + N|s|)s²/2: the evaluation is the last
//! where N s² is within half the round-off (or where a step no longer shrinks, the round-off's floor). Its weight
//! 2/f′(θ)² is carried to the root by f′(θ − s)/f′(θ) = 1 + s cot θ + s²(N + csc²θ + cot²θ)/2 + O(s³), squared. The
//! node is written x = sin(π(n + 1 − 2k)/(2n + 1) − δ), which keeps x's relative digits near the middle; the middle
//! node of an odd rule is 0.

use crate::units::UNIT_ROUNDOFF;
use crate::work::{Work, DIVISION, ELEMENTARY};
use std::borrow::Cow;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Mutex, OnceLock};

/// A quadrature rule on [−1, 1]: Σ_i w_i f(x_i).
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// The nodes x_i, ascending.
    pub nodes: Vec<f64>,
    /// The weights w_i, Σ w_i = 2.
    pub weights: Vec<f64>,
}

/// A Chebyshev interpolant on [a, b]: f(x) ≈ Σ_k c_k T_k((2x − a − b)/(b − a)).
#[derive(Clone, Debug, PartialEq)]
pub struct Chebyshev {
    pub a: f64,
    pub b: f64,
    /// The coefficients c_0..c_{n−1}.
    pub coefficients: Vec<f64>,
}

/// The largest n made by Newton's method; FastGL's expansion beyond (it reaches the round-off from 101 nodes on). The
/// bound of the cached orders (`gauss_legendre`), and of any table of the iterated rules a caller keeps.
pub const GAUSS_LEGENDRE_NEWTON: usize = 100;
const NEWTON: usize = GAUSS_LEGENDRE_NEWTON;

/// The Newton rules made so far, by n ≤ `NEWTON`, each kept for the process.
static CACHE: OnceLock<Mutex<HashMap<usize, &'static Rule>>> = OnceLock::new();

/// The n-point Gauss–Legendre rule on [−1, 1] (spec §4). Owner: "Gauss–Legendre 规则". Precondition: n ≥ 1.
/// Guarantee: nodes and weights to round-off; exact for polynomials of degree ≤ 2n − 1 to round-off; the same rule
/// (bit for bit) for every call with n. For n ≤ `GAUSS_LEGENDRE_NEWTON` it is borrowed from the process-wide cache
/// (at most that many rules); beyond, it is made anew and owned by the caller, nothing kept. Work: n ≤ 100 the first
/// call per n O(n²), later calls none; beyond O(n) each call.
pub fn gauss_legendre(n: usize) -> Cow<'static, Rule> {
    assert!(n >= 1, "a Gauss–Legendre rule of {n} nodes");
    if n > NEWTON {
        return Cow::Owned(make(n));
    }
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(rule) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&n) {
        return Cow::Borrowed(rule);
    }
    // Made outside the lock: two threads making the same n make the same rule, and the first one kept is returned.
    let rule = make(n);
    let mut table = cache.lock().unwrap_or_else(|e| e.into_inner());
    Cow::Borrowed(table.entry(n).or_insert_with(|| Box::leak(Box::new(rule))))
}

/// The rule of n nodes, ascending: node i is node k = n − i from the largest.
fn make(n: usize) -> Rule {
    let (mut nodes, mut weights) = (vec![0.0; n], vec![0.0; n]);
    for k in 1..=n.div_ceil(2) {
        let (x, w) = if n <= NEWTON { newton(n, k) } else { crate::fastgl::node(n, k) };
        (nodes[k - 1], weights[k - 1]) = (-x, w);
        (nodes[n - k], weights[n - k]) = (x, w);
    }
    Rule { nodes, weights }
}

/// Node k (1 … ⌈n/2⌉, from x = 1 inwards) of the n-point rule by Newton's method (module documentation): (x, w).
fn newton(n: usize, k: usize) -> (f64, f64) {
    let nf = n as f64;
    let start = PI * (4 * k - 1) as f64 / (4 * n + 2) as f64;
    if 2 * k - 1 == n {
        return (0.0, recurrence(n, start).1);
    }
    let mut delta = (1.0 - 1.0 / nf) / (8.0 * nf * nf) / start.tan();
    let (big, mut last) = (nf * (nf + 1.0), f64::INFINITY);
    let weight = loop {
        let theta = start + delta;
        let (step, weight) = recurrence(n, theta);
        delta -= step;
        if big * step * step <= 0.5 * UNIT_ROUNDOFF || !(step.abs() < last) {
            // The weight carried from θ to θ − s by f′(θ − s)/f′(θ) (module documentation).
            let (sin, cos) = theta.sin_cos();
            let cot = cos / sin;
            let carried = 1.0 + step * cot + 0.5 * step * step * (big + 1.0 / (sin * sin) + cot * cot);
            break weight / (carried * carried);
        }
        last = step.abs();
    };
    ((PI * (n + 1 - 2 * k) as f64 / (2 * n + 1) as f64 - delta).sin(), weight)
}

/// Newton's step P_n/(dP_n/dθ) and the weight 2/(dP_n/dθ)² at θ, by the recurrence in the differences D_k and
/// y = 1 − cos θ = 2 sin²(θ/2): D_{k+1} = (k D_k − (2k + 1) y P_k)/(k + 1), P_{k+1} = P_k + D_{k+1} from P_0 = 1;
/// dP_n/dθ = n(D_n − y P_n)/sin θ.
fn recurrence(n: usize, theta: f64) -> (f64, f64) {
    let (sin, half) = (theta.sin(), (0.5 * theta).sin());
    let y = 2.0 * half * half;
    let (mut p, mut d) = (1.0_f64, 0.0_f64);
    for k in 0..n {
        d = (k as f64 * d - (2 * k + 1) as f64 * y * p) / (k + 1) as f64;
        p += d;
    }
    let slope = n as f64 * (d - y * p) / sin;
    (p / slope, 2.0 / (slope * slope))
}

/// Lanczos' coefficients for g = 7, nine terms (the standard set, relative error of Γ about 10⁻¹⁵).
const LANCZOS: [f64; 9] = [
    0.999_999_999_999_809_93,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_13,
    -176.615_029_162_140_59,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_571_6e-6,
    1.505_632_735_149_311_6e-7,
];

/// ln Γ(a), a > 0 (Lanczos, g = 7), to a few u relative (absolute where ln Γ is near zero); below a = ½ by
/// ln Γ(a) = ln Γ(a + 1) − ln a. Work: a few `ELEMENTARY`.
pub fn ln_gamma(a: f64) -> f64 {
    assert!(a > 0.0, "ln Γ({a})");
    if a < 0.5 {
        return ln_gamma(a + 1.0) - a.ln();
    }
    let x = a - 1.0;
    let s = LANCZOS[1..].iter().enumerate().fold(LANCZOS[0], |s, (i, c)| s + c / (x + (i + 1) as f64));
    let t = x + 7.5;
    0.5 * (2.0 * PI).ln() + (x + 0.5) * t.ln() - t + s.ln()
}

/// The prefactor e^{−x}x^a/Γ(a) of both incomplete gammas.
fn prefactor(a: f64, x: f64) -> f64 {
    (-x + a * x.ln() - ln_gamma(a)).exp()
}

/// The lower series P(a, x) = e^{−x}x^a/Γ(a)·Σ_n x^n/(a(a + 1)…(a + n)) (gser), summed until a term is below u of the
/// sum.
fn series(a: f64, x: f64) -> (f64, Work) {
    let (mut ap, mut del) = (a, 1.0 / a);
    let mut sum = del;
    let mut terms = 0.0;
    loop {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        terms += 1.0;
        if del.abs() <= sum.abs() * UNIT_ROUNDOFF {
            break;
        }
    }
    (sum * prefactor(a, x), Work(terms * (3.0 + DIVISION) + 3.0 * ELEMENTARY + 2.0 * DIVISION))
}

/// The upper continued fraction Q(a, x) by the modified Lentz method (gcf), until a factor is within u of one.
fn fraction(a: f64, x: f64) -> (f64, Work) {
    let tiny = f64::MIN_POSITIVE / UNIT_ROUNDOFF;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut terms = 0.0;
    for i in 1.. {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        terms += 1.0;
        if (del - 1.0).abs() <= UNIT_ROUNDOFF {
            break;
        }
    }
    (h * prefactor(a, x), Work(terms * (10.0 + 2.0 * DIVISION) + 3.0 * ELEMENTARY + DIVISION))
}

/// The regularized lower incomplete gamma P(a, x), a > 0, x ≥ 0: the series below x < a + 1, else 1 − Q (spec §4).
/// Guarantee: summed to round-off. Work: per term 1 multiply-add + `DIVISION`, plus `ln_gamma` and one `ELEMENTARY`.
pub fn gamma_lower(a: f64, x: f64) -> (f64, Work) {
    assert!(a > 0.0 && x >= 0.0, "P({a}, {x})");
    if x == 0.0 {
        return (0.0, Work(1.0));
    }
    if x < a + 1.0 {
        series(a, x)
    } else {
        let (q, w) = fraction(a, x);
        (1.0 - q, w + Work(1.0))
    }
}

/// The regularized upper incomplete gamma Q(a, x) = 1 − P(a, x): the continued fraction (modified Lentz) at
/// x ≥ a + 1, else 1 − P (spec §4). Guarantee: to round-off of Q itself where Q is small. Work: per term a few real
/// operations and a `DIVISION`.
pub fn gamma_upper(a: f64, x: f64) -> (f64, Work) {
    assert!(a > 0.0 && x >= 0.0, "Q({a}, {x})");
    if x == 0.0 {
        return (1.0, Work(1.0));
    }
    if x < a + 1.0 {
        let (p, w) = series(a, x);
        (1.0 - p, w + Work(1.0))
    } else {
        fraction(a, x)
    }
}

impl Chebyshev {
    /// The n Chebyshev points of the second kind on [a, b], x_j = (a + b)/2 + (b − a)/2·cos(jπ/(n − 1)).
    /// Precondition: n ≥ 2. Work: n `ELEMENTARY`.
    pub fn points(a: f64, b: f64, n: usize) -> (Vec<f64>, Work) {
        assert!(n >= 2, "{n} Chebyshev points");
        let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
        let last = (n - 1) as f64;
        let points = (0..n).map(|j| mid + half * (j as f64 * PI / last).cos()).collect();
        (points, Work(n as f64 * (ELEMENTARY + 2.0 + DIVISION)))
    }
    /// The interpolant through `values` at `points(a, b, values.len())`, by the DCT-I coefficient transform
    /// c_k = (2/N)Σ''_j f_j cos(jkπ/N), N = n − 1, the first and last halved (Σ'' halves the end terms). One value is
    /// the constant. Guarantee: interpolates to round-off. Work: n² multiply-adds + 2N `ELEMENTARY` of the cosines.
    pub fn fit(a: f64, b: f64, values: &[f64]) -> (Chebyshev, Work) {
        let n = values.len();
        assert!(n >= 1, "an interpolant through no value");
        if n == 1 {
            return (Chebyshev { a, b, coefficients: values.to_vec() }, Work(1.0));
        }
        let big = n - 1;
        let cosines: Vec<f64> = (0..2 * big).map(|m| (m as f64 * PI / big as f64).cos()).collect();
        let coefficients = (0..n)
            .map(|k| {
                let sum = (0..n).fold(0.0, |s, j| {
                    let end = if j == 0 || j == big { 0.5 } else { 1.0 };
                    s + end * values[j] * cosines[(j * k) % (2 * big)]
                });
                let end = if k == 0 || k == big { 0.5 } else { 1.0 };
                end * 2.0 / big as f64 * sum
            })
            .collect();
        (Chebyshev { a, b, coefficients }, Work((n * n) as f64 * 2.0 + (2 * big) as f64 * ELEMENTARY))
    }
    /// The interpolant's value at x ∈ [a, b] by Clenshaw. Work: 2n multiply-adds.
    #[inline]
    pub fn eval(&self, x: f64) -> (f64, Work) {
        let c = &self.coefficients;
        let u = (2.0 * x - self.a - self.b) / (self.b - self.a);
        let (mut b1, mut b2) = (0.0_f64, 0.0_f64);
        for &ck in c.iter().skip(1).rev() {
            (b1, b2) = (ck + 2.0 * u * b1 - b2, b1);
        }
        let value = c.first().copied().unwrap_or(0.0) + u * b1 - b2;
        (value, Work(2.0 * c.len() as f64 + 3.0 + DIVISION))
    }
    /// Bernstein's bound 4Mρ⁻ⁿ/(ρ − 1) of the error of the n-term interpolant of a function analytic and bounded by M
    /// in the ellipse of parameter ρ > 1. Work: one `ELEMENTARY`.
    pub fn bernstein_bound(m: f64, rho: f64, n: usize) -> f64 {
        assert!(rho > 1.0, "Bernstein's ellipse of parameter {rho}");
        4.0 * m * rho.powf(-(n as f64)) / (rho - 1.0)
    }
}

#[cfg(test)]
mod tests;
