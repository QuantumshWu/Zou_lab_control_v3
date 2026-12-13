//! The initial ensemble (spec `15_stats.md` §1; owner of "初态", `20_ownership.md` §1).
//!
//! - Every initial component sits in its own prepared well: the trap light alone, its centre found by
//!   `Scene::trap` (`11_atom_scene.md` §4.3). motion-stats depends on motion-core alone, so the caller hands the
//!   wells in (`Well`).
//! - **The distribution**: the lowered isothermal (King) distribution f(r, κ) ∝ (e^{−E/k_BT} − 1)₊ times each axis's
//!   harmonic Wigner factor; E = (ħ/m)κ²/2 + V(r), V relative to its far value, T the request's temperature.
//! - **The draw**: exact rejection sampling under a proven envelope, the random numbers from the `Initial` stream.
//! - **The groups**: `GROUP` = 8 trajectories a group, a Latin hypercube within the group, the groups independent.
//! - The temperature windows' values are summed by motion-step's window table and read as `AxisWindow`
//!   (`estimate`).
//! - t = 0 shows this ensemble's kinetic temperature (the UI and the documentation each say so in one sentence).

use motion_core::units::{GROUP, KT_PER_UK, UNIT_ROUNDOFF};
use motion_core::{gamma_lower, gamma_upper, ln_gamma, Mat3, Purpose, Stream, Vec3, Work, DIVISION, ELEMENTARY};
use std::f64::consts::TAU;

/// One Gaussian beam of a well's envelope (`Envelope`): its frame and its sizes, in which
/// u(r) = 2(ρ₁² + ρ₂²)/w₀² + ζ²/z_R², (ρ₁, ρ₂, ζ) = frame·(r − focus) the coordinates across it and along it.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvelopeBeam {
    /// The beam's frame, its rows unit vectors: the two axes across it, then its direction (row-major).
    pub frame: Mat3,
    /// Its focus (µm), the origin of its coordinates.
    pub focus: Vec3,
    /// Its waist w₀ (µm, the 1/e² intensity radius), positive.
    pub waist: f64,
    /// Its Rayleigh range z_R (µm), positive.
    pub rayleigh: f64,
}

/// A well's proven envelope (spec §1, "已证的包络"): −V(r) ≤ B·max_l 1/(1 + u_l(r)) everywhere, u_l the beams'
/// coordinates (`EnvelopeBeam`). It holds for the trap light's Gaussian beams because each beam's intensity
/// |a_l|² = e^{−2ρ²/(w₀²(1+s²))}/(1 + s²), s = ζ/z_R, is at most 1/(1 + u_l) (e^{−x} ≤ 1/(1 + x)), and −V is at most B
/// times the largest of them.
#[derive(Clone, Debug, PartialEq)]
pub struct Envelope {
    /// The trap light's Gaussian beams, at least one.
    pub beams: Vec<EnvelopeBeam>,
    /// B (rad/µs), positive for a well that holds an atom.
    pub bound: f64,
}

/// A prepared well as the draw sees it (the wells come from motion-atom, which this crate does not
/// depend on; motion-solve implements it from the trap light's beams and `Scene::trap`).
pub trait Well: Sync {
    /// V(r) relative to its far value (rad/µs), negative inside the well, and its gradient ∇V (rad/µs/µm), at r (µm).
    fn potential(&self, r: &Vec3) -> (f64, Vec3);
    /// The well's bottom c (µm), its principal axes (the Hessian's unit eigenvectors as rows, row-major) and the
    /// frequencies ω_i > 0 (rad/µs) along them, ω_i² = (ħ/m)·λ_i with λ_i the Hessian's eigenvalues: for the Wigner
    /// factors and the envelope's ceiling.
    fn trap(&self) -> (Vec3, Mat3, Vec3);
    /// The proven envelope of −V (`Envelope`).
    fn envelope(&self) -> Envelope;
}

/// One initial component: a ground state with its weight and its prepared well.
pub struct Component<'a> {
    /// The ground state (an index into the model basis, < GROUND).
    pub state: usize,
    /// Its initial population (the request's diagonal), Σ = 1.
    pub weight: f64,
    pub well: &'a dyn Well,
}

/// A trajectory's initial state (the "态类型" motion-step reads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    /// The trajectory's number: group·GROUP + its place in the group.
    pub trajectory: u64,
    /// Its initial ground state.
    pub state: usize,
    /// Position (µm).
    pub r: Vec3,
    /// Wave number κ = p/ħ (1/µm).
    pub kappa: Vec3,
}

/// The uniform deviates a member draws in its group's strata: the component, the proposal's piece, its radial
/// coordinate and its direction's two, the kinetic energy's quantile, the momentum direction's two.
const DEVIATES: usize = 8;

/// Γ(s) from `motion_core::ln_gamma`.
fn gamma(s: f64) -> f64 {
    ln_gamma(s).exp()
}

/// Σ_{n ≥ 1} x^n/((s + 1)…(s + n)) for x ≥ 0: positive terms summed until one no longer changes the sum. The
/// lowered isothermal's own form of P's series (e^x·P(s, x)·Γ(s + 1)/x^s − 1), so that its lowering is subtracted
/// from the first term exactly (`kept`); P itself is `motion_core::gamma_lower`.
fn series(s: f64, x: f64) -> (f64, f64) {
    let (mut term, mut sum, mut a, mut work) = (1.0, 0.0, s, 0.0);
    loop {
        a += 1.0;
        term *= x / a;
        sum += term;
        work += 2.0 + DIVISION;
        if term <= sum * UNIT_ROUNDOFF {
            return (sum, work);
        }
    }
}

/// e^{y−shift}·P(s, k) − e^{−shift}·k^s/Γ(s + 1) = e^{−shift}∫₀^k (e^{y−q} − 1)q^{s−1} dq/Γ(s) for 0 ≤ k ≤ y: the
/// lowered isothermal's momenta below the kinetic energy k at the depth y (both in k_BT; s = 3/2 for their number,
/// 5/2 for their energy). Below k < s + 1 by `series`, the −1 taken against e^{y−k} without cancellation; above by
/// one less Q (`motion_core::gamma_upper`). With its work.
fn kept(s: f64, y: f64, k: f64, shift: f64) -> (f64, f64) {
    if k <= 0.0 {
        return (0.0, 1.0);
    }
    let g = gamma(s + 1.0);
    let base = s * k.ln() - shift;
    if k < s + 1.0 {
        let (rest, work) = series(s, k);
        let (high, low) = ((base + y - k).exp() / g, base.exp() / g);
        let value = high * rest + if y - k < 1.0 { low * (y - k).exp_m1() } else { high - low };
        (value, work + 5.0 * ELEMENTARY + 2.0 * DIVISION + 6.0)
    } else {
        let (q, work) = gamma_upper(s, k);
        ((y - shift).exp() * (1.0 - q) - base.exp() / g, work.0 + 4.0 * ELEMENTARY + DIVISION + 4.0)
    }
}

/// P(s, x), the regularized lower incomplete gamma (`motion_core::gamma_lower`).
fn regularized(s: f64, x: f64) -> f64 {
    gamma_lower(s, x).0
}

/// The root at `target` of an increasing function on [lo, hi] given with its slope: Newton's steps kept within the
/// bracket, bisection where one leaves it, until a step or the bracket is within the round-off. With its evaluations.
fn root(f: impl Fn(f64) -> (f64, f64), target: f64, mut lo: f64, mut hi: f64) -> (f64, usize) {
    let mut v = 0.5 * (lo + hi);
    let mut calls = 0;
    loop {
        let (value, slope) = f(v);
        calls += 1;
        let g = value - target;
        assert!(!g.is_nan(), "the ensemble's inversion meets a value that is not a number at {v}");
        if g == 0.0 {
            return (v, calls);
        }
        if g < 0.0 {
            lo = v;
        } else {
            hi = v;
        }
        let newton = v - g / slope;
        let next = if slope > 0.0 && newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
        if (next - v).abs() <= f64::EPSILON * v.abs() || !(hi - lo > f64::EPSILON * hi.abs()) {
            return (next, calls);
        }
        v = next;
    }
}

/// The kinetic energy (in k_BT) whose distribution at the depth y is u: kept(3/2, y, K)/kept(3/2, y, y) = u, its
/// density ∝ (e^{y−K} − 1)K^{1/2}, solved in v = K^{3/2} (smooth at 0), where d kept/dv = (e^{−K} − e^{−y})/Γ(5/2) at
/// the shift y. With its work.
fn invert(y: f64, u: f64) -> (f64, f64) {
    let s = 1.5;
    let (whole, mut work) = kept(s, y, y, y);
    let target = u * whole;
    let (v, calls) = root(
        |v| {
            let k = v.powf(1.0 / s);
            (kept(s, y, k, y).0, ((-k).exp() - (-y).exp()) / gamma(s + 1.0))
        },
        target,
        0.0,
        y.powf(s),
    );
    work += calls as f64 * (work + 4.0 * ELEMENTARY);
    (v.powf(1.0 / s), work)
}

/// The unit vector of cos θ = μ and azimuth φ.
fn direction(mu: f64, phi: f64) -> Vec3 {
    let (s, (sp, cp)) = ((1.0 - mu * mu).max(0.0).sqrt(), phi.sin_cos());
    [s * cp, s * sp, mu]
}

fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl EnvelopeBeam {
    /// u = 2(ρ₁² + ρ₂²)/w₀² + ζ²/z_R² at r.
    fn coordinate(&self, r: &Vec3) -> f64 {
        let d = [r[0] - self.focus[0], r[1] - self.focus[1], r[2] - self.focus[2]];
        let p = self.frame.map(|e| dot(&e, &d));
        2.0 * (p[0] * p[0] + p[1] * p[1]) / (self.waist * self.waist) + p[2] * p[2] / (self.rayleigh * self.rayleigh)
    }
    /// r at the whitened point ξ, u(r) = |ξ|².
    fn point(&self, xi: Vec3) -> Vec3 {
        let w = self.waist / 2_f64.sqrt();
        std::array::from_fn(|i| self.focus[i] + w * xi[0] * self.frame[0][i] + w * xi[1] * self.frame[1][i] + self.rayleigh * xi[2] * self.frame[2][i])
    }
    /// d³r/d³ξ.
    fn volume(&self) -> f64 {
        0.5 * self.waist * self.waist * self.rayleigh
    }
}

/// One component as the draw holds it: the envelope's top a = B/k_BT, its ceiling c (the bottom's depth in k_BT, at
/// most a), the cumulative masses of its pieces over e^c (per beam the flat ball, the chord's exponential and gamma
/// laws, the tail), the bottom, its axes, curvatures λ_i = ω_i²/(ħ/m) and Wigner scales s_i.
struct Prepared<'a> {
    state: usize,
    weight: f64,
    well: &'a dyn Well,
    beams: Vec<EnvelopeBeam>,
    top: f64,
    ceiling: f64,
    pieces: Vec<f64>,
    axes: Mat3,
    curvatures: Vec3,
    scales: Vec3,
}

impl Prepared<'_> {
    /// u_c, where the beams' bound meets the ceiling: 2(1 − c/a), at most 1.
    fn flat(&self) -> f64 {
        (2.0 * (1.0 - self.ceiling / self.top)).min(1.0)
    }
    /// The masses of a beam's four pieces over e^c per unit of its volume.
    fn masses(&self) -> [f64; 4] {
        let (a, flat) = (self.top, self.flat());
        let span = 0.5 * a * (1.0 - flat);
        [
            2.0 * TAU / 3.0 * flat.powf(1.5),
            TAU * flat.sqrt() * (2.0 / a) * -(-span).exp_m1(),
            TAU * (2.0 / a).powf(1.5) * gamma(1.5) * if span > 0.0 { regularized(1.5, span) } else { 0.0 },
            TAU * ((0.5 * a).min(self.ceiling) - self.ceiling).exp() * a.powf(2.5) / gamma(3.5),
        ]
    }
    /// Σ_l E(u_l(r))·e^{−c}.
    fn envelope(&self, r: &Vec3) -> f64 {
        let (a, flat) = (self.top, self.flat());
        self.beams
            .iter()
            .map(|m| {
                let u = m.coordinate(r);
                if u <= flat {
                    1.0
                } else if u <= 1.0 {
                    (-0.5 * a * (u - flat)).exp() * (flat.sqrt() + (u - flat).sqrt()) / u.sqrt()
                } else {
                    ((0.5 * a).min(self.ceiling) - self.ceiling).exp() * a.powf(2.5) * u.powf(-2.5) / gamma(3.5)
                }
            })
            .sum()
    }
    /// A proposal from the piece of the deviate `piece`, its radial coordinate and direction from the next three.
    fn propose(&self, piece: f64, radial: f64, mu: f64, phi: f64) -> Vec3 {
        let total = self.pieces[self.pieces.len() - 1];
        let j = self.pieces.partition_point(|&c| c <= piece * total).min(self.pieces.len() - 1);
        let (beam, a, flat) = (&self.beams[j / 4], self.top, self.flat());
        let span = 0.5 * a * (1.0 - flat);
        let size = match j % 4 {
            // The flat ball: uniform in |ξ|² ≤ u_c.
            0 => flat.sqrt() * radial.cbrt(),
            // The chord's exponential: x = a(u − u_c)/2 with density ∝ e^{−x} on [0, span].
            1 => (flat - 2.0 / a * (radial * (-span).exp_m1()).ln_1p()).sqrt(),
            // Its gamma law: density ∝ x^{1/2}e^{−x} on [0, span], P(3/2, x) = radial·P(3/2, span), in v = x^{3/2}.
            2 => {
                let target = radial * regularized(1.5, span);
                let (v, _) = root(
                    |v| {
                        let x = v.powf(2.0 / 3.0);
                        (regularized(1.5, x), (-x).exp() / gamma(2.5))
                    },
                    target,
                    0.0,
                    span.powf(1.5),
                );
                (flat + 2.0 * v.powf(2.0 / 3.0) / a).sqrt()
            }
            // The tail: |ξ| with density ∝ |ξ|⁻³ on (1, ∞).
            _ => (1.0 - radial).powf(-0.5),
        };
        beam.point(direction(2.0 * mu - 1.0, TAU * phi).map(|x| x * size))
    }
    /// The Wigner map of a classical draw: along each principal axis e_i the momentum scaled by s_i and the
    /// displacement from the bottom of its own site, K⁻¹∇V, likewise.
    fn wigner(&self, r: Vec3, gradient: Vec3, kappa: Vec3) -> (Vec3, Vec3) {
        let mut out = (r, [0.0; 3]);
        for i in 0..3 {
            let e = self.axes[i];
            let (shift, along) = ((self.scales[i] - 1.0) * dot(&e, &gradient) / self.curvatures[i], self.scales[i] * dot(&e, &kappa));
            for c in 0..3 {
                out.0[c] += shift * e[c];
                out.1[c] += along * e[c];
            }
        }
        out
    }
}

/// The components prepared for the draw at k_BT = `kt` (rad/µs).
fn prepare<'a>(components: &[Component<'a>], kt: f64, hbar_over_mass: f64) -> Vec<Prepared<'a>> {
    components
        .iter()
        .map(|c| {
            let envelope = c.well.envelope();
            assert!(envelope.bound > 0.0 && !envelope.beams.is_empty(), "光镊不约束原子：阱光对初态的势没有吸引的部分");
            let a = envelope.bound / kt;
            let (centre, axes, frequencies) = c.well.trap();
            let ceiling = (-c.well.potential(&centre).0 / kt).min(a);
            assert!(ceiling > 0.0, "光镊不约束原子：阱光对初态的势没有吸引的部分");
            let mut p = Prepared {
                state: c.state,
                weight: c.weight,
                well: c.well,
                beams: envelope.beams,
                top: a,
                ceiling,
                pieces: vec![],
                axes,
                curvatures: frequencies.map(|w| w * w / hbar_over_mass),
                scales: frequencies.map(|w| {
                    let half = 0.5 * w / kt;
                    (half / half.tanh()).sqrt()
                }),
            };
            let masses = p.masses();
            let mut sum = 0.0;
            p.pieces = p
                .beams
                .iter()
                .flat_map(|b| masses.map(|m| m * b.volume()))
                .map(|m| {
                    sum += m;
                    sum
                })
                .collect();
            p
        })
        .collect()
}

/// Scale the open uniform into its own stratum. The addition can round
/// onto either endpoint, even when the draw is strictly inside (0, 1).
/// In particular a radial coordinate of 1 would make the tail infinite.
fn stratified(stratum: usize, u: f64) -> f64 {
    let lower = stratum as f64 / GROUP as f64;
    let upper = (stratum + 1) as f64 / GROUP as f64;
    ((stratum as f64 + u) / GROUP as f64).clamp(lower.next_up(), upper.next_down())
}

/// The GROUP trajectories of group `group` (spec §1). Owner: "初态".
///
/// The draw: the position's weight is w(y(r)) = kept(3/2, y, y), y = −V(r)/k_BT the depth in k_BT, the momenta below
/// the escape. From the well's envelope −V ≤ B·max_l 1/(1 + u_l), a = B/k_BT, and its ceiling c = −V(bottom)/k_BT ≤ a
/// (nothing is deeper than the bottom), w(y(r)) ≤ Σ_l E(u_l(r)) with E = e^c inside u ≤ u_c = 2(1 − c/a);
/// e^{c − a(u − u_c)/2}·(√u_c + √(u − u_c))/√u up to u = 1 (the chord of the convex 1/(1 + u), times a factor that
/// makes its radial law an exponential and a gamma of 3/2); e^{min(a/2, c)}·a^{5/2}u^{−5/2}/Γ(7/2) beyond
/// (e^{y−K} − 1 ≤ (y − K)e^y under the integral, y ≤ a/u). In a beam's whitened coordinates ξ (u = |ξ|²) the proposal
/// takes a beam and a piece by their masses and a point from it, and keeps it with probability
/// w(y(r))/Σ_l E(u_l(r)) ≤ 1. The kinetic energy at the depth y by inverting its distribution, the direction uniform;
/// then the Wigner map along the bottom's principal axes, s_i = √((ħω_i/2k_BT)·coth(ħω_i/2k_BT)). Every draw is
/// exact; the envelope's looseness sets only the acceptance. [The old engine's `motion/src/ensemble.rs`.]
///
/// The Latin hypercube: the members draw each of the `DEVIATES` deviates of a first proposal and a momentum in
/// another of GROUP equal strata (a random permutation of the strata per variable), at a uniform point inside it; a
/// rejected first proposal is followed by free proposals; the momentum keeps its strata. Every random number comes
/// from the group's one stream `Stream::new(seed, Initial, group)`, in a fixed order: the permutations, then member by
/// member its deviates and its proposals.
///
/// Precondition: weights Σ = 1; T > 0; every well holds an atom (its envelope's B and its bottom's depth positive --
/// `Scene::trap` refuses a light that does not). Guarantee: exact draws of the King distribution times the Wigner
/// factors; a pure function of (seed, group). Work: per proposal the envelope's and the kept share's counted
/// operations, per draw the inversion's; the potential's evaluations are the well's (not counted here).
pub fn draw_group(
    seed: u64,
    group: u64,
    components: &[Component<'_>],
    temperature_uk: f64,
    hbar_over_mass: f64,
) -> (Vec<Start>, Work) {
    let kt = KT_PER_UK * temperature_uk;
    let prepared = prepare(components, kt, hbar_over_mass);
    let mut stream = Stream::new(seed, Purpose::Initial, group);
    let mut work = 0.0;
    // A permutation of the strata per variable, Fisher–Yates.
    let orders: Vec<Vec<usize>> = (0..DEVIATES)
        .map(|_| {
            let mut order: Vec<usize> = (0..GROUP).collect();
            for i in (1..GROUP).rev() {
                let j = ((stream.uniform() * (i + 1) as f64) as usize).min(i);
                order.swap(i, j);
            }
            order
        })
        .collect();
    work += (DEVIATES * GROUP) as f64 * 4.0;
    let starts = (0..GROUP)
        .map(|member| {
            let deviates: [f64; DEVIATES] = std::array::from_fn(|v| stratified(orders[v][member], stream.uniform()));
            let mut pick = deviates[0];
            let c = prepared
                .iter()
                .position(|c| {
                    let inside = pick < c.weight;
                    pick -= c.weight;
                    inside
                })
                .unwrap_or(prepared.len() - 1);
            let c = &prepared[c];
            let mut proposal = [deviates[1], deviates[2], deviates[3], deviates[4]];
            let (r, y, gradient) = loop {
                let r = c.propose(proposal[0], proposal[1], proposal[2], proposal[3]);
                let (v, gradient) = c.well.potential(&r);
                let y = -v / kt;
                assert!(!y.is_nan() && gradient.iter().all(|g| !g.is_nan()), "the prepared potential is not a number at {r:?}");
                work += 40.0 + c.beams.len() as f64 * (20.0 + 2.0 * ELEMENTARY + 2.0 * DIVISION);
                if y > 0.0 {
                    let (w, w_work) = kept(1.5, y, y, c.ceiling);
                    work += w_work;
                    if stream.uniform() * c.envelope(&r) <= w {
                        break (r, y, gradient);
                    }
                }
                proposal = std::array::from_fn(|_| stream.uniform());
            };
            let (k, k_work) = invert(y, deviates[5]);
            work += k_work + 30.0 + DIVISION;
            let size = (2.0 * k * kt / hbar_over_mass).sqrt();
            let kappa = direction(2.0 * deviates[6] - 1.0, TAU * deviates[7]).map(|x| x * size);
            let (r, kappa) = c.wigner(r, gradient, kappa);
            Start { trajectory: group * GROUP as u64 + member as u64, state: c.state, r, kappa }
        })
        .collect();
    (starts, Work(work))
}

#[cfg(test)]
mod tests;
