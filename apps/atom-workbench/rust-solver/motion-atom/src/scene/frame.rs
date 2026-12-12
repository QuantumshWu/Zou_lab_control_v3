//! The floquet frame (spec `12_structure_fold.md` §4): every state's frame vector θ_s and the fast parts (n_φ, n_tw)
//! the model reads an element's fast index from, all exact integers. The algorithm is the one of the old engine's
//! `motion/src/floquet/frame.rs` `Frame::new`, at rest (no Doppler classes: the frame is chosen once, on the reference
//! at rest), the reference's static energies given by the caller (motion-model's tweezer fold, which motion-atom does
//! not make).
//!
//! # Coordinates
//! A frequency vector is exact over B = (the scene's generators -- one per beam, then the carrier ν --, α): a coupling's
//! key with α = 0; θ_a = α m_a + β_level(a) per state. Every vector's value is read through the primitives, the
//! request's frequency axes Φ_i (independent by the request's construction): a generator's frequency index, the
//! carrier's the unit on the last axis.
//!
//! # The choice
//! θ is an exact change of variables, any choice is exact; the choice only keeps the strong couplings static: the
//! couplings of the light other than the tweezer ranked by their first-order amplitude |V|/|E_e − E_g − f − iΓ_e/2|,
//! α = (f_a − f_b)/(m_a − m_b) from pairs of them on one ground level, β per level from the strongest
//! coupling into it -- or from a second-order (Raman) coupling W = ½V_es*V_es′(1/Δ_s + 1/Δ_s′) between two ground levels
//! through one excited state, where its amplitude |W|/|δ| is the larger (a Raman pair far from its excited states).
//! The choice has no constant: the α candidates are all of them (every pair of couplings on one ground level, zero
//! first), told apart as exact vectors; a coupling is static where its residual vector is exactly zero; a candidate's
//! score is the largest amplitude left turning, its band the largest residual frequency (the exact vector's value);
//! the least score wins, between equal scores the least band, between equal bands the least |α| -- all compared as
//! they are, the amplitudes being the same numbers in every candidate.
//!
//! # Settling
//! The separation of the two ground frames supplies a fast axis only when closer to an inter-level
//! transition than to zero. A slow beat remains explicit in the original frequency coordinates.
//! Each state's θ is then moved, exactly, to the lattice point nearest its energy along φ (the ground levels' frames
//! apart): by the whole number k_a = round((D_a − D_r)/φ) of φ's vector, D_a = E_a − θ_a its diagonal in the frame (E the
//! request's H0), D_r the first ground state's. A level set from a laser of another line (a D1 pump beside a D2 repump)
//! is otherwise φ-many off its energy, and its static elements would join far-apart levels.
//!
//! # The fast part
//! A vector's fast part n = (n_φ, n_tw, n_ν) is split off exactly: n_ν the carrier axis' coefficient, n_tw the
//! tweezer's own axis' (`tweezer_axis`), n_φ = round(f/φ) of the rest. The model's element b ← a on a component of key c
//! is fast by n = n_c − n_b + n_a on (n_φ, n_tw) (`Floquet::fast` for n_c, `Floquet::state_fast` for the states); the
//! carrier's n_ν is not carried: under the RWA only the tweezer's counter-rotating coupling holds the carrier, with
//! n_tw ≠ 0.

use motion_core::larger;
use super::{tweezer_axis, Scene};
use crate::request::{Level, Manifold, GROUND, STATES};
use motion_core::C64;
use std::cmp::Ordering;

/// The floquet frame (spec `12_structure_fold.md` §4), chosen by `Floquet::choose`. Everything in it is exact
/// integers: the model reads an element b ← a on a component of key c as fast by n = n_c − n_b + n_a, n_c =
/// `Floquet::fast`(c), n_b, n_a = `state_fast`; its beat from the frame vectors.
///
/// The coordinates are the scene's generators (`Scene::generators`: one per beam, then the carrier ν) and, last, the
/// frame's own rate α; a coupling's frequency vector (`Coupling::frequency`) reads as one over these coordinates with a
/// zero α component.
#[derive(Clone, Debug, PartialEq)]
pub struct Floquet {
    /// θ_s for every model state (`STATES` of them, the basis order): one integer component per coordinate (the
    /// generators, then α).
    pub states: Vec<Vec<i64>>,
    /// Per coordinate its rest-frame value (rad/µs): the generators' frequencies (`Scene::frequency` of their unit
    /// vectors), then α (zero where the frame has none).
    pub values: Vec<f64>,
    /// Per state the fast part (n_φ, n_tw) of its θ_s: n_φ the count of the ground hyperfine φ, n_tw the tweezer's
    /// photons.
    pub state_fast: Vec<[i64; 2]>,
    /// Per generator the fast part (n_φ, n_tw) of its unit vector.
    pub generator_fast: Vec<[i64; 2]>,
    /// The frame's rate α as an exact rational combination of the generators, α = Σ_g p_g·ω_g / d: the numerators p_g
    /// (one per generator) and the least positive denominator d; None where the frame has no α (its value zero). It is
    /// (f_a − f_b)/(m_a − m_b) of the two couplings it came from, (e_a − e_b)/(Δm_a − Δm_b) over the generators,
    /// exact. With it the α coordinate of a frame vector reads back on the generators.
    pub alpha: Option<(Vec<i64>, i64)>,
}

/// An exact rational number, normalized (den > 0, gcd 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ratio {
    num: i64,
    den: i64,
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Ratio {
    const ZERO: Ratio = Ratio { num: 0, den: 1 };
    fn new(num: i64, den: i64) -> Ratio {
        let g = gcd(num, den).max(1) * den.signum();
        Ratio { num: num / g, den: den / g }
    }
    fn int(n: i64) -> Ratio {
        Ratio { num: n, den: 1 }
    }
    fn add(self, o: Ratio) -> Ratio {
        Ratio::new(self.num * o.den + o.num * self.den, self.den * o.den)
    }
    fn sub(self, o: Ratio) -> Ratio {
        self.add(Ratio { num: -o.num, den: o.den })
    }
    fn mul(self, o: Ratio) -> Ratio {
        Ratio::new(self.num * o.num, self.den * o.den)
    }
    fn value(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

/// Σ x_i correctly rounded (Shewchuk's partials with the half-way correction, as Python's math.fsum): the value of an
/// exact vector, free of the large axes' cancellation.
fn exact_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in xs {
        let mut i = 0;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        partials.truncate(i);
        partials.push(x);
    }
    let Some(mut n) = partials.len().checked_sub(1) else {
        return 0.0;
    };
    let mut hi = partials[n];
    let mut lo = 0.0;
    while n > 0 {
        let x = hi;
        n -= 1;
        let y = partials[n];
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0.0 {
            break;
        }
    }
    if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0)) {
        let y = lo * 2.0;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    hi
}

/// A level of the frame: a ground hyperfine level, or an excited manifold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Lev {
    Ground(u8),
    Excited(u8),
}

fn lev(level: &Level) -> Lev {
    match level.manifold {
        Manifold::Ground => Lev::Ground(level.f),
        Manifold::D1 => Lev::Excited(1),
        Manifold::D2 => Lev::Excited(2),
    }
}

/// A second-order coupling between two ground levels' states through one excited state: |W|/|δ|, the levels of s
/// (`to`) and s′ (`from`), the generators l (into s) and m (into s′), their frequencies, m_s − m_s′.
struct Raman {
    amplitude: f64,
    to: Lev,
    from: Lev,
    l: usize,
    m: usize,
    f: (f64, f64),
    dm: i64,
}

/// The exact data a vector's fast part is split with (# The fast part).
struct Splitter {
    /// Per generator its frequency index on the request's axes (the carrier's the unit on the last).
    indices: Vec<Vec<i32>>,
    /// The axes' values (rad/µs).
    axes: Vec<f64>,
    /// α as a rational vector over the generators.
    alpha: Vec<Ratio>,
    /// φ's primitive vector and value (None with fewer than two ground levels apart in the frame).
    phi: Option<(Vec<Ratio>, f64)>,
    /// The tweezer's own axis and its frequency index.
    tweezer: Option<(usize, Vec<i32>)>,
}

impl Splitter {
    /// u over the generators → its primitive vector over the axes: Σ_g u_g·(frequency index)_g.
    fn of(&self, u: &[Ratio]) -> Vec<Ratio> {
        let mut out = vec![Ratio::ZERO; self.axes.len()];
        for (c, index) in u.iter().zip(&self.indices) {
            if c.num == 0 {
                continue;
            }
            for (i, &x) in index.iter().enumerate() {
                if x != 0 {
                    out[i] = out[i].add(c.mul(Ratio::int(x as i64)));
                }
            }
        }
        out
    }
    /// A primitive vector's value, correctly rounded.
    fn value(&self, p: &[Ratio]) -> f64 {
        exact_sum(p.iter().zip(&self.axes).filter(|(c, _)| c.num != 0).map(|(c, v)| c.value() * v))
    }
    /// A vector over B (generators, α) as a primitive vector.
    fn primitive(&self, v: &[i64]) -> Vec<Ratio> {
        let count = self.alpha.len();
        let u: Vec<Ratio> = (0..count).map(|g| Ratio::int(v[g]).add(Ratio::int(v[count]).mul(self.alpha[g]))).collect();
        self.of(&u)
    }
    /// A vector's fast part (n_φ, n_tw), exact (# The fast part).
    fn split(&self, v: &[i64]) -> [i64; 2] {
        let mut p = self.primitive(v);
        let carrier = self.axes.len() - 1;
        assert_eq!(p[carrier].den, 1, "a whole number of carriers");
        p[carrier] = Ratio::ZERO;
        let mut n_tw = 0;
        if let Some((axis, index)) = &self.tweezer {
            let q = Ratio::new(p[*axis].num, p[*axis].den * index[*axis] as i64);
            assert_eq!(q.den, 1, "a whole number of tweezer frequencies");
            n_tw = q.num;
            for (i, &x) in index.iter().enumerate() {
                p[i] = p[i].sub(Ratio::int(n_tw * x as i64));
            }
        }
        let mut n_phi = 0;
        if let Some((phi, value)) = &self.phi {
            n_phi = (self.value(&p) / value).round_ties_even() as i64;
            for (x, y) in p.iter_mut().zip(phi) {
                *x = x.sub(Ratio::int(n_phi).mul(*y));
            }
        }
        [n_phi, n_tw]
    }
}

impl Floquet {
    /// The frame of the scene at rest (spec `12_structure_fold.md` §4; module documentation), the algorithm of the old
    /// engine's `Frame::new`. Owner: the frame vectors and the fast coordinates. Precondition: `energies` the static
    /// energy of every model state (`STATES`, rad/µs, the basis order) of the reference the frame is chosen on -- the
    /// 32 states with the tweezer folded (motion-model's `Tweezer`), given by the caller since motion-atom does not fold.
    /// Guarantee: every component an exact integer; any choice is an exact change of variables, the choice only keeps
    /// the strong couplings static. Panics on energies that are not numbers. Work: none counted (made once, integer and
    /// ranking bookkeeping).
    pub fn choose(scene: &Scene, energies: &[f64]) -> Floquet {
        assert_eq!(energies.len(), STATES, "the frame is chosen on the 32 states");
        let levels = &scene.levels;
        let count = scene.generators();
        let axes = scene.axes.len();
        let carrier: Vec<i32> = (0..axes).map(|i| (i + 1 == axes) as i32).collect();
        let indices: Vec<Vec<i32>> = scene.indices.iter().cloned().chain(std::iter::once(carrier)).collect();
        let mut splitter = Splitter { indices, axes: scene.axes.clone(), alpha: vec![Ratio::ZERO; count], phi: None, tweezer: None };
        let unit = |g: usize| -> Vec<Ratio> { (0..count).map(|h| Ratio::int((h == g) as i64)).collect() };
        let tw = scene.light().trap_beam;
        // The couplings of the beams other than the tweezer, in groups of one frequency, each under its first beam's
        // generator, the later group first.
        let mut groups: Vec<(Vec<i32>, usize, f64, Vec<C64>)> = Vec::new();
        for coupling in scene.couplings().iter().filter(|c| !c.counter && c.beam != tw) {
            let l = coupling.beam;
            let index = &scene.indices[l];
            match groups.iter_mut().find(|q| &q.0 == index) {
                Some(group) => {
                    for (x, y) in group.3.iter_mut().zip(&coupling.matrix.data) {
                        *x += *y;
                    }
                }
                None => groups.push((index.clone(), l, scene.frequency(&coupling.frequency), coupling.matrix.data.clone())),
            }
        }
        let gamma = &scene.widths;
        // (amplitude, f, Δm, ground level, excited level, generator), and per term its excited and ground states, V and
        // its denominator.
        let mut terms: Vec<(f64, f64, i64, Lev, Lev, usize)> = Vec::new();
        let mut legs: Vec<(usize, usize, C64, C64)> = Vec::new();
        for (_, g, f, v) in groups.iter().rev() {
            for e in GROUND..STATES {
                for s in 0..GROUND {
                    let x = v[e * STATES + s];
                    if x == C64::ZERO {
                        continue;
                    }
                    let den = C64::new(energies[e] - energies[s] - f, -0.5 * gamma[e]);
                    terms.push((x.abs() / den.abs(), *f, levels[e].m as i64 - levels[s].m as i64, lev(&levels[s]), lev(&levels[e]), *g));
                    legs.push((e, s, x, den));
                }
            }
        }
        let mut raman: Vec<Raman> = Vec::new();
        for (i, &(e, s, vs, ds)) in legs.iter().enumerate() {
            for (j, &(e2, s2, vs2, ds2)) in legs.iter().enumerate() {
                if e2 != e || terms[i].3 == terms[j].3 {
                    continue;
                }
                let w = vs.conj() * vs2 * (C64::ONE / ds + C64::ONE / ds2) * 0.5;
                let delta = (energies[s2] + terms[j].1) - (energies[s] + terms[i].1);
                if w == C64::ZERO {
                    continue;
                }
                raman.push(Raman {
                    amplitude: w.abs() / delta.abs(),
                    to: terms[i].3,
                    from: terms[j].3,
                    l: terms[i].5,
                    m: terms[j].5,
                    f: (terms[i].1, terms[j].1),
                    dm: levels[s].m as i64 - levels[s2].m as i64,
                });
            }
        }
        let mut order: Vec<usize> = (0..terms.len()).collect();
        order.sort_by(|&a, &b| terms[b].0.partial_cmp(&terms[a].0).expect("finite amplitudes"));
        let terms: Vec<(f64, f64, i64, Lev, Lev, usize)> = order.iter().map(|&i| terms[i]).collect();
        // α candidates: (value, vector over the generators), the first of each exact primitive vector; zero first.
        let mut candidates: Vec<(f64, Vec<Ratio>)> = vec![(0.0, vec![Ratio::ZERO; count])];
        let mut seen: Vec<Vec<Ratio>> = vec![splitter.of(&candidates[0].1)];
        for (i, a) in terms.iter().enumerate() {
            for b in &terms[i + 1..] {
                if a.3 == b.3 && a.2 != b.2 && a.5 != b.5 {
                    let dd = a.2 - b.2;
                    let (ua, ub) = (unit(a.5), unit(b.5));
                    let vector: Vec<Ratio> = ua.iter().zip(&ub).map(|(x, y)| Ratio::new(x.sub(*y).num, dd)).collect();
                    let primitive = splitter.of(&vector);
                    if !seen.contains(&primitive) {
                        candidates.push((splitter.value(&primitive), vector));
                        seen.push(primitive);
                    }
                }
            }
        }
        candidates.sort_by(|a, b| a.0.abs().partial_cmp(&b.0.abs()).expect("finite"));
        let size = count + 1;
        let betas = |alpha: f64| {
            let mut bet: Vec<(Lev, f64, Vec<i64>)> = Vec::new();
            for &(amp, f, dm, lg, le, g) in &terms {
                if !bet.iter().any(|b| b.0 == le) {
                    bet.push((le, 0.0, vec![0; size]));
                }
                if bet.iter().any(|b| b.0 == lg) {
                    continue;
                }
                // The level's strongest coupling: this one, or a Raman one to a ground level set before it.
                let second = raman
                    .iter()
                    .filter(|r| r.from == lg && r.amplitude > amp && bet.iter().any(|b| b.0 == r.to))
                    .max_by(|a, b| a.amplitude.partial_cmp(&b.amplitude).expect("finite amplitudes"));
                match second {
                    Some(r) => {
                        let (bt, mut v) = bet.iter().find(|b| b.0 == r.to).map(|b| (b.1, b.2.clone())).expect("set");
                        v[r.l] += 1;
                        v[r.m] -= 1;
                        v[count] += r.dm;
                        bet.push((lg, bt + r.f.0 - r.f.1 + alpha * r.dm as f64, v));
                    }
                    None => {
                        let (be, mut v) = bet.iter().find(|b| b.0 == le).map(|b| (b.1, b.2.clone())).expect("set");
                        v[g] -= 1;
                        v[count] += dm;
                        bet.push((lg, be - f + alpha * dm as f64, v));
                    }
                }
            }
            bet
        };
        let mut best: Option<(f64, usize, Vec<(Lev, f64, Vec<i64>)>, f64)> = None;
        for (c, (alpha, vector)) in candidates.iter().enumerate() {
            let bet = betas(*alpha);
            splitter.alpha = vector.clone();
            let at = |l: Lev| bet.iter().find(|b| b.0 == l).map(|b| &b.2);
            // Per coupling its residual frequency, exact: e_g − Δm·α − (θ_e − θ_g) over (the generators, α), zero where
            // the coupling is static in this candidate's frame.
            let residual: Vec<(f64, f64)> = terms
                .iter()
                .map(|&(amp, _, dm, lg, le, g)| {
                    let r: Vec<i64> = (0..size).map(|h| (h == g) as i64 - (h == count) as i64 * dm - at(le).map_or(0, |v| v[h]) + at(lg).map_or(0, |v| v[h])).collect();
                    let primitive = splitter.primitive(&r);
                    (amp, if primitive.iter().all(|x| x.num == 0) { 0.0 } else { splitter.value(&primitive) })
                })
                .collect();
            assert!(residual.iter().all(|r| !r.0.is_nan() && !r.1.is_nan()), "the frame's terms are not numbers");
            let score = residual.iter().filter(|r| r.1 != 0.0).map(|r| r.0).fold(0.0, larger);
            let band = residual.iter().map(|r| r.1.abs()).fold(0.0, larger);
            let better = match &best {
                None => true,
                Some((s, _, _, b)) => score < *s || (score == *s && band < *b),
            };
            if better {
                best = Some((score, c, bet, band));
            }
        }
        splitter.alpha = vec![Ratio::ZERO; count];
        let (_, chosen, bet, _) = best.expect("the zero candidate");
        let (alpha_value, alpha) = candidates.swap_remove(chosen);
        let exact = (alpha.iter().any(|r| r.num != 0)).then(|| {
            let d = alpha.iter().fold(1i64, |l, r| l / gcd(l, r.den) * r.den);
            (alpha.iter().map(|r| r.num * (d / r.den)).collect::<Vec<i64>>(), d)
        });
        splitter.alpha = alpha;
        let mut theta: Vec<Vec<i64>> = levels
            .iter()
            .map(|l| {
                let mut v = bet.iter().find(|b| b.0 == lev(l)).map_or_else(|| vec![0; size], |b| b.2.clone());
                v[count] += l.m as i64;
                v
            })
            .collect();
        let values: Vec<f64> = (0..count).map(|g| scene.frequency(&(0..count).map(|h| (h == g) as i32).collect::<Vec<_>>())).chain(std::iter::once(alpha_value)).collect();
        let mut grounds: Vec<&(Lev, f64, Vec<i64>)> = bet.iter().filter(|b| matches!(b.0, Lev::Ground(_))).collect();
        grounds.sort_by(|a, b| a.0.cmp(&b.0).then(Ordering::Equal));
        splitter.tweezer = tweezer_axis(scene).map(|i| (i, scene.indices[tw].clone()));
        // φ: the two ground levels' frames apart, where they are (two levels in one frame have no φ, n_φ ≡ 0).
        if let [low, high] = grounds[..] {
            let v: Vec<i64> = high.2.iter().zip(&low.2).map(|(a, b)| a - b).collect();
            let p = splitter.primitive(&v);
            if p.iter().any(|x| x.num != 0) {
                let phi = splitter.value(&p);
                // Two drives on almost the same optical line can win the two levels separately.
                // Their beat then represents a slow modulation, not the ground hyperfine splitting.
                // A beat nearer zero than every inter-level gap stays explicit. Settling on such a
                // beat can require billions of turns, beyond the integral coordinates of the fold.
                let gap = (0..GROUND).flat_map(|a| (0..a).map(move |b| (a, b)))
                    .filter(|&(a, b)| lev(&levels[a]) != lev(&levels[b]))
                    .map(|(a, b)| (energies[a] - energies[b]).abs())
                    .fold(f64::INFINITY, f64::min);
                if gap > 0.0 && phi.abs() > 0.5 * gap {
                    splitter.phi = Some((p, phi));
                    settle(&mut theta, &values, &scene.h0, &v, phi);
                }
            }
        }
        let state_fast = theta.iter().map(|t| splitter.split(t)).collect();
        let generator_fast = (0..count)
            .map(|g| {
                let v: Vec<i64> = (0..size).map(|h| (h == g) as i64).collect();
                splitter.split(&v)
            })
            .collect();
        Floquet { states: theta, values, state_fast, generator_fast, alpha: exact }
    }

    /// The fast part (n_φ, n_tw) of a coupling's key over the generators (α = 0), Σ_g c_g·`generator_fast`_g. Guarantee:
    /// exact (integer sums). Work: none counted (integer bookkeeping).
    pub fn fast(&self, key: &[i32]) -> [i64; 2] {
        let mut n = [0i64; 2];
        for (&c, f) in key.iter().zip(&self.generator_fast) {
            n[0] += c as i64 * f[0];
            n[1] += c as i64 * f[1];
        }
        n
    }
}

/// Each state's θ moved to the lattice point nearest its energy along φ (module documentation, # Settling): by
/// k_a = round((D_a − D_r)/φ) times φ's vector `v`, D_a = E_a − θ_a, E the request's H0 diagonal, D_r the first ground
/// state's. An exact change of variables; φ itself is not moved.
fn settle(theta: &mut [Vec<i64>], values: &[f64], h0: &[f64], v: &[i64], phi: f64) {
    let value = |t: &[i64]| t.iter().zip(values).map(|(&k, w)| k as f64 * w).sum::<f64>();
    let diagonal: Vec<f64> = (0..STATES).map(|s| h0[s] - value(&theta[s])).collect();
    let reference = diagonal[0];
    for (t, d) in theta.iter_mut().zip(&diagonal) {
        let k = ((d - reference) / phi).round_ties_even();
        if k.is_finite() && k != 0.0 {
            for (x, y) in t.iter_mut().zip(v) {
                *x += k as i64 * y;
            }
        }
    }
}

#[cfg(test)]
mod tests;
