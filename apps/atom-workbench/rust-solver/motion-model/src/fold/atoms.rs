//! B5: the atoms (spec `12_structure_fold.md` §5.5). An atom is (key, factor, coefficient, fixed sparse matrix); the
//! whole H and every channel is Σ_atoms factor × coefficient × matrix, element by element. One set per solve, shared
//! by every P.
//!
//! - beam l's co-rotating coupling X_l = Σ_q E_lq D_q (D_q with its input-side zeros judged at the beam's frequency
//!   family's largest field), key c_l, factor a_l; its adjoint, key −c_l, factor a_l*;
//! - the static bare part H0 − Σ_ω O_ω(E_ω(0)) (`Scene::bare`), key 0, factor 1;
//! - the tweezer's intensity part, factor s, coefficient δ_tw^j: j = 0 O_tw(E_tw(0)) + T_0, j ≥ 1 T_j;
//! - the outside form of two beams l, m of one frequency, B(E_l, E_m) = Σ_i b_i(E_l, E_m)·O_i with
//!   Σ_{l,m} a_l*·a_m·b_i(E_l, E_m) = x_i(Σ_l a_l E_l) (the 9 quadratic coordinates), key c_m − c_l, factor a_l*·a_m;
//! - the physical emission Λ_â (key 0, factor 1); the tweezer channels Λ^tw_{â,j} (key c_tw, factor a_tw,
//!   coefficient δ_tw^j).
//!
//! The emission's axes are the spherical components q of the quantization frame (spec §5.5, the coordinator's ruling
//! of 11-25): Λ_q = Σ_a W_aq*·Λ_a = κ_C·D_q†, W the atom's lab map (`Atom::lab_map`); a q component reaches the Δm = q
//! elements alone. The step draws the photon's pattern from the spherical dipole tensor.

use super::dense::{from_fn, nonzero, zeros};
use super::fold_plan::{AtomKind, AtomTerm, Atoms};
use super::legs::field_coordinates;
use super::reference::{judged, judged_emission};
use super::Tweezer;
use motion_atom::{Atom, Floquet as Frame, Scene, STATES};
use motion_core::{Mat, C64};

/// What an atom's factor is at a point (`Point::factors`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factor {
    /// The constant 1 (factor 0).
    One,
    /// The tweezer's intensity share s = |a_tw|².
    Intensity,
    /// Beam l's amplitude a_l.
    Amplitude(u32),
    /// Its conjugate a_l*.
    Conjugate(u32),
    /// a_l*·a_m.
    Product(u32, u32),
    /// The tweezer's amplitude a_tw.
    Tweezer,
}

/// Three Cartesian channel matrices on the spherical components: M_q = Σ_a W_aq*·M_a, an element zero where it is
/// within the rounding of its terms' moduli (`structure::zero`, 3 terms): the rotation's cancellations.
pub(crate) fn spherical(m: &[Mat; 3], w: &[[C64; 3]; 3]) -> [Mat; 3] {
    std::array::from_fn(|q| {
        from_fn(m[0].rows, m[0].cols, |i, j| {
            let mut x = C64::ZERO;
            let mut scale = 0.0;
            for a in 0..3 {
                let y = w[a][q].conj() * m[a][(i, j)];
                x += y;
                scale += y.abs();
            }
            if crate::structure::zero(x, scale, 3) { C64::ZERO } else { x }
        })
    })
}

/// The sparse nonzero entries of a 32 × 32 matrix.
pub(crate) fn sparse(m: &Mat) -> Vec<(u16, u16, C64)> {
    let mut out = Vec::new();
    for i in 0..m.rows {
        for j in 0..m.cols {
            let x = m[(i, j)];
            if x != C64::ZERO {
                out.push((i as u16, j as u16, x));
            }
        }
    }
    out
}

/// b_i(E_l, E_m), the bilinear coordinates: Σ_{l,m} a_l*·a_m·b_i(E_l, E_m) = x_i(Σ a_l E_l) (`field_coordinates`).
pub(crate) fn bilinear(el: &[C64; 3], em: &[C64; 3]) -> [C64; 9] {
    let mut b = [C64::ZERO; 9];
    for q in 0..3 {
        b[q] = el[q].conj() * em[q];
    }
    let half = C64::real(0.5);
    let minus_half_i = C64::new(0.0, -0.5);
    for (k, (p, q)) in [(0usize, 1usize), (0, 2), (1, 2)].into_iter().enumerate() {
        let u = el[p].conj() * em[q];
        let v = el[q].conj() * em[p];
        b[3 + 2 * k] = half * (u + v);
        b[4 + 2 * k] = minus_half_i * (u - v);
    }
    b
}

fn padded(key: &[i32], n: usize) -> Vec<i32> {
    let mut k = key.to_vec();
    k.resize(n, 0);
    k
}

impl Atoms {
    /// B5 (spec §5.5; module documentation). Precondition: the input side's zero tier judged (§2) on the irreducible
    /// operators; `tweezer` with its powers (B3). Guarantee: Σ_atoms factor × coefficient × matrix is the whole H and
    /// every channel. Work: none counted (once per solve).
    pub fn build(scene: &Scene, atom: &Atom, tweezer: &Tweezer, frame: &Frame, terms: usize) -> Atoms {
        let unit = &tweezer.unit;
        let tw = unit.tw;
        let beams = scene.light().field.beams();
        let n = scene.generators();
        let energy = &atom.energies;
        let width: Vec<f64> = (0..STATES).map(|s| unit.decay[(s, s)].re).collect();
        let mut kinds = vec![Factor::One];
        let factor = |kinds: &mut Vec<Factor>, f: Factor| -> u32 {
            match kinds.iter().position(|k| *k == f) {
                Some(i) => i as u32,
                None => {
                    kinds.push(f);
                    (kinds.len() - 1) as u32
                }
            }
        };
        let mut atoms = Vec::new();
        let zero_key = vec![0i32; n];
        let mut push = |atoms: &mut Vec<AtomTerm>, kind: AtomKind, key: Vec<i32>, f: u32, coefficient: u32, m: &Mat| {
            let matrix = sparse(m);
            if matrix.is_empty() {
                return;
            }
            let fast = frame.fast(&key);
            atoms.push(AtomTerm { kind, key, factor: f, coefficient, scale: C64::ONE, matrix, fast });
        };
        // The couplings: per beam X_l from its judged D_q.
        let co: Vec<_> = scene.couplings().iter().filter(|c| !c.counter && c.beam != tw).collect();
        for c in &co {
            let l = c.beam;
            let field = beams[l].field;
            // The family's largest field: Σ over the beams of its frequency of |E_q| (every |a| ≤ 1).
            let largest: [f64; 3] = std::array::from_fn(|q| {
                co.iter().filter(|d| beams[d.beam].frequency_index == beams[l].frequency_index).map(|d| beams[d.beam].field[q].abs()).sum()
            });
            let frequency = scene.frequency(&c.frequency);
            let mut x = zeros(STATES, STATES);
            for q in 0..3 {
                if field[q] == C64::ZERO {
                    continue;
                }
                let scaled = from_fn(STATES, STATES, |i, j| atom.dipoles[q][(i, j)] * largest[q]);
                let kept = judged(&scaled, frequency, energy, &width);
                for i in 0..STATES {
                    for j in 0..STATES {
                        if kept[(i, j)] != C64::ZERO {
                            x[(i, j)] += atom.dipoles[q][(i, j)] * field[q];
                        }
                    }
                }
            }
            if !nonzero(&x) {
                continue;
            }
            let key = padded(&c.frequency, n);
            let minus: Vec<i32> = key.iter().map(|k| -k).collect();
            let fa = factor(&mut kinds, Factor::Amplitude(l as u32));
            let fc = factor(&mut kinds, Factor::Conjugate(l as u32));
            push(&mut atoms, AtomKind::Coupling { beam: l as u32 }, key, fa, 0, &x);
            push(&mut atoms, AtomKind::Adjoint { beam: l as u32 }, minus, fc, 0, &x.adjoint());
        }
        // The bare part.
        push(&mut atoms, AtomKind::Bare, zero_key.clone(), 0, 0, &judged(scene.bare(), 0.0, energy, &width));
        // The tweezer's intensity part, j = 0 .. J_tw.
        let forms = scene.outside_forms();
        let tw_form = forms.iter().position(|o| o.frequency_index == beams[tw].frequency_index);
        let fs = factor(&mut kinds, Factor::Intensity);
        for (j, t) in tweezer.pair_powers(terms).iter().enumerate() {
            let mut part = t.clone();
            if j == 0 {
                if let Some(k) = tw_form {
                    let (x, _) = field_coordinates(&beams[tw].field, &[[C64::ZERO; 3]; 3]);
                    for (i, m) in forms[k].matrices.iter().enumerate() {
                        part.add_scaled(C64::real(x[i]), m);
                    }
                }
            }
            push(&mut atoms, AtomKind::Intensity { power: j as u32 }, zero_key.clone(), fs, j as u32, &judged(&part, 0.0, energy, &width));
        }
        // The outside forms of the other frequencies, by beam pairs.
        for (k, o) in forms.iter().enumerate() {
            if Some(k) == tw_form {
                continue;
            }
            let members: Vec<&_> = co.iter().filter(|c| beams[c.beam].frequency_index == o.frequency_index).collect();
            if members.is_empty() {
                continue;
            }
            let largest: [f64; 3] = std::array::from_fn(|q| members.iter().map(|c| beams[c.beam].field[q].abs()).sum());
            let bound = |i: usize| -> f64 {
                match i {
                    0..=2 => largest[i] * largest[i],
                    _ => {
                        let (p, q) = [(0, 1), (0, 2), (1, 2)][(i - 3) / 2];
                        largest[p] * largest[q]
                    }
                }
            };
            let judged_forms: Vec<Mat> = o
                .matrices
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let scaled = from_fn(STATES, STATES, |a, b| m[(a, b)] * bound(i));
                    let kept = judged(&scaled, 0.0, energy, &width);
                    from_fn(STATES, STATES, |a, b| if kept[(a, b)] == C64::ZERO { C64::ZERO } else { m[(a, b)] })
                })
                .collect();
            for cl in &members {
                for cm in &members {
                    let b = bilinear(&beams[cl.beam].field, &beams[cm.beam].field);
                    let mut m = zeros(STATES, STATES);
                    for (i, f) in judged_forms.iter().enumerate() {
                        if b[i] != C64::ZERO {
                            m.add_scaled(b[i], f);
                        }
                    }
                    let key: Vec<i32> = padded(&cm.frequency, n).iter().zip(padded(&cl.frequency, n)).map(|(x, y)| x - y).collect();
                    let f = factor(&mut kinds, Factor::Product(cl.beam as u32, cm.beam as u32));
                    push(&mut atoms, AtomKind::Outside { left: cl.beam as u32, right: cm.beam as u32 }, key, f, 0, &m);
                }
            }
        }
        // The channels.
        let w = atom.lab_map();
        let emission = judged_emission(&spherical(&atom.emission, w));
        let reduced = spherical(&atom.reduced_emission, w);
        for axis in 0..3 {
            let l = from_fn(STATES, STATES, |g, e| if emission[axis][(g, e)] == C64::ZERO { C64::ZERO } else { reduced[axis][(g, e)] });
            push(&mut atoms, AtomKind::Emission { axis: axis as u8 }, zero_key.clone(), 0, 0, &l);
        }
        let co_key = padded(&unit.co_key, n);
        let ft = factor(&mut kinds, Factor::Tweezer);
        for (j, channels) in tweezer.channel_powers(terms).iter().enumerate() {
            let channels = spherical(channels, w);
            for axis in 0..3 {
                push(&mut atoms, AtomKind::TweezerChannel { axis: axis as u8, power: j as u32 }, co_key.clone(), ft, j as u32, &channels[axis]);
            }
        }
        let coefficients = tweezer.pair_powers(terms).len().max(tweezer.channel_powers(terms).len()).max(1);
        let origin = [0.0; 3];
        let amp = |l: u32| beams[l as usize].amplitude(&origin).0.a;
        let rest: Vec<C64> = kinds
            .iter()
            .map(|k| match *k {
                Factor::One => C64::ONE,
                Factor::Intensity => C64::real(amp(tw as u32).norm_sqr()),
                Factor::Amplitude(l) => amp(l),
                Factor::Conjugate(l) => amp(l).conj(),
                Factor::Product(l, m) => amp(l).conj() * amp(m),
                Factor::Tweezer => amp(tw as u32),
            })
            .collect();
        // G₀(s) = B + s·S: B the static atoms (bare, the outside pairs at rest) with the physical decay, S the intensity
        // part j = 0 with the tweezer channels' decay.
        let half = C64::new(0.0, -0.5);
        let mut b = from_fn(STATES, STATES, |i, j| half * unit.decay[(i, j)]);
        let mut s = from_fn(STATES, STATES, |i, j| half * tweezer.channel_decay[(i, j)]);
        for a in &atoms {
            let (target, scale) = match a.kind {
                AtomKind::Bare => (&mut b, C64::ONE),
                AtomKind::Outside { .. } => (&mut b, rest[a.factor as usize]),
                AtomKind::Intensity { power: 0 } => (&mut s, C64::ONE),
                _ => continue,
            };
            for &(i, j, x) in &a.matrix {
                target[(i as usize, j as usize)] += scale * x;
            }
        }
        Atoms { atoms, factors: kinds.len(), coefficients, factor_kinds: kinds, rest, generator: [b, s], energies: atom.energies.clone(), carrier: tweezer.carrier, tweezer_key: co_key.clone(), power_sizes: { let (a, b) = tweezer.sizes(); [a, b] }, power_coefficients: tweezer.truncation_coefficients(), radius: tweezer.radius(), recoil: tweezer.recoil(), terms, patterns: dipole_patterns(atom.lab_map()) }
    }
}

/// Per spherical axis q its dipole pattern's second moments on the lab axes (`Atoms::patterns`): ε_q = W[:, q] (unit,
/// W unitary), ⟨n_a n_b⟩ = ∫ n_a n_b (3/8π)(1 − |n·ε|²) dΩ = (2/5)δ_ab − (1/5)Re(ε_a ε_b*); the trace is 1.
pub(crate) fn dipole_patterns(w: &[[C64; 3]; 3]) -> [[[f64; 3]; 3]; 3] {
    std::array::from_fn(|q| std::array::from_fn(|a| std::array::from_fn(|b| 0.4 * f64::from(u8::from(a == b)) - 0.2 * (w[a][q] * w[b][q].conj()).re)))
}
