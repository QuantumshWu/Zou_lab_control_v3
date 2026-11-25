//! The reference's components as the model's fold reads them (spec `12_structure_fold.md` §5.1, §5.3;
//! `13_node.md` §2.1): every component a fixed 32 × 32 matrix ("leg") times a coefficient of the point.
//!
//! - The beams other than the tweezer, by frequency families (the beams of one frequency, `Beam::frequency_index`):
//!   per family f and carrier q the leg D_q with the Doppler moments E_f^{(J)q} = Σ_{m∈f} w_m^J·a_m(r)·E_mq as its
//!   coefficient (w_m = `Scene::doppler` of the beam's key, so that the column's z = z₀ − w_m and
//!   R(z₀ − w) = Σ_J w^J·R^{J+1}); its adjoint D_q† with Σ_m (−w_m)^J·(a_m E_mq)*. The coefficients do not grow
//!   with the beams: 3 per family and side.
//! - The static generator: the bare part H0 − Σ_ω O_ω(E_ω(0)) (coefficient 1); the tweezer's intensity part
//!   O_tw(E_tw(0)) + T (coefficient s, T the unit fold's pair part, `reference.rs`); every other frequency's outside
//!   form O_{ω,i} (coefficient x_i(E_ω(r)), the 9 quadratic coordinates of the field).
//! - The channels (left legs of the jumps): the physical reduced emission Λ_â (coefficient 1, key 0) and the
//!   tweezer's unit channels Λ^{tw}_â (coefficient a_tw, its co-rotating key).
//!
//! The tweezer's own couplings are not legs: the unit fold has folded them (`12_structure_fold.md` §5.3).

use super::dense::{from_fn, nonzero, zeros};
use super::reference::{judged, judged_emission, Unit};
use motion_atom::{Atom, Floquet, Scene, GROUND, STATES};
use motion_core::{Mat, Vec3, Work, C64, COMPLEX};

/// What multiplies a leg at a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Coef {
    /// 1 (no Doppler series: its J ≥ 1 coefficients are zero).
    One,
    /// The tweezer's intensity share s.
    Intensity,
    /// E_f^{(J)q} of family f.
    Field { family: usize, q: usize },
    /// Σ_m (−w_m)^J·(a_m E_mq)* of family f.
    FieldConj { family: usize, q: usize },
    /// x_i(E_ω(r)) of outside form `form`.
    Outside { form: usize, i: usize },
    /// a_tw (the tweezer channels).
    Tweezer,
}

/// One leg: a fixed matrix, its coefficient, its key over the frame's coordinates and its rest frequency.
#[derive(Clone, Debug)]
pub(crate) struct Leg {
    pub matrix: Mat,
    pub coef: Coef,
    /// The component's key over the frame's coordinates (generators, then α), α zero.
    pub key: Vec<i32>,
    /// f_c = `Scene::frequency(key)` at rest (rad/µs); with Doppler, z = E_a + f_c − w.
    pub frequency: f64,
    /// For a channel leg its emission axis.
    pub axis: usize,
    /// fast(key) (`Floquet::fast`), exact.
    pub fast: [i64; 2],
}

/// A frequency family of beams (the beams of one `frequency_index`).
#[derive(Clone, Debug)]
pub(crate) struct Family {
    /// The beams (indices into the scene's beams).
    pub beams: Vec<usize>,
    /// Per beam its co-rotating key over the generators (`Coupling::frequency`).
    pub keys: Vec<Vec<i32>>,
    /// Per beam its focus field E_q (V/m).
    pub fields: Vec<[C64; 3]>,
    /// Σ_m |E_mq| per q: the coefficient's largest modulus (every |a| ≤ 1).
    pub largest: [f64; 3],
    /// The largest wave number of its beams (rad/µm).
    pub wave: f64,
}

/// The reference's legs (module documentation).
#[derive(Clone, Debug)]
pub(crate) struct Legs {
    pub families: Vec<Family>,
    /// The Hamiltonian's legs: the beams' D_q and D_q†, then the static ones.
    pub hamiltonian: Vec<Leg>,
    /// The channels' legs: physical Λ_â, then the tweezer's.
    pub channels: Vec<Leg>,
    /// The outside forms other than the tweezer's (indices into `Scene::outside_forms`).
    pub forms: Vec<usize>,
    /// The tweezer's beam.
    pub tw: usize,
    /// The number of the frame's coordinates.
    pub coordinates: usize,
    /// Per outside form (the scene's order) the largest |x_i| over the reach (every |a| ≤ 1).
    pub bounds: Vec<[f64; 9]>,
    /// The tweezer's wave number (rad/µm).
    pub tw_wave: f64,
    /// Per outside form (the scene's order) x_i(E_ω(0)), its focus coordinates: the other forms' focus value is in the
    /// affine generator's B, their change from it is ΔG (`fold/bounds.rs`).
    pub focus: Vec<[f64; 9]>,
}

/// A key over the generators padded to the frame's coordinates (α zero).
pub(crate) fn padded(key: &[i32], coordinates: usize) -> Vec<i32> {
    let mut k = key.to_vec();
    k.resize(coordinates, 0);
    k
}

/// x(E): |E_q|² for q = −1, 0, +1, then per pair p < q in the order (−1, 0), (−1, +1), (0, +1) Re(E_p*E_q),
/// Im(E_p*E_q) (`11_atom_scene.md` §1), and its gradient from ∇E (`[i][q]`).
pub(crate) fn field_coordinates(e: &[C64; 3], de: &[[C64; 3]; 3]) -> ([f64; 9], [[f64; 9]; 3]) {
    let mut x = [0.0; 9];
    let mut dx = [[0.0; 9]; 3];
    for q in 0..3 {
        x[q] = e[q].re * e[q].re + e[q].im * e[q].im;
        for i in 0..3 {
            dx[i][q] = 2.0 * (e[q].conj() * de[i][q]).re;
        }
    }
    for (k, (p, q)) in [(0usize, 1usize), (0, 2), (1, 2)].into_iter().enumerate() {
        let b = e[p].conj() * e[q];
        x[3 + 2 * k] = b.re;
        x[4 + 2 * k] = b.im;
        for i in 0..3 {
            let d = de[i][p].conj() * e[q] + e[p].conj() * de[i][q];
            dx[i][3 + 2 * k] = d.re;
            dx[i][4 + 2 * k] = d.im;
        }
    }
    (x, dx)
}

impl Legs {
    /// The legs of the reference (module documentation). Precondition: `unit` the scene's tweezer fold; `frame` the
    /// scene's floquet frame. Guarantee: every leg's input-side zeros zeroed (`12_structure_fold.md` §2). Work: the
    /// field coordinates at the focus, counted.
    pub(crate) fn of(scene: &Scene, atom: &Atom, unit: &Unit, frame: &Floquet) -> (Legs, Work) {
        let mut work = Work::default();
        let coordinates = scene.generators();
        let tw = unit.tw;
        let beams = scene.light().field.beams();
        let energy = &atom.energies;
        let width: Vec<f64> = (0..STATES).map(|s| unit.decay[(s, s)].re).collect();
        // The families: the co-rotating couplings other than the tweezer's, by equal frequency index.
        let mut families: Vec<Family> = Vec::new();
        for c in scene.couplings().iter().filter(|c| !c.counter && c.beam != tw) {
            let b = &beams[c.beam];
            match families.iter_mut().find(|f| beams[f.beams[0]].frequency_index == b.frequency_index) {
                Some(f) => {
                    f.beams.push(c.beam);
                    f.keys.push(c.frequency.clone());
                    f.fields.push(b.field);
                }
                None => families.push(Family { beams: vec![c.beam], keys: vec![c.frequency.clone()], fields: vec![b.field], largest: [0.0; 3], wave: 0.0 }),
            }
        }
        for f in families.iter_mut() {
            f.largest = std::array::from_fn(|q| f.fields.iter().map(|e| e[q].re.hypot(e[q].im)).sum());
            f.wave = f.beams.iter().map(|&l| beams[l].wave_number).fold(0.0, f64::max);
        }
        let mut hamiltonian = Vec::new();
        for (fi, f) in families.iter().enumerate() {
            let key = padded(&f.keys[0], coordinates);
            let frequency = scene.frequency(&f.keys[0]);
            let minus: Vec<i32> = key.iter().map(|k| -k).collect();
            for q in 0..3 {
                // The input rule at the family's largest field: the element times its largest coefficient.
                let scaled = from_fn(STATES, STATES, |i, j| atom.dipoles[q][(i, j)] * f.largest[q]);
                let kept = judged(&scaled, frequency, energy, &width);
                let d = from_fn(STATES, STATES, |i, j| if kept[(i, j)] == C64::ZERO { C64::ZERO } else { atom.dipoles[q][(i, j)] });
                if !nonzero(&d) {
                    continue;
                }
                let dh = d.adjoint();
                hamiltonian.push(Leg { matrix: d, coef: Coef::Field { family: fi, q }, key: key.clone(), frequency, axis: 0, fast: [0, 0] });
                hamiltonian.push(Leg { matrix: dh, coef: Coef::FieldConj { family: fi, q }, key: minus.clone(), frequency: -frequency, axis: 0, fast: [0, 0] });
            }
        }
        // The static legs.
        let zero_key = vec![0; coordinates];
        hamiltonian.push(Leg { matrix: judged(scene.bare(), 0.0, energy, &width), coef: Coef::One, key: zero_key.clone(), frequency: 0.0, axis: 0, fast: [0, 0] });
        let forms = scene.outside_forms();
        let tw_form = forms.iter().position(|o| o.frequency_index == beams[tw].frequency_index);
        let mut s_part = unit.pair.clone();
        if let Some(k) = tw_form {
            let (x, _) = field_coordinates(&beams[tw].field, &[[C64::ZERO; 3]; 3]);
            for (i, m) in forms[k].matrices.iter().enumerate() {
                work += s_part.add_scaled(C64::real(x[i]), m);
            }
        }
        hamiltonian.push(Leg { matrix: judged(&s_part, 0.0, energy, &width), coef: Coef::Intensity, key: zero_key.clone(), frequency: 0.0, axis: 0, fast: [0, 0] });
        let mut other = Vec::new();
        let mut bounds = vec![[0.0; 9]; forms.len()];
        let mut focus = vec![[0.0; 9]; forms.len()];
        for (k, o) in forms.iter().enumerate() {
            if Some(k) == tw_form {
                continue;
            }
            // The largest field of the frequency: Σ of its beams' |E_q| (every |a| ≤ 1); x_i at most its products.
            let largest: [f64; 3] = std::array::from_fn(|q| beams.iter().filter(|b| b.frequency_index == o.frequency_index).map(|b| b.field[q].re.hypot(b.field[q].im)).sum());
            let bound = |i: usize| -> f64 {
                match i {
                    0..=2 => largest[i] * largest[i],
                    _ => {
                        let (p, q) = [(0, 1), (0, 2), (1, 2)][(i - 3) / 2];
                        largest[p] * largest[q]
                    }
                }
            };
            bounds[k] = std::array::from_fn(|i| bound(i));
            let (fv, w) = scene.light().field.at(k, &[0.0; 3]);
            work += w;
            focus[k] = field_coordinates(&fv.e, &fv.gradient).0;
            for (i, m) in o.matrices.iter().enumerate() {
                let scaled = from_fn(STATES, STATES, |a, b| m[(a, b)] * bound(i));
                let kept = judged(&scaled, 0.0, energy, &width);
                let leg = from_fn(STATES, STATES, |a, b| if kept[(a, b)] == C64::ZERO { C64::ZERO } else { m[(a, b)] });
                if nonzero(&leg) {
                    hamiltonian.push(Leg { matrix: leg, coef: Coef::Outside { form: k, i }, key: zero_key.clone(), frequency: 0.0, axis: 0, fast: [0, 0] });
                }
            }
            other.push(k);
        }
        // The channels: the physical reduced emission (its zeros by the emission's rule), then the tweezer's.
        let emission = judged_emission(&atom.emission);
        let mut channels = Vec::new();
        for axis in 0..3 {
            let l = from_fn(STATES, STATES, |g, e| if emission[axis][(g, e)] == C64::ZERO { C64::ZERO } else { atom.reduced_emission[axis][(g, e)] });
            if nonzero(&l) {
                channels.push(Leg { matrix: l, coef: Coef::One, key: zero_key.clone(), frequency: 0.0, axis, fast: [0, 0] });
            }
        }
        let co_key = padded(&unit.co_key, coordinates);
        let co_frequency = scene.frequency(&unit.co_key);
        for axis in 0..3 {
            if nonzero(&unit.channels[axis]) {
                channels.push(Leg { matrix: unit.channels[axis].clone(), coef: Coef::Tweezer, key: co_key.clone(), frequency: co_frequency, axis, fast: [0, 0] });
            }
        }
        for l in hamiltonian.iter_mut().chain(channels.iter_mut()) {
            l.fast = frame.fast(&l.key);
        }
        (Legs { families, hamiltonian, channels, forms: other, tw, coordinates, bounds, tw_wave: beams[tw].wave_number, focus }, work)
    }
}

impl Legs {
    /// A coefficient's largest modulus over the reach (every |a| ≤ 1, s ≤ 1).
    pub(crate) fn largest(&self, c: Coef) -> f64 {
        match c {
            Coef::One | Coef::Intensity | Coef::Tweezer => 1.0,
            Coef::Field { family, q } | Coef::FieldConj { family, q } => self.families[family].largest[q],
            Coef::Outside { form, i } => self.bounds[form][i],
        }
    }

    /// The bound of the wave number a coefficient's photon carries (rad/µm): its family's largest, the tweezer's, none
    /// for the static ones.
    pub(crate) fn wave_bound(&self, c: Coef) -> f64 {
        match c {
            Coef::Field { family, .. } | Coef::FieldConj { family, .. } => self.families[family].wave,
            Coef::Tweezer => self.tw_wave,
            _ => 0.0,
        }
    }
}

impl Legs {
    /// ΔG at a point (32 × 32, rad/µs): Σ over the other forms' legs of (x_i(r) − x_i(0))·O_i, what the affine
    /// generator leaves out (`fold/plan.rs`). Work: 32² `COMPLEX` per leg.
    pub(crate) fn delta_g(&self, point: &Point) -> (Mat, Work) {
        let mut out = zeros(STATES, STATES);
        let mut work = Work::default();
        for l in &self.hamiltonian {
            if let Coef::Outside { form, i } = l.coef {
                let d = point.outside[form].0[i] - self.focus[form][i];
                if d != 0.0 {
                    work += out.add_scaled(C64::real(d), &l.matrix);
                }
            }
        }
        (out, work)
    }

    /// ∂_i ΔG at a point (32 × 32 each, rad/µs/µm): Σ over the other forms' legs of ∂_i x_i(r)·O_i. Work: 32²
    /// `COMPLEX` per leg and axis.
    pub(crate) fn delta_g_gradient(&self, point: &Point) -> ([Mat; 3], Work) {
        let mut out: [Mat; 3] = std::array::from_fn(|_| zeros(STATES, STATES));
        let mut work = Work::default();
        for l in &self.hamiltonian {
            if let Coef::Outside { form, i } = l.coef {
                for (a, o) in out.iter_mut().enumerate() {
                    let d = point.outside[form].1[a][i];
                    if d != 0.0 {
                        work += o.add_scaled(C64::real(d), &l.matrix);
                    }
                }
            }
        }
        (out, work)
    }
}

/// The coefficients at one point (r, κ, t) (`Tabled::Point`).
#[derive(Clone, Debug)]
pub(crate) struct Point {
    pub r: Vec3,
    pub kappa: Vec3,
    pub t: f64,
    /// s and ∇s.
    pub s: f64,
    pub ds: [f64; 3],
    /// a_tw and ∇a_tw.
    pub a_tw: C64,
    pub da_tw: [C64; 3],
    /// Per family, per member: (a_m E_m (per q), ∇(a_m E_m) per axis and q, w_m).
    pub members: Vec<Vec<([C64; 3], [[C64; 3]; 3], f64)>>,
    /// Per outside form (all of the scene's, the tweezer's unused): x_i and ∇x_i.
    pub outside: Vec<([f64; 9], [[f64; 9]; 3])>,
    /// max_m |w_m| over the families (rad/µs).
    pub largest_offset: f64,
    /// The tweezer's Doppler shifts of its co-rotating key (for the photon frequencies).
    pub w_tw: f64,
}

impl Point {
    /// The point's coefficients (`Tabled::point`). Work: every beam's amplitude, every other form's field, counted.
    pub(crate) fn of(scene: &Scene, legs: &Legs, r: &Vec3, kappa: &Vec3, t: f64) -> Result<(Point, Work), String> {
        if !(r.iter().chain(kappa.iter()).all(|x| x.is_finite()) && t.is_finite()) {
            return Err("a node at a point that is not finite".into());
        }
        let mut work = Work::default();
        let beams = scene.light().field.beams();
        let (tw_amp, w) = beams[legs.tw].amplitude(r);
        work += w;
        let a_tw = tw_amp.a;
        let s = a_tw.re * a_tw.re + a_tw.im * a_tw.im;
        let ds: [f64; 3] = std::array::from_fn(|i| 2.0 * (a_tw.conj() * tw_amp.gradient[i]).re);
        let mut members = Vec::with_capacity(legs.families.len());
        let mut largest_offset = 0.0_f64;
        for f in &legs.families {
            let mut m = Vec::with_capacity(f.beams.len());
            for (k, &l) in f.beams.iter().enumerate() {
                let (amp, w) = beams[l].amplitude(r);
                work += w;
                let e = f.fields[k];
                let ae: [C64; 3] = std::array::from_fn(|q| amp.a * e[q]);
                let dae: [[C64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|q| amp.gradient[i] * e[q]));
                let doppler = scene.doppler(&f.keys[k], kappa);
                largest_offset = largest_offset.max(doppler.abs());
                work += Work(12.0 * COMPLEX);
                m.push((ae, dae, doppler));
            }
            members.push(m);
        }
        let mut outside = vec![([0.0; 9], [[0.0; 9]; 3]); scene.outside_forms().len()];
        for &k in &legs.forms {
            let (fv, w) = scene.light().field.at(k, r);
            work += w;
            outside[k] = field_coordinates(&fv.e, &fv.gradient);
            work += Work(36.0 * COMPLEX);
        }
        let co_generators: Vec<i32> = (0..scene.generators()).map(|g| (g == legs.tw) as i32).collect();
        let w_tw = scene.doppler(&co_generators, kappa);
        Ok((Point { r: *r, kappa: *kappa, t, s, ds, a_tw, da_tw: tw_amp.gradient, members, outside, largest_offset, w_tw }, work))
    }

    /// A leg's coefficient of order J and its gradient. Work: 4·`COMPLEX` per family member, counted by the caller.
    pub(crate) fn coef(&self, coef: Coef, j: usize) -> (C64, [C64; 3]) {
        let zero = (C64::ZERO, [C64::ZERO; 3]);
        match coef {
            Coef::One => if j == 0 { (C64::ONE, [C64::ZERO; 3]) } else { zero },
            Coef::Intensity => if j == 0 { (C64::real(self.s), self.ds.map(C64::real)) } else { zero },
            Coef::Tweezer => if j == 0 { (self.a_tw, self.da_tw) } else { zero },
            Coef::Outside { form, i } => {
                if j == 0 {
                    let (x, dx) = &self.outside[form];
                    (C64::real(x[i]), std::array::from_fn(|a| C64::real(dx[a][i])))
                } else {
                    zero
                }
            }
            Coef::Field { family, q } | Coef::FieldConj { family, q } => {
                let conj = matches!(coef, Coef::FieldConj { .. });
                let mut v = C64::ZERO;
                let mut d = [C64::ZERO; 3];
                for (ae, dae, w) in &self.members[family] {
                    let shift = if conj { -w } else { *w };
                    let power = shift.powi(j as i32);
                    let (x, dx) = if conj { (ae[q].conj(), dae.map(|g| g[q].conj())) } else { (ae[q], dae.map(|g| g[q])) };
                    v += x * power;
                    for i in 0..3 {
                        d[i] += dx[i] * power;
                    }
                }
                (v, d)
            }
        }
    }
}

/// The zero matrix of the reference's size (32 × 32).
pub(crate) fn reference_zeros() -> Mat {
    zeros(STATES, STATES)
}

/// Whether a state of the basis is a ground state.
pub(crate) fn is_ground(s: usize) -> bool {
    s < GROUND
}
