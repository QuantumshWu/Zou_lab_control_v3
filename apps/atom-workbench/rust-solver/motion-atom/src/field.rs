//! The light field (spec `11_atom_scene.md` §3; owner of "光束振幅及其导数、每频率的场、光镊强度 s",
//! `20_ownership.md` §1).
//!
//! - A plane wave a = e^{ikζ}.
//! - A paraxial Gaussian beam focused at the origin: a = e^{ikζ}·exp(−ρ²/(w₀²q))/q, q = 1 + iζ/z_R, z_R = k·w₀²/2,
//!   ζ = n·r, ρ² = |r|² − ζ².
//! - The log gradient g = ∇ln a = ik·n − 2t/(w₀²q) + (i/z_R)(ρ²/(w₀²q²) − 1/q)·n, t = r − ζn, finite where a
//!   underflows; ∇a = a·g; ∇∇a = a·(g gᵀ + ∇g), ∇g = −2(1 − nnᵀ)/(w₀²q) + 2i(ntᵀ + tnᵀ)/(z_R w₀² q²)
//!   − (1/q² − 2ρ²/(w₀²q³))·nnᵀ/z_R².
//! - |a| ≤ 1 everywhere, brightest at the focus.
//! - One coherent field per frequency: E_ω(r) = Σ_{l∈ω} a_l(r)·E_l, the beams of one frequency added with the phases
//!   the request gives.
//! - The trap region: outside it every beam of the trap light is below `REGION_INTENSITY` of its focus value; for the
//!   trap centre's descent alone (§4.3).

use crate::request::{Beam, Request};
use motion_core::units::REGION_INTENSITY;
use motion_core::{Vec3, Work, COMPLEX, C64, DIVISION, ELEMENTARY};

/// A beam's amplitude relative to its focus value and its derivatives at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Amplitude {
    /// a(r), dimensionless, |a| ≤ 1.
    pub a: C64,
    /// ∇a (1/µm) on the lab axes.
    pub gradient: [C64; 3],
    /// ∇∇a (1/µm²), `[i][j]` = ∂_i∂_j a, symmetric.
    pub hessian: [[C64; 3]; 3],
}

/// One frequency's field and its gradient at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldValue {
    /// E_q (V/m), q = −1, 0, +1.
    pub e: [C64; 3],
    /// ∂_i E_q (V/m/µm), `[i][q]`, i the lab axis.
    pub gradient: [[C64; 3]; 3],
}

/// The coherent fields, one per distinct frequency of the beams.
#[derive(Clone, Debug)]
pub struct Field {
    /// The beams, as the request gives them.
    beams: Vec<Beam>,
    /// Per frequency (in the order of the request's outside forms) its integer coordinates and its beams.
    frequencies: Vec<(Vec<i32>, Vec<usize>)>,
}

/// The light as the node tables see it: the fields and the tweezer (skeleton-added type; the spec names
/// `Light::intensity_share`, `11_atom_scene.md` §3).
#[derive(Clone, Debug)]
pub struct Light {
    pub field: Field,
    /// The tweezer, an index into the beams.
    pub trap_beam: usize,
}

/// n·a for two lab vectors.
fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Beam {
    /// The beam's unit direction n.
    pub(crate) fn unit_direction(&self) -> Vec3 {
        let length = dot(&self.direction, &self.direction).sqrt();
        self.direction.map(|x| x / length)
    }

    /// The beam's wave vector k·n (rad/µm).
    pub(crate) fn wave_vector(&self) -> Vec3 {
        self.unit_direction().map(|x| x * self.wave_number)
    }

    /// The beam's amplitude a(r), ∇a and ∇∇a at r (µm) (spec §3). Owner: "光束振幅及其导数". Precondition: r
    /// finite. Guarantee: |a| ≤ 1; the log gradient finite where a underflows (∇a = a·g, ∇∇a = a·(g gᵀ + ∇g) with g and
    /// ∇g in closed form); the transverse part t = r − ζn taken directly, so ρ² = |t|² is never a difference of nearly
    /// equal numbers. Work: a few `COMPLEX`, one `DIVISION` for 1/q and two `ELEMENTARY` (the phase and the Gaussian).
    pub fn amplitude(&self, r: &Vec3) -> (Amplitude, Work) {
        let (k, n) = (self.wave_number, self.unit_direction());
        let zeta = dot(r, &n);
        let wave = C64::cis(k * zeta);
        let ik = C64::new(0.0, k);
        let mut work = 3.0 * DIVISION + 12.0 + ELEMENTARY;
        let (value, g, dg): (C64, [C64; 3], [[C64; 3]; 3]) = match self.waist {
            None => (wave, n.map(|x| ik * x), [[C64::ZERO; 3]; 3]),
            Some(w) => {
                let (w2, rayleigh) = (w * w, k * w * w / 2.0);
                let inverse = C64::ONE / C64::new(1.0, zeta / rayleigh);
                let t: Vec3 = std::array::from_fn(|j| r[j] - zeta * n[j]);
                let rho2 = dot(&t, &t);
                let value = wave * (inverse * (-rho2 / w2)).exp() * inverse;
                let across = inverse * (-2.0 / w2);
                let inverse2 = inverse * inverse;
                // g = (ik + (i/z_R)(ρ²/(w²q²) − 1/q)) n − (2/(w²q)) t.
                let along = ik + C64::I * (inverse2 * (rho2 / w2) - inverse) * (1.0 / rayleigh);
                let g = std::array::from_fn(|j| along * n[j] + across * t[j]);
                // ∇g = c₁(1 − nnᵀ) + c₂(ntᵀ + tnᵀ) + c₃ nnᵀ.
                let c1 = across;
                let c2 = C64::I * inverse2 * (2.0 / (rayleigh * w2));
                let c3 = (inverse2 * inverse * (2.0 * rho2 / w2) - inverse2) * (1.0 / (rayleigh * rayleigh));
                let dg = std::array::from_fn(|p| {
                    std::array::from_fn(|q| {
                        let unit = if p == q { 1.0 } else { 0.0 };
                        c1 * (unit - n[p] * n[q]) + c2 * (n[p] * t[q] + t[p] * n[q]) + c3 * (n[p] * n[q])
                    })
                });
                work += DIVISION + ELEMENTARY + 2.0 * ELEMENTARY + 40.0 * COMPLEX;
                (value, g, dg)
            }
        };
        work += 3.0 * COMPLEX + 9.0 * 2.0 * COMPLEX;
        let amplitude = Amplitude {
            a: value,
            gradient: g.map(|x| value * x),
            hessian: std::array::from_fn(|p| std::array::from_fn(|q| value * (g[p] * g[q] + dg[p][q]))),
        };
        (amplitude, Work(work))
    }
}

impl Field {
    /// The fields of a validated request: per outside form (the request's order) its frequency's integer coordinates and
    /// the beams of it. Precondition: `request.validate()` holds (one form per frequency of the beams). Work: none
    /// counted (set-up).
    pub fn of(request: &Request) -> Field {
        let frequencies = request
            .outside_forms
            .iter()
            .map(|f| (f.frequency_index.clone(), (0..request.beams.len()).filter(|&l| request.beams[l].frequency_index == f.frequency_index).collect()))
            .collect();
        Field { beams: request.beams.clone(), frequencies }
    }

    /// E_ω(r) and ∇E_ω(r) of frequency `omega` (an index into the frequencies, the outside forms' order) (spec §3).
    /// Owner: "每频率的场". Guarantee: the beams of ω added coherently with the request's phases, E_ω(r) =
    /// Σ_{l∈ω} a_l(r)·E_l, ∂_i E_ω = Σ_l ∂_i a_l·E_l. Work: per beam `Beam::amplitude` plus 12 `COMPLEX`.
    pub fn at(&self, omega: usize, r: &Vec3) -> (FieldValue, Work) {
        let mut value = FieldValue { e: [C64::ZERO; 3], gradient: [[C64::ZERO; 3]; 3] };
        let mut work = Work(0.0);
        for &l in &self.frequencies[omega].1 {
            let (a, w) = self.beams[l].amplitude(r);
            work += w + Work(12.0 * COMPLEX);
            let e = &self.beams[l].field;
            for q in 0..3 {
                value.e[q] += a.a * e[q];
                for i in 0..3 {
                    value.gradient[i][q] += a.gradient[i] * e[q];
                }
            }
        }
        (value, work)
    }

    /// The beams, as the request gives them, in its order: every beam's geometry (direction, wave number, waist) and
    /// focus field E_l, for the folds that read each beam's a_l, ∇a_l and the tweezer's focus field.
    pub fn beams(&self) -> &[Beam] {
        &self.beams
    }

    /// The number of distinct frequencies.
    pub fn frequencies(&self) -> usize {
        self.frequencies.len()
    }

    /// The beams of frequency `omega` (indices into `beams`), and its integer coordinates.
    pub(crate) fn frequency(&self, omega: usize) -> (&[i32], &[usize]) {
        (&self.frequencies[omega].0, &self.frequencies[omega].1)
    }
}

impl Light {
    /// The tweezer's intensity share s = |a_tw(r)|² ∈ [0, 1], the node tables' axis (spec §3). Owner: "光镊强度 s".
    /// Guarantee: s ∈ [0, 1], 1 at the focus. Work: `Beam::amplitude` + 3.
    pub fn intensity_share(&self, r: &Vec3) -> (f64, Work) {
        let (a, work) = self.field.beams[self.trap_beam].amplitude(r);
        (a.a.norm_sqr(), work + Work(3.0))
    }

    /// Whether r lies in the trap region: some beam of the trap light at or above `REGION_INTENSITY` of its focus
    /// value (spec §3; the trap centre's descent alone). The trap light is the tweezer, the one beam of its frequency
    /// (`Request::validate`): a probe or a cooling beam given by its waist is focused on the millimetre scale, and a
    /// region by its intensity would reach metres along it. Work: per trap-light beam `Beam::amplitude`.
    pub(crate) fn in_region(&self, r: &Vec3) -> (bool, Work) {
        let tweezer = &self.field.beams[self.trap_beam];
        let mut work = Work(0.0);
        let mut inside = false;
        for b in self.field.beams.iter().filter(|b| b.frequency_index == tweezer.frequency_index) {
            let (a, w) = b.amplitude(r);
            work += w + Work(3.0);
            inside |= a.a.norm_sqr() >= REGION_INTENSITY;
        }
        (inside, work)
    }
}

#[cfg(test)]
mod tests;
