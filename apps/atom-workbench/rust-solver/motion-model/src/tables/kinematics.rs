//! The reach's kinematic part `Kinematics` (spec `13_node.md` §3.5; `12_structure_fold.md` §0 B2): what the reach
//! bounds of the motion alone, before any block is folded, one per solve. δ_max is made here once and read everywhere
//! else (【审阅 12-1】).
//!
//! - κ_esc, the escape energy's momentum (1/µm);
//! - a bond's Doppler change per unit momentum, (ħ/m)·|Σ_g c_g k_g| (`doppler`);
//! - the coefficients' largest moduli over the reach: coefficient 0 is one, the tweezer's Doppler power j is δ_max^j,
//!   δ_max = (ħ/m)(|k_tw|·κ_esc + |k_tw|²/2) (`coefficient`);
//! - the factors' gradient bounds over the reach (1/µm): a plane wave |k|; a Gaussian beam |k| + √(2/e)/w₀ +
//!   (1 + 1/e)/z_R, z_R = |k|w₀²/2; a product of factors the sum of theirs; the tweezer's intensity 2·g_tw
//!   (`beam_gradient`, `product_gradient`, `intensity_gradient`).

use motion_atom::Scene;
use motion_core::Vec3;

/// The reach's kinematic part (module documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct Kinematics {
    /// κ_esc (1/µm).
    pub kappa_escape: f64,
    /// ħ/m (µm²/µs).
    pub hbar_over_mass: f64,
    /// Per frequency generator its wave vector (rad/µm): one per beam, then the carrier's zero.
    pub waves: Vec<Vec3>,
    /// δ_max (rad/µs).
    pub delta_max: f64,
    /// Per beam its amplitude's gradient bound over the reach (1/µm).
    pub beam_gradients: Vec<f64>,
    /// The tweezer beam (an index into the beams).
    pub tweezer: usize,
}

impl Kinematics {
    /// The kinematic part of the reach of a scene (module documentation). Precondition: κ_esc from the scene's escape
    /// energy. Work: none counted (a few per beam, once per solve).
    pub fn of(scene: &Scene, kappa_escape: f64) -> Kinematics {
        let light = scene.light();
        let beams = light.field.beams();
        let mut waves: Vec<Vec3> = beams
            .iter()
            .map(|b| {
                let norm = (b.direction[0].powi(2) + b.direction[1].powi(2) + b.direction[2].powi(2)).sqrt();
                b.direction.map(|x| b.wave_number * x / norm)
            })
            .collect();
        waves.push([0.0; 3]);
        let e = std::f64::consts::E;
        let beam_gradients = beams
            .iter()
            .map(|b| match b.waist {
                None => b.wave_number,
                Some(w0) => {
                    let z_r = b.wave_number * w0 * w0 / 2.0;
                    b.wave_number + (2.0 / e).sqrt() / w0 + (1.0 + 1.0 / e) / z_r
                }
            })
            .collect();
        let hbar_over_mass = scene.hbar_over_mass();
        let k_tw = beams[light.trap_beam].wave_number;
        let delta_max = hbar_over_mass * (k_tw * kappa_escape + k_tw * k_tw / 2.0);
        Kinematics { kappa_escape, hbar_over_mass, waves, delta_max, beam_gradients, tweezer: light.trap_beam }
    }

    /// A bond's Doppler change per unit momentum, (ħ/m)·|Σ_g c_g k_g| (rad/µs per 1/µm). Precondition: one coordinate
    /// per generator. Work: 4 per generator.
    pub fn doppler(&self, coordinates: &[i32]) -> f64 {
        let mut k = [0.0f64; 3];
        for (c, w) in coordinates.iter().zip(&self.waves) {
            for a in 0..3 {
                k[a] += *c as f64 * w[a];
            }
        }
        self.hbar_over_mass * (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt()
    }

    /// The largest modulus over the reach of the tweezer's Doppler power j: δ_max^j (j = 0 is one).
    pub fn coefficient(&self, j: usize) -> f64 {
        self.delta_max.powi(j as i32)
    }

    /// Beam `l`'s amplitude gradient bound (1/µm).
    pub fn beam_gradient(&self, l: usize) -> f64 {
        self.beam_gradients[l]
    }

    /// The gradient bound of a product of beam amplitudes (each at most one in modulus): the sum of theirs.
    pub fn product_gradient(&self, beams: &[usize]) -> f64 {
        beams.iter().map(|&l| self.beam_gradients[l]).sum()
    }

    /// The tweezer's intensity s = |a_tw|²: 2·g_tw.
    pub fn intensity_gradient(&self) -> f64 {
        2.0 * self.beam_gradients[self.tweezer]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a named scene: one wave per beam plus the carrier's zero; δ_max by its formula; the Doppler change of the
    /// tweezer's own bond is (ħ/m)|k_tw|; a Gaussian beam's gradient bound exceeds its |k|.
    #[test]
    fn kinematics_of_a_scene() {
        let request = motion_atom::testing::scene("tweezer");
        request.validate().unwrap();
        let atom = motion_atom::Atom::of(&request).unwrap().0;
        let scene = Scene::of(&request, &atom).unwrap().0;
        let k = Kinematics::of(&scene, 50.0);
        let beams = scene.light().field.beams();
        assert_eq!(k.waves.len(), beams.len() + 1);
        let k_tw = beams[k.tweezer].wave_number;
        assert!((k.delta_max - scene.hbar_over_mass() * (k_tw * 50.0 + k_tw * k_tw / 2.0)).abs() <= 1e-15 * k.delta_max);
        let mut c = vec![0; k.waves.len()];
        c[k.tweezer] = 1;
        assert!((k.doppler(&c) - scene.hbar_over_mass() * k_tw).abs() <= 1e-12);
        assert!(k.beam_gradient(k.tweezer) > k_tw);
        assert_eq!(k.coefficient(0), 1.0);
        assert_eq!(k.intensity_gradient(), 2.0 * k.beam_gradient(k.tweezer));
    }
}
