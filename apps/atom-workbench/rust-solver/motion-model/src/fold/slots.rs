//! The beat slots (spec `12_structure_fold.md` §4; the crate's convention, `node.rs`): a slow element b ← a of a
//! component of key c lies on the beat v = c − θ_b + θ_a; its value is the rest frequency Σ_g v_g·value_g,
//! independent of κ. Slots are told apart by lab frequency: every coordinate is mapped to its lab vector -- a beam's
//! generator to its `frequency_index` on the request's frequency axes (the carrier ν its own axis, the last one), the
//! frame's rate α to its exact rational combination of the generators (`Floquet::alpha`, α = Σ_g p_g·ω_g/d), every
//! lab vector taken times d so that all stay integers -- so the beams of one frequency share a slot. The axes are
//! independent by the request's construction: two beats are one exactly when their lab vectors are equal.

use motion_atom::{Floquet, Scene};
use motion_core::Vec3;

/// Per generator its wave vector k_g (µm⁻¹): a beam's `wave_number` along its unit direction, the carrier's zero.
pub(crate) fn generator_waves(scene: &Scene) -> Vec<Vec3> {
    let beams = scene.light().field.beams();
    let mut out: Vec<Vec3> = beams
        .iter()
        .map(|b| {
            let norm = (b.direction[0].powi(2) + b.direction[1].powi(2) + b.direction[2].powi(2)).sqrt();
            std::array::from_fn(|i| b.wave_number * b.direction[i] / norm)
        })
        .collect();
    out.push([0.0; 3]);
    out
}

/// The wave vector Σ_g v_g·k_g (µm⁻¹) of a vector over the frame's coordinates (the generators, then α): α's own is
/// Σ_h p_h·k_h / d (`Floquet::alpha`). The one implementation of a frame vector's wave: a state's (`Model::state_waves`)
/// and a slot's (`Slots::waves`). Guarantee: exactly zero for the zero vector. Work: none counted (once per model).
pub(crate) fn frame_wave(waves: &[Vec3], alpha: Option<&(Vec<i64>, i64)>, v: &[i64]) -> Vec3 {
    let mut k = [0.0; 3];
    for (g, &c) in v.iter().enumerate() {
        if c == 0 {
            continue;
        }
        if g < waves.len() {
            let w = waves[g];
            for i in 0..3 {
                k[i] += c as f64 * w[i];
            }
        } else if let Some((p, d)) = alpha {
            for (h, &ph) in p.iter().enumerate() {
                let w = waves[h];
                for i in 0..3 {
                    k[i] += c as f64 * ph as f64 * w[i] / *d as f64;
                }
            }
        }
    }
    k
}

/// The slots of one model: per slot its lab vector and value, the rest beat first.
#[derive(Clone, Debug)]
pub(crate) struct Slots {
    /// Per frame coordinate its lab vector.
    lab: Vec<Vec<i32>>,
    /// Per frame coordinate its value (rad/µs).
    values: Vec<f64>,
    /// Per slot its lab vector; slot 0 the zero vector.
    pub keys: Vec<Vec<i32>>,
    /// Per slot its value (rad/µs); slot 0 exactly zero.
    pub values_of: Vec<f64>,
    /// Per generator its wave vector (`generator_waves`) and the frame's α (`Floquet::alpha`): a vector's wave.
    generator_waves: Vec<Vec3>,
    alpha: Option<(Vec<i64>, i64)>,
    /// Per slot the wave vector (`frame_wave`) of the vector that registered it (`Beat::wave`).
    pub waves: Vec<Vec3>,
}

impl Slots {
    /// The lab map of the scene's frame, with the rest slot alone. Precondition: the frame's coordinates are the
    /// generators (one per beam, then the carrier) and α last.
    pub(crate) fn of(scene: &Scene, frame: &Floquet) -> Slots {
        let beams = scene.light().field.beams();
        let axes = beams.first().map_or(1, |b| b.frequency_index.len());
        let width = axes;
        let generators = beams.len() + 1;
        let d = frame.alpha.as_ref().map_or(1, |a| a.1);
        let unit = |g: usize| -> Vec<i64> {
            let mut v = vec![0i64; width];
            if g < beams.len() {
                for (o, &x) in v.iter_mut().zip(&beams[g].frequency_index) {
                    *o = i64::from(x);
                }
            } else {
                v[axes - 1] = 1;
            }
            v
        };
        let mut lab = Vec::with_capacity(frame.values.len());
        for g in 0..frame.values.len() {
            let v: Vec<i64> = if g < generators {
                unit(g).into_iter().map(|x| x * d).collect()
            } else {
                // α's lab vector: Σ_g p_g·lab_g (times d / d).
                let mut v = vec![0i64; width];
                if let Some((p, _)) = &frame.alpha {
                    for (h, &c) in p.iter().enumerate() {
                        if c != 0 {
                            for (o, x) in v.iter_mut().zip(unit(h)) {
                                *o += c * x;
                            }
                        }
                    }
                }
                v
            };
            lab.push(v.into_iter().map(|x| i32::try_from(x).expect("a lab coordinate beyond i32")).collect());
        }
        Slots {
            lab,
            values: frame.values.clone(),
            keys: vec![vec![0; width]],
            values_of: vec![0.0],
            generator_waves: generator_waves(scene),
            alpha: frame.alpha.clone(),
            waves: vec![[0.0; 3]],
        }
    }

    /// The lab vector of a vector over the frame's coordinates.
    pub(crate) fn lab_of(&self, v: &[i64]) -> Vec<i32> {
        let mut out = vec![0i64; self.keys[0].len()];
        for (g, &c) in v.iter().enumerate() {
            if c != 0 {
                for (o, &l) in out.iter_mut().zip(&self.lab[g]) {
                    *o += c * i64::from(l);
                }
            }
        }
        out.into_iter().map(|x| i32::try_from(x).expect("a beat's lab coordinate beyond i32")).collect()
    }

    /// The rest value Σ_g v_g·value_g of a vector over the coordinates; exactly zero for the zero vector.
    pub(crate) fn value_of(&self, v: &[i64]) -> f64 {
        v.iter().zip(&self.values).filter(|(c, _)| **c != 0).map(|(&c, &x)| c as f64 * x).sum()
    }

    /// v = key − θ_b + θ_a over the frame's coordinates (the key over the generators, α zero).
    pub(crate) fn beat(key: &[i32], theta_b: &[i64], theta_a: &[i64]) -> Vec<i64> {
        theta_b.iter().zip(theta_a).enumerate().map(|(g, (b, a))| i64::from(key.get(g).copied().unwrap_or(0)) - b + a).collect()
    }

    /// The slot of the element b ← a of key `key`, registered if new.
    pub(crate) fn slot(&mut self, key: &[i32], theta_b: &[i64], theta_a: &[i64]) -> usize {
        let v = Slots::beat(key, theta_b, theta_a);
        self.slot_of_vector(&v)
    }

    /// The slot of a vector over the frame's coordinates, registered if new.
    pub(crate) fn slot_of_vector(&mut self, v: &[i64]) -> usize {
        let lab = self.lab_of(v);
        match self.find(&lab) {
            Some(s) => s,
            None => {
                let value = self.value_of(v);
                self.keys.push(lab);
                self.values_of.push(value);
                self.waves.push(frame_wave(&self.generator_waves, self.alpha.as_ref(), v));
                self.keys.len() - 1
            }
        }
    }

    /// The slot of a lab vector, if registered.
    pub(crate) fn find(&self, lab: &[i32]) -> Option<usize> {
        self.keys.iter().position(|k| k == lab)
    }

    /// The slot of the beat Ω_right − Ω_left (a channel's decay product), registered where new with the difference of
    /// the two slots' values and waves.
    pub(crate) fn slot_of_difference(&mut self, left: usize, right: usize) -> usize {
        let lab: Vec<i32> = self.keys[right].iter().zip(&self.keys[left]).map(|(r, l)| r - l).collect();
        match self.find(&lab) {
            Some(s) => s,
            None => {
                let value = self.values_of[right] - self.values_of[left];
                let wave = std::array::from_fn(|i| self.waves[right][i] - self.waves[left][i]);
                self.keys.push(lab);
                self.values_of.push(value);
                self.waves.push(wave);
                self.keys.len() - 1
            }
        }
    }

    /// The slot of the beat Ω_k − Ω_k′ (a decay product's, `Node::set_decay`), if registered.
    pub(crate) fn difference(&self, left: usize, right: usize) -> Option<usize> {
        let lab: Vec<i32> = self.keys[right].iter().zip(&self.keys[left]).map(|(r, l)| r - l).collect();
        self.find(&lab)
    }

    /// The slot of the opposite beat −Ω_k, if registered.
    pub(crate) fn opposite(&self, k: usize) -> Option<usize> {
        let lab: Vec<i32> = self.keys[k].iter().map(|x| -x).collect();
        self.find(&lab)
    }

}
