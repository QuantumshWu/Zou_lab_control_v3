//! The trap centre and frequencies (spec `11_atom_scene.md` §4.3; owner of "报告的阱、阱心、阱频" and of the
//! judgement "原子是否被约束", `20_ownership.md` §1–§2).
//!
//! From the focus, the local minimum of V by a trust-region Newton method: a Newton step along the Hessian's
//! upward-curved eigenvectors, downhill along the others by the trust radius; the initial radius 1/max k_l, doubled
//! after a descent, halved otherwise. Stop: the predicted descent within V's summation round-off. A bowl: every
//! curvature at the minimum above round-off on the scale of the light's shortest length. Not a bowl, or a descent
//! leaving the trap region: the request is refused, "光镊不约束原子". Lab-axis frequencies ω_a² = (ħ/m)·∂²V/∂x_a²;
//! with oblique principal axes, the principal frequencies' root mean square weighted by the direction cosines squared.
//!
//! One function in three uses: each initial component's prepared well (the trap light alone), the reported trap (the
//! reference state's smooth light shift under all light), and a step's reference potential V_ref (`14_step.md` §1).
//! The caller passes the potential, so the one search serves all three.

use motion_core::larger;
use super::{Quadratic, Scene};
use crate::request::GROUND;
use motion_core::units::rounding;
use motion_core::{eigh, Mat, Mat3, Vec3, Work, C64};

/// A trap: its centre, curvature and lab-axis frequencies (spec §4.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trap {
    /// The minimum (µm from the focus).
    pub centre: Vec3,
    /// ∇∇V at the centre (rad/µs/µm², row-major, symmetric).
    pub hessian: Mat3,
    /// ω_a on the lab axes x, y, z (rad/µs).
    pub frequencies: Vec3,
}

impl Scene {
    /// The trap of the potential `v` (r ↦ its second-order expansion and the work of computing it) (spec §4.3).
    /// Owner: "阱心与阱频"; judgement "原子是否被约束". Precondition: `v` a smooth potential of the scene's light.
    /// Guarantee: Ok only for a bowl inside the trap region; else the refusal "光镊不约束原子". Work: `v`'s per
    /// iteration plus a 3 × 3 symmetric eigen-decomposition per iteration.
    ///
    /// The rounding of V's sum is γ_n·|V| with n = GROUND + 2 terms: a mixed state's potential is the population-weighted
    /// sum of the ground states' wells, each the intensity times its coefficient (`Scene::trap_potential`); the light's
    /// shortest length is 1/max k_l over every beam. A focus that is a bowl's bottom is the centre as it stands, bit for
    /// bit; the focus is never taken in place of a minimum not found.
    pub fn trap(&self, v: &dyn Fn(&Vec3) -> (Quadratic, Work)) -> Result<(Trap, Work), String> {
        let not_a_number = |r: Vec3| format!("光镊的势能在 {r:?} µm 处不是数（模型的缺陷）");
        let length = 1.0 / self.light.field.beams().iter().map(|b| b.wave_number).fold(0.0, larger);
        let noise = |q: &Quadratic| rounding(GROUND + 2) * q.value.abs();
        let mut work = Work(0.0);
        let mut r = [0.0; 3];
        let (mut here, w) = v(&r);
        work += w;
        if here.value.is_nan() {
            return Err(not_a_number(r));
        }
        let mut radius = length;
        loop {
            let hessian = Mat { rows: 3, cols: 3, data: here.hessian.iter().flatten().map(|&x| C64::real(x)).collect() };
            let (eigen, w) = eigh(&hessian).map_err(|_| "光镊的势能的曲率分解不收敛（模型的缺陷）".to_string())?;
            work += w;
            let values: Vec3 = std::array::from_fn(|i| eigen.values[i]);
            let vectors: Mat3 = std::array::from_fn(|i| std::array::from_fn(|a| eigen.vectors[(a, i)].re));
            let along: Vec3 = std::array::from_fn(|i| (0..3).map(|a| vectors[i][a] * here.gradient[a]).sum());
            let floor = noise(&here);
            let bowl = values.iter().all(|&l| l * length * length > floor);
            let steps: Vec3 = std::array::from_fn(|i| {
                if values[i] * length * length > floor {
                    -along[i] / values[i]
                } else if along[i] != 0.0 {
                    -along[i].signum() * radius
                } else if values[i] * length * length < -floor {
                    radius
                } else {
                    0.0
                }
            });
            let size = steps.iter().map(|x| x * x).sum::<f64>().sqrt();
            loop {
                let scale = if size > radius { radius / size } else { 1.0 };
                let gain = -(0..3).map(|i| along[i] * steps[i] * scale + 0.5 * values[i] * (steps[i] * scale).powi(2)).sum::<f64>();
                if !(gain > floor) {
                    if !bowl {
                        return Err("光镊不约束原子：原子的势能从焦点往下走，找不到局部极小".into());
                    }
                    let hm = self.hbar_over_mass;
                    let frequencies = std::array::from_fn(|a| (here.hessian[a][a] * hm).sqrt());
                    return Ok((Trap { centre: r, hessian: here.hessian, frequencies }, work));
                }
                let next: Vec3 = std::array::from_fn(|a| r[a] + (0..3).map(|i| steps[i] * scale * vectors[i][a]).sum::<f64>());
                let (inside, w) = self.light.in_region(&next);
                work += w;
                if !inside {
                    return Err("光镊不约束原子：原子的势能从焦点往下走，一直走出了光镊的范围".into());
                }
                let (there, w) = v(&next);
                work += w;
                // A value that is not a number would read as no fall, and the descent would end beside it on a number.
                if there.value.is_nan() {
                    return Err(not_a_number(next));
                }
                if there.value < here.value {
                    r = next;
                    here = there;
                    if scale < 1.0 {
                        radius *= 2.0;
                    }
                    break;
                }
                radius = radius.min(size) * 0.5;
            }
        }
    }
}

#[cfg(test)]
mod tests;
