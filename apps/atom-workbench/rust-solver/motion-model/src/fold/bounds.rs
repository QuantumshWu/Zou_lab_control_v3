//! The fold's side of the strict bounds (`13_node.md` §2.2, §3): ΔG and its gradient on a piece (`residual`), the
//! reach's per-column data (`reach_columns`), and the scales of the structure's output-side zero judgement
//! (`zero_scales`, `12_structure_fold.md` §2).
//!
//! - **ΔG**: what the s axis leaves out of a folded block's generator -- every other frequency's outside form,
//!   x_i(E_ω(r)) − x_i(E_ω(0)) with |x_i| at most its largest (`Legs::bounds`), so ‖ΔG‖ ≤ Σ 2·x̄_i·‖O_i,BB‖, and the
//!   tweezer pair's Doppler dependence, ≤ `Unit::doppler_slope`·w_tw,max(s_hi), w_tw,max(s) = (ħ/m)(|k_tw|·κ_esc·√s
//!   + |k_tw|²/2). The gradient side: |∇x_i| ≤ 2·x̄_i·g_ω, g_ω the largest |∇a|/|a| bound of the frequency's beams,
//!   k + 2/w₀ + 2/z_R for a Gaussian beam, k for a plane wave.
//! - **Reach columns**: one per (block, right leg, column), in the lift runs' order -- the fold's amplitude order.

use super::dense::moduli;
use super::legs::Coef;
use super::plan::Output;
use super::Rs;
use crate::tables::{ReachColumn, Residual};
use motion_atom::Beam;
use motion_core::{Work, C64, DIVISION};

/// The largest |∇a|/|a| of a beam on the whole space: k for a plane wave, k + 2/w₀ + 2/z_R for a Gaussian beam
/// (module documentation).
pub(crate) fn gradient_bound(beam: &Beam) -> f64 {
    match beam.waist {
        None => beam.wave_number,
        Some(w0) => {
            let zr = 0.5 * beam.wave_number * w0 * w0;
            beam.wave_number + 2.0 / w0 + 2.0 / zr
        }
    }
}

impl Rs {
    /// The coefficient's largest modulus over the reach (`Legs::largest`).
    pub(crate) fn largest_coef(&self, c: Coef) -> f64 {
        self.legs.largest(c)
    }

    /// The ΔG bounds on [s_lo, s_hi] (`Tabled::residual`; module documentation). Work: per block and form term one
    /// 2-norm bound, counted.
    pub(crate) fn residual_bounds(&self, _s_lo: f64, s_hi: f64) -> (Residual, Work) {
        let mut work = Work::default();
        let beams = self.tweezer.scene.light().field.beams();
        let hm = self.tweezer.scene.hbar_over_mass();
        let ktw = beams[self.legs.tw].wave_number;
        let w_max = hm * (ktw * self.kappa_escape * s_hi.max(0.0).sqrt() + 0.5 * ktw * ktw);
        let forms = self.tweezer.scene.outside_forms();
        let mut delta_g = 0.0_f64;
        let mut gradient = 0.0_f64;
        for blk in &self.plan.blocks {
            let mut dg = self.tweezer.unit.doppler_slope * w_max;
            let mut gg = 0.0;
            for &k in &self.legs.forms {
                let g_omega = beams.iter().filter(|b| b.frequency_index == forms[k].frequency_index).map(gradient_bound).fold(0.0, f64::max);
                for (i, m) in forms[k].matrices.iter().enumerate() {
                    let (sub, _) = super::dense::sub(m, &blk.states, &blk.states);
                    let (norm, w) = sub.norm2_bound();
                    work += w;
                    dg += 2.0 * self.legs.bounds[k][i] * norm;
                    gg += 2.0 * self.legs.bounds[k][i] * g_omega * norm;
                }
            }
            delta_g = delta_g.max(dg);
            gradient = gradient.max(gg);
        }
        (Residual { delta_g, gradient }, work)
    }

    /// Every folded block column's reach data and the amplitude order's length (`Tabled::reach_columns`).
    pub(crate) fn columns_of_reach(&self) -> (Vec<ReachColumn>, usize) {
        let plan = &self.plan;
        let beams = self.tweezer.scene.light().field.beams();
        let hm = self.tweezer.scene.hbar_over_mass();
        let forms = self.tweezer.scene.outside_forms();
        let mut out = Vec::new();
        let mut offset = 0;
        for run in plan.runs.iter().filter(|r| r.output == Output::Lift) {
            let blk = &plan.blocks[run.block];
            let d = blk.states.len();
            let r = &self.legs.hamiltonian[run.right];
            // The column's bond wave vector: the largest over the family's members.
            let (k_abs, k_sq) = match r.coef {
                Coef::Field { family, .. } | Coef::FieldConj { family, .. } => {
                    let k = self.legs.families[family].beams.iter().map(|&l| beams[l].wave_number).fold(0.0, f64::max);
                    (k, k * k)
                }
                _ => (0.0, 0.0),
            };
            let coef = self.largest_coef(r.coef);
            // Σ_k c̄_k|G_k| over the block and Σ_k c̄_k|g_ak|: the other frequencies' outside forms.
            let mut wobble = vec![0.0; d * d];
            for &k in &self.legs.forms {
                for (i, m) in forms[k].matrices.iter().enumerate() {
                    let c = self.legs.bounds[k][i];
                    for (x, &sx) in blk.states.iter().enumerate() {
                        for (y, &sy) in blk.states.iter().enumerate() {
                            wobble[x * d + y] += c * m[(sx, sy)].abs();
                        }
                    }
                }
            }
            for &a in &run.columns {
                let col = plan.kept[a];
                let mut drift = 0.5 * hm * k_sq;
                for &k in &self.legs.forms {
                    for (i, m) in forms[k].matrices.iter().enumerate() {
                        drift += self.legs.bounds[k][i] * m[(col, col)].abs();
                    }
                }
                let coupling: Vec<f64> = blk.states.iter().map(|&x| r.matrix[(x, col)].abs() * coef).collect();
                out.push(ReachColumn {
                    block: run.block,
                    offset,
                    z: plan.energy[col] + r.frequency,
                    energy_slope: 0.0,
                    doppler: hm * k_abs,
                    drift,
                    wobble: wobble.clone(),
                    coupling,
                });
                offset += d;
            }
        }
        (out, offset)
    }
}

/// The output-side zero scale of a segment's outputs at s (`12_structure_fold.md` §2): per output (row, column)
/// Σ_{i,j} |ℓ_bi|·|R_ij(z_a)|·|r_ja|, the moduli of the terms its fixed matrix sums, R = V·diag(ρ)·W made explicit.
/// Work: per column d³ `COMPLEX`, counted.
pub(crate) fn zero_scales(left: &[f64], rows: usize, d: usize, resolvent_moduli: &[Vec<f64>], right: &[Vec<f64>]) -> (Vec<f64>, Work) {
    let cols = right.len();
    let mut out = vec![0.0; rows * cols];
    for (c, (rm, rv)) in resolvent_moduli.iter().zip(right).enumerate() {
        // y = |R|·|r| (d), then |ℓ|·y.
        let y: Vec<f64> = (0..d).map(|i| (0..d).map(|j| rm[i * d + j] * rv[j]).sum()).collect();
        for b in 0..rows {
            out[b * cols + c] = (0..d).map(|i| left[b * d + i] * y[i]).sum();
        }
    }
    (out, Work((2 * d * d * cols + rows * d * cols) as f64))
}

/// |R(z)| elementwise, R = V·diag(ρ)·W (d × d row-major). Work: d³ `COMPLEX` + d² `DIVISION`.
pub(crate) fn resolvent_moduli(right: &motion_core::Mat, left: &motion_core::Mat, rho: &[C64]) -> (Vec<f64>, Work) {
    let d = rho.len();
    let mut r = vec![C64::ZERO; d * d];
    for i in 0..d {
        for k in 0..d {
            let vik = right[(i, k)] * rho[k];
            for j in 0..d {
                r[i * d + j] += vik * left[(k, j)];
            }
        }
    }
    let m = moduli(&motion_core::Mat { rows: d, cols: d, data: r });
    (m, Work(4.0 * (d * d * d) as f64 + DIVISION * (d * d) as f64))
}
