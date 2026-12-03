//! The fold's side of the strict bounds (`13_node.md` §2.2, §3): ΔG and its gradient on a piece (`residual`), the
//! reach's per-column data (`reach_columns`), and the resolvent's moduli the unit fold's zero scales read.
//!
//! - **ΔG**: what the s axis leaves out of a folded block's generator -- every other frequency's outside form,
//!   x_i(E_ω(r)) − x_i(E_ω(0)) with |x_i| at most its largest (`Legs::bounds`), so ‖ΔG‖ ≤ Σ 2·x̄_i·‖O_i,BB‖, and the
//!   tweezer pair's Doppler dependence, ≤ `Unit::doppler_slope`·w_tw,max(s_hi), w_tw,max(s) = (ħ/m)(|k_tw|·κ_esc·√s
//!   + |k_tw|²/2). The gradient side: |∇x_i| ≤ 2·x̄_i·g_ω, g_ω the largest |∇a|/|a| bound of the frequency's beams,
//!   k + 2/w₀ + 2/z_R for a Gaussian beam, k for a plane wave.
//! - **Reach columns**: one per (block, right leg, column), in the lift runs' order -- the fold's amplitude order.

use motion_core::larger;
use super::dense::moduli;
use super::legs::Coef;
use super::plan::Output;
use super::Rs;
use crate::tables::ReachColumn;
use motion_core::{Work, C64, DIVISION};


impl Rs {
    /// The coefficient's largest modulus over the reach (`Legs::largest`).
    pub(crate) fn largest_coef(&self, c: Coef) -> f64 {
        self.legs.largest(c)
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
                    let k = self.legs.families[family].beams.iter().map(|&l| beams[l].wave_number).fold(0.0, larger);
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
                    energy_slope: plan.slope[col],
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

/// |R(z)| elementwise, R = V·diag(ρ)·W (d × d row-major). Work: d³ `COMPLEX` + d² `DIVISION`.
pub(crate) fn resolvent_moduli(right: &motion_core::Mat, left: &motion_core::Mat, rho: &[C64]) -> (Vec<f64>, Work) {
    let d = rho.len();
    let mut r = vec![C64::ZERO; d * d];
    for i in 0..d {
        for k in 0..d {
            // A component the row's state is not in contributes nothing (`dense::times`).
            if right[(i, k)] == C64::ZERO {
                continue;
            }
            let vik = right[(i, k)] * rho[k];
            for j in 0..d {
                if left[(k, j)] != C64::ZERO {
                    r[i * d + j] += vik * left[(k, j)];
                }
            }
        }
    }
    let m = moduli(&motion_core::Mat { rows: d, cols: d, data: r });
    (m, Work(4.0 * (d * d * d) as f64 + DIVISION * (d * d) as f64))
}
