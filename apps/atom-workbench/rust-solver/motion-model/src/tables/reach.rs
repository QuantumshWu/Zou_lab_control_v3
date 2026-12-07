//! The reach bound `Plan::reach` (spec `13_node.md` §3; owner of "可达范围界", `20_ownership.md` §1): the one
//! bound on the whole reach in the solver -- the drop tier (`12_structure_fold.md` §3), the split's certificate (§6.1)
//! and the span's residual use it, nothing else.
//!
//! - The reach: intensity s ∈ [0, 1], momentum κ ≤ κ_max(s) = κ_esc·√s, κ_esc the escape energy's momentum.
//! - Boxes in intensity; at each box centre a Neumann series, the change within the box
//!   |Δ| ≤ Σ_σ h_σ|e_aσ − G_σ| + δ_c(s_hi) + Σ_k c̄_k(|g_ak| + |G_k|) (the symbols defined at `ReachColumn`).
//! - Per column, with R_c = A_c⁻¹ at the box's centre and N = E·|R_c|: where every row sum of N is below 1,
//!   |R| ≤ |R_c|·Σ_k N^k elementwise (the Neumann series of (1 + ΔR_c)⁻¹; its spectral radius is below N's row-sum
//!   norm) and the column's amplitude bound is |R_c|·y, y = Σ_k N^k·|X| summed until no entry changes (to round-off).
//! - A box where some column's N is not so is halved while halving can still make it so: N = E·|R_c| with E = h·|e − G_s|
//!   + (δ_c + drift)·1 + wobble, and halving shrinks the first part alone, so the series can converge on a small enough
//!   box only where the part that does not shrink, N₀ = ((δ_c + drift)·1 + wobble)·|R_c|, has every row sum below 1. A
//!   failing box is halved while every failing column's N₀ is so at its centre; where some column's is not (no box,
//!   however small, around that centre bounds it: a true singularity of the series on the reach) or the box cannot be
//!   halved in floating point, the failing columns' bounds on that box are infinite. The boxes are common to all
//!   columns. (Until 12-07 a box was halved only while the largest row sum fell against its parent's: a damped
//!   resonance near the box's centre raises |R_c| on the first halving, so the rule stopped there with infinite bounds
//!   that halving further would have made finite -- pgc1d's box [0, 0.5].)
//! - It gives every folded block amplitude's elementwise upper bound.

use motion_core::larger;
use super::{ReachColumn, Tabled};
use crate::fold::Rs;
use motion_core::{Lu, Mat, Work, C64, DIVISION, MOVED};

/// One intensity box of the reach (spec §3).
#[derive(Clone, Debug, PartialEq)]
pub struct IntensityBox {
    /// [s_lo, s_hi] ⊂ [0, 1].
    pub s_lo: f64,
    pub s_hi: f64,
    /// κ_max(s_hi) = κ_esc·√s_hi (1/µm).
    pub kappa_max: f64,
    /// The folded block amplitudes' elementwise upper bounds on the box, flat in the fold's amplitude order
    /// (`ReachColumn::offset`); infinite where the box holds a true singularity.
    pub amplitude_bounds: Vec<f64>,
}

/// The reach bound (spec §3).
#[derive(Clone, Debug, PartialEq)]
pub struct Reach {
    /// κ_esc (1/µm).
    pub kappa_escape: f64,
    /// Sorted by s_lo, covering [0, 1].
    pub boxes: Vec<IntensityBox>,
}

impl Reach {
    /// The reach bound of the model's fold (spec §3). Owner: "可达范围界". Precondition: κ_esc from the scene's
    /// escape energy. Guarantee: every amplitude bound holds on the whole box at every κ ≤ κ_max(s). Work: per box
    /// the centre's Neumann series and the change bound, counted.
    pub fn of(rs: &Rs, kappa_escape: f64) -> Result<(Reach, Work), String> {
        reach_with(rs, kappa_escape)
    }
}

/// y ← N·y + x from y = x until no entry changes (N d × d row-major, nonnegative, row sums below 1). Work: d² per
/// sweep.
fn neumann_sum(n: &[f64], x: &[f64]) -> (Vec<f64>, Work) {
    let d = x.len();
    let mut out = x.to_vec();
    let mut term = x.to_vec();
    let mut next = vec![0.0; d];
    let mut work = Work(0.0);
    loop {
        for i in 0..d {
            next[i] = (0..d).map(|k| n[i * d + k] * term[k]).sum();
        }
        work += Work((d * d + d) as f64);
        let mut moved = false;
        for (o, t) in out.iter_mut().zip(&next) {
            let before = *o;
            *o += *t;
            moved |= *o != before;
        }
        std::mem::swap(&mut term, &mut next);
        if !moved {
            return (out, work);
        }
    }
}

/// One column on one box: its bounds (d entries) and N's largest row sum, and N₀'s (the part of N halving does not
/// shrink, module documentation); none where A_c is singular (the box holds the singularity: both row sums infinite).
fn column(block: &super::Affine, col: &ReachColumn, s_lo: f64, s_hi: f64, kappa_escape: f64) -> (Option<Vec<f64>>, f64, f64, Work) {
    let d = block.b.rows;
    let (s_c, h) = (0.5 * (s_lo + s_hi), 0.5 * (s_hi - s_lo));
    let z = col.z + col.energy_slope * s_c;
    let mut a = Mat { rows: d, cols: d, data: Vec::with_capacity(d * d) };
    for k in 0..d * d {
        a.data.push(-(block.b.data[k] + block.s.data[k] * s_c));
    }
    for i in 0..d {
        a.data[i * d + i] += C64::real(z);
    }
    let mut work = Work((d * d) as f64 * (2.0 + MOVED) + d as f64);
    let Ok((lu, w)) = Lu::factor(&a) else { return (None, f64::INFINITY, f64::INFINITY, work) };
    work += w;
    let (inverse, w) = lu.inverse();
    work += w;
    let r_abs: Vec<f64> = inverse.data.iter().map(|z| z.abs()).collect();
    work += Work((d * d) as f64 * (DIVISION + 3.0));
    if r_abs.iter().any(|v| !v.is_finite()) {
        return (None, f64::INFINITY, f64::INFINITY, work);
    }
    // E = h·|e_a·1 − G_s| + (δ_c(s_hi) + drift)·1 + wobble.
    let scalar = col.doppler * kappa_escape * s_hi.sqrt() + col.drift;
    let mut e = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut g = -block.s.data[i * d + j];
            if i == j {
                g += C64::real(col.energy_slope);
                e[i * d + j] += scalar;
            }
            e[i * d + j] += h * g.abs() + col.wobble[i * d + j];
        }
    }
    work += Work((d * d) as f64 * (DIVISION + 8.0) + DIVISION);
    // N = E·|R_c|.
    let mut n = vec![0.0; d * d];
    for i in 0..d {
        for k in 0..d {
            let eik = e[i * d + k];
            if eik != 0.0 {
                for j in 0..d {
                    n[i * d + j] += eik * r_abs[k * d + j];
                }
            }
        }
    }
    work += Work((d * d * d) as f64);
    let worst = (0..d).map(|i| n[i * d..(i + 1) * d].iter().sum::<f64>()).fold(0.0, larger);
    if !(worst < 1.0) {
        // N₀'s row sums: (δ_c + drift)·Σ_j |R_c|[i, j] + Σ_k wobble[i, k]·Σ_j |R_c|[k, j].
        let rows: Vec<f64> = (0..d).map(|k| r_abs[k * d..(k + 1) * d].iter().sum::<f64>()).collect();
        let fixed = (0..d).map(|i| scalar * rows[i] + (0..d).map(|k| col.wobble[i * d + k] * rows[k]).sum::<f64>()).fold(0.0, larger);
        work += Work((2 * d * d) as f64);
        return (None, worst, fixed, work);
    }
    let (y, w) = neumann_sum(&n, &col.coupling);
    work += w;
    let bound: Vec<f64> = (0..d).map(|i| (0..d).map(|k| r_abs[i * d + k] * y[k]).sum()).collect();
    work += Work((d * d) as f64);
    (Some(bound), worst, 0.0, work)
}

/// `Reach::of` on the fold's side `t` (module documentation). Work: every box's columns, counted.
pub(crate) fn reach_with<T: Tabled>(t: &T, kappa_escape: f64) -> Result<(Reach, Work), String> {
    let (columns, length) = t.reach_columns();
    boxes_of(t.blocks(), &columns, length, kappa_escape)
}

impl Reach {
    /// B7 (spec §3.5, 12 §0): the reach's boxes and the folded block amplitudes' elementwise bounds, on the kinematic
    /// part, the folded blocks (G₀(s) = B + s·S) and the fold's block columns (`FoldPlan::reach_columns`): per column
    /// its z(s) = z0 + slope·s, δ_c = doppler·κ_esc·√s_hi + recoil, |ΔE| (drift), |ΔG| (wobble), |X| (x). The bounds of
    /// column i lie at Σ_{i′<i} d_{i′} … in `IntensityBox::amplitude_bounds`, d its block's dimension. Guarantee: every
    /// bound holds on its box at every κ ≤ κ_esc·√s. Work: per box and column the LU, N and the Neumann sweeps.
    pub(crate) fn boxes(kinematics: &super::Kinematics, blocks: &[crate::fold::FoldBlock], columns: &[crate::fold::fold_plan::ReachColumn]) -> Result<(Reach, Work), String> {
        let affine: Vec<super::Affine> = blocks
            .iter()
            .map(|b| {
                let d = b.states.len();
                super::Affine { b: Mat { rows: d, cols: d, data: b.b.clone() }, s: Mat { rows: d, cols: d, data: b.s.clone() } }
            })
            .collect();
        let mut offset = 0usize;
        let cols: Vec<ReachColumn> = columns
            .iter()
            .map(|c| {
                let d = blocks[c.block as usize].states.len();
                let col = ReachColumn {
                    block: c.block as usize,
                    offset,
                    z: c.z0,
                    energy_slope: c.slope,
                    doppler: c.doppler,
                    drift: c.drift + c.recoil,
                    wobble: c.wobble.clone(),
                    coupling: c.x.clone(),
                };
                offset += d;
                col
            })
            .collect();
        boxes_of(&affine, &cols, offset, kinematics.kappa_escape)
    }
}

/// The boxes over [0, 1] (module documentation) on the blocks and columns.
fn boxes_of(blocks: &[super::Affine], columns: &[ReachColumn], length: usize, kappa_escape: f64) -> Result<(Reach, Work), String> {
    let mut work = Work(0.0);
    let mut boxes = Vec::new();
    let mut stack = vec![(0.0_f64, 1.0_f64)];
    while let Some((lo, hi)) = stack.pop() {
        let mut bounds = vec![0.0_f64; length];
        // N₀'s largest row sum over the failing columns (module documentation): halving can help while it is below 1.
        let (mut fixed, mut held) = (0.0_f64, true);
        for col in columns {
            let (bound, _, f, wk) = column(&blocks[col.block], col, lo, hi, kappa_escape);
            work += wk;
            fixed = larger(fixed, f);
            let d = blocks[col.block].b.rows;
            match bound {
                Some(b) => {
                    for (k, v) in b.into_iter().enumerate() {
                        bounds[col.offset + k] = v;
                    }
                }
                None => {
                    held = false;
                    for v in &mut bounds[col.offset..col.offset + d] {
                        *v = f64::INFINITY;
                    }
                }
            }
        }
        let mid = 0.5 * (lo + hi);
        if held || !(fixed < 1.0) || !(mid > lo && mid < hi) {
            boxes.push(IntensityBox { s_lo: lo, s_hi: hi, kappa_max: kappa_escape * hi.sqrt(), amplitude_bounds: bounds });
        } else {
            stack.push((mid, hi));
            stack.push((lo, mid));
        }
    }
    boxes.sort_by(|p, q| p.s_lo.total_cmp(&q.s_lo));
    Ok((Reach { kappa_escape, boxes }, work))
}

#[cfg(test)]
mod boxes_tests {
    use super::*;
    use crate::fold::fold_plan::ReachColumn as FoldColumn;

    /// `Reach::boxes` on the fold's column shape: the boxes cover [0, 1] and the bound holds |R(s)·X| on its box.
    #[test]
    fn reach_boxes_on_fold_columns() {
        let p = super::super::fit::testing::plan();
        let request = motion_atom::testing::scene("tweezer");
        request.validate().unwrap();
        let atom = motion_atom::Atom::of(&request).unwrap().0;
        let scene = motion_atom::Scene::of(&request, &atom).unwrap().0;
        let k = super::super::Kinematics::of(&scene, 1.0);
        let col = FoldColumn { block: 0, sum: 0, column: 0, z0: 0.0, slope: 0.0, doppler: 0.0, recoil: 0.0, drift: 0.0, wobble: vec![0.0; 4], x: vec![1.0, 0.5] };
        let (reach, _) = Reach::boxes(&k, &p.blocks, &[col]).unwrap();
        assert_eq!(reach.boxes[0].s_lo, 0.0);
        assert_eq!(reach.boxes.last().unwrap().s_hi, 1.0);
        let blk = &p.blocks[0];
        for b in &reach.boxes {
            for i in 0..=4 {
                let s = b.s_lo + (b.s_hi - b.s_lo) * i as f64 / 4.0;
                let a = Mat { rows: 2, cols: 2, data: (0..4).map(|q| -(blk.b[q] + blk.s[q] * s)).collect() };
                let (lu, _) = Lu::factor(&a).unwrap();
                let (m, _) = lu.solve(&Mat { rows: 2, cols: 1, data: vec![C64::real(1.0), C64::real(0.5)] });
                for r in 0..2 {
                    assert!(m.data[r].abs() <= b.amplitude_bounds[r] * (1.0 + 1e-12), "s {s}");
                }
            }
        }
    }
}
