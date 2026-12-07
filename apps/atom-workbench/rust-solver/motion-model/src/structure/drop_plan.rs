//! The drop candidates' Y on the new path (spec `12_structure_fold.md` §3, §3.2): read off the fold's plan (B8) and
//! the reach's boxes on its columns (`Reach::boxes`, B7), the one reach bound.
//!
//! On every box, every cell a node writes gets an elementwise upper bound over the box:
//! - a pair's element (b, a) of a table (leg sum w, amplitude sum z): Σ_x |L_w|[b, x]·ā_z[x, a], |L_w| = Σ_atoms
//!   b̄_atom·|M_atom| over the leg's atoms and ā the box's amplitude bound of the column (`IntensityBox::
//!   amplitude_bounds`, `FoldPlan::reach_columns`' order); a generator place takes ½ of it and its conjugate place ½;
//! - a direct element: Σ_atoms b̄_atom·|M_atom[b, a]|;
//! - a jump element: the same times the largest W(ω) on the reach, ω ≤ ω_rest − b + |a|·κ_esc (W grows with ω);
//! - b̄_atom = |scale|·max(1, |factor at rest|)·δ_max^coefficient (every beam's amplitude at most its focus's).
//!
//! A structurally zero element times an unbounded amplitude adds nothing (a zero of the fixed matrix is a zero at every
//! amplitude): the products skip it, so an infinite amplitude bound reaches only the cells it truly feeds, and a box with
//! one is never read as finite (NaN never enters a maximum). The bounds are `CellBounds`, the one implementation: the
//! drop's Y here and the split's certificate and account (`split.rs`) read them.
//!
//! A beat's Y is √(‖S‖₁‖S‖∞) of its slot's H bound plus the decay part Σ ½‖ℓ_l‖‖ℓ_r‖ over one channel's component
//! pairs landing on it (`13_node.md` §1's Γ = Σ L†L); a pair ±Ω sums its two beats; a K sideband part's Y is its own
//! tables' H bound on every slot plus its channel components' share of the decay products, own·every per channel. The
//! max over the boxes.

use motion_core::larger;
use crate::fold::{Factor, FoldPlan, TableTarget};
use crate::tables::IntensityBox;
use crate::tables::{Kinematics, Reach};
use motion_core::{Work, C64};
use std::collections::BTreeMap;

/// √(‖S‖₁‖S‖∞) of an n × n elementwise bound.
pub(crate) fn norm_bound(s: &[f64], n: usize) -> f64 {
    let one = (0..n).map(|j| (0..n).map(|i| s[i * n + j]).sum::<f64>()).fold(0.0, larger);
    let inf = (0..n).map(|i| s[i * n..(i + 1) * n].iter().sum::<f64>()).fold(0.0, larger);
    (one * inf).sqrt()
}

/// The reach's elementwise bounds of every cell a node writes (module documentation), made once per plan and read per
/// box (`CellBounds::on_box`).
pub(crate) struct CellBounds<'a> {
    plan: &'a FoldPlan,
    /// Per leg sum its |L| bound (rows × d).
    legs: Vec<Vec<f64>>,
    /// Per direct term and place its bound: every atom's, and the far part alone (`exact` atoms left out).
    directs: Vec<Vec<f64>>,
    directs_far: Vec<Vec<f64>>,
    /// The largest W on the reach per jump element.
    w_max: Vec<f64>,
    /// The amplitude bounds' offsets per (amplitude sum, column), in `reach_columns`' order.
    offsets: Vec<Vec<usize>>,
    /// Per K sideband part (the plan's `parts`) whether some table reads it, and per amplitude sum its part.
    pub(crate) used_parts: Vec<bool>,
    part_of_amplitude: Vec<Option<usize>>,
}

/// One box's bounds (`CellBounds::on_box`).
pub(crate) struct BoxBounds {
    /// Per slot the n × n generator bound (row-major, P's order).
    pub h: Vec<Vec<f64>>,
    /// Per state of P the rest slot's diagonal bound without the exact atoms (`exact`): the far light's.
    pub far_diagonal: Vec<f64>,
    /// Per jump element its bound.
    pub jump: Vec<f64>,
    /// Per K sideband part its share of `h` and `jump` (the drop's part candidates).
    pub h_part: Vec<Vec<Vec<f64>>>,
    pub jump_part: Vec<Vec<f64>>,
}

/// Whether an atom's value is known exactly on the reach (its factor 1 or the tweezer's share s, no Doppler power): the
/// rest slot's diagonal centre d⁰ + s·t the split's certificate takes exactly (spec §6.1).
pub(crate) fn exact(plan: &FoldPlan, atom: usize) -> bool {
    let t = &plan.atoms.atoms[atom];
    t.coefficient == 0 && matches!(plan.atoms.factor_kinds[t.factor as usize], Factor::One | Factor::Intensity)
}

impl<'a> CellBounds<'a> {
    /// The bounds' fixed parts of a plan. Work: per leg and direct its elements, counted.
    pub(crate) fn of(plan: &'a FoldPlan, kinematics: &Kinematics) -> (CellBounds<'a>, Work) {
        let atoms = &plan.atoms;
        let n = plan.k.len();
        let n2 = n * n;
        let bound = |a: usize| -> f64 {
            let t = &atoms.atoms[a];
            t.scale.abs() * atoms.rest[t.factor as usize].abs().max(1.0) * kinematics.delta_max.powi(t.coefficient as i32)
        };
        let entry = |a: usize, i: usize, j: usize| -> C64 { atoms.atoms[a].matrix.iter().find(|e| e.0 as usize == i && e.1 as usize == j).map_or(C64::ZERO, |e| e.2) };
        let mut offsets: Vec<Vec<usize>> = Vec::with_capacity(plan.amplitudes.len());
        let mut offset = 0;
        for z in &plan.amplitudes {
            let d = plan.blocks[z.block as usize].states.len();
            offsets.push((0..z.columns.len()).map(|c| offset + c * d).collect());
            offset += z.columns.len() * d;
        }
        let legs: Vec<Vec<f64>> = plan
            .legs
            .iter()
            .map(|w| {
                let blk = &plan.blocks[w.block as usize];
                let fam = &plan.families[w.family as usize];
                let d = blk.states.len();
                let mut out = vec![0.0; w.rows.len() * d];
                for (ri, &r) in w.rows.iter().enumerate() {
                    for (x, &sx) in blk.states.iter().enumerate() {
                        out[ri * d + x] = fam.atoms.iter().map(|&a| bound(a as usize) * entry(a as usize, plan.k[r as usize], sx).abs()).sum();
                    }
                }
                out
            })
            .collect();
        let mut directs = Vec::with_capacity(plan.directs.len());
        let mut directs_far = Vec::with_capacity(plan.directs.len());
        for dct in &plan.directs {
            let cells: Vec<(usize, usize)> = match dct.target {
                TableTarget::Jump => dct.places.iter().map(|&p| if p == u32::MAX { (usize::MAX, 0) } else { let e = &plan.jump_elements[p as usize]; (e.b as usize, e.a as usize) }).collect(),
                _ => dct.places.iter().map(|&p| if p == u32::MAX { (usize::MAX, 0) } else { let c = p as usize % n2; (plan.k[c / n], plan.k[c % n]) }).collect(),
            };
            let of = |far: bool| -> Vec<f64> { cells.iter().map(|&(b, a)| if b == usize::MAX { 0.0 } else { dct.atoms.iter().filter(|&&x| !(far && exact(plan, x as usize))).map(|&x| bound(x as usize) * entry(x as usize, b, a).abs()).sum() }).collect() };
            directs.push(of(false));
            directs_far.push(of(true));
        }
        let w_max: Vec<f64> = plan
            .jump_elements
            .iter()
            .map(|e| {
                let a = (e.doppler[0].powi(2) + e.doppler[1].powi(2) + e.doppler[2].powi(2)).sqrt();
                motion_atom::photon_weight(e.rest_frequency - e.doppler[3] + a * kinematics.kappa_escape)
            })
            .collect();
        let part_of_block = |b: u32| -> Option<usize> {
            let blk = &plan.blocks[b as usize];
            if blk.of_q { None } else { plan.parts.iter().position(|p| *p == blk.part) }
        };
        let part_of_amplitude: Vec<Option<usize>> = plan.amplitudes.iter().map(|z| part_of_block(z.block)).collect();
        let used_parts: Vec<bool> = (0..plan.parts.len()).map(|pi| plan.tables.iter().any(|t| part_of_amplitude[t.amplitude as usize] == Some(pi))).collect();
        let work = Work((plan.legs.len() + 2 * plan.directs.len()) as f64);
        (CellBounds { plan, legs, directs, directs_far, w_max, offsets, used_parts, part_of_amplitude }, work)
    }

    /// Every written cell's bound on one box (module documentation). Work: per table element its row of the leg, per
    /// direct place one addition, counted.
    pub(crate) fn on_box(&self, bx: &IntensityBox) -> (BoxBounds, Work) {
        let plan = self.plan;
        let n = plan.k.len();
        let n2 = n * n;
        let slots = plan.beats.len();
        let parts = plan.parts.len();
        let amp = &bx.amplitude_bounds;
        let mut work = 0usize;
        let mut out = BoxBounds {
            h: vec![vec![0.0; n2]; slots],
            far_diagonal: vec![0.0; n],
            jump: vec![0.0; plan.jump_elements.len()],
            h_part: vec![vec![vec![0.0; n2]; slots]; parts],
            jump_part: vec![vec![0.0; plan.jump_elements.len()]; parts],
        };
        let rest_diagonal = |q: usize| -> Option<usize> { (q < n2 && (q % n2) / n == (q % n2) % n).then_some(q / n) };
        for t in &plan.tables {
            let Some(wi) = t.leg else { continue };
            if t.target == TableTarget::Lift {
                continue;
            }
            let z = &plan.amplitudes[t.amplitude as usize];
            let d = plan.blocks[z.block as usize].states.len();
            let l = &self.legs[wi as usize];
            let part = self.part_of_amplitude[t.amplitude as usize];
            let cols = t.cols as usize;
            for (k, &p) in t.place.iter().enumerate() {
                if p == u32::MAX {
                    continue;
                }
                let (ri, ci) = (k / cols, k % cols);
                let off = self.offsets[t.amplitude as usize][ci];
                // A zero of |L| adds nothing, whatever the amplitude's bound (module documentation).
                let e: f64 = (0..d).filter(|&x| l[ri * d + x] != 0.0).map(|x| l[ri * d + x] * amp.get(off + x).copied().unwrap_or(f64::INFINITY)).sum();
                work += 2 * d;
                match t.target {
                    TableTarget::Generator => {
                        for q in [p, t.conjugate_place[k]] {
                            let (s, c) = (q as usize / n2, q as usize % n2);
                            out.h[s][c] += 0.5 * e;
                            if let Some(a) = rest_diagonal(q as usize) {
                                out.far_diagonal[a] += 0.5 * e;
                            }
                            if let Some(pi) = part {
                                out.h_part[pi][s][c] += 0.5 * e;
                            }
                        }
                    }
                    _ => {
                        let w = self.w_max[p as usize];
                        let x = if e == 0.0 || w == 0.0 { 0.0 } else { e * w };
                        out.jump[p as usize] += x;
                        if let Some(pi) = part {
                            out.jump_part[pi][p as usize] += x;
                        }
                    }
                }
            }
        }
        for ((dct, bounds), far) in plan.directs.iter().zip(&self.directs).zip(&self.directs_far) {
            for ((&p, &e), &f) in dct.places.iter().zip(bounds).zip(far) {
                if p == u32::MAX {
                    continue;
                }
                match dct.target {
                    TableTarget::Jump => out.jump[p as usize] += if e == 0.0 || self.w_max[p as usize] == 0.0 { 0.0 } else { e * self.w_max[p as usize] },
                    _ => {
                        out.h[p as usize / n2][p as usize % n2] += e;
                        if let Some(a) = rest_diagonal(p as usize) {
                            out.far_diagonal[a] += f;
                        }
                    }
                }
            }
            work += dct.places.len();
        }
        (out, Work(work as f64))
    }
}

/// The drop's candidates on the new path (spec §3.2): per pair ±Ω (by one beat's lab vector, the one first among the
/// plan's beats) and per K sideband part (by fast part) its Y, each list sorted by Y ascending (ties by order).
/// Precondition: `reach` the boxes on `plan.reach_columns` (`Reach::boxes`), `kinematics` B2's. Guarantee: an upper
/// bound on the whole reach (a box's NaN or infinity is the bound's, never passed over). Work: per box every written
/// cell's bound and one norm per slot, counted.
#[allow(clippy::type_complexity)]
pub fn sup_norms_plan(plan: &FoldPlan, kinematics: &Kinematics, reach: &Reach) -> (Vec<(Vec<i32>, f64)>, Vec<([i64; 2], f64)>, Work) {
    let n = plan.k.len();
    let n2 = n * n;
    let slots = plan.beats.len();
    let (bounds, w) = CellBounds::of(plan, kinematics);
    let mut work = w.0 as usize;
    let mut place = vec![usize::MAX; 64];
    for (i, &x) in plan.k.iter().enumerate() {
        place[x] = i;
    }
    let parts = plan.parts.len();
    let mut sups = vec![0.0_f64; slots];
    let mut part_sups = vec![0.0_f64; parts];
    let lab_slot = |l: u32, r: u32| -> Option<usize> {
        let lab: Vec<i32> = plan.beats[r as usize].coordinates.iter().zip(&plan.beats[l as usize].coordinates).map(|(x, y)| x - y).collect();
        plan.beats.iter().position(|b| b.coordinates == lab)
    };
    for bx in &reach.boxes {
        let (b, w) = bounds.on_box(bx);
        work += w.0 as usize;
        // The channel components' norms: (channel, axis) → slot → bound matrix.
        let components = |values: &[f64]| -> BTreeMap<([i64; 2], u8), BTreeMap<u32, f64>> {
            let mut m: BTreeMap<([i64; 2], u8), BTreeMap<u32, Vec<f64>>> = BTreeMap::new();
            for (e, je) in plan.jump_elements.iter().enumerate() {
                if values[e] == 0.0 {
                    continue;
                }
                let s = m.entry((je.channel, je.axis)).or_default().entry(je.slot).or_insert_with(|| vec![0.0; n2]);
                s[place[je.b as usize] * n + place[je.a as usize]] += values[e];
            }
            m.into_iter().map(|(k, v)| (k, v.into_iter().map(|(s, x)| (s, norm_bound(&x, n))).collect())).collect()
        };
        let all = components(&b.jump);
        let mut total: Vec<f64> = b.h.iter().map(|s| norm_bound(s, n)).collect();
        work += 2 * slots * n2;
        for comps in all.values() {
            for (&l, &nl) in comps {
                for (&r, &nr) in comps {
                    if let Some(k) = lab_slot(l, r) {
                        total[k] += 0.5 * nl * nr;
                    }
                }
            }
        }
        for (s, t) in sups.iter_mut().zip(&total) {
            *s = larger(*s, *t);
        }
        for pi in 0..parts {
            let mut y: f64 = b.h_part[pi].iter().map(|s| norm_bound(s, n)).sum();
            for (key, own) in components(&b.jump_part[pi]) {
                let every: f64 = all.get(&key).map_or(0.0, |c| c.values().sum());
                y += own.values().sum::<f64>() * every;
            }
            part_sups[pi] = larger(part_sups[pi], y);
        }
    }
    // The pairs ±Ω, the rest beat apart.
    let mut beats: Vec<(Vec<i32>, f64)> = Vec::new();
    let mut taken = vec![false; slots];
    taken[0] = true;
    for k in 1..slots {
        if taken[k] {
            continue;
        }
        taken[k] = true;
        let minus: Vec<i32> = plan.beats[k].coordinates.iter().map(|x| -x).collect();
        let mut y = sups[k];
        if let Some(o) = plan.beats.iter().position(|b| b.coordinates == minus) {
            if !taken[o] {
                taken[o] = true;
                y += sups[o];
            }
        }
        beats.push((plan.beats[k].coordinates.clone(), y));
    }
    beats.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut out_parts: Vec<([i64; 2], f64)> = plan.parts.iter().zip(&part_sups).zip(&bounds.used_parts).filter(|(_, &u)| u).map(|((p, &y), _)| (*p, y)).collect();
    out_parts.sort_by(|a, b| a.1.total_cmp(&b.1));
    (beats, out_parts, Work(work as f64))
}
