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
//! A beat's Y is √(‖S‖₁‖S‖∞) of its slot's H bound plus the decay part Σ ½‖ℓ_l‖‖ℓ_r‖ over one channel's component
//! pairs landing on it (`13_node.md` §1's Γ = Σ L†L); a pair ±Ω sums its two beats; a K sideband part's Y is its own
//! tables' H bound on every slot plus its channel components' share of the decay products, own·every per channel. The
//! max over the boxes.

use motion_core::larger;
use crate::fold::{FoldPlan, TableTarget};
use crate::tables::{Kinematics, Reach};
use motion_core::{Work, C64};
use std::collections::BTreeMap;

/// √(‖S‖₁‖S‖∞) of an n × n elementwise bound.
fn norm_bound(s: &[f64], n: usize) -> f64 {
    let one = (0..n).map(|j| (0..n).map(|i| s[i * n + j]).sum::<f64>()).fold(0.0, larger);
    let inf = (0..n).map(|i| s[i * n..(i + 1) * n].iter().sum::<f64>()).fold(0.0, larger);
    (one * inf).sqrt()
}

/// The drop's candidates on the new path (spec §3.2): per pair ±Ω (by one beat's lab vector, the one first among the
/// plan's beats) and per K sideband part (by fast part) its Y, each list sorted by Y ascending (ties by order).
/// Precondition: `reach` the boxes on `plan.reach_columns` (`Reach::boxes`), `kinematics` B2's. Guarantee: an upper
/// bound on the whole reach. Work: per box every written cell's bound and one norm per slot, counted.
#[allow(clippy::type_complexity)]
pub fn sup_norms_plan(plan: &FoldPlan, kinematics: &Kinematics, reach: &Reach) -> (Vec<(Vec<i32>, f64)>, Vec<([i64; 2], f64)>, Work) {
    let atoms = &plan.atoms;
    let n = plan.k.len();
    let n2 = n * n;
    let slots = plan.beats.len();
    let mut work = 0usize;
    let bound = |a: usize| -> f64 {
        let t = &atoms.atoms[a];
        t.scale.abs() * atoms.rest[t.factor as usize].abs().max(1.0) * kinematics.delta_max.powi(t.coefficient as i32)
    };
    let entry = |a: usize, i: usize, j: usize| -> C64 { atoms.atoms[a].matrix.iter().find(|e| e.0 as usize == i && e.1 as usize == j).map_or(C64::ZERO, |e| e.2) };
    // The amplitude bounds' offsets per (amplitude sum, column), in `reach_columns`' order.
    let mut offsets: Vec<Vec<usize>> = Vec::with_capacity(plan.amplitudes.len());
    let mut offset = 0;
    for z in &plan.amplitudes {
        let d = plan.blocks[z.block as usize].states.len();
        offsets.push((0..z.columns.len()).map(|c| offset + c * d).collect());
        offset += z.columns.len() * d;
    }
    // Per leg sum its |L| bound (rows × d), per direct its elements' bounds.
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
    let directs: Vec<Vec<f64>> = plan
        .directs
        .iter()
        .map(|dct| {
            let cells: Vec<(usize, usize)> = match dct.target {
                TableTarget::Jump => dct.places.iter().map(|&p| if p == u32::MAX { (usize::MAX, 0) } else { let e = &plan.jump_elements[p as usize]; (e.b as usize, e.a as usize) }).collect(),
                _ => dct.places.iter().map(|&p| if p == u32::MAX { (usize::MAX, 0) } else { let c = p as usize % n2; (plan.k[c / n], plan.k[c % n]) }).collect(),
            };
            cells.iter().map(|&(b, a)| if b == usize::MAX { 0.0 } else { dct.atoms.iter().map(|&x| bound(x as usize) * entry(x as usize, b, a).abs()).sum() }).collect()
        })
        .collect();
    work += plan.legs.len() + plan.directs.len();
    // The largest W on the reach per jump element.
    let w_max: Vec<f64> = plan
        .jump_elements
        .iter()
        .map(|e| {
            let a = (e.doppler[0].powi(2) + e.doppler[1].powi(2) + e.doppler[2].powi(2)).sqrt();
            motion_atom::photon_weight(e.rest_frequency - e.doppler[3] + a * kinematics.kappa_escape)
        })
        .collect();
    let mut place = vec![usize::MAX; 64];
    for (i, &x) in plan.k.iter().enumerate() {
        place[x] = i;
    }
    // The K sideband parts: the folded blocks of K's states by fast part.
    let parts: Vec<[i64; 2]> = plan.parts.clone();
    let part_of_block = |b: u32| -> Option<usize> {
        let blk = &plan.blocks[b as usize];
        if blk.of_q { None } else { parts.iter().position(|p| *p == blk.part) }
    };
    let mut sups = vec![0.0_f64; slots];
    let mut part_sups = vec![0.0_f64; parts.len()];
    let lab_slot = |l: u32, r: u32| -> Option<usize> {
        let lab: Vec<i32> = plan.beats[r as usize].coordinates.iter().zip(&plan.beats[l as usize].coordinates).map(|(x, y)| x - y).collect();
        plan.beats.iter().position(|b| b.coordinates == lab)
    };
    for bx in &reach.boxes {
        let amp = &bx.amplitude_bounds;
        let mut h = vec![vec![0.0; n2]; slots];
        let mut h_part = vec![vec![vec![0.0; n2]; slots]; parts.len()];
        let mut jump = vec![0.0; plan.jump_elements.len()];
        let mut jump_part = vec![vec![0.0; plan.jump_elements.len()]; parts.len()];
        for t in &plan.tables {
            let Some(wi) = t.leg else { continue };
            if t.target == TableTarget::Lift {
                continue;
            }
            let z = &plan.amplitudes[t.amplitude as usize];
            let d = plan.blocks[z.block as usize].states.len();
            let l = &legs[wi as usize];
            let part = part_of_block(z.block);
            let cols = t.cols as usize;
            for (k, &p) in t.place.iter().enumerate() {
                if p == u32::MAX {
                    continue;
                }
                let (ri, ci) = (k / cols, k % cols);
                let off = offsets[t.amplitude as usize][ci];
                let e: f64 = (0..d).map(|x| l[ri * d + x] * amp.get(off + x).copied().unwrap_or(f64::INFINITY)).sum();
                work += 2 * d;
                match t.target {
                    TableTarget::Generator => {
                        for q in [p, t.conjugate_place[k]] {
                            let (s, c) = (q as usize / n2, q as usize % n2);
                            h[s][c] += 0.5 * e;
                            if let Some(pi) = part {
                                h_part[pi][s][c] += 0.5 * e;
                            }
                        }
                    }
                    _ => {
                        jump[p as usize] += e * w_max[p as usize];
                        if let Some(pi) = part {
                            jump_part[pi][p as usize] += e * w_max[p as usize];
                        }
                    }
                }
            }
        }
        for (dct, bounds) in plan.directs.iter().zip(&directs) {
            for (&p, &e) in dct.places.iter().zip(bounds) {
                if p == u32::MAX {
                    continue;
                }
                match dct.target {
                    TableTarget::Jump => jump[p as usize] += e * w_max[p as usize],
                    _ => h[p as usize / n2][p as usize % n2] += e,
                }
            }
        }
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
        let all = components(&jump);
        let mut total: Vec<f64> = h.iter().map(|s| norm_bound(s, n)).collect();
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
            *s = s.max(*t);
        }
        for pi in 0..parts.len() {
            let mut y: f64 = h_part[pi].iter().map(|s| norm_bound(s, n)).sum();
            for (key, own) in components(&jump_part[pi]) {
                let every: f64 = all.get(&key).map_or(0.0, |c| c.values().sum());
                y += own.values().sum::<f64>() * every;
            }
            part_sups[pi] = part_sups[pi].max(y);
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
    let used: Vec<bool> = (0..parts.len()).map(|pi| plan.tables.iter().any(|t| part_of_block(plan.amplitudes[t.amplitude as usize].block) == Some(pi))).collect();
    let mut out_parts: Vec<([i64; 2], f64)> = parts.iter().zip(&part_sups).zip(&used).filter(|(_, &u)| u).map(|((p, &y), _)| (*p, y)).collect();
    out_parts.sort_by(|a, b| a.1.total_cmp(&b.1));
    (beats, out_parts, Work(work as f64))
}
