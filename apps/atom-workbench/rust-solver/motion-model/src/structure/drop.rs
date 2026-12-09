//! The drop tier: its strict bound and the W rule (spec `12_structure_fold.md` §3; owner of "删档的界 D 与选择"
//! and of the judgement "删哪些拍", `20_ownership.md` §1–§2).
//!
//! - **The bound**: with M and M′ the model before and after the drop, the trace distance D(T) ≤ ½(e^{2YT} − 1),
//!   Y = Σ_dropped beats sup‖G_k‖ over the whole reach: the H_eff part by the elements' bounds on the reach
//!   (`Plan::reach`, `13_node.md` §3), ‖G‖ ≤ √(‖S‖₁‖S‖∞) with S ≥ |G| elementwise; the decay part by summing
//!   ½‖ℓ_l‖‖ℓ_r‖ over the decay products ℓ_l†ℓ_r falling in the cell, each spherical channel component's norm by its
//!   own element bounds.
//! - **On the readings**: the shown rows and the loss move by at most D; T: the held atom moves at most the share
//!   D/(n − D) within the bound set, which moves T by at most the share-move bound (`15_stats.md` §2.3
//!   `Estimate::moved`, µK) -- the ledger's booking, and the choice's price of T (`TemperatureScale`).
//! - **The choice**: the candidates sorted by Y ascending, a prefix dropped, or none; the one of least
//!   W = w·max_l (E_l² − A_l²)^{−(1 + 1/2p)}, E the user's target, A the model error given plus this drop's bound
//!   (added linearly, both biases), w the work per step the beats change. The model's build gives A = 0
//!   (`Model::build`: the rows' model error is read after the build, motion-solve `model_error.rs`, and does not
//!   enter this choice).
//! - The prefix chosen, its Y and D go into the run record (readers: the error ledger, the result's notes).

//!
//! **The elements' bounds on the reach**: on every box of `Plan::reach` a slot's cell (b, a) is bounded by its
//! direct terms at their largest coefficients and its pairs by the box's amplitude bounds,
//! Σ_x c̄_ℓ·|ℓ[b, x]|·|M[x, a]|‾ (`IntensityBox::amplitude_bounds`, the fold's amplitude order); a channel
//! component's element alike, times W at its photon frequency's largest value on the reach. The largest over the
//! boxes is the sup.

use motion_core::larger;
use super::Structure;
use crate::fold::Output;
use crate::tables::Reach;
use motion_atom::photon_weight;
use motion_core::{Work, DIVISION};
use std::collections::BTreeMap;

/// A drop candidate (spec §3): a beat pair ±Ω (its beat of the two, an index into the structure's beats), or K's
/// hyperfine sideband part (a folded block of K's states by fast part, an index into the fold's blocks): its pairs into
/// H_eff and the channels left out of the fold (the prototype's, impl-n `model/selected.rs` # The sideband parts
/// dropped; spec 12 §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropCandidate {
    Beat(usize),
    Part(usize),
}

/// The drop tier's choice and its bound (spec §3).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct DropBound {
    /// The beats dropped (indices into the structure's candidate beats, sorted by Y ascending), a prefix; empty for none.
    pub prefix: Vec<usize>,
    /// Y = Σ_dropped sup‖G_k‖ over the reach (rad/µs).
    pub y: f64,
    /// The beats dropped, each pair's beats by lab vector (spec §3.2's `Dropped::beats`; the layout keeps no decay
    /// product on them).
    pub beats: Vec<Vec<i32>>,
    /// K's sideband parts dropped, by fast part (spec §3.2's `Dropped::parts`).
    pub parts: Vec<[i64; 2]>,
}

/// √(‖S‖₁‖S‖∞) of an n × n elementwise bound.
fn norm_bound(s: &[f64], n: usize) -> f64 {
    let one = (0..n).map(|j| (0..n).map(|i| s[i * n + j]).sum::<f64>()).fold(0.0, larger);
    let inf = (0..n).map(|i| s[i * n..(i + 1) * n].iter().sum::<f64>()).fold(0.0, larger);
    (one * inf).sqrt()
}

impl DropBound {
    /// D(T) ≤ ½(e^{2YT} − 1), the trace distance after a run of T µs. Work: `ELEMENTARY` + 3.
    pub fn distance(&self, t: f64) -> f64 {
        distance(self.y, t)
    }

    /// The drop candidates and their sup‖G_k‖ over the reach (spec §3). Owner: "删档的界 D". The candidates are the
    /// structure's beats but the rest one, each pair ±Ω one candidate (its beat of the two, the one first in the
    /// structure's beats); sup‖G‖ of a pair is its two beats' sum, each the H_eff part √(‖S‖₁‖S‖∞) plus the decay part
    /// Σ ½‖ℓ_l‖‖ℓ_r‖ over the channel components' products landing on it. Precondition: `reach` the model's
    /// `Plan::reach`. Guarantee: (beat index into `structure.beats`, sup), sorted by sup ascending (ties by index);
    /// an upper bound on the whole reach. Work: per box its cells' element bounds and one √(‖S‖₁‖S‖∞) per beat.
    pub fn sup_norms(structure: &Structure, reach: &Reach) -> (Vec<(DropCandidate, f64)>, Work) {
        let draft = structure.draft();
        let plan = &draft.plan;
        let legs = &draft.legs;
        let n = plan.kept.len();
        let beats = &structure.beats;
        let slot_of = |k: usize| -> Option<usize> { beats.iter().position(|b| b.coordinates == plan.slots.keys[k]) };
        let mut work = 0.0;
        // The amplitude order: per (block, right leg, column) its offset.
        let mut offsets: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
        let mut offset = 0;
        for run in plan.runs.iter().filter(|r| r.output == Output::Lift) {
            for &a in &run.columns {
                offsets.insert((run.block, run.right, a), offset);
                offset += plan.blocks[run.block].states.len();
            }
        }
        // The largest W on the reach of an element's photon frequency (rest frequency ± the largest Doppler shift).
        let hm = structure.hbar_over_mass;
        let w_max = |b: usize, a: usize, f: f64, k: f64| -> f64 {
            let shift = hm * (k * draft.kappa_escape + 0.5 * k * k);
            photon_weight(draft.photon(plan.kept[b], plan.kept[a], f, 0.0) + shift)
        };
        let mut sups = vec![0.0_f64; beats.len()];
        // K's sideband parts: the blocks of K's states.
        let parts: Vec<usize> = (0..plan.blocks.len()).filter(|&b| plan.blocks[b].part.is_some()).collect();
        let mut part_sups = vec![0.0_f64; plan.blocks.len()];
        for bx in &reach.boxes {
            let amp = &bx.amplitude_bounds;
            let mut h: Vec<Vec<f64>> = vec![vec![0.0; n * n]; beats.len()];
            // The same per part: its own runs' elements on each slot, and its channel components.
            let mut h_part: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
            let mut ch_part: BTreeMap<usize, BTreeMap<([i64; 2], usize), BTreeMap<usize, Vec<f64>>>> = BTreeMap::new();
            // Channel components: (fast index, axis) → slot → elementwise bound.
            let mut ch: BTreeMap<([i64; 2], usize), BTreeMap<usize, Vec<f64>>> = BTreeMap::new();
            for d in &plan.direct {
                let Some(k) = d.slot.and_then(slot_of) else { continue };
                if d.channel {
                    let l = &legs.channels[d.leg];
                    let x = l.matrix[(plan.kept[d.row], plan.kept[d.column])].abs() * legs.largest(l.coef) * w_max(d.row, d.column, l.frequency, legs.wave_bound(l.coef));
                    ch.entry((d.fast, l.axis)).or_default().entry(k).or_insert_with(|| vec![0.0; n * n])[d.row * n + d.column] += x;
                } else {
                    let l = &legs.hamiltonian[d.leg];
                    h[k][d.row * n + d.column] += l.matrix[(plan.kept[d.row], plan.kept[d.column])].abs() * legs.largest(l.coef);
                }
                work += 4.0;
            }
            for run in plan.runs.iter().filter(|r| !r.derivative) {
                let (l, is_jump) = match run.output {
                    Output::Pair(li) => (&legs.hamiltonian[li], false),
                    Output::Jump(li) => (&legs.channels[li], true),
                    Output::Lift => continue,
                };
                let blk = &plan.blocks[run.block];
                let r = &legs.hamiltonian[run.right];
                let cl = legs.largest(l.coef);
                let cols = run.columns.len();
                for (o, slot) in run.slots.iter().enumerate() {
                    let Some(k) = slot.and_then(slot_of) else { continue };
                    let (b, a) = (run.rows[o / cols], run.columns[o % cols]);
                    let Some(&off) = offsets.get(&(run.block, run.right, a)) else { continue };
                    let sum: f64 = blk.states.iter().enumerate().map(|(x, &sx)| l.matrix[(plan.kept[b], sx)].abs() * amp.get(off + x).copied().unwrap_or(f64::INFINITY)).sum();
                    work += 2.0 * blk.states.len() as f64;
                    let is_part = plan.blocks[run.block].part.is_some();
                    if is_jump {
                        let wave = legs.wave_bound(l.coef) + legs.wave_bound(r.coef);
                        let x = cl * sum * w_max(b, a, l.frequency + r.frequency, wave);
                        ch.entry((run.fast[o], l.axis)).or_default().entry(k).or_insert_with(|| vec![0.0; n * n])[b * n + a] += x;
                        if is_part {
                            ch_part.entry(run.block).or_default().entry((run.fast[o], l.axis)).or_default().entry(k).or_insert_with(|| vec![0.0; n * n])[b * n + a] += x;
                        }
                    } else {
                        h[k][b * n + a] += cl * sum;
                        if is_part {
                            h_part.entry(run.block).or_insert_with(|| vec![vec![0.0; n * n]; beats.len()])[k][b * n + a] += cl * sum;
                        }
                    }
                }
            }
            let mut total: Vec<f64> = h.iter().map(|s| norm_bound(s, n)).collect();
            work += (beats.len() * n * n) as f64 * 2.0 + DIVISION * beats.len() as f64;
            // The decay part: ½‖ℓ_l‖‖ℓ_r‖ for components l, r of one channel, on the slot of Ω_r − Ω_l.
            for comps in ch.values() {
                let norms: Vec<(usize, f64)> = comps.iter().map(|(&k, s)| (k, norm_bound(s, n))).collect();
                for &(kl, nl) in &norms {
                    for &(kr, nr) in &norms {
                        let lab: Vec<i32> = beats[kr].coordinates.iter().zip(&beats[kl].coordinates).map(|(x, y)| x - y).collect();
                        if let Some(k) = beats.iter().position(|b| b.coordinates == lab) {
                            total[k] += 0.5 * nl * nr;
                        }
                    }
                }
            }
            for (s, t) in sups.iter_mut().zip(&total) {
                *s = s.max(*t);
            }
            // A part's Y: its H elements' norm bound on every slot, and its channel components' share of the decay
            // products, ½(‖ℓ_part‖‖ℓ_all‖ + ‖ℓ_all‖‖ℓ_part‖) for every pair of one channel's components.
            for &p in &parts {
                let mut y: f64 = h_part.get(&p).map_or(0.0, |hs| hs.iter().map(|s| norm_bound(s, n)).sum());
                if let Some(chs) = ch_part.get(&p) {
                    for (key, comps) in chs {
                        let all = &ch[key];
                        let own: f64 = comps.values().map(|s| norm_bound(s, n)).sum();
                        let every: f64 = all.values().map(|s| norm_bound(s, n)).sum();
                        y += own * every;
                    }
                }
                part_sups[p] = part_sups[p].max(y);
            }
        }
        // The candidates: pairs ±Ω, the rest beat apart; K's sideband parts.
        let mut out: Vec<(DropCandidate, f64)> = Vec::new();
        for &p in &parts {
            // A part some run folds through (else there is nothing to drop).
            if plan.runs.iter().any(|r| r.block == p) {
                out.push((DropCandidate::Part(p), part_sups[p]));
            }
        }
        let mut taken = vec![false; beats.len()];
        taken[0] = true;
        for k in 1..beats.len() {
            if taken[k] {
                continue;
            }
            taken[k] = true;
            let minus: Vec<i32> = beats[k].coordinates.iter().map(|x| -x).collect();
            let mut y = sups[k];
            if let Some(o) = beats.iter().position(|b| b.coordinates == minus) {
                if !taken[o] {
                    taken[o] = true;
                    y += sups[o];
                }
            }
            out.push((DropCandidate::Beat(k), y));
        }
        let rank = |c: &DropCandidate| match c {
            DropCandidate::Beat(k) => (0, *k),
            DropCandidate::Part(p) => (1, *p),
        };
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then(rank(&a.0).cmp(&rank(&b.0))));
        (out, Work(work))
    }

    /// The prefix of least W (spec §3; judgement "删哪些拍"). Inputs: per candidate (sorted by Y ascending,
    /// `sup_norms`' order) its sup‖G_k‖; `work[k]` the work per step of the model with the first k candidates dropped,
    /// k = 0..=n (n + 1 entries: w of the W rule is the work per step the dropped beats change); per reading l
    /// (target E_l, the model error A_l without the drop in the target's units -- T's in shares; the model's build
    /// passes 0 --, whether it is the temperature); the run's length T (µs); the order p; `held` the held share n
    /// (the model's build passes 1: the ensemble at t = 0 held whole; it decides the choice alone, the ledger books
    /// T's bound with the run's own n); `scale` how D moves T. The drop's D(T) is added linearly to A_l (both biases),
    /// to the temperature's as the ledger books it (`TemperatureScale::share`). Guarantee: Y of the chosen prefix (D
    /// by `distance`); none dropped where no prefix has a lower W than dropping none, nor where no prefix is feasible
    /// (E_l > A_l + its bound for every l). Work: 4 per candidate and reading.
    pub fn choose(sup_norms: &[f64], work: &[f64], readings: &[(f64, f64, bool)], t: f64, order: i32, held: f64, scale: &TemperatureScale) -> DropBound {
        assert_eq!(work.len(), sup_norms.len() + 1, "work per prefix, none dropped first");
        let targets: Vec<f64> = readings.iter().map(|r| r.0).collect();
        let mut y = 0.0;
        let mut best: Option<(f64, usize, f64)> = None;
        for k in 0..=sup_norms.len() {
            if k > 0 {
                y += sup_norms[k - 1];
            }
            let d = distance(y, t);
            let errors: Vec<f64> = readings
                .iter()
                .map(|&(_, a, temperature)| if temperature { a + scale.share(d, held) } else { a + d })
                .collect();
            let w = least_work_measure(work[k], &targets, &errors, order);
            // Strictly less: a tie keeps the shorter prefix (dropping nothing first).
            if w.is_finite() && best.is_none_or(|(b, _, _)| w < b) {
                best = Some((w, k, y));
            }
        }
        match best {
            Some((_, k, y)) => DropBound { prefix: (0..k).collect(), y, ..DropBound::default() },
            None => DropBound::default(),
        }
    }
}

/// The model-error account the W factor reads (spec 12 §3.1): the populations' and losses' A (absolute) and the
/// temperature's A_T (a share of T), and how the drop's D moves T (`scale`). The A are 0 at the drop: the model's build
/// gives the drop tier no model error (`Model::build`; the rows' model error is read after it, motion-solve
/// `model_error.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Account {
    pub population: f64,
    pub temperature: f64,
    pub scale: TemperatureScale,
}

/// How the drop's D moves the total T, priced as the ledger books it (motion-solve looks.rs `Strict`, T's "share
/// move"): the share w = D/(n − D) of the held atoms moved anywhere in the bound set moves T by at most
/// `motion_core::units::share_move(w, K_max, ‖x̄_P‖)` µK -- here at the held mean at rest, the ensemble at t = 0
/// held whole, as the build's held share n = 1 -- against the atom's recoil floor of T's target,
/// `SUB_DOPPLER_RECOILS`·T_rec on D2: δT = √((ε_T·T)² + T_sc²) ≥ T_sc ≥ the floor whatever T the run reaches and
/// whatever its trap (T_sc = max(the floor, the trap's zero point), `motion_core::units::temperature_floor`; the same
/// number the ledger floors T with, read off no batch). T's account in shares, A_T, and
/// the drop's µK then add as A_T/ε_T + moved/floor, each against what the target is at least (ε_T·T and the floor):
/// within 1, A_T·T + moved is within δT. Before 2026-12-09 the choice priced the share w itself as a share of T, the
/// ledger the moved µK: one D two ways, 2K_max/T apart (about 3600 on two-level-rest).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct TemperatureScale {
    /// K_max = ½(ħ/m)κ_esc² (rad/µs): the bound set's largest kinetic energy, the ledger's (motion-solve product.rs).
    pub kinetic: f64,
    /// The floor (µK): `SUB_DOPPLER_RECOILS`·T_rec at the atom's D2 photon (`motion_core::units::sub_doppler`,
    /// `Atom::recoil_wave_number`; `Model::build`).
    pub floor: f64,
}

impl TemperatureScale {
    /// The drop's D at the held share n in T's account's units (a share of T, against ε_T):
    /// ε_T·share_move(D/(n − D), K_max, 0)/floor. 0 for no D; +∞ where D ≥ n or the floor is not positive. Work: 16.
    pub fn share(&self, d: f64, held: f64) -> f64 {
        use motion_core::units::{share_move, TEMPERATURE_TARGET};
        if d == 0.0 {
            return 0.0;
        }
        if !(d < held && self.floor > 0.0) {
            return f64::INFINITY;
        }
        TEMPERATURE_TARGET * share_move(d / (held - d), self.kinetic, 0.0) / self.floor
    }
}

/// The W factor, the one implementation (spec 12 §3.1; read by the drop, the split's second order and the tables'
/// terms): room_pop = POPULATION_TARGET² − (A_pop + D)², room_T = 1 − ((A_T + the drop's share of T)/TEMPERATURE_TARGET)²
/// (`TemperatureScale::share`), D = ½(e^{2yt} − 1); factor = max_l room_l^{−(1 + 1/2p)}, +∞ where a room is not
/// positive. Work: `ELEMENTARY`·3.
pub fn factor(account: &Account, y: f64, t: f64, held: f64) -> f64 {
    use motion_core::units::{ORDER, POPULATION_TARGET, TEMPERATURE_TARGET};
    let d = distance(y, t);
    let room_pop = POPULATION_TARGET * POPULATION_TARGET - (account.population + d).powi(2);
    let moved = account.scale.share(d, held);
    let room_t = 1.0 - ((account.temperature + moved) / TEMPERATURE_TARGET).powi(2);
    if !(room_pop > 0.0 && room_t > 0.0) {
        return f64::INFINITY;
    }
    let e = -(1.0 + 1.0 / (2.0 * f64::from(ORDER)));
    room_pop.powf(e).max(room_t.powf(e))
}

/// D(T) ≤ ½(e^{2YT} − 1) (spec §3), by expm1 so that a small 2YT keeps its digits. Work: `ELEMENTARY` + 3.
pub(crate) fn distance(y: f64, t: f64) -> f64 {
    0.5 * (2.0 * y * t).exp_m1()
}

/// The W rule's measure W = w·max_l (E_l² − A_l²)^{−(1 + 1/2p)} (spec §3; one implementation, read by the drop tier
/// and the split's second order, §6.4). Precondition: equal lengths. Guarantee: +∞ where some A_l ≥ E_l (that
/// choice cannot meet its targets); w·(the least margin)^{−(1 + 1/2p)} otherwise. Work: 4 per reading +
/// `ELEMENTARY`.
pub(crate) fn least_work_measure(w: f64, targets: &[f64], errors: &[f64], order: i32) -> f64 {
    let exponent = -(1.0 + 1.0 / (2.0 * f64::from(order)));
    let mut least = f64::INFINITY;
    for (e, a) in targets.iter().zip(errors) {
        let margin = e * e - a * a;
        if !(margin > 0.0) {
            return f64::INFINITY;
        }
        least = least.min(margin);
    }
    if least == f64::INFINITY {
        // No reading bounds the choice: the work alone decides.
        return w;
    }
    w * least.powf(exponent)
}

#[cfg(test)]
mod tests;
