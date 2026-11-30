//! What the selection and the recheck read of the solve's runs (skeleton-added file: `motion_select::Walks`, the
//! coordinator's interface of 2026-11-25; `16_refold_paths.md` §9–§10, `17_select.md` §4 step 3, §6), and the
//! targets' floors (`motion_select::Floors`).
//!
//! - **A walk's state at any time**: the run replayed from its stored states (`14_step.md` §10) on the model and at
//!   the step it ran -- the scout's trajectories on the scout's model at τ₀ for the selection, the pilot's run-level
//!   trajectories on P at the pilot's τ for the recheck --; the ground block of ρ = ψψ† (`Trajectory::state_at`'s
//!   normalized ψ on P, in the node's frame) with its coherences, normalized to trace one.
//! - **A candidate's cost** (`17_select.md` §4 step 3): the candidate's copy buys its tables on the scout's walk, then
//!   a short scout at the candidate's own step by the scout's same
//!   pair (`pilot::pair`): the first `WALKS` trajectories of the scout (the first of each of the first groups) at τ₀
//!   and 2τ₀ on the candidate, its own step τ*_P predicted from that pair and taken onto the ladder, and the same
//!   trajectories run at τ*_P where it is another rung; the work per µs read there.
//! - **A candidate's price at the first rung** (`first_rung_cost`; the prototype's `price(model, first)`,
//!   `priced_with`): the walks' states at their stored states' times (`Runner::walked_states`, each weighed by the time
//!   it stands for), each moved onto the candidate's P -- its place, momentum, time, jumps and survival law kept, its
//!   internal state the ground state of its largest population -- and stepped once at the ladder's first rung
//!   (`motion_step::probe_step`: the refused attempts' and the loss check's work in, the length the stretch covered);
//!   a state's price its work over that length plus its jump power, the price the states' weighted mean; a state no
//!   step is taken from priced zero, its weight the share returned beside the price (`Replays::price`).
//! - **The floors**: T_sc from the scout's photons (`Outcome::photon_k2`/`jumps`) and the reported trap
//!   (`looks::Scales`); the shortest temperature window's half width, π over the fastest lab-axis frequency.

use crate::looks::Scales;
use crate::observe::{photon_k2, Schedule};
use crate::pilot::{first_rung, pair};
use crate::runs::{Ask, Runner};
use crate::scout::{scout_numbers, work_per_us, Ladder};
use motion_atom::GROUND;
use motion_core::units::WALKS;
use motion_core::{Work, C64};
use motion_model::{Model, Walked};
use motion_select::{Floors, Price, WalkState, Walks};
use motion_step::{probe_step, Outcome, Probe, State, Trajectory};

/// The walks of one set of runs: the model they ran on (their step is in their stored states) (spec intro).
pub(crate) struct Replays<'a> {
    pub runner: &'a Runner<'a>,
    /// The model the runs ran on; for the scout's walks the bought G, the top-ups' model.
    pub model: &'a Model,
    /// For the scout's walks, G as it was before it bought its tables: the scout's own trajectories ran on it
    /// (`18_solve.md` §2), so their replays take it to stay bit-equal.
    pub before: Option<&'a Model>,
    pub ladder: &'a Ladder,
    /// The runs the walks are (the scout's, or the pilot's run level), whose states `first_rung_cost` prices from.
    pub runs: &'a [(Trajectory, Outcome)],
    /// The scout's walked nodes, on which a candidate that runs trajectories buys its tables (`18_solve.md` §2).
    pub walked: &'a Walked,
    /// LIMIT-G round 9 research (ZLC_TOTAL): the walked states, replayed once for every sampled price.
    pub cache: std::sync::OnceLock<Vec<(u64, State, f64)>>,
}

impl Walks for Replays<'_> {
    fn state_at(&self, run: &(Trajectory, Outcome), t: f64) -> Result<WalkState, String> {
        let (trajectory, outcome) = run;
        // Err after the trajectory's loss, unresolved stop or failure: a state there is held.
        let (state, _) = trajectory.state_at(self.ran_on(trajectory), outcome, t)?;
        Ok(WalkState { t: state.t, held: true, r: state.r, kappa: state.kappa, ground: ground_block(&state.psi)? })
    }

    fn states_at(&self, run: &(Trajectory, Outcome), times: &[f64]) -> Result<Vec<WalkState>, String> {
        if std::env::var("ZLC_BATCHREPLAY").is_err() {
            return times.iter().map(|&t| self.state_at(run, t)).collect();
        }
        let (trajectory, outcome) = run;
        if std::env::var("ZLC_YREPLAY").is_ok() && times.len() > 1 {
            // LIMIT-Y: the times cut into contiguous pieces, each replayed as before from the checkpoint before its
            // first time (a time's state is its replay from the checkpoint before it, whichever piece holds it), side by side.
            use rayon::prelude::*;
            let pieces = times.len().min(16);
            let groups: Vec<(usize, usize)> = (0..pieces).map(|q| (q * times.len() / pieces, (q + 1) * times.len() / pieces)).filter(|g| g.1 > g.0).collect();
            let model = self.ran_on(trajectory);
            let parts: Vec<Result<Vec<motion_step::State>, String>> = groups.par_iter().map(|&(a, b)| trajectory.states_at(model, outcome, &times[a..b])).collect();
            let mut out = Vec::with_capacity(times.len());
            for p in parts {
                for state in p? {
                    out.push(WalkState { t: state.t, held: true, r: state.r, kappa: state.kappa, ground: ground_block(&state.psi)? });
                }
            }
            return Ok(out);
        }
        let states = trajectory.states_at(self.ran_on(trajectory), outcome, times)?;
        states.into_iter().map(|state| Ok(WalkState { t: state.t, held: true, r: state.r, kappa: state.kappa, ground: ground_block(&state.psi)? })).collect()
    }

    fn scout_cost(&mut self, candidate: &Model) -> Result<(f64, Work), String> {
        // A candidate that runs trajectories buys its tables first, on the scout's walk, once (`18_solve.md` §2).
        let mut bought = candidate.clone();
        let mut work = bought.buy(self.walked)?;
        let candidate = &bought;
        let numbers: Vec<u64> = scout_numbers().into_iter().take(WALKS).collect();
        let tau = self.ladder.rungs[self.ladder.first];
        // A price: no state of these runs is read later.
        let candidates = self.runner.candidates();
        let ask = Ask { points: &candidates, states: false };
        let (runs, w) = self.runner.run(candidate, &numbers, tau, ask);
        work += w;
        let (companions, w) = self.runner.run(candidate, &numbers, 2.0 * tau, ask);
        work += w;
        let (read, _) = pair(self.runner.setup.hbar_over_mass, self.runner.schedule, &candidates, &runs, &companions, None);
        work += read.work;
        let own = self.ladder.rungs[first_rung(self.ladder, tau, &read.reads)];
        if own == tau {
            return Ok((work_per_us(&runs), work));
        }
        let (at_own, w) = self.runner.run(candidate, &numbers, own, Ask { points: &[], states: false });
        work += w;
        Ok((work_per_us(&at_own), work))
    }

    fn first_rung_cost(&mut self, candidate: &Model, cap: f64) -> Result<Price, String> {
        let _g = motion_core::kt::enter(motion_core::kt::PRICE);
        self.price(candidate, cap)
    }

    fn sample_cost(&mut self, candidate: &Model, k: usize) -> Result<(f64, f64, f64, Work), String> {
        let _g = motion_core::kt::enter(motion_core::kt::PRICE);
        self.sample_price(candidate, k)
    }

    fn sample_cost_many(&mut self, candidates: &[&Model], k: usize) -> Result<Vec<Result<(f64, f64, f64, Work), String>>, String> {
        self.sample_price_many(candidates, k)
    }
}

impl Replays<'_> {
    /// LIMIT-G round 9 research (ZLC_TOTAL): `price` on k of the walked states, drawn systematically by dwell (the
    /// weighted mean's own draw): the mean of their prices, its standard error (the draws' spread over √k), the share
    /// no step is taken from, the probes' counted work. Bit-equal per state to `price`'s.
    pub fn sample_price(&self, candidate: &Model, k: usize) -> Result<(f64, f64, f64, Work), String> {
        use rayon::prelude::*;
        let tau = self.ladder.rungs[self.ladder.first];
        let own = candidate.retained() == self.model.retained();
        if self.cache.get().is_none() {
            let states = self.runner.walked_states(self.before.unwrap_or(self.model), self.runs)?;
            let _ = self.cache.set(states);
        }
        let states = self.cache.get().expect("set");
        let dwell: f64 = states.iter().map(|(_, _, w)| w).sum();
        if !(dwell > 0.0) || states.is_empty() {
            return Err(format!("no walked state to price the candidate of {} states at {tau} µs", candidate.retained().states.len()));
        }
        let k = k.max(2).min(states.len());
        // Systematic draw by dwell: the state whose cumulative dwell holds (i + ½)/k of the whole.
        let mut picks = Vec::with_capacity(k);
        let (mut acc, mut j) = (0.0, 0usize);
        for i in 0..k {
            let at = (i as f64 + 0.5) / k as f64 * dwell;
            while j + 1 < states.len() && acc + states[j].2 < at {
                acc += states[j].2;
                j += 1;
            }
            picks.push(j);
        }
        let t_p = std::time::Instant::now();
        let priced_n: Vec<(Option<Probe>, u64)> = picks
            .par_iter()
            .map(|&i| {
                let _gk = motion_core::kt::enter(motion_core::kt::PRICE);
                let (trajectory, state, _) = &states[i];
                let Some(from) = (if own { Some(state.clone()) } else { onto(candidate, state) }) else { return (None, 0) };
                let p = probe_step(candidate, &from, tau, self.runner.seed, *trajectory, self.runner.lattice, f64::INFINITY).ok();
                (p, motion_step::PROBE_NODES.with(|c| c.get()))
            })
            .collect();
        let priced: Vec<Option<Probe>> = priced_n.iter().map(|(p, _)| p.clone()).collect();
        if candidate.is_explicit() {
            // The scene's nodes a step: an explicit model's (G, not explicit, walks one node a step).
            let nodes: Vec<f64> = priced_n.iter().filter(|(p, _)| p.is_some()).map(|(_, k)| *k as f64).collect();
            let mean = nodes.iter().sum::<f64>() / nodes.len().max(1) as f64;
            motion_step::PRICED_NODES.store(mean.to_bits(), std::sync::atomic::Ordering::Relaxed);
            motion_step::PRICED_TAU.store(tau.to_bits(), std::sync::atomic::Ordering::Relaxed);
        }
        if std::env::var("ZLC_K6PRICEFEAT").is_ok() {
            // LIMIT-K round 6 (item 6): the candidate's structure beside its probes' work and walked nodes.
            let lay = candidate.layout();
            let n = lay.n;
            let excited = candidate.retained().states.iter().filter(|&&st| st >= motion_atom::GROUND).count();
            let slotted = lay.decay_pairs.iter().filter(|p| p.slot.is_some()).count();
            let works: Vec<f64> = priced.iter().filter_map(|p| match p { Some(Probe::Priced { work, .. }) => Some(work.0), _ => None }).collect();
            let nodes: Vec<f64> = priced_n.iter().filter(|(p, _)| p.is_some()).map(|(_, k)| *k as f64).collect();
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
            eprintln!("K6PRICEFEAT n {n} excited {excited} slots {} jump_len {} decay_pairs {} slotted_pairs {slotted} clears {} n_q {} blocks {} explicit {} | draws {} work/step {:.4e} nodes/step {:.2} work/node {:.4e} tau {tau} | {:.3} s", lay.beats.len(), lay.jump_len, lay.decay_pairs.len(), lay.clears.len(), lay.n_q, candidate.structure().blocks.len(), candidate.is_explicit(), works.len(), mean(&works), mean(&nodes), mean(&works) / mean(&nodes).max(1e-300), t_p.elapsed().as_secs_f64());
        }
        let (mut xs, mut refused, mut work) = (Vec::with_capacity(k), 0usize, Work::default());
        for p in &priced {
            match p {
                Some(Probe::Priced { length, work: counted, jump_power }) if *length > 0.0 => {
                    xs.push(counted.0 / length + jump_power);
                    work += *counted;
                }
                Some(Probe::Priced { work: counted, .. }) => {
                    work += *counted;
                    refused += 1;
                    xs.push(0.0);
                }
                Some(Probe::OverBudget { spent }) => work += *spent,
                None => {
                    refused += 1;
                    xs.push(0.0);
                }
            }
        }
        let m = xs.len().max(1) as f64;
        let mean = xs.iter().sum::<f64>() / m;
        let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (m - 1.0).max(1.0);
        Ok((mean, (var / m).sqrt(), refused as f64 / m, work))
    }

    /// LIMIT-Y3 research (ZLC_Y3PRICE=batch): `sample_price` of several candidates, every candidate's k probes on the
    /// pool together; per candidate the same picks, probes and sums in the same order (bit-equal to one by one).
    pub fn sample_price_many(&self, candidates: &[&Model], k: usize) -> Result<Vec<Result<(f64, f64, f64, Work), String>>, String> {
        use rayon::prelude::*;
        let tau = self.ladder.rungs[self.ladder.first];
        if self.cache.get().is_none() {
            let states = self.runner.walked_states(self.before.unwrap_or(self.model), self.runs)?;
            let _ = self.cache.set(states);
        }
        let states = self.cache.get().expect("set");
        let dwell: f64 = states.iter().map(|(_, _, w)| w).sum();
        if !(dwell > 0.0) || states.is_empty() {
            return Ok(candidates.iter().map(|c| Err(format!("no walked state to price the candidate of {} states at {tau} µs", c.retained().states.len()))).collect());
        }
        let k = k.max(2).min(states.len());
        let mut picks = Vec::with_capacity(k);
        let (mut acc, mut j) = (0.0, 0usize);
        for i in 0..k {
            let at = (i as f64 + 0.5) / k as f64 * dwell;
            while j + 1 < states.len() && acc + states[j].2 < at {
                acc += states[j].2;
                j += 1;
            }
            picks.push(j);
        }
        let tasks: Vec<(usize, usize)> = (0..candidates.len()).flat_map(|m| picks.iter().map(move |&i| (m, i))).collect();
        let probes: Vec<Option<Probe>> = tasks
            .par_iter()
            .map(|&(m, i)| {
                let candidate = candidates[m];
                let own = candidate.retained() == self.model.retained();
                let (trajectory, state, _) = &states[i];
                let from = if own { state.clone() } else { onto(candidate, state)? };
                probe_step(candidate, &from, tau, self.runner.seed, *trajectory, self.runner.lattice, f64::INFINITY).ok()
            })
            .collect();
        Ok(probes
            .chunks(k)
            .map(|priced| {
                let (mut xs, mut refused, mut work) = (Vec::with_capacity(k), 0usize, Work::default());
                for p in priced {
                    match p {
                        Some(Probe::Priced { length, work: counted, jump_power }) if *length > 0.0 => {
                            xs.push(counted.0 / length + jump_power);
                            work += *counted;
                        }
                        Some(Probe::Priced { work: counted, .. }) => {
                            work += *counted;
                            refused += 1;
                            xs.push(0.0);
                        }
                        Some(Probe::OverBudget { spent }) => work += *spent,
                        None => {
                            refused += 1;
                            xs.push(0.0);
                        }
                    }
                }
                let m = xs.len().max(1) as f64;
                let mean = xs.iter().sum::<f64>() / m;
                let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (m - 1.0).max(1.0);
                Ok((mean, (var / m).sqrt(), refused as f64 / m, work))
            })
            .collect())
    }

    /// The model a run ran on: a scout trajectory's (`scout::scout_numbers`) G before its tables, where there is one;
    /// else `model`.
    fn ran_on(&self, trajectory: &Trajectory) -> &Model {
        match self.before {
            Some(before) if scout_numbers().contains(&trajectory.start.trajectory) => before,
            _ => self.model,
        }
    }

    /// A candidate's work a µs at the ladder's first rung and the share of the walked states no step is taken from
    /// (the prototype's `priced_with`, solve.rs l.2733), against the cap `cap` (work a µs; ∞ for none): every walked
    /// state weighed by the time it stands for; a state's price its stretch's work over the length it covered plus its
    /// jump power, a state no step is taken from priced zero and counted in the share (its trajectory stops there,
    /// unresolved, and works nothing on; the candidate's account books the share whole). The price is the weighted
    /// mean, so it lies past the cap exactly when the weighted sum passes the budget cap × the states' whole dwell; each
    /// probe has the cap's share of its own dwell, cap × its weight, as its work budget (`motion_step::probe_step`). The
    /// states are priced in their order, a chunk of them at a time on every thread, and the pricing stops at the first
    /// chunk a probe passes its budget at or the sum passes the whole budget at: `Price::Above` with the work spent so
    /// far, else `Price::Below`. With cap = ∞ every state is priced. Err where no state
    /// is walked. Work: the probes' counted work.
    pub fn price(&self, candidate: &Model, cap: f64) -> Result<Price, String> {
        use rayon::prelude::*;
        let tau = self.ladder.rungs[self.ladder.first];
        let own = candidate.retained() == self.model.retained();
        let states = self.runner.walked_states(self.before.unwrap_or(self.model), self.runs)?;
        let dwell: f64 = states.iter().map(|(_, _, w)| w).sum();
        if !(dwell > 0.0) {
            return Err(format!("no walked state to price the candidate of {} states at {tau} µs", candidate.retained().states.len()));
        }
        let budget = cap * dwell;
        let chunk = rayon::current_num_threads().max(1);
        let (mut sum, mut refused, mut work) = (0.0, 0.0, Work::default());
        for part in states.chunks(chunk) {
            let priced: Vec<Option<Probe>> = part
                .par_iter()
                .map(|(trajectory, state, weight)| {
                    let _gk = motion_core::kt::enter(motion_core::kt::PRICE);
                    let from = if own { state.clone() } else { onto(candidate, state)? };
                    probe_step(candidate, &from, tau, self.runner.seed, *trajectory, self.runner.lattice, cap * weight).ok()
                })
                .collect();
            let mut over = false;
            for (p, (_, _, weight)) in priced.iter().zip(part) {
                match p {
                    Some(Probe::Priced { length, work: counted, jump_power }) if *length > 0.0 => {
                        sum += (counted.0 / length + jump_power) * weight;
                        work += *counted;
                    }
                    Some(Probe::OverBudget { spent }) => {
                        work += *spent;
                        over = true;
                    }
                    Some(Probe::Priced { work: counted, .. }) => {
                        work += *counted;
                        refused += weight;
                    }
                    None => refused += weight,
                }
            }
            if over {
                return Ok(Price::Above { work });
            }
            if sum > budget {
                return Ok(Price::Above { work });
            }
        }
        Ok(Price::Below { per_us: sum / dwell, share: refused / dwell, work })
    }
}

/// A walked state on a candidate's P (the prototype's `priced_with`): its place, momentum, time, jumps and survival
/// law as they are, its internal state the ground state of its largest population there (P holds every ground state).
/// None where the candidate's P lacks it.
fn onto(candidate: &Model, state: &State) -> Option<State> {
    let g = (0..GROUND.min(state.psi.len())).max_by(|&a, &b| state.psi[a].norm_sqr().total_cmp(&state.psi[b].norm_sqr()))?;
    let place = candidate.retained().states.iter().position(|&s| s == g)?;
    let mut psi = vec![C64::ZERO; candidate.retained().states.len()];
    psi[place] = C64::ONE;
    Some(State { psi, ..state.clone() })
}

/// The ground block of ρ = ψψ† (ψ on P, its ground states first), GROUND × GROUND row-major, normalized to trace one.
pub(crate) fn ground_block(psi: &[C64]) -> Result<Vec<C64>, String> {
    if psi.len() < GROUND {
        return Err(format!("a state of {} components does not hold the {GROUND} ground states", psi.len()));
    }
    let mut block = Vec::with_capacity(GROUND * GROUND);
    for i in 0..GROUND {
        for j in 0..GROUND {
            block.push(psi[i] * psi[j].conj());
        }
    }
    let trace: f64 = (0..GROUND).map(|i| block[i * GROUND + i].re).sum();
    if !(trace > 0.0) {
        return Err("the ground block has no population".into());
    }
    Ok(block.into_iter().map(|x| x.scale(1.0 / trace)).collect())
}

/// The targets' floors from the scout's runs and the schedule (spec intro).
pub(crate) fn floors(runs: &[(Trajectory, Outcome)], schedule: &Schedule, hbar_over_mass: f64) -> Floors {
    let scales = Scales::of(photon_k2(runs), schedule.context.trap_frequencies, hbar_over_mass);
    Floors { t_sc: scales.t_sc, half_width: 0.5 * schedule.window }
}

#[cfg(test)]
mod tests;
