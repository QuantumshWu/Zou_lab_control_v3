//! The scout (spec `18_solve.md` §2; owner of "梯子、第一级、侦察" and "侦察的补跑" (`top_up`),
//! `20_ownership.md` §1).
//!
//! - **The model**: G; where G runs away at every start, up the structural chain (`17_select.md` §1).
//! - **The step ladder**: rungs the run's length over even numbers, below a rung its half: the rungs L/2, L/4, L/8, …,
//!   each the half of the one above, so the companion level's step (twice the run level's) is a rung too and the run's
//!   length a whole multiple of it, and every companion step end is a dyadic point of the run (the analysis times'
//!   candidates, `15_stats.md` §5). The first level: the largest rung within the physical prior's step with itself and
//!   its double inside the stability edge (`motion_step::stable`); the prior -- T's step error goes as (k·v_T·τ)², v_T
//!   the initial ensemble's thermal speed, k the light pattern's largest wave number left in the trajectory model's
//!   Doppler frame -- takes `STEP_SHARE` of T's allowance (`setup.rs`). The ladder's bottom the last rung of at most
//!   `MOST_STEPS` steps; still unstable there, the request is refused with its message.
//! - **What runs**: the first trajectory of each of the first `SCOUT_GROUPS` = 11 groups, in pairs at τ₀ and 2τ₀ -- the
//!   same trajectory, the same jumps' draws, the same Brownian path; 11 groups match the pilot's 88 trajectories
//!   【R2 §2.3】. Both read at every analysis candidate (`Runner::candidates`), the run level's states kept (the
//!   selection's paths), the companion's not. The pair reads the step error per look (the pilot's same function,
//!   `pilot::pair`), and τ*_G is the pilot's first rung from it (`pilot::first_rung`); the work per µs w_µs(τ₀),
//!   w_µs(2τ₀).
//! - **`Scouted`**: the trajectories with stored states (the selection's paths and walks), the τ/2τ readings and the
//!   G step τ*_G they predict (taken onto the ladder), w_µs, every trajectory's loss time. Its `runs` hold the scout's
//!   trajectories first (as many as `companions`, at τ₀), then the top-up's (at τ*_G, single stratum).
//! - **The top-up**: where the selection's doubling needs more paths than there are trajectories
//!   (`17_select.md` §5), G runs more single-stratum trajectories at τ*_G by the same function, numbered on as a group
//!   prefix -- the scout's groups completed first (their places 1..GROUP in group order, which are the pilot's own
//!   trajectories), then whole groups after them --, the random numbers by count, so bit-for-bit reproducible. With
//!   P = G the topped-up trajectories count as the pilot's, which adds their 2τ* stratum.

use crate::checkpoint::Progress;
use crate::messages::{Outbox, Stage};
use crate::product::{interim, Accounting};
use crate::result::Assembly;
use crate::observe::{time_run, Schedule};
use crate::pilot::{first_rung, pair};
use crate::runs::{Ask, Runner};
use crate::setup::Setup;
use motion_core::units::{GROUP, MOST_STEPS};
use motion_core::Work;
use motion_model::{Model, Walked};
use motion_select::{Scouted, TopUp};
use motion_step::{stable, Fate, Outcome, Stability, Trajectory};

/// The scout's groups: 11, the pilot's 88 trajectories 【R2 §2.3】 (a constant derived from the pilot's size).
pub(crate) const SCOUT_GROUPS: usize = 11;

/// The step ladder (spec §2).
#[derive(Clone, Debug, PartialEq)]
pub struct Ladder {
    /// The run's length (µs).
    pub length: f64,
    /// The rungs (µs), descending, L/2 halved to the last of at most `MOST_STEPS` steps.
    pub rungs: Vec<f64>,
    /// Per rung whether it and its double are inside the stability edge.
    pub stable: Vec<bool>,
    /// The first level (an index into `rungs`).
    pub first: usize,
}

impl Ladder {
    /// The rung a step is taken onto (spec §2, §3): the first pair-stable rung at or below τ, no higher than the first
    /// level; none where no rung below is stable.
    pub fn onto(&self, tau: f64) -> Option<usize> {
        (self.first..self.rungs.len()).find(|&i| self.stable[i] && self.rungs[i] <= tau)
    }
    /// The next pair-stable rung below `rung`.
    pub fn below(&self, rung: usize) -> Option<usize> {
        (rung + 1..self.rungs.len()).find(|&i| self.stable[i])
    }
}

/// The ladder and its first level (spec §2; the old engine's `solve.rs` `first_rung`, `stable`). Owner: "梯子、第一级".
/// Precondition: `prior` the physical prior's step (µs). Guarantee: the first level the largest rung L/(2n) -- the
/// run's length over an even number, its double a whole part of the run too -- within the prior and inside the
/// stability edge with its double; below it, each rung the half of the one above, to the last of at most `MOST_STEPS`
/// steps; refused when no rung down to the bottom is inside the edge. Work: per rung tried two `stable` (set-up).
pub(crate) fn ladder(length: f64, prior: f64, stability: &Stability) -> Result<Ladder, String> {
    ladder_by(length, prior, &|tau| inside(tau, stability), stability.omega)
}

/// Whether a step is inside the stability edge: `motion_step::stable`, the one test (`14_step.md` §1; it holds the
/// reference's first turn, ωτ < π, as the old engine's `stable` did).
pub(crate) fn inside(tau: f64, stability: &Stability) -> bool {
    stable(tau, stability)
}

/// `ladder` on the edge's test given as a function and the trap's largest frequency ω (rad/µs): the count of pairs n
/// starts where a rung can first be one, each bound read off its condition -- within the prior, L/(2n) ≤ prior; on the
/// first turn for the rung's double, n > Lω/π -- and counts up to the first n whose rung and its double are inside.
pub(crate) fn ladder_by(length: f64, prior: f64, inside: &dyn Fn(f64) -> bool, omega: f64) -> Result<Ladder, String> {
    let refused = || format!("步长到 {MOST_STEPS} 步仍在稳定边以外：这个场景的阱或冲量太陡，无法计算");
    if !omega.is_finite() || !prior.is_finite() && !(prior > 0.0) {
        return Err(refused());
    }
    let least = [(length / (2.0 * prior)).ceil(), (length * omega / std::f64::consts::PI).floor(), 1.0].into_iter().fold(1.0_f64, f64::max);
    let most = (MOST_STEPS / 2) as f64;
    if !(least <= most) {
        return Err(refused());
    }
    let first = (least as u64..=MOST_STEPS / 2)
        .map(|pairs| length / (2 * pairs) as f64)
        .find(|&tau| inside(tau) && inside(2.0 * tau))
        .ok_or_else(refused)?;
    let (mut rungs, mut flags) = (Vec::new(), Vec::new());
    let mut tau = first;
    while length / tau <= MOST_STEPS as f64 * (1.0 + f64::EPSILON) {
        rungs.push(tau);
        flags.push(inside(tau) && inside(2.0 * tau));
        tau *= 0.5;
    }
    Ok(Ladder { length, rungs, stable: flags, first: 0 })
}

/// The scout's trajectory numbers: the first trajectory of each of the first `SCOUT_GROUPS` groups.
pub(crate) fn scout_numbers() -> Vec<u64> {
    (0..scout_groups()).map(|g| (g * GROUP) as u64).collect()
}

/// LIMIT-G round 5 research (ZLC_SCOUT_GROUPS): the scout's group count, `SCOUT_GROUPS` by default.
pub(crate) fn scout_groups() -> usize {
    std::env::var("ZLC_SCOUT_GROUPS").ok().and_then(|v| v.parse().ok()).unwrap_or(SCOUT_GROUPS)
}

/// The top-up's numbers after `done` top-ups, the next `n` (spec intro): the scout's groups completed first, then
/// whole groups.
pub(crate) fn top_up_numbers(done: usize, n: usize) -> Vec<u64> {
    let per = GROUP - 1;
    (done..done + n)
        .map(|i| {
            if i < scout_groups() * per {
                ((i / per) * GROUP + 1 + i % per) as u64
            } else {
                (scout_groups() * GROUP + (i - scout_groups() * per)) as u64
            }
        })
        .collect()
}

/// The work per µs of runs (spec §2): their counted work over the time they ran.
pub(crate) fn work_per_us<R: std::borrow::Borrow<(Trajectory, Outcome)>>(runs: &[R]) -> f64 {
    let work: f64 = runs.iter().map(|run| run.borrow().1.work.0).sum();
    let time: f64 = runs.iter().map(|run| time_run(&run.borrow().0, &run.borrow().1)).sum();
    if time > 0.0 {
        work / time
    } else {
        0.0
    }
}

/// Whether every trajectory ran away from its start (`14_step.md` §8): the structural chain's step up
/// (`17_select.md` §1).
pub(crate) fn ran_away(runs: &[(Trajectory, Outcome)]) -> bool {
    !runs.is_empty() && runs.iter().all(|(_, o)| matches!(o.fate, Fate::Unresolved { .. }))
}

/// The loss time of a run.
pub(crate) fn loss_time(outcome: &Outcome) -> Option<f64> {
    match outcome.fate {
        Fate::Lost { t } => Some(t),
        _ => None,
    }
}

/// The scout on the model (G or the chain's next) (spec §2). Owner: "侦察". Precondition: the ladder's first level.
/// Guarantee: 11 pairs at τ₀ and 2τ₀ with common random numbers; the readings, τ*_G, w_µs and loss times. Work: the
/// trajectories', counted.
pub(crate) fn scout(runner: &Runner, model: &Model, ladder: &Ladder, outbox: &mut Outbox) -> Result<(Scouted, Work), String> {
    let _kt = motion_core::kt::enter(motion_core::kt::SCOUT);
    let rung = ladder.first;
    outbox.stage(Stage::Scout { rung, tau: ladder.rungs[rung] });
    let tau = ladder.rungs[rung];
    let numbers = scout_numbers();
    let assembly = Assembly { method: "侦察中".into(), ..Assembly::default() };
    let accounting = Accounting { model, choice: None, settled: None };
    let mut progress = Progress::default();
    let mut runs = Vec::new();
    let candidates = runner.candidates();
    let mut work = runner.run_chunked(model, &numbers, tau, Ask { points: &candidates, states: true }, &mut runs, &mut |done| {
        interim(runner, &accounting, &assembly, done, tau, &mut progress, outbox)
    });
    let (companions, w) = runner.run(model, &numbers, 2.0 * tau, Ask { points: &candidates, states: false });
    work += w;
    let companions: Vec<Outcome> = companions.into_iter().map(|(_, o)| o).collect();
    if std::env::var("ZLC_DIAG").is_ok() {
        for (t, o) in &runs {
            eprintln!("DIAGSCOUT trajectory {} fate {:?} readings {} steps-work {:.3e}", t.start.trajectory, o.fate, o.readings.len(), o.work.0);
        }
        for o in &companions {
            eprintln!("DIAGSCOUT companion fate {:?}", o.fate);
        }
    }
    let paired: Vec<(Trajectory, Outcome)> = runs.iter().map(|(t, _)| t.clone()).zip(companions.iter().cloned()).collect();
    let _ktp = motion_core::kt::enter(motion_core::kt::SCOUT_PAIR);
    let (read, _) = pair(runner.setup.hbar_over_mass, runner.schedule, &candidates, &runs, &paired, None);
    work += read.work;
    drop(_ktp);
    let tau_star = ladder.rungs[first_rung(ladder, tau, &read.reads)];
    motion_core::trace::line("scout", || {
        let steps = |runs: &[(Trajectory, Outcome)]| runs.iter().map(|(_, o)| o.steps).sum::<u64>();
        format!(
            "τ {tau} µs, {} pairs, steps τ {} + 2τ {}, jumps {}; the pairs' verdict {:?} ({} looks): the pilot's first level τ {tau_star} µs; work {:.3e}",
            runs.len(),
            steps(&runs),
            steps(&paired),
            runs.iter().map(|(_, o)| o.jumps).sum::<u64>(),
            crate::pilot::step_verdict(&read.reads),
            read.reads.len(),
            work.0
        )
    });
    let loss_times = runs.iter().map(|(_, o)| loss_time(o)).collect();
    let work_per_us = (work_per_us(&runs), work_per_us(&paired));
    // The walked nodes of the scout's trajectories, reduced in their numbers' order (`18_solve.md` §2): the tables'
    // samples and low end.
    let walked = Walked::reduce(runs.iter().map(|(_, o)| &o.walked));
    Ok((
        Scouted { p: model.retained().clone(), runs, companions, tau, step_reads: read.reads, tau_star, work_per_us, loss_times, walked },
        work,
    ))
}

/// The top-up of the scout on G at τ*_G (spec §2; owner "侦察的补跑"; the selection's `TopUp`).
pub(crate) struct ScoutTopUp<'a> {
    pub runner: &'a Runner<'a>,
    pub model: &'a Model,
    /// The trajectories topped up so far (the run record's "侦察：补跑了几条").
    pub done: usize,
}

impl TopUp for ScoutTopUp<'_> {
    /// n more single-stratum G trajectories at τ*_G, numbered on as a group prefix. Guarantee: bit-for-bit
    /// reproducible. Work: the trajectories'.
    fn top_up(&mut self, scouted: &mut Scouted, n: usize) -> Result<Work, String> {
        let numbers = top_up_numbers(self.done, n);
        // Read and kept as the scout's own (the selection's paths; with P = G, the pilot's trajectories).
        let candidates = self.runner.candidates();
        let (runs, work) = self.runner.run(self.model, &numbers, scouted.tau_star, Ask { points: &candidates, states: true });
        self.done += n;
        scouted.loss_times.extend(runs.iter().map(|(_, o)| loss_time(o)));
        scouted.runs.extend(runs);
        Ok(work)
    }
}

/// The schedule's length is the ladder's: a convenience for the stages.
pub(crate) fn length(schedule: &Schedule) -> f64 {
    schedule.end
}

/// The setup's prior and stability make the ladder (spec §2). Work: the stability inputs'.
pub(crate) fn ladder_of(setup: &Setup, schedule: &Schedule) -> Result<(Ladder, Work), String> {
    let (stability, work) = setup.stability()?;
    Ok((ladder(length(schedule), setup.prior(), &stability)?, work))
}

#[cfg(test)]
mod tests;
